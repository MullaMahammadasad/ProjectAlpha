"""Structured # EVOLVE-BLOCK candidate generation, AST dedup, and bounded repair."""

from __future__ import annotations

import ast
import uuid
from dataclasses import dataclass
from typing import Literal

from core import CandidateArtifact, EvaluationResult, Evaluator, ProblemSpec

from .ast_tools import ast_hash, validate_python_syntax
from .blocks import (
    ScaffoldError,
    apply_block_replacement,
    extract_code_from_llm_response,
    extract_evolve_blocks,
    verify_scaffold_unchanged,
)
from .llm_client import LLMProvider
from .redactor import SecretRedactor

_SYSTEM_PROMPT = (
    "You are optimizing Python code inside # EVOLVE-BLOCK markers. "
    "Return ONLY valid Python code for the requested block. "
    "Do not modify lines outside the markers."
)


@dataclass(frozen=True)
class GenerationOutcome:
    status: Literal["READY", "DUPLICATE", "FAILED"]
    artifact: CandidateArtifact | None
    ast_hash: str | None
    duplicate: bool
    attempts: int
    repairs_used: int
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""


class CandidateGenerator:
    """Produces syntax-valid, scaffold-compliant, deduplicated CandidateArtifacts."""

    def __init__(
        self,
        llm_client: LLMProvider,
        *,
        block_name: str = "main",
        required_entrypoint: str | None = "candidate_main",
        max_repairs: int = 2,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if not 0 <= max_repairs <= 2:
            raise ValueError("max_repairs must be between 0 and 2.")
        self.llm_client = llm_client
        self.block_name = block_name
        self.required_entrypoint = required_entrypoint
        self.max_repairs = max_repairs
        self.redactor = redactor or SecretRedactor()

    def _build_prompt(self, scaffold_source: str, task_description: str, feedback: str) -> str:
        parts = [
            f"Task:\n{self.redactor.redact(task_description.strip())}",
            f"Target EVOLVE-BLOCK name: {self.block_name}",
            f"Scaffold:\n```python\n{self.redactor.redact(scaffold_source.rstrip())}\n```",
        ]
        if feedback.strip():
            parts.append(f"Parent/Evaluator feedback:\n{self.redactor.redact(feedback.strip())}")
        parts.append(f"Output ONLY the replacement code for block '{self.block_name}'.")
        return "\n\n".join(parts)

    def _validate_entrypoint(self, tree: ast.Module) -> None:
        if not self.required_entrypoint:
            return
        matches = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == self.required_entrypoint
        ]
        if not matches:
            raise ScaffoldError(f"Missing required function '{self.required_entrypoint}()'.")
        entrypoint = matches[-1]
        if isinstance(entrypoint, ast.AsyncFunctionDef):
            raise ScaffoldError(f"Entrypoint '{self.required_entrypoint}' must be synchronous.")
        args = entrypoint.args
        positional = args.posonlyargs + args.args
        required_positional = len(positional) - len(args.defaults)
        if not positional and args.vararg is None:
            raise ScaffoldError(f"Entrypoint '{self.required_entrypoint}' must accept positional input.")
        if required_positional > 1:
            raise ScaffoldError(f"Entrypoint '{self.required_entrypoint}' requires more than one positional argument.")
        if any(default is None for default in args.kw_defaults):
            raise ScaffoldError(f"Entrypoint '{self.required_entrypoint}' cannot require keyword-only arguments.")

    def _assemble_and_validate(self, scaffold_source: str, raw_response: str) -> str:
        extracted = extract_code_from_llm_response(raw_response)
        if not extracted.strip():
            raise ScaffoldError("LLM returned empty code.")
        if "# EVOLVE-BLOCK-START" in extracted or "# EVOLVE-BLOCK-END" in extracted:
            assembled = extracted + ("\n" if scaffold_source.endswith("\n") and not extracted.endswith("\n") else "")
        else:
            assembled = apply_block_replacement(scaffold_source, extracted, block_name=self.block_name)
        verify_scaffold_unchanged(scaffold_source, assembled)
        tree = validate_python_syntax(assembled)
        self._validate_entrypoint(tree)
        return assembled

    def generate_candidate(
        self,
        scaffold_source: str,
        *,
        task_description: str,
        feedback: str = "",
        seen_hashes: set[str] | None = None,
        temperature: float = 0.4,
        candidate_id: str | None = None,
    ) -> GenerationOutcome:
        extract_evolve_blocks(scaffold_source)
        prompt = self._build_prompt(scaffold_source, task_description, feedback)
        total_in = 0
        total_out = 0
        last_provider = ""
        last_model = ""
        last_error = ""

        for attempt in range(self.max_repairs + 1):
            try:
                resp = self.llm_client.generate(
                    prompt, system_prompt=_SYSTEM_PROMPT, temperature=temperature
                )
            except Exception as exc:
                return GenerationOutcome(
                    status="FAILED", artifact=None, ast_hash=None, duplicate=False,
                    attempts=attempt + 1, repairs_used=attempt,
                    provider=last_provider, model=last_model,
                    input_tokens=total_in, output_tokens=total_out,
                    error=self.redactor.redact(f"{type(exc).__name__}: {exc}"),
                )

            last_provider = resp.provider
            last_model = resp.model
            total_in += resp.input_tokens
            total_out += resp.output_tokens

            try:
                assembled = self._assemble_and_validate(scaffold_source, resp.text)
                digest = ast_hash(assembled)
                is_dup = seen_hashes is not None and digest in seen_hashes
                if seen_hashes is not None and not is_dup:
                    seen_hashes.add(digest)
                cid = candidate_id or f"cand-{uuid.uuid4().hex[:12]}"
                artifact = CandidateArtifact(
                    candidate_id=cid,
                    source_code=assembled,
                    metadata={
                        "ast_hash": digest, "provider": last_provider,
                        "model": last_model, "repairs_used": attempt,
                    },
                )
                return GenerationOutcome(
                    status="DUPLICATE" if is_dup else "READY",
                    artifact=artifact, ast_hash=digest, duplicate=is_dup,
                    attempts=attempt + 1, repairs_used=attempt,
                    provider=last_provider, model=last_model,
                    input_tokens=total_in, output_tokens=total_out,
                )
            except (SyntaxError, ScaffoldError) as exc:
                last_error = self.redactor.redact(f"{type(exc).__name__}: {exc}")
                if attempt >= self.max_repairs:
                    break
                prompt = (
                    f"{self._build_prompt(scaffold_source, task_description, '')}\n\n"
                    f"Previous output failed syntax/scaffold validation:\n{last_error}\n\n"
                    f"Previous attempt:\n```python\n{self.redactor.redact(resp.text.strip())}\n```\n\n"
                    f"Fix ONLY the syntax/scaffold issue and return valid Python for block '{self.block_name}'."
                )

        return GenerationOutcome(
            status="FAILED", artifact=None, ast_hash=None, duplicate=False,
            attempts=self.max_repairs + 1, repairs_used=self.max_repairs,
            provider=last_provider, model=last_model,
            input_tokens=total_in, output_tokens=total_out, error=last_error,
        )


def generate_and_evaluate(
    generator: CandidateGenerator,
    problem: ProblemSpec,
    evaluator: Evaluator,
    scaffold_source: str,
    *,
    task_description: str,
    feedback: str = "",
    seen_hashes: set[str] | None = None,
    split: Literal["train", "dev", "holdout"] | None = None,
    temperature: float = 0.4,
    candidate_id: str | None = None,
) -> tuple[GenerationOutcome, EvaluationResult | None]:
    """Generate a candidate and route READY artifacts strictly through the evaluator."""
    outcome = generator.generate_candidate(
        scaffold_source, task_description=task_description, feedback=feedback,
        seen_hashes=seen_hashes, temperature=temperature, candidate_id=candidate_id,
    )
    if outcome.status != "READY" or outcome.artifact is None:
        return outcome, None
    eval_result = evaluator.evaluate(problem, outcome.artifact, split=split)
    return outcome, eval_result
"""Host-side SandboxProblem fixtures for Phase 3 Docker verification."""

from __future__ import annotations

import ast
from typing import Any, Literal

from core.problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    DatasetCase,
    EvalStatus,
    ProblemSpec,
)
from sandbox.contracts import CandidateSample


class ProbeProblem(ProblemSpec):
    """Runs a no-arg probe() or candidate_main() inside the Docker sandbox."""

    repeats: int = 1

    @property
    def name(self) -> str:
        return "sandbox_probe"

    def get_cases(self, split: Literal["train", "dev", "holdout"] | None = None) -> list[DatasetCase]:
        case = DatasetCase(case_id="probe_1", split="train", category="security", payload=None)
        if split is not None and split != "train":
            return []
        return [case]

    def export_candidate(self, artifact: CandidateArtifact) -> str:
        if artifact.source_code is None:
            raise ValueError("Probe requires source_code.")
        candidate_source = artifact.source_code
        tree = ast.parse(candidate_source)
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if "candidate_main" in functions:
            return candidate_source
        if "probe" in functions:
            return (
                candidate_source.rstrip()
                + "\n\ndef candidate_main(_input_data):\n"
                + "    return probe()\n"
            )
        raise ValueError("Probe source must define candidate_main(data) or probe().")

    def make_candidate_input(self, case: DatasetCase) -> Any:
        del case
        return None

    def evaluate_candidate_outputs(
        self, case: DatasetCase, samples: list[CandidateSample]
    ) -> CaseEvaluation:
        if not samples:
            return CaseEvaluation(
                case_id=case.case_id, split=case.split, category=case.category,
                status=EvalStatus.SANDBOX_ERROR, passed=False, detail="No samples returned.",
            )
        ok = samples[-1].output
        if ok is not True:
            return CaseEvaluation(
                case_id=case.case_id, split=case.split, category=case.category,
                status=EvalStatus.CORRECTNESS_FAIL, passed=False, detail=f"Probe returned {ok!r}",
            )
        return CaseEvaluation(
            case_id=case.case_id, split=case.split, category=case.category,
            status=EvalStatus.PASS, passed=True, objective=1.0, elapsed_ms=samples[-1].elapsed_ms,
        )

    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        compiled = compile(artifact.source_code or "", "<probe>", "exec")
        ns: dict[str, Any] = {}
        exec(compiled, ns, ns)
        fn = ns.get("probe")
        if not callable(fn):
            raise ValueError("Missing callable probe()")
        return fn

    def evaluate_case(self, executable: Any, case: DatasetCase) -> CaseEvaluation:
        ok = executable()
        passed = ok is True
        return CaseEvaluation(
            case_id=case.case_id, split=case.split, category=case.category,
            status=EvalStatus.PASS if passed else EvalStatus.CORRECTNESS_FAIL,
            passed=passed, objective=1.0 if passed else None,
        )


class BrokenSandboxObjectiveProblem(ProbeProblem):
    @property
    def name(self) -> str:
        return "broken_sandbox_objective"

    def compute_case_objective(self, case_eval: CaseEvaluation, case: DatasetCase) -> float | None:
        del case_eval, case
        raise RuntimeError("boom in sandbox objective")
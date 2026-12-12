"""Docker backend with a trusted host evaluator and untrusted candidate process."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import secrets
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from core.problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    EvalStatus,
    EvaluationResult,
    ProblemSpec,
)
from sandbox.ast_policy import AstPolicy, check_ast_policy
from sandbox.contracts import CandidateSample, supports_sandbox_problem

_RESULT_PREFIX = "__ALPHA_RESULT__"


def _reject_json_constant(value: str):
    raise ValueError(f"Non-standard JSON constant: {value}")


def _strict_json_loads(data: str):
    return json.loads(data, parse_constant=_reject_json_constant)


def _failure_result(
    artifact: CandidateArtifact,
    problem_name: str,
    status: EvalStatus,
    detail: str,
    elapsed_ms: float,
    case_results: list[CaseEvaluation] | None = None,
) -> EvaluationResult:
    return EvaluationResult(
        candidate_id=artifact.candidate_id,
        problem_name=problem_name,
        status=status,
        passed=False,
        fitness=None,
        case_results=case_results or [],
        error_detail=detail,
        elapsed_ms=elapsed_ms,
    )


def _failure_case(case, status: EvalStatus, detail: str) -> CaseEvaluation:
    return CaseEvaluation(
        case_id=case.case_id,
        split=case.split,
        category=case.category,
        status=status,
        passed=False,
        objective=None,
        detail=detail,
    )


@dataclass(frozen=True)
class DockerSandboxConfig:
    image: str = "project-alpha-sandbox:py3.12"
    wsl_distro: str | None = "Ubuntu-24.04"
    cpus: float = 1.0
    memory: str = "256m"
    memory_swap: str = "256m"
    pids_limit: int = 32
    tmpfs_size: str = "32m"
    default_timeout_s: float = 15.0
    user_spec: str = "65532:65532"
    project_root: Path = Path(".")
    max_source_bytes: int = 512 * 1024
    max_request_bytes: int = 2 * 1024 * 1024


class DockerSandboxBackend:
    """Runs one fresh, isolated container for each candidate case repetition."""

    def __init__(self, config: DockerSandboxConfig | None = None) -> None:
        self.config = config if config is not None else DockerSandboxConfig()
        if self.config.default_timeout_s <= 0:
            raise ValueError("default_timeout_s must be > 0")
        if self.config.cpus <= 0:
            raise ValueError("cpus must be > 0")
        if self.config.pids_limit <= 1:
            raise ValueError("pids_limit must be > 1")
        if self.config.max_source_bytes <= 0:
            raise ValueError("max_source_bytes must be > 0")
        if self.config.max_request_bytes <= 0:
            raise ValueError("max_request_bytes must be > 0")

    def _cmd_prefix(self) -> list[str]:
        if os.name == "nt" and self.config.wsl_distro:
            return ["wsl.exe", "-d", self.config.wsl_distro, "--"]
        return []

    def _run_host_cmd(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            self._cmd_prefix() + args,
            input=input_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )

    def ensure_image(self) -> None:
        inspect = self._run_host_cmd(["docker", "image", "inspect", self.config.image], timeout_s=15.0)
        if inspect.returncode == 0:
            return
        self.build_image()

    def build_image(self) -> None:
        sandbox_dir = self.config.project_root.resolve() / "sandbox"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for filename in ("Dockerfile", "container_runner.py"):
                data = (sandbox_dir / filename).read_text(encoding="utf-8-sig").encode("utf-8")
                info = tarfile.TarInfo(name=filename)
                info.size = len(data)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))
        result = self._run_host_cmd(
            ["docker", "build", "-t", self.config.image, "-"],
            input_bytes=buf.getvalue(),
            timeout_s=180.0,
        )
        if result.returncode != 0:
            out = (result.stderr.decode("utf-8", errors="replace") + result.stdout.decode("utf-8", errors="replace")).strip()
            raise RuntimeError(f"Sandbox image build failed: {out}")

    def _parse_runner_envelope(self, stdout: bytes, nonce: str) -> dict | None:
        prefix = f"{_RESULT_PREFIX}:{nonce}:"
        text = stdout.decode("utf-8", errors="replace")
        matching = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
        if len(matching) != 1:
            return None
        try:
            envelope = _strict_json_loads(matching[0])
        except Exception:
            return None
        if not isinstance(envelope, dict):
            return None
        if envelope.get("protocol_version") != 1 or envelope.get("nonce") != nonce:
            return None
        return envelope

    def _force_remove(self, container_name: str) -> None:
        try:
            self._run_host_cmd(["docker", "rm", "-f", container_name], timeout_s=10.0)
        except Exception:
            pass

    def _execute_one(
        self,
        source_code: str,
        candidate_input,
        deadline: float,
    ) -> tuple[CandidateSample | None, EvalStatus | None, str]:
        nonce = secrets.token_hex(16)
        container_name = f"alpha-eval-{uuid.uuid4().hex[:12]}"
        request = {"nonce": nonce, "source_code": source_code, "input": candidate_input}
        try:
            request_bytes = json.dumps(request, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        except Exception as exc:
            return None, EvalStatus.SANDBOX_ERROR, f"Candidate request is not JSON serializable: {type(exc).__name__}: {exc}"
        if len(request_bytes) > self.config.max_request_bytes:
            return None, EvalStatus.SANDBOX_ERROR, "Candidate request exceeds size limit."

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, EvalStatus.TIMEOUT, "Evaluation deadline exhausted."

        docker_cmd = [
            "docker", "run", "--name", container_name, "--rm", "-i", "--init",
            "--network=none", "--read-only",
            "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={self.config.tmpfs_size},mode=1777",
            "--user", self.config.user_spec,
            f"--cpus={self.config.cpus}", f"--memory={self.config.memory}",
            f"--memory-swap={self.config.memory_swap}", f"--pids-limit={self.config.pids_limit}",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            self.config.image, "python3", "/opt/alpha/container_runner.py",
        ]
        try:
            process = self._run_host_cmd(docker_cmd, input_bytes=request_bytes, timeout_s=remaining)
        except subprocess.TimeoutExpired:
            self._force_remove(container_name)
            return None, EvalStatus.TIMEOUT, "Container exceeded the evaluation deadline."

        envelope = self._parse_runner_envelope(process.stdout, nonce)
        if envelope is None:
            stderr = process.stderr.decode("utf-8", errors="replace")[:4096]
            if process.returncode == 125:
                return None, EvalStatus.SANDBOX_ERROR, f"Docker runtime error: {stderr}"
            return None, EvalStatus.WORKER_CRASH, f"Container exited without verified result (code={process.returncode}): {stderr}"

        if process.returncode != 0:
            stderr = process.stderr.decode("utf-8", errors="replace")[:4096]
            return None, EvalStatus.SANDBOX_ERROR, f"Docker runner exited abnormally: {stderr}"

        try:
            candidate_returncode = int(envelope["candidate_returncode"])
            stderr_text = base64.b64decode(envelope["stderr_b64"], validate=True).decode("utf-8", errors="replace")[:4096]
        except Exception as exc:
            return None, EvalStatus.SANDBOX_ERROR, f"Malformed runner envelope: {type(exc).__name__}: {exc}"

        if candidate_returncode == 20:
            return None, EvalStatus.SYNTAX_ERROR, stderr_text or "Candidate syntax error."
        if candidate_returncode == 21:
            return None, EvalStatus.BUILD_ERROR, stderr_text or "Missing candidate_main(input_data)."
        if candidate_returncode == 10:
            return None, EvalStatus.CORRECTNESS_FAIL, f"Candidate raised an exception: {stderr_text}"
        if candidate_returncode != 0:
            return None, EvalStatus.WORKER_CRASH, f"Candidate process exited abnormally (code={candidate_returncode}): {stderr_text}"

        try:
            raw_text = base64.b64decode(envelope["stdout_b64"], validate=True).decode("utf-8")
            candidate_result = _strict_json_loads(raw_text)
            if not isinstance(candidate_result, dict) or set(candidate_result) != {"output", "input_after"}:
                raise ValueError("Candidate output has an invalid schema.")
            elapsed_ms = float(envelope["elapsed_ms"])
            if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
                raise ValueError("Runner returned invalid elapsed time.")
            return CandidateSample(output=candidate_result["output"], input_after=candidate_result["input_after"], elapsed_ms=elapsed_ms), None, ""
        except Exception as exc:
            return None, EvalStatus.CORRECTNESS_FAIL, f"Candidate returned invalid JSON output: {type(exc).__name__}: {exc}"

    def run_candidate(
        self,
        problem: ProblemSpec,
        artifact: CandidateArtifact,
        split: Literal["train", "dev", "holdout"] | None = None,
        timeout_s: float | None = None,
    ) -> EvaluationResult:
        started = time.perf_counter()
        problem_name = getattr(problem, "name", type(problem).__name__)
        if not isinstance(problem_name, str):
            problem_name = type(problem).__name__

        effective_timeout = self.config.default_timeout_s if timeout_s is None else timeout_s
        if effective_timeout <= 0:
            raise ValueError("timeout_s must be > 0")

        if not supports_sandbox_problem(problem):
            return _failure_result(
                artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                "Problem does not implement the required SandboxProblem contract.",
                (time.perf_counter() - started) * 1000.0,
            )

        try:
            source_code = problem.export_candidate(artifact)
            if not isinstance(source_code, str) or not source_code.strip():
                raise ValueError("export_candidate must return non-empty Python source.")
            if len(source_code.encode("utf-8")) > self.config.max_source_bytes:
                raise ValueError("Candidate source exceeds configured size limit.")
            compile(source_code, "<candidate>", "exec")
            ast_policy = getattr(problem, "ast_policy", None)
            if isinstance(ast_policy, AstPolicy):
                violations = check_ast_policy(source_code, ast_policy)
                if violations:
                    return _failure_result(
                        artifact, problem_name, EvalStatus.INVARIANT_VIOLATION,
                        "AST policy violation: " + "; ".join(violations),
                        (time.perf_counter() - started) * 1000.0,
                    )
            cases = problem.get_cases(split=split)
            if not cases:
                raise ValueError("No cases were selected for evaluation.")
            repeats = getattr(problem, "repeats", 1)
            if type(repeats) is not int or not 1 <= repeats <= 20:
                raise ValueError("Problem repeats must be an integer from 1 to 20.")
        except SyntaxError as exc:
            return _failure_result(artifact, problem_name, EvalStatus.SYNTAX_ERROR, f"Candidate syntax error: {exc}", (time.perf_counter() - started) * 1000.0)
        except Exception as exc:
            return _failure_result(artifact, problem_name, EvalStatus.BUILD_ERROR, f"Could not prepare sandbox evaluation: {type(exc).__name__}: {exc}", (time.perf_counter() - started) * 1000.0)

        try:
            self.ensure_image()
        except Exception as exc:
            return _failure_result(artifact, problem_name, EvalStatus.SANDBOX_ERROR, f"Could not prepare Docker image: {type(exc).__name__}: {exc}", (time.perf_counter() - started) * 1000.0)

        deadline = time.monotonic() + effective_timeout
        case_results: list[CaseEvaluation] = []

        for case in cases:
            try:
                candidate_input = problem.make_candidate_input(case)
                json.dumps(candidate_input, allow_nan=False)
            except Exception as exc:
                case_results.append(_failure_case(case, EvalStatus.SANDBOX_ERROR, f"Could not prepare case input: {type(exc).__name__}: {exc}"))
                continue

            samples: list[CandidateSample] = []
            execution_failure: tuple[EvalStatus, str] | None = None
            for _ in range(repeats):
                sample, failure_status, detail = self._execute_one(source_code, candidate_input, deadline)
                if failure_status is not None:
                    execution_failure = (failure_status, detail)
                    break
                if sample is None:
                    execution_failure = (EvalStatus.SANDBOX_ERROR, "Runner returned neither a sample nor a failure status.")
                    break
                samples.append(sample)

            if execution_failure is not None:
                status, detail = execution_failure
                case_results.append(_failure_case(case, status, detail))
                if status in (EvalStatus.TIMEOUT, EvalStatus.SYNTAX_ERROR, EvalStatus.BUILD_ERROR, EvalStatus.WORKER_CRASH):
                    break
                continue

            try:
                case_eval = problem.evaluate_candidate_outputs(case, samples)
                if not isinstance(case_eval, CaseEvaluation):
                    raise TypeError("evaluate_candidate_outputs must return CaseEvaluation")
                if case_eval.case_id != case.case_id:
                    raise ValueError("Host evaluator returned the wrong case_id.")
                if case_eval.passed and case_eval.status == EvalStatus.PASS:
                    objective = problem.compute_case_objective(case_eval, case)
                    if objective is not None:
                        objective = float(objective)
                        if not math.isfinite(objective):
                            raise ValueError("Host evaluator produced non-finite objective.")
                    case_eval = replace(case_eval, objective=objective)
                else:
                    case_eval = replace(case_eval, objective=None)
                case_results.append(case_eval)
            except Exception as exc:
                case_results.append(_failure_case(case, EvalStatus.SANDBOX_ERROR, f"Host-side evaluation failed: {type(exc).__name__}: {exc}"))

        total_elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            result = problem.aggregate_report(artifact, case_results, total_elapsed_ms)
            if not isinstance(result, EvaluationResult):
                raise TypeError("aggregate_report must return EvaluationResult.")
            if result.candidate_id != artifact.candidate_id:
                raise ValueError("Host aggregate returned the wrong candidate_id.")
            if not result.passed and result.fitness is not None:
                result = replace(result, fitness=None)
            if result.fitness is not None and not math.isfinite(float(result.fitness)):
                raise ValueError("Host aggregate produced non-finite fitness.")
            return result
        except Exception as exc:
            return _failure_result(artifact, problem_name, EvalStatus.SANDBOX_ERROR, f"Host-side aggregation failed: {type(exc).__name__}: {exc}", total_elapsed_ms, case_results)
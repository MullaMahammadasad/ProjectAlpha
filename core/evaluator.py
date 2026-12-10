"""Process-isolated evaluator for Project Alpha."""

from __future__ import annotations

import multiprocessing
import time
import traceback
from dataclasses import replace
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from typing import Literal, Protocol

from core.problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    EvalStatus,
    EvaluationResult,
    ProblemSpec,
)


def _safe_problem_name(problem: ProblemSpec) -> str:
    try:
        return str(problem.name)
    except Exception:
        return type(problem).__name__


def _failure_result(
    artifact: CandidateArtifact,
    problem_name: str,
    status: EvalStatus,
    detail: str,
    elapsed_ms: float,
) -> EvaluationResult:
    return EvaluationResult(
        candidate_id=artifact.candidate_id,
        problem_name=problem_name,
        status=status,
        passed=False,
        fitness=None,
        error_detail=detail,
        elapsed_ms=elapsed_ms,
    )


def _worker_main(
    conn: Connection,
    problem: ProblemSpec,
    artifact: CandidateArtifact,
    split: Literal["train", "dev", "holdout"] | None,
) -> None:
    started = time.perf_counter()
    problem_name = _safe_problem_name(problem)

    try:
        try:
            cases = problem.get_cases(split=split)
        except Exception as exc:
            result = _failure_result(
                artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                f"get_cases failed: {type(exc).__name__}: {exc}",
                (time.perf_counter() - started) * 1000.0,
            )
        else:
            try:
                executable = problem.build_candidate(artifact)
            except SyntaxError as exc:
                result = _failure_result(
                    artifact, problem_name, EvalStatus.SYNTAX_ERROR,
                    f"SyntaxError: {exc}",
                    (time.perf_counter() - started) * 1000.0,
                )
            except Exception as exc:
                result = _failure_result(
                    artifact, problem_name, EvalStatus.BUILD_ERROR,
                    f"Build failed: {type(exc).__name__}: {exc}",
                    (time.perf_counter() - started) * 1000.0,
                )
            else:
                case_results: list[CaseEvaluation] = []
                evaluation_error: str | None = None

                for case in cases:
                    try:
                        case_eval = problem.evaluate_case(executable, case)

                        if not isinstance(case_eval, CaseEvaluation):
                            raise TypeError(
                                "evaluate_case must return CaseEvaluation"
                            )

                        if case_eval.passed and case_eval.status == EvalStatus.PASS:
                            objective = problem.compute_case_objective(
                                case_eval, case
                            )
                            if objective is not None:
                                case_eval = replace(
                                    case_eval, objective=float(objective)
                                )
                        else:
                            case_eval = replace(case_eval, objective=None)

                        case_results.append(case_eval)

                    except Exception as exc:
                        evaluation_error = (
                            f"Evaluation logic error on case {case.case_id}: "
                            f"{type(exc).__name__}: {exc}\n"
                            f"{traceback.format_exc(limit=3)}"
                        )
                        break

                elapsed_ms = (time.perf_counter() - started) * 1000.0

                if evaluation_error is not None:
                    result = EvaluationResult(
                        candidate_id=artifact.candidate_id,
                        problem_name=problem_name,
                        status=EvalStatus.SANDBOX_ERROR,
                        passed=False,
                        fitness=None,
                        case_results=case_results,
                        error_detail=evaluation_error,
                        elapsed_ms=elapsed_ms,
                    )
                else:
                    try:
                        result = problem.aggregate_report(
                            artifact, case_results, elapsed_ms
                        )
                        if not isinstance(result, EvaluationResult):
                            raise TypeError(
                                "aggregate_report must return EvaluationResult"
                            )
                        if not result.passed and result.fitness is not None:
                            result = replace(result, fitness=None)
                    except Exception as exc:
                        result = EvaluationResult(
                            candidate_id=artifact.candidate_id,
                            problem_name=problem_name,
                            status=EvalStatus.SANDBOX_ERROR,
                            passed=False,
                            fitness=None,
                            case_results=case_results,
                            error_detail=(
                                "aggregate_report failed: "
                                f"{type(exc).__name__}: {exc}"
                            ),
                            elapsed_ms=elapsed_ms,
                        )

    except Exception as exc:
        result = _failure_result(
            artifact, problem_name, EvalStatus.SANDBOX_ERROR,
            f"Unexpected worker harness error: {type(exc).__name__}: {exc}",
            (time.perf_counter() - started) * 1000.0,
        )

    try:
        conn.send(result)
    except Exception as exc:
        fallback = _failure_result(
            artifact, problem_name, EvalStatus.SANDBOX_ERROR,
            f"Failed to serialize worker result: {type(exc).__name__}: {exc}",
            (time.perf_counter() - started) * 1000.0,
        )
        try:
            conn.send(fallback)
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _stop_process(proc: multiprocessing.Process | None) -> None:
    """Terminate and reap any process that acquired a PID."""

    if proc is None or proc.pid is None:
        return

    try:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=1.0)

        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
        else:
            proc.join(timeout=0.5)
    except Exception:
        pass


class LocalSpawnBackend:
    """Executes evaluations in spawned worker processes.

    This provides process isolation, not a security sandbox.
    Docker isolation is planned for Phase 3.
    """

    def __init__(self, default_timeout_s: float = 10.0) -> None:
        if default_timeout_s <= 0:
            raise ValueError("default_timeout_s must be > 0")

        self.default_timeout_s = default_timeout_s
        self._ctx = multiprocessing.get_context("spawn")

    def run_candidate(
        self,
        problem: ProblemSpec,
        artifact: CandidateArtifact,
        split: Literal["train", "dev", "holdout"] | None = None,
        timeout_s: float | None = None,
    ) -> EvaluationResult:
        effective_timeout = (
            self.default_timeout_s if timeout_s is None else timeout_s
        )
        if effective_timeout <= 0:
            raise ValueError("timeout_s must be > 0")

        started = time.perf_counter()
        problem_name = _safe_problem_name(problem)

        # Validate worker arguments before creating an OS process.
        # This prevents partially launched workers on pickling failures.
        try:
            ForkingPickler.dumps((problem, artifact, split))
        except Exception as exc:
            return _failure_result(
                artifact,
                problem_name,
                EvalStatus.SANDBOX_ERROR,
                f"Worker arguments are not serializable: "
                f"{type(exc).__name__}: {exc}",
                (time.perf_counter() - started) * 1000.0,
            )

        parent_conn: Connection | None = None
        child_conn: Connection | None = None
        proc: multiprocessing.Process | None = None

        try:
            parent_conn, child_conn = self._ctx.Pipe(duplex=False)
            proc = self._ctx.Process(
                target=_worker_main,
                args=(child_conn, problem, artifact, split),
                daemon=False,
            )
            proc.start()

            child_conn.close()
            child_conn = None

            deadline = started + effective_timeout
            payload: EvaluationResult | None = None
            timed_out = False

            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    timed_out = True
                    break

                if parent_conn.poll(min(0.02, remaining)):
                    try:
                        payload = parent_conn.recv()
                    except EOFError:
                        payload = None
                    break

                if not proc.is_alive():
                    if parent_conn.poll(0.05):
                        try:
                            payload = parent_conn.recv()
                        except EOFError:
                            payload = None
                    break

            elapsed_ms = (time.perf_counter() - started) * 1000.0

            if timed_out:
                _stop_process(proc)
                return _failure_result(
                    artifact, problem_name, EvalStatus.TIMEOUT,
                    f"Evaluation exceeded timeout of {effective_timeout:.2f}s.",
                    elapsed_ms,
                )

            if proc is not None and proc.pid is not None:
                proc.join(timeout=1.0)
                _stop_process(proc)

            if payload is not None:
                if not isinstance(payload, EvaluationResult):
                    return _failure_result(
                        artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                        "Worker returned an invalid result object.",
                        elapsed_ms,
                    )
                return payload

            exit_code = proc.exitcode if proc is not None else None
            return _failure_result(
                artifact, problem_name, EvalStatus.WORKER_CRASH,
                f"Worker terminated without a result (exitcode={exit_code}).",
                elapsed_ms,
            )

        except Exception as exc:
            return _failure_result(
                artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                f"Worker startup/communication error: {type(exc).__name__}: {exc}",
                (time.perf_counter() - started) * 1000.0,
            )

        finally:
            if child_conn is not None:
                try:
                    child_conn.close()
                except Exception:
                    pass

            if parent_conn is not None:
                try:
                    parent_conn.close()
                except Exception:
                    pass

            _stop_process(proc)


class EvaluationBackend(Protocol):
    def run_candidate(
        self,
        problem: ProblemSpec,
        artifact: CandidateArtifact,
        split: Literal["train", "dev", "holdout"] | None = None,
        timeout_s: float | None = None,
    ) -> EvaluationResult: ...


class Evaluator:
    """Problem-independent evaluator dispatching candidates to a backend."""

    def __init__(self, backend: EvaluationBackend | None = None) -> None:
        self.backend = backend if backend is not None else LocalSpawnBackend()

    def evaluate(
        self,
        problem: ProblemSpec,
        artifact: CandidateArtifact,
        split: Literal["train", "dev", "holdout"] | None = None,
        timeout_s: float | None = None,
    ) -> EvaluationResult:
        return self.backend.run_candidate(
            problem=problem,
            artifact=artifact,
            split=split,
            timeout_s=timeout_s,
        )

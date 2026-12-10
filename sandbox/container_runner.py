"""Trusted container entrypoint isolating candidate execution in a child process."""

from __future__ import annotations

import json
import multiprocessing
import os
import pickle
import sys
import time
import traceback
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Literal

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from core.problem_spec import (  # noqa: E402
    CandidateArtifact,
    CaseEvaluation,
    EvalStatus,
    EvaluationResult,
    ProblemSpec,
)

_RESULT_PREFIX = "__ALPHA_RESULT__"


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


def _silence_child_stdio() -> None:
    devnull_fd = os.open(os.devnull, os.O_RDWR)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
    finally:
        if devnull_fd > 2:
            os.close(devnull_fd)
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _contained_worker(
    conn: Connection,
    problem: ProblemSpec,
    artifact: CandidateArtifact,
    split: Literal["train", "dev", "holdout"] | None,
) -> None:
    _silence_child_stdio()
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
                            raise TypeError("evaluate_case must return CaseEvaluation")
                        if case_eval.passed and case_eval.status == EvalStatus.PASS:
                            objective = problem.compute_case_objective(case_eval, case)
                            if objective is not None:
                                case_eval = replace(case_eval, objective=float(objective))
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
                            raise TypeError("aggregate_report must return EvaluationResult")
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
                            error_detail=f"aggregate_report failed: {type(exc).__name__}: {exc}",
                            elapsed_ms=elapsed_ms,
                        )
    except Exception as exc:
        result = _failure_result(
            artifact, problem_name, EvalStatus.SANDBOX_ERROR,
            f"Unexpected sandbox worker error: {type(exc).__name__}: {exc}",
            (time.perf_counter() - started) * 1000.0,
        )

    try:
        conn.send(result.to_dict())
    except Exception as exc:
        fallback = _failure_result(
            artifact, problem_name, EvalStatus.SANDBOX_ERROR,
            f"Failed to serialize worker result: {type(exc).__name__}: {exc}",
            (time.perf_counter() - started) * 1000.0,
        )
        try:
            conn.send(fallback.to_dict())
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _emit_result(fd: int, nonce: str, payload: dict[str, Any]) -> None:
    line = f"{_RESULT_PREFIX}:{nonce}:{json.dumps(payload, separators=(',', ':'))}\n"
    data = line.encode("utf-8")
    view = memoryview(data)
    written = 0
    while written < len(data):
        written += os.write(fd, view[written:])


def main() -> None:
    real_stdout_fd = os.dup(1)
    os.set_inheritable(real_stdout_fd, False)

    nonce = sys.stdin.readline().strip()
    try:
        sys.stdin.close()
    except Exception:
        pass

    devnull_fd = os.open(os.devnull, os.O_RDWR)
    try:
        os.dup2(devnull_fd, 1)
    finally:
        if devnull_fd > 2:
            os.close(devnull_fd)

    started = time.perf_counter()
    with Path("/input/payload.pkl").open("rb") as f:
        problem, artifact, split = pickle.load(f)

    problem_name = _safe_problem_name(problem)
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_contained_worker,
        args=(child_conn, problem, artifact, split),
        daemon=False,
    )

    try:
        proc.start()
    finally:
        try:
            child_conn.close()
        except Exception:
            pass

    result_dict: dict[str, Any] | None = None
    try:
        while True:
            if parent_conn.poll(0.02):
                try:
                    result_dict = parent_conn.recv()
                except EOFError:
                    result_dict = None
                break
            if not proc.is_alive():
                if parent_conn.poll(0.05):
                    try:
                        result_dict = parent_conn.recv()
                    except EOFError:
                        result_dict = None
                break
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
    finally:
        try:
            parent_conn.close()
        except Exception:
            pass

    if result_dict is None:
        result_dict = _failure_result(
            artifact, problem_name, EvalStatus.WORKER_CRASH,
            f"Sandboxed child terminated unexpectedly (exitcode={proc.exitcode}).",
            (time.perf_counter() - started) * 1000.0,
        ).to_dict()

    _emit_result(real_stdout_fd, nonce, result_dict)
    os.close(real_stdout_fd)


if __name__ == "__main__":
    main()

"""Phase 2 tests for problem-independent evaluation, sorting fixture, and failure modes."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import Any, Literal

from adapters.sorting_fixture import SortingFixtureProblem
from core import (
    CandidateArtifact,
    CaseEvaluation,
    DatasetCase,
    EvalStatus,
    EvaluationResult,
    Evaluator,
    LocalSpawnBackend,
    ProblemSpec,
)
from src.algorithm_candidate import AlgorithmConfig


class DummyMathProblem(ProblemSpec):
    """Non-sorting ProblemSpec proving evaluator domain independence."""

    @property
    def name(self) -> str:
        return "dummy_math"

    def get_cases(
        self, split: Literal["train", "dev", "holdout"] | None = None
    ) -> list[DatasetCase]:
        cases = [
            DatasetCase(case_id="train_1", split="train", category="affine", payload=3),
            DatasetCase(case_id="dev_1", split="dev", category="affine", payload=7),
            DatasetCase(case_id="holdout_1", split="holdout", category="affine", payload=-5),
        ]
        if split is None:
            return cases
        return [c for c in cases if c.split == split]

    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        compiled = compile(artifact.source_code or "", "<dummy>", "exec")
        ns: dict[str, Any] = {}
        exec(compiled, ns, ns)
        fn = ns.get("transform")
        if not callable(fn):
            raise ValueError("Missing callable transform(x)")
        return fn

    def evaluate_case(self, executable: Any, case: DatasetCase) -> CaseEvaluation:
        expected = int(case.payload) * 2 + 1
        try:
            actual = executable(case.payload)
        except Exception as exc:
            return CaseEvaluation(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                status=EvalStatus.CORRECTNESS_FAIL,
                passed=False,
                detail=str(exc),
            )
        if actual != expected:
            return CaseEvaluation(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                status=EvalStatus.CORRECTNESS_FAIL,
                passed=False,
                detail=f"Expected {expected}, got {actual}",
            )
        return CaseEvaluation(
            case_id=case.case_id,
            split=case.split,
            category=case.category,
            status=EvalStatus.PASS,
            passed=True,
            objective=1.0,
        )


class BrokenObjectiveProblem(DummyMathProblem):
    @property
    def name(self) -> str:
        return "broken_objective"

    def compute_case_objective(
        self, case_eval: CaseEvaluation, case: DatasetCase
    ) -> float | None:
        del case_eval, case
        raise RuntimeError("boom in compute_case_objective")


class BrokenAggregateProblem(DummyMathProblem):
    @property
    def name(self) -> str:
        return "broken_aggregate"

    def aggregate_report(
        self,
        artifact: CandidateArtifact,
        case_results: list[CaseEvaluation],
        total_elapsed_ms: float,
    ) -> EvaluationResult:
        del artifact, case_results, total_elapsed_ms
        raise RuntimeError("boom in aggregate_report")


def test_core_has_zero_src_or_adapter_imports() -> None:
    core_dir = Path("core")
    py_files = sorted(core_dir.glob("*.py"))
    assert py_files, "Expected Python files in core/"
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("src", "adapters")), (
                        f"Forbidden import {alias.name} in {path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("src", "adapters")), (
                    f"Forbidden import from {node.module} in {path}"
                )


def test_dummy_non_sorting_problem_passes() -> None:
    evaluator = Evaluator(LocalSpawnBackend(default_timeout_s=5.0))
    artifact = CandidateArtifact(
        candidate_id="dummy_ok",
        source_code="def transform(x):\n    return x * 2 + 1\n",
    )
    result = evaluator.evaluate(DummyMathProblem(), artifact, split="train")
    assert result.status == EvalStatus.PASS
    assert result.passed is True
    assert result.fitness == 1.0
    assert len(result.case_results) == 1
    serialized = json.dumps(result.to_dict())
    assert '"PASS"' in serialized


def test_sorting_fixture_splits_and_candidate_pass() -> None:
    problem = SortingFixtureProblem(repeats=2)
    train_cases = problem.get_cases("train")
    dev_cases = problem.get_cases("dev")
    holdout_cases = problem.get_cases("holdout")

    expected_categories = {
        "empty",
        "single",
        "sorted",
        "reverse",
        "duplicates",
        "negatives",
        "large_ints",
        "random",
    }
    for cases in (train_cases, dev_cases, holdout_cases):
        assert {c.category for c in cases} == expected_categories

    for cat in expected_categories - {"empty"}:
        t_pay = next(c.payload for c in train_cases if c.category == cat)
        d_pay = next(c.payload for c in dev_cases if c.category == cat)
        h_pay = next(c.payload for c in holdout_cases if c.category == cat)
        assert t_pay != d_pay
        assert d_pay != h_pay
        assert t_pay != h_pay

    evaluator = Evaluator(LocalSpawnBackend(default_timeout_s=10.0))
    config_dict = AlgorithmConfig().to_dict()
    cand_result = evaluator.evaluate(
        problem,
        CandidateArtifact(candidate_id="quicksort_default", config=config_dict),
        split="train",
    )
    assert cand_result.status == EvalStatus.PASS
    assert cand_result.passed is True
    assert cand_result.fitness is not None and cand_result.fitness < 0.0
    assert len(cand_result.case_results) == 8
    json.dumps(cand_result.to_dict())

    baseline_result = evaluator.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="python_sorted", config={"baseline": "Python sorted"}
        ),
        split="train",
    )
    assert baseline_result.status == EvalStatus.PASS
    assert baseline_result.passed is True
    assert baseline_result.fitness is not None and baseline_result.fitness < 0.0


def test_syntax_error_status() -> None:
    evaluator = Evaluator()
    result = evaluator.evaluate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(
            candidate_id="bad_syntax",
            source_code="def sort_candidate(arr:\n    return arr\n",
        ),
        split="train",
    )
    assert result.status == EvalStatus.SYNTAX_ERROR
    assert result.passed is False
    assert result.fitness is None


def test_build_error_statuses() -> None:
    evaluator = Evaluator()
    problem = SortingFixtureProblem(repeats=1)

    bad_cfg = evaluator.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="bad_config",
            config={
                "pivot_strategy": "nonexistent",
                "partition_strategy": "three_way",
                "insertion_threshold": 16,
                "recursion_strategy": "smaller_side_first",
            },
        ),
        split="train",
    )
    assert bad_cfg.status == EvalStatus.BUILD_ERROR
    assert bad_cfg.passed is False
    assert bad_cfg.fitness is None

    missing_symbol = evaluator.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="missing_fn",
            source_code="x = 123\n",
        ),
        split="train",
    )
    assert missing_symbol.status == EvalStatus.BUILD_ERROR
    assert missing_symbol.passed is False
    assert missing_symbol.fitness is None


def test_correctness_fail_statuses() -> None:
    evaluator = Evaluator()
    problem = SortingFixtureProblem(repeats=1)

    wrong_output = evaluator.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="wrong_sort",
            source_code="def sort_candidate(arr):\n    return list(reversed(arr))\n",
        ),
        split="train",
    )
    assert wrong_output.status == EvalStatus.CORRECTNESS_FAIL
    assert wrong_output.passed is False
    assert wrong_output.fitness is None

    runtime_crash = evaluator.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="runtime_exc",
            source_code="def sort_candidate(arr):\n    return 1 / 0\n",
        ),
        split="train",
    )
    assert runtime_crash.status == EvalStatus.CORRECTNESS_FAIL
    assert runtime_crash.passed is False
    assert runtime_crash.fitness is None


def test_invariant_violation_on_in_place_mutation() -> None:
    evaluator = Evaluator()
    result = evaluator.evaluate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(
            candidate_id="mutates_input",
            source_code="def sort_candidate(arr):\n    arr.sort()\n    return arr\n",
        ),
        split="train",
    )
    assert result.status == EvalStatus.INVARIANT_VIOLATION
    assert result.passed is False
    assert result.fitness is None


def test_timeout_status() -> None:
    evaluator = Evaluator(LocalSpawnBackend(default_timeout_s=2.0))
    t0 = time.perf_counter()
    result = evaluator.evaluate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(
            candidate_id="infinite_loop",
            source_code="def sort_candidate(arr):\n    while True:\n        pass\n",
        ),
        split="train",
        timeout_s=2.0,
    )
    elapsed = time.perf_counter() - t0
    assert result.status == EvalStatus.TIMEOUT
    assert result.passed is False
    assert result.fitness is None
    assert elapsed >= 1.8
    assert elapsed < 6.0


def test_worker_crash_status() -> None:
    evaluator = Evaluator()
    result = evaluator.evaluate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(
            candidate_id="hard_exit",
            source_code="import os\ndef sort_candidate(arr):\n    os._exit(1)\n",
        ),
        split="train",
    )
    assert result.status == EvalStatus.WORKER_CRASH
    assert result.passed is False
    assert result.fitness is None


def test_sandbox_error_statuses() -> None:
    evaluator = Evaluator()
    good_code = "def transform(x):\n    return x * 2 + 1\n"

    obj_err = evaluator.evaluate(
        BrokenObjectiveProblem(),
        CandidateArtifact(candidate_id="obj_err", source_code=good_code),
        split="train",
    )
    assert obj_err.status == EvalStatus.SANDBOX_ERROR
    assert obj_err.passed is False
    assert obj_err.fitness is None

    agg_err = evaluator.evaluate(
        BrokenAggregateProblem(),
        CandidateArtifact(candidate_id="agg_err", source_code=good_code),
        split="train",
    )
    assert agg_err.status == EvalStatus.SANDBOX_ERROR
    assert agg_err.passed is False
    assert agg_err.fitness is None

    unpicklable = evaluator.evaluate(
        DummyMathProblem(),
        CandidateArtifact(
            candidate_id="unpicklable",
            source_code=good_code,
            metadata={"bad": lambda x: x},
        ),
        split="train",
    )
    assert unpicklable.status == EvalStatus.SANDBOX_ERROR
    assert unpicklable.passed is False
    assert unpicklable.fitness is None

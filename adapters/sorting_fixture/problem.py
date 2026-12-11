"""ProblemSpec and SandboxProblem fixture wrapping the legacy QuickSort space."""

from __future__ import annotations

import ast
import json
import random
import statistics
import time
from dataclasses import replace
from typing import Any, Literal

from core.problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    DatasetCase,
    EvalStatus,
    EvaluationResult,
    ProblemSpec,
)
from sandbox.contracts import CandidateSample
from src.algorithm_candidate import AlgorithmConfig
from src.algorithm_evaluator import _get_algorithms
from src.algorithm_factory import AlgorithmFactory

_SPLIT_SEEDS: dict[Literal["train", "dev", "holdout"], int] = {
    "train": 202601,
    "dev": 202602,
    "holdout": 202603,
}


def _build_split_cases(
    split: Literal["train", "dev", "holdout"],
    seed: int,
) -> list[DatasetCase]:
    rng = random.Random(seed)
    split_index = {"train": 1, "dev": 2, "holdout": 3}[split]
    offset = split_index * 1000
    base_size = 64 + split_index * 4
    random_size = 128 + split_index * 8

    negatives_payload = (
        [rng.randint(-5000, -1) for _ in range(base_size // 2)]
        + [rng.randint(-1000, 1000) for _ in range(base_size - base_size // 2)]
    )
    rng.shuffle(negatives_payload)

    cases_spec: list[tuple[str, list[int]]] = [
        ("empty", []),
        ("single", [17 * split_index - 25]),
        ("sorted", list(range(offset, offset + base_size))),
        ("reverse", list(range(offset + base_size, offset, -1))),
        (
            "duplicates",
            [
                rng.choice([split_index, split_index + 1, split_index + 2, -split_index])
                for _ in range(base_size)
            ],
        ),
        ("negatives", negatives_payload),
        ("large_ints", [rng.randint(-(10**12), 10**12) for _ in range(base_size)]),
        ("random", [rng.randint(-100_000, 100_000) for _ in range(random_size)]),
    ]

    return [
        DatasetCase(
            case_id=f"{split}_{category}",
            split=split,
            category=category,
            payload=payload,
            metadata={"size": len(payload), "seed": seed},
        )
        for category, payload in cases_spec
    ]


def _export_quicksort_source(config: AlgorithmConfig, seed: int) -> str:
    return f'''import random

_PIVOT_STRATEGY = {json.dumps(config.pivot_strategy)}
_PARTITION_STRATEGY = {json.dumps(config.partition_strategy)}
_INSERTION_THRESHOLD = {int(config.insertion_threshold)}
_RECURSION_STRATEGY = {json.dumps(config.recursion_strategy)}
_SEED = {int(seed)}


def _insertion_sort_range(arr, low, high):
    for i in range(low + 1, high + 1):
        key = arr[i]
        j = i - 1
        while j >= low and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


def _choose_pivot(arr, low, high, rng):
    if _PIVOT_STRATEGY == "first":
        return low
    if _PIVOT_STRATEGY == "last":
        return high
    if _PIVOT_STRATEGY == "middle":
        return (low + high) // 2
    if _PIVOT_STRATEGY == "median_of_three":
        middle = (low + high) // 2
        candidates = [(arr[low], low), (arr[middle], middle), (arr[high], high)]
        candidates.sort(key=lambda item: item[0])
        return candidates[1][1]
    if _PIVOT_STRATEGY == "random":
        return rng.randint(low, high)
    raise ValueError(f"Unsupported pivot strategy: {{_PIVOT_STRATEGY}}")


def _partition_two_way(arr, low, high, rng):
    pivot_index = _choose_pivot(arr, low, high, rng)
    arr[pivot_index], arr[high] = arr[high], arr[pivot_index]
    pivot = arr[high]
    boundary = low
    for current in range(low, high):
        if arr[current] < pivot:
            arr[boundary], arr[current] = arr[current], arr[boundary]
            boundary += 1
    arr[boundary], arr[high] = arr[high], arr[boundary]
    return boundary, boundary


def _partition_three_way(arr, low, high, rng):
    pivot_index = _choose_pivot(arr, low, high, rng)
    pivot = arr[pivot_index]
    lt, current, gt = low, low, high
    while current <= gt:
        if arr[current] < pivot:
            arr[lt], arr[current] = arr[current], arr[lt]
            lt += 1
            current += 1
        elif arr[current] > pivot:
            arr[current], arr[gt] = arr[gt], arr[current]
            gt -= 1
        else:
            current += 1
    return lt, gt


def _partition(arr, low, high, rng):
    if _PARTITION_STRATEGY == "two_way":
        return _partition_two_way(arr, low, high, rng)
    if _PARTITION_STRATEGY == "three_way":
        return _partition_three_way(arr, low, high, rng)
    raise ValueError("Unsupported partition strategy.")


def _sort_smaller_side_first(arr, rng):
    def sort_range(low, high):
        while low < high:
            current_size = high - low + 1
            if _INSERTION_THRESHOLD > 0 and current_size <= _INSERTION_THRESHOLD:
                _insertion_sort_range(arr, low, high)
                return
            lt, gt = _partition(arr, low, high, rng)
            left = (low, lt - 1)
            right = (gt + 1, high)
            if (left[1] - left[0] + 1) < (right[1] - right[0] + 1):
                if (left[1] - left[0] + 1) > 1:
                    sort_range(*left)
                low, high = right
            else:
                if (right[1] - right[0] + 1) > 1:
                    sort_range(*right)
                low, high = left

    sort_range(0, len(arr) - 1)


def _sort_explicit_stack(arr, rng):
    if len(arr) <= 1:
        return
    stack = [(0, len(arr) - 1)]
    while stack:
        low, high = stack.pop()
        if low >= high:
            continue
        current_size = high - low + 1
        if _INSERTION_THRESHOLD > 0 and current_size <= _INSERTION_THRESHOLD:
            _insertion_sort_range(arr, low, high)
            continue
        lt, gt = _partition(arr, low, high, rng)
        left = (low, lt - 1)
        right = (gt + 1, high)
        if left[0] < left[1]:
            stack.append(left)
        if right[0] < right[1]:
            stack.append(right)


def candidate_main(data):
    if not isinstance(data, list):
        raise TypeError("Candidate input must be a list.")
    arr = data.copy()
    if len(arr) <= 1:
        return arr
    rng = random.Random(_SEED)
    if _RECURSION_STRATEGY == "smaller_side_first":
        _sort_smaller_side_first(arr, rng)
    elif _RECURSION_STRATEGY == "explicit_stack":
        _sort_explicit_stack(arr, rng)
    else:
        raise ValueError("Unsupported recursion strategy.")
    return arr
'''


class SortingFixtureProblem(ProblemSpec):
    """Regression fixture wrapping AlgorithmFactory and Python sorted baseline."""

    def __init__(self, repeats: int = 3) -> None:
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        self.repeats = repeats
        cases: list[DatasetCase] = []
        for split in ("train", "dev", "holdout"):
            cases.extend(_build_split_cases(split, _SPLIT_SEEDS[split]))
        self._cases: tuple[DatasetCase, ...] = tuple(cases)

    @property
    def name(self) -> str:
        return "sorting_fixture"

    def get_cases(
        self, split: Literal["train", "dev", "holdout"] | None = None
    ) -> list[DatasetCase]:
        if split is None:
            return list(self._cases)
        return [case for case in self._cases if case.split == split]

    def export_candidate(self, artifact: CandidateArtifact) -> str:
        if artifact.source_code is not None:
            candidate_source = artifact.source_code
            tree = ast.parse(candidate_source)
            functions = {
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            if "candidate_main" in functions:
                return candidate_source
            if "sort_candidate" in functions:
                return (
                    candidate_source.rstrip()
                    + "\n\ndef candidate_main(input_data):\n"
                    + "    return sort_candidate(input_data)\n"
                )
            raise ValueError(
                "Source must define candidate_main(data) or sort_candidate(data)."
            )
        if "baseline" in artifact.config:
            baseline_name = artifact.config["baseline"]
            if baseline_name == "Python sorted":
                return (
                    "def candidate_main(input_data):\n"
                    "    if not isinstance(input_data, list):\n"
                    "        raise TypeError('Input must be a list.')\n"
                    "    return sorted(input_data)\n"
                )
            raise ValueError(f"Unsupported sandbox baseline: {baseline_name}")
        config = AlgorithmConfig.from_dict(artifact.config)
        seed = int(artifact.metadata.get("seed", 42))
        return _export_quicksort_source(config, seed)

    def make_candidate_input(self, case: DatasetCase) -> list[int]:
        return list(case.payload)

    def evaluate_candidate_outputs(
        self, case: DatasetCase, samples: list[CandidateSample]
    ) -> CaseEvaluation:
        if not samples:
            return CaseEvaluation(
                case_id=case.case_id, split=case.split, category=case.category,
                status=EvalStatus.SANDBOX_ERROR, passed=False, detail="No candidate samples returned.",
            )
        original = list(case.payload)
        expected = sorted(original)
        for sample in samples:
            if sample.input_after != original:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.INVARIANT_VIOLATION, passed=False,
                    detail="Candidate mutated input list in place.",
                )
            if not isinstance(sample.output, list) or sample.output != expected:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL, passed=False,
                    detail="Candidate returned incorrect output.",
                )
        timings_ms = [float(s.elapsed_ms) for s in samples]
        median_ms = statistics.median(timings_ms)
        return CaseEvaluation(
            case_id=case.case_id, split=case.split, category=case.category,
            status=EvalStatus.PASS, passed=True, objective=-median_ms, elapsed_ms=median_ms,
            metrics={
                "median_ms": median_ms,
                "min_ms": min(timings_ms),
                "max_ms": max(timings_ms),
                "size": len(original),
            },
        )

    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        if artifact.source_code is not None:
            compiled = compile(artifact.source_code, f"<{artifact.candidate_id}>", "exec")
            namespace: dict[str, Any] = {}
            exec(compiled, namespace, namespace)
            candidate_fn = namespace.get("sort_candidate")
            if not callable(candidate_fn):
                raise ValueError("Source candidate must define a callable 'sort_candidate(data)'.")
            return candidate_fn
        if "baseline" in artifact.config:
            baseline_name = artifact.config["baseline"]
            algorithms = _get_algorithms()
            if baseline_name not in algorithms:
                raise ValueError(f"Unknown baseline algorithm: {baseline_name}")
            return algorithms[baseline_name]
        config = AlgorithmConfig.from_dict(artifact.config)
        seed = int(artifact.metadata.get("seed", 42))
        return AlgorithmFactory().build(config, seed=seed)

    def evaluate_case(self, executable: Any, case: DatasetCase) -> CaseEvaluation:
        original = list(case.payload)
        expected = sorted(original)
        timings_ms: list[float] = []
        for _ in range(self.repeats):
            working = list(original)
            start = time.perf_counter()
            try:
                output = executable(working)
            except Exception as exc:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL, passed=False,
                    detail=f"Candidate runtime error: {type(exc).__name__}: {exc}",
                )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if working != original:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.INVARIANT_VIOLATION, passed=False,
                    detail="Candidate mutated input list in place.",
                )
            if not isinstance(output, list) or output != expected:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL, passed=False,
                    detail="Candidate returned incorrect output.",
                )
            timings_ms.append(elapsed_ms)
        median_ms = statistics.median(timings_ms)
        return CaseEvaluation(
            case_id=case.case_id, split=case.split, category=case.category,
            status=EvalStatus.PASS, passed=True, objective=-median_ms, elapsed_ms=median_ms,
            metrics={"median_ms": median_ms, "min_ms": min(timings_ms), "max_ms": max(timings_ms), "size": len(original)},
        )

    def compute_case_objective(self, case_eval: CaseEvaluation, case: DatasetCase) -> float | None:
        del case
        if not case_eval.passed or case_eval.elapsed_ms is None:
            return None
        return -float(case_eval.elapsed_ms)

    def aggregate_report(
        self, artifact: CandidateArtifact, case_results: list[CaseEvaluation], total_elapsed_ms: float
    ) -> EvaluationResult:
        base = super().aggregate_report(artifact, case_results, total_elapsed_ms)
        case_times = [c.elapsed_ms for c in case_results if c.elapsed_ms is not None]
        summary_metrics = {
            "num_cases": len(case_results),
            "passed_cases": sum(1 for c in case_results if c.passed),
            "mean_case_ms": statistics.mean(case_times) if case_times else None,
            "median_case_ms": statistics.median(case_times) if case_times else None,
        }
        return replace(base, summary_metrics=summary_metrics)
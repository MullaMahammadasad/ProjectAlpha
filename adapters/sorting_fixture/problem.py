"""ProblemSpec regression fixture wrapping the legacy QuickSort space."""

from __future__ import annotations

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

    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        if artifact.source_code is not None:
            # Controlled fixture execution only; Phase 3 adds Docker OS isolation.
            compiled = compile(
                artifact.source_code, f"<{artifact.candidate_id}>", "exec"
            )
            namespace: dict[str, Any] = {}
            exec(compiled, namespace, namespace)
            candidate_fn = namespace.get("sort_candidate")
            if not callable(candidate_fn):
                raise ValueError(
                    "Source candidate must define a callable 'sort_candidate(data)'."
                )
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
                    case_id=case.case_id,
                    split=case.split,
                    category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL,
                    passed=False,
                    objective=None,
                    detail=f"Candidate runtime error: {type(exc).__name__}: {exc}",
                )
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            if working != original:
                return CaseEvaluation(
                    case_id=case.case_id,
                    split=case.split,
                    category=case.category,
                    status=EvalStatus.INVARIANT_VIOLATION,
                    passed=False,
                    objective=None,
                    detail="Candidate mutated input list in place.",
                )

            if not isinstance(output, list) or output != expected:
                return CaseEvaluation(
                    case_id=case.case_id,
                    split=case.split,
                    category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL,
                    passed=False,
                    objective=None,
                    detail="Candidate returned incorrect output.",
                )

            timings_ms.append(elapsed_ms)

        median_ms = statistics.median(timings_ms)
        return CaseEvaluation(
            case_id=case.case_id,
            split=case.split,
            category=case.category,
            status=EvalStatus.PASS,
            passed=True,
            objective=-median_ms,
            elapsed_ms=median_ms,
            metrics={
                "median_ms": median_ms,
                "min_ms": min(timings_ms),
                "max_ms": max(timings_ms),
                "size": len(original),
            },
        )

    def compute_case_objective(
        self, case_eval: CaseEvaluation, case: DatasetCase
    ) -> float | None:
        del case
        if not case_eval.passed or case_eval.elapsed_ms is None:
            return None
        return -float(case_eval.elapsed_ms)

    def aggregate_report(
        self,
        artifact: CandidateArtifact,
        case_results: list[CaseEvaluation],
        total_elapsed_ms: float,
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

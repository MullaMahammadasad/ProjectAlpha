"""Trusted host-side adapter for variable-radius 26-circle packing in [0, 1]^2."""

from __future__ import annotations

import ast
import math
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

N_CIRCLES = 26
PACKING_TOLERANCE = 1e-9
REFERENCE_SUM = 2.635

CIRCLE_PACKING_SCAFFOLD = '''"""Baseline 26-circle packing in the unit square."""


def candidate_main(input_data):
    """Return 26 non-overlapping [x, y, radius] circles inside [0, 1]^2."""
    n = int(input_data.get("n", 26))
    cols, rows = 5, 6
    r = 0.08
    circles = []
    for idx in range(n):
        c = idx % cols
        row = idx // cols
        x = (c + 0.5) / cols
        y = (row + 0.5) / rows
        circles.append([x, y, r])
    return circles
'''

_SPLIT_SEEDS: dict[str, tuple[int, ...]] = {
    "train": (101, 102),
    "dev": (201, 202),
    "holdout": (301, 302, 303),
}


def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _extract_triples(output: Any) -> tuple[bool, str, list[Any]]:
    if isinstance(output, (list, tuple)):
        return True, "", list(output)
    if isinstance(output, dict) and "centers" in output and "radii" in output:
        centers, radii = output["centers"], output["radii"]
        if not isinstance(centers, (list, tuple)) or not isinstance(radii, (list, tuple)):
            return False, "centers and radii must be sequences.", []
        if len(centers) != len(radii):
            return False, "centers and radii lengths must match.", []
        triples: list[Any] = []
        for idx, (center, radius) in enumerate(zip(centers, radii)):
            if not isinstance(center, (list, tuple)) or len(center) != 2:
                return False, f"center {idx} must be [x, y].", []
            triples.append([center[0], center[1], radius])
        return True, "", triples
    return False, "Output must be a list of [x, y, radius] triples or a centers/radii dictionary.", []


def verify_circle_packing(
    output: Any,
    *,
    n_circles: int = N_CIRCLES,
    tol: float = PACKING_TOLERANCE,
) -> tuple[bool, str, float | None, dict[str, Any]]:
    """Validate finite, positive-radius circles inside [0, 1]^2."""
    if not _is_real_number(tol) or tol < 0.0:
        return False, "tol must be a finite non-negative real number.", None, {}
    if not isinstance(n_circles, int) or isinstance(n_circles, bool) or n_circles < 1:
        return False, "n_circles must be a positive integer.", None, {}

    ok, err, items = _extract_triples(output)
    if not ok:
        return False, err, None, {}
    if len(items) != n_circles:
        return False, f"Expected exactly {n_circles} circles; got {len(items)}.", None, {}

    circles: list[tuple[float, float, float]] = []
    min_wall = float("inf")
    for idx, item in enumerate(items):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return False, f"Circle {idx} must be an [x, y, radius] triple.", None, {}
        x_raw, y_raw, r_raw = item
        if not (_is_real_number(x_raw) and _is_real_number(y_raw) and _is_real_number(r_raw)):
            return False, f"Circle {idx} contains a non-numeric, bool, or non-finite value.", None, {}
        x, y, r = float(x_raw), float(y_raw), float(r_raw)
        if r <= 0.0:
            return False, f"Circle {idx} has non-positive radius {r}.", None, {}
        wall = min(x - r, 1.0 - (x + r), y - r, 1.0 - (y + r))
        if wall < -tol:
            return False, f"Circle {idx} violates [0, 1]^2 boundary (margin={wall:.3e}).", None, {}
        min_wall = min(min_wall, wall)
        circles.append((x, y, r))

    pair_checks = 0
    min_gap = float("inf")
    for i in range(n_circles):
        xi, yi, ri = circles[i]
        for j in range(i + 1, n_circles):
            xj, yj, rj = circles[j]
            pair_checks += 1
            gap = math.hypot(xi - xj, yi - yj) - (ri + rj)
            if gap < -tol:
                return False, f"Circles {i} and {j} overlap (gap={gap:.3e}).", None, {"pair_checks": pair_checks}
            min_gap = min(min_gap, gap)

    radius_sum = math.fsum(r for _, _, r in circles)
    if not math.isfinite(radius_sum):
        return False, "Objective radius_sum is non-finite.", None, {}

    return (
        True,
        "",
        radius_sum,
        {
            "n_circles": n_circles,
            "pair_checks": pair_checks,
            "radius_sum": radius_sum,
            "min_gap": min_gap,
            "min_wall_margin": min_wall,
            "tol": tol,
        },
    )


class CirclePackingProblem(ProblemSpec):
    """Host-trusted benchmark for 26 circles in [0, 1]^2.

    train/dev/holdout are disjoint optimizer initialization seeds on the
    same [0, 1]^2 geometry, not distinct geometric instances.
    """

    def __init__(self, repeats: int = 1, tol: float = PACKING_TOLERANCE) -> None:
        if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
            raise ValueError("repeats must be a positive integer.")
        if not _is_real_number(tol) or tol < 0.0:
            raise ValueError("tol must be finite and >= 0.")
        self.n_circles = N_CIRCLES
        self.repeats = repeats
        self.tol = float(tol)
        self._cases: tuple[DatasetCase, ...] = tuple(
            DatasetCase(
                case_id=f"{split}_{idx + 1:02d}",
                split=split,
                category="circle_packing_26",
                payload={"n": N_CIRCLES, "seed": seed},
                metadata={"n": N_CIRCLES, "seed": seed},
            )
            for split, seeds in _SPLIT_SEEDS.items()
            for idx, seed in enumerate(seeds)
        )

    @property
    def name(self) -> str:
        return "circle_packing_26"

    def get_cases(self, split: Literal["train", "dev", "holdout"] | None = None) -> list[DatasetCase]:
        if split is None:
            return list(self._cases)
        if split not in _SPLIT_SEEDS:
            raise ValueError(f"Unknown split: {split!r}")
        return [c for c in self._cases if c.split == split]

    def export_candidate(self, artifact: CandidateArtifact) -> str:
        if not artifact.source_code:
            raise ValueError("Circle-packing candidates require source_code.")
        tree = ast.parse(artifact.source_code)
        entries = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "candidate_main"
        ]
        if len(entries) != 1 or isinstance(entries[0], ast.AsyncFunctionDef):
            raise ValueError("Source must define exactly one synchronous candidate_main(input_data).")
        return artifact.source_code

    def make_candidate_input(self, case: DatasetCase) -> dict[str, int]:
        return {"n": N_CIRCLES, "seed": int(case.payload["seed"])}

    def evaluate_candidate_outputs(self, case: DatasetCase, samples: list[CandidateSample]) -> CaseEvaluation:
        if not samples:
            return CaseEvaluation(
                case_id=case.case_id, split=case.split, category=case.category,
                status=EvalStatus.SANDBOX_ERROR, passed=False, detail="No candidate samples returned.",
            )
        expected_input = self.make_candidate_input(case)
        objectives: list[float] = []
        timings: list[float] = []
        last_metrics: dict[str, Any] = {}
        for idx, sample in enumerate(samples):
            if sample.input_after != expected_input:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.INVARIANT_VIOLATION, passed=False,
                    detail=f"Candidate mutated input in sample {idx}.",
                )
            ok, detail, objective, metrics = verify_circle_packing(sample.output, n_circles=N_CIRCLES, tol=self.tol)
            if not ok:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL, passed=False, detail=detail,
                    metrics={"sample_index": idx, **metrics},
                )
            if not _is_real_number(sample.elapsed_ms) or sample.elapsed_ms < 0:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.SANDBOX_ERROR, passed=False, detail="Invalid candidate elapsed_ms.",
                )
            assert objective is not None
            objectives.append(objective)
            timings.append(float(sample.elapsed_ms))
            last_metrics = metrics
        med_obj, med_ms = statistics.median(objectives), statistics.median(timings)
        return CaseEvaluation(
            case_id=case.case_id, split=case.split, category=case.category,
            status=EvalStatus.PASS, passed=True, objective=med_obj, elapsed_ms=med_ms,
            metrics={**last_metrics, "radius_sum": med_obj, "median_ms": med_ms, "samples": len(samples)},
        )

    def compute_case_objective(self, case_eval: CaseEvaluation, case: DatasetCase) -> float | None:
        del case
        return float(case_eval.objective) if case_eval.passed and _is_real_number(case_eval.objective) else None

    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        source = self.export_candidate(artifact)
        ns: dict[str, Any] = {}
        exec(compile(source, f"<{artifact.candidate_id}>", "exec"), ns, ns)
        fn = ns.get("candidate_main")
        if not callable(fn):
            raise ValueError("candidate_main is not callable.")
        return fn

    def evaluate_case(self, executable: Any, case: DatasetCase) -> CaseEvaluation:
        samples: list[CandidateSample] = []

        for _ in range(self.repeats):
            payload = self.make_candidate_input(case)
            start = time.perf_counter()

            try:
                output = executable(payload)
            except Exception as exc:
                return CaseEvaluation(
                    case_id=case.case_id,
                    split=case.split,
                    category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL,
                    passed=False,
                    detail=f"Runtime error: {type(exc).__name__}: {exc}",
                )

            elapsed_ms = (time.perf_counter() - start) * 1000.0

            samples.append(
                CandidateSample(
                    output=output,
                    input_after=payload,
                    elapsed_ms=elapsed_ms,
                )
            )

        return self.evaluate_candidate_outputs(case, samples)

    def aggregate_report(
        self, artifact: CandidateArtifact, case_results: list[CaseEvaluation], total_elapsed_ms: float
    ) -> EvaluationResult:
        base = super().aggregate_report(artifact, case_results, total_elapsed_ms)
        sums = [float(c.objective) for c in case_results if c.passed and c.objective is not None]
        med = statistics.median(sums) if sums else None
        return replace(
            base,
            summary_metrics={
                "num_cases": len(case_results),
                "passed_cases": sum(1 for c in case_results if c.passed),
                "mean_radius_sum": statistics.mean(sums) if sums else None,
                "median_radius_sum": med,
                "best_radius_sum": max(sums) if sums else None,
                "reference_ratio": (med / REFERENCE_SUM) if med is not None else None,
                "total_elapsed_ms": total_elapsed_ms,
            },
        )
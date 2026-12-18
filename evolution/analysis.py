"""Statistical comparisons, bootstrap CIs, edit classification, and cycling telemetry."""

from __future__ import annotations

import ast
import difflib
import math
import random
import statistics
from typing import Any, Literal, Sequence

from archive import ArchivedProgram


def best_so_far_curve(
    history: Sequence[float | None],
) -> list[float | None]:
    curve: list[float | None] = []
    best: float | None = None

    for val in history:
        if val is not None:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(
                    "History values must be finite numbers or None."
                )

            numeric = float(val)
            best = numeric if best is None else max(best, numeric)

        curve.append(best)

    return curve


def _percentile(
    sorted_vals: Sequence[float],
    q: float,
) -> float:
    if not sorted_vals:
        raise ValueError(
            "Cannot compute percentile of empty sequence."
        )

    if (
        isinstance(q, bool)
        or not isinstance(q, (int, float))
        or not math.isfinite(float(q))
        or not 0.0 <= float(q) <= 1.0
    ):
        raise ValueError("q must be finite and in [0, 1].")

    if len(sorted_vals) == 1:
        return float(sorted_vals[0])

    pos = float(q) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))

    if lo == hi:
        return float(sorted_vals[lo])

    frac = pos - lo

    return float(
        sorted_vals[lo] * (1.0 - frac)
        + sorted_vals[hi] * frac
    )


def _validate_bootstrap_parameters(
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    stat_fn: str | None = None,
) -> None:
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be a positive integer.")

    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not 0.0 < float(alpha) < 1.0
    ):
        raise ValueError("alpha must be finite and in (0, 1).")

    if type(seed) is not int:
        raise ValueError("seed must be an integer.")

    if stat_fn is not None and stat_fn not in ("mean", "median"):
        raise ValueError("stat_fn must be 'mean' or 'median'.")


def _finite_values(
    values: Sequence[float],
    *,
    label: str,
) -> list[float]:
    if not values:
        raise ValueError(
            f"{label} requires at least one value."
        )

    result: list[float] = []

    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(
                f"{label} values must be finite numbers."
            )

        result.append(float(value))

    return result


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stat_fn: str = "mean",
) -> dict[str, float]:
    """Non-parametric percentile bootstrap confidence interval."""

    _validate_bootstrap_parameters(
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        stat_fn=stat_fn,
    )

    vals = _finite_values(
        values,
        label="bootstrap_ci",
    )

    fn = (
        statistics.median
        if stat_fn == "median"
        else statistics.mean
    )

    rng = random.Random(seed)
    n = len(vals)

    boots = sorted(
        fn(
            [vals[rng.randrange(n)] for _ in range(n)]
        )
        for _ in range(n_boot)
    )

    return {
        "estimate": float(fn(vals)),
        "ci_low": _percentile(boots, alpha / 2.0),
        "ci_high": _percentile(boots, 1.0 - alpha / 2.0),
    }


def paired_bootstrap_ci(
    arm_c: Sequence[float],
    arm_a: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap of C-A differences plus marginal median CIs."""

    _validate_bootstrap_parameters(
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )

    if len(arm_c) != len(arm_a) or not arm_c:
        raise ValueError(
            "Paired bootstrap requires equal, non-empty sequences."
        )

    c_values = _finite_values(
        arm_c,
        label="arm_c",
    )

    a_values = _finite_values(
        arm_a,
        label="arm_a",
    )

    diffs = [
        c - a
        for c, a in zip(c_values, a_values)
    ]

    diff_ci = bootstrap_ci(
        diffs,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
        stat_fn="mean",
    )

    c_ci = bootstrap_ci(
        c_values,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed + 1,
        stat_fn="median",
    )

    a_ci = bootstrap_ci(
        a_values,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed + 2,
        stat_fn="median",
    )

    return {
        "n_pairs": len(diffs),
        "mean_diff": diff_ci["estimate"],
        "median_diff": float(statistics.median(diffs)),
        "diff_ci_low": diff_ci["ci_low"],
        "diff_ci_high": diff_ci["ci_high"],
        "paired_positive_ci": diff_ci["ci_low"] > 0.0,
        "arm_c_median_ci": c_ci,
        "arm_a_median_ci": a_ci,
        "non_overlapping_marginal_ci": (
            c_ci["ci_low"] > a_ci["ci_high"]
        ),
    }


class _ConstNormalizer(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if (
            isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return ast.copy_location(
                ast.Constant(value="__NUM__"),
                node,
            )

        return node


def classify_edit(
    parent_source: str,
    child_source: str,
) -> Literal["unchanged", "constant_only", "structural"]:
    """Classify AST edits without relying on textual formatting."""

    try:
        p_tree = ast.parse(parent_source)
        c_tree = ast.parse(child_source)
    except SyntaxError:
        return "structural"

    if ast.dump(p_tree) == ast.dump(c_tree):
        return "unchanged"

    normalized_parent = _ConstNormalizer().visit(p_tree)
    normalized_child = _ConstNormalizer().visit(c_tree)

    if (
        ast.dump(normalized_parent)
        == ast.dump(normalized_child)
    ):
        return "constant_only"

    return "structural"


def compute_cycling_rate(
    ast_hashes: Sequence[str],
) -> float:
    """Fraction of proposals that repeat a previously seen AST hash."""

    if not ast_hashes:
        return 0.0

    if any(
        not isinstance(value, str) or not value
        for value in ast_hashes
    ):
        raise ValueError(
            "AST hashes must be non-empty strings."
        )

    seen: set[str] = set()
    repeats = 0

    for digest in ast_hashes:
        if digest in seen:
            repeats += 1
        else:
            seen.add(digest)

    return repeats / len(ast_hashes)


def summarize_lineage_edits(
    programs: Sequence[ArchivedProgram],
) -> dict[str, Any]:
    by_id = {
        program.program_id: program
        for program in programs
    }

    counts = {
        "unchanged": 0,
        "constant_only": 0,
        "structural": 0,
    }

    for program in programs:
        if (
            program.parent_id
            and program.parent_id in by_id
        ):
            edit_type = classify_edit(
                by_id[program.parent_id].source_code,
                program.source_code,
            )

            counts[edit_type] += 1

    total = sum(counts.values())

    return {
        **counts,
        "total_transitions": total,
        "structural_fraction": (
            counts["structural"] / total
            if total
            else 0.0
        ),
    }


def unified_diff(
    parent_source: str,
    child_source: str,
    *,
    label: str = "candidate.py",
) -> str:
    return "".join(
        difflib.unified_diff(
            parent_source.splitlines(keepends=True),
            child_source.splitlines(keepends=True),
            fromfile=f"parent/{label}",
            tofile=f"champion/{label}",
        )
    )
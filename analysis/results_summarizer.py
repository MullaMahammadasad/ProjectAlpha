"""Paired statistical summarizer for Project Alpha validation artifacts."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def percentile(sorted_vals: list[float], p: float) -> float:
    idx = p * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def stratified_bootstrap_ratio_ci(
    paired_by_pattern: dict[str, list[float]],
    n_boot: int = 10_000,
    seed: int = 20261210,
) -> tuple[float, float, float]:
    """Compute geometric mean and 95% CI via pattern-stratified bootstrap."""
    rng = random.Random(seed)
    patterns = list(paired_by_pattern.keys())
    all_ratios = [r for p in patterns for r in paired_by_pattern[p]]
    point_gmean = geometric_mean(all_ratios)

    boot_stats: list[float] = []
    for _ in range(n_boot):
        sample: list[float] = []
        for p in patterns:
            vals = paired_by_pattern[p]
            sample.extend(rng.choices(vals, k=len(vals)))
        boot_stats.append(geometric_mean(sample))

    boot_stats.sort()
    return point_gmean, percentile(boot_stats, 0.025), percentile(boot_stats, 0.975)


def pattern_bootstrap_ci(
    ratios: list[float],
    n_boot: int = 10_000,
    seed: int = 20261210,
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    point_med = statistics.median(ratios)
    boot_stats = sorted(
        statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(n_boot)
    )
    return point_med, percentile(boot_stats, 0.025), percentile(boot_stats, 0.975)


def summarize(json_path: Path, baseline: str) -> int:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    results = data["results"]
    if baseline not in results:
        raise KeyError(f"Baseline '{baseline}' not found in {list(results.keys())}")

    patterns: list[str] = data["patterns"]
    base_raw: dict[str, list[float]] = results[baseline]["raw_measurements_ms"]

    print(f"# {data.get('experiment', json_path.name)}")
    print(
        f"Seed: `{data.get('random_seed')}` | Size: `{data.get('dataset_size')}` | "
        f"Replicates/pattern: `{data.get('replicates')}` | Repeats: `{data.get('evaluation_repeats')}` | "
        f"Baseline: `{baseline}`\n"
    )

    print("## Overall Paired Slowdown vs. Baseline (25 Paired Datasets)")
    print("| Rank | Method | Type | Overall Median (ms) | Pattern Wins | Paired Slowdown GeoMean (95% CI) |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: |")

    for entry in data["ranking"]:
        name = entry["name"]
        info = results[name]
        if name == baseline:
            ci_str = "1.00x (baseline)"
        else:
            paired_by_pat: dict[str, list[float]] = {}
            for pat in patterns:
                cand_vals = info["raw_measurements_ms"][pat]
                ref_vals = base_raw[pat]
                paired_by_pat[pat] = [
                    c / max(r, 1e-12) for c, r in zip(cand_vals, ref_vals, strict=True)
                ]
            gmean, lo, hi = stratified_bootstrap_ratio_ci(paired_by_pat)
            ci_str = f"{gmean:.2f}x [{lo:.2f}x, {hi:.2f}x]"

        print(
            f"| {entry['rank']} | `{name}` | {info.get('type', 'baseline')} | "
            f"{entry['overall_median_ms']:.4f} | {entry['pattern_wins']}/{len(patterns)} | {ci_str} |"
        )

    print("\n## Per-Pattern Paired Median Slowdown vs. Baseline (95% Bootstrap CI)")
    header = "| Method | " + " | ".join(patterns) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in patterns) + " |"
    print(header)
    print(sep)

    for entry in data["ranking"]:
        name = entry["name"]
        if name == baseline:
            continue
        info = results[name]
        cells: list[str] = []
        for pat in patterns:
            ratios = [
                c / max(r, 1e-12)
                for c, r in zip(
                    info["raw_measurements_ms"][pat], base_raw[pat], strict=True
                )
            ]
            med, lo, hi = pattern_bootstrap_ci(ratios)
            cells.append(f"{med:.2f}x [{lo:.2f}, {hi:.2f}]")
        print(f"| `{name}` | " + " | ".join(cells) + " |")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/finalist_validation.json"),
        help="Path to finalist_validation.json",
    )
    parser.add_argument(
        "--baseline",
        default="Python sorted",
        help="Key name of baseline method in results",
    )
    args = parser.parse_args()
    return summarize(args.input, args.baseline)


if __name__ == "__main__":
    raise SystemExit(main())

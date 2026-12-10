
import json
import random
import statistics
import time
from pathlib import Path

from src.algorithm_candidate import generate_candidates
from src.algorithm_evaluator import AlgorithmEvaluator
from src.sorting_algorithms import (
    quick_sort_optimized,
    merge_sort,
)


DATA_DIR = Path("data")
RESULT_FILE = DATA_DIR / "exhaustive_validation_v2.json"

DATASET_SIZE = 1000
REPLICATES = 5
EVALUATION_REPEATS = 7
RANDOM_SEED = 20261209


def generate_datasets():
    """Generate independent reproducible datasets."""

    datasets = {}
    patterns = [
        "random",
        "sorted",
        "reverse",
        "nearly_sorted",
        "duplicates",
    ]

    for pattern_index, pattern in enumerate(patterns):
        pattern_data = []

        for replicate in range(REPLICATES):
            seed = (
                RANDOM_SEED
                + pattern_index * 10000
                + replicate
            )
            rng = random.Random(seed)

            if pattern == "random":
                data = [
                    rng.randint(-100000, 100000)
                    for _ in range(DATASET_SIZE)
                ]

            elif pattern == "sorted":
                data = sorted(
                    rng.randint(-100000, 100000)
                    for _ in range(DATASET_SIZE)
                )

            elif pattern == "reverse":
                data = sorted(
                    (
                        rng.randint(-100000, 100000)
                        for _ in range(DATASET_SIZE)
                    ),
                    reverse=True,
                )

            elif pattern == "nearly_sorted":
                data = sorted(
                    rng.randint(-100000, 100000)
                    for _ in range(DATASET_SIZE)
                )

                swaps = max(1, DATASET_SIZE // 100)

                for _ in range(swaps):
                    i = rng.randrange(DATASET_SIZE)
                    j = rng.randrange(DATASET_SIZE)
                    data[i], data[j] = data[j], data[i]

            else:
                data = [
                    rng.randint(0, 20)
                    for _ in range(DATASET_SIZE)
                ]

            pattern_data.append(data)

        datasets[pattern] = pattern_data

    return datasets


def benchmark_baseline(function, data, repeats):
    """Measure a trusted in-process baseline."""

    expected = sorted(data)

    function(data.copy())

    timings = []

    for _ in range(repeats):
        sample = data.copy()

        start = time.perf_counter_ns()
        result = function(sample)
        elapsed = time.perf_counter_ns() - start

        if result != expected:
            raise RuntimeError(
                f"Baseline {function.__name__} returned incorrect output"
            )

        if sample != data:
            raise RuntimeError(
                f"Baseline {function.__name__} modified its input"
            )

        timings.append(elapsed / 1_000_000_000)

    return statistics.median(timings)


def main():
    DATA_DIR.mkdir(exist_ok=True)

    print("\nPROJECT ALPHA - INDEPENDENT VALIDATION V2")
    print("=" * 60)

    candidates = generate_candidates()
    datasets = generate_datasets()

    evaluator = AlgorithmEvaluator(
        timeout_seconds=15,
        repeats=EVALUATION_REPEATS,
        max_input_size=20000,
    )

    # Randomize candidate evaluation order.
    order_rng = random.Random(RANDOM_SEED)
    order_rng.shuffle(candidates)

    baseline_results = {}
    candidate_results = []

    total_candidates = len(candidates)
    started = time.perf_counter()

    print(f"Candidates: {total_candidates}")
    print(f"Patterns: {len(datasets)}")
    print(f"Independent replicates: {REPLICATES}")
    print(f"Sorting size: {DATASET_SIZE}")
    print("\nBenchmarking baselines...")

    # Baselines are measured on exactly the same datasets.
    for pattern, samples in datasets.items():
        baseline_results[pattern] = {
            "sorted": [],
            "merge_sort": [],
            "quick_sort_optimized": [],
        }

        for data in samples:
            baseline_results[pattern]["sorted"].append(
                benchmark_baseline(sorted, data, EVALUATION_REPEATS)
            )

            baseline_results[pattern]["merge_sort"].append(
                benchmark_baseline(
                    merge_sort, data, EVALUATION_REPEATS
                )
            )

            baseline_results[pattern]["quick_sort_optimized"].append(
                benchmark_baseline(
                    quick_sort_optimized,
                    data,
                    EVALUATION_REPEATS,
                )
            )

    baseline_medians = {}

    for pattern, values in baseline_results.items():
        baseline_medians[pattern] = {
            name: statistics.median(times)
            for name, times in values.items()
        }

    print("Baselines complete.")
    print("\nEvaluating candidates...")

    for index, candidate in enumerate(candidates, start=1):
        pattern_results = {}
        all_times = []
        valid = True

        print(
            f"\nCandidate {index}/{total_candidates}: "
            f"{candidate.candidate_id[:12]}"
        )

        for pattern, samples in datasets.items():
            replicate_times = []

            for data in samples:
                result = evaluator.evaluate_candidate(candidate, data)

                if not result.passed:
                    valid = False
                    print(
                        f"  {pattern}: FAILED - "
                        f"{result.error or 'timeout or incorrect output'}"
                    )
                    break

                replicate_times.append(result.median_time_seconds)

            if len(replicate_times) != REPLICATES:
                pattern_results[pattern] = {
                    "passed": False
                }
                break

            pattern_median = statistics.median(replicate_times)
            all_times.append(pattern_median)

            pattern_results[pattern] = {
                "passed": True,
                "replicate_times_seconds": replicate_times,
                "median_time_seconds": pattern_median,
                "sorted_speedup": (
                    baseline_medians[pattern]["sorted"]
                    / pattern_median
                ),
            }

            print(
                f"  {pattern:15} "
                f"{pattern_median * 1000:.4f} ms"
            )

        overall_score = (
            statistics.median(all_times)
            if valid and len(all_times) == len(datasets)
            else None
        )

        candidate_results.append({
            "candidate_id": candidate.candidate_id,
            "config": candidate.config.to_dict(),
            "passed": valid,
            "overall_median_seconds": overall_score,
            "patterns": pattern_results,
        })

        print(
            "  Overall:",
            f"{overall_score * 1000:.4f} ms"
            if overall_score is not None
            else "INVALID",
        )

        # Preserve progress after every candidate.
        output = {
            "experiment": "Project Alpha Independent Validation V2",
            "seed": RANDOM_SEED,
            "dataset_size": DATASET_SIZE,
            "replicates": REPLICATES,
            "repeats": EVALUATION_REPEATS,
            "baseline_medians": baseline_medians,
            "baseline_raw_timings": baseline_results,
            "candidates": candidate_results,
        }

        RESULT_FILE.write_text(
            json.dumps(output, indent=4),
            encoding="utf-8",
        )

    elapsed = time.perf_counter() - started

    valid_results = [
        item for item in candidate_results
        if item["passed"]
    ]

    valid_results.sort(
        key=lambda item: item["overall_median_seconds"]
    )

    print("\n" + "=" * 60)
    print("INDEPENDENT VALIDATION COMPLETE")
    print("=" * 60)

    print(f"Candidates: {total_candidates}")
    print(f"Valid: {len(valid_results)}")
    print(f"Failed: {total_candidates - len(valid_results)}")
    print(f"Elapsed: {elapsed:.2f} seconds")

    print("\nBASELINE MEDIANS")
    for pattern, values in baseline_medians.items():
        print(f"\n{pattern}")

        for name, seconds in values.items():
            print(f"  {name:22} {seconds * 1000:.4f} ms")

    if valid_results:
        print("\nTOP 5 CANDIDATES")

        for rank, item in enumerate(valid_results[:5], start=1):
            print(
                f"\n{rank}. "
                f"{item['overall_median_seconds'] * 1000:.4f} ms"
            )
            print(f"   {item['config']}")

    print(f"\nSaved: {RESULT_FILE}")


if __name__ == "__main__":
    main()

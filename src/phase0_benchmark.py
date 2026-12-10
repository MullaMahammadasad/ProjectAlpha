
import csv
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from src.sorting_algorithms import (
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
    quick_sort_optimized,
)


DATASET_SIZES = [500, 1000, 2000]

DATASET_TYPES = [
    "random",
    "sorted",
    "reverse",
    "nearly_sorted",
    "duplicate_heavy",
]

BENCHMARK_REPEATS = 15

RESULTS_JSON = Path("data/phase0_benchmark_results.json")
RESULTS_CSV = Path("data/phase0_benchmark_results.csv")

LIST_ALGORITHMS = [
    "Bubble Sort",
    "Insertion Sort",
    "Merge Sort",
    "Quick Sort",
    "Optimized Quick Sort",
    "Python sorted (Timsort)",
    "NumPy sort (end-to-end)",
]


def create_dataset(size, dataset_type, rng):

    data = [
        rng.randint(-100000, 100000)
        for _ in range(size)
    ]

    if dataset_type == "random":
        return data

    if dataset_type == "sorted":
        return sorted(data)

    if dataset_type == "reverse":
        return sorted(data, reverse=True)

    if dataset_type == "nearly_sorted":

        data = sorted(data)

        swap_count = max(1, size // 20)

        for _ in range(swap_count):
            i = rng.randrange(size)
            j = rng.randrange(size)

            data[i], data[j] = data[j], data[i]

        return data

    if dataset_type == "duplicate_heavy":

        return [
            rng.randint(0, 10)
            for _ in range(size)
        ]

    raise ValueError(
        f"Unknown dataset type: {dataset_type}"
    )


def calculate_mad(values):

    median = statistics.median(values)

    deviations = [
        abs(value - median)
        for value in values
    ]

    return statistics.median(deviations)


def calculate_p90(values):

    ordered = sorted(values)

    index = math.ceil(0.90 * len(ordered)) - 1

    return ordered[max(0, index)]


def calculate_cv(values):

    mean = statistics.mean(values)

    if mean == 0:
        return 0.0

    return (
        statistics.stdev(values)
        / mean
        * 100
    )


def build_algorithms(data):

    numpy_array = np.asarray(
        data,
        dtype=np.int64
    )

    def numpy_sort_only(_data):

        return np.sort(
            numpy_array,
            kind="quicksort"
        )

    def numpy_end_to_end(values):

        array = np.asarray(
            values,
            dtype=np.int64
        )

        result = np.sort(
            array,
            kind="quicksort"
        )

        return result.tolist()

    algorithms = {
        "Bubble Sort": {
            "function": bubble_sort,
            "output_type": "list",
            "includes_conversion": False,
            "comparison_group": "list_input",
        },

        "Insertion Sort": {
            "function": insertion_sort,
            "output_type": "list",
            "includes_conversion": False,
            "comparison_group": "list_input",
        },

        "Merge Sort": {
            "function": merge_sort,
            "output_type": "list",
            "includes_conversion": False,
            "comparison_group": "list_input",
        },

        "Quick Sort": {
            "function": quick_sort,
            "output_type": "list",
            "includes_conversion": False,
            "comparison_group": "list_input",
        },

        "Optimized Quick Sort": {
            "function": quick_sort_optimized,
            "output_type": "list",
            "includes_conversion": False,
            "comparison_group": "list_input",
        },

        "Python sorted (Timsort)": {
            "function": sorted,
            "output_type": "list",
            "includes_conversion": False,
            "comparison_group": "list_input",
        },

        "NumPy sort (end-to-end)": {
            "function": numpy_end_to_end,
            "output_type": "list",
            "includes_conversion": True,
            "comparison_group": "list_input",
        },

        "NumPy sort (array only)": {
            "function": numpy_sort_only,
            "output_type": "numpy",
            "includes_conversion": False,
            "comparison_group": "array_input",
        },
    }

    return algorithms, numpy_array


def verify_result(
    result,
    expected_list,
    expected_array,
    output_type
):

    if output_type == "numpy":

        if not np.array_equal(
            result,
            expected_array
        ):
            raise ValueError(
                "NumPy algorithm produced incorrect output."
            )

    else:

        if result != expected_list:
            raise ValueError(
                "Sorting algorithm produced incorrect output."
            )


def benchmark_dataset(
    dataset_name,
    data,
    repeats,
    rng
):

    expected_list = sorted(data)

    expected_array = np.asarray(
        expected_list,
        dtype=np.int64
    )

    algorithms, numpy_array = build_algorithms(data)

    timings = {
        name: []
        for name in algorithms
    }

    original_data = data.copy()

    # ----------------------------------------
    # PHASE 1: WARM-UP
    # ----------------------------------------

    print("\nWarm-up...")

    warmup_order = list(algorithms.items())

    rng.shuffle(warmup_order)

    for name, specification in warmup_order:

        function = specification["function"]

        result = function(data)

        verify_result(
            result,
            expected_list,
            expected_array,
            specification["output_type"]
        )

        if data != original_data:
            raise ValueError(
                f"{name} modified the original input."
            )

    # ----------------------------------------
    # PHASE 2: RANDOMIZED BENCHMARKING
    # ----------------------------------------

    print("Benchmarking...")

    algorithm_items = list(algorithms.items())

    for repetition in range(repeats):

        execution_order = algorithm_items.copy()

        rng.shuffle(execution_order)

        for name, specification in execution_order:

            function = specification["function"]

            start = time.perf_counter_ns()

            result = function(data)

            elapsed_ns = time.perf_counter_ns() - start

            elapsed_seconds = elapsed_ns / 1_000_000_000

            # Correctness verification is outside the timer.
            verify_result(
                result,
                expected_list,
                expected_array,
                specification["output_type"]
            )

            if data != original_data:
                raise ValueError(
                    f"{name} modified the original input."
                )

            timings[name].append(elapsed_seconds)

    # ----------------------------------------
    # PHASE 3: STATISTICS
    # ----------------------------------------

    statistics_results = {}

    for name, values in timings.items():

        statistics_results[name] = {
            "median_seconds": statistics.median(values),
            "mean_seconds": statistics.mean(values),
            "stdev_seconds": statistics.stdev(values),
            "mad_seconds": calculate_mad(values),
            "p90_seconds": calculate_p90(values),
            "cv_percent": calculate_cv(values),
            "raw_timings_seconds": values,
        }

    # Separate comparable input interfaces.
    list_winner = min(
        LIST_ALGORITHMS,
        key=lambda name:
            statistics_results[name]["median_seconds"]
    )

    numpy_array_winner = "NumPy sort (array only)"

    numpy_array_time = statistics_results[
        numpy_array_winner
    ]["median_seconds"]

    # Regret relative to the best list-input algorithm.
    list_best_time = statistics_results[
        list_winner
    ]["median_seconds"]

    for name, result in statistics_results.items():

        result["regret_vs_list_best_percent"] = max(
            0.0,
            (
                result["median_seconds"] - list_best_time
            ) / list_best_time * 100
        )

    # All strategies together are useful as a secondary
    # diagnostic, but array-only NumPy is not an
    # apples-to-apples comparison with list-input methods.
    all_winner = min(
        statistics_results,
        key=lambda name:
            statistics_results[name]["median_seconds"]
    )

    return {
        "dataset": dataset_name,
        "size": len(data),
        "repetitions": repeats,
        "results": statistics_results,
        "best_list_algorithm": list_winner,
        "best_list_time_seconds": list_best_time,
        "numpy_array_time_seconds": numpy_array_time,
        "fastest_all_measurements": all_winner,
    }


def print_dataset_report(result):

    print("\n" + "=" * 85)

    print(
        f"DATASET: {result['dataset'].upper()} "
        f"| SIZE: {result['size']}"
    )

    print("=" * 85)

    print(
        f"{'Algorithm':28} | "
        f"{'Median ms':>10} | "
        f"{'MAD ms':>9} | "
        f"{'P90 ms':>9} | "
        f"{'CV %':>8} | "
        f"{'Regret %':>9}"
    )

    print("-" * 105)

    results = result["results"]

    ordered = sorted(
        results.items(),
        key=lambda item: item[1]["median_seconds"]
    )

    for name, metrics in ordered:

        print(
            f"{name:28} | "
            f"{metrics['median_seconds'] * 1000:10.4f} | "
            f"{metrics['mad_seconds'] * 1000:9.4f} | "
            f"{metrics['p90_seconds'] * 1000:9.4f} | "
            f"{metrics['cv_percent']:8.2f} | "
            f"{metrics['regret_vs_list_best_percent']:9.2f}"
        )

    print("-" * 105)

    print(
        "Fastest list-input algorithm: "
        f"{result['best_list_algorithm']}"
    )

    print(
        "NumPy preconverted-array time: "
        f"{result['numpy_array_time_seconds'] * 1000:.4f} ms"
    )

    print(
        "Fastest raw measurement (not necessarily comparable): "
        f"{result['fastest_all_measurements']}"
    )


def save_results(all_results):

    RESULTS_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = {
        "project": "Project Alpha",
        "experiment": "Phase 0 Baseline Benchmark",
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "dataset_sizes": DATASET_SIZES,
        "dataset_types": DATASET_TYPES,
        "benchmark_repetitions": BENCHMARK_REPEATS,
        "timing_method": "Median of randomized repeated measurements",
        "warmup_runs": 1,
        "results": all_results,
    }

    with open(
        RESULTS_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    with open(
        RESULTS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "dataset",
            "size",
            "algorithm",
            "median_ms",
            "mean_ms",
            "stdev_ms",
            "mad_ms",
            "p90_ms",
            "cv_percent",
            "regret_vs_list_best_percent",
            "comparison_group",
        ])

        for result in all_results:

            for name, metrics in result["results"].items():

                group = (
                    "array_input"
                    if name == "NumPy sort (array only)"
                    else "list_input"
                )

                writer.writerow([
                    result["dataset"],
                    result["size"],
                    name,
                    metrics["median_seconds"] * 1000,
                    metrics["mean_seconds"] * 1000,
                    metrics["stdev_seconds"] * 1000,
                    metrics["mad_seconds"] * 1000,
                    metrics["p90_seconds"] * 1000,
                    metrics["cv_percent"],
                    metrics["regret_vs_list_best_percent"],
                    group,
                ])

    print("\nRESULTS SAVED")
    print(f"JSON: {RESULTS_JSON}")
    print(f"CSV:  {RESULTS_CSV}")


def main():

    print("\nPROJECT ALPHA - PHASE 0 BASELINE BENCHMARK")
    print("=" * 85)

    print(f"Python version: {sys.version.split()[0]}")
    print(f"NumPy version: {np.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")

    print(f"Dataset sizes: {DATASET_SIZES}")
    print(f"Dataset types: {DATASET_TYPES}")
    print(f"Benchmark repetitions: {BENCHMARK_REPEATS}")

    print("\nAlgorithms:")
    print("- Five existing Python sorting implementations")
    print("- Python sorted()")
    print("- NumPy sort including conversion")
    print("- NumPy sort with preconverted array")

    print("\nStarting experiment...")

    all_results = []

    for type_index, dataset_type in enumerate(DATASET_TYPES):

        for size in DATASET_SIZES:

            dataset_seed = (
                20261209
                + type_index * 100000
                + size
            )

            dataset_rng = random.Random(dataset_seed)

            data = create_dataset(
                size,
                dataset_type,
                dataset_rng
            )

            benchmark_rng = random.Random(
                dataset_seed + 999
            )

            print(
                f"\nPreparing {dataset_type}, "
                f"size {size}..."
            )

            result = benchmark_dataset(
                dataset_type,
                data,
                BENCHMARK_REPEATS,
                benchmark_rng
            )

            print_dataset_report(result)

            all_results.append(result)

    # ----------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------

    print("\n\nPHASE 0 SUMMARY")
    print("=" * 85)

    print(
        f"{'Dataset':18} | "
        f"{'Size':6} | "
        f"{'Best list-input algorithm':28} | "
        f"{'Median ms':>10}"
    )

    print("-" * 85)

    for result in all_results:

        print(
            f"{result['dataset']:18} | "
            f"{result['size']:6} | "
            f"{result['best_list_algorithm']:28} | "
            f"{result['best_list_time_seconds'] * 1000:10.4f}"
        )

    save_results(all_results)

    print("\nPHASE 0 BENCHMARK COMPLETED")
    print("=" * 85)

    print(
        "All candidates passed correctness verification "
        "during the measured runs."
    )

    print(
        "Original input preservation was checked."
    )

    print(
        "NumPy array-only timings are reported separately "
        "from list-input comparisons."
    )


if __name__ == "__main__":
    main()

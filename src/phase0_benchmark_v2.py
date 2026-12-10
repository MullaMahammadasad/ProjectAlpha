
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

INDEPENDENT_DATASETS = 10

BATCHES_PER_DATASET = 5
TARGET_BATCH_SECONDS = 0.006
MAX_BATCH_REPEATS = 50000

BOOTSTRAP_SAMPLES = 2000

LIST_ALGORITHMS = [
    "Bubble Sort",
    "Insertion Sort",
    "Merge Sort",
    "Quick Sort",
    "Optimized Quick Sort",
    "Python sorted (Timsort)",
    "NumPy sort (end-to-end)",
]

ARRAY_ALGORITHM = "NumPy sort (array only)"

OUTPUT_JSON = Path("data/phase0_v2_results.json")
OUTPUT_CSV = Path("data/phase0_v2_results.csv")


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


def create_algorithms(data):

    numpy_array = np.asarray(
        data,
        dtype=np.int64
    )

    def numpy_end_to_end(values):

        array = np.asarray(
            values,
            dtype=np.int64
        )

        return np.sort(
            array,
            kind="quicksort"
        ).tolist()

    def numpy_array_only(_data):

        return np.sort(
            numpy_array,
            kind="quicksort"
        )

    return {
        "Bubble Sort": (
            bubble_sort,
            "list"
        ),

        "Insertion Sort": (
            insertion_sort,
            "list"
        ),

        "Merge Sort": (
            merge_sort,
            "list"
        ),

        "Quick Sort": (
            quick_sort,
            "list"
        ),

        "Optimized Quick Sort": (
            quick_sort_optimized,
            "list"
        ),

        "Python sorted (Timsort)": (
            sorted,
            "list"
        ),

        "NumPy sort (end-to-end)": (
            numpy_end_to_end,
            "list"
        ),

        ARRAY_ALGORITHM: (
            numpy_array_only,
            "numpy"
        ),
    }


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
                "NumPy returned incorrect output."
            )

    else:

        if result != expected_list:
            raise ValueError(
                "Sorting algorithm returned incorrect output."
            )


def run_repeated(function, data, count):

    result = None

    for _ in range(count):
        result = function(data)

    return result


def calibrate_repetitions(
    function,
    data,
    target_seconds=TARGET_BATCH_SECONDS
):
    """
    Find a repetition count that makes one timing
    batch last approximately target_seconds.
    """

    count = 1
    elapsed = 0.0

    while True:

        start = time.perf_counter_ns()

        result = run_repeated(
            function,
            data,
            count
        )

        elapsed = (
            time.perf_counter_ns() - start
        ) / 1_000_000_000

        if (
            elapsed >= target_seconds
            or count >= MAX_BATCH_REPEATS
        ):
            break

        count = min(
            count * 2,
            MAX_BATCH_REPEATS
        )

    return count, result


def percentile(values, percentage):

    ordered = sorted(values)

    index = math.ceil(
        percentage * len(ordered)
    ) - 1

    return ordered[max(0, index)]


def calculate_mad(values):

    median = statistics.median(values)

    deviations = [
        abs(value - median)
        for value in values
    ]

    return statistics.median(deviations)


def calculate_cv(values):

    mean = statistics.mean(values)

    if mean == 0 or len(values) < 2:
        return 0.0

    return (
        statistics.stdev(values) / mean
    ) * 100


def bootstrap_median_ci(
    values,
    rng,
    samples=BOOTSTRAP_SAMPLES
):

    if not values:
        return None, None

    if len(values) == 1:
        return values[0], values[0]

    bootstrap_medians = []

    for _ in range(samples):

        sample = [
            rng.choice(values)
            for _ in range(len(values))
        ]

        bootstrap_medians.append(
            statistics.median(sample)
        )

    return (
        percentile(bootstrap_medians, 0.025),
        percentile(bootstrap_medians, 0.975),
    )


def measure_one_dataset(
    data,
    rng
):

    expected_list = sorted(data)

    expected_array = np.asarray(
        expected_list,
        dtype=np.int64
    )

    original_data = data.copy()

    algorithms = create_algorithms(data)

    timings = {
        name: []
        for name in algorithms
    }

    calibration_counts = {}

    # -------------------------------------
    # WARM-UP
    # -------------------------------------

    warmup_order = list(algorithms.items())

    rng.shuffle(warmup_order)

    for name, (function, output_type) in warmup_order:

        result = function(data)

        verify_result(
            result,
            expected_list,
            expected_array,
            output_type
        )

        if data != original_data:
            raise ValueError(
                f"{name} modified the original input."
            )

    # -------------------------------------
    # CALIBRATION
    # -------------------------------------

    calibration_order = list(algorithms.items())

    rng.shuffle(calibration_order)

    for name, (function, output_type) in calibration_order:

        count, result = calibrate_repetitions(
            function,
            data
        )

        calibration_counts[name] = count

        verify_result(
            result,
            expected_list,
            expected_array,
            output_type
        )

        if data != original_data:
            raise ValueError(
                f"{name} modified the original input."
            )

    # -------------------------------------
    # TIMED BATCHES
    # -------------------------------------

    for _ in range(BATCHES_PER_DATASET):

        execution_order = list(algorithms.items())

        rng.shuffle(execution_order)

        for name, (function, output_type) in execution_order:

            count = calibration_counts[name]

            start = time.perf_counter_ns()

            result = run_repeated(
                function,
                data,
                count
            )

            elapsed = (
                time.perf_counter_ns() - start
            ) / 1_000_000_000

            # Convert batch duration into time per call.
            per_call_time = elapsed / count

            verify_result(
                result,
                expected_list,
                expected_array,
                output_type
            )

            if data != original_data:
                raise ValueError(
                    f"{name} modified the original input."
                )

            timings[name].append(per_call_time)

    # -------------------------------------
    # BATCH STATISTICS
    # -------------------------------------

    measured = {}

    for name, values in timings.items():

        measured[name] = {
            "median_seconds": statistics.median(values),
            "mean_seconds": statistics.mean(values),
            "mad_seconds": calculate_mad(values),
            "p90_seconds": percentile(values, 0.90),
            "cv_percent": calculate_cv(values),
            "batch_timings_seconds": values,
        }

    # Compare list-input algorithms only.
    best_list_algorithm = min(
        LIST_ALGORITHMS,
        key=lambda name: measured[name]["median_seconds"]
    )

    best_list_time = measured[
        best_list_algorithm
    ]["median_seconds"]

    regrets = {}

    for name in LIST_ALGORITHMS:

        selected_time = measured[name]["median_seconds"]

        regret = (
            (selected_time - best_list_time)
            / best_list_time
            * 100
        )

        regrets[name] = max(0.0, regret)

    return {
        "best_list_algorithm": best_list_algorithm,
        "best_list_time_seconds": best_list_time,
        "calibration_counts": calibration_counts,
        "measurements": measured,
        "list_regrets": regrets,
    }


def aggregate_results(independent_results):

    aggregate = {}

    for name in LIST_ALGORITHMS + [ARRAY_ALGORITHM]:

        values = [
            result["measurements"][name]["median_seconds"]
            for result in independent_results
        ]

        within_dataset_cv = [
            result["measurements"][name]["cv_percent"]
            for result in independent_results
        ]

        regrets = [
            result["list_regrets"][name]
            for result in independent_results
        ] if name in LIST_ALGORITHMS else []

        bootstrap_rng = random.Random(
            8675309 + len(name)
        )

        lower, upper = bootstrap_median_ci(
            values,
            bootstrap_rng
        )

        aggregate[name] = {
            "median_seconds": statistics.median(values),
            "mean_seconds": statistics.mean(values),
            "mad_seconds": calculate_mad(values),
            "p90_seconds": percentile(values, 0.90),
            "ci95_lower_seconds": lower,
            "ci95_upper_seconds": upper,
            "median_within_dataset_cv_percent": statistics.median(
                within_dataset_cv
            ),
            "average_regret_percent": (
                statistics.mean(regrets)
                if regrets else None
            ),
            "win_count": sum(
                result["best_list_algorithm"] == name
                for result in independent_results
            ),
        }

    return aggregate


def print_group_report(
    dataset_type,
    size,
    aggregate
):

    print("\n" + "=" * 115)

    print(
        f"DATASET: {dataset_type.upper()} "
        f"| SIZE: {size} "
        f"| INDEPENDENT DATASETS: {INDEPENDENT_DATASETS}"
    )

    print("=" * 115)

    print(
        f"{'Algorithm':28} | "
        f"{'Median ms':10} | "
        f"{'95% CI ms':23} | "
        f"{'Regret %':9} | "
        f"{'Wins':5} | "
        f"{'Batch CV':9}"
    )

    print("-" * 115)

    ordered = sorted(
        LIST_ALGORITHMS,
        key=lambda name: aggregate[name]["median_seconds"]
    )

    for name in ordered:

        item = aggregate[name]

        lower = item["ci95_lower_seconds"] * 1000
        upper = item["ci95_upper_seconds"] * 1000

        print(
            f"{name:28} | "
            f"{item['median_seconds'] * 1000:10.4f} | "
            f"{lower:9.4f} - {upper:9.4f} | "
            f"{item['average_regret_percent']:9.2f} | "
            f"{item['win_count']:5} | "
            f"{item['median_within_dataset_cv_percent']:8.2f}%"
        )

    array_item = aggregate[ARRAY_ALGORITHM]

    print("-" * 115)

    print(
        "NumPy preconverted array median: "
        f"{array_item['median_seconds'] * 1000:.4f} ms"
    )

    best = ordered[0]

    print(
        f"Best list-input implementation: {best}"
    )


def save_results(all_results):

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = {
        "project": "Project Alpha",
        "experiment": "Phase 0.2 Independent Benchmark",
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "dataset_sizes": DATASET_SIZES,
        "dataset_types": DATASET_TYPES,
        "independent_datasets": INDEPENDENT_DATASETS,
        "batches_per_dataset": BATCHES_PER_DATASET,
        "target_batch_seconds": TARGET_BATCH_SECONDS,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "results": all_results,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "dataset_type",
            "size",
            "independent_id",
            "algorithm",
            "median_ms",
            "mean_ms",
            "MAD_ms",
            "P90_ms",
            "batch_CV_percent",
            "regret_percent",
            "best_list_algorithm",
            "calibration_repeats",
        ])

        for group in all_results:

            for index, dataset in enumerate(
                group["independent_results"]
            ):

                for name, measurement in dataset["measurements"].items():

                    regret = dataset["list_regrets"].get(name)

                    writer.writerow([
                        group["dataset_type"],
                        group["size"],
                        index + 1,
                        name,
                        measurement["median_seconds"] * 1000,
                        measurement["mean_seconds"] * 1000,
                        measurement["mad_seconds"] * 1000,
                        measurement["p90_seconds"] * 1000,
                        measurement["cv_percent"],
                        regret,
                        dataset["best_list_algorithm"],
                        dataset["calibration_counts"][name],
                    ])

    print("\nRESULTS SAVED")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"CSV:  {OUTPUT_CSV}")


def main():

    print("\nPROJECT ALPHA - PHASE 0.2 ROBUST BENCHMARK")
    print("=" * 85)

    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy: {np.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor()}")

    print(f"\nDataset types: {DATASET_TYPES}")
    print(f"Dataset sizes: {DATASET_SIZES}")
    print(f"Independent datasets per group: {INDEPENDENT_DATASETS}")
    print(f"Measurement batches per algorithm: {BATCHES_PER_DATASET}")
    print(f"Target batch duration: {TARGET_BATCH_SECONDS * 1000:.1f} ms")
    print(f"Bootstrap samples: {BOOTSTRAP_SAMPLES}")

    total_groups = len(DATASET_TYPES) * len(DATASET_SIZES)

    print(f"\nDataset groups: {total_groups}")
    print(
        f"Total independent datasets: "
        f"{total_groups * INDEPENDENT_DATASETS}"
    )

    all_results = []

    completed = 0

    for type_index, dataset_type in enumerate(DATASET_TYPES):

        for size in DATASET_SIZES:

            print("\n\n" + "#" * 85)

            print(
                f"RUNNING: {dataset_type.upper()} "
                f"| SIZE: {size}"
            )

            print("#" * 85)

            independent_results = []

            for replicate in range(INDEPENDENT_DATASETS):

                seed = (
                    20261209
                    + type_index * 1000000
                    + size * 100
                    + replicate
                )

                dataset_rng = random.Random(seed)

                data = create_dataset(
                    size,
                    dataset_type,
                    dataset_rng
                )

                benchmark_rng = random.Random(
                    seed + 999999
                )

                result = measure_one_dataset(
                    data,
                    benchmark_rng
                )

                independent_results.append(result)

                completed += 1

                print(
                    f"Dataset {replicate + 1:02}/"
                    f"{INDEPENDENT_DATASETS} completed | "
                    f"Best: {result['best_list_algorithm']}"
                )

            aggregate = aggregate_results(
                independent_results
            )

            group_result = {
                "dataset_type": dataset_type,
                "size": size,
                "independent_results": independent_results,
                "aggregate": aggregate,
            }

            all_results.append(group_result)

            print_group_report(
                dataset_type,
                size,
                aggregate
            )

            print(
                f"\nOverall progress: "
                f"{completed}/"
                f"{total_groups * INDEPENDENT_DATASETS}"
            )

    save_results(all_results)

    print("\n\nPHASE 0.2 COMPLETED")
    print("=" * 85)

    print(
        "All algorithms passed correctness and input-preservation "
        "checks during benchmarking."
    )

    print(
        "Confidence intervals are bootstrap percentile intervals "
        "across independent datasets."
    )

    print(
        "NumPy preconverted-array timings are excluded from "
        "list-input regret calculations."
    )


if __name__ == "__main__":
    main()

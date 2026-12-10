
import csv
import json
import random
import statistics
import time
import platform
import sys
from pathlib import Path

import numpy as np

from src.persistent_trainer import PersistentTrainer
from src.sorting_trainer import create_dataset, ALGORITHMS


DATASET_TYPES = [
    "random",
    "sorted",
    "reverse",
    "nearly_sorted",
    "duplicate_heavy",
]

DATASET_SIZES = [250, 500, 750, 1000, 1250]

RANDOM_SEEDS = [1103, 1201, 1301, 1409, 1511]

REPEATS = 15

OUTPUT_JSON = Path("data/phase0_mixed_selector_results.json")
OUTPUT_CSV = Path("data/phase0_mixed_selector_results.csv")


def calculate_regret(selected_time, best_time):

    if best_time <= 0:
        return 0.0

    return max(
        0.0,
        (selected_time - best_time) / best_time * 100
    )


def bootstrap_mean_ci(values, seed=42, samples=5000):

    rng = random.Random(seed)

    means = []

    for _ in range(samples):

        sample = [
            rng.choice(values)
            for _ in range(len(values))
        ]

        means.append(statistics.mean(sample))

    means.sort()

    lower = means[int(0.025 * samples)]
    upper = means[min(samples - 1, int(0.975 * samples))]

    return lower, upper


def create_strategies(trainer):

    def ml_pipeline(data):

        algorithm_name = trainer.predict(data)

        algorithm = ALGORITHMS[algorithm_name]

        return algorithm(data)

    def numpy_pipeline(data):

        array = np.asarray(data, dtype=np.int64)

        return np.sort(
            array,
            kind="quicksort"
        ).tolist()

    return {
        "ML Selector": ml_pipeline,
        "Python sorted": sorted,
        "Optimized Quick": ALGORITHMS["Optimized Quick"],
        "NumPy end-to-end": numpy_pipeline,
    }


def verify_result(result, expected, original):

    if result != expected:
        raise ValueError(
            "A strategy returned an incorrect sorting result."
        )

    if original != expected and isinstance(result, list):
        # This check is intentionally separate from correctness.
        pass


def benchmark_dataset(data, strategies, rng):

    expected = sorted(data)
    original = data.copy()

    timings = {
        name: []
        for name in strategies
    }

    # ---------------------------------------
    # WARM-UP
    # ---------------------------------------

    warmup_order = list(strategies.items())
    rng.shuffle(warmup_order)

    for name, function in warmup_order:

        result = function(data)

        verify_result(result, expected, original)

        if data != original:
            raise ValueError(
                f"{name} modified the original input."
            )

    # ---------------------------------------
    # REPEATED BENCHMARKING
    # ---------------------------------------

    strategy_items = list(strategies.items())

    for _ in range(REPEATS):

        order = strategy_items.copy()
        rng.shuffle(order)

        for name, function in order:

            start = time.perf_counter_ns()

            result = function(data)

            elapsed = time.perf_counter_ns() - start

            # Correctness checks are outside the timed region.
            verify_result(result, expected, original)

            if data != original:
                raise ValueError(
                    f"{name} modified the original input."
                )

            timings[name].append(
                elapsed / 1_000_000_000
            )

    medians = {
        name: statistics.median(values)
        for name, values in timings.items()
    }

    return medians


def evaluate_results(results):

    strategy_names = list(next(iter(results))["medians"])

    summary = {}

    for strategy in strategy_names:

        times = [
            item["medians"][strategy]
            for item in results
        ]

        regrets = [
            calculate_regret(
                item["medians"][strategy],
                min(item["medians"].values())
            )
            for item in results
        ]

        lower, upper = bootstrap_mean_ci(
            regrets,
            seed=42 + len(strategy)
        )

        wins = sum(
            item["best_strategy"] == strategy
            for item in results
        )

        summary[strategy] = {
            "mean_median_time_ms": statistics.mean(times) * 1000,
            "median_regret_percent": statistics.median(regrets),
            "average_regret_percent": statistics.mean(regrets),
            "regret_ci95_lower": lower,
            "regret_ci95_upper": upper,
            "maximum_regret_percent": max(regrets),
            "within_5_percent": sum(r <= 5 for r in regrets),
            "within_10_percent": sum(r <= 10 for r in regrets),
            "wins": wins,
            "regrets": regrets,
        }

    return summary


def print_summary(summary, total):

    print("\nOVERALL STRATEGY COMPARISON")
    print("=" * 115)

    print(
        f"{'Strategy':22} | "
        f"{'Avg time ms':11} | "
        f"{'Avg regret':11} | "
        f"{'95% regret CI':23} | "
        f"{'Max regret':11} | "
        f"{'Wins':5}"
    )

    print("-" * 115)

    for name, item in sorted(
        summary.items(),
        key=lambda entry: entry[1]["average_regret_percent"]
    ):

        ci = (
            f"{item['regret_ci95_lower']:.2f} - "
            f"{item['regret_ci95_upper']:.2f}%"
        )

        print(
            f"{name:22} | "
            f"{item['mean_median_time_ms']:11.4f} | "
            f"{item['average_regret_percent']:10.2f}% | "
            f"{ci:23} | "
            f"{item['maximum_regret_percent']:10.2f}% | "
            f"{item['wins']:3}/{total}"
        )

    print("\nRELATIVE PERFORMANCE")

    fastest = min(
        item["mean_median_time_ms"]
        for item in summary.values()
    )

    for name, item in summary.items():

        ratio = item["mean_median_time_ms"] / fastest

        print(f"{name:22} | {ratio:.2f}x average median time")


def save_results(all_results, summary):

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "experiment": "Phase 0 Mixed Selector Test",
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "dataset_types": DATASET_TYPES,
        "dataset_sizes": DATASET_SIZES,
        "random_seeds": RANDOM_SEEDS,
        "repeats": REPEATS,
        "summary": summary,
        "individual_results": all_results,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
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
            "seed",
            "strategy",
            "median_time_ms",
            "best_strategy",
            "regret_percent",
        ])

        for item in all_results:

            for strategy, median in item["medians"].items():

                regret = calculate_regret(
                    median,
                    min(item["medians"].values())
                )

                writer.writerow([
                    item["dataset_type"],
                    item["size"],
                    item["seed"],
                    strategy,
                    median * 1000,
                    item["best_strategy"],
                    regret,
                ])

    print("\nRESULTS SAVED")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"CSV: {OUTPUT_CSV}")


def main():

    print("\nPROJECT ALPHA - PHASE 0 MIXED SELECTOR TEST")
    print("=" * 75)

    trainer = PersistentTrainer()

    if not trainer.load_model():
        print("ERROR: Persistent model could not be loaded.")
        return

    print("Persistent model loaded successfully.")
    print("No model or training files will be modified.")

    print(f"Dataset types: {DATASET_TYPES}")
    print(f"Dataset sizes: {DATASET_SIZES}")
    print(f"Random seeds: {RANDOM_SEEDS}")
    print(f"Benchmark repetitions: {REPEATS}")

    strategies = create_strategies(trainer)

    total = (
        len(DATASET_TYPES)
        * len(DATASET_SIZES)
        * len(RANDOM_SEEDS)
    )

    all_results = []

    completed = 0

    print(f"\nTotal datasets: {total}")

    for type_index, dataset_type in enumerate(DATASET_TYPES):

        print(f"\nTesting: {dataset_type.upper()}")

        for seed in RANDOM_SEEDS:

            for size in DATASET_SIZES:

                combined_seed = (
                    seed * 1000003
                    + size * 97
                    + type_index * 7919
                )

                data_rng = random.Random(combined_seed)

                data = create_dataset(
                    size,
                    dataset_type,
                    data_rng
                )

                benchmark_rng = random.Random(
                    combined_seed + 999
                )

                # Measure all four complete strategies.
                medians = benchmark_dataset(
                    data,
                    strategies,
                    benchmark_rng
                )

                best_strategy = min(
                    medians,
                    key=medians.get
                )

                selected_algorithm = trainer.predict(data)

                result = {
                    "dataset_type": dataset_type,
                    "size": size,
                    "seed": seed,
                    "ml_selected_algorithm": selected_algorithm,
                    "medians": medians,
                    "best_strategy": best_strategy,
                }

                all_results.append(result)

                completed += 1

                print(
                    f"Progress: {completed}/{total} | "
                    f"{dataset_type:16} | "
                    f"Size: {size:4} | "
                    f"ML chose: {selected_algorithm:16} | "
                    f"Fastest: {best_strategy}"
                )

    # ---------------------------------------
    # SUMMARY
    # ---------------------------------------

    summary = evaluate_results(all_results)

    print_summary(summary, total)

    print("\nRESULTS BY DATASET TYPE")
    print("=" * 90)

    for dataset_type in DATASET_TYPES:

        subset = [
            item
            for item in all_results
            if item["dataset_type"] == dataset_type
        ]

        subset_summary = evaluate_results(subset)

        print(f"\n{dataset_type.upper()}")

        for name, metrics in sorted(
            subset_summary.items(),
            key=lambda entry: entry[1]["average_regret_percent"]
        ):

            print(
                f"{name:22} | "
                f"Average regret: "
                f"{metrics['average_regret_percent']:8.2f}%"
            )

    save_results(all_results, summary)

    print("\nPHASE 0 MIXED SELECTOR TEST COMPLETED")
    print("=" * 75)

    print(
        "ML timing includes feature extraction, prediction "
        "and the selected sorting algorithm."
    )

    print(
        "All strategies were evaluated on identical datasets "
        "with randomized execution order."
    )


if __name__ == "__main__":
    main()

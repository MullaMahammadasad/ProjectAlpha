import random
import statistics

from src.persistent_trainer import PersistentTrainer
from src.sorting_trainer import (
    extract_features,
    benchmark_all,
)


CARDINALITIES = [2, 5, 11, 20, 50, 100]

DISTRIBUTIONS = {
    "uniform": 0.0,
    "skewed_90": 0.90,
    "skewed_99": 0.99,
}

DATASET_SIZES = [250, 750, 1250]
RANDOM_SEEDS = [606, 707, 808]

BENCHMARK_REPEATS = 15

THRESHOLDS = [
    0.05,
    0.06,
    0.07,
    0.08,
    0.09,
    0.10,
    0.12,
    0.15,
]


def create_duplicate_dataset(
    size,
    cardinality,
    dominant_probability,
    rng
):
    data = []

    for _ in range(size):

        if dominant_probability == 0.0:
            value = rng.randrange(cardinality)

        elif rng.random() < dominant_probability:
            value = 0

        else:
            value = rng.randrange(1, cardinality)

        data.append(value)

    rng.shuffle(data)

    return data


def calculate_regret(selected_time, best_time):

    if best_time <= 0:
        return 0.0

    return max(
        0.0,
        (selected_time - best_time) / best_time * 100
    )


def create_metrics():

    return {
        "correct": 0,
        "total": 0,
        "regrets": [],
        "activations": 0,
        "override_correct": 0,
    }


def record_result(metrics, prediction, actual, timings):

    regret = calculate_regret(
        timings[prediction],
        timings[actual]
    )

    metrics["total"] += 1
    metrics["regrets"].append(regret)

    is_correct = prediction == actual

    if is_correct:
        metrics["correct"] += 1

    return regret, is_correct


def print_metrics(name, metrics):

    regrets = metrics["regrets"]
    total = metrics["total"]

    accuracy = (
        metrics["correct"] / total * 100
        if total else 0
    )

    average_regret = (
        statistics.mean(regrets)
        if regrets else 0
    )

    median_regret = (
        statistics.median(regrets)
        if regrets else 0
    )

    maximum_regret = (
        max(regrets)
        if regrets else 0
    )

    within_10 = sum(
        regret <= 10
        for regret in regrets
    )

    print(
        f"{name:24} | "
        f"{accuracy:6.2f}% | "
        f"{average_regret:9.2f}% | "
        f"{median_regret:9.2f}% | "
        f"{maximum_regret:9.2f}% | "
        f"{within_10:3}/{total}"
    )


def main():

    print("\nPROJECT ALPHA - HYBRID THRESHOLD SWEEP")
    print("=" * 90)

    trainer = PersistentTrainer()

    if not trainer.load_model():

        print("ERROR: Version 2 model could not be loaded.")
        return

    print("Persistent model loaded successfully.")
    print("No training or model files will be modified.")

    total_cases = (
        len(CARDINALITIES)
        * len(DISTRIBUTIONS)
        * len(DATASET_SIZES)
        * len(RANDOM_SEEDS)
    )

    # Metrics for all strategies.
    strategies = {
        "ML Only": create_metrics(),
        "Always Optimized Quick": create_metrics(),
    }

    for threshold in THRESHOLDS:

        strategies[f"Threshold {threshold:.2f}"] = (
            create_metrics()
        )

    # Results grouped by distribution.
    distribution_results = {
        distribution: {
            strategy: create_metrics()
            for strategy in strategies
        }
        for distribution in DISTRIBUTIONS
    }

    actual_winner_frequency = {}

    total = 0

    print(f"\nTotal test cases: {total_cases}")
    print(f"Benchmark repetitions: {BENCHMARK_REPEATS}")
    print(f"Thresholds: {THRESHOLDS}")

    print("\nSTARTING THRESHOLD EXPERIMENT")
    print("=" * 90)

    for distribution_index, (
        distribution_name,
        dominant_probability
    ) in enumerate(DISTRIBUTIONS.items()):

        print(f"\nDistribution: {distribution_name.upper()}")

        for cardinality in CARDINALITIES:

            for size in DATASET_SIZES:

                for seed in RANDOM_SEEDS:

                    combined_seed = (
                        seed * 1000003
                        + size * 97
                        + cardinality * 7919
                        + distribution_index * 104729
                    )

                    # Generate one dataset.
                    data_rng = random.Random(combined_seed)

                    data = create_duplicate_dataset(
                        size,
                        cardinality,
                        dominant_probability,
                        data_rng
                    )

                    # Get the ML prediction.
                    ml_prediction = trainer.predict(data)

                    # Get unique ratio.
                    features = extract_features(data)

                    unique_ratio = features[3]

                    # Benchmark only once.
                    # Every strategy uses these identical timings.
                    benchmark_rng = random.Random(
                        combined_seed + 999
                    )

                    timings = benchmark_all(
                        data,
                        repeats=BENCHMARK_REPEATS,
                        rng=benchmark_rng
                    )

                    actual_best = min(
                        timings,
                        key=timings.get
                    )

                    total += 1

                    # Track actual winners.
                    actual_winner_frequency[actual_best] = (
                        actual_winner_frequency.get(actual_best, 0) + 1
                    )

                    # ---------------------------------
                    # STRATEGY 1: ML ONLY
                    # ---------------------------------

                    record_result(
                        strategies["ML Only"],
                        ml_prediction,
                        actual_best,
                        timings
                    )

                    record_result(
                        distribution_results[distribution_name]["ML Only"],
                        ml_prediction,
                        actual_best,
                        timings
                    )

                    # ---------------------------------
                    # STRATEGY 2: ALWAYS OPTIMIZED QUICK
                    # ---------------------------------

                    always_prediction = "Optimized Quick"

                    record_result(
                        strategies["Always Optimized Quick"],
                        always_prediction,
                        actual_best,
                        timings
                    )

                    record_result(
                        distribution_results[distribution_name][
                            "Always Optimized Quick"
                        ],
                        always_prediction,
                        actual_best,
                        timings
                    )

                    # ---------------------------------
                    # STRATEGIES 3-10: HYBRID THRESHOLDS
                    # ---------------------------------

                    for threshold in THRESHOLDS:

                        strategy_name = (
                            f"Threshold {threshold:.2f}"
                        )

                        metrics = strategies[strategy_name]

                        rule_activated = (
                            unique_ratio <= threshold
                        )

                        if rule_activated:

                            prediction = "Optimized Quick"

                            metrics["activations"] += 1

                        else:

                            prediction = ml_prediction

                        _, is_correct = record_result(
                            metrics,
                            prediction,
                            actual_best,
                            timings
                        )

                        if rule_activated and is_correct:

                            metrics["override_correct"] += 1

                        record_result(
                            distribution_results[distribution_name][
                                strategy_name
                            ],
                            prediction,
                            actual_best,
                            timings
                        )

                    if total % 27 == 0:

                        print(
                            f"Progress: {total}/{total_cases}"
                        )

    # -----------------------------------------
    # OVERALL COMPARISON
    # -----------------------------------------

    print("\n\nOVERALL STRATEGY COMPARISON")
    print("=" * 100)

    print(
        f"{'Strategy':24} | "
        f"{'Accuracy':9} | "
        f"{'Avg Regret':10} | "
        f"{'Median':9} | "
        f"{'Maximum':9} | "
        f"{'Within 10%':10}"
    )

    print("-" * 100)

    for strategy_name, metrics in strategies.items():

        print_metrics(
            strategy_name,
            metrics
        )

    # -----------------------------------------
    # RULE ACTIVATION ANALYSIS
    # -----------------------------------------

    print("\n\nTHRESHOLD ACTIVATION ANALYSIS")
    print("=" * 90)

    print(
        f"{'Threshold':12} | "
        f"{'Activations':12} | "
        f"{'Correct Overrides':18} | "
        f"{'Override Accuracy':18}"
    )

    print("-" * 90)

    for threshold in THRESHOLDS:

        name = f"Threshold {threshold:.2f}"

        metrics = strategies[name]

        activations = metrics["activations"]
        override_correct = metrics["override_correct"]

        override_accuracy = (
            override_correct / activations * 100
            if activations else 0
        )

        print(
            f"{threshold:<12.2f} | "
            f"{activations:12} | "
            f"{override_correct:18} | "
            f"{override_accuracy:17.2f}%"
        )

    # -----------------------------------------
    # RESULTS BY DISTRIBUTION
    # -----------------------------------------

    print("\n\nRESULTS BY DISTRIBUTION")
    print("=" * 90)

    for distribution_name, results in distribution_results.items():

        print(f"\nDISTRIBUTION: {distribution_name.upper()}")

        print("-" * 90)

        print(
            f"{'Strategy':24} | "
            f"{'Accuracy':9} | "
            f"{'Avg Regret':10} | "
            f"{'Median':9} | "
            f"{'Maximum':9} | "
            f"{'Within 10%':10}"
        )

        print("-" * 100)

        for strategy_name, metrics in results.items():

            print_metrics(
                strategy_name,
                metrics
            )

    # -----------------------------------------
    # ACTUAL WINNER FREQUENCY
    # -----------------------------------------

    print("\n\nACTUAL BENCHMARK WINNER FREQUENCY")
    print("-" * 60)

    for name, count in sorted(
        actual_winner_frequency.items(),
        key=lambda item: item[1],
        reverse=True
    ):

        print(
            f"{name:18} | {count:3} cases"
        )

    # -----------------------------------------
    # BEST STRATEGIES
    # -----------------------------------------

    candidates = {
        name: metrics
        for name, metrics in strategies.items()
        if name != "ML Only"
    }

    best_by_regret = min(
        candidates.items(),
        key=lambda item: (
            statistics.mean(item[1]["regrets"]),
            -item[1]["correct"]
        )
    )

    best_by_accuracy = max(
        candidates.items(),
        key=lambda item: (
            item[1]["correct"],
            -statistics.mean(item[1]["regrets"])
        )
    )

    print("\n\nFINAL RECOMMENDATION")
    print("=" * 90)

    print(
        "Lowest average regret: "
        f"{best_by_regret[0]}"
    )

    print(
        f"Average regret: "
        f"{statistics.mean(best_by_regret[1]['regrets']):.2f}%"
    )

    print(
        "Highest classification accuracy: "
        f"{best_by_accuracy[0]}"
    )

    print(
        f"Accuracy: "
        f"{best_by_accuracy[1]['correct'] / total_cases * 100:.2f}%"
    )

    print("\nTHRESHOLD SWEEP COMPLETED")
    print("=" * 90)

    print(
        "All strategies used the same datasets and "
        "the same benchmark measurements."
    )

    print(
        "No persistent model or training history was modified."
    )


if __name__ == "__main__":
    main()
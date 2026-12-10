import random
import statistics
from collections import Counter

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

UNIQUE_RATIO_THRESHOLD = 0.05


def create_duplicate_dataset(
    size,
    cardinality,
    dominant_probability,
    rng
):
    """Generate data with controlled duplicate patterns."""

    if cardinality < 2:
        raise ValueError("Cardinality must be at least 2.")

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

    if total == 0:
        return

    print(f"\n{name}")
    print("-" * 70)

    print(
        f"Accuracy: "
        f"{metrics['correct']}/{total} "
        f"({metrics['correct'] / total * 100:.2f}%)"
    )

    print(
        f"Average regret: "
        f"{statistics.mean(regrets):.2f}%"
    )

    print(
        f"Median regret: "
        f"{statistics.median(regrets):.2f}%"
    )

    print(
        f"Maximum regret: "
        f"{max(regrets):.2f}%"
    )

    for limit in [1, 5, 10]:

        count = sum(
            regret <= limit
            for regret in regrets
        )

        print(
            f"Within {limit}% of fastest: "
            f"{count}/{total} "
            f"({count / total * 100:.2f}%)"
        )


def main():

    print("\nPROJECT ALPHA - HYBRID STRESS TEST")
    print("=" * 70)

    trainer = PersistentTrainer()

    if not trainer.load_model():

        print("ERROR: Version 2 model could not be loaded.")
        return

    print("Persistent model loaded successfully.")
    print("No model or training files will be modified.")

    print(
        f"\nUnique ratio threshold: "
        f"{UNIQUE_RATIO_THRESHOLD}"
    )

    total_cases = (
        len(CARDINALITIES)
        * len(DISTRIBUTIONS)
        * len(DATASET_SIZES)
        * len(RANDOM_SEEDS)
    )

    ml_metrics = create_metrics()
    hybrid_metrics = create_metrics()

    cardinality_results = {
        k: {
            "ml": create_metrics(),
            "hybrid": create_metrics(),
        }
        for k in CARDINALITIES
    }

    distribution_results = {
        name: {
            "ml": create_metrics(),
            "hybrid": create_metrics(),
        }
        for name in DISTRIBUTIONS
    }

    rule_activations = 0
    rule_correct = 0

    rule_winner_frequency = Counter()
    actual_winner_frequency = Counter()

    hybrid_mistakes = []

    total = 0

    print(f"\nTotal test cases: {total_cases}")
    print(f"Benchmark repetitions: {BENCHMARK_REPEATS}")

    print("\nSTARTING STRESS TEST")
    print("=" * 70)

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

                    data_rng = random.Random(combined_seed)

                    data = create_duplicate_dataset(
                        size,
                        cardinality,
                        dominant_probability,
                        data_rng
                    )

                    # Existing ML prediction.
                    ml_prediction = trainer.predict(data)

                    # Extract the unique ratio.
                    features = extract_features(data)
                    unique_ratio = features[3]

                    # Apply hybrid rule.
                    rule_activated = (
                        unique_ratio <= UNIQUE_RATIO_THRESHOLD
                    )

                    if rule_activated:

                        hybrid_prediction = "Optimized Quick"
                        rule_activations += 1

                        rule_winner_frequency[
                            hybrid_prediction
                        ] += 1

                    else:

                        hybrid_prediction = ml_prediction

                    # Benchmark all algorithms once.
                    # Both methods share identical timings.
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

                    actual_winner_frequency[actual_best] += 1

                    total += 1

                    # Evaluate ML-only selection.
                    record_result(
                        ml_metrics,
                        ml_prediction,
                        actual_best,
                        timings
                    )

                    # Evaluate hybrid selection.
                    hybrid_regret, hybrid_correct = record_result(
                        hybrid_metrics,
                        hybrid_prediction,
                        actual_best,
                        timings
                    )

                    # Evaluate rule activations.
                    if rule_activated:

                        if hybrid_correct:
                            rule_correct += 1

                    # Record results by cardinality.
                    record_result(
                        cardinality_results[cardinality]["ml"],
                        ml_prediction,
                        actual_best,
                        timings
                    )

                    record_result(
                        cardinality_results[cardinality]["hybrid"],
                        hybrid_prediction,
                        actual_best,
                        timings
                    )

                    # Record results by distribution.
                    record_result(
                        distribution_results[distribution_name]["ml"],
                        ml_prediction,
                        actual_best,
                        timings
                    )

                    record_result(
                        distribution_results[distribution_name]["hybrid"],
                        hybrid_prediction,
                        actual_best,
                        timings
                    )

                    if not hybrid_correct:

                        hybrid_mistakes.append({
                            "distribution": distribution_name,
                            "cardinality": cardinality,
                            "size": size,
                            "seed": seed,
                            "unique_ratio": unique_ratio,
                            "predicted": hybrid_prediction,
                            "actual": actual_best,
                            "regret": hybrid_regret,
                        })

                    if total % 27 == 0:

                        print(
                            f"Progress: {total}/{total_cases}"
                        )

    # -----------------------------------------
    # OVERALL RESULTS
    # -----------------------------------------

    print("\n\nOVERALL RESULTS")
    print("=" * 70)

    print_metrics(
        "EXISTING ML MODEL",
        ml_metrics
    )

    print_metrics(
        "HYBRID SELECTOR",
        hybrid_metrics
    )

    # -----------------------------------------
    # RULE ANALYSIS
    # -----------------------------------------

    print("\n\nUNIQUE-RATIO RULE ANALYSIS")
    print("=" * 70)

    print(f"Rule threshold: {UNIQUE_RATIO_THRESHOLD}")
    print(f"Rule activations: {rule_activations}")

    if rule_activations:

        print(
            f"Correct rule selections: "
            f"{rule_correct}/{rule_activations}"
        )

        print(
            f"Rule accuracy: "
            f"{rule_correct / rule_activations * 100:.2f}%"
        )

    # -----------------------------------------
    # RESULTS BY CARDINALITY
    # -----------------------------------------

    print("\n\nRESULTS BY DISTINCT-VALUE CARDINALITY")
    print("=" * 70)

    for cardinality, results in cardinality_results.items():

        print(f"\nDistinct values: {cardinality}")

        print_metrics(
            "ML MODEL",
            results["ml"]
        )

        print_metrics(
            "HYBRID",
            results["hybrid"]
        )

    # -----------------------------------------
    # RESULTS BY DISTRIBUTION
    # -----------------------------------------

    print("\n\nRESULTS BY DISTRIBUTION")
    print("=" * 70)

    for name, results in distribution_results.items():

        print(f"\nDistribution: {name}")

        print_metrics(
            "ML MODEL",
            results["ml"]
        )

        print_metrics(
            "HYBRID",
            results["hybrid"]
        )

    # -----------------------------------------
    # WINNER FREQUENCY
    # -----------------------------------------

    print("\n\nACTUAL BENCHMARK WINNER FREQUENCY")
    print("-" * 70)

    for name, count in actual_winner_frequency.most_common():

        print(
            f"{name:18} | {count:4} cases"
        )

    # -----------------------------------------
    # HYBRID MISTAKES
    # -----------------------------------------

    print("\n\nTOP 15 HYBRID MISTAKES")
    print("-" * 70)

    worst_cases = sorted(
        hybrid_mistakes,
        key=lambda item: item["regret"],
        reverse=True
    )[:15]

    if worst_cases:

        for case in worst_cases:

            print(
                f"{case['distribution']:12} | "
                f"Values: {case['cardinality']:3} | "
                f"Size: {case['size']:4} | "
                f"Ratio: {case['unique_ratio']:.4f} | "
                f"Predicted: {case['predicted']:16} | "
                f"Actual: {case['actual']:16} | "
                f"Regret: {case['regret']:.2f}%"
            )

    else:

        print("No incorrect hybrid predictions.")

    print("\nSTRESS TEST COMPLETED")
    print("=" * 70)

    print(
        "The experiment evaluated the ML and hybrid selectors "
        "on identical datasets and benchmark measurements."
    )

    print(
        "No saved model or training history was changed."
    )


if __name__ == "__main__":
    main()
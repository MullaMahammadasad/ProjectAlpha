import random
import statistics
from collections import Counter

from src.persistent_trainer import PersistentTrainer
from src.sorting_trainer import (
    create_dataset,
    extract_features,
    benchmark_all,
)


DATASET_TYPES = [
    "random",
    "sorted",
    "reverse",
    "nearly_sorted",
    "duplicate_heavy",
]

DATASET_SIZES = [250, 500, 750, 1000, 1250]

RANDOM_SEEDS = [606, 707, 808, 909, 1001]

BENCHMARK_REPEATS = 15

UNIQUE_RATIO_THRESHOLD = 0.05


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
        "type_results": {
            name: {
                "correct": 0,
                "total": 0,
                "regrets": [],
            }
            for name in DATASET_TYPES
        },
    }


def record_result(metrics, dataset_type, prediction, actual, timings):

    selected_time = timings[prediction]
    best_time = timings[actual]

    regret = calculate_regret(
        selected_time,
        best_time
    )

    is_correct = prediction == actual

    metrics["total"] += 1
    metrics["regrets"].append(regret)

    type_result = metrics["type_results"][dataset_type]

    type_result["total"] += 1
    type_result["regrets"].append(regret)

    if is_correct:
        metrics["correct"] += 1
        type_result["correct"] += 1

    return regret, is_correct


def print_metrics(name, metrics):

    regrets = metrics["regrets"]
    total = metrics["total"]

    accuracy = (
        metrics["correct"] / total * 100
        if total else 0
    )

    print(f"\n{name}")
    print("=" * 70)

    print(
        f"Correct predictions: "
        f"{metrics['correct']}/{total}"
    )

    print(f"Accuracy: {accuracy:.2f}%")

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

    print("\nRESULTS BY DATASET TYPE")
    print("-" * 70)

    for dataset_type, result in metrics["type_results"].items():

        accuracy = (
            result["correct"] / result["total"] * 100
            if result["total"] else 0
        )

        average_regret = (
            statistics.mean(result["regrets"])
            if result["regrets"] else 0
        )

        print(
            f"{dataset_type:18} | "
            f"Accuracy: {accuracy:6.2f}% | "
            f"Average regret: {average_regret:8.2f}%"
        )


def main():

    print("\nPROJECT ALPHA - HYBRID SELECTOR EXPERIMENT")
    print("=" * 70)

    trainer = PersistentTrainer()

    if not trainer.load_model():
        print("ERROR: Version 2 model could not be loaded.")
        return

    print("Latest persistent model loaded successfully.")
    print("No training or model files will be modified.")

    print(
        "\nHybrid rule: If unique_ratio <= "
        f"{UNIQUE_RATIO_THRESHOLD}, select Optimized Quick."
    )

    ml_metrics = create_metrics()
    hybrid_metrics = create_metrics()

    override_count = 0
    override_correct = 0

    hybrid_mistakes = []

    total_cases = (
        len(DATASET_TYPES)
        * len(DATASET_SIZES)
        * len(RANDOM_SEEDS)
    )

    winner_frequency = Counter()

    print(f"\nTotal test cases: {total_cases}")
    print(f"Benchmark repetitions: {BENCHMARK_REPEATS}")

    print("\nSTARTING COMPARISON")
    print("=" * 70)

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

                # Existing ML prediction.
                ml_prediction = trainer.predict(data)

                # Calculate unique ratio.
                features = extract_features(data)
                unique_ratio = features[3]

                # Apply the hybrid override.
                if unique_ratio <= UNIQUE_RATIO_THRESHOLD:

                    hybrid_prediction = "Optimized Quick"
                    override_count += 1

                else:
                    hybrid_prediction = ml_prediction

                # Benchmark only once. Both selectors use
                # exactly the same measured timings.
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

                winner_frequency[actual_best] += 1

                # Record existing ML performance.
                record_result(
                    ml_metrics,
                    dataset_type,
                    ml_prediction,
                    actual_best,
                    timings
                )

                # Record hybrid performance.
                hybrid_regret, hybrid_correct = record_result(
                    hybrid_metrics,
                    dataset_type,
                    hybrid_prediction,
                    actual_best,
                    timings
                )

                if unique_ratio <= UNIQUE_RATIO_THRESHOLD:

                    if hybrid_correct:
                        override_correct += 1

                if not hybrid_correct:

                    hybrid_mistakes.append({
                        "type": dataset_type,
                        "size": size,
                        "seed": seed,
                        "predicted": hybrid_prediction,
                        "actual": actual_best,
                        "regret": hybrid_regret,
                    })

                total = ml_metrics["total"]

                if total % 25 == 0:
                    print(
                        f"Progress: {total}/{total_cases}"
                    )

    # -----------------------------------------
    # FINAL COMPARISON
    # -----------------------------------------

    print("\n\nEXPERIMENT RESULTS")
    print("=" * 70)

    print_metrics(
        "EXISTING MACHINE LEARNING MODEL",
        ml_metrics
    )

    print_metrics(
        "HYBRID MACHINE LEARNING + RULE",
        hybrid_metrics
    )

    print("\nHYBRID RULE ANALYSIS")
    print("=" * 70)

    print(f"Rule threshold: {UNIQUE_RATIO_THRESHOLD}")
    print(f"Rule activations: {override_count}")

    if override_count:

        print(
            f"Correct rule selections: "
            f"{override_correct}/{override_count}"
        )

        print(
            f"Rule accuracy: "
            f"{override_correct / override_count * 100:.2f}%"
        )

    ml_accuracy = (
        ml_metrics["correct"]
        / ml_metrics["total"] * 100
    )

    hybrid_accuracy = (
        hybrid_metrics["correct"]
        / hybrid_metrics["total"] * 100
    )

    ml_average_regret = statistics.mean(
        ml_metrics["regrets"]
    )

    hybrid_average_regret = statistics.mean(
        hybrid_metrics["regrets"]
    )

    print("\nDIRECT COMPARISON")
    print("-" * 70)

    print(
        f"Accuracy improvement: "
        f"{hybrid_accuracy - ml_accuracy:+.2f} percentage points"
    )

    print(
        f"Average regret change: "
        f"{hybrid_average_regret - ml_average_regret:+.2f} percentage points"
    )

    print("\nACTUAL BENCHMARK WINNER FREQUENCY")
    print("-" * 70)

    for name, count in winner_frequency.most_common():
        print(f"{name:18} | {count:3} cases")

    print("\nHYBRID INCORRECT PREDICTIONS")
    print("-" * 70)

    if hybrid_mistakes:

        for mistake in hybrid_mistakes:

            print(
                f"{mistake['type']:16} | "
                f"Size: {mistake['size']:4} | "
                f"Seed: {mistake['seed']} | "
                f"Predicted: {mistake['predicted']:16} | "
                f"Actual: {mistake['actual']:16} | "
                f"Regret: {mistake['regret']:.2f}%"
            )

    else:
        print("No incorrect predictions.")

    print("\nHYBRID EXPERIMENT COMPLETED")
    print("=" * 70)

    print(
        "No model training, retraining, or history modification occurred."
    )


if __name__ == "__main__":
    main()
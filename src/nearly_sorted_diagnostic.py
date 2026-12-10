import statistics
import time
from collections import Counter
from random import Random

from src.algorithm_optimizer import AlgorithmOptimizer
from src.persistent_trainer import PersistentTrainer
from src.sorting_trainer import create_dataset


DATASET_TYPE = "nearly_sorted"

DATASET_SIZES = [250, 500, 750, 1000, 1250]
RANDOM_SEEDS = [101, 202, 303, 404, 505]

BENCHMARK_REPEATS = 15


def benchmark_dataset(algorithms, data, rng):
    expected = sorted(data)

    timings = {
        name: []
        for name in algorithms
    }

    round_winners = Counter()

    # Warm up every algorithm before measuring.
    for name, algorithm in algorithms.items():
        result = algorithm(data.copy())

        if result != expected:
            raise ValueError(
                f"{name} returned an incorrect result."
            )

    # Run repeated measurements in randomized order.
    algorithm_items = list(algorithms.items())

    for _ in range(BENCHMARK_REPEATS):

        current_order = algorithm_items.copy()
        rng.shuffle(current_order)

        for name, algorithm in current_order:

            test_data = data.copy()

            start = time.perf_counter()
            result = algorithm(test_data)
            elapsed = time.perf_counter() - start

            if result != expected:
                raise ValueError(
                    f"{name} returned an incorrect result."
                )

            timings[name].append(elapsed)

        # Find the fastest algorithm in this individual round.
        round_times = {
            name: timings[name][-1]
            for name in algorithms
        }

        round_winner = min(
            round_times,
            key=round_times.get
        )

        round_winners[round_winner] += 1

    # Calculate median time for every algorithm.
    median_times = {
        name: statistics.median(values)
        for name, values in timings.items()
    }

    median_winner = min(
        median_times,
        key=median_times.get
    )

    return median_times, round_winners, median_winner


def main():

    print("\nPROJECT ALPHA - NEARLY SORTED DIAGNOSTIC")
    print("=" * 65)

    trainer = PersistentTrainer()

    if not trainer.load_model():
        print("ERROR: Version 2 model could not be loaded.")
        return

    print("Persistent model loaded successfully.")
    print("No training or history files will be modified.")

    optimizer = AlgorithmOptimizer()
    algorithms = optimizer.algorithms

    total_cases = (
        len(DATASET_SIZES) * len(RANDOM_SEEDS)
    )

    correct = 0
    total = 0

    median_winner_counts = Counter()
    individual_winner_counts = Counter()

    size_results = {
        size: {"correct": 0, "total": 0}
        for size in DATASET_SIZES
    }

    mistakes = []

    print(f"\nDataset type: {DATASET_TYPE}")
    print(f"Dataset cases: {total_cases}")
    print(f"Repetitions per algorithm: {BENCHMARK_REPEATS}")
    print(f"Algorithms: {len(algorithms)}")

    print("\nSTARTING DIAGNOSTIC")
    print("=" * 65)

    for seed in RANDOM_SEEDS:

        for size in DATASET_SIZES:

            combined_seed = (
                seed * 1000003
                + size * 97
                + 3 * 7919
            )

            data_rng = Random(combined_seed)

            data = create_dataset(
                size,
                DATASET_TYPE,
                data_rng
            )

            # ML prediction.
            prediction = trainer.predict(data)

            # Independent repeated benchmark.
            benchmark_rng = Random(combined_seed + 999)

            median_times, round_winners, median_winner = (
                benchmark_dataset(
                    algorithms,
                    data,
                    benchmark_rng
                )
            )

            is_correct = prediction == median_winner

            total += 1
            size_results[size]["total"] += 1

            if is_correct:
                correct += 1
                size_results[size]["correct"] += 1
            else:
                mistakes.append(
                    (size, seed, prediction, median_winner)
                )

            median_winner_counts[median_winner] += 1
            individual_winner_counts.update(round_winners)

            # How frequently did the median winner win an individual round?
            stability = round_winners[median_winner]

            print(
                f"\nSize: {size:4} | Seed: {seed} | "
                f"Predicted: {prediction}"
            )

            print(
                f"Median winner: {median_winner} | "
                f"Won {stability}/{BENCHMARK_REPEATS} rounds"
            )

            print("Median benchmark times:")

            for name in algorithms:
                milliseconds = median_times[name] * 1000

                print(
                    f"  {name:18} | "
                    f"{milliseconds:10.4f} ms"
                )

            print(
                "Round winners: "
                + ", ".join(
                    f"{name}: {count}"
                    for name, count in round_winners.most_common()
                )
            )

    print("\n\nFINAL DIAGNOSTIC RESULTS")
    print("=" * 65)

    accuracy = correct / total * 100 if total else 0

    print(f"Total cases: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Accuracy against median winners: {accuracy:.2f}%")

    print("\nRESULTS BY DATASET SIZE")
    print("-" * 65)

    for size, result in size_results.items():

        percentage = (
            result["correct"] / result["total"] * 100
            if result["total"] else 0
        )

        print(
            f"Size {size:4} | "
            f"{result['correct']}/{result['total']} | "
            f"{percentage:.2f}%"
        )

    print("\nMEDIAN WINNER FREQUENCY")
    print("-" * 65)

    for name, count in median_winner_counts.most_common():
        print(f"{name:18} | {count:3} cases")

    print("\nINDIVIDUAL ROUND WIN FREQUENCY")
    print("-" * 65)

    total_rounds = total_cases * BENCHMARK_REPEATS

    for name in algorithms:
        count = individual_winner_counts[name]
        percentage = count / total_rounds * 100

        print(
            f"{name:18} | "
            f"{count:3}/{total_rounds} | "
            f"{percentage:.2f}%"
        )

    print("\nINCORRECT PREDICTIONS")
    print("-" * 65)

    if mistakes:
        for size, seed, prediction, actual in mistakes:
            print(
                f"Size: {size:4} | Seed: {seed} | "
                f"Predicted: {prediction} | "
                f"Median winner: {actual}"
            )
    else:
        print("No incorrect predictions.")

    print("\nDIAGNOSTIC COMPLETED")
    print("=" * 65)

    print(
        "Note: Repeated benchmarks reduce some timing noise, "
        "but cannot eliminate machine-load effects."
    )


if __name__ == "__main__":
    main()
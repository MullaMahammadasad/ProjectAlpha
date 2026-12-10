
import random

from src.sorting_trainer import (
    ALGORITHMS,
    SortingTrainer,
    benchmark,
    create_dataset,
)


def main():
    rng = random.Random(2026)

    trainer = SortingTrainer()
    trainer.train()

    unseen_sizes = [750, 1250, 3000]

    dataset_types = [
        "random",
        "sorted",
        "reverse",
        "nearly_sorted",
        "duplicate_heavy",
    ]

    total = 0
    correct = 0

    print("\nPROJECT ALPHA - GENERALIZATION TEST")
    print("=" * 70)

    for size in unseen_sizes:
        print(f"\nDATASET SIZE: {size}")
        print("-" * 70)

        for dataset_type in dataset_types:
            data = create_dataset(size, dataset_type, rng)

            predicted = trainer.predict(data)

            timings = {
                name: benchmark(algorithm, data)
                for name, algorithm in ALGORITHMS.items()
            }

            actual = min(timings, key=timings.get)

            is_correct = predicted == actual

            total += 1
            correct += int(is_correct)

            print(
                f"{dataset_type:18} | "
                f"Predicted: {predicted:16} | "
                f"Actual: {actual:16} | "
                f"{'CORRECT' if is_correct else 'WRONG'}"
            )

    accuracy = correct / total * 100

    print("\n" + "=" * 70)
    print("GENERALIZATION RESULTS")
    print("=" * 70)
    print(f"Total tests: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {total - correct}")
    print(f"Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()

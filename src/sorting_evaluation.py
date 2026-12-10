
import random
import statistics

from src.sorting_trainer import (
    ALGORITHMS,
    SortingTrainer,
    benchmark,
    create_dataset,
    extract_features,
)


def evaluate(samples_per_type=10):
    rng = random.Random(999)

    dataset_types = [
        "random",
        "sorted",
        "reverse",
        "nearly_sorted",
        "duplicate_heavy",
    ]

    sizes = [100, 300, 500, 1000, 1500, 2000]

    trainer = SortingTrainer()
    trainer.train()

    total = 0
    correct = 0

    print("\nPROJECT ALPHA - MODEL EVALUATION")
    print("=" * 65)

    for dataset_type in dataset_types:
        print(f"\n{dataset_type.upper()}")
        print("-" * 65)

        type_correct = 0

        for sample in range(samples_per_type):
            size = rng.choice(sizes)

            data = create_dataset(
                size,
                dataset_type,
                rng
            )

            predicted = trainer.predict(data)

            timings = {
                name: benchmark(algorithm, data)
                for name, algorithm in ALGORITHMS.items()
            }

            actual = min(timings, key=timings.get)

            is_correct = predicted == actual

            total += 1

            if is_correct:
                correct += 1
                type_correct += 1

            print(
                f"Sample {sample + 1:2} | "
                f"Size: {size:4} | "
                f"Predicted: {predicted:16} | "
                f"Actual: {actual:16} | "
                f"{'CORRECT' if is_correct else 'WRONG'}"
            )

        accuracy = type_correct / samples_per_type * 100

        print(f"Category accuracy: {accuracy:.1f}%")

    overall_accuracy = correct / total * 100

    print("\n" + "=" * 65)
    print("FINAL EVALUATION")
    print("=" * 65)

    print(f"Total datasets: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Overall accuracy: {overall_accuracy:.2f}%")


if __name__ == "__main__":
    evaluate()

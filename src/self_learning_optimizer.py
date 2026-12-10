import csv
import os
from random import Random

from src.algorithm_optimizer import AlgorithmOptimizer
from src.persistent_trainer import PersistentTrainer
from src.sorting_trainer import create_dataset, extract_features


HISTORY_FILE = "data/learning_history_v3.csv"

FEATURE_COLUMNS = [
    "size",
    "ascending_ratio",
    "descending_ratio",
    "unique_ratio",
    "unique_count",
    "inversion_ratio",
    "longest_run_ratio",
    "mean_value",
    "std_value",
    "min_value",
    "max_value",
]

CSV_COLUMNS = [
    "dataset",
    *FEATURE_COLUMNS,
    "prediction",
    "actual_best",
    "correct",
]


def save_result(dataset_name, data, prediction, actual_best):
    os.makedirs("data", exist_ok=True)

    file_exists = os.path.exists(HISTORY_FILE)
    write_header = (
        not file_exists
        or os.path.getsize(HISTORY_FILE) == 0
    )

    # Refuse to append if the file has an incompatible schema.
    if not write_header:
        with open(
            HISTORY_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            existing_header = next(csv.reader(file), [])

        if existing_header != CSV_COLUMNS:
            raise RuntimeError(
                "The v3 history file has an incompatible header. "
                "It was not modified."
            )

    features = extract_features(data)

    with open(
        HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow(CSV_COLUMNS)

        writer.writerow([
            dataset_name,
            *features,
            prediction,
            actual_best,
            prediction == actual_best,
        ])


def main():
    trainer = PersistentTrainer()

    # Load the latest compatible model.
    if trainer.load_model():
        print("Version 2 persistent model loaded.")

    else:
        print("No compatible saved model found.")
        print("Training a new model...")

        trainer.train()
        trainer.save_model()

    optimizer = AlgorithmOptimizer()
    rng = Random(123)

    datasets = {
        "Random": create_dataset(500, "random", rng),
        "Sorted": create_dataset(500, "sorted", rng),
        "Reverse": create_dataset(500, "reverse", rng),
        "Duplicate Heavy": create_dataset(
            500, "duplicate_heavy", rng
        ),
        "Nearly Sorted": create_dataset(
            500, "nearly_sorted", rng
        ),
    }

    correct = 0
    total = len(datasets)

    print("\nPROJECT ALPHA - CONTINUOUS LEARNING")
    print("=" * 60)

    for name, data in datasets.items():

        # ML model predicts the fastest algorithm.
        prediction = trainer.predict(data)

        # Benchmark all trusted algorithms to find the actual winner.
        actual_best = optimizer.optimize(data)
        actual_time = optimizer.best_time * 1000

        is_correct = prediction == actual_best

        if is_correct:
            correct += 1

        # Save all 11 features and the benchmark result.
        save_result(
            name,
            data,
            prediction,
            actual_best
        )

        status = "CORRECT" if is_correct else "INCORRECT"

        print(f"\nDataset: {name}")
        print(f"ML Prediction: {prediction}")
        print(f"Actual Winner: {actual_best}")
        print(f"Best Time: {actual_time:.4f} ms")
        print(f"Result: {status}")

    accuracy = correct / total * 100

    print("\nCURRENT EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"Datasets tested: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    # Retrain using the base training samples plus saved v3 history.
    print("\nUPDATING PERSISTENT MODEL")
    print("=" * 60)

    trainer.train()
    trainer.save_model()

    print("\nCONTINUOUS LEARNING COMPLETED")
    print(f"History saved: {HISTORY_FILE}")
    print("Updated model: data/alpha_model_v2.pkl")


if __name__ == "__main__":
    main()
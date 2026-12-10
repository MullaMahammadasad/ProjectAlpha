
import csv
import os
from collections import Counter, defaultdict


HISTORY_FILE = "data/learning_history_v2.csv"


def load_history():
    if not os.path.exists(HISTORY_FILE):
        print("Learning history file not found.")
        return []

    with open(HISTORY_FILE, "r", newline="") as file:
        return list(csv.DictReader(file))


def main():
    records = load_history()

    if not records:
        print("No learning records available.")
        return

    total = len(records)

    correct = sum(
        row["correct"].strip().lower() == "true"
        for row in records
    )

    accuracy = correct / total * 100

    print("\nPROJECT ALPHA - LEARNING REPORT")
    print("=" * 55)

    print(f"\nTotal historical records: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Overall accuracy: {accuracy:.2f}%")

    # Accuracy in the most recent five records.
    recent = records[-5:]

    recent_correct = sum(
        row["correct"].strip().lower() == "true"
        for row in recent
    )

    recent_accuracy = recent_correct / len(recent) * 100

    print("\nRECENT PERFORMANCE")
    print("-" * 55)
    print(f"Recent records: {len(recent)}")
    print(f"Recent accuracy: {recent_accuracy:.2f}%")

    # Accuracy grouped by dataset type.
    dataset_stats = defaultdict(lambda: [0, 0])

    for row in records:
        name = row["dataset"].strip().lower().replace("_", " ")
        dataset_stats[name][1] += 1

        if row["correct"].strip().lower() == "true":
            dataset_stats[name][0] += 1

    print("\nACCURACY BY DATASET")
    print("-" * 55)

    for name, (right, count) in sorted(dataset_stats.items()):
        score = right / count * 100
        print(f"{name:20} | {right}/{count} | {score:.2f}%")

    # Count actual benchmark winners.
    winners = Counter(
        row["actual_best"] for row in records
    )

    print("\nALGORITHM WIN FREQUENCY")
    print("-" * 55)

    for name, count in winners.most_common():
        percentage = count / total * 100
        print(f"{name:20} | {count:3} wins | {percentage:.2f}%")

    print("\nPROJECT ALPHA REPORT COMPLETE")


if __name__ == "__main__":
    main()

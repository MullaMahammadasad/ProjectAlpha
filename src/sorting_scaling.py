
import random
import statistics
import time

from src.sorting_algorithms import (
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
    quick_sort_optimized,
)

ALGORITHMS = {
    "Bubble": bubble_sort,
    "Insertion": insertion_sort,
    "Merge": merge_sort,
    "Quick": quick_sort,
    "Optimized Quick": quick_sort_optimized,
}

SIZES = [100, 500, 1000, 2000]


def measure(algorithm, data, repeats=5):
    expected = sorted(data)
    timings = []

    if algorithm(data) != expected:
        raise ValueError("Incorrect sorting result")

    for _ in range(repeats):
        start = time.perf_counter()
        result = algorithm(data)
        elapsed = time.perf_counter() - start

        if result != expected:
            raise ValueError("Incorrect sorting result")

        timings.append(elapsed)

    return statistics.median(timings) * 1000


def main():
    rng = random.Random(42)

    print("\nPROJECT ALPHA - SCALING BENCHMARK")
    print("=" * 65)

    for size in SIZES:
        random_data = [
            rng.randint(-100000, 100000)
            for _ in range(size)
        ]

        sorted_data = sorted(random_data)
        reverse_data = sorted(random_data, reverse=True)

        nearly_sorted = sorted_data.copy()

        for _ in range(max(1, size // 20)):
            i = rng.randrange(size)
            j = rng.randrange(size)
            nearly_sorted[i], nearly_sorted[j] = (
                nearly_sorted[j],
                nearly_sorted[i],
            )

        duplicate_data = [
            rng.randint(0, 10)
            for _ in range(size)
        ]

        datasets = {
            "Random": random_data,
            "Sorted": sorted_data,
            "Reverse": reverse_data,
            "Nearly Sorted": nearly_sorted,
            "Duplicate Heavy": duplicate_data,
        }

        print(f"\nDATASET SIZE: {size}")
        print("-" * 65)

        for dataset_name, data in datasets.items():
            print(f"\n{dataset_name}:")

            results = {}

            for name, algorithm in ALGORITHMS.items():
                elapsed = measure(algorithm, data)
                results[name] = elapsed

                print(f"{name:18} | {elapsed:10.4f} ms")

            winner = min(results, key=results.get)
            print(f"Fastest: {winner}")


if __name__ == "__main__":
    main()

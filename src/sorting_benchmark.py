
import random
import statistics
import time

from src.sorting_algorithms import (
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
)


ALGORITHMS = {
    "Bubble Sort": bubble_sort,
    "Insertion Sort": insertion_sort,
    "Merge Sort": merge_sort,
    "Quick Sort": quick_sort,
}


class SortingBenchmark:

    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def create_datasets(self, size):
        random_data = [
            self.rng.randint(0, 1_000_000)
            for _ in range(size)
        ]

        return {
            "Random": random_data,
            "Sorted": sorted(random_data),
            "Reverse": sorted(random_data, reverse=True),
        }

    def benchmark(self, algorithm, data, repeats=5):
        expected = sorted(data)
        timings = []

        # Warm-up run.
        result = algorithm(data)

        if result != expected:
            raise ValueError("Algorithm returned incorrect output")

        for _ in range(repeats):
            start = time.perf_counter()
            result = algorithm(data)
            elapsed = time.perf_counter() - start

            if result != expected:
                raise ValueError("Algorithm returned incorrect output")

            timings.append(elapsed)

        return statistics.median(timings)

    def run(self, size=1000, repeats=5):
        datasets = self.create_datasets(size)
        results = {}

        print("\nPROJECT ALPHA - SORTING BENCHMARK")
        print("=" * 55)
        print(f"Dataset size: {size}")
        print(f"Trials per algorithm: {repeats}")

        for dataset_name, data in datasets.items():
            print(f"\n--- {dataset_name} DATA ---")

            dataset_results = {}

            for name, algorithm in ALGORITHMS.items():
                elapsed = self.benchmark(
                    algorithm,
                    data,
                    repeats
                )

                dataset_results[name] = elapsed

                print(
                    f"{name:18} | "
                    f"{elapsed * 1000:.4f} ms"
                )

            results[dataset_name] = dataset_results

            winner = min(
                dataset_results,
                key=dataset_results.get
            )

            print(f"Fastest: {winner}")

        return results


if __name__ == "__main__":
    benchmark = SortingBenchmark()
    benchmark.run(size=1000, repeats=5)

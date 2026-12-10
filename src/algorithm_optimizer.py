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


class AlgorithmOptimizer:

    BENCHMARK_REPEATS = 15

    def __init__(self):

        self.algorithms = {
            "Bubble": bubble_sort,
            "Insertion": insertion_sort,
            "Merge": merge_sort,
            "Quick": quick_sort,
            "Optimized Quick": quick_sort_optimized,
        }

        self.best_algorithm = None
        self.best_time = None

        self.history = []

        self.last_timings = {}

        # Randomized but reproducible execution order.
        self.rng = random.Random(42)

    def benchmark(
        self,
        algorithm,
        data,
        repeats=BENCHMARK_REPEATS
    ):
        """
        Benchmark one algorithm using warm-up and
        repeated median measurements.
        """

        if repeats < 1:
            raise ValueError(
                "Benchmark repetitions must be at least 1."
            )

        expected = sorted(data)

        # Warm-up.
        result = algorithm(data.copy())

        if result != expected:
            raise ValueError(
                "Algorithm returned an incorrect result."
            )

        timings = []

        for _ in range(repeats):

            test_data = data.copy()

            start = time.perf_counter()

            result = algorithm(test_data)

            elapsed = time.perf_counter() - start

            if result != expected:
                raise ValueError(
                    "Algorithm returned an incorrect result."
                )

            timings.append(elapsed)

        return statistics.median(timings)

    def optimize(self, data):
        """
        Benchmark every available algorithm using
        randomized execution order and median timings.

        Returns:
            The winning algorithm name.
        """

        expected = sorted(data)

        timings = {
            name: []
            for name in self.algorithms
        }

        algorithm_items = list(
            self.algorithms.items()
        )

        # ---------------------------------------
        # PHASE 1: WARM-UP
        # ---------------------------------------

        warmup_order = algorithm_items.copy()

        self.rng.shuffle(warmup_order)

        for name, algorithm in warmup_order:

            result = algorithm(data.copy())

            if result != expected:
                raise ValueError(
                    f"{name} failed correctness verification "
                    "during warm-up."
                )

        # ---------------------------------------
        # PHASE 2: REPEATED BENCHMARKING
        # ---------------------------------------

        for _ in range(self.BENCHMARK_REPEATS):

            current_order = algorithm_items.copy()

            self.rng.shuffle(current_order)

            for name, algorithm in current_order:

                test_data = data.copy()

                start = time.perf_counter()

                result = algorithm(test_data)

                elapsed = time.perf_counter() - start

                if result != expected:
                    raise ValueError(
                        f"{name} failed correctness verification."
                    )

                timings[name].append(elapsed)

        # ---------------------------------------
        # PHASE 3: MEDIAN CALCULATION
        # ---------------------------------------

        median_timings = {
            name: statistics.median(values)
            for name, values in timings.items()
        }

        # Find the fastest algorithm.
        self.best_algorithm = min(
            median_timings,
            key=median_timings.get
        )

        self.best_time = median_timings[
            self.best_algorithm
        ]

        self.last_timings = median_timings

        # Preserve optimization history.
        self.history.append((
            self.best_algorithm,
            self.best_time
        ))

        # ---------------------------------------
        # PHASE 4: DISPLAY RESULTS
        # ---------------------------------------

        print("\nPROJECT ALPHA - ALGORITHM OPTIMIZER")
        print("=" * 55)

        print(
            f"Benchmark repetitions: "
            f"{self.BENCHMARK_REPEATS}"
        )

        print("Timing method: Median")
        print("Randomized execution order: Enabled")

        for name, elapsed in median_timings.items():

            milliseconds = elapsed * 1000

            print(
                f"{name:18} | "
                f"{milliseconds:10.4f} ms"
            )

        print("-" * 55)

        print(
            f"Best algorithm: {self.best_algorithm}"
        )

        print(
            f"Best time: {self.best_time * 1000:.4f} ms"
        )

        return self.best_algorithm
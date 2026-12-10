import math
import random
import statistics
import time

from sklearn.tree import DecisionTreeClassifier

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

BENCHMARK_REPEATS = 15

NEARLY_SORTED_DISORDER_LEVELS = [
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.08,
    0.12,
    0.15,
]


def create_dataset(
    size,
    dataset_type,
    rng,
    disorder_fraction=None
):
    data = [
        rng.randint(-100000, 100000)
        for _ in range(size)
    ]

    if dataset_type == "sorted":
        return sorted(data)

    if dataset_type == "reverse":
        return sorted(data, reverse=True)

    if dataset_type == "nearly_sorted":

        data = sorted(data)

        # Keep the previous default for compatibility
        # with existing evaluation scripts.
        if disorder_fraction is None:
            disorder_fraction = 0.05

        if not 0 <= disorder_fraction <= 1:
            raise ValueError(
                "Disorder fraction must be between 0 and 1."
            )

        if size < 2:
            return data

        swap_count = max(
            1,
            int(round(size * disorder_fraction))
        )

        for _ in range(swap_count):

            i = rng.randrange(size)
            j = rng.randrange(size - 1)

            if j >= i:
                j += 1

            data[i], data[j] = data[j], data[i]

        return data

    if dataset_type == "duplicate_heavy":
        return [
            rng.randint(0, 10)
            for _ in range(size)
        ]

    return data


def extract_features(data):

    size = len(data)

    if size == 0:
        return [0] * 11

    ascending = sum(
        data[i] <= data[i + 1]
        for i in range(size - 1)
    ) / max(1, size - 1)

    descending = sum(
        data[i] >= data[i + 1]
        for i in range(size - 1)
    ) / max(1, size - 1)

    unique_count = len(set(data))
    unique_ratio = unique_count / size

    # Estimate disorder using sampled pairs.
    rng = random.Random(42)

    inversions = 0

    comparisons = min(
        300,
        size * (size - 1) // 2
    )

    for _ in range(comparisons):

        i, j = rng.sample(range(size), 2)

        if i > j:
            i, j = j, i

        if data[i] > data[j]:
            inversions += 1

    inversion_ratio = (
        inversions / comparisons
        if comparisons else 0
    )

    # Find the longest ascending contiguous run.
    longest_run = 1
    current_run = 1

    for i in range(1, size):

        if data[i - 1] <= data[i]:
            current_run += 1

        else:
            longest_run = max(
                longest_run,
                current_run
            )

            current_run = 1

    longest_run = max(
        longest_run,
        current_run
    )

    longest_run_ratio = longest_run / size

    mean_value = statistics.mean(data)

    std_value = (
        statistics.pstdev(data)
        if size > 1 else 0
    )

    return [
        size,
        ascending,
        descending,
        unique_ratio,
        unique_count,
        inversion_ratio,
        longest_run_ratio,
        mean_value,
        std_value,
        min(data),
        max(data),
    ]


def benchmark_all(
    data,
    repeats=BENCHMARK_REPEATS,
    rng=None
):
    """
    Benchmark all algorithms with:
    - Warm-up
    - Randomized execution order
    - Repeated measurements
    - Median execution time
    """

    if repeats < 1:
        raise ValueError(
            "Benchmark repetitions must be at least 1."
        )

    if rng is None:
        rng = random.Random(42)

    expected = sorted(data)

    timings = {
        name: []
        for name in ALGORITHMS
    }

    algorithm_items = list(ALGORITHMS.items())

    # Warm up each algorithm.
    warmup_order = algorithm_items.copy()
    rng.shuffle(warmup_order)

    for name, algorithm in warmup_order:

        result = algorithm(data.copy())

        if result != expected:
            raise ValueError(
                f"{name} returned an incorrect result "
                "during warm-up."
            )

    # Repeated measurements.
    for _ in range(repeats):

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

    # Calculate median timings.
    median_timings = {
        name: statistics.median(values)
        for name, values in timings.items()
    }

    return median_timings


def benchmark(
    algorithm,
    data,
    repeats=BENCHMARK_REPEATS
):
    """
    Single-algorithm benchmark retained for compatibility.
    """

    expected = sorted(data)

    result = algorithm(data.copy())

    if result != expected:
        raise ValueError(
            "Sorting algorithm returned an incorrect result."
        )

    timings = []

    for _ in range(repeats):

        test_data = data.copy()

        start = time.perf_counter()

        result = algorithm(test_data)

        elapsed = time.perf_counter() - start

        if result != expected:
            raise ValueError(
                "Sorting algorithm returned an incorrect result."
            )

        timings.append(elapsed)

    return statistics.median(timings)


class SortingTrainer:

    def __init__(self):

        self.model = DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        )

        self.is_trained = False

        self.X_train = []
        self.y_train = []

    def train(
        self,
        samples_per_type=8,
        nearly_sorted_samples=40
    ):

        rng = random.Random(42)
        benchmark_rng = random.Random(777)

        sizes = [
            100,
            250,
            300,
            500,
            750,
            1000,
            1250,
            1500,
            2000,
        ]

        dataset_types = [
            "random",
            "sorted",
            "reverse",
            "nearly_sorted",
            "duplicate_heavy",
        ]

        features = []
        labels = []

        print(
            "\nPROJECT ALPHA - DIVERSE FEATURE TRAINING"
        )

        print("=" * 65)

        print(
            f"Benchmark repetitions: {BENCHMARK_REPEATS}"
        )

        print("Warm-up: Enabled")
        print("Randomized benchmark order: Enabled")
        print("Timing method: Median")

        print(
            f"Standard samples per type: {samples_per_type}"
        )

        print(
            f"Nearly sorted samples: {nearly_sorted_samples}"
        )

        total_samples = (
            samples_per_type * 4
            + nearly_sorted_samples
        )

        print(f"Expected total samples: {total_samples}")

        sample_number = 0

        for dataset_type in dataset_types:

            print(f"\nGenerating: {dataset_type}")

            if dataset_type == "nearly_sorted":

                # Distribute training samples across all
                # disorder levels instead of using only 5%.
                disorder_levels = (
                    NEARLY_SORTED_DISORDER_LEVELS
                    * math.ceil(
                        nearly_sorted_samples
                        / len(NEARLY_SORTED_DISORDER_LEVELS)
                    )
                )

                disorder_levels = disorder_levels[
                    :nearly_sorted_samples
                ]

                rng.shuffle(disorder_levels)

                sample_count = nearly_sorted_samples

            else:

                disorder_levels = [None] * samples_per_type
                sample_count = samples_per_type

            for sample_index in range(sample_count):

                size = rng.choice(sizes)

                disorder = disorder_levels[sample_index]

                data = create_dataset(
                    size,
                    dataset_type,
                    rng,
                    disorder_fraction=disorder
                )

                timings = benchmark_all(
                    data,
                    repeats=BENCHMARK_REPEATS,
                    rng=benchmark_rng
                )

                winner = min(
                    timings,
                    key=timings.get
                )

                sample_features = extract_features(data)

                features.append(sample_features)
                labels.append(winner)

                sample_number += 1

                if dataset_type == "nearly_sorted":

                    print(
                        f"Sample: {sample_number:2} | "
                        f"Size: {size:4} | "
                        f"Disorder: {disorder:.3f} | "
                        f"Best: {winner}"
                    )

                else:

                    print(
                        f"Sample: {sample_number:2} | "
                        f"Size: {size:4} | "
                        f"Best: {winner}"
                    )

        self.X_train = features
        self.y_train = labels

        self.model.fit(
            features,
            labels
        )

        self.is_trained = True

        print("\nTRAINING COMPLETED")
        print("=" * 65)

        print(f"Training samples: {len(features)}")
        print(f"Features per sample: {len(features[0])}")

        print("\nAlgorithm label distribution:")

        for name in ALGORITHMS:

            count = labels.count(name)

            print(
                f"{name:18} | {count:3} samples"
            )

    def predict(self, data):

        if not self.is_trained:
            raise RuntimeError(
                "Train the selector first."
            )

        return self.model.predict(
            [extract_features(data)]
        )[0]

    def sort(self, data):

        name = self.predict(data)

        result = ALGORITHMS[name](data)

        return name, result


if __name__ == "__main__":

    trainer = SortingTrainer()

    trainer.train()

    print("\n--- NEW DATASET PREDICTIONS ---")

    rng = random.Random(123)

    test_data = {
        "Random": create_dataset(
            1000, "random", rng
        ),

        "Sorted": create_dataset(
            1000, "sorted", rng
        ),

        "Reverse": create_dataset(
            1000, "reverse", rng
        ),

        "Nearly Sorted": create_dataset(
            1000, "nearly_sorted", rng
        ),

        "Duplicate Heavy": create_dataset(
            1000, "duplicate_heavy", rng
        ),
    }

    for name, data in test_data.items():

        algorithm, result = trainer.sort(data)

        print(f"{name:18} -> {algorithm}")

        assert result == sorted(data)
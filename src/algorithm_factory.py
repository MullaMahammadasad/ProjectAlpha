
import random
import time

from src.algorithm_candidate import AlgorithmConfig


class AlgorithmFactory:

    def build(self, config, seed=42):

        if not isinstance(config, AlgorithmConfig):
            raise TypeError(
                "Expected an AlgorithmConfig instance."
            )

        def insertion_sort_range(arr, low, high):

            for i in range(low + 1, high + 1):

                key = arr[i]
                j = i - 1

                while j >= low and arr[j] > key:
                    arr[j + 1] = arr[j]
                    j -= 1

                arr[j + 1] = key

        def choose_pivot(arr, low, high, rng):

            strategy = config.pivot_strategy

            if strategy == "first":
                return low

            if strategy == "last":
                return high

            if strategy == "middle":
                return (low + high) // 2

            if strategy == "median_of_three":

                middle = (low + high) // 2

                candidates = [
                    (arr[low], low),
                    (arr[middle], middle),
                    (arr[high], high),
                ]

                candidates.sort(key=lambda item: item[0])

                return candidates[1][1]

            if strategy == "random":
                return rng.randint(low, high)

            raise ValueError(
                f"Unsupported pivot strategy: {strategy}"
            )

        # ------------------------------------------
        # TWO-WAY PARTITION: LOMUTO
        # ------------------------------------------

        def partition_two_way(arr, low, high, rng):

            pivot_index = choose_pivot(
                arr,
                low,
                high,
                rng
            )

            # Move selected pivot to the end.
            arr[pivot_index], arr[high] = (
                arr[high],
                arr[pivot_index]
            )

            pivot = arr[high]

            boundary = low

            for current in range(low, high):

                if arr[current] < pivot:

                    arr[boundary], arr[current] = (
                        arr[current],
                        arr[boundary]
                    )

                    boundary += 1

            # Put pivot in its final position.
            arr[boundary], arr[high] = (
                arr[high],
                arr[boundary]
            )

            # The pivot is excluded from both child ranges.
            return boundary, boundary

        # ------------------------------------------
        # THREE-WAY PARTITION: DUTCH NATIONAL FLAG
        # ------------------------------------------

        def partition_three_way(arr, low, high, rng):

            pivot_index = choose_pivot(
                arr,
                low,
                high,
                rng
            )

            pivot = arr[pivot_index]

            lt = low
            current = low
            gt = high

            while current <= gt:

                if arr[current] < pivot:

                    arr[lt], arr[current] = (
                        arr[current],
                        arr[lt]
                    )

                    lt += 1
                    current += 1

                elif arr[current] > pivot:

                    arr[current], arr[gt] = (
                        arr[gt],
                        arr[current]
                    )

                    gt -= 1

                else:
                    current += 1

            # Return the complete equal-value region.
            return lt, gt

        # ------------------------------------------
        # PARTITION DISPATCHER
        # ------------------------------------------

        def partition(arr, low, high, rng):

            if config.partition_strategy == "two_way":

                return partition_two_way(
                    arr,
                    low,
                    high,
                    rng
                )

            if config.partition_strategy == "three_way":

                return partition_three_way(
                    arr,
                    low,
                    high,
                    rng
                )

            raise ValueError(
                "Unsupported partition strategy."
            )

        # ------------------------------------------
        # RECURSIVE SMALLER-SIDE-FIRST STRATEGY
        # ------------------------------------------

        def sort_smaller_side_first(arr, rng):

            def sort_range(low, high):

                while low < high:

                    current_size = high - low + 1

                    if (
                        config.insertion_threshold > 0
                        and current_size <= config.insertion_threshold
                    ):

                        insertion_sort_range(
                            arr,
                            low,
                            high
                        )

                        return

                    lt, gt = partition(
                        arr,
                        low,
                        high,
                        rng
                    )

                    left = (
                        low,
                        lt - 1
                    )

                    right = (
                        gt + 1,
                        high
                    )

                    left_size = left[1] - left[0] + 1
                    right_size = right[1] - right[0] + 1

                    if left_size < right_size:

                        if left_size > 1:
                            sort_range(*left)

                        low, high = right

                    else:

                        if right_size > 1:
                            sort_range(*right)

                        low, high = left

            sort_range(
                0,
                len(arr) - 1
            )

        # ------------------------------------------
        # EXPLICIT STACK STRATEGY
        # ------------------------------------------

        def sort_explicit_stack(arr, rng):

            if len(arr) <= 1:
                return

            stack = [
                (0, len(arr) - 1)
            ]

            while stack:

                low, high = stack.pop()

                if low >= high:
                    continue

                current_size = high - low + 1

                if (
                    config.insertion_threshold > 0
                    and current_size <= config.insertion_threshold
                ):

                    insertion_sort_range(
                        arr,
                        low,
                        high
                    )

                    continue

                lt, gt = partition(
                    arr,
                    low,
                    high,
                    rng
                )

                left = (
                    low,
                    lt - 1
                )

                right = (
                    gt + 1,
                    high
                )

                if left[0] < left[1]:
                    stack.append(left)

                if right[0] < right[1]:
                    stack.append(right)

        # ------------------------------------------
        # FINAL CANDIDATE IMPLEMENTATION
        # ------------------------------------------

        def candidate_sort(data):

            if not isinstance(data, list):
                raise TypeError(
                    "Candidate input must be a list."
                )

            arr = data.copy()

            if len(arr) <= 1:
                return arr

            rng = random.Random(seed)

            if config.recursion_strategy == "smaller_side_first":

                sort_smaller_side_first(
                    arr,
                    rng
                )

            elif config.recursion_strategy == "explicit_stack":

                sort_explicit_stack(
                    arr,
                    rng
                )

            else:

                raise ValueError(
                    "Unsupported recursion strategy."
                )

            return arr

        candidate_sort.__name__ = (
            f"evolved_sort_{config.fingerprint}"
        )

        candidate_sort.candidate_id = config.fingerprint
        candidate_sort.config = config

        return candidate_sort


# ----------------------------------------------
# FACTORY VERIFICATION
# ----------------------------------------------

if __name__ == "__main__":

    from src.algorithm_candidate import generate_all_configs

    factory = AlgorithmFactory()

    test_cases = [
        [],
        [1],
        [5, 2, 9, 1, 5, 6],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [-5, -1, -10, 0, 3],
        [7, 7, 7, 7],
        [3, -1, 3, 0, -1],
        list(range(100)),
        list(range(100, 0, -1)),
    ]

    configs = generate_all_configs()

    print("\nPROJECT ALPHA - ALGORITHM FACTORY")
    print("=" * 65)

    print(f"Configurations: {len(configs)}")

    tested = 0
    start_time = time.perf_counter()

    for index, config in enumerate(configs, start=1):

        algorithm = factory.build(config)

        for data in test_cases:

            original = data.copy()

            result = algorithm(data)

            assert result == sorted(original), (
                f"Incorrect result: {config}"
            )

            assert data == original, (
                f"Original input modified: {config}"
            )

            tested += 1

        if index % 10 == 0:

            print(
                f"Progress: {index}/100 configurations"
            )

    elapsed = time.perf_counter() - start_time

    print("\nFACTORY RESULTS")
    print("=" * 65)

    print(f"Configurations tested: {len(configs)}")
    print(f"Correctness checks: {tested}")
    print("Input preservation: Passed")
    print(f"Execution time: {elapsed:.3f} seconds")

    print("\nALL FACTORY CONFIGURATIONS PASSED")

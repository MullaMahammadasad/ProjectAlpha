
import pytest

from src.sorting_algorithms import (
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
    quick_sort_optimized,
)

ALGORITHMS = [
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
    quick_sort_optimized,
]

TEST_CASES = [
    [],
    [1],
    [5, 2, 9, 1, 5, 6],
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
    [-5, -1, -10, 0, 3],
    [7, 7, 7, 7],
    [3, -1, 3, 0, -1],
]


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("data", TEST_CASES)
def test_sorting_correctness(algorithm, data):
    assert algorithm(data) == sorted(data)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_original_input_is_not_modified(algorithm):
    data = [9, 3, 7, 1, 8]
    original = data.copy()

    algorithm(data)

    assert data == original

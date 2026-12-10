
from src.sorting_algorithms import (
    bubble_sort,
    insertion_sort,
    merge_sort,
    quick_sort,
)


class SortingSelector:

    def select_algorithm(self, data):
        if len(data) <= 1:
            return "Insertion Sort", insertion_sort

        if all(data[i] <= data[i + 1] for i in range(len(data) - 1)):
            return "Bubble Sort", bubble_sort

        if all(data[i] >= data[i + 1] for i in range(len(data) - 1)):
            return "Merge Sort", merge_sort

        return "Quick Sort", quick_sort

    def sort(self, data):
        name, algorithm = self.select_algorithm(data)

        result = algorithm(data)

        return name, result


if __name__ == "__main__":
    selector = SortingSelector()

    test_cases = {
        "Random": [9, 3, 7, 1, 8, 2, 5],
        "Sorted": [1, 2, 3, 4, 5, 6, 7],
        "Reverse": [7, 6, 5, 4, 3, 2, 1],
    }

    print("\nPROJECT ALPHA - INTELLIGENT SORTING SELECTOR")
    print("=" * 55)

    for dataset_name, data in test_cases.items():
        algorithm, result = selector.sort(data)

        print(f"\nDataset: {dataset_name}")
        print(f"Selected: {algorithm}")
        print(f"Result: {result}")

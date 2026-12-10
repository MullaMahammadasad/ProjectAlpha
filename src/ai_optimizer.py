
import random

from src.strategy_generator import StrategyGenerator
from src.algorithm_optimizer import AlgorithmOptimizer


def main():
    rng = random.Random(42)

    datasets = {
        "Random": [
            rng.randint(0, 100000)
            for _ in range(500)
        ],
        "Sorted": list(range(500)),
        "Reverse": list(range(500, 0, -1)),
        "Duplicate Heavy": [
            rng.randint(0, 10)
            for _ in range(500)
        ],
    }

    ai = StrategyGenerator()
    optimizer = AlgorithmOptimizer()

    correct = 0
    total = len(datasets)

    print("\nPROJECT ALPHA - AI OPTIMIZER")
    print("=" * 65)

    for dataset_name, data in datasets.items():
        print(f"\nDATASET: {dataset_name}")
        print("-" * 65)

        # Ask Gemini to predict the best algorithm.
        ai_choice = ai.generate_strategy(data)

        # Benchmark all trusted algorithms.
        optimizer.optimize(data)

        actual_best = optimizer.best_algorithm

        is_correct = ai_choice == actual_best

        if is_correct:
            correct += 1

        print("\nAI VS BENCHMARK")
        print(f"AI choice:       {ai_choice}")
        print(f"Actual fastest:  {actual_best}")
        print(f"Prediction:      {'CORRECT' if is_correct else 'INCORRECT'}")

    accuracy = correct / total * 100

    print("\n" + "=" * 65)
    print("FINAL AI EVALUATION")
    print("=" * 65)
    print(f"Datasets tested: {total}")
    print(f"Correct choices: {correct}")
    print(f"Incorrect choices: {total - correct}")
    print(f"AI accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()

import random

from src.strategy_generator import StrategyGenerator
from src.sorting_trainer import SortingTrainer
from src.algorithm_optimizer import AlgorithmOptimizer


def main():
    rng = random.Random(42)

    datasets = {
        "Random": [
            rng.randint(0, 100000) for _ in range(500)
        ],
        "Sorted": list(range(500)),
        "Reverse": list(range(500, 0, -1)),
        "Duplicate Heavy": [
            rng.randint(0, 10) for _ in range(500)
        ],
        "Nearly Sorted": list(range(500)),
    }

    # Make the nearly sorted dataset slightly disordered.
    for _ in range(25):
        i, j = rng.sample(range(500), 2)
        datasets["Nearly Sorted"][i], datasets["Nearly Sorted"][j] = (
            datasets["Nearly Sorted"][j],
            datasets["Nearly Sorted"][i],
        )

    print("\nPROJECT ALPHA - HYBRID OPTIMIZER")
    print("=" * 65)

    print("\nTraining machine-learning model...")
    trainer = SortingTrainer()
    trainer.train(samples_per_type=8)

    ai = StrategyGenerator()
    benchmark = AlgorithmOptimizer()

    results = {
        "Gemini": {"correct": 0, "available": 0},
        "Machine Learning": {"correct": 0, "available": 0},
    }

    for dataset_name, data in datasets.items():
        print(f"\nDATASET: {dataset_name}")
        print("-" * 65)

        # Machine-learning prediction.
        ml_choice = trainer.predict(data)
        print(f"Machine Learning selected: {ml_choice}")

        # Gemini prediction. API failures won't stop the experiment.
        try:
            ai_choice = ai.generate_strategy(data)
            results["Gemini"]["available"] += 1
        except Exception as error:
            ai_choice = None
            print(f"Gemini unavailable: {error}")

        # Benchmark all trusted algorithms.
        benchmark.optimize(data)
        actual_best = benchmark.best_algorithm

        # Compare predictions.
        ml_correct = ml_choice == actual_best

        if ml_correct:
            results["Machine Learning"]["correct"] += 1

        print("\nPREDICTION COMPARISON")
        print(f"Machine Learning: {ml_choice} - "
              f"{'CORRECT' if ml_correct else 'INCORRECT'}")

        if ai_choice is not None:
            ai_correct = ai_choice == actual_best

            if ai_correct:
                results["Gemini"]["correct"] += 1

            print(f"Gemini: {ai_choice} - "
                  f"{'CORRECT' if ai_correct else 'INCORRECT'}")
        else:
            print("Gemini: NOT AVAILABLE")

        print(f"Benchmark winner: {actual_best}")

    print("\n" + "=" * 65)
    print("FINAL HYBRID EVALUATION")
    print("=" * 65)

    for name, result in results.items():
        available = result["available"] if name == "Gemini" else len(datasets)
        correct = result["correct"]

        accuracy = (
            correct / available * 100
            if available else 0
        )

        print(f"\n{name}")
        print(f"Available predictions: {available}")
        print(f"Correct predictions: {correct}")
        print(f"Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
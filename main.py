
from src.evolution import EvolutionEngine


def main():
    print("=" * 50)
    print("       PROJECT ALPHA - EVOLUTION ENGINE")
    print("=" * 50)

    engine = EvolutionEngine(
        population_size=30,
        elite_count=5,
        mutation_scale=1.0,
        seed=42
    )

    best = engine.evolve(generations=50)

    print("\n" + "=" * 50)
    print("EVOLUTION COMPLETED")
    print("=" * 50)

    print(f"Best X:     {best.x:.6f}")
    print(f"Best Y:     {best.y:.6f}")
    print(f"Best Score: {best.score:.8f}")

    print("\nTarget: X=3, Y=-2, Score=0")


if __name__ == "__main__":
    main()

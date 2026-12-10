
import random
from dataclasses import dataclass


@dataclass
class Candidate:
    x: float
    y: float
    score: float


class EvolutionEngine:
    def __init__(
        self,
        population_size=30,
        elite_count=5,
        mutation_scale=1.0,
        seed=42
    ):
        if population_size < 2:
            raise ValueError("Population must be at least 2")

        if not 1 <= elite_count < population_size:
            raise ValueError("Invalid elite count")

        self.rng = random.Random(seed)
        self.population_size = population_size
        self.elite_count = elite_count
        self.mutation_scale = mutation_scale
        self.population = []
        self.history = []

    def evaluate(self, x, y):
        # Maximum score is 0, at x=3 and y=-2.
        return -((x - 3) ** 2 + (y + 2) ** 2)

    def initialize(self):
        self.population = []

        for _ in range(self.population_size):
            x = self.rng.uniform(-10, 10)
            y = self.rng.uniform(-10, 10)

            self.population.append(
                Candidate(x, y, self.evaluate(x, y))
            )

        self.history = []

    def evolve(self, generations=50):
        if generations < 1:
            raise ValueError("Generations must be positive")

        if not self.population:
            self.initialize()

        for generation in range(generations):
            self.population.sort(
                key=lambda candidate: candidate.score,
                reverse=True
            )

            best = self.population[0]
            self.history.append(best.score)

            print(
                f"Generation {generation + 1:03d} | "
                f"Best score: {best.score:.6f} | "
                f"x={best.x:.4f}, y={best.y:.4f}"
            )

            # Preserve the strongest candidates.
            next_population = self.population[:self.elite_count]

            # Create mutated descendants.
            while len(next_population) < self.population_size:
                parent = self.rng.choice(
                    self.population[:self.elite_count]
                )

                x = parent.x + self.rng.gauss(
                    0, self.mutation_scale
                )
                y = parent.y + self.rng.gauss(
                    0, self.mutation_scale
                )

                x = max(-10, min(10, x))
                y = max(-10, min(10, y))

                child = Candidate(
                    x, y, self.evaluate(x, y)
                )

                next_population.append(child)

            self.population = next_population

        self.population.sort(
            key=lambda candidate: candidate.score,
            reverse=True
        )

        return self.population[0]

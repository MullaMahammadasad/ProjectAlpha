
from src.evolution import EvolutionEngine


def test_engine_improves_solution():
    engine = EvolutionEngine(seed=42)

    best = engine.evolve(generations=50)

    assert best.score <= 0
    assert best.score >= engine.history[0]


def test_engine_is_reproducible():
    first = EvolutionEngine(seed=42)
    second = EvolutionEngine(seed=42)

    result1 = first.evolve(generations=20)
    result2 = second.evolve(generations=20)

    assert result1.score == result2.score


def test_invalid_population():
    try:
        EvolutionEngine(population_size=1)
        assert False, "Should reject invalid population"
    except ValueError:
        pass

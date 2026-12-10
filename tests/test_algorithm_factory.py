
import random

import pytest

from src.algorithm_candidate import (
    AlgorithmConfig,
    generate_all_configs,
)
from src.algorithm_factory import AlgorithmFactory


@pytest.fixture(scope="module")
def candidates():
    factory = AlgorithmFactory()

    return [
        factory.build(config)
        for config in generate_all_configs()
    ]


def create_test_cases():

    rng = random.Random(2026)

    return [
        [],
        [1],
        [5, 5, 5, 5, 5],
        [0, 1] * 50,
        [7, 3, 7, 2, 7, 1, 2, 3],
        list(range(128)),
        list(range(128, 0, -1)),
        [rng.randint(-100, 100) for _ in range(128)],
        [rng.randint(0, 3) for _ in range(128)],
        [rng.randint(-100000, 100000) for _ in range(256)],
    ]


@pytest.mark.parametrize(
    "data",
    create_test_cases()
)
def test_all_candidates_sort_correctly(candidates, data):

    for algorithm in candidates:

        original = data.copy()

        result = algorithm(data)

        assert result == sorted(original)

        assert data == original


def test_all_candidate_ids_are_unique():

    configs = generate_all_configs()

    fingerprints = {
        config.fingerprint
        for config in configs
    }

    assert len(configs) == 100
    assert len(fingerprints) == 100


def test_invalid_configuration_is_rejected():

    with pytest.raises(ValueError):
        AlgorithmConfig(
            pivot_strategy="invalid"
        )


def test_candidate_reproducibility():

    config = AlgorithmConfig(
        pivot_strategy="random",
        partition_strategy="three_way",
        insertion_threshold=16,
        recursion_strategy="explicit_stack",
    )

    factory = AlgorithmFactory()

    first = factory.build(config, seed=42)
    second = factory.build(config, seed=42)

    data = [
        random.Random(42).randint(-100, 100)
        for _ in range(100)
    ]

    assert first(data) == second(data)

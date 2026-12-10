
import pytest

from src.algorithm_candidate import AlgorithmCandidate, AlgorithmConfig
from src.algorithm_evaluator import AlgorithmEvaluator


def test_trusted_algorithms_pass():

    evaluator = AlgorithmEvaluator(
        timeout_seconds=15,
        repeats=3
    )

    data = [9, 3, 7, 1, 8, 2, 6, 4, 5]

    algorithms = [
        "Bubble",
        "Insertion",
        "Merge",
        "Quick",
        "Optimized Quick",
    ]

    results = evaluator.evaluate_many(
        algorithms,
        data,
        seed=42
    )

    assert set(results) == set(algorithms)

    for result in results.values():

        assert result.passed
        assert result.input_preserved
        assert not result.timed_out

        assert result.median_time_seconds > 0
        assert len(result.timings_seconds) == 3


def test_unknown_algorithm_is_rejected():

    evaluator = AlgorithmEvaluator()

    with pytest.raises(ValueError):
        evaluator.evaluate(
            "Unknown Algorithm",
            [3, 2, 1]
        )


def test_non_integer_input_is_rejected():

    evaluator = AlgorithmEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate(
            "Merge",
            [3, "invalid", 1]
        )


def test_input_must_be_a_list():

    evaluator = AlgorithmEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate(
            "Merge",
            (3, 2, 1)
        )


def test_input_size_limit():

    evaluator = AlgorithmEvaluator(
        max_input_size=5
    )

    with pytest.raises(ValueError):
        evaluator.evaluate(
            "Merge",
            [5, 4, 3, 2, 1, 0]
        )


def test_timeout_is_reported_and_worker_stopped():

    evaluator = AlgorithmEvaluator(
        timeout_seconds=0.000001,
        repeats=3
    )

    result = evaluator.evaluate(
        "Merge",
        [5, 4, 3, 2, 1]
    )

    assert result.timed_out
    assert not result.passed
    assert result.error is not None
 
def test_candidate_evaluation_updates_candidate():
    evaluator = AlgorithmEvaluator(timeout_seconds=15, repeats=3)

    config = AlgorithmConfig(
        pivot_strategy="middle",
        partition_strategy="three_way",
        insertion_threshold=16,
        recursion_strategy="smaller_side_first"
    )

    candidate = AlgorithmCandidate(config)

    data = [9, 2, 7, 1, 5, 3, 8, 4, 6, 2, 9, 1]

    result = evaluator.evaluate_candidate(candidate, data)

    assert result.passed, result.error
    assert result.candidate_id == candidate.candidate_id
    assert result.fitness > 0

    assert candidate.evaluated is True
    assert candidate.correct is True
    assert candidate.median_time == result.median_time_seconds
    assert candidate.fitness == result.fitness


def test_evaluator_rejects_duplicate_candidates():
    evaluator = AlgorithmEvaluator(timeout_seconds=15, repeats=3)

    config = AlgorithmConfig(
        pivot_strategy="middle",
        partition_strategy="three_way",
        insertion_threshold=16,
        recursion_strategy="smaller_side_first"
    )

    candidate_1 = AlgorithmCandidate(config)
    candidate_2 = AlgorithmCandidate(config)

    with pytest.raises(ValueError):
        evaluator.evaluate_candidates(
            [candidate_1, candidate_2],
            [9, 4, 2, 7, 1, 5]
        )

def test_python_sorted_baseline_passes():

    evaluator = AlgorithmEvaluator(
        timeout_seconds=15,
        repeats=3,
    )

    data = [9, 2, 7, 1, 5, 3, 8, 4, 6]
    original = data.copy()

    result = evaluator.evaluate(
        "Python sorted",
        data,
    )

    assert result.passed, result.error
    assert result.input_preserved
    assert result.median_time_seconds > 0
    assert result.fitness > 0
    assert data == original
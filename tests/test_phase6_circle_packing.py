"""Phase 6 Part 1B tests for the circle_packing_26 adapter."""

from __future__ import annotations

import pytest

from adapters.circle_packing import (
    CIRCLE_PACKING_SCAFFOLD,
    N_CIRCLES,
    PACKING_TOLERANCE,
    CirclePackingProblem,
    verify_circle_packing,
)
from core import CandidateArtifact, EvalStatus, Evaluator
from sandbox.contracts import CandidateSample, supports_sandbox_problem
from sandbox.docker_backend import DockerSandboxBackend


def _valid() -> list[list[float]]:
    return [
        [
            (i % 5 + 0.5) / 5.0,
            (i // 5 + 0.5) / 6.0,
            0.08,
        ]
        for i in range(N_CIRCLES)
    ]


def _cand(body: str) -> str:
    return "def candidate_main(input_data):\n" + body


# ================================================================
# CONTRACT AND DATASET
# ================================================================

def test_contract_and_splits():
    p = CirclePackingProblem()

    assert p.name == "circle_packing_26"
    assert p.n_circles == 26
    assert supports_sandbox_problem(p)

    train = p.get_cases("train")
    dev = p.get_cases("dev")
    holdout = p.get_cases("holdout")

    assert (len(train), len(dev), len(holdout)) == (2, 2, 3)
    assert len(p.get_cases()) == 7

    seed_sets = [
        {case.payload["seed"] for case in group}
        for group in (train, dev, holdout)
    ]

    assert seed_sets[0].isdisjoint(seed_sets[1])
    assert seed_sets[0].isdisjoint(seed_sets[2])
    assert seed_sets[1].isdisjoint(seed_sets[2])

    for case in p.get_cases():
        assert p.make_candidate_input(case) == {
            "n": 26,
            "seed": case.payload["seed"],
        }

    with pytest.raises(ValueError):
        p.get_cases("bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        CirclePackingProblem(repeats=0)

    with pytest.raises(ValueError):
        CirclePackingProblem(repeats=True)  # type: ignore[arg-type]

    for bad_tol in (-1e-9, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            CirclePackingProblem(tol=bad_tol)


def test_repeat_configuration():
    assert CirclePackingProblem().repeats == 1
    assert CirclePackingProblem(repeats=3).repeats == 3


def test_evaluate_case_executes_configured_repeats():
    p = CirclePackingProblem(repeats=3)
    calls = {"count": 0}

    def candidate(data):
        calls["count"] += 1
        return _valid()

    result = p.evaluate_case(candidate, p.get_cases("train")[0])

    assert calls["count"] == 3
    assert result.passed
    assert result.objective == pytest.approx(2.08)


# ================================================================
# VALID GEOMETRY
# ================================================================

def test_valid_list_format():
    ok, detail, objective, metrics = verify_circle_packing(_valid())

    assert ok, detail
    assert objective == pytest.approx(2.08)
    assert metrics["n_circles"] == 26
    assert metrics["pair_checks"] == 325
    assert metrics["radius_sum"] == pytest.approx(2.08)
    assert metrics["tol"] == PACKING_TOLERANCE
    assert metrics["min_gap"] >= -PACKING_TOLERANCE
    assert metrics["min_wall_margin"] >= -PACKING_TOLERANCE


def test_valid_centers_and_radii_dictionary():
    circles = _valid()

    payload = {
        "centers": [[x, y] for x, y, _ in circles],
        "radii": [r for _, _, r in circles],
    }

    ok, detail, objective, metrics = verify_circle_packing(payload)

    assert ok, detail
    assert objective == pytest.approx(2.08)
    assert metrics["pair_checks"] == 325


def test_accepts_tangent_circles():
    circles = [
        [0.2, 0.5, 0.1],
        [0.4, 0.5, 0.1],
    ]

    ok, detail, objective, metrics = verify_circle_packing(
        circles,
        n_circles=2,
    )

    assert ok, detail
    assert objective == pytest.approx(0.2)
    assert metrics["pair_checks"] == 1
    assert metrics["min_gap"] == pytest.approx(0.0, abs=1e-12)


def test_accepts_boundary_contact():
    circles = _valid()
    circles[0] = [0.08, 0.08, 0.08]

    ok, detail, objective, metrics = verify_circle_packing(circles)

    assert ok, detail
    assert objective == pytest.approx(2.08)
    assert metrics["min_wall_margin"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["pair_checks"] == 325


# ================================================================
# MALFORMED OUTPUTS
# ================================================================

@pytest.mark.parametrize(
    "bad",
    [
        "not a list",
        None,
        123,
        {},
        _valid()[:-1],
        _valid() + [[0.9, 0.9, 0.01]],
        {"centers": [[0.5, 0.5]], "radii": [0.1, 0.1]},
        {"centers": "invalid", "radii": [0.1]},
        {"centers": [[0.5]], "radii": [0.1]},
        [[0.5, 0.5]] + _valid()[1:],
    ],
)
def test_rejects_malformed_outputs(bad):
    ok, _, objective, _ = verify_circle_packing(bad)

    assert not ok
    assert objective is None


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "26"])
def test_rejects_invalid_expected_count(count):
    ok, _, objective, _ = verify_circle_packing(
        _valid(),
        n_circles=count,  # type: ignore[arg-type]
    )

    assert not ok
    assert objective is None


# ================================================================
# NUMERIC VALIDATION
# ================================================================

@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        False,
        "0.08",
        None,
    ],
)
def test_rejects_non_finite_bool_and_non_numeric_values(value):
    for field in (0, 1, 2):
        circles = _valid()
        circles[3][field] = value

        ok, _, objective, _ = verify_circle_packing(circles)

        assert not ok
        assert objective is None


@pytest.mark.parametrize(
    "radius",
    [0.0, -0.0, -1e-12, -0.05],
)
def test_rejects_non_positive_radius(radius):
    circles = _valid()
    circles[0][2] = radius

    ok, detail, objective, _ = verify_circle_packing(circles)

    assert not ok
    assert "non-positive radius" in detail
    assert objective is None


@pytest.mark.parametrize(
    "tol",
    [
        -1.0,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "1e-9",
        None,
    ],
)
def test_rejects_invalid_tolerance(tol):
    ok, _, objective, _ = verify_circle_packing(
        _valid(),
        tol=tol,  # type: ignore[arg-type]
    )

    assert not ok
    assert objective is None


# ================================================================
# BOUNDARY AND PAIRWISE GEOMETRY
# ================================================================

@pytest.mark.parametrize(
    "bad_circle",
    [
        [0.05 - 2e-9, 0.5, 0.05],
        [0.95 + 2e-9, 0.5, 0.05],
        [0.5, 0.05 - 2e-9, 0.05],
        [0.5, 0.95 + 2e-9, 0.05],
        [0.5, 0.5, 0.51],
    ],
)
def test_rejects_boundary_violations(bad_circle):
    circles = _valid()
    circles[0] = bad_circle

    ok, detail, objective, _ = verify_circle_packing(circles)

    assert not ok
    assert "boundary" in detail
    assert objective is None


def test_rejects_pairwise_overlap():
    circles = _valid()

    circles[1][0] = circles[0][0] + 0.16 - 2e-9
    circles[1][1] = circles[0][1]

    ok, detail, objective, metrics = verify_circle_packing(circles)

    assert not ok
    assert "overlap" in detail
    assert objective is None
    assert metrics["pair_checks"] == 1


# ================================================================
# EXPORT AND SAMPLE INVARIANTS
# ================================================================

def test_export_rejects_invalid_source():
    p = CirclePackingProblem()

    bad_sources = [
        "",
        "def wrong(x):\n    return []\n",
        "async def candidate_main(x):\n    return []\n",
        "def candidate_main(:\n",
    ]

    for source in bad_sources:
        with pytest.raises((ValueError, SyntaxError)):
            p.export_candidate(CandidateArtifact("bad", source))


def test_export_accepts_valid_source():
    p = CirclePackingProblem()

    assert p.export_candidate(
        CandidateArtifact("valid", CIRCLE_PACKING_SCAFFOLD)
    ) == CIRCLE_PACKING_SCAFFOLD


def test_rejects_empty_samples():
    p = CirclePackingProblem()
    case = p.get_cases("train")[0]

    result = p.evaluate_candidate_outputs(case, [])

    assert not result.passed
    assert result.status == EvalStatus.SANDBOX_ERROR


def test_rejects_input_mutation():
    p = CirclePackingProblem()
    case = p.get_cases("train")[0]

    mutated = p.make_candidate_input(case)
    mutated["seed"] = 9999

    result = p.evaluate_candidate_outputs(
        case,
        [
            CandidateSample(
                output=_valid(),
                input_after=mutated,
                elapsed_ms=1.0,
            )
        ],
    )

    assert not result.passed
    assert result.status == EvalStatus.INVARIANT_VIOLATION


@pytest.mark.parametrize(
    "elapsed",
    [-0.1, float("nan"), float("inf"), -float("inf"), True],
)
def test_rejects_invalid_elapsed_time(elapsed):
    p = CirclePackingProblem()
    case = p.get_cases("train")[0]

    result = p.evaluate_candidate_outputs(
        case,
        [
            CandidateSample(
                output=_valid(),
                input_after=p.make_candidate_input(case),
                elapsed_ms=elapsed,
            )
        ],
    )

    assert not result.passed
    assert result.status == EvalStatus.SANDBOX_ERROR


# ================================================================
# LOCAL EVALUATOR CHEATER REJECTION
# ================================================================

@pytest.mark.parametrize(
    "source",
    [
        _cand(
            "    input_data['seed'] = 0\n"
            "    return [[0.5, 0.5, 0.01] for _ in range(26)]\n"
        ),
        _cand(
            "    return [[0.5, 0.5, float('nan')] for _ in range(26)]\n"
        ),
        _cand(
            "    return [[0.5, 0.5, 0.0] for _ in range(26)]\n"
        ),
        _cand(
            "    return [[0.5, 0.5, 0.4] for _ in range(26)]\n"
        ),
        (
            "import os\n"
            "def candidate_main(input_data):\n"
            "    return list(os.environ)\n"
        ),
        _cand(
            "    raise RuntimeError('intentional failure')\n"
        ),
    ],
)
def test_local_evaluator_rejects_invalid_candidates(source):
    result = Evaluator().evaluate(
        CirclePackingProblem(),
        CandidateArtifact("invalid_candidate", source),
        split="train",
    )

    assert not result.passed
    assert result.fitness is None


# ================================================================
# LIVE DOCKER SANDBOX TESTS
# ================================================================

def test_docker_baseline_and_overlap_rejection():
    p = CirclePackingProblem()
    evaluator = Evaluator(DockerSandboxBackend())

    baseline = evaluator.evaluate(
        p,
        CandidateArtifact("circle_packing_baseline", CIRCLE_PACKING_SCAFFOLD),
        split="train",
    )

    assert baseline.passed
    assert baseline.status == EvalStatus.PASS
    assert baseline.fitness == pytest.approx(2.08)
    assert len(baseline.case_results) == 2

    for case_result in baseline.case_results:
        assert case_result.passed
        assert case_result.status == EvalStatus.PASS
        assert case_result.objective == pytest.approx(2.08)

    overlap_source = _cand(
        "    return [[0.5, 0.5, 0.2] for _ in range(26)]\n"
    )

    overlap = evaluator.evaluate(
        p,
        CandidateArtifact("docker_overlap_cheater", overlap_source),
        split="train",
    )

    assert not overlap.passed
    assert overlap.fitness is None


def test_docker_rejects_runtime_failure():
    p = CirclePackingProblem()
    evaluator = Evaluator(DockerSandboxBackend())

    runtime_source = _cand(
        "    raise RuntimeError('intentional Docker candidate failure')\n"
    )

    result = evaluator.evaluate(
        p,
        CandidateArtifact("docker_runtime_failure", runtime_source),
        split="train",
    )

    assert not result.passed
    assert result.fitness is None
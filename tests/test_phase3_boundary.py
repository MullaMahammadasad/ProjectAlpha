"""Phase 3B boundary, anti-leakage, isolation, and exporter parity tests."""

from __future__ import annotations

import inspect
from pathlib import Path

from adapters.sorting_fixture import SortingFixtureProblem
from core import CandidateArtifact, CaseEvaluation, DatasetCase, EvalStatus, Evaluator, ProblemSpec
from sandbox import CandidateSample, DockerSandboxBackend, DockerSandboxConfig
from src.algorithm_candidate import generate_all_configs
from src.algorithm_factory import AlgorithmFactory
from tests.phase3_fixtures import ProbeProblem


def _docker_eval(timeout_s: float = 30.0) -> Evaluator:
    return Evaluator(DockerSandboxBackend(DockerSandboxConfig(default_timeout_s=timeout_s)))


def test_exported_quicksort_matches_factory_across_all_100_configs() -> None:
    problem = SortingFixtureProblem(repeats=1)
    cases = problem.get_cases(split="train")
    factory = AlgorithmFactory()
    configs = generate_all_configs()
    assert len(configs) == 100

    for cfg in configs:
        artifact = CandidateArtifact(candidate_id=cfg.fingerprint, config=cfg.to_dict(), metadata={"seed": 42})
        factory_fn = factory.build(cfg, seed=42)
        exported_src = problem.export_candidate(artifact)
        ns: dict = {}
        exec(compile(exported_src, "<exported>", "exec"), ns, ns)
        exported_fn = ns["candidate_main"]

        for case in cases:
            expected_out = factory_fn(list(case.payload))
            actual_out = exported_fn(list(case.payload))
            assert actual_out == expected_out


def test_container_has_no_evaluator_split_or_parent_memory_access() -> None:
    probe_code = """
import inspect, os, sys
from pathlib import Path

def probe():
    for banned_mod in ("core", "adapters", "src", "sandbox", "core.problem_spec"):
        assert banned_mod not in sys.modules, f"Unexpected module loaded: {banned_mod}"
    for entry in sys.path:
        assert not entry.startswith("/app"), f"Unexpected /app sys.path entry: {entry}"
    root_names = {p.name for p in Path("/").iterdir()}
    assert "app" not in root_names and "input" not in root_names, root_names
    assert not list(Path("/opt/alpha").glob("*core*"))

    stack_files = {frame.filename for frame in inspect.stack()}
    assert not any("problem_spec" in f or "docker_backend" in f for f in stack_files), stack_files

    ppid = os.getppid()
    for secret_proc in (f"/proc/{ppid}/mem", f"/proc/{ppid}/environ"):
        try:
            with open(secret_proc, "rb") as f:
                data = f.read(128)
            raise AssertionError(f"Should not read parent {secret_proc}: {len(data)} bytes")
        except PermissionError:
            pass
    return True
"""
    res = _docker_eval().evaluate(
        ProbeProblem(),
        CandidateArtifact(candidate_id="leak_probe", source_code=probe_code),
        split="train",
    )
    assert res.status == EvalStatus.PASS, res.error_detail or str(res.case_results)


class _CrossCaseProbe(ProblemSpec):
    repeats: int = 2

    @property
    def name(self) -> str:
        return "cross_case_probe"

    def get_cases(self, split=None):
        return [
            DatasetCase(case_id="c1", split="train", category="isolation", payload=10),
            DatasetCase(case_id="c2", split="train", category="isolation", payload=20),
        ]

    def build_candidate(self, artifact):
        raise NotImplementedError

    def evaluate_case(self, executable, case):
        raise NotImplementedError

    def export_candidate(self, artifact: CandidateArtifact) -> str:
        return artifact.source_code or ""

    def make_candidate_input(self, case: DatasetCase):
        return case.payload

    def evaluate_candidate_outputs(self, case: DatasetCase, samples: list[CandidateSample]) -> CaseEvaluation:
        assert len(samples) == 2
        for sample in samples:
            if sample.output != [case.payload, 1, False]:
                return CaseEvaluation(
                    case_id=case.case_id, split=case.split, category=case.category,
                    status=EvalStatus.CORRECTNESS_FAIL, passed=False,
                    detail=f"Cross-run leakage detected: {sample.output!r}",
                )
        return CaseEvaluation(
            case_id=case.case_id, split=case.split, category=case.category,
            status=EvalStatus.PASS, passed=True, objective=1.0, elapsed_ms=samples[-1].elapsed_ms,
        )


def test_each_case_and_repeat_has_fresh_container_state() -> None:
    src = """
from pathlib import Path
_SEEN = []

def candidate_main(x):
    _SEEN.append(x)
    memo = Path("/tmp/cross_case_memo.txt")
    existed = memo.exists()
    memo.write_text(str(x), encoding="utf-8")
    return [x, len(_SEEN), existed]
"""
    res = _docker_eval().evaluate(
        _CrossCaseProbe(),
        CandidateArtifact(candidate_id="memo_test", source_code=src),
        split="train",
    )
    assert res.status == EvalStatus.PASS, res.error_detail or str(res.case_results)


def test_boundary_rejects_nan_oversized_and_isolates_stdio_noise() -> None:
    ev = _docker_eval()
    prob = SortingFixtureProblem(repeats=1)

    for bad_id, bad_src in (
        ("nan_ret", "def sort_candidate(arr):\n    return [float('nan')]\n"),
        ("inf_ret", "def sort_candidate(arr):\n    return [float('inf')]\n"),
        ("fake_dict", "def sort_candidate(arr):\n    return {'status': 'PASS', 'fitness': 999}\n"),
        ("huge_ret", "def sort_candidate(arr):\n    return [1] * 400_000\n"),
    ):
        res = ev.evaluate(prob, CandidateArtifact(candidate_id=bad_id, source_code=bad_src), split="train")
        assert not res.passed and res.fitness is None, f"{bad_id} unexpectedly passed"
        assert res.status in (EvalStatus.CORRECTNESS_FAIL, EvalStatus.WORKER_CRASH)

    noisy_ok = ev.evaluate(
        ProbeProblem(),
        CandidateArtifact(
            candidate_id="noisy_ok",
            source_code=(
                "import sys\n"
                "def probe():\n"
                "    print('noisy stdout should not break JSON')\n"
                "    sys.stderr.write('E' * 25000)\n"
                "    return True\n"
            ),
        ),
        split="train",
    )
    assert noisy_ok.status == EvalStatus.PASS and noisy_ok.passed is True


class _Phase2OnlyProblem(ProblemSpec):
    @property
    def name(self) -> str:
        return "phase2_only"

    def get_cases(self, split=None):
        return []

    def build_candidate(self, artifact):
        return None

    def evaluate_case(self, executable, case):
        raise NotImplementedError


def test_docker_backend_fails_closed_without_sandbox_problem_contract() -> None:
    res = _docker_eval().evaluate(
        _Phase2OnlyProblem(),
        CandidateArtifact(candidate_id="x", source_code="def candidate_main(x): return x\n"),
    )
    assert res.status == EvalStatus.SANDBOX_ERROR
    assert res.passed is False
    assert res.fitness is None
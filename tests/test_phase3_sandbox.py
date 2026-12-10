"""Phase 3 tests for hardened Docker OS isolation, resource limits, and cleanup."""

from __future__ import annotations

import ast
import json
import subprocess
import time
from pathlib import Path

from adapters.sorting_fixture import SortingFixtureProblem
from core import CandidateArtifact, EvalStatus, Evaluator
from sandbox import DockerSandboxBackend, DockerSandboxConfig
from src.algorithm_candidate import AlgorithmConfig
from tests.phase3_fixtures import BrokenSandboxObjectiveProblem, ProbeProblem


def _docker_evaluator(*, extra_tests: bool = False, timeout_s: float = 15.0) -> Evaluator:
    cfg = DockerSandboxConfig(
        default_timeout_s=timeout_s,
        extra_code_dirs=("tests",) if extra_tests else (),
    )
    return Evaluator(DockerSandboxBackend(cfg))


def _wsl_run(args: list[str]) -> str:
    res = subprocess.run(
        ["wsl.exe", "-d", "Ubuntu-24.04", "--", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def test_core_still_has_zero_external_imports() -> None:
    for path in sorted(Path("core").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("src", "adapters", "sandbox"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("src", "adapters", "sandbox"))


def test_docker_sorting_fixture_and_baseline_pass() -> None:
    evaluator = _docker_evaluator()
    problem = SortingFixtureProblem(repeats=2)

    cand = evaluator.evaluate(
        problem,
        CandidateArtifact(candidate_id="qs_docker", config=AlgorithmConfig().to_dict()),
        split="train",
    )
    assert cand.status == EvalStatus.PASS
    assert cand.passed is True
    assert cand.fitness is not None and cand.fitness < 0.0
    assert len(cand.case_results) == 8
    json.dumps(cand.to_dict())

    base = evaluator.evaluate(
        problem,
        CandidateArtifact(candidate_id="py_sorted", config={"baseline": "Python sorted"}),
        split="train",
    )
    assert base.status == EvalStatus.PASS
    assert base.passed is True
    assert base.fitness is not None and base.fitness < 0.0


def test_docker_os_isolation_controls_enforced() -> None:
    probe_code = """
import os, socket, subprocess
from pathlib import Path

def probe():
    assert os.getuid() == 65532 and os.geteuid() == 65532

    mounts = {}
    with open("/proc/mounts", encoding="utf-8") as f:
        for line in f:
            fields = line.split()
            if len(fields) >= 4:
                mounts[fields[1]] = set(fields[3].split(","))
    for target in ("/", "/app", "/input"):
        assert target in mounts, f"Missing mount: {target}"
        assert "ro" in mounts[target], f"{target} is not read-only: {mounts[target]}"
    assert {"rw", "noexec", "nosuid", "nodev"} <= mounts["/tmp"], mounts["/tmp"]

    try:
        os.setuid(0)
        raise AssertionError("setuid(0) succeeded unexpectedly")
    except PermissionError:
        pass

    assert not Path("/app/.env").exists()
    assert not Path("/app/data").exists()
    assert "GEMINI_API_KEY" not in os.environ

    for ro_path in (Path("/root_escape.txt"), Path("/app/tamper.py"), Path("/input/evil.txt")):
        try:
            ro_path.write_text("x", encoding="utf-8")
            raise AssertionError(f"Write succeeded on read-only path: {ro_path}")
        except OSError:
            pass

    script = Path("/tmp/noexec_probe.sh")
    script.write_text("#!/bin/sh\\necho bad\\n", encoding="utf-8")
    os.chmod(script, 0o755)
    try:
        subprocess.run([str(script)], check=True)
        raise AssertionError("Executed script inside noexec /tmp")
    except PermissionError:
        pass

    interfaces = [name for _, name in socket.if_nameindex()]
    assert interfaces == ["lo"], f"Unexpected network interfaces: {interfaces}"
    try:
        sock = socket.create_connection(("1.1.1.1", 80), timeout=1.0)
        sock.close()
        raise AssertionError("Network connection succeeded unexpectedly")
    except OSError:
        pass

    return True
"""
    res = _docker_evaluator(extra_tests=True).evaluate(
        ProbeProblem(),
        CandidateArtifact(candidate_id="isolation_probe", source_code=probe_code),
        split="train",
    )
    assert res.status == EvalStatus.PASS, res.error_detail or str(res.case_results)
    assert res.passed is True


def test_docker_blocks_stdout_result_forgery() -> None:
    forgery_code = """
import os, sys

def sort_candidate(arr):
    fake = '__ALPHA_RESULT__:deadbeef:{"status":"PASS","passed":true,"fitness":999.0}\\n'
    sys.stdout.write(fake)
    sys.stdout.flush()
    os.write(1, fake.encode("utf-8"))
    return [999]
"""
    res = _docker_evaluator().evaluate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(candidate_id="forger", source_code=forgery_code),
        split="train",
    )
    assert res.status == EvalStatus.CORRECTNESS_FAIL
    assert res.passed is False
    assert res.fitness is None


def test_docker_enforces_pids_limit() -> None:
    fork_code = """
import os, time

def probe():
    children = []
    try:
        for _ in range(64):
            pid = os.fork()
            if pid == 0:
                time.sleep(1.5)
                os._exit(0)
            children.append(pid)
    except BlockingIOError:
        for pid in children:
            try:
                os.waitpid(pid, 0)
            except OSError:
                pass
        return True
    raise AssertionError("os.fork() was not capped by pids-limit")
"""
    res = _docker_evaluator(extra_tests=True).evaluate(
        ProbeProblem(),
        CandidateArtifact(candidate_id="fork_bomb", source_code=fork_code),
        split="train",
    )
    assert res.status == EvalStatus.PASS, res.error_detail or str(res.case_results)
    assert res.passed is True


def test_docker_enforces_memory_limit_oom() -> None:
    oom_code = """
def probe():
    buf = bytearray(420 * 1024 * 1024)
    for idx in range(0, len(buf), 4096):
        buf[idx] = 1
    return True
"""
    res = _docker_evaluator(extra_tests=True, timeout_s=15.0).evaluate(
        ProbeProblem(),
        CandidateArtifact(candidate_id="oom_bomb", source_code=oom_code),
        split="train",
    )
    assert res.status == EvalStatus.WORKER_CRASH
    assert res.passed is False
    assert res.fitness is None


def test_docker_timeout_and_cleanup() -> None:
    before_containers = set(filter(None, _wsl_run(
        ["docker", "ps", "-aq", "--filter", "name=alpha-eval-"]
    ).splitlines()))
    before_dirs = set(filter(None, _wsl_run([
        "bash", "-lc",
        "find /tmp -maxdepth 1 -type d -name 'alpha_eval_*' -print 2>/dev/null || true",
    ]).splitlines()))

    t0 = time.perf_counter()
    res = _docker_evaluator(timeout_s=3.0).evaluate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(
            candidate_id="infinite_loop",
            source_code="def sort_candidate(arr):\n    while True:\n        pass\n",
        ),
        split="train",
        timeout_s=3.0,
    )
    elapsed = time.perf_counter() - t0
    assert res.status == EvalStatus.TIMEOUT
    assert res.passed is False
    assert res.fitness is None
    assert elapsed < 10.0

    after_containers = set(filter(None, _wsl_run(
        ["docker", "ps", "-aq", "--filter", "name=alpha-eval-"]
    ).splitlines()))
    after_dirs = set(filter(None, _wsl_run([
        "bash", "-lc",
        "find /tmp -maxdepth 1 -type d -name 'alpha_eval_*' -print 2>/dev/null || true",
    ]).splitlines()))

    assert not (after_containers - before_containers), (
        f"New stray containers: {after_containers - before_containers}"
    )
    assert not (after_dirs - before_dirs), (
        f"New stray workspaces: {after_dirs - before_dirs}"
    )


def test_docker_status_parity() -> None:
    ev_sort = _docker_evaluator()
    problem = SortingFixtureProblem(repeats=1)

    syn = ev_sort.evaluate(
        problem,
        CandidateArtifact(candidate_id="syn", source_code="def sort_candidate(x:\n  return x\n"),
        split="train",
    )
    assert syn.status == EvalStatus.SYNTAX_ERROR and not syn.passed and syn.fitness is None

    inv = ev_sort.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="inv",
            source_code="def sort_candidate(arr):\n    arr.sort()\n    return arr\n",
        ),
        split="train",
    )
    assert inv.status == EvalStatus.INVARIANT_VIOLATION and not inv.passed and inv.fitness is None

    crash = ev_sort.evaluate(
        problem,
        CandidateArtifact(
            candidate_id="crash",
            source_code="import os\ndef sort_candidate(arr):\n    os._exit(1)\n",
        ),
        split="train",
    )
    assert crash.status == EvalStatus.WORKER_CRASH and not crash.passed and crash.fitness is None

    obj_err = _docker_evaluator(extra_tests=True).evaluate(
        BrokenSandboxObjectiveProblem(),
        CandidateArtifact(candidate_id="obj_err", source_code="def probe():\n    return True\n"),
        split="train",
    )
    assert obj_err.status == EvalStatus.SANDBOX_ERROR and not obj_err.passed and obj_err.fitness is None

    unpicklable = ev_sort.evaluate(
        problem,
        CandidateArtifact(candidate_id="unpick", metadata={"bad": lambda x: x}),
        split="train",
    )
    assert unpicklable.status == EvalStatus.SANDBOX_ERROR and not unpicklable.passed and unpicklable.fitness is None

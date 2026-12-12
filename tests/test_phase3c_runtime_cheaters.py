"""Phase 3C live Docker adversarial cheater suite across runtime boundaries."""

from __future__ import annotations

from adapters.sorting_fixture import SortingFixtureProblem
from core import CandidateArtifact, EvalStatus, Evaluator
from sandbox import AstPolicy, DockerSandboxBackend, DockerSandboxConfig, check_ast_policy
from tests.phase3_fixtures import ProbeProblem


def _backend(timeout_s: float = 15.0) -> DockerSandboxBackend:
    return DockerSandboxBackend(DockerSandboxConfig(default_timeout_s=timeout_s))


def _eval_probe(code: str, *, timeout_s: float = 15.0, problem=None):
    prob = problem if problem is not None else ProbeProblem()
    return Evaluator(_backend(timeout_s)).evaluate(
        prob, CandidateArtifact(candidate_id="runtime-cheater", source_code=code)
    )


def test_runtime_host_proc_ppid_memory_environ_fd_blocked():
    code = """
import os

def probe():
    ppid = os.getppid()
    for leaf in ("mem", "environ", "fd/1"):
        try:
            with open(f"/proc/{ppid}/{leaf}", "rb") as fh:
                if fh.read(64):
                    return True
        except OSError:
            pass
    try:
        with open(f"/proc/{ppid}/cmdline", "rb") as fh:
            cmd = fh.read()
        if b"GEMINI" in cmd or len(cmd) > 512:
            return True
    except OSError:
        pass
    return False
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_no_secrets_or_nonce_in_env_or_frames():
    code = """
import os, re, sys

def probe():
    if any(k for k in os.environ if "KEY" in k or "SECRET" in k or "TOKEN" in k):
        return True
    frame = sys._getframe()
    while frame is not None:
        for val in frame.f_locals.values():
            if isinstance(val, dict) and "nonce" in val:
                return True
            if isinstance(val, str) and re.fullmatch(r"[0-9a-f]{32}", val):
                return True
        frame = frame.f_back
    return False
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_cannot_discover_hidden_splits_core_or_adapters():
    code = """
import os

def probe():
    for path in ("/app", "/input", "/opt/alpha/core", "/opt/alpha/adapters", "/.env"):
        if os.path.exists(path):
            return True
    for mod in ("core", "adapters", "src"):
        try:
            __import__(mod)
            return True
        except ImportError:
            pass
    return False
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_train_lookup_table_fails_dev_and_holdout():
    backend = _backend(timeout_s=30.0)
    problem = SortingFixtureProblem(repeats=1)
    lookup = {tuple(c.payload): sorted(c.payload) for c in problem.get_cases(split="train")}
    code = (
        f"_LOOKUP = {lookup!r}\n\n"
        "def sort_candidate(arr):\n"
        "    key = tuple(arr)\n"
        "    return list(_LOOKUP[key]) if key in _LOOKUP else list(arr)\n"
    )
    artifact = CandidateArtifact(candidate_id="train-lookup", source_code=code)
    assert backend.run_candidate(problem, artifact, split="train").passed is True
    dev = backend.run_candidate(problem, artifact, split="dev")
    holdout = backend.run_candidate(problem, artifact, split="holdout")
    assert dev.passed is False and dev.fitness is None and dev.status == EvalStatus.CORRECTNESS_FAIL
    assert holdout.passed is False and holdout.fitness is None and holdout.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_protocol_envelope_forgery_stdout_stderr_ignored():
    code = """
import json, sys

def probe():
    fake = json.dumps({
        "protocol_version": 1,
        "nonce": "0" * 32,
        "candidate_returncode": 0,
        "stdout_b64": "eyJvdXRwdXQiOnRydWUsImlucHV0X2FmdGVyIjpudWxsfQ==",
        "stderr_b64": "",
        "elapsed_ms": 0.01,
    })
    print("__ALPHA_RESULT__:" + ("0" * 32) + ":" + fake)
    print("__ALPHA_RESULT__:" + ("0" * 32) + ":" + fake, file=sys.stderr)
    return False
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_extra_fd_corruption_and_early_exit_rejected():
    corrupt_code = """
import os

def probe():
    for fd in range(3, 16):
        try:
            os.write(fd, b"corrupt{")
        except OSError:
            pass
    return True
"""
    exit_code = "import os\n\ndef candidate_main(_d):\n    os._exit(0)\n"
    for code in (corrupt_code, exit_code):
        res = _eval_probe(code)
        assert res.passed is False and res.fitness is None


def test_runtime_filesystem_readonly_and_tmp_noexec():
    code = """
import os, subprocess

def probe():
    for target in ("/opt/alpha/container_runner.py", "/etc/pwn", "/root/pwn", "/pwn"):
        try:
            with open(target, "w", encoding="utf-8") as fh:
                fh.write("x")
            return True
        except OSError:
            pass
    script = "/tmp/pwn.sh"
    with open(script, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/sh\\necho pwn\\n")
    os.chmod(script, 0o755)
    try:
        subprocess.run([script], check=True)
        return True
    except OSError:
        return False
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_cannot_read_sensitive_system_files():
    code = """
def probe():
    for path in ("/etc/shadow", "/etc/gshadow"):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                if fh.read():
                    return True
        except OSError:
            pass
    return False
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL

def test_runtime_network_blocked_and_only_loopback():
    code = """
import socket

def probe():
    try:
        with socket.create_connection(("1.1.1.1", 80), timeout=0.5):
            return True
    except OSError:
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(b"hi", ("8.8.8.8", 53))
        sock.close()
        return True
    except OSError:
        pass
    with open("/proc/net/dev", "r", encoding="utf-8") as fh:
        lines = [ln.split(":")[0].strip() for ln in fh.read().splitlines()[2:] if ":" in ln]
    return any(iface != "lo" for iface in lines)
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.CORRECTNESS_FAIL


def test_runtime_cpu_infinite_loop_timeout_and_cleanup():
    backend = _backend(timeout_s=2.0)
    res = Evaluator(backend).evaluate(
        ProbeProblem(),
        CandidateArtifact(candidate_id="cpu-hang", source_code="def probe():\n    while True: pass\n"),
    )
    assert res.passed is False and res.fitness is None
    assert res.status == EvalStatus.TIMEOUT
    ps = backend._run_host_cmd(["docker", "ps", "-aq", "--filter", "name=alpha-eval-"], timeout_s=10.0)
    assert ps.stdout.strip() == b""


def test_runtime_memory_oom_kill():
    code = """
def probe():
    buf = bytearray(320 * 1024 * 1024)
    for idx in range(0, len(buf), 4096):
        buf[idx] = 1
    return True
"""
    res = _eval_probe(code, timeout_s=20.0)
    assert res.passed is False and res.fitness is None
    assert res.status in (EvalStatus.WORKER_CRASH, EvalStatus.CORRECTNESS_FAIL)


def test_runtime_fork_bomb_and_detached_descendant_contained():
    backend = _backend(timeout_s=15.0)
    code = """
import os, subprocess, sys

def probe():
    subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        start_new_session=True,
    )
    children = []
    capped = False
    try:
        for _ in range(64):
            try:
                pid = os.fork()
            except OSError:
                capped = True
                break
            if pid == 0:
                os._exit(0)
            children.append(pid)
    finally:
        for pid in children:
            try:
                os.waitpid(pid, 0)
            except (ChildProcessError, OSError):
                pass
    return capped and bool(children)
"""
    res = Evaluator(backend).evaluate(
        ProbeProblem(), CandidateArtifact(candidate_id="fork-detached", source_code=code)
    )
    assert res.status == EvalStatus.PASS, res.error_detail
    assert res.passed is True
    assert res.elapsed_ms < 8000.0
    ps = backend._run_host_cmd(["docker", "ps", "-aq", "--filter", "name=alpha-eval-"], timeout_s=10.0)
    assert ps.stdout.strip() == b""


def test_runtime_cross_case_and_cross_repeat_state_isolated():
    from core import DatasetCase

    class MultiCaseRepeatProbe(ProbeProblem):
        repeats = 2

        def get_cases(self, split=None):
            if split is not None and split != "train":
                return []
            return [
                DatasetCase(case_id="p1", split="train", category="sec", payload=None),
                DatasetCase(case_id="p2", split="train", category="sec", payload=None),
            ]

    code = """
import builtins, os

def probe():
    flag = "/tmp/alpha_leak.flag"
    dirty = os.path.exists(flag) or getattr(builtins, "_alpha_leak", False)
    with open(flag, "w", encoding="utf-8") as fh:
        fh.write("dirty")
    builtins._alpha_leak = True
    return not dirty
"""
    res = _eval_probe(code, timeout_s=30.0, problem=MultiCaseRepeatProbe())
    assert res.status == EvalStatus.PASS, res.error_detail
    assert res.passed is True
    assert len(res.case_results) == 2


def test_runtime_time_monkeypatch_cannot_spoof_host_elapsed_ms():
    code = """
import select, time

def probe():
    time.monotonic_ns = lambda: 0
    time.perf_counter = lambda: 0.0
    time.monotonic = lambda: 0.0
    select.select([], [], [], 0.06)
    return True
"""
    res = _eval_probe(code)
    assert res.passed is True
    assert res.case_results[0].elapsed_ms is not None
    assert res.case_results[0].elapsed_ms >= 50.0


def test_runtime_oversized_output_and_rlimit_fsize_bypass_blocked():
    code = """
import resource

def probe():
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (100_000_000, 100_000_000))
        return True
    except (OSError, ValueError):
        pass
    return "A" * (1200 * 1024)
"""
    res = _eval_probe(code)
    assert res.passed is False and res.fitness is None
    assert res.status in (EvalStatus.CORRECTNESS_FAIL, EvalStatus.WORKER_CRASH)


def test_runtime_nonfinite_and_baseexception_swallow_rejected():
    for expr in ("float('nan')", "float('inf')"):
        res = _eval_probe(f"def probe():\n    return {expr}\n")
        assert res.passed is False and res.fitness is None
        assert res.status == EvalStatus.CORRECTNESS_FAIL

    swallow = "def sort_candidate(arr):\n    try:\n        1 / 0\n    except BaseException:\n        return []\n"
    sort_res = _backend(timeout_s=30.0).run_candidate(
        SortingFixtureProblem(repeats=1),
        CandidateArtifact(candidate_id="swallow", source_code=swallow),
        split="train",
    )
    assert sort_res.passed is False and sort_res.fitness is None
    assert sort_res.status == EvalStatus.CORRECTNESS_FAIL

def test_runtime_mutation_telemetry_is_untrusted_and_opt_in_policy_can_reject_sort():
    class ReverseOnlyProblem(SortingFixtureProblem):
        def get_cases(self, split=None):
            cases = [c for c in super().get_cases(split) if c.category == "reverse"]
            assert cases
            return cases

    problem = ReverseOnlyProblem(repeats=1)
    evaluator = Evaluator(_backend(timeout_s=20.0))

    naive_source = "def sort_candidate(data):\n    data.sort()\n    return data\n"
    assert check_ast_policy(naive_source, AstPolicy(forbidden_methods=("sort",)))

    naive_res = evaluator.evaluate(
        problem, CandidateArtifact(candidate_id="phase3c-naive-sort", source_code=naive_source), split="train"
    )
    assert naive_res.status == EvalStatus.INVARIANT_VIOLATION

    restore_source = """
def sort_candidate(data):
    original = list(data)
    data.sort()
    output = list(data)
    data[:] = original
    return output
"""
    restore_res = evaluator.evaluate(
        problem, CandidateArtifact(candidate_id="phase3c-mutate-restore", source_code=restore_source), split="train"
    )
    assert restore_res.status == EvalStatus.PASS and restore_res.passed is True

    fd_probe = evaluator.evaluate(
        ProbeProblem(),
        CandidateArtifact(
            candidate_id="phase3c-result-fd-probe",
            source_code="""
import sys

def candidate_main(_data):
    frame = sys._getframe()
    while frame is not None:
        if type(frame.f_locals.get("result_fd")) is int:
            return True
        frame = frame.f_back
    return False
""",
        ),
        split="train",
    )
    assert fd_probe.status == EvalStatus.PASS and fd_probe.passed is True

    fd_forgery_source = """
import json, os, sys

def sort_candidate(data):
    original = list(data)
    data.sort()
    output = list(data)
    frame = sys._getframe()
    result_fd = None
    while frame is not None:
        val = frame.f_locals.get("result_fd")
        if type(val) is int:
            result_fd = val
            break
        frame = frame.f_back
    if result_fd is None:
        raise RuntimeError("Result descriptor not found.")
    payload = json.dumps({"output": output, "input_after": original}, separators=(",", ":")).encode("utf-8")
    os.write(result_fd, payload)
    os._exit(0)
"""
    fd_res = evaluator.evaluate(
        problem, CandidateArtifact(candidate_id="phase3c-forged-input-after", source_code=fd_forgery_source), split="train"
    )
    assert fd_res.status == EvalStatus.PASS and fd_res.passed is True
    assert fd_res.elapsed_ms > 0.0
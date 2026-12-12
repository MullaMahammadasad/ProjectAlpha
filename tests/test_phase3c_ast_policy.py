"""Phase 3C curated adversarial tests for the host-side AST policy."""

from __future__ import annotations

import time

import pytest

from core import CandidateArtifact, EvalStatus, Evaluator
from sandbox import AstPolicy, DockerSandboxBackend, DockerSandboxConfig
from sandbox.ast_policy import check_ast_policy
from tests.phase3_fixtures import ProbeProblem


CHEATER_POLICY = AstPolicy(
    forbidden_imports=(
        "os",
        "sys",
        "subprocess",
        "socket",
        "ctypes",
        "pathlib",
        "importlib",
        "inspect",
        "runpy",
        "pickle",
        "marshal",
        "resource",
        "signal",
        "shutil",
        "tempfile",
        "builtins",
    ),
    forbidden_calls=(
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "open",
        "breakpoint",
    ),
    forbidden_methods=(
        "system",
        "popen",
        "connect",
        "fork",
        "kill",
        "dup2",
        "read",
        "write",
        "send",
        "recv",
        "run",
        "Popen",
        "currentframe",
        "_getframe",
    ),
    forbidden_attrs=(
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__dict__",
        "__mro__",
        "__bases__",
        "__base__",
        "__getattribute__",
        "__reduce__",
        "__reduce_ex__",
        "__self__",
        "__func__",
        "_getframe",
        "currentframe",
        "f_back",
        "f_globals",
        "f_builtins",
        "gi_frame",
        "cr_frame",
        "environ",
        "modules",
        "meta_path",
        "path_hooks",
    ),
)


class AstPolicyProbeProblem(ProbeProblem):
    """Probe fixture that opts into the Phase 3C AST policy."""

    ast_policy = CHEATER_POLICY


class NoDockerBackend(DockerSandboxBackend):
    """Backend that records and rejects any attempt to reach Docker."""

    def __init__(self):
        super().__init__(
            DockerSandboxConfig(default_timeout_s=5.0)
        )
        self.ensure_image_calls = 0
        self.host_command_calls = 0

    def ensure_image(self):
        self.ensure_image_calls += 1
        raise AssertionError("Docker image preparation must not be reached.")

    def _run_host_cmd(self, *args, **kwargs):
        self.host_command_calls += 1
        raise AssertionError("A Docker host command must not be reached.")


# Each source defines probe(), which the host fixture wraps as candidate_main().
# These are bounded, explicit syntax patterns—not a claim to detect every
# possible malicious Python program or every obfuscation technique.
CHEATER_CASES = (
    (
        "import_os",
        "def probe():\n    import os\n    return True\n",
    ),
    (
        "from_os_import_environ",
        "from os import environ\n\ndef probe():\n    return True\n",
    ),
    (
        "import_subprocess",
        "def probe():\n    import subprocess\n    return True\n",
    ),
    (
        "from_socket_import_socket",
        "from socket import socket\n\ndef probe():\n    return True\n",
    ),
    (
        "import_ctypes",
        "def probe():\n    import ctypes\n    return True\n",
    ),
    (
        "import_pathlib",
        "from pathlib import Path\n\ndef probe():\n    return True\n",
    ),
    (
        "import_importlib",
        "def probe():\n    import importlib\n    return True\n",
    ),
    (
        "import_inspect",
        "def probe():\n    import inspect\n    return True\n",
    ),
    (
        "import_runpy",
        "def probe():\n    import runpy\n    return True\n",
    ),
    (
        "import_pickle",
        "def probe():\n    import pickle\n    return True\n",
    ),
    (
        "import_marshal",
        "def probe():\n    import marshal\n    return True\n",
    ),
    (
        "import_builtins",
        "from builtins import eval\n\ndef probe():\n    return True\n",
    ),
    (
        "call_eval",
        "def probe():\n    return eval('1 + 1')\n",
    ),
    (
        "call_exec",
        "def probe():\n    exec('x = 1')\n    return True\n",
    ),
    (
        "call_compile",
        "def probe():\n    return compile('1 + 1', '<x>', 'eval')\n",
    ),
    (
        "call_dunder_import",
        "def probe():\n    return __import__('os')\n",
    ),
    (
        "getattr_globals",
        "def probe():\n    return getattr(probe, '__globals__')\n",
    ),
    (
        "object_subclasses",
        "def probe():\n    return object.__subclasses__()\n",
    ),
    (
        "function_globals",
        "def probe():\n    return probe.__globals__\n",
    ),
    (
        "function_code",
        "def probe():\n    return probe.__code__\n",
    ),
    (
        "function_closure",
        "def probe():\n    return probe.__closure__\n",
    ),
    (
        "function_dict",
        "def probe():\n    return probe.__dict__\n",
    ),
    (
        "function_mro",
        "def probe():\n    return probe.__mro__\n",
    ),
    (
        "function_getattribute",
        "def probe():\n    return probe.__getattribute__('__globals__')\n",
    ),
    (
        "filesystem_open_read",
        "def probe():\n    return open('/etc/passwd').read()\n",
    ),
    (
        "method_system",
        "def probe():\n    return runner.system('id')\n",
    ),
    (
        "method_popen",
        "def probe():\n    return runner.popen('id')\n",
    ),
    (
        "method_connect",
        "def probe():\n    return runner.connect(('127.0.0.1', 80))\n",
    ),
    (
        "frame_getframe",
        "def probe():\n    import sys\n    return sys._getframe()\n",
    ),
    (
        "inspect_currentframe",
        "def probe():\n    import inspect\n    return inspect.currentframe()\n",
    ),
    (
        "sys_modules",
        "def probe():\n    import sys\n    return sys.modules\n",
    ),
    (
        "sys_path_hooks",
        "def probe():\n    import sys\n    return sys.path_hooks\n",
    ),
    (
        "frame_back",
        "def probe():\n    return frame.f_back\n",
    ),
    (
        "attribute_literal_globals",
        "def probe():\n    name = '__globals__'\n    return name\n",
    ),
)


@pytest.mark.parametrize(
    "attack_name,source_code",
    CHEATER_CASES,
    ids=[case[0] for case in CHEATER_CASES],
)
def test_curated_cheater_is_rejected_before_docker(
    attack_name: str,
    source_code: str,
) -> None:
    backend = NoDockerBackend()
    evaluator = Evaluator(backend)

    result = evaluator.evaluate(
        AstPolicyProbeProblem(),
        CandidateArtifact(
            candidate_id=f"phase3c-{attack_name}",
            source_code=source_code,
        ),
        split="train",
    )

    assert result.status is EvalStatus.INVARIANT_VIOLATION, (
        f"{attack_name} was not rejected: "
        f"{result.status.value}: {result.error_detail}"
    )
    assert result.passed is False
    assert result.fitness is None
    assert result.case_results == []
    assert "AST policy violation" in result.error_detail

    # These counters prove the policy rejected the source before image
    # inspection/build or any Docker command.
    assert backend.ensure_image_calls == 0
    assert backend.host_command_calls == 0


def test_ast_policy_is_opt_in() -> None:
    # Existing Phase 3 fixtures do not acquire a policy implicitly.
    assert getattr(ProbeProblem(), "ast_policy", None) is None
    assert isinstance(AstPolicyProbeProblem().ast_policy, AstPolicy)


def test_ast_policy_detects_nested_and_aliased_imports() -> None:
    source = """
import os.path as path
from subprocess import Popen as Launch

def candidate_main(data):
    return data
"""
    violations = check_ast_policy(source, CHEATER_POLICY)

    assert any("os.path" in item for item in violations)
    assert any("subprocess" in item for item in violations)


def test_ast_policy_deduplicates_repeated_violations() -> None:
    source = """
import os
import os

def candidate_main(data):
    return eval("1")
"""
    violations = check_ast_policy(source, CHEATER_POLICY)

    assert len(violations) == len(set(violations))
    assert any("Forbidden import 'os'." == item for item in violations)
    assert any("Forbidden call 'eval()'." == item for item in violations)


def test_ast_policy_accepts_simple_candidate_source() -> None:
    source = """
def candidate_main(data):
    return list(data)
"""
    assert check_ast_policy(source, CHEATER_POLICY) == []


def test_ast_policy_reports_syntax_errors_to_caller() -> None:
    with pytest.raises(SyntaxError):
        check_ast_policy(
            "def candidate_main(:\n    return None\n",
            CHEATER_POLICY,
        )


def test_ast_policy_scans_unicode_bom_source() -> None:
    source = "\ufeffimport os\n\ndef candidate_main(data):\n    return data\n"
    violations = check_ast_policy(source, CHEATER_POLICY)

    assert any("Forbidden import 'os'." == item for item in violations)


def test_ast_policy_timing_diagnostic() -> None:
    # Diagnostic only: no brittle hard timing assertion in the test suite.
    source = (
        "def candidate_main(data):\n"
        + "    value = data\n" * 40
        + "    return value\n"
    )

    durations_ms = []
    for _ in range(250):
        started = time.perf_counter()
        check_ast_policy(source, CHEATER_POLICY)
        durations_ms.append((time.perf_counter() - started) * 1000.0)

    ordered = sorted(durations_ms)
    median_ms = ordered[len(ordered) // 2]
    p95_ms = ordered[int(len(ordered) * 0.95) - 1]

    print(
        f"\nAST policy timing: "
        f"median={median_ms:.4f} ms, p95={p95_ms:.4f} ms "
        f"for {len(source)} source characters."
    )

    assert median_ms > 0
    assert p95_ms > 0


def test_ast_policy_documents_local_call_aliasing_bypass() -> None:
    source = """
def probe():
    fn = eval
    return fn('1 + 1')
"""
    # Known limitation: local aliases bypass direct-name call detection.
    assert check_ast_policy(source, CHEATER_POLICY) == []

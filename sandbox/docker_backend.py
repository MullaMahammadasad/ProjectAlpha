"""Hardened Docker OS-isolation backend using WSL 2 ext4 ephemeral workspaces."""

from __future__ import annotations

import io
import json
import os
import secrets
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Literal

from core.problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    EvalStatus,
    EvaluationResult,
    ProblemSpec,
)

_RESULT_PREFIX = "__ALPHA_RESULT__"
_DEFAULT_CODE_DIRS = ("core", "adapters", "src")


@dataclass(frozen=True)
class DockerSandboxConfig:
    """Resource and OS isolation limits for Docker candidate execution."""

    image: str = "project-alpha-sandbox:py3.12"
    wsl_distro: str | None = "Ubuntu-24.04"
    cpus: float = 1.0
    memory: str = "256m"
    memory_swap: str = "256m"
    pids_limit: int = 32
    tmpfs_size: str = "32m"
    default_timeout_s: float = 10.0
    user_spec: str = "65532:65532"
    project_root: Path = Path(".")
    extra_code_dirs: tuple[str, ...] = ()


def _safe_problem_name(problem: ProblemSpec) -> str:
    try:
        return str(problem.name)
    except Exception:
        return type(problem).__name__


def _failure_result(
    artifact: CandidateArtifact,
    problem_name: str,
    status: EvalStatus,
    detail: str,
    elapsed_ms: float,
) -> EvaluationResult:
    return EvaluationResult(
        candidate_id=artifact.candidate_id,
        problem_name=problem_name,
        status=status,
        passed=False,
        fitness=None,
        error_detail=detail,
        elapsed_ms=elapsed_ms,
    )


def _decode_evaluation_result(raw: dict) -> EvaluationResult:
    cases = [
        CaseEvaluation(
            case_id=str(c["case_id"]),
            split=str(c["split"]),
            category=str(c["category"]),
            status=EvalStatus(c["status"]),
            passed=bool(c["passed"]),
            objective=c.get("objective"),
            elapsed_ms=c.get("elapsed_ms"),
            detail=str(c.get("detail", "")),
            metrics=dict(c.get("metrics", {})),
        )
        for c in raw.get("case_results", [])
    ]
    passed = bool(raw["passed"])
    fitness = raw.get("fitness") if passed else None
    return EvaluationResult(
        candidate_id=str(raw["candidate_id"]),
        problem_name=str(raw["problem_name"]),
        status=EvalStatus(raw["status"]),
        passed=passed,
        fitness=float(fitness) if fitness is not None else None,
        case_results=cases,
        summary_metrics=dict(raw.get("summary_metrics", {})),
        error_detail=str(raw.get("error_detail", "")),
        elapsed_ms=float(raw.get("elapsed_ms", 0.0)),
    )


class DockerSandboxBackend:
    """Executes candidate evaluations inside a hardened, networkless Docker container."""

    def __init__(self, config: DockerSandboxConfig | None = None) -> None:
        self.config = config if config is not None else DockerSandboxConfig()
        if self.config.default_timeout_s <= 0:
            raise ValueError("default_timeout_s must be > 0")
        if self.config.cpus <= 0:
            raise ValueError("cpus must be > 0")
        if self.config.pids_limit <= 1:
            raise ValueError("pids_limit must be > 1")

    def _cmd_prefix(self) -> list[str]:
        if os.name == "nt" and self.config.wsl_distro:
            return ["wsl.exe", "-d", self.config.wsl_distro, "--"]
        return []

    def _run_host_cmd(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            self._cmd_prefix() + args,
            input=input_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )

    def ensure_image(self) -> None:
        inspect = self._run_host_cmd(
            ["docker", "image", "inspect", self.config.image],
            timeout_s=15.0,
        )
        if inspect.returncode == 0:
            return
        self.build_image()

    def build_image(self) -> None:
        sandbox_dir = self.config.project_root.resolve() / "sandbox"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for filename in ("Dockerfile", "container_runner.py"):
                file_path = sandbox_dir / filename
                data = file_path.read_text(encoding="utf-8-sig").encode("utf-8")
                info = tarfile.TarInfo(name=filename)
                info.size = len(data)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(data))
        res = self._run_host_cmd(
            ["docker", "build", "-t", self.config.image, "-"],
            input_bytes=buf.getvalue(),
            timeout_s=180.0,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Failed to build sandbox image {self.config.image}: {err}")

    def _build_workspace_tar(self, payload_bytes: bytes) -> bytes:
        root = self.config.project_root.resolve()
        code_dirs = list(_DEFAULT_CODE_DIRS) + list(self.config.extra_code_dirs)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel_dir in code_dirs:
                base = root / rel_dir
                if not base.is_dir():
                    continue
                for py_file in sorted(base.rglob("*.py")):
                    if "__pycache__" in py_file.parts:
                        continue
                    rel_path = py_file.relative_to(root).as_posix()
                    content = py_file.read_text(encoding="utf-8-sig").encode("utf-8")
                    info = tarfile.TarInfo(name=f"app/{rel_path}")
                    info.size = len(content)
                    info.mode = 0o444
                    info.uid = 0
                    info.gid = 0
                    tf.addfile(info, io.BytesIO(content))

            payload_info = tarfile.TarInfo(name="input/payload.pkl")
            payload_info.size = len(payload_bytes)
            payload_info.mode = 0o444
            payload_info.uid = 0
            payload_info.gid = 0
            tf.addfile(payload_info, io.BytesIO(payload_bytes))
        return buf.getvalue()

    def _parse_stdout(self, stdout_bytes: bytes, nonce: str) -> dict | None:
        prefix = f"{_RESULT_PREFIX}:{nonce}:"
        text = stdout_bytes.decode("utf-8", errors="replace")
        for line in reversed(text.splitlines()):
            if line.startswith(prefix):
                return json.loads(line[len(prefix) :])
        return None

    def run_candidate(
        self,
        problem: ProblemSpec,
        artifact: CandidateArtifact,
        split: Literal["train", "dev", "holdout"] | None = None,
        timeout_s: float | None = None,
    ) -> EvaluationResult:
        effective_timeout = (
            self.config.default_timeout_s if timeout_s is None else timeout_s
        )
        if effective_timeout <= 0:
            raise ValueError("timeout_s must be > 0")

        started = time.perf_counter()
        problem_name = _safe_problem_name(problem)

        try:
            payload_bytes = ForkingPickler.dumps((problem, artifact, split))
        except Exception as exc:
            return _failure_result(
                artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                f"Worker arguments are not serializable: {type(exc).__name__}: {exc}",
                (time.perf_counter() - started) * 1000.0,
            )

        run_id = uuid.uuid4().hex[:12]
        container_name = f"alpha-eval-{run_id}"
        workspace_dir = f"/tmp/alpha_eval_{run_id}"
        nonce = secrets.token_hex(16)
        container_created = False
        needs_force_rm = False

        try:
            self.ensure_image()
            tar_bytes = self._build_workspace_tar(payload_bytes)

            prep_cmd = [
                "bash", "-lc",
                (
                    f"set -e; mkdir -p '{workspace_dir}/app' '{workspace_dir}/input'; "
                    f"tar -xf - -C '{workspace_dir}'"
                ),
            ]
            prep = self._run_host_cmd(prep_cmd, input_bytes=tar_bytes, timeout_s=30.0)
            if prep.returncode != 0:
                err = prep.stderr.decode("utf-8", errors="replace").strip()
                return _failure_result(
                    artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                    f"Failed to prepare WSL ext4 workspace: {err}",
                    (time.perf_counter() - started) * 1000.0,
                )

            docker_cmd = [
                "docker", "run",
                "--name", container_name,
                "--rm", "-i", "--init",
                "--network=none",
                "--read-only",
                "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={self.config.tmpfs_size},mode=1777",
                "--user", self.config.user_spec,
                f"--cpus={self.config.cpus}",
                f"--memory={self.config.memory}",
                f"--memory-swap={self.config.memory_swap}",
                f"--pids-limit={self.config.pids_limit}",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--mount", f"type=bind,source={workspace_dir}/app,target=/app,readonly",
                "--mount", f"type=bind,source={workspace_dir}/input,target=/input,readonly",
                "-e", "PYTHONPATH=/app",
                self.config.image,
                "python3", "/opt/alpha/container_runner.py",
            ]

            container_created = True
            try:
                proc = self._run_host_cmd(
                    docker_cmd,
                    input_bytes=f"{nonce}\n".encode("utf-8"),
                    timeout_s=effective_timeout,
                )
            except subprocess.TimeoutExpired:
                needs_force_rm = True
                return _failure_result(
                    artifact, problem_name, EvalStatus.TIMEOUT,
                    f"Container evaluation exceeded timeout of {effective_timeout:.2f}s.",
                    (time.perf_counter() - started) * 1000.0,
                )

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            parsed = self._parse_stdout(proc.stdout, nonce)

            if parsed is not None:
                try:
                    return _decode_evaluation_result(parsed)
                except Exception as exc:
                    return _failure_result(
                        artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                        f"Malformed sandbox result schema: {type(exc).__name__}: {exc}",
                        elapsed_ms,
                    )

            needs_force_rm = True
            stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode == 125:
                return _failure_result(
                    artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                    f"Docker daemon/runtime error (exit 125): {stderr_msg}",
                    elapsed_ms,
                )
            return _failure_result(
                artifact, problem_name, EvalStatus.WORKER_CRASH,
                f"Container exited without verified result (code={proc.returncode}): {stderr_msg}",
                elapsed_ms,
            )

        except Exception as exc:
            needs_force_rm = container_created
            return _failure_result(
                artifact, problem_name, EvalStatus.SANDBOX_ERROR,
                f"Sandbox invocation failed: {type(exc).__name__}: {exc}",
                (time.perf_counter() - started) * 1000.0,
            )

        finally:
            if needs_force_rm:
                try:
                    self._run_host_cmd(["docker", "rm", "-f", container_name], timeout_s=10.0)
                except Exception:
                    pass
            try:
                self._run_host_cmd(["rm", "-rf", workspace_dir], timeout_s=10.0)
            except Exception:
                pass

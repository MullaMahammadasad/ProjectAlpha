"""Generic untrusted candidate launcher. No core, adapters, src, or ProblemSpec."""

from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

_RESULT_PREFIX = "__ALPHA_RESULT__"
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_SOURCE_BYTES = 512 * 1024
_MAX_OUTPUT_BYTES = 1024 * 1024

_CHILD_CODE = r"""
from __future__ import annotations

import copy
import json
import os
import sys
import traceback


def main():
    raw_in = sys.stdin.read()
    # Preserve the result channel, then suppress candidate stdout.
    result_fd = os.dup(1)
    os.set_inheritable(result_fd, False)
    devnull_fd = os.open(os.devnull, os.O_RDWR)
    try:
        os.dup2(devnull_fd, 1)
    finally:
        if devnull_fd > 2:
            os.close(devnull_fd)
    sys.stdout = open(os.devnull, "w", encoding="utf-8")

    request = json.loads(raw_in)
    namespace = {"__name__": "__candidate__"}

    try:
        compiled = compile(request["source_code"], "<candidate>", "exec")
    except SyntaxError:
        traceback.print_exc(file=sys.stderr)
        return 20

    try:
        exec(compiled, namespace, namespace)
        candidate = namespace.get("candidate_main")
        if not callable(candidate):
            print("Candidate must define candidate_main(input_data).", file=sys.stderr)
            return 21

        working = copy.deepcopy(request["input"])
        output = candidate(working)

        payload = json.dumps(
            {"output": output, "input_after": working},
            allow_nan=False,
            separators=(",", ":"),
        )
        with os.fdopen(result_fd, "w", encoding="utf-8") as out_stream:
            out_stream.write(payload)
            out_stream.flush()
        return 0
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        return 10


raise SystemExit(main())
"""


def _set_nondumpable() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not disable process dumpability")


def _limit_child_output() -> None:
    import resource
    resource.setrlimit(resource.RLIMIT_FSIZE, (_MAX_OUTPUT_BYTES, _MAX_OUTPUT_BYTES))


def _emit(nonce: str, payload: dict) -> None:
    line = (
        f"{_RESULT_PREFIX}:{nonce}:"
        + json.dumps(payload, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    sys.stdout.write(line)
    sys.stdout.flush()


def main() -> None:
    raw_request = sys.stdin.buffer.readline(_MAX_REQUEST_BYTES + 1)
    if not raw_request or len(raw_request) > _MAX_REQUEST_BYTES:
        raise ValueError("Missing or oversized runner request")

    request = json.loads(raw_request.decode("utf-8"))
    nonce = request.get("nonce")
    source_code = request.get("source_code")

    if not isinstance(nonce, str) or not re.fullmatch(r"[0-9a-f]{32}", nonce):
        raise ValueError("Invalid runner nonce")
    if not isinstance(source_code, str):
        raise TypeError("source_code must be a string")
    if len(source_code.encode("utf-8")) > _MAX_SOURCE_BYTES:
        raise ValueError("Candidate source exceeds size limit")

    try:
        _set_nondumpable()
        child_bytes = json.dumps(
            {"source_code": source_code, "input": request["input"]},
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")

        started_ns = time.monotonic_ns()
        with (
            tempfile.TemporaryFile(dir="/tmp") as stdout_file,
            tempfile.TemporaryFile(dir="/tmp") as stderr_file,
        ):
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _CHILD_CODE],
                stdin=subprocess.PIPE,
                stdout=stdout_file,
                stderr=stderr_file,
                close_fds=True,
                start_new_session=True,
                preexec_fn=_limit_child_output,
                env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
            )
            try:
                proc.communicate(input=child_bytes)
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

            elapsed_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0
            stdout_file.flush()
            stderr_file.flush()
            stdout_file.seek(0)
            stderr_file.seek(0)
            candidate_stdout = stdout_file.read(_MAX_OUTPUT_BYTES + 1)
            candidate_stderr = stderr_file.read(16_384)

        result = {
            "protocol_version": 1,
            "nonce": nonce,
            "candidate_returncode": int(proc.returncode),
            "stdout_b64": base64.b64encode(candidate_stdout).decode("ascii"),
            "stderr_b64": base64.b64encode(candidate_stderr).decode("ascii"),
            "elapsed_ms": elapsed_ms,
        }
    except BaseException as exc:
        error_text = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")[:4096]
        result = {
            "protocol_version": 1,
            "nonce": nonce,
            "candidate_returncode": 70,
            "stdout_b64": "",
            "stderr_b64": base64.b64encode(error_text).decode("ascii"),
            "elapsed_ms": 0.0,
        }

    _emit(nonce, result)


if __name__ == "__main__":
    main()
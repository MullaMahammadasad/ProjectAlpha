"""Secret masking for LLM prompts, error logs, and evolved artifacts."""

from __future__ import annotations

import os
import re
from typing import Iterable

_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r"(?i)((?:api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?)[^\s'\",;]+"),
)
_ENV_HINT = ("KEY", "SECRET", "TOKEN", "PASSWORD")


class SecretRedactor:
    """Masks known environment secrets and API-key patterns from text."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        secrets: set[str] = {s for s in extra_secrets if isinstance(s, str) and len(s) >= 8}
        for name, val in os.environ.items():
            if val and len(val) >= 8 and any(h in name.upper() for h in _ENV_HINT):
                secrets.add(val)
        self._literals = sorted(secrets, key=len, reverse=True)

    def redact(self, text: str) -> str:
        out = text
        for literal in self._literals:
            if literal in out:
                out = out.replace(literal, "[REDACTED]")
        for pat in _PATTERNS:
            if pat.groups == 1:
                out = pat.sub(r"\1[REDACTED]", out)
            else:
                out = pat.sub("[REDACTED]", out)
        return out
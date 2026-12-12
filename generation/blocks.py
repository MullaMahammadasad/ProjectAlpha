"""# EVOLVE-BLOCK parsing, code-fence extraction, and strict scaffold verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

_START_RE = re.compile(r"^([ \t]*)#\s*EVOLVE-BLOCK-START(?::([A-Za-z0-9_-]+))?\s*$")
_END_RE = re.compile(r"^[ \t]*#\s*EVOLVE-BLOCK-END(?::([A-Za-z0-9_-]+))?\s*$")
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


class ScaffoldError(ValueError):
    """Raised when # EVOLVE-BLOCK markers or frozen scaffold code are invalid."""


@dataclass(frozen=True)
class EvolveBlock:
    name: str
    start_line: int
    end_line: int
    body: str
    indent: str


def _norm(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def extract_code_from_llm_response(raw_text: str) -> str:
    text = _norm(raw_text).strip()
    matches = _FENCE_RE.findall(text)
    if matches:
        return matches[0].strip("\n")
    return text


def extract_evolve_blocks(source: str) -> list[EvolveBlock]:
    lines = _norm(source).splitlines()
    blocks: list[EvolveBlock] = []
    seen: set[str] = set()
    active_name: str | None = None
    active_start = -1
    active_indent = ""

    for idx, line in enumerate(lines):
        m_start = _START_RE.match(line)
        if m_start:
            if active_name is not None:
                raise ScaffoldError(f"Nested EVOLVE-BLOCK at line {idx + 1}.")
            active_indent = m_start.group(1)
            active_name = m_start.group(2) or "main"
            if active_name in seen:
                raise ScaffoldError(f"Duplicate EVOLVE-BLOCK name '{active_name}'.")
            seen.add(active_name)
            active_start = idx
            continue
        m_end = _END_RE.match(line)
        if m_end:
            if active_name is None:
                raise ScaffoldError(f"Unexpected EVOLVE-BLOCK-END at line {idx + 1}.")
            end_name = m_end.group(1)
            if end_name is not None and end_name != active_name:
                raise ScaffoldError(f"Mismatched EVOLVE-BLOCK-END '{end_name}' for '{active_name}'.")
            body = "\n".join(lines[active_start + 1 : idx])
            blocks.append(EvolveBlock(active_name, active_start, idx, body, active_indent))
            active_name = None
    if active_name is not None:
        raise ScaffoldError(f"Unclosed EVOLVE-BLOCK '{active_name}'.")
    if not blocks:
        raise ScaffoldError("No EVOLVE-BLOCK markers found in scaffold.")
    return blocks


def _frozen_segments(source: str) -> tuple[list[str], list[str]]:
    lines = _norm(source).splitlines()
    blocks = extract_evolve_blocks(source)
    segments: list[str] = []
    cursor = 0
    for blk in blocks:
        segments.append("\n".join(lines[cursor : blk.start_line + 1]))
        cursor = blk.end_line
    segments.append("\n".join(lines[cursor:]))
    return [b.name for b in blocks], segments


def apply_block_replacement(scaffold_source: str, new_block_code: str, block_name: str = "main") -> str:
    lines = _norm(scaffold_source).splitlines()
    blocks = extract_evolve_blocks(scaffold_source)
    target = next((b for b in blocks if b.name == block_name), None)
    if target is None:
        raise ScaffoldError(f"Unknown EVOLVE-BLOCK '{block_name}'.")
    replacement = _norm(new_block_code).strip("\n").splitlines()
    if target.indent:
        replacement = [f"{target.indent}{ln}" if ln and not ln.startswith(target.indent) else ln for ln in replacement]
    updated = lines[: target.start_line + 1] + replacement + lines[target.end_line :]
    trailing = "\n" if _norm(scaffold_source).endswith("\n") else ""
    return "\n".join(updated) + trailing


def verify_scaffold_unchanged(scaffold_source: str, candidate_source: str) -> None:
    expected_names, expected_frozen = _frozen_segments(scaffold_source)
    actual_names, actual_frozen = _frozen_segments(candidate_source)
    if actual_names != expected_names:
        raise ScaffoldError(f"Block structure changed: {actual_names!r} != {expected_names!r}")
    if actual_frozen != expected_frozen:
        raise ScaffoldError("Code outside # EVOLVE-BLOCK markers was modified.")
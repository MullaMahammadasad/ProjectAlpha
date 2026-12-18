"""Parametric constant-tuning ceiling baseline (24-call local/multi-scale search)."""

from __future__ import annotations

import ast
import math
import random
import textwrap
import time
from dataclasses import dataclass
from typing import Literal

from core import CandidateArtifact, EvaluationResult, Evaluator, ProblemSpec
from generation.blocks import apply_block_replacement, extract_evolve_blocks

_SKIP_INTS = {0, 1, 2, 26}


@dataclass(frozen=True)
class TuningCeilingResult:
    baseline_fitness: float | None
    best_fitness: float | None
    best_source: str
    calls_used: int
    valid_calls: int
    num_constants: int
    elapsed_ms: float


def _parse_block_ast(source_code: str, block_name: str) -> tuple[ast.Module, str, bool]:
    try:
        blocks = extract_evolve_blocks(source_code)
        blk = next((b for b in blocks if b.name == block_name), None)
        if blk is not None:
            return ast.parse(textwrap.dedent(blk.body)), blk.indent, True
    except Exception:
        pass
    return ast.parse(source_code), "", False


def _collect_tunable_nodes(tree: ast.AST) -> list[ast.Constant]:
    nodes: list[ast.Constant] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
            if isinstance(node.value, float) and math.isfinite(node.value):
                nodes.append(node)
            elif isinstance(node.value, int) and abs(node.value) not in _SKIP_INTS:
                nodes.append(node)
    return nodes


def perturb_numeric_constants(
    source_code: str, rng: random.Random, *, scale: float = 0.25, block_name: str = "main"
) -> tuple[str, int]:
    """Return a copy of source_code with numeric constants perturbed inside block_name."""
    tree, indent, has_block = _parse_block_ast(source_code, block_name)
    nodes = _collect_tunable_nodes(tree)
    if not nodes:
        return source_code, 0
    k = max(1, rng.randint(1, min(3, len(nodes))))
    for node in rng.sample(nodes, k):
        val = node.value
        if isinstance(val, float):
            new_val = val * math.exp(rng.gauss(0.0, scale)) + rng.gauss(0.0, scale * 0.05)
            if val > 0.0:
                new_val = max(1e-6, new_val)
            if math.isfinite(new_val) and new_val != val:
                node.value = float(round(new_val, 8))
        elif isinstance(val, int):
            candidate = val + rng.choice((-2, -1, 1, 2))
            if candidate > 0:
                node.value = candidate
    unparsed = ast.unparse(tree)
    if not has_block:
        return unparsed + "\n", len(nodes)
    indented = textwrap.indent(unparsed, indent) if indent else unparsed
    return apply_block_replacement(source_code, indented, block_name=block_name), len(nodes)


def run_tuning_ceiling(
    problem: ProblemSpec,
    evaluator: Evaluator,
    source_code: str,
    *,
    budget_calls: int = 24,
    seed: int = 0,
    split: Literal["train", "dev", "holdout"] = "train",
    baseline_fitness: float | None = None,
    block_name: str = "main",
) -> TuningCeilingResult:
    """Spend up to budget_calls tuning only numeric constants of source_code."""
    if type(budget_calls) is not int or budget_calls < 0:
        raise ValueError("budget_calls must be a non-negative integer.")
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")
    t0 = time.perf_counter()
    rng = random.Random(seed)
    best_src, best_fit = source_code, baseline_fitness
    if best_fit is None:
        base_res = evaluator.evaluate(problem, CandidateArtifact("tune_base", source_code), split=split)
        if base_res.passed and base_res.fitness is not None:
            best_fit = float(base_res.fitness)

    _, n_consts = perturb_numeric_constants(best_src, random.Random(seed), block_name=block_name)
    if n_consts == 0 or budget_calls == 0:
        return TuningCeilingResult(
            baseline_fitness=best_fit, best_fitness=best_fit, best_source=best_src,
            calls_used=0, valid_calls=0, num_constants=n_consts, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    valid_calls = calls_used = stagnant = 0
    for step in range(budget_calls):
        scale = 0.25 * (0.65 ** min(stagnant // 5, 4))
        cand_src, _ = perturb_numeric_constants(best_src, rng, scale=scale, block_name=block_name)
        calls_used += 1
        res: EvaluationResult = evaluator.evaluate(problem, CandidateArtifact(f"tune_{seed}_{step}", cand_src), split=split)
        if res.passed and res.fitness is not None:
            valid_calls += 1
            if best_fit is None or float(res.fitness) > best_fit:
                best_fit, best_src, stagnant = float(res.fitness), cand_src, 0
                continue
        stagnant += 1

    return TuningCeilingResult(
        baseline_fitness=baseline_fitness if baseline_fitness is not None else best_fit,
        best_fitness=best_fit, best_source=best_src, calls_used=calls_used,
        valid_calls=valid_calls, num_constants=n_consts, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
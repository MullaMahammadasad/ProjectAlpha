"""Equal-evaluation-budget evolution runner with persistent checkpoints."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

from archive import ArchivedProgram, ArchiveStore
from core import CandidateArtifact, EvaluationResult, Evaluator, ProblemSpec
from generation.generator import CandidateGenerator

from .analysis import (
    best_so_far_curve,
    compute_cycling_rate,
    summarize_lineage_edits,
)

Strategy = Literal["iid", "greedy", "archive"]
Split = Literal["train", "dev", "holdout"]

_CHECKPOINT_SCHEMA = """
CREATE TABLE IF NOT EXISTS evolution_checkpoints (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
    config_hash TEXT NOT NULL,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

_HOLDOUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS evolution_holdout_reservations (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
    champion_program_id TEXT NOT NULL,
    holdout_program_id TEXT NOT NULL,
    status TEXT NOT NULL,
    reserved_at TEXT NOT NULL,
    completed_at TEXT
)
"""


@dataclass(frozen=True)
class EvolutionRunResult:
    run_id: str
    strategy: Strategy
    problem_name: str
    split: str
    seed: int
    status: str
    iterations_completed: int
    evaluations_performed: int
    duplicates_skipped: int
    generation_failures: int
    baseline_fitness: float | None
    best_fitness: float | None
    best_program_id: str | None
    best_source: str
    best_curve: list[float | None]
    cycling_rate: float
    edit_summary: dict[str, Any]
    holdout_fitness: float | None = None
    holdout_passed: bool | None = None
    interrupted_evaluations: int = 0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        _canonical_json(value).encode("utf-8")
    ).hexdigest()


def _serialize_rng_state(rng: random.Random) -> list[Any]:
    version, internal, gauss = rng.getstate()
    return [
        int(version),
        [int(x) for x in internal],
        gauss,
    ]


def _restore_rng(raw: Any) -> random.Random:
    if (
        not isinstance(raw, list)
        or len(raw) != 3
        or not isinstance(raw[1], list)
    ):
        raise ValueError("Checkpoint contains invalid rng_state.")

    rng = random.Random(0)
    rng.setstate(
        (
            int(raw[0]),
            tuple(int(x) for x in raw[1]),
            raw[2],
        )
    )
    return rng


def _ensure_checkpoint_schema(archive: ArchiveStore) -> None:
    archive.conn.execute(_CHECKPOINT_SCHEMA)
    archive.conn.execute(_HOLDOUT_SCHEMA)
    archive.conn.commit()


def _save_checkpoint(
    archive: ArchiveStore,
    run_id: str,
    config_hash: str,
    state: dict[str, Any],
) -> None:
    archive.conn.execute(
        """
        INSERT INTO evolution_checkpoints(
            run_id, config_hash, state_json, updated_at
        )
        VALUES (?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            config_hash=excluded.config_hash,
            state_json=excluded.state_json,
            updated_at=excluded.updated_at
        """,
        (
            run_id,
            config_hash,
            _canonical_json(state),
            _utc_now(),
        ),
    )
    archive.conn.commit()


def _load_checkpoint(
    archive: ArchiveStore,
    run_id: str,
    expected_hash: str,
) -> dict[str, Any]:
    row = archive.conn.execute(
        """
        SELECT config_hash, state_json
        FROM evolution_checkpoints
        WHERE run_id=?
        """,
        (run_id,),
    ).fetchone()

    if row is None:
        raise ValueError(
            f"Run {run_id!r} has no evolution checkpoint; "
            "refusing unsafe resume."
        )

    if row["config_hash"] != expected_hash:
        raise ValueError(
            "Resume configuration mismatch. Problem, strategy, seed, "
            "scaffold, task, split, evaluation budget, or attempt "
            "limit changed."
        )

    state = json.loads(row["state_json"])

    required = {
        "attempts",
        "evaluations",
        "interrupted_evaluations",
        "duplicates",
        "generation_failures",
        "proposed_hashes",
        "inflight_attempt",
        "inflight_stage",
        "inflight_program_id",
        "rng_state",
        "baseline_fitness",
    }

    if not required.issubset(state):
        raise ValueError("Checkpoint is missing required state fields.")

    return state


def _run_programs(
    archive: ArchiveStore,
    run_id: str,
    split: str = "train",
) -> list[ArchivedProgram]:
    rows = archive.conn.execute(
        """
        SELECT *
        FROM programs
        WHERE run_id=? AND split=?
        ORDER BY rowid ASC
        """,
        (run_id, split),
    ).fetchall()

    return [archive._row_to_program(row) for row in rows]


def _get_run_program(
    archive: ArchiveStore,
    run_id: str,
    program_id: str,
) -> ArchivedProgram | None:
    row = archive.conn.execute(
        """
        SELECT *
        FROM programs
        WHERE run_id=? AND program_id=?
        """,
        (run_id, program_id),
    ).fetchone()

    return archive._row_to_program(row) if row is not None else None


def _run_champion(
    archive: ArchiveStore,
    run_id: str,
    problem_name: str,
    split: str = "train",
) -> ArchivedProgram | None:
    row = archive.conn.execute(
        """
        SELECT *
        FROM programs
        WHERE run_id=?
          AND problem_name=?
          AND split=?
          AND passed=1
          AND fitness IS NOT NULL
        ORDER BY fitness DESC, elapsed_ms ASC, rowid ASC
        LIMIT 1
        """,
        (run_id, problem_name, split),
    ).fetchone()

    return archive._row_to_program(row) if row is not None else None


def _run_diverse_elites(
    archive: ArchiveStore,
    run_id: str,
    problem_name: str,
    split: str,
    limit: int = 8,
) -> list[ArchivedProgram]:
    rows = archive.conn.execute(
        """
        SELECT *
        FROM programs
        WHERE run_id=?
          AND problem_name=?
          AND split=?
          AND passed=1
          AND fitness IS NOT NULL
        ORDER BY fitness DESC, elapsed_ms ASC, rowid ASC
        """,
        (run_id, problem_name, split),
    ).fetchall()

    best_by_cell: dict[str, ArchivedProgram] = {}

    for row in rows:
        program = archive._row_to_program(row)
        best_by_cell.setdefault(program.feature_cell, program)

    return sorted(
        best_by_cell.values(),
        key=lambda p: (
            -(p.fitness if p.fitness is not None else float("-inf")),
            p.elapsed_ms,
            p.program_id,
        ),
    )[:limit]


def _select_parent(
    strategy: Strategy,
    archive: ArchiveStore,
    run_id: str,
    problem_name: str,
    baseline: ArchivedProgram,
    rng: random.Random,
    explore_prob: float,
) -> ArchivedProgram | None:
    if strategy == "iid":
        return None

    champion = _run_champion(archive, run_id, problem_name)

    if strategy == "greedy":
        return champion or baseline

    elites = _run_diverse_elites(
        archive,
        run_id,
        problem_name,
        "train",
        limit=8,
    )

    if not elites:
        return champion or baseline

    if champion is not None and rng.random() >= explore_prob:
        return champion

    return rng.choice(elites)


def _build_feedback(
    strategy: Strategy,
    archive: ArchiveStore,
    run_id: str,
    problem_name: str,
    parent: ArchivedProgram | None,
) -> str:
    if strategy == "iid" or parent is None:
        return ""

    lines = [
        f"Selected parent fitness={parent.fitness}; "
        f"structural_cell={parent.feature_cell}."
    ]

    if strategy == "archive":
        elites = _run_diverse_elites(
            archive,
            run_id,
            problem_name,
            "train",
            limit=4,
        )

        descriptions = [
            f"{p.feature_cell}:{p.fitness:.5f}"
            for p in elites
            if p.fitness is not None
        ]

        if descriptions:
            lines.append(
                "Diverse archive elites: "
                + ", ".join(descriptions)
            )

    failures = archive.conn.execute(
        """
        SELECT status, error_detail
        FROM programs
        WHERE run_id=?
          AND problem_name=?
          AND split='train'
          AND passed=0
        ORDER BY rowid DESC
        LIMIT 2
        """,
        (run_id, problem_name),
    ).fetchall()

    messages = [
        f"{row['status']}: {row['error_detail'][:160]}"
        for row in failures
        if row["error_detail"]
    ]

    if messages:
        lines.append(
            "Avoid these recent failures: "
            + " | ".join(messages)
        )

    return "\n".join(lines)


def _is_quota_error(error: str | None) -> bool:
    if not error:
        return False

    value = error.lower()

    return any(
        token in value
        for token in (
            "llmquotaerror",
            "quota exceeded",
            "resource_exhausted",
            "daily budget",
            "budget exhausted",
        )
    )


def evaluate_on_split(
    problem: ProblemSpec,
    evaluator: Evaluator,
    source_code: str,
    *,
    candidate_id: str = "split_eval",
    split: Split = "holdout",
) -> EvaluationResult:
    artifact = CandidateArtifact(
        candidate_id=candidate_id,
        source_code=source_code,
    )

    return evaluator.evaluate(
        problem,
        artifact,
        split=split,
    )


def _recover_inflight(
    archive: ArchiveStore,
    run_id: str,
    config_hash: str,
    state: dict[str, Any],
) -> None:
    stage = state.get("inflight_stage")

    if stage is None:
        return

    if stage not in ("generate", "evaluate"):
        raise ValueError(
            f"Unknown checkpoint inflight_stage: {stage!r}"
        )

    if stage == "generate":
        state["generation_failures"] += 1

    elif stage == "evaluate":
        program_id = state.get("inflight_program_id")

        if not program_id:
            raise ValueError(
                "Interrupted evaluation has no reserved program ID."
            )

        saved = _get_run_program(
            archive,
            run_id,
            program_id,
        )

        if saved is None:
            state["interrupted_evaluations"] += 1

    state["inflight_attempt"] = None
    state["inflight_stage"] = None
    state["inflight_program_id"] = None

    _save_checkpoint(
        archive,
        run_id,
        config_hash,
        state,
    )


def _result_from_archive(
    archive: ArchiveStore,
    run_id: str,
    strategy: Strategy,
    problem_name: str,
    split: str,
    seed: int,
    status: str,
    state: dict[str, Any],
    baseline_fitness: float | None,
    holdout_fitness: float | None = None,
    holdout_passed: bool | None = None,
) -> EvolutionRunResult:
    programs = _run_programs(archive, run_id, split)

    champion = _run_champion(
        archive,
        run_id,
        problem_name,
        split,
    )

    values: list[float | None] = []

    for program in programs:
        values.append(
            program.fitness if program.passed else None
        )

    curve = best_so_far_curve(values)

    hashes = [program.ast_hash for program in programs]

    lineage = (
        summarize_lineage_edits(programs)
        if programs
        else {}
    )

    return EvolutionRunResult(
        run_id=run_id,
        strategy=strategy,
        problem_name=problem_name,
        split=split,
        seed=seed,
        status=status,
        iterations_completed=int(state["attempts"]),
        evaluations_performed=int(state["evaluations"]),
        duplicates_skipped=int(state["duplicates"]),
        generation_failures=int(state["generation_failures"]),
        baseline_fitness=baseline_fitness,
        best_fitness=champion.fitness if champion else None,
        best_program_id=champion.program_id if champion else None,
        best_source=champion.source_code if champion else "",
        best_curve=curve,
        cycling_rate=compute_cycling_rate(hashes) if hashes else 0.0,
        edit_summary=lineage,
        holdout_fitness=holdout_fitness,
        holdout_passed=holdout_passed,
        interrupted_evaluations=int(
            state["interrupted_evaluations"]
        ),
    )


def run_evolution(
    problem: ProblemSpec,
    evaluator: Evaluator,
    generator: CandidateGenerator,
    archive: ArchiveStore,
    *,
    scaffold_source: str,
    task_description: str,
    strategy: Strategy = "archive",
    budget_evaluations: int = 25,
    max_attempts: int | None = None,
    seed: int = 0,
    split: Literal["train", "dev"] = "train",
    explore_prob: float = 0.25,
    temperature: float = 0.4,
    resume_run_id: str | None = None,
) -> EvolutionRunResult:
    if strategy not in ("iid", "greedy", "archive"):
        raise ValueError("strategy must be iid, greedy, or archive.")

    if split not in ("train", "dev"):
        raise ValueError("Evolution runs must use train or dev.")

    if (
        isinstance(budget_evaluations, bool)
        or not isinstance(budget_evaluations, int)
        or budget_evaluations < 1
    ):
        raise ValueError("budget_evaluations must be a positive integer.")

    if max_attempts is None:
        max_attempts = budget_evaluations * 5

    if (
        isinstance(max_attempts, bool)
        or not isinstance(max_attempts, int)
        or max_attempts < 0
    ):
        raise ValueError("max_attempts must be a non-negative integer.")

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
    ):
        raise ValueError("seed must be an integer.")

    if (
        isinstance(explore_prob, bool)
        or not isinstance(explore_prob, (int, float))
        or not math.isfinite(explore_prob)
        or not 0.0 <= explore_prob <= 1.0
    ):
        raise ValueError("explore_prob must be finite and in [0, 1].")

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0.0
    ):
        raise ValueError("temperature must be finite and non-negative.")

    config = {
        "problem_name": problem.name,
        "strategy": strategy,
        "seed": seed,
        "split": split,
        "budget_evaluations": budget_evaluations,
        "max_attempts": max_attempts,
        "explore_prob": float(explore_prob),
        "temperature": float(temperature),
        "scaffold_hash": hashlib.sha256(
            scaffold_source.encode("utf-8")
        ).hexdigest(),
        "task_hash": hashlib.sha256(
            task_description.encode("utf-8")
        ).hexdigest(),
    }

    config_hash = _fingerprint(config)

    _ensure_checkpoint_schema(archive)

    if resume_run_id is None:
        run_id = str(uuid.uuid4())

        archive.create_run(
            problem_name=problem.name,
            strategy=strategy,
            seed=seed,
            config=config,
            run_id=run_id,
        )

        state: dict[str, Any] = {
            "attempts": 0,
            "evaluations": 0,
            "interrupted_evaluations": 0,
            "duplicates": 0,
            "generation_failures": 0,
            "proposed_hashes": [],
            "inflight_attempt": None,
            "inflight_stage": None,
            "inflight_program_id": None,
            "rng_state": _serialize_rng_state(
                random.Random(seed)
            ),
            "baseline_fitness": None,
        }

        _save_checkpoint(
            archive,
            run_id,
            config_hash,
            state,
        )

    else:
        run_id = resume_run_id

        run = archive.get_run(run_id)

        if run is None:
            raise ValueError(f"Unknown run ID: {run_id}")

        if run.problem_name != problem.name:
            raise ValueError("Resume problem does not match archived run.")

        if run.strategy != strategy or run.seed != seed:
            raise ValueError("Resume strategy or seed does not match archived run.")

        state = _load_checkpoint(
            archive,
            run_id,
            config_hash,
        )

        archive.conn.execute(
            """
            UPDATE runs
            SET status='running', finished_at=NULL
            WHERE run_id=?
            """,
            (run_id,),
        )
        archive.conn.commit()

        _recover_inflight(
            archive,
            run_id,
            config_hash,
            state,
        )

    rng = _restore_rng(state["rng_state"])

    # Reconcile the budget counter against persisted evaluation records.
    saved_programs = _run_programs(
        archive,
        run_id,
        split,
    )

    state["evaluations"] = max(
        int(state["evaluations"]),
        len(saved_programs),
    )

    baseline_id = f"{run_id}:baseline"
    baseline = _get_run_program(
        archive,
        run_id,
        baseline_id,
    )

    # The baseline consumes one reserved evaluation slot.
    if baseline is None and state["evaluations"] < budget_evaluations:
        state["evaluations"] += 1
        state["inflight_attempt"] = 0
        state["inflight_stage"] = "evaluate"
        state["inflight_program_id"] = baseline_id
        state["rng_state"] = _serialize_rng_state(rng)

        _save_checkpoint(
            archive,
            run_id,
            config_hash,
            state,
        )

        baseline_result = evaluator.evaluate(
            problem,
            CandidateArtifact(
                candidate_id=baseline_id,
                source_code=scaffold_source,
            ),
            split=split,
        )

        baseline = archive.save_evaluation(
            problem_name=problem.name,
            source_code=scaffold_source,
            eval_result=baseline_result,
            split=split,
            run_id=run_id,
            parent_id=None,
            generation=0,
            program_id=baseline_id,
            config={"role": "baseline", **config},
        )

        state["baseline_fitness"] = (
            baseline.fitness if baseline.passed else None
        )
        state["inflight_attempt"] = None
        state["inflight_stage"] = None
        state["inflight_program_id"] = None

        _save_checkpoint(
            archive,
            run_id,
            config_hash,
            state,
        )

    elif baseline is not None:
        state["baseline_fitness"] = (
            baseline.fitness if baseline.passed else None
        )

    if baseline is None:
        archive.finish_run(run_id, status="interrupted")

        return _result_from_archive(
            archive,
            run_id,
            strategy,
            problem.name,
            split,
            seed,
            "interrupted",
            state,
            state["baseline_fitness"],
        )

    quota_paused = False

    while (
        state["evaluations"] < budget_evaluations
        and state["attempts"] < max_attempts
    ):
        state["attempts"] += 1
        attempt = int(state["attempts"])

        # Advance RNG and checkpoint before parent selection so crashes never repeat draws.
        step_rng = random.Random(rng.getrandbits(64))
        state["inflight_attempt"] = attempt
        state["inflight_stage"] = "generate"
        state["inflight_program_id"] = None
        state["rng_state"] = _serialize_rng_state(rng)

        _save_checkpoint(
            archive,
            run_id,
            config_hash,
            state,
        )

        parent = _select_parent(
            strategy,
            archive,
            run_id,
            problem.name,
            baseline,
            step_rng,
            float(explore_prob),
        )

        feedback = _build_feedback(
            strategy,
            archive,
            run_id,
            problem.name,
            parent,
        )

        seen = set(state["proposed_hashes"])

        for program in _run_programs(archive, run_id, split):
            seen.add(program.ast_hash)

        target_scaffold = (
            parent.source_code
            if strategy != "iid" and parent is not None
            else scaffold_source
        )

        outcome = generator.generate_candidate(
            target_scaffold,
            task_description=task_description,
            feedback=feedback,
            seen_hashes=seen,
            temperature=float(temperature),
            candidate_id=f"{run_id}:attempt:{attempt}",
        )

        if outcome.ast_hash:
            if outcome.ast_hash not in state["proposed_hashes"]:
                state["proposed_hashes"].append(outcome.ast_hash)

        if outcome.status == "DUPLICATE" or outcome.duplicate:
            state["duplicates"] += 1
            state["inflight_attempt"] = None
            state["inflight_stage"] = None
            state["inflight_program_id"] = None

            _save_checkpoint(
                archive,
                run_id,
                config_hash,
                state,
            )
            continue

        if outcome.status != "READY" or outcome.artifact is None:
            state["inflight_attempt"] = None
            state["inflight_stage"] = None
            state["inflight_program_id"] = None

            if _is_quota_error(outcome.error):
                quota_paused = True

                _save_checkpoint(
                    archive,
                    run_id,
                    config_hash,
                    state,
                )
                break

            state["generation_failures"] += 1

            _save_checkpoint(
                archive,
                run_id,
                config_hash,
                state,
            )
            continue

        # Reserve budget BEFORE evaluator.evaluate().
        state["evaluations"] += 1

        program_id = (
            f"{run_id}:attempt:{attempt}:"
            f"{outcome.ast_hash or 'unknown'}"
        )

        state["inflight_stage"] = "evaluate"
        state["inflight_program_id"] = program_id

        _save_checkpoint(
            archive,
            run_id,
            config_hash,
            state,
        )

        evaluation = evaluator.evaluate(
            problem,
            outcome.artifact,
            split=split,
        )

        parent_id = parent.program_id if parent else None

        archive.save_evaluation(
            problem_name=problem.name,
            source_code=outcome.artifact.source_code or "",
            eval_result=evaluation,
            split=split,
            run_id=run_id,
            parent_id=parent_id,
            generation=attempt,
            program_id=program_id,
            ast_digest=outcome.ast_hash,
            provider=outcome.provider,
            model=outcome.model,
            config={
                **config,
                "input_tokens": outcome.input_tokens,
                "output_tokens": outcome.output_tokens,
                "generation_attempts": outcome.attempts,
                "repairs_used": outcome.repairs_used,
            },
        )

        state["inflight_attempt"] = None
        state["inflight_stage"] = None
        state["inflight_program_id"] = None

        _save_checkpoint(
            archive,
            run_id,
            config_hash,
            state,
        )

    if quota_paused:
        status = "paused_quota"
    elif state["evaluations"] >= budget_evaluations:
        status = "completed"
    elif state["attempts"] >= max_attempts:
        status = "attempt_limit"
    else:
        status = "interrupted"

    archive.finish_run(run_id, status=status)

    return _result_from_archive(
        archive,
        run_id,
        strategy,
        problem.name,
        split,
        seed,
        status,
        state,
        state["baseline_fitness"],
    )


def verify_all_arms_complete(
    arm_archives: Sequence[ArchiveStore | str | Path],
    *,
    problem_name: str,
    strategies: Sequence[Strategy] = ("iid", "greedy", "archive"),
    seeds: Sequence[int],
    split: Literal["train", "dev"] = "train",
    budget_evaluations: int,
) -> dict[tuple[str, int], str]:
    if not arm_archives:
        raise ValueError("At least one arm archive is required.")

    if not strategies or not seeds:
        raise ValueError(
            "strategies and seeds must be non-empty."
        )

    if (
        isinstance(budget_evaluations, bool)
        or not isinstance(budget_evaluations, int)
        or budget_evaluations < 1
    ):
        raise ValueError("budget_evaluations must be positive.")

    opened: list[ArchiveStore] = []
    found: dict[tuple[str, int], str] = {}
    ref_cfg: tuple[object, ...] | None = None

    try:
        for item in arm_archives:
            if isinstance(item, ArchiveStore):
                store = item
            else:
                store = ArchiveStore(item)
                opened.append(store)

            _ensure_checkpoint_schema(store)

            rows = store.conn.execute(
                """
                SELECT run_id, strategy, seed, status, config_json
                FROM runs
                WHERE problem_name=?
                """,
                (problem_name,),
            ).fetchall()

            for row in rows:
                config = json.loads(row["config_json"])

                if config.get("split") != split:
                    continue

                key = (
                    str(row["strategy"]),
                    int(row["seed"]),
                )

                if key not in {
                    (str(s), int(sd))
                    for s, sd in itertools.product(strategies, seeds)
                }:
                    continue

                checkpoint = store.conn.execute(
                    """
                    SELECT state_json
                    FROM evolution_checkpoints
                    WHERE run_id=?
                    """,
                    (row["run_id"],),
                ).fetchone()

                if checkpoint is None:
                    continue

                state = json.loads(checkpoint["state_json"])

                if row["status"] != "completed":
                    continue

                if state.get("inflight_attempt") is not None:
                    continue

                if state.get("inflight_stage") is not None:
                    continue

                if int(state.get("evaluations", -1)) != budget_evaluations:
                    continue

                if int(state.get("interrupted_evaluations", 0)) != 0:
                    continue

                prog_count = store.conn.execute(
                    "SELECT COUNT(*) FROM programs WHERE run_id=? AND split=?",
                    (row["run_id"], split),
                ).fetchone()[0]
                has_base = store.conn.execute(
                    "SELECT 1 FROM programs WHERE run_id=? AND program_id=?",
                    (row["run_id"], f"{row['run_id']}:baseline"),
                ).fetchone()
                if has_base is None or int(prog_count) != int(state["evaluations"]):
                    continue

                arm_cfg = (
                    config.get("scaffold_hash"),
                    config.get("task_hash"),
                    config.get("budget_evaluations"),
                    config.get("max_attempts"),
                )
                if not arm_cfg[0] or not arm_cfg[1]:
                    continue
                if ref_cfg is None:
                    ref_cfg = arm_cfg
                elif arm_cfg != ref_cfg:
                    raise ValueError(f"Holdout locked: shared experiment config mismatch for {key}.")

                if key in found:
                    raise ValueError(
                        f"Duplicate completed run detected for {key}."
                    )

                found[key] = str(row["run_id"])

    finally:
        for store in opened:
            store.close()

    expected = [
        (str(strategy), int(seed))
        for strategy, seed in itertools.product(strategies, seeds)
    ]

    missing = [key for key in expected if key not in found]

    if missing:
        raise ValueError(
            "Holdout locked. Missing, incomplete, over-budget, "
            f"or interrupted runs: {missing}"
        )

    return found


def evaluate_verified_holdout(
    *,
    problem: ProblemSpec,
    evaluator: Evaluator,
    target_archive: ArchiveStore,
    run_id: str,
    arm_archives: Sequence[ArchiveStore | str | Path],
    strategies: Sequence[Strategy] = ("iid", "greedy", "archive"),
    seeds: Sequence[int],
    split: Literal["train", "dev"] = "train",
    budget_evaluations: int,
) -> ArchivedProgram:
    """Evaluate holdout once after verifying all arms completed identically.

    Manual recovery if crashed between reservation and saving holdout result:
    1. Confirm no holdout program row exists for ``<run_id>:holdout``.
    2. Call ``release_interrupted_holdout_reservation(archive, run_id)`` only after audit.
    """
    completed = verify_all_arms_complete(
        arm_archives,
        problem_name=problem.name,
        strategies=strategies,
        seeds=seeds,
        split=split,
        budget_evaluations=budget_evaluations,
    )

    run = target_archive.get_run(run_id)

    if run is None:
        raise ValueError(f"Unknown target run: {run_id}")

    key = (str(run.strategy), int(run.seed))

    if completed.get(key) != run_id:
        raise ValueError(
            "Target run is not one of the verified completed experiment arms."
        )

    if run.problem_name != problem.name or run.status != "completed":
        raise ValueError("Target run is not a completed run for this problem.")

    _ensure_checkpoint_schema(target_archive)

    champion = _run_champion(
        target_archive,
        run_id,
        problem.name,
        split,
    )

    if champion is None:
        raise ValueError(
            "No passing training champion is available for holdout."
        )

    holdout_id = f"{run_id}:holdout"

    existing = _get_run_program(
        target_archive,
        run_id,
        holdout_id,
    )

    reservation = target_archive.conn.execute(
        """
        SELECT champion_program_id, holdout_program_id, status
        FROM evolution_holdout_reservations
        WHERE run_id=?
        """,
        (run_id,),
    ).fetchone()

    if existing is not None:
        if reservation is not None:
            target_archive.conn.execute(
                """
                UPDATE evolution_holdout_reservations
                SET status='completed', completed_at=?
                WHERE run_id=?
                """,
                (_utc_now(), run_id),
            )
            target_archive.conn.commit()

        return existing

    if reservation is not None:
        raise RuntimeError(
            "A previous holdout evaluation was reserved but no result "
            "was saved. Refusing to evaluate holdout again. Investigate "
            "the interrupted holdout before proceeding."
        )

    # Persist an at-most-once reservation before touching holdout data.
    target_archive.conn.execute(
        """
        INSERT INTO evolution_holdout_reservations(
            run_id,
            champion_program_id,
            holdout_program_id,
            status,
            reserved_at,
            completed_at
        )
        VALUES (?, ?, ?, 'reserved', ?, NULL)
        """,
        (
            run_id,
            champion.program_id,
            holdout_id,
            _utc_now(),
        ),
    )
    target_archive.conn.commit()

    result = evaluate_on_split(
        problem,
        evaluator,
        champion.source_code,
        candidate_id=holdout_id,
        split="holdout",
    )

    checkpoint = target_archive.conn.execute(
        """
        SELECT state_json
        FROM evolution_checkpoints
        WHERE run_id=?
        """,
        (run_id,),
    ).fetchone()

    attempts = (
        int(json.loads(checkpoint["state_json"])["attempts"])
        if checkpoint is not None
        else champion.generation
    )

    saved = target_archive.save_evaluation(
        problem_name=problem.name,
        source_code=champion.source_code,
        eval_result=result,
        split="holdout",
        run_id=run_id,
        parent_id=champion.program_id,
        generation=attempts + 1,
        program_id=holdout_id,
        config={
            "role": "final_holdout",
            "training_run_id": run_id,
            "training_champion_id": champion.program_id,
            "verified_arm_count": len(completed),
        },
    )

    target_archive.conn.execute(
        """
        UPDATE evolution_holdout_reservations
        SET status='completed', completed_at=?
        WHERE run_id=?
        """,
        (_utc_now(), run_id),
    )
    target_archive.conn.commit()

    return saved



def release_interrupted_holdout_reservation(
    archive: ArchiveStore,
    run_id: str,
) -> bool:
    """Manually release a stuck 'reserved' holdout row after crash audit."""
    _ensure_checkpoint_schema(archive)
    if _get_run_program(archive, run_id, f"{run_id}:holdout") is not None:
        raise RuntimeError("Holdout program already exists; cannot release completed holdout.")
    cur = archive.conn.execute(
        "DELETE FROM evolution_holdout_reservations WHERE run_id=? AND status='reserved'",
        (run_id,),
    )
    archive.conn.commit()
    return cur.rowcount > 0

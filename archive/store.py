"""SQLite WAL archive for runs, programs, structural diversity, lineage, and quota."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sqlite3
from typing import Any
import uuid

from core import EvalStatus, EvaluationResult
from generation import SecretRedactor, ast_hash


def utc_day(now: datetime | None = None) -> str:
    return (
        (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d")
    )


def compute_structural_cell(source_code: str) -> str:
    """Return a deterministic static AST structure bin, not behavioral."""
    try:
        tree = ast.parse(source_code.lstrip("\ufeff"))
    except SyntaxError:
        return "syntax_error"

    nodes = loops = branches = calls = 0

    for node in ast.walk(tree):
        nodes += 1

        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            loops += 1
        elif isinstance(node, (ast.If, ast.IfExp, ast.Try, ast.Match)):
            branches += 1
        elif isinstance(node, ast.Call):
            calls += 1

    return (
        f"n{min(nodes // 25, 3)}:"
        f"l{min(loops, 2)}:"
        f"b{min(branches // 2, 2)}:"
        f"c{min(calls // 4, 2)}"
    )


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    problem_name: str
    strategy: str
    seed: int | None
    config: dict[str, Any]
    status: str
    created_at: str
    finished_at: str | None


@dataclass(frozen=True)
class ArchivedProgram:
    program_id: str
    run_id: str | None
    problem_name: str
    split: str
    parent_id: str | None
    generation: int
    ast_hash: str
    feature_cell: str
    source_code: str
    status: str
    passed: bool
    fitness: float | None
    elapsed_ms: float
    summary_metrics: dict[str, Any]
    error_detail: str
    provider: str
    model: str
    config: dict[str, Any]
    created_at: str


class ArchiveStore:
    def __init__(
        self,
        db_path: str | Path,
        *,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self._db_target = str(db_path)
        self.db_path = (
            Path(db_path)
            if self._db_target != ":memory:"
            else None
        )

        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(self._db_target, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.redactor = redactor or SecretRedactor()

        self._init_schema()

    def __enter__(self) -> "ArchiveStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;

            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                problem_name TEXT NOT NULL,
                strategy TEXT NOT NULL,
                seed INTEGER,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finished_at TEXT
            );

            CREATE TABLE IF NOT EXISTS programs (
                program_id TEXT PRIMARY KEY,
                run_id TEXT REFERENCES runs(run_id),
                problem_name TEXT NOT NULL,
                split TEXT NOT NULL,
                parent_id TEXT REFERENCES programs(program_id),
                generation INTEGER NOT NULL CHECK (generation >= 0),
                ast_hash TEXT NOT NULL,
                feature_cell TEXT NOT NULL,
                source_code TEXT NOT NULL,
                status TEXT NOT NULL,
                passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
                fitness REAL,
                elapsed_ms REAL NOT NULL CHECK (elapsed_ms >= 0),
                summary_metrics_json TEXT NOT NULL,
                error_detail TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                config_json TEXT NOT NULL,
                created_at TEXT NOT NULL,

                CHECK (passed = 1 OR fitness IS NULL)
            );

            CREATE INDEX IF NOT EXISTS idx_prog_best
                ON programs(problem_name, split, passed, fitness DESC);

            CREATE INDEX IF NOT EXISTS idx_prog_hash
                ON programs(ast_hash);

            CREATE INDEX IF NOT EXISTS idx_prog_cell
                ON programs(feature_cell);

            CREATE INDEX IF NOT EXISTS idx_prog_run
                ON programs(run_id);

            CREATE TABLE IF NOT EXISTS daily_quota_ledger (
                day_utc TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                is_free_tier INTEGER NOT NULL CHECK (is_free_tier IN (0, 1)),
                requests INTEGER NOT NULL DEFAULT 0,
                quota_errors INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL,

                PRIMARY KEY (day_utc, provider, model),

                CHECK (requests >= 0),
                CHECK (quota_errors >= 0),
                CHECK (input_tokens >= 0),
                CHECK (output_tokens >= 0),
                CHECK (estimated_cost_usd >= 0)
            );
            """
        )

    def _redact_obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redactor.redact(value)

        if isinstance(value, dict):
            return {
                self.redactor.redact(str(key)): self._redact_obj(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [self._redact_obj(item) for item in value]

        return value

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=row["run_id"],
            problem_name=row["problem_name"],
            strategy=row["strategy"],
            seed=int(row["seed"]) if row["seed"] is not None else None,
            config=json.loads(row["config_json"]),
            status=row["status"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
        )

    @staticmethod
    def _row_to_program(row: sqlite3.Row) -> ArchivedProgram:
        return ArchivedProgram(
            program_id=row["program_id"],
            run_id=row["run_id"],
            problem_name=row["problem_name"],
            split=row["split"],
            parent_id=row["parent_id"],
            generation=int(row["generation"]),
            ast_hash=row["ast_hash"],
            feature_cell=row["feature_cell"],
            source_code=row["source_code"],
            status=row["status"],
            passed=bool(row["passed"]),
            fitness=(
                float(row["fitness"])
                if row["fitness"] is not None
                else None
            ),
            elapsed_ms=float(row["elapsed_ms"]),
            summary_metrics=json.loads(row["summary_metrics_json"]),
            error_detail=row["error_detail"],
            provider=row["provider"],
            model=row["model"],
            config=json.loads(row["config_json"]),
            created_at=row["created_at"],
        )

    def create_run(
        self,
        *,
        problem_name: str,
        strategy: str = "evolution",
        seed: int | None = None,
        config: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunRecord:
        # IDs are relational keys, not redactable text.
        # Use opaque IDs; redact sensitive metadata separately.
        rid = run_id or uuid.uuid4().hex

        pname = self.redactor.redact(problem_name)
        strat = self.redactor.redact(strategy)
        cfg = self._redact_obj(dict(config or {}))

        created_at = datetime.now(timezone.utc).isoformat()

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO runs (
                    run_id, problem_name, strategy, seed,
                    config_json, status, created_at, finished_at
                )
                VALUES (?, ?, ?, ?, ?, 'running', ?, NULL)
                """,
                (
                    rid,
                    pname,
                    strat,
                    seed,
                    json.dumps(cfg, sort_keys=True),
                    created_at,
                ),
            )

        return RunRecord(
            rid,
            pname,
            strat,
            seed,
            cfg,
            "running",
            created_at,
            None,
        )

    def finish_run(
        self,
        run_id: str,
        *,
        status: str = "completed",
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE runs
                SET status = ?, finished_at = ?
                WHERE run_id = ?
                """,
                (
                    self.redactor.redact(status),
                    datetime.now(timezone.utc).isoformat(),
                    run_id,
                ),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self.conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()

        return self._row_to_run(row) if row is not None else None

    def save_evaluation(
        self,
        *,
        problem_name: str,
        source_code: str,
        eval_result: EvaluationResult,
        split: str = "train",
        run_id: str | None = None,
        parent_id: str | None = None,
        generation: int | None = None,
        program_id: str | None = None,
        ast_digest: str | None = None,
        feature_cell: str | None = None,
        provider: str = "",
        model: str = "",
        config: dict[str, Any] | None = None,
    ) -> ArchivedProgram:
        fitness_val: float | None = None

        if eval_result.fitness is not None:
            fitness_val = float(eval_result.fitness)

            if not math.isfinite(fitness_val):
                raise ValueError(
                    f"Non-finite fitness rejected: {eval_result.fitness!r}"
                )

        elapsed_ms = float(eval_result.elapsed_ms)

        if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
            raise ValueError(
                f"Invalid elapsed_ms: {eval_result.elapsed_ms!r}"
            )

        passed = (
            bool(eval_result.passed)
            and eval_result.status == EvalStatus.PASS
        )

        stored_fitness = (
            fitness_val
            if passed and fitness_val is not None
            else None
        )

        # Keep relational identifiers unchanged.
        pid = program_id or uuid.uuid4().hex
        rid = run_id
        par_id = parent_id

        p_name = self.redactor.redact(problem_name)
        s_name = self.redactor.redact(split)
        redacted_src = self.redactor.redact(source_code)

        digest = ast_digest or ast_hash(source_code)

        # Structural cells and hashes are internal deterministic identifiers.
        cell = feature_cell or compute_structural_cell(source_code)

        raw_err = (
            getattr(eval_result, "error_detail", None)
            or getattr(eval_result, "error_message", None)
            or ""
        )

        redacted_err = self.redactor.redact(str(raw_err))

        redacted_metrics = self._redact_obj(
            dict(eval_result.summary_metrics or {})
        )

        redacted_cfg = self._redact_obj(dict(config or {}))

        redacted_prov = self.redactor.redact(provider)
        redacted_model = self.redactor.redact(model)

        created_at = datetime.now(timezone.utc).isoformat()

        with self.conn:
            gen = generation

            if gen is None:
                if par_id is not None:
                    prow = self.conn.execute(
                        """
                        SELECT generation
                        FROM programs
                        WHERE program_id = ?
                        """,
                        (par_id,),
                    ).fetchone()

                    gen = (
                        int(prow["generation"]) + 1
                        if prow is not None
                        else 0
                    )
                else:
                    gen = 0

            if gen < 0:
                raise ValueError("generation must be non-negative")

            self.conn.execute(
                """
                INSERT INTO programs (
                    program_id,
                    run_id,
                    problem_name,
                    split,
                    parent_id,
                    generation,
                    ast_hash,
                    feature_cell,
                    source_code,
                    status,
                    passed,
                    fitness,
                    elapsed_ms,
                    summary_metrics_json,
                    error_detail,
                    provider,
                    model,
                    config_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    rid,
                    p_name,
                    s_name,
                    par_id,
                    gen,
                    digest,
                    cell,
                    redacted_src,
                    eval_result.status.value,
                    int(passed),
                    stored_fitness,
                    elapsed_ms,
                    json.dumps(redacted_metrics, sort_keys=True),
                    redacted_err,
                    redacted_prov,
                    redacted_model,
                    json.dumps(redacted_cfg, sort_keys=True),
                    created_at,
                ),
            )

        return ArchivedProgram(
            pid,
            rid,
            p_name,
            s_name,
            par_id,
            gen,
            digest,
            cell,
            redacted_src,
            eval_result.status.value,
            passed,
            stored_fitness,
            elapsed_ms,
            redacted_metrics,
            redacted_err,
            redacted_prov,
            redacted_model,
            redacted_cfg,
            created_at,
        )

    def get_program(self, program_id: str) -> ArchivedProgram | None:
        row = self.conn.execute(
            "SELECT * FROM programs WHERE program_id = ?",
            (program_id,),
        ).fetchone()

        return self._row_to_program(row) if row is not None else None

    def seen_ast_hashes(
        self,
        problem_name: str | None = None,
        split: str | None = None,
    ) -> set[str]:
        clauses: list[str] = []
        params: list[str] = []

        if problem_name is not None:
            clauses.append("problem_name = ?")
            params.append(self.redactor.redact(problem_name))

        if split is not None:
            clauses.append("split = ?")
            params.append(self.redactor.redact(split))

        where = (
            f"WHERE {' AND '.join(clauses)}"
            if clauses
            else ""
        )

        rows = self.conn.execute(
            f"SELECT DISTINCT ast_hash FROM programs {where}",
            params,
        ).fetchall()

        return {row["ast_hash"] for row in rows}

    def get_champion(
        self,
        problem_name: str,
        *,
        split: str = "train",
    ) -> ArchivedProgram | None:
        row = self.conn.execute(
            """
            SELECT *
            FROM programs
            WHERE problem_name = ?
              AND split = ?
              AND passed = 1
              AND fitness IS NOT NULL
            ORDER BY fitness DESC, rowid ASC
            LIMIT 1
            """,
            (
                self.redactor.redact(problem_name),
                self.redactor.redact(split),
            ),
        ).fetchone()

        return self._row_to_program(row) if row is not None else None

    def get_diverse_elites(
        self,
        problem_name: str,
        *,
        split: str = "train",
        limit: int = 32,
    ) -> list[ArchivedProgram]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        p_name = self.redactor.redact(problem_name)
        s_name = self.redactor.redact(split)

        rows = self.conn.execute(
            """
            WITH ranked AS (
                SELECT
                    p.*,
                    p.rowid AS _rowid,
                    ROW_NUMBER() OVER (
                        PARTITION BY p.feature_cell
                        ORDER BY p.fitness DESC, p.rowid ASC
                    ) AS cell_rank
                FROM programs p
                WHERE p.problem_name = ?
                  AND p.split = ?
                  AND p.passed = 1
                  AND p.fitness IS NOT NULL
            )
            SELECT *
            FROM ranked
            WHERE cell_rank = 1
            ORDER BY fitness DESC, _rowid ASC
            LIMIT ?
            """,
            (p_name, s_name, limit),
        ).fetchall()

        return [self._row_to_program(row) for row in rows]

    def sample_parent(
        self,
        problem_name: str,
        *,
        split: str = "train",
        rng: random.Random | None = None,
        explore_prob: float = 0.25,
    ) -> ArchivedProgram | None:
        if (
            isinstance(explore_prob, bool)
            or not isinstance(explore_prob, (int, float))
            or not math.isfinite(explore_prob)
            or not 0.0 <= explore_prob <= 1.0
        ):
            raise ValueError(
                "explore_prob must be a finite number between 0.0 and 1.0"
            )

        elites = self.get_diverse_elites(
            problem_name,
            split=split,
        )

        if not elites:
            return None

        generator = rng or random

        if len(elites) > 1 and generator.random() < explore_prob:
            return generator.choice(elites)

        return elites[0]

    def get_lineage(
        self,
        program_id: str,
        *,
        max_depth: int = 100,
    ) -> list[ArchivedProgram]:
        if (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer")

        chain: list[ArchivedProgram] = []
        seen: set[str] = set()

        curr_id: str | None = program_id

        while (
            curr_id
            and curr_id not in seen
            and len(chain) < max_depth
        ):
            seen.add(curr_id)

            program = self.get_program(curr_id)

            if program is None:
                break

            chain.append(program)
            curr_id = program.parent_id

        chain.reverse()
        return chain

    def recent_failures(
        self,
        problem_name: str,
        *,
        split: str = "train",
        limit: int = 10,
    ) -> list[ArchivedProgram]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")

        rows = self.conn.execute(
            """
            SELECT *
            FROM programs
            WHERE problem_name = ?
              AND split = ?
              AND passed = 0
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (
                self.redactor.redact(problem_name),
                self.redactor.redact(split),
                limit,
            ),
        ).fetchall()

        return [self._row_to_program(row) for row in rows]

    def record_usage(
        self,
        provider: str,
        model: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        quota_error: bool = False,
        is_free_tier: bool = True,
        estimated_cost_usd: float = 0.0,
        day_utc: str | None = None,
    ) -> None:
        cost = float(estimated_cost_usd)

        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError(
                f"Invalid estimated_cost_usd: {estimated_cost_usd!r}"
            )

        for name, count in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
        ):
            if (
                isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")

        if not isinstance(is_free_tier, bool):
            raise ValueError("is_free_tier must be a boolean")

        if not isinstance(quota_error, bool):
            raise ValueError("quota_error must be a boolean")

        day = day_utc or utc_day()

        prov = self.redactor.redact(provider)
        mod = self.redactor.redact(model)

        now_iso = datetime.now(timezone.utc).isoformat()

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO daily_quota_ledger (
                    day_utc,
                    provider,
                    model,
                    is_free_tier,
                    requests,
                    quota_errors,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?)

                ON CONFLICT(day_utc, provider, model)
                DO UPDATE SET
                    is_free_tier = MIN(
                        daily_quota_ledger.is_free_tier,
                        excluded.is_free_tier
                    ),
                    requests = daily_quota_ledger.requests + 1,
                    quota_errors = (
                        daily_quota_ledger.quota_errors
                        + excluded.quota_errors
                    ),
                    input_tokens = (
                        daily_quota_ledger.input_tokens
                        + excluded.input_tokens
                    ),
                    output_tokens = (
                        daily_quota_ledger.output_tokens
                        + excluded.output_tokens
                    ),
                    estimated_cost_usd = (
                        daily_quota_ledger.estimated_cost_usd
                        + excluded.estimated_cost_usd
                    ),
                    updated_at = excluded.updated_at
                """,
                (
                    day,
                    prov,
                    mod,
                    int(is_free_tier),
                    int(quota_error),
                    input_tokens,
                    output_tokens,
                    cost,
                    now_iso,
                ),
            )

    def get_daily_usage(
        self,
        provider: str,
        model: str,
        *,
        day_utc: str | None = None,
    ) -> dict[str, Any]:
        day = day_utc or utc_day()

        prov = self.redactor.redact(provider)
        mod = self.redactor.redact(model)

        row = self.conn.execute(
            """
            SELECT *
            FROM daily_quota_ledger
            WHERE day_utc = ?
              AND provider = ?
              AND model = ?
            """,
            (day, prov, mod),
        ).fetchone()

        if row is None:
            return {
                "day_utc": day,
                "provider": prov,
                "model": mod,
                "is_free_tier": True,
                "requests": 0,
                "quota_errors": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
            }

        return {
            "day_utc": row["day_utc"],
            "provider": row["provider"],
            "model": row["model"],
            "is_free_tier": bool(row["is_free_tier"]),
            "requests": int(row["requests"]),
            "quota_errors": int(row["quota_errors"]),
            "input_tokens": int(row["input_tokens"]),
            "output_tokens": int(row["output_tokens"]),
            "estimated_cost_usd": float(row["estimated_cost_usd"]),
        }

    def get_daily_spend(
        self,
        *,
        day_utc: str | None = None,
    ) -> float:
        day = day_utc or utc_day()

        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(estimated_cost_usd), 0.0) AS total
            FROM daily_quota_ledger
            WHERE day_utc = ?
            """,
            (day,),
        ).fetchone()

        return float(row["total"]) if row is not None else 0.0

    def within_daily_budget(
        self,
        provider: str,
        model: str,
        *,
        max_requests: int = 200,
        max_tokens: int = 1_000_000,
        max_daily_usd: float = 0.0,
        allow_paid: bool = False,
        is_free_tier: bool = True,
        estimated_cost_usd: float = 0.0,
        day_utc: str | None = None,
    ) -> bool:
        for name, value in (
            ("max_requests", max_requests),
            ("max_tokens", max_tokens),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer"
                )

        if not isinstance(allow_paid, bool):
            raise ValueError("allow_paid must be a boolean")

        if not isinstance(is_free_tier, bool):
            raise ValueError("is_free_tier must be a boolean")

        cost = float(estimated_cost_usd)
        ceiling = float(max_daily_usd)

        if not (
            math.isfinite(cost)
            and cost >= 0.0
            and math.isfinite(ceiling)
            and ceiling >= 0.0
        ):
            raise ValueError(
                "Budget cost parameters must be finite and non-negative"
            )

        if not allow_paid and not is_free_tier:
            return False

        day = day_utc or utc_day()

        usage = self.get_daily_usage(
            provider,
            model,
            day_utc=day,
        )

        if (
            usage["requests"] > 0
            and usage["is_free_tier"] != is_free_tier
        ):
            return False

        if usage["requests"] >= max_requests:
            return False

        total_tokens = (
            usage["input_tokens"] + usage["output_tokens"]
        )

        if total_tokens >= max_tokens:
            return False

        daily_spend = self.get_daily_spend(day_utc=day)

        if not allow_paid and (
            daily_spend > 0.0 or cost > 0.0
        ):
            return False

        return daily_spend + cost <= ceiling
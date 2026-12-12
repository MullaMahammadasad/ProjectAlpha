"""Phase 5 tests for SQLite WAL archive, invariants, diversity, lineage, redaction, and $0 quota."""

from __future__ import annotations

import math
import random
import sqlite3
import pytest

from archive import ArchiveStore, compute_structural_cell
from core import EvalStatus, EvaluationResult, Evaluator
from generation import CandidateGenerator, LLMResponse, SecretRedactor, generate_and_evaluate
from sandbox import DockerSandboxBackend, DockerSandboxConfig
from tests.phase3_fixtures import ProbeProblem


SCAFFOLD = """# Frozen
# EVOLVE-BLOCK-START:main
def candidate_main(_data):
    return False
# EVOLVE-BLOCK-END:main
"""


class _StubProvider:
    name, model = "mock", "mock-1"

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt=None,
        temperature: float = 0.4,
    ) -> LLMResponse:
        del prompt, system_prompt, temperature
        return LLMResponse(
            text=self._texts.pop(0),
            provider=self.name,
            model=self.model,
            input_tokens=8,
            output_tokens=4,
        )


def _ev(
    cid="c1",
    *,
    status=EvalStatus.PASS,
    passed=True,
    fitness=1.0,
    metrics=None,
    err="",
    elapsed_ms=5.0,
):
    return EvaluationResult(
        candidate_id=cid,
        problem_name="probe",
        status=status,
        passed=passed,
        fitness=fitness,
        summary_metrics=metrics or {"k": "v"},
        error_detail=err,
        elapsed_ms=elapsed_ms,
    )


def test_wal_fk_and_reopen_persistence(tmp_path):
    db = tmp_path / "archive.sqlite3"

    with ArchiveStore(db) as store:
        assert store.conn.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0].lower() == "wal"

        assert store.conn.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1

        run = store.create_run(
            problem_name="probe",
            strategy="evolution",
            seed=7,
            config={"pop": 4},
        )

        p0 = store.save_evaluation(
            problem_name="probe",
            source_code="def candidate_main(_d):\n    return 1\n",
            eval_result=_ev("c0", fitness=1.5),
            run_id=run.run_id,
            program_id="p0",
        )

        store.save_evaluation(
            problem_name="probe",
            source_code="def candidate_main(_d):\n    return 2\n",
            eval_result=_ev("c1", fitness=2.5),
            run_id=run.run_id,
            parent_id=p0.program_id,
            program_id="p1",
        )

        store.record_usage(
            "gemini",
            "gemini-3.8-flash",
            input_tokens=12,
            output_tokens=6,
            day_utc="2026-12-12",
        )

        store.finish_run(run.run_id)

    with ArchiveStore(db) as reopened:
        assert reopened.get_run(run.run_id).status == "completed"
        assert reopened.get_champion("probe").program_id == "p1"

        assert [
            p.program_id for p in reopened.get_lineage("p1")
        ] == ["p0", "p1"]

        assert len(reopened.seen_ast_hashes("probe")) == 2

        assert reopened.get_daily_usage(
            "gemini",
            "gemini-3.8-flash",
            day_utc="2026-12-12",
        )["requests"] == 1

        assert reopened.get_daily_spend(
            day_utc="2026-12-12"
        ) == 0.0


def test_evaluation_invariants_and_atomic_fk_failures():
    with ArchiveStore(":memory:") as store:
        run = store.create_run(problem_name="probe")

        f1 = store.save_evaluation(
            problem_name="probe",
            source_code="x = 1",
            eval_result=_ev(
                "f1",
                status=EvalStatus.CORRECTNESS_FAIL,
                passed=False,
                fitness=99.0,
            ),
            run_id=run.run_id,
            program_id="pf1",
        )

        f2 = store.save_evaluation(
            problem_name="probe",
            source_code="x = 2",
            eval_result=_ev(
                "f2",
                status=EvalStatus.TIMEOUT,
                passed=True,
                fitness=50.0,
            ),
            run_id=run.run_id,
            program_id="pf2",
        )

        assert f1.passed is False and f1.fitness is None
        assert f2.passed is False and f2.fitness is None

        for bad in (float("nan"), float("inf"), float("-inf")):
            for ok, st in (
                (True, EvalStatus.PASS),
                (False, EvalStatus.CORRECTNESS_FAIL),
            ):
                with pytest.raises(ValueError):
                    store.save_evaluation(
                        problem_name="probe",
                        source_code="x = 3",
                        eval_result=_ev(
                            status=st,
                            passed=ok,
                            fitness=bad,
                        ),
                    )

        with pytest.raises(ValueError):
            store.save_evaluation(
                problem_name="probe",
                source_code="x = 3",
                eval_result=_ev(elapsed_ms=-1.0),
            )

        with pytest.raises(sqlite3.IntegrityError):
            store.save_evaluation(
                problem_name="probe",
                source_code="x = 4",
                eval_result=_ev(),
                program_id="pf1",
            )

        with pytest.raises(sqlite3.IntegrityError):
            store.save_evaluation(
                problem_name="probe",
                source_code="x = 5",
                eval_result=_ev(),
                parent_id="missing",
            )

        with pytest.raises(sqlite3.IntegrityError):
            store.save_evaluation(
                problem_name="probe",
                source_code="x = 6",
                eval_result=_ev(),
                run_id="missing-run",
            )

        assert store.conn.execute(
            "SELECT COUNT(*) FROM programs"
        ).fetchone()[0] == 2


def test_redaction_preserves_relational_ids(tmp_path):
    db = tmp_path / "redact.sqlite3"

    s1 = "AIzaSyFakeSecretValue1234567890"
    s2 = "sk-secretvalue1234567890"
    s3 = "custom-secret-999"

    with ArchiveStore(
        db,
        redactor=SecretRedactor((s3,)),
    ) as store:

        store.create_run(
            problem_name="probe",
            config={"token": s3},
            run_id="run-1",
        )

        p0 = store.save_evaluation(
            problem_name="probe",
            source_code=f"# {s1}\ndef candidate_main(_d): return 1",
            eval_result=_ev(
                metrics={"k": s2},
                err=f"err {s3}",
            ),
            run_id="run-1",
            program_id="prog-0",
            provider=f"prov-{s1}",
            model=f"mod-{s2}",
            config={"api": s3},
        )

        p1 = store.save_evaluation(
            problem_name="probe",
            source_code="def candidate_main(_d): return 2",
            eval_result=_ev(),
            run_id="run-1",
            parent_id="prog-0",
            program_id="prog-1",
        )

        assert p0.program_id == "prog-0"
        assert p0.run_id == "run-1"
        assert p1.parent_id == "prog-0"

        assert [
            p.program_id for p in store.get_lineage("prog-1")
        ] == ["prog-0", "prog-1"]

        for field in (
            p0.source_code,
            p0.error_detail,
            p0.provider,
            p0.model,
            str(p0.summary_metrics),
            str(p0.config),
        ):
            assert "[REDACTED]" in field
            assert s1 not in field
            assert s2 not in field
            assert s3 not in field

    raw = db.read_bytes()

    assert all(
        secret.encode() not in raw
        for secret in (s1, s2, s3)
    )


def test_structural_cell_elites_sampling_and_lineage():
    c1 = compute_structural_cell(
        "\ufeffdef f(a):\n    return a + 1\n"
    )

    c2 = compute_structural_cell(
        "def g(b):\n    # comment\n    return b + 1\n"
    )

    c_loop = compute_structural_cell(
        "def h(xs):\n"
        "    for x in xs:\n"
        "        if x > 0:\n"
        "            return abs(x)\n"
        "    return 0\n"
    )

    assert c1 == c2
    assert c1 != c_loop
    assert compute_structural_cell("def broken(:") == "syntax_error"

    with ArchiveStore(":memory:") as store:
        p0 = store.save_evaluation(
            problem_name="probe",
            source_code="a=1",
            eval_result=_ev(fitness=10.0),
            program_id="p0",
            feature_cell="cell_a",
        )

        p1 = store.save_evaluation(
            problem_name="probe",
            source_code="a=2",
            eval_result=_ev(fitness=10.0),
            parent_id="p0",
            program_id="p1",
            feature_cell="cell_a",
        )

        p2 = store.save_evaluation(
            problem_name="probe",
            source_code="a=3",
            eval_result=_ev(fitness=4.0),
            parent_id="p1",
            program_id="p2",
            feature_cell="cell_b",
        )

        p3 = store.save_evaluation(
            problem_name="probe",
            source_code="a=4",
            eval_result=_ev(fitness=2.0),
            parent_id="p2",
            program_id="p3",
            feature_cell="cell_b",
        )

        f1 = store.save_evaluation(
            problem_name="probe",
            source_code="f=1",
            eval_result=_ev(
                status=EvalStatus.WORKER_CRASH,
                passed=False,
                fitness=None,
            ),
            program_id="pf1",
        )

        f2 = store.save_evaluation(
            problem_name="probe",
            source_code="f=2",
            eval_result=_ev(
                status=EvalStatus.TIMEOUT,
                passed=False,
                fitness=None,
            ),
            program_id="pf2",
        )

        assert [
            e.program_id for e in store.get_diverse_elites("probe")
        ] == ["p0", "p2"]

        assert store.get_champion("probe").program_id == "p0"

        assert store.sample_parent(
            "probe",
            explore_prob=0.0,
        ).program_id == "p0"

        assert {
            store.sample_parent(
                "probe",
                rng=random.Random(i),
                explore_prob=1.0,
            ).program_id
            for i in range(12)
        } == {"p0", "p2"}

        assert [
            p.program_id for p in store.get_lineage("p3")
        ] == [
            p0.program_id,
            p1.program_id,
            p2.program_id,
            p3.program_id,
        ]

        assert [
            p.program_id
            for p in store.get_lineage("p3", max_depth=2)
        ] == ["p2", "p3"]

        assert [
            f.program_id for f in store.recent_failures("probe")
        ] == [f2.program_id, f1.program_id]


def test_zero_dollar_quota_and_cross_provider_spend():
    with ArchiveStore(":memory:") as store:
        d1, d2 = "2026-12-12", "2026-12-13"

        assert store.within_daily_budget(
            "gemini",
            "g1",
            day_utc=d1,
        ) is True

        assert store.within_daily_budget(
            "openai",
            "gpt-4o",
            is_free_tier=False,
            day_utc=d1,
        ) is False

        assert store.within_daily_budget(
            "gemini",
            "g1",
            estimated_cost_usd=0.01,
            day_utc=d1,
        ) is False

        store.record_usage(
            "gemini",
            "g1",
            input_tokens=50,
            output_tokens=50,
            is_free_tier=True,
            day_utc=d1,
        )

        assert store.within_daily_budget(
            "gemini",
            "g1",
            max_requests=1,
            day_utc=d1,
        ) is False

        assert store.within_daily_budget(
            "gemini",
            "g1",
            max_tokens=100,
            day_utc=d1,
        ) is False

        assert store.within_daily_budget(
            "gemini",
            "g1",
            max_requests=1,
            day_utc=d2,
        ) is True

        store.record_usage(
            "p1",
            "m1",
            is_free_tier=True,
            day_utc=d1,
        )

        store.record_usage(
            "p1",
            "m1",
            is_free_tier=False,
            estimated_cost_usd=0.25,
            day_utc=d1,
        )

        assert store.get_daily_usage(
            "p1",
            "m1",
            day_utc=d1,
        )["is_free_tier"] is False

        assert store.within_daily_budget(
            "p1",
            "m1",
            is_free_tier=True,
            allow_paid=True,
            max_daily_usd=5.0,
            day_utc=d1,
        ) is False

        store.record_usage(
            "p2",
            "m2",
            is_free_tier=False,
            estimated_cost_usd=0.30,
            day_utc=d1,
        )

        assert math.isclose(
            store.get_daily_spend(day_utc=d1),
            0.55,
        )

        assert store.within_daily_budget(
            "gemini",
            "g1",
            day_utc=d1,
        ) is False

        assert store.within_daily_budget(
            "p2",
            "m2",
            allow_paid=True,
            is_free_tier=False,
            max_daily_usd=0.60,
            estimated_cost_usd=0.10,
            day_utc=d1,
        ) is False

        assert store.within_daily_budget(
            "p2",
            "m2",
            allow_paid=True,
            is_free_tier=False,
            max_daily_usd=0.65,
            estimated_cost_usd=0.10,
            day_utc=d1,
        ) is True


def test_end_to_end_generation_docker_and_archive_dedup(tmp_path):
    db = tmp_path / "e2e.sqlite3"
    problem = ProbeProblem()

    evaluator = Evaluator(
        DockerSandboxBackend(
            DockerSandboxConfig(default_timeout_s=15.0)
        )
    )

    code1 = (
        "def candidate_main(_data):\n"
        "    return True\n"
    )

    code2 = (
        "def   candidate_main( _data ):\n"
        "    # duplicate AST\n"
        "    return  True\n"
    )

    with ArchiveStore(db) as store:
        run = store.create_run(
            problem_name=problem.name,
            strategy="evolution",
            seed=1,
        )

        out1, ev1 = generate_and_evaluate(
            CandidateGenerator(_StubProvider([code1])),
            problem,
            evaluator,
            SCAFFOLD,
            task_description="Return True",
            seen_hashes=store.seen_ast_hashes(problem.name),
            split="train",
        )

        assert out1.status == "READY"
        assert ev1 is not None
        assert ev1.passed is True

        saved = store.save_evaluation(
            problem_name=problem.name,
            source_code=out1.artifact.source_code,
            eval_result=ev1,
            run_id=run.run_id,
            provider=out1.provider,
            model=out1.model,
        )

        assert saved.fitness == ev1.fitness

    with ArchiveStore(db) as reopened:
        out2, ev2 = generate_and_evaluate(
            CandidateGenerator(_StubProvider([code2])),
            problem,
            evaluator,
            SCAFFOLD,
            task_description="Return True",
            seen_hashes=reopened.seen_ast_hashes(problem.name),
            split="train",
        )

        assert out2.status == "DUPLICATE"
        assert out2.duplicate is True
        assert ev2 is None

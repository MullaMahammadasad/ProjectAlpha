"""Dedicated tests for evolution.runner checkpoints, crash recovery, budgets, and holdout."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Callable

import pytest

from adapters.circle_packing import CirclePackingProblem
from archive import ArchiveStore
from core import CandidateArtifact, EvalStatus, EvaluationResult, Evaluator, LocalSpawnBackend
from evolution.runner import (
    evaluate_verified_holdout,
    release_interrupted_holdout_reservation,
    run_evolution,
    verify_all_arms_complete,
)
from evolution.scaffolds import CIRCLE_PACKING_EVOLVE_SCAFFOLD, CIRCLE_PACKING_TASK_DESCRIPTION
from generation import CandidateGenerator, LLMQuotaError, LLMResponse


def _make_candidate_code(tag: str, score: float) -> str:
    return (
        "```python\n"
        "def candidate_main(input_data):\n"
        f"    _candidate_tag = {tag!r}\n"
        f"    # tag={tag} score={score:.4f}\n"
        "    return [[0.5, 0.5, 0.1]]\n"
        "```"
    )


class _ScriptedLLM:
    name = "mock"
    model = "mock-1"

    def __init__(self, steps: list[Callable[[str], str] | str | BaseException]) -> None:
        self._steps = list(steps)
        self.prompts: list[tuple[str, str]] = []
        self._idx = 0

    def generate(self, prompt: str, *, system_prompt: str | None = None, temperature: float = 0.4) -> LLMResponse:
        self.prompts.append((prompt, system_prompt or ""))
        if self._idx >= len(self._steps):
            raise RuntimeError("No more scripted LLM responses")
        item = self._steps[self._idx]
        self._idx += 1
        if isinstance(item, BaseException):
            raise item
        text = item(prompt) if callable(item) else item
        return LLMResponse(text=text, provider=self.name, model=self.model, input_tokens=10, output_tokens=20)


class _RecordingEvaluator(Evaluator):
    def __init__(self, *, fail_on: dict[tuple[str, int], BaseException] | None = None) -> None:
        super().__init__(LocalSpawnBackend())
        self.calls: list[tuple[str, str]] = []
        self.fail_on = dict(fail_on or {})
        self._split_counts: dict[str, int] = {}

    def evaluate(
        self,
        problem: CirclePackingProblem,
        artifact: CandidateArtifact,
        split: str | None = None,
        timeout_s: float | None = None,
    ) -> EvaluationResult:
        sp = split or "train"
        self._split_counts[sp] = self._split_counts.get(sp, 0) + 1
        idx = self._split_counts[sp]
        self.calls.append((sp, artifact.candidate_id))
        if (sp, idx) in self.fail_on:
            raise self.fail_on[(sp, idx)]
        m = re.search(r"score=([0-9.]+)", artifact.source_code)
        fit = float(m.group(1)) if m else 2.08
        return EvaluationResult(
            candidate_id=artifact.candidate_id,
            problem_name=problem.name,
            status=EvalStatus.PASS,
            passed=True,
            fitness=fit,
            case_results=[],
            summary_metrics={"min_gap": 0.01, "fit": fit},
            error_detail="",
            elapsed_ms=1.0,
        )


def _gen(llm: Any) -> CandidateGenerator:
    return CandidateGenerator(llm, max_repairs=0)


def test_equal_evaluation_budgets_ignore_duplicates_and_failures() -> None:
    problem = CirclePackingProblem()
    budget = 4
    results = {}
    for strategy in ("iid", "greedy", "archive"):
        store = ArchiveStore(":memory:")
        llm = _ScriptedLLM([
            _make_candidate_code("c1", 2.20),
            "not valid python syntax !!!",
            _make_candidate_code("c1", 2.20),  # duplicate AST
            _make_candidate_code("c2", 2.35),
            _make_candidate_code("c3", 2.40),
        ])
        ev = _RecordingEvaluator()
        res = run_evolution(
            problem=problem,
            evaluator=ev,
            generator=_gen(llm),
            archive=store,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy=strategy,
            budget_evaluations=budget,
            seed=7,
        )
        results[strategy] = res
        assert res.status == "completed"
        assert res.evaluations_performed == budget
        assert len(ev.calls) == budget
        assert res.duplicates_skipped == 1
        assert res.generation_failures == 1
        assert res.iterations_completed == 5
        store.close()
    assert len({r.evaluations_performed for r in results.values()}) == 1


def test_rng_state_restored_after_crash_and_generation_failure() -> None:
    problem = CirclePackingProblem()

    class _Crash(BaseException):
        pass

    # Interrupted run crashes on the third LLM request, then resumes.
    s_crash = ArchiveStore(":memory:")

    with pytest.raises(_Crash):
        run_evolution(
            problem=problem,
            evaluator=_RecordingEvaluator(),
            generator=_gen(_ScriptedLLM([
                _make_candidate_code("a1", 2.15),
                _make_candidate_code("a2", 2.30),
                _Crash("killed during generation"),
            ])),
            archive=s_crash,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy="archive",
            budget_evaluations=5,
            seed=123,
            explore_prob=0.9,
        )
    run_id = s_crash.conn.execute("SELECT run_id FROM runs").fetchone()[0]
    resumed = run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(_ScriptedLLM([
            _make_candidate_code("a3", 2.40),
            _make_candidate_code("a4", 2.45),
        ])),
        archive=s_crash,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="archive",
        budget_evaluations=5,
        seed=123,
        explore_prob=0.9,
        resume_run_id=run_id,
    )

    # Uninterrupted reference run where attempt 3 returns a normal generation failure.
    s_ref = ArchiveStore(":memory:")
    ref = run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(_ScriptedLLM([
            _make_candidate_code("a1", 2.15),
            _make_candidate_code("a2", 2.30),
            "bad syntax",
            _make_candidate_code("a3", 2.40),
            _make_candidate_code("a4", 2.45),
        ])),
        archive=s_ref,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="archive",
        budget_evaluations=5,
        seed=123,
        explore_prob=0.9,
    )
    parents_resumed = [
        r[0] for r in s_crash.conn.execute("SELECT parent_id FROM programs ORDER BY rowid").fetchall()
    ]
    parents_ref = [
        r[0] for r in s_ref.conn.execute("SELECT parent_id FROM programs ORDER BY rowid").fetchall()
    ]
    # Suffix of parent selections (normalizing run_id prefix) must match identically.
    norm_res = [p.split(":", 1)[1] if p else None for p in parents_resumed]
    norm_ref = [p.split(":", 1)[1] if p else None for p in parents_ref]
    assert norm_res == norm_ref
    assert resumed.generation_failures == ref.generation_failures == 1
    assert resumed.evaluations_performed == ref.evaluations_performed == 5
    s_crash.close()
    s_ref.close()

def test_interrupted_evaluation_consumes_budget_slot_on_resume() -> None:
    class _Crash(BaseException):
        pass

    problem = CirclePackingProblem()
    store = ArchiveStore(":memory:")
    ev_crash = _RecordingEvaluator(fail_on={("train", 3): _Crash("killed in eval")})

    with pytest.raises(_Crash):
        run_evolution(
            problem=problem,
            evaluator=ev_crash,
            generator=_gen(_ScriptedLLM([
                _make_candidate_code("c1", 2.15),
                _make_candidate_code("c2", 2.30),
            ])),
            archive=store,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy="greedy",
            budget_evaluations=4,
            seed=5,
        )

    run_id = store.conn.execute(
        "SELECT run_id FROM runs"
    ).fetchone()[0]

    ev_resume = _RecordingEvaluator()
    res = run_evolution(
        problem=problem,
        evaluator=ev_resume,
        generator=_gen(_ScriptedLLM([
            _make_candidate_code("c3", 2.40),
        ])),
        archive=store,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="greedy",
        budget_evaluations=4,
        seed=5,
        resume_run_id=run_id,
    )

    assert res.status == "completed"
    assert res.interrupted_evaluations == 1
    assert res.evaluations_performed == 4
    assert len(ev_resume.calls) == 1

    persisted = store.conn.execute(
        "SELECT COUNT(*) FROM programs WHERE run_id=?",
        (run_id,),
    ).fetchone()[0]

    assert persisted == 3
    store.close()


def test_quota_pause_resume_and_config_mismatch_rejected() -> None:
    problem = CirclePackingProblem()
    store = ArchiveStore(":memory:")

    paused = run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(_ScriptedLLM([
            _make_candidate_code("c1", 2.20),
            LLMQuotaError("daily limit"),
        ])),
        archive=store,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="iid",
        budget_evaluations=3,
        seed=9,
    )

    assert paused.status == "paused_quota"
    assert paused.evaluations_performed == 2

    with pytest.raises(ValueError, match="mismatch"):
        run_evolution(
            problem=problem,
            evaluator=_RecordingEvaluator(),
            generator=_gen(_ScriptedLLM([])),
            archive=store,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy="iid",
            budget_evaluations=4,
            seed=9,
            resume_run_id=paused.run_id,
        )

    done = run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(_ScriptedLLM([
            _make_candidate_code("c2", 2.30),
        ])),
        archive=store,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="iid",
        budget_evaluations=3,
        seed=9,
        resume_run_id=paused.run_id,
    )

    assert done.status == "completed"
    assert done.evaluations_performed == 3
    store.close()


def test_greedy_and_archive_mutate_parent_source_while_iid_stays_on_scaffold() -> None:
    problem = CirclePackingProblem()

    for strategy in ("greedy", "archive"):
        store = ArchiveStore(":memory:")
        llm = _ScriptedLLM([
            _make_candidate_code("champ1", 2.50),
            _make_candidate_code("champ2", 2.60),
        ])

        run_evolution(
            problem=problem,
            evaluator=_RecordingEvaluator(),
            generator=_gen(llm),
            archive=store,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy=strategy,
            budget_evaluations=3,
            seed=1,
            explore_prob=0.0,
        )

        assert "tag=champ1" in llm.prompts[1][0]
        store.close()

    store_iid = ArchiveStore(":memory:")
    llm_iid = _ScriptedLLM([
        _make_candidate_code("iid1", 2.50),
        _make_candidate_code("iid2", 2.60),
    ])

    run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(llm_iid),
        archive=store_iid,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="iid",
        budget_evaluations=3,
        seed=1,
    )

    assert "tag=iid1" not in llm_iid.prompts[1][0]
    store_iid.close()

def test_baseline_crash_recovery_consumes_budget_slot() -> None:
    class _Crash(BaseException):
        pass

    problem = CirclePackingProblem()
    store = ArchiveStore(":memory:")

    with pytest.raises(_Crash):
        run_evolution(
            problem=problem,
            evaluator=_RecordingEvaluator(
                fail_on={("train", 1): _Crash("baseline crash")}
            ),
            generator=_gen(_ScriptedLLM([])),
            archive=store,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy="iid",
            budget_evaluations=3,
            seed=4,
        )

    run_id = store.conn.execute(
        "SELECT run_id FROM runs"
    ).fetchone()[0]

    ev_res = _RecordingEvaluator()

    res = run_evolution(
        problem=problem,
        evaluator=ev_res,
        generator=_gen(
            _ScriptedLLM([
                _make_candidate_code("c1", 2.25)
            ])
        ),
        archive=store,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="iid",
        budget_evaluations=3,
        seed=4,
        resume_run_id=run_id,
    )

    assert res.status == "completed"
    assert res.interrupted_evaluations == 1
    assert res.evaluations_performed == 3
    assert len(ev_res.calls) == 2
    assert res.baseline_fitness == pytest.approx(2.08)

    store.close()


def test_verify_arms_and_at_most_once_holdout_with_recovery(
    tmp_path: Path,
) -> None:
    problem = CirclePackingProblem()

    dbs: dict[str, ArchiveStore] = {}
    runs = {}

    for st in ("iid", "greedy", "archive"):
        db = ArchiveStore(tmp_path / f"{st}_s1.sqlite3")
        dbs[st] = db

        runs[st] = run_evolution(
            problem=problem,
            evaluator=_RecordingEvaluator(),
            generator=_gen(
                _ScriptedLLM([
                    _make_candidate_code(st, 2.40)
                ])
            ),
            archive=db,
            scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
            task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
            strategy=st,
            budget_evaluations=2,
            seed=1,
        )

    all_paths = [
        tmp_path / f"{st}_s1.sqlite3"
        for st in ("iid", "greedy", "archive")
    ]

    verified = verify_all_arms_complete(
        all_paths,
        problem_name=problem.name,
        seeds=[1],
        budget_evaluations=2,
    )

    assert len(verified) == 3

    # Different scaffold hashes must invalidate the experiment.
    bad_db = ArchiveStore(tmp_path / "bad_archive.sqlite3")

    run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(
            _ScriptedLLM([
                _make_candidate_code("d", 2.40)
            ])
        ),
        archive=bad_db,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD + "\n# diff",
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="archive",
        budget_evaluations=2,
        seed=1,
    )

    bad_db.close()

    with pytest.raises(ValueError, match="config mismatch"):
        verify_all_arms_complete(
            [
                tmp_path / "iid_s1.sqlite3",
                tmp_path / "greedy_s1.sqlite3",
                tmp_path / "bad_archive.sqlite3",
            ],
            problem_name=problem.name,
            seeds=[1],
            budget_evaluations=2,
        )

    # Missing persisted evaluation records must lock holdout.
    tamper_db = ArchiveStore(tmp_path / "tamper.sqlite3")

    t_run = run_evolution(
        problem=problem,
        evaluator=_RecordingEvaluator(),
        generator=_gen(
            _ScriptedLLM([
                _make_candidate_code("t", 2.40)
            ])
        ),
        archive=tamper_db,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="archive",
        budget_evaluations=2,
        seed=1,
    )

    tamper_db.conn.execute(
        """
        DELETE FROM programs
        WHERE run_id = ?
          AND program_id != ?
        """,
        (t_run.run_id, f"{t_run.run_id}:baseline"),
    )
    tamper_db.conn.commit()
    tamper_db.close()

    with pytest.raises(ValueError, match="Holdout locked"):
        verify_all_arms_complete(
            [
                tmp_path / "iid_s1.sqlite3",
                tmp_path / "greedy_s1.sqlite3",
                tmp_path / "tamper.sqlite3",
            ],
            problem_name=problem.name,
            seeds=[1],
            budget_evaluations=2,
        )

    # Simulate a crash during the first holdout evaluation.
    with pytest.raises(RuntimeError, match="holdout crash"):
        evaluate_verified_holdout(
            problem=problem,
            evaluator=_RecordingEvaluator(
                fail_on={
                    ("holdout", 1): RuntimeError("holdout crash")
                }
            ),
            target_archive=dbs["archive"],
            run_id=runs["archive"].run_id,
            arm_archives=all_paths,
            seeds=[1],
            budget_evaluations=2,
        )

    # A second attempt must be blocked while the reservation exists.
    with pytest.raises(
        RuntimeError,
        match="holdout",
    ):
        evaluate_verified_holdout(
            problem=problem,
            evaluator=_RecordingEvaluator(),
            target_archive=dbs["archive"],
            run_id=runs["archive"].run_id,
            arm_archives=all_paths,
            seeds=[1],
            budget_evaluations=2,
        )

    # Manual release is allowed only after independently confirming
    # that no holdout evaluator remains active and no result was saved.
    assert release_interrupted_holdout_reservation(
        dbs["archive"],
        runs["archive"].run_id,
    ) is True

    ev_hold = _RecordingEvaluator()

    s1 = evaluate_verified_holdout(
        problem=problem,
        evaluator=ev_hold,
        target_archive=dbs["archive"],
        run_id=runs["archive"].run_id,
        arm_archives=all_paths,
        seeds=[1],
        budget_evaluations=2,
    )

    s2 = evaluate_verified_holdout(
        problem=problem,
        evaluator=ev_hold,
        target_archive=dbs["archive"],
        run_id=runs["archive"].run_id,
        arm_archives=all_paths,
        seeds=[1],
        budget_evaluations=2,
    )

    assert s1.program_id == s2.program_id
    assert s1.program_id == f"{runs['archive'].run_id}:holdout"
    assert len(ev_hold.calls) == 1

    with pytest.raises(RuntimeError, match="already exists"):
        release_interrupted_holdout_reservation(
            dbs["archive"],
            runs["archive"].run_id,
        )

    for db in dbs.values():
        db.close()


def test_local_spawn_circle_packing_runner_e2e() -> None:
    problem = CirclePackingProblem()
    store = ArchiveStore(":memory:")

    better = CIRCLE_PACKING_EVOLVE_SCAFFOLD.replace(
        "r = 0.08",
        "r = 0.081",
    )

    block = (
        better.split("# EVOLVE-BLOCK-START:main")[1]
        .split("# EVOLVE-BLOCK-END:main")[0]
    )

    res = run_evolution(
        problem=problem,
        evaluator=Evaluator(LocalSpawnBackend()),
        generator=_gen(
            _ScriptedLLM([
                f"```python\n{block}\n```"
            ])
        ),
        archive=store,
        scaffold_source=CIRCLE_PACKING_EVOLVE_SCAFFOLD,
        task_description=CIRCLE_PACKING_TASK_DESCRIPTION,
        strategy="greedy",
        budget_evaluations=2,
        seed=0,
    )

    assert res.status == "completed"
    assert res.baseline_fitness == pytest.approx(2.08)
    assert res.best_fitness == pytest.approx(2.106)

    store.close()

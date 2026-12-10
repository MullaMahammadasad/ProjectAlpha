"""Picklable ProblemSpec fixtures for Phase 3 Docker sandbox verification."""

from __future__ import annotations

from typing import Any, Literal

from core.problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    DatasetCase,
    EvalStatus,
    ProblemSpec,
)


class ProbeProblem(ProblemSpec):
    """Runs a no-arg probe() callable inside the sandbox."""

    @property
    def name(self) -> str:
        return "sandbox_probe"

    def get_cases(
        self, split: Literal["train", "dev", "holdout"] | None = None
    ) -> list[DatasetCase]:
        case = DatasetCase(case_id="probe_1", split="train", category="security", payload=None)
        if split is not None and split != "train":
            return []
        return [case]

    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        compiled = compile(artifact.source_code or "", "<probe>", "exec")
        ns: dict[str, Any] = {}
        exec(compiled, ns, ns)
        fn = ns.get("probe")
        if not callable(fn):
            raise ValueError("Missing callable probe()")
        return fn

    def evaluate_case(self, executable: Any, case: DatasetCase) -> CaseEvaluation:
        try:
            ok = executable()
        except Exception as exc:
            return CaseEvaluation(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                status=EvalStatus.CORRECTNESS_FAIL,
                passed=False,
                detail=f"{type(exc).__name__}: {exc}",
            )
        if ok is not True:
            return CaseEvaluation(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                status=EvalStatus.CORRECTNESS_FAIL,
                passed=False,
                detail=f"Probe returned {ok!r}",
            )
        return CaseEvaluation(
            case_id=case.case_id,
            split=case.split,
            category=case.category,
            status=EvalStatus.PASS,
            passed=True,
            objective=1.0,
        )


class BrokenSandboxObjectiveProblem(ProbeProblem):
    @property
    def name(self) -> str:
        return "broken_sandbox_objective"

    def compute_case_objective(
        self, case_eval: CaseEvaluation, case: DatasetCase
    ) -> float | None:
        del case_eval, case
        raise RuntimeError("boom in sandbox objective")

"""Host-side contract for isolated candidate execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from core.problem_spec import CandidateArtifact, CaseEvaluation, DatasetCase


@dataclass(frozen=True)
class CandidateSample:
    """Untrusted candidate output returned for host-side validation."""

    output: Any
    input_after: Any
    elapsed_ms: float


class SandboxProblem(Protocol):
    """Domain adapter whose trusted evaluation methods run on the host."""

    @property
    def name(self) -> str: ...

    def get_cases(self, split=None) -> list[DatasetCase]: ...

    def export_candidate(self, artifact: CandidateArtifact) -> str: ...

    def make_candidate_input(self, case: DatasetCase) -> Any: ...

    def evaluate_candidate_outputs(
        self,
        case: DatasetCase,
        samples: list[CandidateSample],
    ) -> CaseEvaluation: ...

    def compute_case_objective(
        self,
        case_eval: CaseEvaluation,
        case: DatasetCase,
    ) -> float | None: ...

    def aggregate_report(
        self,
        artifact: CandidateArtifact,
        case_results: list[CaseEvaluation],
        total_elapsed_ms: float,
    ): ...


def supports_sandbox_problem(problem: object) -> bool:
    """Fail closed unless every host-side sandbox method is implemented."""
    required_methods = (
        "get_cases",
        "export_candidate",
        "make_candidate_input",
        "evaluate_candidate_outputs",
        "compute_case_objective",
        "aggregate_report",
    )
    try:
        if not isinstance(getattr(problem, "name", None), str):
            return False
        return all(callable(getattr(problem, m, None)) for m in required_methods)
    except Exception:
        return False
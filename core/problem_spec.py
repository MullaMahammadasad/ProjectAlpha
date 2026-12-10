"""Problem-independent contracts for Project Alpha."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Literal


class EvalStatus(str, Enum):
    PASS = "PASS"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    BUILD_ERROR = "BUILD_ERROR"
    CORRECTNESS_FAIL = "CORRECTNESS_FAIL"
    INVARIANT_VIOLATION = "INVARIANT_VIOLATION"
    TIMEOUT = "TIMEOUT"
    WORKER_CRASH = "WORKER_CRASH"
    SANDBOX_ERROR = "SANDBOX_ERROR"


@dataclass(frozen=True)
class DatasetCase:
    case_id: str
    split: Literal["train", "dev", "holdout"]
    category: str
    payload: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateArtifact:
    """Problem-independent representation of a candidate."""

    candidate_id: str
    source_code: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CaseEvaluation:
    case_id: str
    split: str
    category: str
    status: EvalStatus
    passed: bool
    objective: float | None = None
    elapsed_ms: float | None = None
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass(frozen=True)
class EvaluationResult:
    candidate_id: str
    problem_name: str
    status: EvalStatus
    passed: bool
    fitness: float | None
    case_results: list[CaseEvaluation] = field(default_factory=list)
    summary_metrics: dict[str, Any] = field(default_factory=dict)
    error_detail: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "problem_name": self.problem_name,
            "status": self.status.value,
            "passed": self.passed,
            "fitness": self.fitness,
            "case_results": [case.to_dict() for case in self.case_results],
            "summary_metrics": dict(self.summary_metrics),
            "error_detail": self.error_detail,
            "elapsed_ms": self.elapsed_ms,
        }


_FAILURE_PRIORITY: tuple[EvalStatus, ...] = (
    EvalStatus.SANDBOX_ERROR,
    EvalStatus.WORKER_CRASH,
    EvalStatus.TIMEOUT,
    EvalStatus.SYNTAX_ERROR,
    EvalStatus.BUILD_ERROR,
    EvalStatus.INVARIANT_VIOLATION,
    EvalStatus.CORRECTNESS_FAIL,
)


class ProblemSpec(ABC):
    """Domain adapter interface separating problem logic from the evolution core."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this problem domain."""

    @abstractmethod
    def get_cases(
        self, split: Literal["train", "dev", "holdout"] | None = None
    ) -> list[DatasetCase]:
        """Return deterministic dataset cases, optionally filtered by split."""

    @abstractmethod
    def build_candidate(self, artifact: CandidateArtifact) -> Any:
        """Construct the runnable candidate object."""

    @abstractmethod
    def evaluate_case(
        self, executable: Any, case: DatasetCase
    ) -> CaseEvaluation:
        """Evaluate one case and validate correctness and invariants."""

    def compute_case_objective(
        self, case_eval: CaseEvaluation, case: DatasetCase
    ) -> float | None:
        """Return the objective for a passing case."""
        del case
        return case_eval.objective

    def aggregate_report(
        self,
        artifact: CandidateArtifact,
        case_results: list[CaseEvaluation],
        total_elapsed_ms: float,
    ) -> EvaluationResult:
        """Aggregate per-case evaluations into a final result."""
        if not case_results:
            return EvaluationResult(
                candidate_id=artifact.candidate_id,
                problem_name=self.name,
                status=EvalStatus.SANDBOX_ERROR,
                passed=False,
                fitness=None,
                error_detail="No dataset cases were evaluated.",
                elapsed_ms=total_elapsed_ms,
            )

        failures = [
            case for case in case_results
            if not case.passed or case.status != EvalStatus.PASS
        ]

        if failures:
            statuses = {case.status for case in failures}
            chosen_status = next(
                (status for status in _FAILURE_PRIORITY if status in statuses),
                failures[0].status,
            )
            first_message = next(
                (case.detail for case in failures if case.detail), ""
            )
            return EvaluationResult(
                candidate_id=artifact.candidate_id,
                problem_name=self.name,
                status=chosen_status,
                passed=False,
                fitness=None,
                case_results=case_results,
                error_detail=first_message,
                elapsed_ms=total_elapsed_ms,
            )

        objectives = [
            case.objective
            for case in case_results
            if case.objective is not None
        ]
        fitness = sum(objectives) / len(objectives) if objectives else 0.0

        return EvaluationResult(
            candidate_id=artifact.candidate_id,
            problem_name=self.name,
            status=EvalStatus.PASS,
            passed=True,
            fitness=float(fitness),
            case_results=case_results,
            elapsed_ms=total_elapsed_ms,
        )

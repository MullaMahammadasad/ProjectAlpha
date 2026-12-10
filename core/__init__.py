"""Problem-independent core contracts and evaluator for Project Alpha."""

from .evaluator import Evaluator, LocalSpawnBackend
from .problem_spec import (
    CandidateArtifact,
    CaseEvaluation,
    DatasetCase,
    EvalStatus,
    EvaluationResult,
    ProblemSpec,
)

__all__ = [
    "CandidateArtifact",
    "CaseEvaluation",
    "DatasetCase",
    "EvalStatus",
    "EvaluationResult",
    "Evaluator",
    "LocalSpawnBackend",
    "ProblemSpec",
]

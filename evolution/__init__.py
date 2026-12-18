"""Problem-independent evolutionary search, quota bridge, baselines, and analysis."""

from .analysis import (
    best_so_far_curve,
    bootstrap_ci,
    classify_edit,
    compute_cycling_rate,
    paired_bootstrap_ci,
    summarize_lineage_edits,
    unified_diff,
)
from .baselines import (
    TuningCeilingResult,
    perturb_numeric_constants,
    run_tuning_ceiling,
)
from .llm_bridge import (
    DEFAULT_GEMINI_MODELS,
    ModelBudget,
    QuotaAwareLLMClient,
    build_gemini_providers,
    parse_gemini_models,
)
from .runner import (
    EvolutionRunResult,
    Strategy,
    evaluate_on_split,
    run_evolution,
)
from .scaffolds import (
    CIRCLE_PACKING_EVOLVE_SCAFFOLD,
    CIRCLE_PACKING_TASK_DESCRIPTION,
)

__all__ = [
    "CIRCLE_PACKING_EVOLVE_SCAFFOLD",
    "CIRCLE_PACKING_TASK_DESCRIPTION",
    "DEFAULT_GEMINI_MODELS",
    "EvolutionRunResult",
    "ModelBudget",
    "QuotaAwareLLMClient",
    "Strategy",
    "TuningCeilingResult",
    "best_so_far_curve",
    "bootstrap_ci",
    "build_gemini_providers",
    "classify_edit",
    "compute_cycling_rate",
    "evaluate_on_split",
    "paired_bootstrap_ci",
    "parse_gemini_models",
    "perturb_numeric_constants",
    "run_evolution",
    "run_tuning_ceiling",
    "summarize_lineage_edits",
    "unified_diff",
]
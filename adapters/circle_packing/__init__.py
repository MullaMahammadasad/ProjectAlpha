"""26-circle packing domain adapter for Project Alpha."""

from adapters.circle_packing.problem import (
    CIRCLE_PACKING_SCAFFOLD,
    N_CIRCLES,
    PACKING_TOLERANCE,
    REFERENCE_SUM,
    CirclePackingProblem,
    verify_circle_packing,
)

__all__ = [
    "CIRCLE_PACKING_SCAFFOLD",
    "CirclePackingProblem",
    "N_CIRCLES",
    "PACKING_TOLERANCE",
    "REFERENCE_SUM",
    "verify_circle_packing",
]
"""Evolvable scaffolds and identical domain task descriptions across all arms."""

from __future__ import annotations

CIRCLE_PACKING_EVOLVE_SCAFFOLD = '''"""Baseline 26-circle packing scaffold for Project Alpha evolution."""

CIRCLE_COUNT = 26

# EVOLVE-BLOCK-START:main
def candidate_main(input_data):
    """Return 26 non-overlapping [x, y, radius] circles inside [0, 1]^2."""
    n = int(input_data.get("n", 26))
    cols, rows = 5, 6
    r = 0.08
    circles = []

    for idx in range(n):
        c = idx % cols
        row = idx // cols
        x = (c + 0.5) / cols
        y = (row + 0.5) / rows
        circles.append([x, y, r])

    return circles
# EVOLVE-BLOCK-END:main
'''

CIRCLE_PACKING_TASK_DESCRIPTION = (
    "Pack exactly n=26 variable-radius circles inside the unit square [0, 1]^2 "
    "to maximize sum(r_i).\n"
    "Constraints (strictly verified on host at 1e-9 tolerance):\n"
    "- Define candidate_main(input_data) returning 26 [x, y, r] finite floats with r > 0.\n"
    "- Every circle must lie inside [0, 1]^2: r <= x <= 1-r and r <= y <= 1-r.\n"
    "- No two circles may overlap: hypot(xi - xj, yi - yj) >= ri + rj.\n"
    "- Do NOT mutate input_data. Use only Python 3.12 standard library "
    "(e.g. math, random, heapq) because numpy and scipy are NOT installed.\n"
    "- Keep runtime well under 2 seconds per evaluation."
)
"""Scalar controllability margins and per-cell delta calibration."""

from __future__ import annotations

import math
from typing import Sequence


ScoreMatrix = Sequence[Sequence[float]]
# This is below the resolution of benchmark scores while remaining strictly
# positive under the runner's ordinary ``margin >= delta`` comparison.
MINIMUM_DELTA = 1e-12


class GenerationMarginError(ValueError):
    """A calibrated candidate is too weakly separated for generation."""


def _normalized_score_matrix(score_matrix: ScoreMatrix) -> list[list[float]]:
    rows = [list(row) for row in score_matrix]
    size = len(rows)
    if size < 2:
        raise ValueError("score matrices require at least two tasks")
    if any(len(row) != size for row in rows):
        raise ValueError("score matrices must be square")

    normalized: list[list[float]] = []
    for row in rows:
        normalized_row = [float(value) for value in row]
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in normalized_row
        ):
            raise ValueError("score matrix values must be finite and in [0, 1]")
        normalized.append(normalized_row)
    return normalized


def task_margins(score_matrix: ScoreMatrix) -> list[float]:
    """Return each diagonal score minus its row's best sibling score."""

    matrix = _normalized_score_matrix(score_matrix)
    return [
        row[index] - max(value for other, value in enumerate(row) if other != index)
        for index, row in enumerate(matrix)
    ]


def test_case_margin(score_matrix: ScoreMatrix) -> float:
    """Return the smallest task margin in a cross-score matrix."""

    return min(task_margins(score_matrix))


def calibrate_delta(
    oracle_score_matrices: Sequence[ScoreMatrix],
    epsilon: float = 0.0,
) -> float:
    """Calibrate a cell's scalar controllability threshold.

    For every oracle cross-score matrix, the smallest diagonal-vs-offdiagonal
    gap is its test_case margin.  The calibration defines ``D_min`` as the minimum such gap
    across the cell's oracle test_cases and reserves two score-repeatability
    bounds, yielding
    ``delta = max(MINIMUM_DELTA, D_min - 2 * epsilon)``.  The positive floor
    prevents a zero-margin (tied-score) matrix from passing a degenerate
    calibration.  ``epsilon`` is the measured replicate-noise bound and
    defaults to zero when no noise allowance is supplied.
    """

    noise = float(epsilon)
    if not math.isfinite(noise) or noise < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    if not oracle_score_matrices:
        raise ValueError("delta calibration requires at least one oracle matrix")
    d_min = min(test_case_margin(matrix) for matrix in oracle_score_matrices)
    return max(MINIMUM_DELTA, d_min - 2.0 * noise)


def require_generation_margin(
    oracle_score_matrices: Sequence[ScoreMatrix],
    *,
    family: str,
    floor: float,
    epsilon: float = 0.0,
) -> float:
    """Return a calibrated delta or reject a weak candidate test_case.

    ``floor`` is owned by the family rather than by this shared module.
    The comparison intentionally uses the *unclamped* quantity
    ``D_min - 2 * epsilon``.  Comparing only :func:`calibrate_delta` would let
    a tied or noise-swamped matrix hide behind ``MINIMUM_DELTA``.
    """

    if not isinstance(family, str) or not family.strip():
        raise ValueError("generation margin family must be a non-empty string")
    threshold = float(floor)
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("generation margin floor must be finite and in (0, 1]")
    noise = float(epsilon)
    if not math.isfinite(noise) or noise < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    if not oracle_score_matrices:
        raise ValueError("generation margin gate requires at least one oracle matrix")

    d_min = min(test_case_margin(matrix) for matrix in oracle_score_matrices)
    raw_delta = d_min - 2.0 * noise
    if raw_delta < threshold:
        raise GenerationMarginError(
            f"{family} calibrated generation delta {raw_delta:.12g} is below "
            f"its family floor {threshold:.12g} "
            f"(D_min={d_min:.12g}, epsilon={noise:.12g})"
        )
    return calibrate_delta(oracle_score_matrices, epsilon=noise)


__all__ = [
    "GenerationMarginError",
    "MINIMUM_DELTA",
    "calibrate_delta",
    "test_case_margin",
    "task_margins",
    "require_generation_margin",
]

"""Formal VIF metrics and report aggregation.

All matrices use row = mission instructed, column = mission fulfilled,
including factor-metric tensors and policy-evaluation JSON. Infrastructure
failures remain unscored and are reported separately from mission outcomes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from vifbench.core.axes import Cell


RESULTS_SCHEMA = "vifbench.policy_eval.v3"
SUPPORTED_RESULTS_SCHEMAS = {RESULTS_SCHEMA}
METRICS_REPORT_SCHEMA = "vifbench.metrics_report.v3"
DEFAULT_BOOTSTRAP_REPS = 2_000
DEFAULT_CONFIDENCE = 0.95
UNDERPOWERED_TEST_CASES = 10
SETTLED_FINAL_STATE_PROTOCOL = "settled_final_state_v1"
INFRA_FAILURE_STATUSES = {
    "failed_invalid",
    "policy_error",
    "transport_error",
    "transport_timeout",
    "server_contract_error",
    "sim_unstable",
    "render_error",
    "evaluator_error",
    "worker_crash",
}

SCALAR_METRICS = (
    "success_rate",
    "confusion_rate",
    "fail_rate",
    "strict",
    "margin",
    "margin_controllability",
    "identification_accuracy",
    "scene_prior_index",
    "instruction_sensitivity",
    "partial_following",
)


def _status_from_stop_reason(stop_reason: str) -> str:
    if stop_reason == "step_budget_exhausted":
        return "budget_exhausted"
    if stop_reason.startswith("invalid_action"):
        return "action_invalid"
    if stop_reason == "oracle_incompletable":
        return "oracle_incompletable"
    if stop_reason.startswith("rollout_exception"):
        return "policy_error"
    return "ok"


def _count_mapping(value: Any, *, label: str) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    result: dict[str, int] = {}
    for key, raw_count in value.items():
        if (
            not isinstance(raw_count, int)
            or isinstance(raw_count, bool)
            or raw_count < 0
        ):
            raise ValueError(f"{label}.{key} must be a non-negative integer")
        if raw_count:
            result[str(key)] = raw_count
    return dict(sorted(result.items()))


def _merge_counts(values: Sequence[Mapping[str, int]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for counts in values:
        for key, count in counts.items():
            if count:
                result[str(key)] = result.get(str(key), 0) + int(count)
    return dict(sorted(result.items()))


def _test_case_failure_counts(test_case: Mapping[str, Any]) -> dict[str, int]:
    scorable_statuses = ({"ok", "budget_exhausted"}
                         if test_case.get("scoring_protocol") == SETTLED_FINAL_STATE_PROTOCOL
                         else {"ok"})
    declared = test_case.get("failure_counts")
    declared_counts = (
        None
        if declared is None
        else _count_mapping(declared, label="failure_counts")
    )
    statuses = test_case.get("status_matrix")
    if isinstance(statuses, Sequence) and not isinstance(statuses, (str, bytes)):
        matrix = np.asarray(statuses, dtype=object)
        if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
            counts: dict[str, int] = {}
            for index in range(matrix.shape[0]):
                status = matrix[index, index]
                if isinstance(status, str) and status not in scorable_statuses:
                    counts[status] = counts.get(status, 0) + 1
            counts = dict(sorted(counts.items()))
            if declared_counts is not None and declared_counts != counts:
                raise ValueError(
                    "failure_counts does not match status_matrix diagonal"
                )
            return counts
    if declared_counts is not None:
        return declared_counts
    infos = test_case.get("run_info")
    if not isinstance(infos, Sequence) or isinstance(infos, (str, bytes)):
        return {}
    counts: dict[str, int] = {}
    for info in infos:
        if not isinstance(info, Mapping):
            continue
        status = info.get("status")
        if not isinstance(status, str) or not status:
            status = _status_from_stop_reason(str(info.get("stop_reason", "")))
        if status not in scorable_statuses:
            counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def _test_case_infra_failure_counts(test_case: Mapping[str, Any]) -> dict[str, int]:
    declared = test_case.get("infra_failure_counts")
    failures = _test_case_failure_counts(test_case)
    computed = {
        status: count
        for status, count in failures.items()
        if status in INFRA_FAILURE_STATUSES
    }
    if declared is not None:
        declared_counts = _count_mapping(
            declared,
            label="infra_failure_counts",
        )
        if test_case.get("status_matrix") is not None and declared_counts != computed:
            raise ValueError(
                "infra_failure_counts does not match status_matrix diagonal"
            )
        return declared_counts
    return computed


def _score_array(values: Any, *, name: str = "score matrix") -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square 2-D matrix")
    if matrix.shape[0] < 2:
        raise ValueError(f"{name} must contain at least two tasks")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    if np.any(matrix < 0.0) or np.any(matrix > 1.0):
        raise ValueError(f"{name} values must lie in [0, 1]")
    return matrix


def _nullable_square_array(values: Any, *, name: str) -> np.ndarray:
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"{name} must be a square 2-D matrix")
    if raw.shape[0] < 2:
        raise ValueError(f"{name} must contain at least two tasks")
    matrix = np.full(raw.shape, np.nan, dtype=float)
    for index, value in np.ndenumerate(raw):
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} values must be numeric or null") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} non-null values must be finite")
        matrix[index] = number
    return matrix


def _status_matrix(
    test_case: Mapping[str, Any],
    *,
    k: int,
    result_schema: str,
) -> np.ndarray:
    raw = test_case.get("status_matrix")
    if raw is not None:
        matrix = np.asarray(raw, dtype=object)
        if matrix.shape != (k, k):
            raise ValueError("status matrix must match the score matrix")
        if any(not isinstance(value, str) or not value for value in matrix.flat):
            raise ValueError("status matrix must contain non-empty strings")
        return matrix
    infos = test_case.get("run_info")
    if isinstance(infos, Sequence) and not isinstance(infos, (str, bytes)):
        if len(infos) == k and all(
            isinstance(info, Mapping)
            and isinstance(info.get("status"), str)
            and info.get("status")
            for info in infos
        ):
            statuses = [str(info["status"]) for info in infos]
            if test_case.get("scoring_protocol") == SETTLED_FINAL_STATE_PROTOCOL:
                return np.asarray([
                    ["ok" if status in {"ok", "budget_exhausted"} else status] * k
                    for status in statuses
                ], dtype=object)
            return np.asarray(
                [
                    [
                        statuses[row]
                        if statuses[row] != "ok"
                        else statuses[column]
                        if statuses[column] != "ok"
                        else "ok"
                        for column in range(k)
                    ]
                    for row in range(k)
                ],
                dtype=object,
            )
    raise ValueError("v3 test case is missing status_matrix")


def _has_explicit_status(test_case: Mapping[str, Any]) -> bool:
    if test_case.get("status_matrix") is not None:
        return True
    infos = test_case.get("run_info")
    return bool(
        isinstance(infos, Sequence)
        and not isinstance(infos, (str, bytes))
        and infos
        and all(
            isinstance(info, Mapping)
            and isinstance(info.get("status"), str)
            and info.get("status")
            for info in infos
        )
    )


def _success_array(values: Any) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError("confusion matrix must be a square 2-D matrix")
    if raw.shape[0] < 2:
        raise ValueError("confusion matrix must contain at least two tasks")
    if raw.dtype != np.bool_:
        try:
            numeric = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("confusion matrix must contain booleans") from exc
        if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
            raise ValueError("confusion matrix must contain booleans")
    return raw.astype(bool, copy=False)


def _factor_array(values: Any) -> np.ndarray:
    factors = np.asarray(values, dtype=float)
    if (
        factors.ndim != 3
        or factors.shape[0] != factors.shape[1]
        or factors.shape[0] < 2
        or factors.shape[2] < 1
    ):
        raise ValueError(
            "factor metrics must have shape (tasks, tasks, factors)"
        )
    if not np.isfinite(factors).all():
        raise ValueError("factor metrics must contain only finite values")
    return factors


def success_rate(confusion_matrix: Any) -> float:
    """Return the share of rollouts that fulfill their instructed mission."""

    matrix = _success_array(confusion_matrix)
    return float(np.mean(np.diag(matrix)))


def strict(confusion_matrix: Any) -> bool:
    """Return whether every rollout fulfills only its own mission.

    Sibling exclusivity makes the off-diagonal check redundant for admitted
    test cases; retain it as a sanity check on the evaluator.
    """

    matrix = _success_array(confusion_matrix)
    diagonal = np.diag(matrix)
    off_diagonal = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    return bool(np.all(diagonal) and not np.any(off_diagonal))


def task_margins(score_matrix: Any) -> np.ndarray:
    """Return each fulfilled mission column's diagonal-minus-best-other margin."""

    matrix = _score_array(score_matrix)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, -np.inf)
    return np.diag(matrix) - np.max(off_diagonal, axis=0)


def test_case_margin(score_matrix: Any) -> float:
    """Return :math:`m_g`, the minimum task margin."""

    return float(np.min(task_margins(score_matrix)))


def margin_controllability(score_matrix: Any, delta: float) -> bool:
    """Return :math:`C_g^delta` for a stored, non-negative cell margin."""

    threshold = float(delta)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("delta must be finite and non-negative")
    return bool(test_case_margin(score_matrix) >= threshold)


def identification_accuracy(score_matrix: Any) -> float:
    """Return row-wise mission identification accuracy; ties are failures."""

    matrix = _score_array(score_matrix)
    correct = 0
    for instruction in range(matrix.shape[0]):
        row = matrix[instruction]
        maximum = np.max(row)
        winners = np.flatnonzero(row == maximum)
        correct += int(winners.size == 1 and winners[0] == instruction)
    return correct / matrix.shape[0]


def scene_prior_index(score_matrix: Any) -> float:
    """Return fulfilled-column constancy across instructed missions."""

    matrix = _score_array(score_matrix)
    k = matrix.shape[0]
    one_hot_variance = (k - 1.0) / (k * k)
    value = 1.0 - float(np.mean(np.var(matrix, axis=0))) / one_hot_variance
    if math.isclose(value, 0.0, rel_tol=0.0, abs_tol=1e-15):
        return 0.0
    if math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-15):
        return 1.0
    return value


def instruction_sensitivity(
    factor_metrics: Any,
    oracle_value: float | None = None,
) -> float:
    """Return mean pairwise behavior-signature distance across instructions.

    Each instruction's signature concatenates its factor-metric vector across
    all mission evaluators.  Supplying ``oracle_value`` returns the normalized
    value.  A non-positive oracle value is not a valid normalizer.
    """

    factors = _factor_array(factor_metrics)
    signatures = factors.reshape(factors.shape[0], -1)
    distances = [
        float(np.linalg.norm(signatures[left] - signatures[right]))
        for left in range(signatures.shape[0])
        for right in range(left + 1, signatures.shape[0])
    ]
    raw = float(np.mean(distances))
    if oracle_value is None:
        return raw
    normalizer = float(oracle_value)
    if not math.isfinite(normalizer) or normalizer <= 0.0:
        raise ValueError("oracle instruction sensitivity must be finite and positive")
    return raw / normalizer


def confusion_rate(confusion_matrix: Any) -> float:
    """Return the share fulfilling a sibling instead of the instructed mission.

    Own-mission success takes precedence if a nonexclusive synthetic matrix
    fulfills several missions. Admitted test cases have exclusive siblings.
    """

    matrix = _success_array(confusion_matrix)
    return float(np.mean(~np.diag(matrix) & np.any(matrix, axis=1)))


def fail_rate(confusion_matrix: Any) -> float:
    """Return one minus the success and confusion rates over scored rollouts."""

    return 1.0 - success_rate(confusion_matrix) - confusion_rate(confusion_matrix)


def partial_following(factor_metrics: Any) -> float:
    """Return the mean normalized factor satisfaction on the diagonal."""

    factors = _factor_array(factor_metrics)
    diagonal = factors[np.arange(factors.shape[0]), np.arange(factors.shape[0])]
    if np.any(diagonal < 0.0) or np.any(diagonal > 1.0):
        raise ValueError("partial-following factors must lie in [0, 1]")
    return float(np.mean(diagonal))


def test_case_statistics(
    score_matrix: Any,
    confusion_matrix: Any,
    *,
    delta: float | None,
    factor_metrics: Any | None = None,
    oracle_instruction_sensitivity: float | None = None,
) -> dict[str, Any]:
    """Compute mission outcomes and diagnostics for one test case."""

    scores = _score_array(score_matrix)
    successes = _success_array(confusion_matrix)
    if scores.shape != successes.shape:
        raise ValueError("score and confusion matrices must have the same shape")
    sensitivity_raw = (
        instruction_sensitivity(factor_metrics)
        if factor_metrics is not None
        else None
    )
    sensitivity = sensitivity_raw
    sensitivity_normalized = False
    if sensitivity_raw is not None and oracle_instruction_sensitivity is not None:
        sensitivity = instruction_sensitivity(
            factor_metrics,
            oracle_instruction_sensitivity,
        )
        sensitivity_normalized = True
    return {
        "success_rate": success_rate(successes),
        "confusion_rate": confusion_rate(successes),
        "fail_rate": fail_rate(successes),
        "strict": strict(successes),
        "margin": test_case_margin(scores),
        "margin_delta": None if delta is None else float(delta),
        "margin_controllability": (
            None if delta is None else margin_controllability(scores, delta)
        ),
        "identification_accuracy": identification_accuracy(scores),
        "scene_prior_index": scene_prior_index(scores),
        "instruction_sensitivity": sensitivity,
        "instruction_sensitivity_raw": sensitivity_raw,
        "instruction_sensitivity_normalized": sensitivity_normalized,
        "partial_following": (
            partial_following(factor_metrics)
            if factor_metrics is not None
            else None
        ),
        "confusion_matrix": successes.copy(),
    }


def percentile_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int | np.random.SeedSequence = 0,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Return a seeded percentile CI for a mean, resampling observations."""

    samples = np.asarray(values, dtype=float).reshape(-1)
    if samples.size == 0:
        raise ValueError("bootstrap values must not be empty")
    if not np.isfinite(samples).all():
        raise ValueError("bootstrap values must contain only finite values")
    _validate_bootstrap(reps, confidence)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, samples.size, size=(reps, samples.size))
    means = np.mean(samples[indices], axis=1)
    return _interval(means, confidence)


def _validate_bootstrap(reps: int, confidence: float) -> None:
    if not isinstance(reps, int) or isinstance(reps, bool) or reps <= 0:
        raise ValueError("bootstrap reps must be a positive integer")
    level = float(confidence)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence must be finite and in (0, 1)")


def _interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - float(confidence)) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(low), float(high)


def _load_payload(
    path_or_dict: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], str | None]:
    if isinstance(path_or_dict, Mapping):
        return dict(path_or_dict), None
    source = Path(path_or_dict)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read result JSON {source}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{source} must contain a JSON object")
    return payload, str(source)


def _matrix_factor_names(
    matrix: Sequence[Sequence[Any]],
    explicit_names: Sequence[str] | None,
    *,
    indices: Sequence[int] | None = None,
) -> tuple[list[str], list[str]]:
    selected = list(range(len(matrix))) if indices is None else list(indices)
    if not selected:
        return (
            [],
            [] if explicit_names is None else [str(name) for name in explicit_names],
        )
    entry_names = [
        {str(name) for name in _factor_mapping(entry)}
        for row_index, row in enumerate(matrix)
        for column_index, entry in enumerate(row)
        if row_index in selected and column_index in selected
    ]
    available = sorted(set.intersection(*entry_names)) if entry_names else []
    if explicit_names is not None:
        partial_names = [str(name) for name in explicit_names]
        diagonal_names = [
            {str(name) for name in _factor_mapping(matrix[index][index])}
            for index in selected
        ]
        common_diagonal = (
            set.intersection(*diagonal_names) if diagonal_names else set()
        )
        unknown = sorted(set(partial_names).difference(common_diagonal))
        if unknown:
            raise ValueError(
                f"instruction factor names are absent from matrix: {unknown}"
            )
        return available, partial_names
    # Runner factor metrics mix satisfaction fractions with errors, distances,
    # thresholds, and counts.  Their values alone cannot identify direction or
    # semantics, so P_g is unavailable until the producer names its normalized
    # instruction-satisfaction factors explicitly.
    return available, []


def _factor_mapping(entry: Any) -> Mapping[str, Any]:
    if isinstance(entry, Mapping):
        value = entry.get("factor_metrics", {})
    else:
        value = getattr(entry, "factor_metrics", {})
    return value if isinstance(value, Mapping) else {}


def _factor_tensor(
    runner_matrix: Sequence[Sequence[Any]],
    names: Sequence[str],
    *,
    indices: Sequence[int] | None = None,
) -> np.ndarray | None:
    if not names:
        return None
    selected = (
        list(range(len(runner_matrix)))
        if indices is None
        else list(indices)
    )
    k = len(selected)
    if k < 2:
        return None
    tensor = np.empty((k, k, len(names)), dtype=float)
    for instruction_out, instruction in enumerate(selected):
        for fulfilled_out, fulfilled in enumerate(selected):
            metrics = _factor_mapping(runner_matrix[instruction][fulfilled])
            for factor, name in enumerate(names):
                value = metrics.get(name, 0.0)
                try:
                    tensor[instruction_out, fulfilled_out, factor] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"factor metric {name!r} must be numeric"
                    ) from exc
    if not np.isfinite(tensor).all():
        raise ValueError("factor metrics must contain only finite values")
    return tensor


def _test_case_arrays(
    test_case: Mapping[str, Any],
    *,
    success_threshold: float,
    result_schema: str,
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray]:
    if "score_matrix" not in test_case:
        raise ValueError("test case is missing score_matrix")
    runner_scores = _nullable_square_array(
        test_case["score_matrix"],
        name="score matrix",
    )
    k = runner_scores.shape[0]
    statuses = _status_matrix(test_case, k=k, result_schema=result_schema)
    valid_indices = [
        index for index in range(k)
        if statuses[index, index] == "ok"
    ]
    valid_mask = np.zeros((k, k), dtype=bool)
    if valid_indices:
        if test_case.get("scoring_protocol") == SETTLED_FINAL_STATE_PROTOCOL:
            # Columns name mission criteria, not sibling executions. A failed
            # sibling rollout does not remove its criterion from a valid row.
            valid_mask[valid_indices, :] = True
        else:
            # Preserve the historical square masking convention; absent
            # evaluator cells cannot be reconstructed from an end status.
            valid_mask[np.ix_(valid_indices, valid_indices)] = True
    if result_schema == RESULTS_SCHEMA:
        if np.any(np.isfinite(runner_scores) & ~valid_mask):
            raise ValueError("failed score-matrix cells must be null")
        if np.any(np.isnan(runner_scores) & valid_mask):
            raise ValueError("scored score-matrix cells must be numeric")
    full_scores = runner_scores
    raw_success = test_case.get("confusion_matrix")
    if raw_success is None:
        full_successes = full_scores >= success_threshold
    else:
        raw = np.asarray(raw_success, dtype=object)
        if raw.shape != runner_scores.shape:
            raise ValueError("score and confusion matrices must have the same shape")
        full_successes = np.zeros(raw.shape, dtype=bool)
        for index, value in np.ndenumerate(raw):
            if value is None:
                if result_schema == RESULTS_SCHEMA and valid_mask[index]:
                    raise ValueError("scored confusion-matrix cells must be booleans")
                continue
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("confusion matrix must contain booleans or null")
            if result_schema == RESULTS_SCHEMA and not valid_mask[index]:
                raise ValueError("failed confusion-matrix cells must be null")
            full_successes[index] = bool(value)
    if len(valid_indices) < 2:
        return (
            np.empty((0, 0), dtype=float),
            np.empty((0, 0), dtype=bool),
            valid_indices,
            full_scores,
            full_successes,
        )
    selected = np.ix_(valid_indices, valid_indices)
    return (
        full_scores[selected],
        full_successes[selected],
        valid_indices,
        full_scores,
        full_successes,
    )


def _resolve_delta(
    payload: Mapping[str, Any],
    cell_name: str,
    cell_row: Mapping[str, Any],
    delta_by_cell: float | Mapping[str, float] | None,
) -> tuple[float | None, str]:
    value: Any
    if isinstance(delta_by_cell, Mapping) and cell_name in delta_by_cell:
        value = delta_by_cell[cell_name]
        source = "explicit_formal_override"
    elif delta_by_cell is not None and not isinstance(delta_by_cell, Mapping):
        value = delta_by_cell
        source = "explicit_formal_override"
    else:
        basis = cell_row.get(
            "margin_delta_basis",
            payload.get("margin_delta_basis"),
        )
        if basis == "fulfilled_mission":
            if cell_row.get("margin_delta") is not None:
                value = cell_row["margin_delta"]
            else:
                root = payload.get("margin_delta")
                value = root.get(cell_name) if isinstance(root, Mapping) else root
            source = "stored_formal"
        else:
            value = None
            source = (
                "stored_other_margin_basis_incompatible"
                if cell_row.get("margin_delta") is not None
                or payload.get("margin_delta") is not None
                else "unavailable"
            )
    if value is None:
        return None, source
    delta = float(value)
    if not math.isfinite(delta) or delta < 0.0:
        raise ValueError(f"cell {cell_name} has an invalid margin delta")
    return delta, source


def _cell_counts(
    payload: Mapping[str, Any],
    cell_name: str,
    cell_row: Mapping[str, Any],
    admitted: int,
) -> tuple[int, int | None, int | None, int | None, float | None]:
    admission_counts = cell_row.get("admission_counts")
    if isinstance(admission_counts, Mapping):
        eligible = admission_counts.get("admitted")
        excluded = admission_counts.get("excluded")
        candidates = admission_counts.get("candidates")
        if eligible is None and excluded is None and candidates is None:
            return admitted, None, None, None, None
        if (
            not isinstance(eligible, int)
            or isinstance(eligible, bool)
            or eligible < admitted
            or not isinstance(excluded, int)
            or isinstance(excluded, bool)
            or excluded < 0
            or not isinstance(candidates, int)
            or isinstance(candidates, bool)
            or candidates != eligible + excluded
        ):
            raise ValueError(f"cell {cell_name} has invalid admission counts")
        rate = excluded / candidates if candidates else 0.0
        return admitted, eligible, excluded, candidates, rate

    completability = cell_row.get("completability")
    if isinstance(completability, Mapping):
        declared_admitted = completability.get("admitted")
        excluded = completability.get("excluded")
        excluded_infra = completability.get("excluded_infra", 0)
        if (
            not isinstance(declared_admitted, int)
            or isinstance(declared_admitted, bool)
            or declared_admitted < 0
            or not isinstance(excluded, int)
            or isinstance(excluded, bool)
            or excluded < 0
            or not isinstance(excluded_infra, int)
            or isinstance(excluded_infra, bool)
            or excluded_infra < 0
        ):
            raise ValueError(f"cell {cell_name} has invalid completability counts")
        expected_reports = declared_admitted + excluded_infra
        if expected_reports != admitted:
            raise ValueError(
                f"cell {cell_name} expects {expected_reports} scored/infra reports "
                f"but stores {admitted}"
            )
        candidates = admitted + excluded
        candidates -= excluded_infra
    else:
        declared = payload.get("n_test_cases_per_cell", admitted)
        if (
            not isinstance(declared, int)
            or isinstance(declared, bool)
            or declared < admitted
        ):
            raise ValueError(f"cell {cell_name} has an invalid candidate count")
        candidates = declared
        excluded = declared - admitted
    rate = excluded / candidates if candidates else 0.0
    return declared_admitted if isinstance(completability, Mapping) else admitted, (
        declared_admitted if isinstance(completability, Mapping) else admitted
    ), excluded, candidates, rate


def _explicit_factor_names(
    payload: Mapping[str, Any],
    cell_row: Mapping[str, Any],
    test_case: Mapping[str, Any],
) -> Sequence[str] | None:
    for owner in (test_case, cell_row, payload):
        value = owner.get("instruction_factor_names")
        if value is not None:
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise ValueError("instruction_factor_names must be a sequence")
            return [str(name) for name in value]
    return None


def _oracle_sensitivity_map(
    payload: Mapping[str, Any] | None,
) -> dict[
    tuple[str, str],
    tuple[Sequence[Sequence[Any]], list[int], Sequence[str] | None],
]:
    if payload is None:
        return {}
    per_cell = payload.get("per_cell")
    if not isinstance(per_cell, Mapping):
        raise ValueError("oracle result has no per_cell mapping")
    result: dict[
        tuple[str, str],
        tuple[Sequence[Sequence[Any]], list[int], Sequence[str] | None],
    ] = {}
    result_schema = str(payload.get("schema", ""))
    for cell_name, cell_row in per_cell.items():
        if not isinstance(cell_row, Mapping):
            continue
        test_cases = cell_row.get("test_cases", [])
        if not isinstance(test_cases, Sequence):
            continue
        for index, test_case in enumerate(test_cases):
            if not isinstance(test_case, Mapping):
                continue
            matrix = test_case.get("matrix")
            if not isinstance(matrix, Sequence):
                continue
            if _test_case_infra_failure_counts(test_case):
                continue
            try:
                (
                    _scores,
                    _successes,
                    valid_indices,
                    _full_scores,
                    _full_successes,
                ) = _test_case_arrays(
                    test_case,
                    success_threshold=1.0,
                    result_schema=result_schema,
                )
            except ValueError:
                continue
            uid = str(test_case.get("test_case_uid", index))
            result[(str(cell_name), uid)] = (
                matrix,
                valid_indices,
                _explicit_factor_names(payload, cell_row, test_case),
            )
    return result


def _mean_confusion(matrices: Sequence[np.ndarray]) -> list[list[float | None]] | None:
    if not matrices:
        return None
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("all test cases in a cell must use the same K")
    stacked = np.stack(matrices)
    result = np.full(shape, np.nan, dtype=float)
    for row in range(shape[0]):
        for column in range(shape[1]):
            values = stacked[:, row, column]
            finite = values[np.isfinite(values)]
            if finite.size:
                result[row, column] = float(np.mean(finite))
    return [
        [
            (
                None
                if not math.isfinite(result[row, column])
                else float(result[row, column])
            )
            for column in range(shape[1])
        ]
        for row in range(shape[0])
    ]


def _expanded_confusion(
    confusion: np.ndarray,
    *,
    k: int,
    valid_indices: Sequence[int],
) -> np.ndarray:
    result = np.full((k, k), np.nan, dtype=float)
    for row_out, row in enumerate(valid_indices):
        for column_out, column in enumerate(valid_indices):
            result[row, column] = confusion[row_out, column_out]
    return result


def _metric_estimate(
    values: Sequence[float],
    bootstrap: np.ndarray | None,
    confidence: float,
) -> dict[str, Any]:
    if not values:
        return {"estimate": None, "ci": [None, None]}
    assert bootstrap is not None
    low, high = _interval(bootstrap, confidence)
    return {
        "estimate": float(np.mean(values)),
        "ci": [low, high],
    }


def _aggregate_cells(
    cells: Sequence[dict[str, Any]],
    *,
    confidence: float,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for name in SCALAR_METRICS:
        usable = [
            cell
            for cell in cells
            if cell["metrics"][name]["estimate"] is not None
        ]
        if not usable:
            metrics[name] = {"estimate": None, "ci": [None, None]}
            continue
        if name == "instruction_sensitivity":
            scales = {
                str(cell["instruction_sensitivity_scale"])
                for cell in usable
            }
            if len(scales) != 1:
                metrics[name] = {
                    "estimate": None,
                    "ci": [None, None],
                    "reason": "mixed raw and oracle-normalized scales",
                }
                continue
        estimates = [cell["metrics"][name]["estimate"] for cell in usable]
        samples = np.mean(
            np.stack([cell["_bootstrap"][name] for cell in usable]),
            axis=0,
        )
        low, high = _interval(samples, confidence)
        metrics[name] = {
            "estimate": float(np.mean(estimates)),
            "ci": [low, high],
        }
        if name == "instruction_sensitivity":
            metrics[name]["scale"] = next(iter(scales))
    failure_counts = _merge_counts(
        [
            cell.get("failure_counts", {})
            for cell in cells
            if isinstance(cell.get("failure_counts", {}), Mapping)
        ]
    )
    infra_failure_counts = _merge_counts(
        [
            cell.get("infra_failure_counts", {})
            for cell in cells
            if isinstance(cell.get("infra_failure_counts", {}), Mapping)
        ]
    )
    unscored_reason_counts: dict[str, int] = {}
    for cell in cells:
        for reason, count in cell.get("unscored_reason_counts", {}).items():
            unscored_reason_counts[str(reason)] = (
                unscored_reason_counts.get(str(reason), 0) + int(count)
            )
    return {
        "n_cells": len(cells),
        "n_scored_test_cases": sum(int(cell.get("n_scored", 0)) for cell in cells),
        "n_unscored_test_cases": sum(
            int(cell.get("n_unscored", 0)) for cell in cells
        ),
        "unscored_reason_counts": dict(sorted(unscored_reason_counts.items())),
        "metrics": metrics,
        "score": metrics["strict"],
        "failure_counts": failure_counts,
        "infra_failure_counts": infra_failure_counts,
        "n_failures": sum(failure_counts.values()),
        "n_infra_failures": sum(infra_failure_counts.values()),
    }


def summarize_result_json(
    path_or_dict: str | Path | Mapping[str, Any],
    delta_by_cell: float | Mapping[str, float] | None = None,
    *,
    oracle_result: str | Path | Mapping[str, Any] | None = None,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = 0,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, Any]:
    """Summarize one runner result JSON according to ``docs/evaluation.md``."""

    _validate_bootstrap(bootstrap_reps, confidence)
    payload, source = _load_payload(path_or_dict)
    result_schema = str(payload.get("schema", ""))
    if result_schema not in SUPPORTED_RESULTS_SCHEMAS:
        raise ValueError(
            "result is not a supported policy-evaluation payload"
        )
    per_cell = payload.get("per_cell")
    if not isinstance(per_cell, Mapping) or not per_cell:
        raise ValueError("result has no per_cell mapping")
    normalized_deltas: float | dict[str, float] | None
    if isinstance(delta_by_cell, Mapping):
        normalized_deltas = {
            key.format() if isinstance(key, Cell) else str(key): float(value)
            for key, value in delta_by_cell.items()
        }
        unknown = sorted(set(normalized_deltas).difference(map(str, per_cell)))
        if unknown:
            raise ValueError(f"delta mapping contains unknown cells: {unknown}")
    else:
        normalized_deltas = delta_by_cell

    oracle_payload = None
    if oracle_result is not None:
        oracle_payload, _oracle_source = _load_payload(oracle_result)
        if oracle_payload.get("schema") not in SUPPORTED_RESULTS_SCHEMAS:
            raise ValueError(
                "oracle result is not a supported policy-evaluation payload"
            )
        if oracle_payload.get("family") != payload.get("family"):
            raise ValueError("oracle result family does not match policy result family")
    elif (
        bool(payload.get("cheating"))
        or str(payload.get("policy", "")).lower() == "oracle"
    ):
        oracle_payload = payload
    oracle_sensitivity = _oracle_sensitivity_map(oracle_payload)

    seed_sequence = np.random.SeedSequence(seed)
    cell_seeds = seed_sequence.spawn(len(per_cell))
    cells: dict[str, dict[str, Any]] = {}
    family_name = str(payload.get("family", ""))
    for (cell_name_raw, cell_row_raw), cell_seed in zip(
        sorted(per_cell.items(), key=lambda item: str(item[0])),
        cell_seeds,
    ):
        cell_name = str(cell_name_raw)
        if not isinstance(cell_row_raw, Mapping):
            raise ValueError(f"cell {cell_name} must be an object")
        cell_row = cell_row_raw
        test_cases_raw = cell_row.get("test_cases")
        if not isinstance(test_cases_raw, Sequence) or isinstance(test_cases_raw, (str, bytes)):
            raise ValueError(f"cell {cell_name} has invalid test case reports")
        test_cases = list(test_cases_raw)
        (
            admitted,
            admission_eligible,
            excluded,
            candidates,
            exclusion_rate,
        ) = _cell_counts(payload, cell_name, cell_row, len(test_cases))
        delta, delta_source = _resolve_delta(
            payload,
            cell_name,
            cell_row,
            normalized_deltas,
        )
        threshold = float(
            cell_row.get(
                "success_threshold",
                payload.get("success_threshold", 1.0),
            )
        )
        if not math.isfinite(threshold):
            raise ValueError(f"cell {cell_name} has an invalid success threshold")

        test_case_rows: list[dict[str, Any]] = []
        confusions: list[np.ndarray] = []
        all_factor_names: set[str] = set()
        all_partial_names: set[str] = set()
        has_complete_oracle_normalization = True
        has_sensitivity_test_cases = False
        for test_case_index, test_case_raw in enumerate(test_cases):
            if not isinstance(test_case_raw, Mapping):
                raise ValueError(f"cell {cell_name} contains a non-object test case")
            test_case = test_case_raw
            (
                scores,
                successes,
                valid_indices,
                full_scores,
                full_successes,
            ) = _test_case_arrays(
                test_case,
                success_threshold=threshold,
                result_schema=result_schema,
            )
            k = full_scores.shape[0]
            failure_counts = _test_case_failure_counts(test_case)
            infra_failure_counts = _test_case_infra_failure_counts(test_case)
            infra_unscored = (
                bool(infra_failure_counts)
                and _has_explicit_status(test_case)
            ) or (
                test_case.get("scoring_status") == "unscored"
                and test_case.get("unscored_reason") == "infra"
            )
            runner_matrix = test_case.get("matrix")
            all_tensor = None
            partial_tensor = None
            factor_names: list[str] = []
            partial_names: list[str] = []
            explicit_names = _explicit_factor_names(payload, cell_row, test_case)
            if isinstance(runner_matrix, Sequence):
                if len(runner_matrix) != k or any(
                    not isinstance(row, Sequence) or len(row) != k
                    for row in runner_matrix
                ):
                    raise ValueError(f"cell {cell_name} test case matrix does not match K")
                factor_names, partial_names = _matrix_factor_names(
                    runner_matrix,
                    explicit_names,
                    indices=valid_indices,
                )
                all_tensor = _factor_tensor(
                    runner_matrix,
                    factor_names,
                    indices=valid_indices,
                )
                partial_tensor = _factor_tensor(
                    runner_matrix,
                    partial_names,
                    indices=valid_indices,
                )
                all_factor_names.update(factor_names)
                all_partial_names.update(partial_names)

            uid = str(test_case.get("test_case_uid", test_case_index))
            oracle_entry = oracle_sensitivity.get((cell_name, uid))
            raw_sensitivity_tensor = (
                all_tensor if len(valid_indices) >= 2 else None
            )
            normalization_tensor = None
            normalizer = None
            normalization_reason = None
            if oracle_payload is not None and oracle_entry is None:
                normalization_reason = "oracle_test_case_missing"
            elif oracle_entry is not None and isinstance(runner_matrix, Sequence):
                oracle_matrix, oracle_valid_indices, oracle_explicit_names = (
                    oracle_entry
                )
                oracle_valid_set = set(oracle_valid_indices)
                shared_indices = [
                    index for index in valid_indices if index in oracle_valid_set
                ]
                if len(shared_indices) < 2:
                    normalization_reason = "fewer_than_two_shared_tasks"
                else:
                    policy_names, _policy_partial_names = _matrix_factor_names(
                        runner_matrix,
                        explicit_names,
                        indices=shared_indices,
                    )
                    oracle_names, _oracle_partial_names = _matrix_factor_names(
                        oracle_matrix,
                        oracle_explicit_names,
                        indices=shared_indices,
                    )
                    if tuple(policy_names) == tuple(oracle_names):
                        normalization_tensor = _factor_tensor(
                            runner_matrix,
                            policy_names,
                            indices=shared_indices,
                        )
                        oracle_tensor = _factor_tensor(
                            oracle_matrix,
                            oracle_names,
                            indices=shared_indices,
                        )
                        if oracle_tensor is not None:
                            normalizer = instruction_sensitivity(oracle_tensor)
                            if normalizer <= 0.0:
                                normalization_reason = (
                                    "oracle_sensitivity_not_positive"
                                )
                    else:
                        normalization_reason = "factor_names_differ"
            stats = {
                "success_rate": None,
                "confusion_rate": None,
                "fail_rate": None,
                "strict": None,
                "margin": None,
                "margin_delta": delta,
                "margin_controllability": None,
                "identification_accuracy": None,
                "scene_prior_index": None,
                "instruction_sensitivity": None,
                "instruction_sensitivity_raw": None,
                "instruction_sensitivity_normalized": False,
                "instruction_sensitivity_normalization_reason": None,
                "partial_following": None,
                "confusion_matrix": np.full((k, k), np.nan, dtype=float),
            }
            if not infra_unscored and len(valid_indices) >= 2:
                stats = test_case_statistics(
                    scores,
                    successes,
                    delta=delta,
                )
            if not infra_unscored:
                selected = np.ix_(valid_indices, valid_indices)
                if test_case.get("scoring_protocol") == SETTLED_FINAL_STATE_PROTOCOL:
                    confusion = np.full((k, k), np.nan, dtype=float)
                    confusion[valid_indices, :] = full_successes[valid_indices, :].astype(float)
                    stats["confusion_matrix"] = confusion
                else:
                    stats["confusion_matrix"] = _expanded_confusion(
                        full_successes[selected].astype(float),
                        k=k,
                        valid_indices=valid_indices,
                    )
                stats["success_rate"] = success_rate(full_successes)
                stats["confusion_rate"] = confusion_rate(full_successes)
                stats["fail_rate"] = fail_rate(full_successes)
                if len(valid_indices) != k:
                    stats["strict"] = False
                    stats["margin_controllability"] = (
                        False if delta is not None else None
                    )
            if not infra_unscored and raw_sensitivity_tensor is not None:
                has_sensitivity_test_cases = True
                sensitivity_raw = instruction_sensitivity(
                    raw_sensitivity_tensor
                )
                stats["instruction_sensitivity_raw"] = sensitivity_raw
                if (
                    normalization_tensor is not None
                    and normalizer is not None
                    and normalizer > 0.0
                ):
                    stats["instruction_sensitivity"] = (
                        instruction_sensitivity(normalization_tensor)
                        / normalizer
                    )
                    stats["instruction_sensitivity_normalized"] = True
                elif oracle_payload is not None:
                    stats["instruction_sensitivity"] = sensitivity_raw
                    stats["instruction_sensitivity_normalized"] = None
                    stats[
                        "instruction_sensitivity_normalization_reason"
                    ] = (
                        normalization_reason
                        or "oracle_normalization_unavailable"
                    )
                    has_complete_oracle_normalization = False
                else:
                    stats["instruction_sensitivity"] = sensitivity_raw
                    stats["instruction_sensitivity_normalized"] = False
            if not infra_unscored and partial_tensor is not None:
                stats["partial_following"] = partial_following(partial_tensor)
            else:
                stats["partial_following"] = None
            stats["failure_counts"] = failure_counts
            stats["infra_failure_counts"] = infra_failure_counts
            stats["n_failures"] = sum(stats["failure_counts"].values())
            stats["n_infra_failures"] = sum(
                stats["infra_failure_counts"].values()
            )
            stats["test_case_uid"] = uid
            stats["k"] = k
            stats["scoring_status"] = (
                "unscored" if infra_unscored else "scored"
            )
            stats["unscored_reason"] = "infra" if infra_unscored else None
            stats["scored_task_indices"] = valid_indices
            stats["factor_names"] = factor_names
            stats["partial_following_factor_names"] = partial_names
            test_case_rows.append(stats)
            confusions.append(stats["confusion_matrix"])

        if has_sensitivity_test_cases and not has_complete_oracle_normalization:
            for row in test_case_rows:
                row["instruction_sensitivity"] = row[
                    "instruction_sensitivity_raw"
                ]
                if row["instruction_sensitivity_normalized"] is True:
                    row["instruction_sensitivity_normalized"] = False
                    row[
                        "instruction_sensitivity_normalization_reason"
                    ] = "cell_contains_unnormalized_test_cases"

        values_by_metric: dict[str, list[float]] = {
            name: [
                float(row[name])
                for row in test_case_rows
                if row[name] is not None
            ]
            for name in SCALAR_METRICS
        }
        rng = np.random.default_rng(cell_seed)
        bootstrap_by_metric: dict[str, np.ndarray | None] = {
            name: None for name in SCALAR_METRICS
        }
        bootstrap_indices: dict[int, np.ndarray] = {}
        for name, values in values_by_metric.items():
            if values:
                count = len(values)
                if count not in bootstrap_indices:
                    bootstrap_indices[count] = rng.integers(
                        0,
                        count,
                        size=(bootstrap_reps, count),
                    )
                indices = bootstrap_indices[count]
                array = np.asarray(values, dtype=float)
                bootstrap_by_metric[name] = np.mean(array[indices], axis=1)

        metrics = {
            name: _metric_estimate(
                values,
                bootstrap_by_metric[name],
                confidence,
            )
            for name, values in values_by_metric.items()
        }
        failure_counts = _merge_counts(
            [row["failure_counts"] for row in test_case_rows]
        )
        infra_failure_counts = _merge_counts(
            [row["infra_failure_counts"] for row in test_case_rows]
        )
        scored_test_cases = [
            row for row in test_case_rows if row["scoring_status"] == "scored"
        ]
        unscored_reason_counts: dict[str, int] = {}
        for row in test_case_rows:
            if row["scoring_status"] == "scored":
                continue
            reason = str(row.get("unscored_reason") or "unknown")
            unscored_reason_counts[reason] = (
                unscored_reason_counts.get(reason, 0) + 1
            )
        parsed_cell = Cell.parse(cell_name)
        completability = cell_row.get("completability")
        excluded_incompletable = (
            int(completability.get("excluded_incompletable", excluded or 0))
            if isinstance(completability, Mapping)
            else excluded
        )
        excluded_infra = (
            int(completability.get("excluded_infra", 0))
            if isinstance(completability, Mapping)
            else 0
        )
        cell_summary = {
            "family": family_name,
            "cell": cell_name,
            "axes": parsed_cell.to_dict(),
            "headline": bool(cell_row.get("headline", True)),
            "n_admitted": admitted,
            "n_scored": len(scored_test_cases),
            "n_unscored": len(test_case_rows) - len(scored_test_cases),
            "unscored_reason_counts": dict(sorted(unscored_reason_counts.items())),
            "n_admission_eligible": admission_eligible,
            "n_excluded": excluded,
            "n_excluded_incompletable": excluded_incompletable,
            "n_excluded_infra": excluded_infra,
            "exclusion_reason_counts": {
                "incompletable": excluded_incompletable,
                "infra": excluded_infra,
            },
            "n_candidates": candidates,
            "exclusion_rate": exclusion_rate,
            "underpowered": len(scored_test_cases) < UNDERPOWERED_TEST_CASES,
            "margin_delta": delta,
            "margin_delta_source": delta_source,
            "k_values": sorted({int(row["k"]) for row in test_case_rows}),
            "instruction_sensitivity_scale": (
                "oracle_normalized"
                if has_sensitivity_test_cases and has_complete_oracle_normalization
                else "raw"
            ),
            "factor_names": sorted(all_factor_names),
            "partial_following_factor_names": sorted(all_partial_names),
            "failure_counts": failure_counts,
            "infra_failure_counts": infra_failure_counts,
            "n_failures": sum(failure_counts.values()),
            "n_infra_failures": sum(infra_failure_counts.values()),
            "metrics": metrics,
            "confusion_matrix": _mean_confusion(confusions),
            "test_cases": [
                {
                    key: (
                        [
                            [bool(entry) if math.isfinite(entry) else None for entry in line]
                            for line in value
                        ]
                        if isinstance(value, np.ndarray)
                        else value
                    )
                    for key, value in row.items()
                }
                for row in test_case_rows
            ],
            "_bootstrap": bootstrap_by_metric,
        }
        cells[cell_name] = cell_summary

    admitted_cells = [cell for cell in cells.values() if cell["n_scored"] > 0]
    family_scores = {
        family: _aggregate_cells(
            [cell for cell in admitted_cells if cell["family"] == family],
            confidence=confidence,
        )
        for family in sorted({cell["family"] for cell in admitted_cells})
    }
    axes: dict[str, dict[str, Any]] = {}
    for axis_name in ("a", "b", "c", "d"):
        levels = sorted(
            {cell["axes"][axis_name] for cell in admitted_cells}
        )
        axes[axis_name.upper()] = {
            level: _aggregate_cells(
                [
                    cell
                    for cell in admitted_cells
                    if cell["axes"][axis_name] == level
                ],
                confidence=confidence,
            )
            for level in levels
        }

    headline_cells = [
        cell
        for cell in admitted_cells
        if cell["headline"]
    ]
    vif_rollup = _aggregate_cells(headline_cells, confidence=confidence)
    chance_cells = []
    for cell in headline_cells:
        k_values = cell["k_values"]
        if k_values:
            chance_cells.append(float(np.mean([1.0 / k for k in k_values])))
    vif = {
        **vif_rollup["score"],
        "metric": "strict",
        "n_cells_admitted": len(headline_cells),
        "n_cells_claimed": sum(
            bool(cell["headline"]) for cell in cells.values()
        ),
        "coverage": (
            f"{len(headline_cells)}/"
            f"{sum(bool(cell['headline']) for cell in cells.values())}"
        ),
        "references": {
            "blind_controllability": 0.0,
            "random_identification": (
                float(np.mean(chance_cells)) if chance_cells else None
            ),
        },
    }

    for cell in cells.values():
        cell.pop("_bootstrap")
    failure_counts = _merge_counts(
        [
            cell.get("failure_counts", {})
            for cell in cells.values()
            if isinstance(cell.get("failure_counts", {}), Mapping)
        ]
    )
    infra_failure_counts = _merge_counts(
        [
            cell.get("infra_failure_counts", {})
            for cell in cells.values()
            if isinstance(cell.get("infra_failure_counts", {}), Mapping)
        ]
    )
    unscored_reason_counts: dict[str, int] = {}
    exclusion_reason_counts = {"incompletable": 0, "infra": 0}
    for cell in cells.values():
        for reason, count in cell.get("unscored_reason_counts", {}).items():
            unscored_reason_counts[str(reason)] = (
                unscored_reason_counts.get(str(reason), 0) + int(count)
            )
        for reason in exclusion_reason_counts:
            value = cell.get("exclusion_reason_counts", {}).get(reason, 0)
            if value is not None:
                exclusion_reason_counts[reason] += int(value)
    return {
        "schema": METRICS_REPORT_SCHEMA,
        "source": source,
        "label": payload.get("label"),
        "family": family_name,
        "policy": str(payload.get("policy", "")),
        "execution_backend": str(payload.get("execution_backend", "")),
        "provenance": payload.get("provenance"),
        "failure_counts": failure_counts,
        "infra_failure_counts": infra_failure_counts,
        "n_failures": sum(failure_counts.values()),
        "n_infra_failures": sum(infra_failure_counts.values()),
        "n_scored_test_cases": sum(
            int(cell.get("n_scored", 0)) for cell in cells.values()
        ),
        "n_unscored_test_cases": sum(
            int(cell.get("n_unscored", 0)) for cell in cells.values()
        ),
        "unscored_reason_counts": dict(sorted(unscored_reason_counts.items())),
        "exclusion_reason_counts": exclusion_reason_counts,
        "bootstrap": {
            "method": "percentile bootstrap over test cases, stratified by cell",
            "reps": bootstrap_reps,
            "confidence": float(confidence),
            "seed": int(seed),
        },
        "cells": cells,
        "families": family_scores,
        "axes": axes,
        "vif": vif,
    }


__all__ = [
    "DEFAULT_BOOTSTRAP_REPS",
    "DEFAULT_CONFIDENCE",
    "METRICS_REPORT_SCHEMA",
    "RESULTS_SCHEMA",
    "SCALAR_METRICS",
    "SUPPORTED_RESULTS_SCHEMAS",
    "UNDERPOWERED_TEST_CASES",
    "success_rate",
    "confusion_rate",
    "fail_rate",
    "test_case_margin",
    "test_case_statistics",
    "identification_accuracy",
    "instruction_sensitivity",
    "margin_controllability",
    "task_margins",
    "partial_following",
    "percentile_bootstrap_ci",
    "scene_prior_index",
    "strict",
    "summarize_result_json",
]

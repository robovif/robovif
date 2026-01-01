from __future__ import annotations

from vifbench.core.progress import report_progress
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from vifbench.core.axes import (
    d1_selection,
    d6_temporal_profile,
    d7_relational_structure,
)
from vifbench.core.test_case import Task
from vifbench.envs.tabletop import Trajectory


def _lcs(left: list[str], right: list[str]) -> int:
    row = [0] * (len(right) + 1)
    for a in left:
        previous = 0
        for index, b in enumerate(right, start=1):
            old = row[index]
            row[index] = previous + 1 if a == b else max(row[index], row[index - 1])
            previous = old
    return row[-1]


@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict[str, float] = field(default_factory=dict)
    violations: dict[str, int] = field(default_factory=dict)
    notes: str = ""
    progress: float | None = None

    @property
    def metrics(self) -> dict[str, float]:
        return self.factor_metrics


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


def _touches(trajectory: Trajectory) -> tuple[list[Any], list[str]]:
    observed = [
        event.get("part_id")
        for event in trajectory.events
        if event.get("kind") == "touch"
    ]
    return observed, [str(value) for value in observed if value is not None]


def _mission_type(value: Task | dict[str, Any], mission: dict[str, Any]) -> str:
    if isinstance(value, Task):
        if value.cell.d == d1_selection:
            return "p01_subset_touch"
        if value.cell.d == d6_temporal_profile:
            return "p04_timed_press"
        if value.cell.d == d7_relational_structure:
            return "p05_relation_touch"
    return str(mission.get("mission_type", "p02_ordered_touch"))


class TouchInOrderEvaluator:
    @report_progress("touch_in_order")
    def score(
        self,
        trajectory: Trajectory,
        final_state_or_task: dict[str, Any] | Task,
        task: Task | dict[str, Any] | None = None,
    ) -> Evaluation:
        target = final_state_or_task if task is None else task
        mission = _mission(target)  # final state is intentionally irrelevant to the immutable tabletop family.
        mission_type = _mission_type(target, mission)
        observed, normalized = _touches(trajectory)
        if mission_type == "p01_subset_touch":
            expected_set = {str(value) for value in mission["selection"]}
            observed_set = set(normalized)
            wrong_or_missed = sum(
                value is None or str(value) not in expected_set
                for value in observed
            )
            repeated = sum(
                max(count - 1, 0)
                for part_id, count in Counter(normalized).items()
                if part_id in expected_set
            )
            matched = len(expected_set.intersection(observed_set))
            recall = matched / max(len(expected_set), 1)
            precision = matched / max(len(observed_set), 1)
            success = observed_set == expected_set and wrong_or_missed == 0
            return Evaluation(
                success=success,
                score=float(recall),
                factor_metrics={
                    "selection_recall": float(recall),
                    "selection_precision": float(precision),
                    "extra_touches": float(wrong_or_missed),
                    "repeated_selected_touches": float(repeated),
                },
                violations={"extra_touches": int(wrong_or_missed)},
                notes=(
                    ""
                    if success
                    else f"observed set {sorted(observed_set)}, expected {sorted(expected_set)}"
                ),
            )
        if mission_type == "p05_relation_touch":
            expected = [str(value) for value in mission["selection"]]
            if len(expected) != 1:
                raise ValueError("relation-touch selection must contain one target")
            target_id = expected[0]
            success = observed == [target_id]
            wrong_target = int(bool(observed) and observed[0] != target_id)
            extra = max(len(observed) - 1, 0) + sum(
                value is None for value in observed
            )
            return Evaluation(
                success=success,
                score=float(success),
                factor_metrics={
                    "target_touch": float(success),
                    "wrong_target": float(wrong_target),
                    "extra_touches": float(extra),
                },
                violations={
                    "wrong_target": wrong_target,
                    "extra_touches": int(extra),
                },
                notes="" if success else f"observed {observed}, expected {target_id}",
            )
        if mission_type == "p04_timed_press":
            expected = [str(value) for value in mission["order"]]
            touch_events = [
                event
                for event in trajectory.events
                if event.get("kind") == "touch"
            ]
            observed_order = [
                str(event.get("part_id"))
                for event in touch_events
                if event.get("part_id") is not None
            ]
            expected_holds = [float(value) for value in mission["hold_durations"]]
            recovered_holds = [
                float(event.get("hold", 0.0))
                for event in touch_events[: len(expected_holds)]
            ]
            long_threshold = float(mission.get("long_hold_threshold_seconds", 1.4))
            short_limit = float(mission.get("short_hold_max_seconds", 1.0))
            hold_checks = []
            for expected_hold, recovered in zip(expected_holds, recovered_holds):
                if expected_hold >= long_threshold:
                    hold_checks.append(recovered >= long_threshold)
                else:
                    hold_checks.append(recovered < short_limit)
            missing_holds = max(len(expected_holds) - len(recovered_holds), 0)
            wrong_holds = hold_checks.count(False) + missing_holds
            extra = max(len(touch_events) - len(expected), 0) + sum(
                event.get("part_id") is None for event in touch_events
            )
            sequence_exact = observed_order == expected and len(touch_events) == len(expected)
            success = sequence_exact and wrong_holds == 0 and extra == 0
            long_values = [
                recovered
                for expected_hold, recovered in zip(expected_holds, recovered_holds)
                if expected_hold >= long_threshold
            ]
            short_values = [
                recovered
                for expected_hold, recovered in zip(expected_holds, recovered_holds)
                if expected_hold < long_threshold
            ]
            return Evaluation(
                success=success,
                score=float(success),
                factor_metrics={
                    "sequence_exact": float(sequence_exact),
                    "long_press_correct": float(wrong_holds == 0),
                    "minimum_long_hold": min(long_values) if long_values else 0.0,
                    "maximum_short_hold": max(short_values) if short_values else 0.0,
                    "extra_touches": float(extra),
                },
                violations={
                    "wrong_hold_duration": int(wrong_holds),
                    "extra_touches": int(extra),
                },
                notes=(
                    ""
                    if success
                    else f"observed {observed_order}/{recovered_holds}, expected {expected}/{expected_holds}"
                ),
            )
        expected = [str(value) for value in mission["order"]]
        allowed = {str(value) for value in mission["selection"]}
        if not set(expected).issubset(allowed):
            raise ValueError("touch order must be a subset of selection")
        observed_counts = Counter(normalized)
        expected_counts = Counter(expected)
        # Surplus duplicates are extra too, even when they hit a selected part.
        extra = sum(
            max(count - expected_counts[part_id], 0)
            for part_id, count in observed_counts.items()
        ) + sum(value is None for value in observed)
        lcs_ratio = _lcs(normalized, expected) / max(len(expected), 1)
        followed_default = bool("default_order" in mission and normalized == [str(v) for v in mission["default_order"]])
        first_divergence = next(
            (
                index
                for index in range(max(len(normalized), len(expected)))
                if index >= len(normalized)
                or index >= len(expected)
                or normalized[index] != expected[index]
            ),
            max(len(normalized), len(expected)),
        )
        contact_errors: list[float] = []
        if task is not None and isinstance(final_state_or_task, dict):
            positions = {
                str(part["id"]): part["pose"]["xy"]
                for part in final_state_or_task.get("parts", [])
            }
            for event in trajectory.events:
                part_id = event.get("part_id")
                if event.get("kind") == "touch" and part_id in positions:
                    contact_errors.append(
                        float(
                            sum(
                                (float(event["xy"][axis]) - float(positions[part_id][axis])) ** 2
                                for axis in (0, 1)
                            )
                            ** 0.5
                        )
                    )
        success = observed == expected and extra == 0
        return Evaluation(
            success=success,
            score=float(min(lcs_ratio, 1.0)),
            factor_metrics={
                "order_lcs": float(lcs_ratio),
                "extra_touches": float(extra),
                "followed_uncorrected_default": float(followed_default),
                "mean_contact_point_error": (
                    sum(contact_errors) / len(contact_errors) if contact_errors else 0.0
                ),
                "time_to_first_divergence": float(first_divergence),
            },
            violations={
                "extra_touches": int(extra),
                "followed_uncorrected_default": int(followed_default),
            },
            notes="" if success else f"observed {observed}, expected {expected}",
        )


def evaluate(trajectory: Trajectory, task: Task | dict[str, Any]) -> Evaluation:
    return TouchInOrderEvaluator().score(trajectory, task)

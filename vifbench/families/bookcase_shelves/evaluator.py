from __future__ import annotations

from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import Trajectory
from vifbench.core.progress import report_score_progress
from vifbench.families.touch_in_order.evaluator import Evaluation

from .common import failed_picks, place_attempts, slot_metrics


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class BookcaseShelvesEvaluator:
    """Scalar-native scoring for slot installation.

    The scalar is (occupied target slots - occupied off-target slots) /
    expected, clipped to [0, 1]; the binary criterion is every target slot
    occupied, no off-target slot occupied, and nothing left held. Shelf
    identity never matters -- only which slots end up occupied."""

    @report_score_progress
    def score(
        self,
        trajectory: Trajectory,
        final_state_or_task: dict[str, Any] | Task,
        task: Task | dict[str, Any] | None = None,
    ) -> Evaluation:
        if task is None:
            raise TypeError("bookcase_shelves evaluation requires the final state")
        if not isinstance(final_state_or_task, dict):
            raise TypeError("bookcase_shelves final_state must be a dictionary")
        final_state = final_state_or_task
        mission = _mission(task)
        if str(mission.get("mission_type")) == "d7_pins":
            # bookcase_hard difficulty row: pin-hole scoring
            from .hard import evaluate_hard

            return evaluate_hard(trajectory, final_state, mission)
        if str(mission.get("mission_type")) != "d7_slots":
            raise ValueError(f"unknown bookcase_shelves family: {mission.get('mission_type')!r}")
        metrics = slot_metrics(final_state, mission["occupied_slots"])
        attempts = place_attempts(trajectory)
        extra_places = max(len(attempts) - len(mission["occupied_slots"]), 0)
        pick_failures = failed_picks(trajectory)
        score = float(metrics["score"])
        if metrics["held_at_end"] > 0:
            score = 0.0
        score = min(max(score, 0.0), 1.0)
        success = (
            metrics["occupied_target"] == metrics["expected"]
            and metrics["extra_occupied"] == 0
            and metrics["held_at_end"] == 0
        )
        notes = ""
        if not success:
            notes = (
                f"occupied={metrics['occupied_target']}/{metrics['expected']}, "
                f"extra_occupied={metrics['extra_occupied']}, "
                f"held={metrics['held_at_end']}"
            )
        return Evaluation(
            success=bool(success),
            score=score,
            factor_metrics={
                "slot_credit": float(metrics["score"]),
                "occupied_target": float(metrics["occupied_target"]),
                "expected": float(metrics["expected"]),
                "extra_occupied": float(metrics["extra_occupied"]),
                "extra_places": float(extra_places),
                "failed_picks": float(len(pick_failures)),
                "held_at_end": float(metrics["held_at_end"]),
            },
            violations={
                "missing_slots": int(metrics["expected"] - metrics["occupied_target"]),
                "extra_occupied": int(metrics["extra_occupied"]),
                "failed_picks": int(len(pick_failures)),
                "held_at_end": int(metrics["held_at_end"]),
            },
            notes=notes,
        )


def evaluate(
    trajectory: Trajectory,
    final_state: dict[str, Any],
    task: Task | dict[str, Any],
) -> Evaluation:
    return BookcaseShelvesEvaluator().score(trajectory, final_state, task)


__all__ = ["Evaluation", "BookcaseShelvesEvaluator", "evaluate"]

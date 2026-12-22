from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import Trajectory
from vifbench.core.progress import report_score_progress
from vifbench.families.touch_in_order.evaluator import Evaluation

from .common import (failed_picks, initial_occupied_cells, place_attempts,
                     shape_metrics)


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class BoxModulesEvaluator:
    """Scalar-native scoring for combinatorial shape arrangement.

    The scalar is the fraction of the episode's OWN work that got done
    -- cells the goal needs filled that started empty, plus cells the goal
    needs empty that started occupied -- net of what the rollout broke or
    dumped off-target, clipped to [0, 1] and linear in the moves it
    completed (see common.shape_metrics). The binary
    criterion is unchanged: every target cell occupied, no off-target cell
    occupied, and nothing left held. Box identity never matters -- only
    which grid cells end up occupied.

    The starting occupancy comes from the EPISODE: the test scene the
    task was handed, or an explicit ``initial_occupancy`` when the
    rollout ran on another scene (the demo instance, in script
    verification). Never a module constant."""

    @report_score_progress
    def score(
        self,
        trajectory: Trajectory,
        final_state_or_task: dict[str, Any] | Task,
        task: Task | dict[str, Any] | None = None,
        *,
        initial_occupancy: Iterable[str] | None = None,
    ) -> Evaluation:
        if task is None:
            raise TypeError("box_modules evaluation requires the final state")
        if not isinstance(final_state_or_task, dict):
            raise TypeError("box_modules final_state must be a dictionary")
        final_state = final_state_or_task
        mission = _mission(task)
        if str(mission.get("mission_type")) != "d7_shape":
            raise ValueError(f"unknown box_modules family: {mission.get('mission_type')!r}")
        initial_cells = (
            sorted(str(cell) for cell in initial_occupancy)
            if initial_occupancy is not None
            else initial_occupied_cells(task)
        )
        metrics = shape_metrics(final_state, mission["occupied_cells"], initial_cells)
        attempts = place_attempts(trajectory)
        extra_places = max(len(attempts) - len(mission["occupied_cells"]), 0)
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
            # lead with the episode's OWN work (what the score measures);
            # occupied_target also counts boxes that started in place, so it
            # is reported only as a secondary, explicitly labelled count
            pre_placed = metrics["expected"] - metrics["must_fill"]
            notes = (
                f"work done={metrics['done']}/{metrics['work']} "
                f"(fill {metrics['must_fill']}, clear {metrics['must_clear']}), "
                f"broken={metrics['broken']}, new_off_target={metrics['extra_new']}, "
                f"held={metrics['held_at_end']}; "
                f"final target cells occupied={metrics['occupied_target']}/{metrics['expected']} "
                f"incl. {pre_placed} pre-placed, extra_occupied={metrics['extra_occupied']}"
            )
        return Evaluation(
            success=bool(success),
            score=score,
            factor_metrics={
                "shape_credit": float(metrics["score"]),
                # the work the score is based on (see common.shape_metrics)
                "work": float(metrics["work"]),
                "work_done": float(metrics["done"]),
                "must_fill": float(metrics["must_fill"]),
                "must_clear": float(metrics["must_clear"]),
                "broken": float(metrics["broken"]),
                "extra_new": float(metrics["extra_new"]),
                # counts every occupied target cell, INCLUDING boxes that
                # started in place and never moved: not a progress measure
                "occupied_target": float(metrics["occupied_target"]),
                "expected": float(metrics["expected"]),
                "extra_occupied": float(metrics["extra_occupied"]),
                "extra_places": float(extra_places),
                "failed_picks": float(len(pick_failures)),
                "held_at_end": float(metrics["held_at_end"]),
            },
            violations={
                "missing_cells": int(metrics["expected"] - metrics["occupied_target"]),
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
    return BoxModulesEvaluator().score(trajectory, final_state, task)


__all__ = ["Evaluation", "BoxModulesEvaluator", "evaluate"]

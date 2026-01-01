from __future__ import annotations

from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import Trajectory
from vifbench.core.progress import report_score_progress
from vifbench.families.touch_in_order.evaluator import Evaluation

from .common import TOL_DEG, head_metrics, pose_metrics


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


def _nudges(trajectory: Trajectory) -> int:
    return len(
        [event for event in trajectory.events if event.get("kind") == "nudge"]
    )


class DeskLampEvaluator:
    """Scalar-native scoring for articulated pose adjustment.

    d7_head (the only family): the criterion is the LAMP HEAD -- its height and the single
    angle between its beam axis and the goal axis. Two components,
    normalized by TAU = (30 mm, 15 deg); the scalar is a flat-topped
    Gaussian exp(-mean(max(0, u - d0)**2)/2) that pays full credit
    inside the error the instruction's own quantisation injects, and
    success is u <= 1 on both. Azimuth and elevation only STATE the
    goal; scoring never splits them, so a near-vertical beam is not
    degenerate. The joint-space numbers survive as diagnostics.

    Which contacts produced the pose never matters -- only the final
    joint vector."""

    @report_score_progress
    def score(
        self,
        trajectory: Trajectory,
        final_state_or_task: dict[str, Any] | Task,
        task: Task | dict[str, Any] | None = None,
    ) -> Evaluation:
        if task is None:
            raise TypeError("desk_lamp evaluation requires the final state")
        if not isinstance(final_state_or_task, dict):
            raise TypeError("desk_lamp final_state must be a dictionary")
        final_state = final_state_or_task
        mission = _mission(task)
        mission_type = str(mission.get("mission_type"))
        if mission_type == "d7_head":
            return self._score_head(trajectory, final_state, mission)
        raise ValueError(f"unknown desk_lamp family: {mission.get('mission_type')!r}")

    # ------------------------------------------------------- d7_head

    def _score_head(
        self,
        trajectory: Trajectory,
        final_state: dict[str, Any],
        mission: dict[str, Any],
    ) -> Evaluation:
        # the difficulty row rides on the mission (the scene carries it at generation
        # time, the task carries it from then on), so an easy-row task
        # is scored on the easy row's own grid / tau / d0
        head = head_metrics(final_state, mission["goal_head"], mission.get("profile"))
        # joint-space diagnostics against the recorded end pose the goal
        # was quantised from: per-joint errors stay informative and cost
        # nothing, but they are NOT the criterion any more
        pose = pose_metrics(final_state, mission["goal_deg"])
        nudges = _nudges(trajectory)
        success = bool(head["success"])
        notes = ""
        if not success:
            failing = []
            if not head["within_tol_height"]:
                failing.append(f"height off by {head['height_err_mm']:.1f} mm")
            if not head["within_tol_beam"]:
                failing.append(f"beam off by {head['beam_err_deg']:.1f} deg")
            notes = (
                f"within_tol={head['within_tol']}/{head['expected']}, "
                + ", ".join(failing)
            )
        return Evaluation(
            success=success,
            score=float(head["score"]),
            factor_metrics={
                "score": float(head["score"]),
                "height_err_mm": float(head["height_err_mm"]),
                "beam_err_deg": float(head["beam_err_deg"]),
                "within_tol_height": float(head["within_tol_height"]),
                "within_tol_beam": float(head["within_tol_beam"]),
                "within_tol": float(head["within_tol"]),
                "expected": float(head["expected"]),
                "u_height": float(head["u_height"]),
                "u_beam": float(head["u_beam"]),
                "height_mm": float(head["height_mm"]),
                "azimuth_deg": float(head["azimuth_deg"]),
                "elevation_deg": float(head["elevation_deg"]),
                "nudges": float(nudges),
                # joint-space diagnostics (not the criterion)
                "pose_credit": float(pose["score"]),
                "pose_within_tol": float(pose["within_tol"]),
                "pose_expected": float(pose["expected"]),
                "pose_max_error_deg": float(pose["max_error_deg"]),
                "pose_tol_deg": float(TOL_DEG),
            },
            violations={
                "components_out_of_tol": int(head["expected"] - head["within_tol"]),
                "height_err_mm": int(round(head["height_err_mm"])),
                "beam_err_deg": int(round(head["beam_err_deg"])),
            },
            notes=notes,
        )


def evaluate(
    trajectory: Trajectory,
    final_state: dict[str, Any],
    task: Task | dict[str, Any],
) -> Evaluation:
    return DeskLampEvaluator().score(trajectory, final_state, task)


__all__ = ["DeskLampEvaluator", "Evaluation", "evaluate"]

from __future__ import annotations

import math
from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import Trajectory
from vifbench.core.progress import report_score_progress
from vifbench.families.touch_in_order.evaluator import Evaluation

import json
import os

from . import common as _common
from .common import failed_picks, place_attempts, placement_metrics

# Judge v2 (default since 2026-10-03): per-cutout
# position tolerance 20 mm, in-plane rotation tolerance YAW_TOLERANCE_DEG
# (modulo the motif's rotational symmetry), and no "extra place attempts"
# veto -- like box/bookcase, success is judged from the final state only.
# (The legacy v1 judge -- 12 mm, no yaw, extra-place veto, VIF_PAPER_JUDGE=v1
# -- was removed 2026-10-05; tables scored with it are not comparable.)
# VIF_PAPER_SIDECAR=<path> -> append per-piece diagnostics (<path>.<pid>).
JUDGE_V2_TOL_M = 0.020
YAW_TOLERANCE_DEG = 15.0
# rotational symmetry order of each motif (patterns.MOTIFS folds)
YAW_SYMMETRY = {"doily6": 6, "doily12": 12, "fish": 1, "fu": 1}


def yaw_error_deg(part_id: str, yaw_deg: float) -> float:
    period = 360.0 / YAW_SYMMETRY.get(str(part_id), 1)
    e = math.fmod(abs(float(yaw_deg)), period)
    return min(e, period - e)


def yaw_metrics(final_state: dict[str, Any], placements: dict[str, Any]) -> dict[str, Any]:
    parts = {str(p["id"]): p for p in final_state.get("parts", [])}
    errs = {}
    for pid in placements:
        part = parts.get(str(pid))
        if part is None or part.get("held"):
            errs[pid] = float("inf")
            continue
        errs[pid] = yaw_error_deg(pid, float(part.get("pose", {}).get("yaw", 0.0)))
    within = sum(1 for v in errs.values() if v <= YAW_TOLERANCE_DEG)
    finite = [v for v in errs.values() if math.isfinite(v)]
    return {"errors": errs, "within": within, "max": max(finite) if finite else float("inf")}


def _sidecar(trajectory, final_state, mission, metrics, attempts, pick_failures) -> None:
    path = os.environ.get("VIF_PAPER_SIDECAR", "").strip()
    if not path:
        return
    parts = {str(p["id"]): p for p in final_state.get("parts", [])}
    targets = {k: [float(a) for a in v] for k, v in mission["placements"].items()}
    kinds = {}
    for ev in trajectory.events:
        kinds[ev.get("kind")] = kinds.get(ev.get("kind"), 0) + 1
    rec = {
        "targets": targets,
        "final": {k: {"xy": [float(a) for a in p["pose"]["xy"]], "yaw": float(p["pose"].get("yaw", 0.0)), "held": bool(p.get("held"))} for k, p in parts.items()},
        "errors": {k: (float(v) if math.isfinite(v) else None) for k, v in metrics["errors"].items()},
        "mean_error": (float(metrics["mean_error"]) if math.isfinite(metrics["mean_error"]) else None),
        "events": [{k: v for k, v in ev.items() if k in ("kind", "obj_id", "success", "stuck", "reason", "t")} for ev in trajectory.events],
        "event_kinds": kinds,
        "n_place_attempts": len(attempts),
        "n_failed_picks": len(pick_failures),
    }
    with open(f"{path}.{os.getpid()}", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class PaperCutEvaluator:
    """Scalar-native scoring for continuous 2-D placement.

    The scalar is the mean per-cutout position credit (1 inside
    JUDGE_V2_TOL_M, linear falloff over CREDIT_FALLOFF_M beyond it); the
    binary criterion (judge v2) is every cutout within JUDGE_V2_TOL_M and
    within YAW_TOLERANCE_DEG of its yaw modulo the motif symmetry, with
    nothing left on the tool.  Extra place attempts are reported but do
    not veto success.  Environment place-event 'success' means slotted and
    is deliberately ignored: free placement is scored from final poses."""

    @report_score_progress
    def score(
        self,
        trajectory: Trajectory,
        final_state_or_task: dict[str, Any] | Task,
        task: Task | dict[str, Any] | None = None,
    ) -> Evaluation:
        if task is None:
            raise TypeError("paper_cut evaluation requires the final state")
        if not isinstance(final_state_or_task, dict):
            raise TypeError("paper_cut final_state must be a dictionary")
        final_state = final_state_or_task
        mission = _mission(task)
        if str(mission.get("mission_type")) != "d3_placement":
            raise ValueError(f"unknown paper_cut family: {mission.get('mission_type')!r}")
        _old = _common.POSITION_TOLERANCE_M
        _common.POSITION_TOLERANCE_M = JUDGE_V2_TOL_M
        try:
            metrics = placement_metrics(final_state, mission["placements"])
        finally:
            _common.POSITION_TOLERANCE_M = _old
        yaw = yaw_metrics(final_state, mission["placements"])
        attempts = place_attempts(trajectory)
        # the episode's own cutout count, from the goal it is scored
        # against -- four on hard, two on easy; no module constant
        extra_places = max(len(attempts) - len(mission["placements"]), 0)
        pick_failures = failed_picks(trajectory)
        _sidecar(trajectory, final_state, mission, metrics, attempts, pick_failures)
        moving_at_end = sum(bool(part.get("moving", False))
                            for part in final_state.get("parts", [])
                            if str(part.get("id")) in mission["placements"])
        score = float(metrics["score"])
        if metrics["held_at_end"] > 0 or moving_at_end > 0:
            score = 0.0
        score = min(max(score, 0.0), 1.0)
        success = (
            metrics["within_tolerance"] == metrics["expected"]
            and metrics["held_at_end"] == 0
            and moving_at_end == 0
            and yaw["within"] == len(mission["placements"])
        )
        mean_error = metrics["mean_error"]
        max_error = metrics["max_error"]
        notes = ""
        if not success:
            notes = (
                f"within={metrics['within_tolerance']}/{metrics['expected']}, "
                f"mean_error={mean_error if math.isfinite(mean_error) else 'inf'}, "
                f"extra_places={extra_places}, held={metrics['held_at_end']}, moving={moving_at_end}"
            )
        misplaced = metrics["expected"] - metrics["within_tolerance"]
        return Evaluation(
            success=bool(success),
            score=score,
            factor_metrics={
                "placement_credit": float(metrics["score"]),
                "within_tolerance": float(metrics["within_tolerance"]),
                "expected": float(metrics["expected"]),
                "mean_position_error_m": (
                    float(mean_error) if math.isfinite(mean_error) else float("inf")
                ),
                "max_position_error_m": (
                    float(max_error) if math.isfinite(max_error) else float("inf")
                ),
                "extra_places": float(extra_places),
                "failed_picks": float(len(pick_failures)),
                "held_at_end": float(metrics["held_at_end"]),
                "moving_at_end": float(moving_at_end),
                "yaw_within_tolerance": float(yaw["within"]),
                "max_yaw_error_deg": float(yaw["max"]) if math.isfinite(yaw["max"]) else float("inf"),
            },
            violations={
                "misplaced": int(misplaced),
                "extra_places": int(extra_places),
                "failed_picks": int(len(pick_failures)),
                "held_at_end": int(metrics["held_at_end"]),
                "moving_at_end": int(moving_at_end),
            },
            notes=notes,
        )


def evaluate(
    trajectory: Trajectory,
    final_state: dict[str, Any],
    task: Task | dict[str, Any],
) -> Evaluation:
    return PaperCutEvaluator().score(trajectory, final_state, task)


__all__ = ["Evaluation", "PaperCutEvaluator", "evaluate"]

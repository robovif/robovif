"""Result-state evaluation over simulator snapshots, including a 0.5 s rest window.

No pick/place event or claimed occupancy is trusted.
"""

from vifbench.core.progress import report_progress
from dataclasses import dataclass, field
import itertools
import math
import numpy as np
from vifbench.core.test_case import Task
from .geometry import object_bounds, inside_circle

LINEAR_SPEED = 0.005
ANGULAR_SPEED = 0.05
REST_SECONDS = 0.5


@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict = field(default_factory=dict)
    violations: dict = field(default_factory=dict)
    notes: str = ""
    progress: float | None = None

    @property
    def metrics(self):
        return self.factor_metrics


def geometry_success(state, scene, mission):
    kind = mission["mission_type"]
    assignment = mission["assignment"]
    objects = state.get("objects", [])
    if len(objects) != len(assignment) or {o.get("id") for o in objects} != set(
        assignment
    ):
        return False
    fixtures = {f["id"]: f for f in scene.table["fixtures"]}
    if kind == "desk_zones" and not np.allclose(
        state.get("fixture_origin", [float("inf")] * 2),
        scene.table["fixture_origin"],
        atol=1e-6,
        rtol=0,
    ):
        return False
    if kind == "desk_zones" and not np.allclose(
        state.get("fixture_rotation", np.diag([-1.0, -1.0, 1.0]).tolist()),
        np.diag([-1.0, -1.0, 1.0]),
        atol=1e-6,
        rtol=0,
    ):
        return False
    bounds = []
    for ob in objects:
        try:
            lo, hi = object_bounds(ob, kind)
            if not np.isfinite(np.r_[lo, hi]).all():
                return False
            # Malformed rotations must not shrink or erase the object envelope.
            R = np.asarray(ob["rotation"]).reshape(3, 3)
            if (
                not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
                or np.linalg.det(R) < 0.999
            ):
                return False
        except (KeyError, ValueError, TypeError):
            return False
        f = fixtures[assignment[ob["id"]]]
        if kind == "desk_zones":
            local_lo, local_hi = object_bounds(
                ob, kind, [*f["origin"], 0], np.diag([-1.0, -1.0, 1.0])
            )
            a, b, c, d = f["rect"]
            if (
                min(local_lo[0] - a, b - local_hi[0], local_lo[1] - c, d - local_hi[1])
                < -1e-9
            ):
                return False
        else:
            # Circular usable interiors; rectangles use their actual inner edge.
            if f["id"] in ("shallow_bowl", "ceramic_plate", "cork_coaster"):
                if not inside_circle(ob, kind, f["xy"], f["usable_radius"]):
                    return False
            else:
                r = f["usable_radius"]
                a, b, c, d = f.get("usable_rect", [-r, r, -r, r])
                # Analytic bounds of every visual and collision primitive,
                # projected onto the table. No centre-only or handle credit.
                if min(lo[0] - f["xy"][0] - a,
                       f["xy"][0] + b - hi[0],
                       lo[1] - f["xy"][1] - c,
                       f["xy"][1] + d - hi[1]) < -1e-9:
                    return False
        if abs(lo[2] - f["support_z"]) > 0.002:
            return False
        bounds.append((lo, hi))
    if kind == "desk_zones":
        booklo = np.r_[
            np.array(scene.table["fixture_origin"]) + [-0.064, -0.059], 0.003
        ]
        bookhi = np.r_[np.array(scene.table["fixture_origin"]) + [0.064, 0.035], 0.0145]
        for (lo, hi), (lo2, hi2) in itertools.combinations(
            [*bounds, (booklo, bookhi)], 2
        ):
            if np.all(np.minimum(hi, hi2) - np.maximum(lo, lo2) > -1e-9):
                return False
    return True


def released_and_still(state):
    # Holding nothing, whatever the finger opening. The env's
    # gripper_released flag only times the oracle's motions.
    if (
        state.get("finger_object_contact") is not False
        or state.get("robot_object_contact") is not False
    ):
        return False
    try:
        values = [(o["linear_speed"], o["angular_speed"]) for o in state["objects"]]
        return all(
            math.isfinite(v) and 0 <= v <= cap
            for pair in values
            for v, cap in zip(pair, (LINEAR_SPEED, ANGULAR_SPEED))
        )
    except (KeyError, TypeError):
        return False


class OrganizeEvaluator:
    @report_progress("organize")
    def score(self, trajectory, final_state, task):
        if not isinstance(task, Task) or task.test_scene is None:
            raise TypeError("organize evaluator requires a Task with its scene")
        states = (
            trajectory
            if isinstance(trajectory, list)
            else trajectory.tool_extra.get("simulator_states", [])
        )
        # State samples include their simulator timestamps; missing history fails closed.
        if not states or states[-1] != final_state:
            return Evaluation(False, 0.0, notes="missing terminal simulator history")
        end = states[-1].get("time", float("nan"))
        window = []
        for state in reversed(states):
            window.append(state)
            if end - state.get("time", end) >= REST_SECONDS - 1e-9:
                break
        times = [s.get("time", float("nan")) for s in reversed(window)]
        duration = times[-1] - times[0]
        continuous = all(math.isfinite(t) for t in times) and all(
            0 < b - a <= 0.050001 for a, b in zip(times, times[1:])
        )
        ok = (
            continuous
            and duration >= REST_SECONDS - 1e-9
            and all(
                released_and_still(s)
                and geometry_success(s, task.test_scene, task.mission)
                for s in window
            )
        )
        return Evaluation(
            bool(ok),
            float(bool(ok)),
            {"settled_seconds": float(duration) if math.isfinite(duration) else 0.0},
        )


def evaluate(trajectory, final_state, task):
    return OrganizeEvaluator().score(trajectory, final_state, task)

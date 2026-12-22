from __future__ import annotations

from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.contact_mode import strict_contact
from vifbench.envs.tabletop import Trajectory

from .common import LampSpecEnv, script_for_pose


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


def _is_physical_plant(env: Any) -> bool:
    """The robot execution backend routes every control frame through _apply_osc_action
    (the pi0.5 data-contract choke point); the abstract LampSpecEnv has no
    such hook. Duck-typed so this module does not import vifbench.envs.

    The runner hands policies (the oracle included) a write-budgeted proxy,
    runner._PolicyEnv, that forwards only step/state/hold/trajectory, so
    the hook is invisible through it and the physical plant used to be
    mistaken for the spec plant: the oracle then scripted goal_deg on the
    physical plant and missed the goal (measured 2026-09-23 on v4 bank seeds
    10002-10004: diagonal 0.22 easy / 0.67 hard instead of 1.0, and the
    robot completability prescreen excluded 3/3 easy test cases). The proxy is
    unwrapped here; the oracle is the cheating reference, so reading the
    wrapped env is within its contract."""
    inner = getattr(env, "_PolicyEnv__env", None)
    if inner is not None:
        env = inner
    return hasattr(env, "_apply_osc_action")


def _correct_head(env: Any, mission: dict[str, Any], *, profile: str) -> None:
    """Bounded task-pose repair using actual state and native contact pushes.

    The archive is a reachability proposal, not an exact actuator model.
    Optimize lamp articulation here, rather than changing the sampled goal
    when a replay misses it. This does not plan the executing ball's motion.
    """
    import numpy as np
    from scipy.optimize import least_squares
    from .common import (STAGE_ORDER, axis_from_azimuth_elevation, head_metrics,
                         locked_joints, ranges_for, world_head_pose)

    goal = mission["goal_head"]
    current = np.asarray(env.state()["joints_deg"], float)
    free = [j for j in (2, 0, 3, 4) if j not in locked_joints(profile)]
    bounds = ranges_for(profile)
    lower = np.asarray([bounds[j][0] for j in free])
    upper = np.asarray([bounds[j][1] for j in free])
    axis = np.asarray(axis_from_azimuth_elevation(goal["azimuth_deg"], goal["elevation_deg"]))
    transform = env.state().get("base_transform")

    def errors(values):
        pose = current.copy()
        pose[free] = values
        height, beam = world_head_pose(pose, transform)
        return np.r_[(height - goal["height_mm"]) / 30.0,
                     (np.asarray(beam) - axis) / np.radians(15.0),
                     .01 * (values - current[free]) / 60.0]

    target = least_squares(errors, np.clip(current[free], lower, upper),
                           bounds=(lower, upper), max_nfev=80).x
    by_joint = dict(zip(free, target))
    for joint in STAGE_ORDER:
        if joint not in by_joint:
            continue
        measured = float(env.state()["joints_deg"][joint])
        wanted = float(by_joint[joint])
        if abs(wanted - measured) < 1e-5:
            continue
        # The native contact stage intentionally skips changes below4degrees.
        # A small requested repair still needs a real push to make progress.
        if abs(wanted - measured) < 4.2:
            wanted = measured + float(np.sign(wanted - measured)) * 4.2
            wanted = float(np.clip(wanted, *bounds[joint]))
        env.step({"nudge": [joint, wanted]})
        if head_metrics(env.state(), goal, profile)["success"]:
            return


class DeskLampOracle:
    """Execute the deterministic staged-nudge reference trajectory:
    one stage per moving joint, in the validated manipulation order.

    On the LEGACY physical plant (DeskLampBallEnv) it scripts the COMMANDED joint
    vector the goal bank recorded, because the goal is whatever head pose that command
    actually produced there -- replaying it verbatim lands on the goal by
    construction rather than by the oracle's tracking accuracy. On the
    abstract spec plant (LampSpecEnv), which SETS angles exactly, the same
    command lands on the command, not on the pose the physical plant
    reached from it, so there the reference scripts the recorded end state
    (``goal_deg``) instead. Measured 2026-09-22: with commanded_deg on the
    spec plant the gate's diagonal was 1/3 and 0/3 on the first two bank
    seeds of both rows, on the old and the new plant alike.

    The strict solver plant targets the recorded achieved pose instead. Its
    calibrated contact response can now follow historical commands that the
    legacy plant could not reach, so those commands are no longer a valid
    substitute for the mission's actual goal."""

    @strict_contact
    def run(
        self,
        env: LampSpecEnv | Any,
        task: Task | dict[str, Any],
    ) -> Trajectory:
        mission = _mission(task)
        mission_type = str(mission.get("mission_type"))
        if mission_type == "d7_head":
            physical = _is_physical_plant(env)
            backend = getattr(env, "_PolicyEnv__env", env)
            legacy_calibration = physical and not bool(getattr(backend,"motion_solver",False))
            # The historical command can differ sharply from the recorded
            # achieved pose. The calibrated legacy plant needs that command;
            # the strict solver plant must pursue the actual stated goal.
            target = mission["commanded_deg"] if legacy_calibration else mission["goal_deg"]
        else:
            raise ValueError(f"unknown desk_lamp family: {mission.get('mission_type')!r}")
        script = script_for_pose(
            {"table": {"lamp": {"init_deg": env.state()["joints_deg"],
                                "scheme": env.state()["scheme"]}}},
            target,
        )
        if physical and not legacy_calibration:
            # Set proximal hinges before folding, and head hinges afterwards:
            # a folded elbow can occlude the shoulder, while a tilted head
            # can occlude the elbow. This is planning, never public dynamics.
            stage_order = {joint: rank for rank,joint in enumerate((0,1,2,3,4))}
            middle = len(script)//2
            passes = (script[:middle],script[middle:])
            if len(script)%2 or [row["nudge"] for row in passes[0]] != [row["nudge"] for row in passes[1]]:
                raise ValueError("strict desk_lamp expects the native two-pass nudge script")
            script = [row for repair_pass in passes for row in sorted(
                repair_pass,key=lambda row:stage_order[int(row["nudge"][0])])]
        for row in script:
            if physical and not legacy_calibration:
                # The video is a how-to. Once the head satisfies the
                # mission, clear the ball instead of making redundant pushes.
                from .common import head_metrics
                if head_metrics(env.state(), mission["goal_head"], backend.profile)["success"]:
                    break
            if "nudge" in row:
                env.step({"nudge": list(row["nudge"])})
            else:
                raise ValueError(f"unsupported desk_lamp script row: {row!r}")
        if _is_physical_plant(env):
            # The pointer must leave the head visible in the goal image.
            # Reach witnesses were measured before this clear-space retreat;
            # the final evaluator interval is the only stationary wait.
            from . import render
            native = getattr(env, "_PolicyEnv__env", env)
            rig = native._require_reset()
            from .common import head_metrics
            for attempt in range(3):
                previous_step = getattr(rig, "_oracle_public_step", None)
                rig._oracle_public_step = env.step
                try:
                    render.execute_key_poses(rig, render.rest_key_poses(rig))
                finally:
                    if previous_step is None:
                        del rig._oracle_public_step
                    else:
                        rig._oracle_public_step = previous_step
                goal = mission.get("goal_head")
                if goal is None or head_metrics(native.state(), goal, native.profile)["success"]:
                    break
                if attempt < 2:
                    _correct_head(env, mission, profile=native.profile)
            for _ in range(round(0.5 * render.FPS)):
                env.step({"osc": [0.0] * 7})
        return env.trajectory


def oracle_rollout(
    env: LampSpecEnv | Any,
    task: Task | dict[str, Any],
) -> Trajectory:
    return DeskLampOracle().run(env, task)


__all__ = ["DeskLampOracle", "oracle_rollout"]

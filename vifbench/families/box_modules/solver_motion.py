"""Shared mink/configuration timing on legacy kinematic furniture rigs.

This adapter does not create actuators, collision geometry, physical grasps or
public-action replay guarantees. It replaces authored Cartesian/P transits
with scratch IK keys and one TOPP-RA joint trajectory between task stops.
"""
from __future__ import annotations

from dataclasses import replace
import copy
import inspect
import math
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np


def _adapter(rig):
    ranges = np.asarray([rig.m.jnt_range[j] for j in rig.jids], dtype=float)
    return SimpleNamespace(
        _arm_kinematics=lambda: (rig.m, rig.d, np.asarray(rig.qadr),
                                np.asarray(rig.dadr), ranges, rig.sid),
        _backend=SimpleNamespace(sim=SimpleNamespace(data=rig.d), robots=()),
        _motion_ready_arm_q=np.asarray(rig.NEUTRAL).copy(),
    )



def _legacy_seed(rig, seed, position, rotation, zdes=None):
    """Reuse the qualified native inverse on owned scratch data, never live."""
    import mujoco
    shadow = copy.copy(rig)
    shadow.d = mujoco.MjData(rig.m)
    shadow.d.qpos[:] = rig.d.qpos
    shadow.d.mocap_pos[:] = rig.d.mocap_pos
    shadow.d.mocap_quat[:] = rig.d.mocap_quat
    shadow.d.qpos[rig.qadr] = seed
    shadow._q_last = np.asarray(seed).copy()
    shadow._dq_prev = np.zeros(7)
    mujoco.mj_forward(rig.m, shadow.d)
    keywords = {"ns_gain": .03}
    if zdes is None and rotation is not None and getattr(rig, "_motion_native_z_only", False):
        zdes = np.asarray(rotation)[:, 2]
    if zdes is not None:
        keywords["zdes"] = np.asarray(zdes)
    elif rotation is not None:
        full_rotation = "Rdes" in inspect.signature(rig.ik_step).parameters
        keywords["Rdes" if full_rotation else "zdes"] = rotation if full_rotation else np.asarray(rotation)[:, 2]
    normal = None if rotation is None else np.asarray(rotation)[:, 2]
    if zdes is not None:
        normal = np.asarray(zdes, dtype=float)
    if normal is not None:
        normal = normal / np.linalg.norm(normal)
    for _ in range(180):
        shadow.ik_step(position, **keywords)
        shadow._track_step()
        actual_normal = shadow.d.site_xmat[rig.sid].reshape(3, 3)[:, 2]
        normal_error = 0. if normal is None else float(np.arccos(np.clip(actual_normal @ normal, -1., 1.)))
        if np.linalg.norm(shadow.ee() - position) < .0005 and normal_error < .01:
            break
    return np.asarray(shadow.d.qpos)[rig.qadr].copy()

def _parameter(trajectory, time):
    native = min(time, trajectory.duration) * trajectory.native_duration / trajectory.duration
    timed = trajectory.timed
    index = min(len(timed._ts) - 2, max(0, int(np.searchsorted(timed._ts, native, side="right") - 1)))
    elapsed = native - timed._ts[index]
    return float(timed._ss[index] + timed._velocities[index] * elapsed + .5 * timed._us[index] * elapsed**2)


def execute_joint_keyposes(rig: Any, keys: Sequence[Any], *, rotation=None,
                           on_sample: Callable[[int, float], None] | None = None,
                           speed_limit=.42, native_inverse=False, zdes=None,
                           native_normal_tolerance=.015,
                           allow_fixed_rest=False) -> list[dict[str, Any]]:
    """Execute shared-solver configurations; callback receives key index/fraction.

    Keys expose position, optional rotation and stop. A key with stop=True
    terminates a trajectory. Other keys pass through one continuous spline.
    The final supplied key also terminates this call. Callbacks run after
    the arm forward pass and before snap, for the existing mocap carry model.
    Native_inverse=True explicitly reuses the rig's scratch DLS inverse at
    1 mm acceptance and skips shared collision constraints, for legacy rigs
    whose deliberate contact geometry has not been qualified for mink. It
    retains exact joint-bound checks and shared TOPP-RA limits. Otherwise only
    available native geometry is checked; absent meshes are reported.
    """
    import mujoco
    from vifbench.motion import IKError, IKSolver, MotionSolver, PANDA_ACCELERATION, PANDA_VELOCITY
    from vifbench.motion.configuration import configuration_trajectory, collision_samples

    if not keys:
        return []
    if not math.isfinite(float(speed_limit)) or speed_limit <= 0:
        raise ValueError("speed limit must be finite and positive")
    if any(not math.isfinite(float(getattr(key, "speed", speed_limit))) or
           float(getattr(key, "speed", speed_limit)) <= 0 for key in keys):
        raise ValueError("key speed must be finite and positive")
    if zdes is not None and not native_inverse:
        raise ValueError("zdes-only inverse is available only in explicit native_inverse mode")
    ik = IKSolver(_adapter(rig))
    scratch = mujoco.MjData(rig.m)
    scratch.qpos[:] = rig.d.qpos
    scratch.mocap_pos[:] = rig.d.mocap_pos
    scratch.mocap_quat[:] = rig.d.mocap_quat
    diagnostics = []
    start_index = 0
    while start_index < len(keys):
        end_index = next((i for i in range(start_index, len(keys)) if keys[i].stop), len(keys) - 1)
        current = np.asarray(rig.d.qpos)[rig.qadr].copy()
        configurations = [current]
        source_indices = []
        for index in range(start_index, end_index + 1):
            key = keys[index]
            target_rotation = getattr(key, "rotation", None)
            if target_rotation is None:
                target_rotation = rotation
            target_position = np.asarray(key.position)
            fixed = getattr(key, "configuration", None)
            if fixed is not None:
                if not allow_fixed_rest or not key.stop or getattr(key, "event", None) != "rest" or index != len(keys) - 1:
                    raise ValueError("fixed configurations are allowed only for an explicit final rest stop")
                if getattr(getattr(rig, "_env", None), "_held", None) is not None or getattr(rig, "carry_clamp", None) is not None:
                    raise ValueError("fixed rest configurations require an empty tool")
                fixed = np.asarray(fixed, dtype=float)
                if (fixed.shape != (7,) or not np.isfinite(fixed).all()
                        or np.any(fixed < ik.ranges[:, 0]) or np.any(fixed > ik.ranges[:, 1])):
                    raise ValueError("fixed rest configuration violates native joint bounds")
                if target_position.shape != (3,) or not np.isfinite(target_position).all():
                    raise ValueError("fixed rest FK position must be finite xyz")
                reached, reached_rotation = ik.forward(fixed)
                if np.linalg.norm(reached - target_position) > .001:
                    raise ValueError("fixed rest configuration does not match its declared FK position")
                if target_rotation is not None:
                    from scipy.spatial.transform import Rotation
                    target_rotation = np.asarray(target_rotation, dtype=float)
                    if (target_rotation.shape != (3, 3) or not np.isfinite(target_rotation).all()
                            or not np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-6)
                            or np.linalg.det(target_rotation) < .99):
                        raise ValueError("fixed rest FK rotation must be a finite rotation matrix")
                    if Rotation.from_matrix(target_rotation @ reached_rotation.T).magnitude() > .015:
                        raise ValueError("fixed rest configuration does not match its declared FK rotation")
                if np.linalg.norm(fixed - configurations[-1]) > 1e-8:
                    configurations.append(fixed.copy())
                    source_indices.append(index)
                continue
            start_position = ik.forward(configurations[-1])[0]
            line_nodes = max(1, int(math.ceil(np.linalg.norm(target_position - start_position) / .002))) if getattr(key, "approach", False) else 1
            for node in range(1, line_nodes + 1):
                position = start_position + (target_position - start_position) * node / line_nodes
                if native_inverse:
                    seed = _legacy_seed(rig, configurations[-1], position, target_rotation, zdes=zdes)
                    reached, reached_rotation = ik.forward(seed)
                    error = float(np.linalg.norm(reached - position))
                    target_normal = zdes if zdes is not None else (None if target_rotation is None else np.asarray(target_rotation)[:, 2])
                    normal_error = 0.
                    if target_normal is not None:
                        target_normal = np.asarray(target_normal, dtype=float).copy()
                        target_normal /= np.linalg.norm(target_normal)
                        normal_error = float(np.arccos(np.clip(reached_rotation[:, 2] @ target_normal, -1., 1.)))
                    if error > .001 or normal_error > native_normal_tolerance:
                        raise RuntimeError(f"native furniture key inverse missed: {error:.6f} m, normal {normal_error:.6f} rad")
                    solved = SimpleNamespace(q=seed)
                else:
                    try:
                        solved = ik.solve(position, target_rotation,
                                          seed=configurations[-1], collision=True,
                                          position_tolerance=.00015 if line_nodes > 1 else .001,
                                          rotation_tolerance=.015, iterations=240)
                    except IKError:
                        seed = _legacy_seed(rig, configurations[-1], position, target_rotation)
                        solved = ik.solve(position, target_rotation, seed=seed, collision=True,
                                          position_tolerance=.00015 if line_nodes > 1 else .001,
                                          rotation_tolerance=.015, iterations=240)
                if np.linalg.norm(solved.q - configurations[-1]) > 1e-8:
                    configurations.append(solved.q.copy())
                    source_indices.append(index)
        if len(configurations) == 1:
            start_index = end_index + 1
            continue
        coarse_configurations = configurations
        coarse_indices = source_indices
        for refinement in (1, 2, 4, 8, 16, 32, 64):
            configurations = [coarse_configurations[0]]
            source_indices = []
            for left, right, index in zip(coarse_configurations[:-1], coarse_configurations[1:], coarse_indices):
                for node in range(1, refinement + 1):
                    configurations.append(left + (right - left) * node / refinement)
                    source_indices.append(index)
            rate = inspect.signature(rig.ik_step).parameters["rate"].default
            velocity = np.minimum(PANDA_VELOCITY * .65, float(rate) / .05) * .98
            acceleration = np.minimum(PANDA_ACCELERATION * .45, float(rig.ACCEL) / .05**2) * .98
            from toppra.constraint import LinearConstraint
            lengths = np.linalg.norm(np.diff(configurations, axis=0), axis=1)
            knots = np.r_[0., np.cumsum(lengths)] / np.sum(lengths)

            class ToolSpeedLimit(LinearConstraint):
                def __init__(self):
                    super().__init__()
                    self.dof = 7

                def compute_constraint_params(self, path, gridpoints):
                    bounds = np.column_stack((np.zeros(len(gridpoints)), np.full(len(gridpoints), 1e12)))
                    for row, parameter in enumerate(gridpoints):
                        segment = min(len(source_indices) - 1, max(0, int(np.searchsorted(knots, parameter, side="right") - 1)))
                        cap = min(float(speed_limit), float(getattr(keys[source_indices[segment]], "speed", speed_limit)))
                        if not math.isfinite(cap) or cap <= 0:
                            raise ValueError("key speed must be finite and positive")
                        derivative = ik.tool_velocity(path(parameter), path(parameter, 1))
                        norm = float(np.linalg.norm(derivative))
                        if norm > 1e-10:
                            bounds[row, 1] = min(1e12, (cap / norm) ** 2)
                    return None, None, None, None, None, None, bounds

            trajectory = configuration_trajectory(configurations,
                velocity=velocity, acceleration=acceleration, dt=.05,
                extra_constraints=(ToolSpeedLimit(),))
            if MotionSolver._joint_limit_violation(trajectory.path, ik.ranges) is None:
                break
        else:
            raise RuntimeError("shared furniture spline exceeds native bounds after refinement")
        # The native rig removed Panda collision meshes. Shared IK can only
        # validate geometry actually present in this model; retain that scope.
        for q in collision_samples(trajectory, spacing=.025):
            if np.any(q < ik.ranges[:, 0]) or np.any(q > ik.ranges[:, 1]):
                raise RuntimeError("shared furniture spline crosses a native joint limit")
            if not native_inverse and not ik.clearance(q)[0]:
                raise RuntimeError("shared furniture spline violates available native geometry")
        # Joint limits alone do not bound tool speed. Inspect FK at 200Hz and
        # slow the complete timed trajectory, preserving all pass-through keys.
        previous = None
        maximum_speed = 0.
        maximum_speed_ratio = 1.
        for time in np.linspace(0., trajectory.duration, max(2, math.ceil(trajectory.duration / .005) + 1)):
            q = trajectory.configuration(float(time))
            scratch.qpos[rig.qadr] = q
            mujoco.mj_forward(rig.m, scratch)
            position = scratch.site_xpos[rig.sid].copy()
            if previous is not None:
                measured_speed = float(np.linalg.norm(position - previous[1]) / (time - previous[0]))
                maximum_speed = max(maximum_speed, measured_speed)
                parameter = min(1., max(0., _parameter(trajectory, float(time))))
                segment = min(len(source_indices) - 1, max(0, int(np.searchsorted(trajectory.knots, parameter, side="right") - 1)))
                cap = min(float(speed_limit), float(getattr(keys[source_indices[segment]], "speed", speed_limit)))
                if not math.isfinite(cap) or cap <= 0:
                    raise ValueError("key speed must be finite and positive")
                maximum_speed_ratio = max(maximum_speed_ratio, measured_speed / cap)
            previous = (time, position)
        if maximum_speed_ratio > 1.:
            duration = math.ceil(trajectory.duration * maximum_speed_ratio * 1.01 / .05) * .05
            trajectory = replace(trajectory, duration=duration)
        echo_dart = getattr(getattr(rig, "_env", None), "_echo_dart", None)
        samples = list(trajectory.samples()) if echo_dart is not None else trajectory.samples()
        previous_q = np.asarray(rig.d.qpos)[rig.qadr].copy()
        for sample_number, (time, q) in enumerate(samples, start=1):
            rig.d.qpos[rig.qadr] = q
            mujoco.mj_forward(rig.m, rig.d)
            parameter = min(1., max(0., _parameter(trajectory, time)))
            segment = min(len(source_indices) - 1, max(0, int(np.searchsorted(trajectory.knots, parameter, side="right") - 1)))
            source_index = source_indices[segment]
            first = segment
            last = segment
            while first and source_indices[first - 1] == source_index:
                first -= 1
            while last + 1 < len(source_indices) and source_indices[last + 1] == source_index:
                last += 1
            fraction = float(np.clip((parameter - trajectory.knots[first]) /
                                    (trajectory.knots[last + 1] - trajectory.knots[first]), 0., 1.))
            if on_sample is not None:
                on_sample(source_index, fraction)
            if echo_dart is not None:
                echo_dart.sample(rig, sample_number, len(samples), previous_q, q)
            previous_q = np.asarray(q, dtype=float).copy()
            rig.snap()
        diagnostics.append({"planner": "shared_native_dls_toppra_kinematic" if native_inverse else "shared_mink_toppra_kinematic", "key_start": start_index,
                            "key_end": end_index, "steps": int(round(trajectory.duration / .05)),
                            "fixed_rest_keys": [i for i in range(start_index, end_index + 1)
                                                if getattr(keys[i], "configuration", None) is not None],
                            "duration_s": trajectory.duration, "joint_chord_refinement": refinement,
                            "joint_velocity_limits_rad_s": velocity.tolist(),
                            "joint_acceleration_limits_rad_s2": acceleration.tolist(),
                            "arm_collision_geoms": len(ik.arm_geoms),
                            "collision_scope": "legacy geometry unqualified" if native_inverse else "available native geoms only",
                            "physical_execution": False})
        start_index = end_index + 1
    rig._motion_plan_diagnostics = getattr(rig, "_motion_plan_diagnostics", []) + diagnostics
    return diagnostics

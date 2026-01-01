"""Shared TOPP-RA timing for the existing kinematic paper arm.

This adapter supplies seven native joint configurations to the shared C2
configuration solver. DLS pose IK, public action tracking, suction and objects
remain the paper frontend's kinematic model; this is not MotionSolver's
actuated/contact-validated Panda backend.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable

import numpy as np

from vifbench.motion.configuration import configuration_trajectory


def _joint_bounds(trajectory, limits: np.ndarray) -> bool:
    """Check exact polynomial extrema, not only the control samples."""
    coefficients = trajectory.path.cspl.c
    for segment, width in enumerate(np.diff(trajectory.knots)):
        for axis in range(limits.shape[0]):
            polynomial = coefficients[:, segment, axis]
            points = [0.0, float(width)]
            for root in np.roots(np.polyder(polynomial)):
                if abs(float(np.imag(root))) <= 1e-10 and 0 < float(np.real(root)) < width:
                    points.append(float(np.real(root)))
            values = np.polyval(polynomial, points)
            if (float(np.min(values)) < limits[axis, 0] - 1e-9
                    or float(np.max(values)) > limits[axis, 1] + 1e-9):
                return False
    return True


def configuration_samples(
    curve: Callable[[float], np.ndarray], *, limits: np.ndarray,
    pose: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    rotation_angle: Callable[[np.ndarray, np.ndarray], float],
    residual_offsets: Callable,
    dt: float, joint_step: float, acceleration_step: float,
    tool_step: float, rotation_step: float | None, residual_step: float | None,
    speed: float = 1.0,
) -> tuple[list[np.ndarray], dict]:
    """Solve one event-to-event trajectory; interior keys never request stops.

    Sampled deviation from the old oriented geometric curve is limited to
    2 mrad per joint, independently of its path parameterization.
    TOPP-RA certifies joint velocity/acceleration. Extra native tool/residual
    limits can only stretch time; no legacy time-law fallback is permitted.
    Position limits are checked over every continuous spline segment. This
    does not certify physical collision avoidance in the mocap frontend.
    """
    if not math.isfinite(speed) or not 0 < speed <= 1:
        raise ValueError("paper motion speed must be in (0, 1]")
    for name, value in (("dt", dt), ("joint_step", joint_step),
                        ("acceleration_step", acceleration_step), ("tool_step", tool_step)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"paper native cap {name} must be finite and positive")
    for name, value in (("rotation_step", rotation_step), ("residual_step", residual_step)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"paper native cap {name} must be finite and positive when enabled")
    limits = np.asarray(limits, dtype=float)
    if (limits.shape != (7, 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] > limits[:, 1])):
        raise ValueError("paper joint limits must be finite ordered 7x2 bounds")

    def checked_pose(configuration):
        position, rotation = pose(configuration)
        position, rotation = np.asarray(position, dtype=float), np.asarray(rotation, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("paper raw FK position must be finite xyz")
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("paper raw FK rotation must be a finite 3x3 matrix")
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0.)
                or np.linalg.det(rotation) <= .99):
            raise ValueError("paper raw FK rotation must be in SO(3)")
        return position, rotation

    def checked_offsets(positions, rotations):
        offsets = residual_offsets(positions, rotations)
        if offsets is None:
            if residual_step is not None:
                raise ValueError("enabled paper residual bound requires finite rotation matrices")
            return None
        offsets = np.asarray(offsets, dtype=float)
        if offsets.shape != (len(positions), 3, 3) or not np.isfinite(offsets).all():
            raise ValueError("paper raw residual rotations must be finite 3x3 matrices per pose")
        if (not np.allclose(np.swapaxes(offsets, -1, -2) @ offsets, np.eye(3), atol=1e-6, rtol=0.)
                or np.any(np.linalg.det(offsets) <= .99)):
            raise ValueError("paper raw residual rotations must be in SO(3)")
        return offsets

    refinements = []
    for key_count in (17, 33, 65, 129, 257, 513):
        parameters = np.linspace(0.0, 1.0, key_count)
        keys = np.asarray([curve(float(parameter)) for parameter in parameters])
        if keys.shape != (key_count, 7) or not np.isfinite(keys).all():
            raise ValueError("paper geometric curve must produce seven finite joints")
        keep = np.r_[True, np.linalg.norm(np.diff(keys, axis=0), axis=1) > 1e-7]
        parameters, keys = parameters[keep], keys[keep]
        if (np.any(keys < limits[:, 0] - 1e-9)
                or np.any(keys > limits[:, 1] + 1e-9)):
            raise ValueError("paper joint key exceeds the native model range")
        if len(keys) < 2:
            return [keys[-1].copy()], {"solver": "shared_configuration_toppra", "degenerate": True,
                                      "duration_s": dt, "configuration_keys": len(keys)}
        from toppra.constraint import LinearConstraint

        class NativePathSpeedLimit(LinearConstraint):
            def __init__(self):
                super().__init__()
                self.dof = 7

            def compute_constraint_params(self, path, gridpoints):
                bounds = np.column_stack((np.zeros(len(gridpoints)), np.full(len(gridpoints), 1e12)))
                for row, parameter in enumerate(gridpoints):
                    left, right = max(0., float(parameter) - 1e-5), min(1., float(parameter) + 1e-5)
                    left_position, left_rotation = checked_pose(np.asarray(path(left)))
                    right_position, right_rotation = checked_pose(np.asarray(path(right)))
                    span = right - left
                    rates = [(float(np.linalg.norm(right_position - left_position)) / span,
                              tool_step * speed / dt)]
                    if rotation_step is not None:
                        rates.append((rotation_angle(left_rotation, right_rotation) / span,
                                      rotation_step * speed / dt))
                    if residual_step is not None:
                        offsets = checked_offsets(np.asarray([left_position, right_position]),
                                                   [left_rotation, right_rotation])
                        if offsets is not None:
                            rates.append((rotation_angle(offsets[0], offsets[1]) / span,
                                          residual_step * speed / dt))
                    for derivative, cap in rates:
                        if not math.isfinite(derivative) or derivative < 0.:
                            raise ValueError("nonfinite native FK path derivative")
                        if derivative > 1e-10:
                            bounds[row, 1] = min(bounds[row, 1], (0.98 * cap / derivative) ** 2)
                self.summary = {
                    "gridpoints": len(gridpoints), "lower_bound": 0.0,
                    "minimum_upper_path_speed_squared": float(bounds[:, 1].min()),
                    "maximum_upper_path_speed_squared": float(bounds[:, 1].max()),
                    "bounds_sha256": hashlib.sha256(np.ascontiguousarray(bounds).tobytes()).hexdigest(),
                    "tool_speed_limit_m_s": tool_step * speed / dt,
                    "rotation_speed_limit_rad_s": None if rotation_step is None else rotation_step * speed / dt,
                    "residual_speed_limit_rad_s": None if residual_step is None else residual_step * speed / dt,
                }
                return None, None, None, None, None, None, bounds

        native_path_limit = NativePathSpeedLimit()
        trajectory = configuration_trajectory(
            keys, velocity=np.full(7, joint_step * speed / dt),
            acceleration=np.full(7, 0.7 * acceleration_step * speed / dt ** 2), dt=dt,
            extra_constraints=(native_path_limit,),
            position_limits=limits,
        )
        if not _joint_bounds(trajectory, limits):
            refinements.append({"requested_keys": key_count, "joint_bounds_pass": False})
            continue
        reference = np.asarray([curve(float(parameter)) for parameter in np.linspace(0., 1., 1201)])
        origins, directions = reference[:-1], np.diff(reference, axis=0)
        squared_lengths = np.maximum(np.sum(directions ** 2, axis=1), 1e-16)
        fit_error = 0.0
        for left, right in zip(trajectory.knots[:-1], trajectory.knots[1:]):
            for fraction in (0.25, 0.5, 0.75):
                point = np.asarray(trajectory.path(left + fraction * (right - left)))
                progress = np.clip(np.sum((point - origins) * directions, axis=1) / squared_lengths, 0., 1.)
                differences = point - (origins + progress[:, None] * directions)
                closest = int(np.argmin(np.sum(differences ** 2, axis=1)))
                fit_error = max(fit_error, float(np.max(np.abs(differences[closest]))))
        refinements.append({"requested_keys": key_count, "joint_bounds_pass": True,
                            "geometry_fit_rad": fit_error})
        if fit_error <= 0.002:
            break
    else:
        raise RuntimeError(f"shared paper configuration spline failed native joint bounds/geometry fit: {refinements}")

    frames = max(1, round(trajectory.duration / dt))
    for _attempt in range(8):
        samples = [trajectory.configuration(trajectory.duration * index / frames)
                   for index in range(1, frames + 1)]
        all_configurations = [keys[0], *samples]
        poses = [checked_pose(configuration) for configuration in all_configurations]
        positions = np.asarray([value[0] for value in poses])
        rotations = [value[1] for value in poses]
        offsets = checked_offsets(positions, rotations)
        joint_ratio = float(np.max(np.abs(np.diff(all_configurations, axis=0)))) / (joint_step * speed)
        tool_ratio = float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1))) / (tool_step * speed)
        rotation_ratio = (max(rotation_angle(a, b) for a, b in zip(rotations, rotations[1:]))
                          / (rotation_step * speed)) if rotation_step is not None else 0.0
        residual_ratio = (max(rotation_angle(a, b) for a, b in zip(offsets, offsets[1:]))
                          / (residual_step * speed)) if residual_step is not None and offsets is not None else 0.0
        increments = np.diff(np.asarray([keys[0], keys[0], *samples, samples[-1]]), axis=0)
        acceleration_ratio = float(np.max(np.abs(np.diff(increments, axis=0)))) / (acceleration_step * speed)
        stretch = max(1.0, joint_ratio, tool_ratio, rotation_ratio, residual_ratio,
                      math.sqrt(acceleration_ratio))
        if stretch <= 1.0 + 1e-8:
            return samples, {"solver": "shared_configuration_toppra", "degenerate": False,
                             "configuration_keys": len(keys), "duration_s": frames * dt,
                             "native_fk_path_speed_bounds": True,
                             "native_fk_speed_margin": 0.98,
                             "native_fk_grid_bounds": native_path_limit.summary,
                             "post_sample_time_stretch": frames * dt / trajectory.duration,
                             "native_solver_duration_s": trajectory.native_duration,
                             "sampled_geometry_deviation_rad": fit_error,
                             "joint_limit_extrema_checked": True,
                             "configuration_polynomial_degree": trajectory.path.cspl.c.shape[0] - 1,
                             "refinement_attempts": refinements,
                             "kinematic_frontend": True, "physical_collision_certificate": False}
        frames = max(frames + 1, math.ceil(frames * stretch * 1.02))
    raise RuntimeError("shared paper trajectory could not satisfy native public sampling limits")

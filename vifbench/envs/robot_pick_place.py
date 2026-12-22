"""Shared, simulator-free helpers for robot pick/place demonstrators."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any, Iterable

import numpy as np

from vifbench.core.scene import canonicalize

from .tabletop import block_dimensions


PICK_PLACE_KINDS = ("Token", "BezelButton", "Block")
DEFAULT_GRIPPER_FINGER_SPAN_M = 0.080
DEFAULT_GRASP_SPAN_MARGIN_M = 0.005
DEFAULT_PREGRASP_EXTRA_SPAN_M = 0.014
DEFAULT_PREGRASP_CONTROL_STEP_M = 0.008
# Each loaded Panda slide has frictionloss=1 and a kp=1000 position actuator,
# so static balance can leave at most 1 mm of closing-side error per finger.
DEFAULT_PREGRASP_WIDTH_SLACK_M = 0.002
DEFAULT_PICK_SWEEP_CLEARANCE_M = 0.0005
# The active Panda and Rethink fingertip collision pads are both 8 mm thick
# along the closing axis. Panda's 16 mm pad length is the larger of the two
# demonstrators and therefore defines the conservative table-plane sweep.
DEFAULT_PICK_FINGER_THICKNESS_M = 0.008
DEFAULT_PICK_FINGER_WIDTH_M = 0.016


# Shared native rest criteria. The OSC detector and organize's terminal rest
# observer use the same pose/speed bounds and consecutive control-tick window.
DEFAULT_SETTLE_STABLE_STEPS = 4
DEFAULT_SETTLE_POSITION_DELTA_M = 0.001
DEFAULT_SETTLE_ORIENTATION_DELTA_RAD = 0.02
DEFAULT_SETTLE_LINEAR_SPEED_M_S = 0.02
DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S = 3.0


class PoseRestTracker:
    """Measure consecutive rest at real control ticks without simulator imports.

    A sample at the same simulation time is a read, not another tick. Missing
    intervals and time resets start a new baseline instead of certifying an
    unobserved interval. Quaternions describe full body orientation, with q
    and -q treated as the same pose. Unknown deltas are None, never infinity.
    """

    def __init__(self, control_dt: float) -> None:
        self.control_dt = float(control_dt)
        if not math.isfinite(self.control_dt) or self.control_dt <= 0.0:
            raise ValueError("rest tracker control_dt must be finite and positive")
        self.reset()

    def reset(self) -> None:
        self._time: float | None = None
        self._position: np.ndarray | None = None
        self._orientation: np.ndarray | None = None
        self._ticks = 0
        self._diagnostics: dict[str, Any] = {
            "rest_stable_ticks": 0,
            "rest_position_delta_m": None,
            "rest_orientation_delta_rad": None,
            "rest_sample_elapsed_s": None,
            "rest_sample_status": "unobserved",
        }

    def _baseline(self, timestamp, position, orientation, status, elapsed=None):
        self._time = timestamp
        self._position = position.copy()
        self._orientation = orientation.copy()
        self._ticks = 0
        self._diagnostics = {
            "rest_stable_ticks": 0,
            "rest_position_delta_m": None,
            "rest_orientation_delta_rad": None,
            "rest_sample_elapsed_s": elapsed,
            "rest_sample_status": status,
        }
        return dict(self._diagnostics)

    def update(
        self,
        *,
        timestamp: float,
        position: Any,
        orientation_wxyz: Any,
        linear_speed_m_s: float,
        angular_speed_rad_s: float,
        blocked: bool = False,
    ) -> dict[str, Any]:
        try:
            timestamp = float(timestamp)
            position = np.asarray(position, dtype=float)
            orientation = np.asarray(orientation_wxyz, dtype=float)
            linear_speed = float(linear_speed_m_s)
            angular_speed = float(angular_speed_rad_s)
            valid = (
                math.isfinite(timestamp) and position.shape == (3,)
                and orientation.shape == (4,) and np.isfinite(position).all()
                and np.isfinite(orientation).all()
                and math.isfinite(linear_speed) and linear_speed >= 0.0
                and math.isfinite(angular_speed) and angular_speed >= 0.0
            )
        except (TypeError, ValueError):
            valid = False
        orientation_norm = float(np.linalg.norm(orientation)) if valid else 0.0
        if not valid or not math.isfinite(orientation_norm) or orientation_norm <= 1.0e-12:
            self.reset()
            self._diagnostics["rest_sample_status"] = "invalid_measurement"
            return dict(self._diagnostics)
        orientation = orientation / orientation_norm
        if blocked:
            return self._baseline(timestamp, position, orientation, "held_or_releasing")
        if (linear_speed > DEFAULT_SETTLE_LINEAR_SPEED_M_S
                or angular_speed > DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S):
            return self._baseline(timestamp, position, orientation, "speed_above_bound")
        if self._time is None:
            return self._baseline(timestamp, position, orientation, "baseline")
        elapsed = timestamp - self._time
        tolerance = max(1.0e-9, self.control_dt * 1.0e-6)
        if elapsed < -tolerance:
            return self._baseline(timestamp, position, orientation, "time_reset", elapsed)
        if elapsed > 1.5 * self.control_dt + tolerance:
            return self._baseline(timestamp, position, orientation, "sample_gap", elapsed)
        position_delta = float(np.linalg.norm(position - self._position))
        if not math.isfinite(position_delta):
            self.reset()
            self._diagnostics["rest_sample_status"] = "invalid_measurement"
            return dict(self._diagnostics)
        cosine = float(np.clip(abs(float(orientation @ self._orientation)), 0.0, 1.0))
        orientation_delta = 2.0 * math.acos(cosine)
        stable = (position_delta <= DEFAULT_SETTLE_POSITION_DELTA_M
                  and orientation_delta <= DEFAULT_SETTLE_ORIENTATION_DELTA_RAD)
        if elapsed < self.control_dt - tolerance:
            if not stable:
                # A restored/edited pose at the same native timestamp cannot
                # inherit a prior settled window. Identical reads (including
                # the equivalent -q quaternion) remain idempotent.
                self._baseline(timestamp, position, orientation, "pose_change_before_control_tick", elapsed)
                self._diagnostics.update(
                    rest_position_delta_m=position_delta,
                    rest_orientation_delta_rad=orientation_delta,
                )
            return dict(self._diagnostics)
        self._ticks = self._ticks + 1 if stable else 0
        self._time, self._position, self._orientation = timestamp, position.copy(), orientation.copy()
        self._diagnostics = {
            "rest_stable_ticks": self._ticks,
            "rest_position_delta_m": position_delta,
            "rest_orientation_delta_rad": orientation_delta,
            "rest_sample_elapsed_s": elapsed,
            "rest_sample_status": "stable" if stable else "pose_drift",
        }
        return dict(self._diagnostics)


class GripperOscEventDetector:
    """Simulator-free hysteresis for raw parallel-jaw pick/place motion."""

    def __init__(
        self,
        *,
        acquire_steps: int = 3,
        carry_steps: int = 2,
        release_steps: int = 3,
        settle_min_steps: int = 24,
        settle_stable_steps: int = DEFAULT_SETTLE_STABLE_STEPS,
        close_command_threshold: float = 0.5,
        open_command_threshold: float = -0.5,
        minimum_closure_force_n: float = 1.0,
        lift_threshold_m: float = 0.015,
        slip_distance_m: float = 0.012,
        settle_position_delta_m: float = DEFAULT_SETTLE_POSITION_DELTA_M,
        settle_orientation_delta_rad: float = DEFAULT_SETTLE_ORIENTATION_DELTA_RAD,
        settle_linear_speed_m_s: float = DEFAULT_SETTLE_LINEAR_SPEED_M_S,
        settle_angular_speed_rad_s: float = DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S,
    ) -> None:
        integer_values = {
            "acquire_steps": acquire_steps,
            "carry_steps": carry_steps,
            "release_steps": release_steps,
            "settle_min_steps": settle_min_steps,
            "settle_stable_steps": settle_stable_steps,
        }
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in integer_values.values()
        ):
            raise ValueError(
                "OSC gripper detector step counts must be positive integers"
            )
        finite_values = {
            "close_command_threshold": close_command_threshold,
            "open_command_threshold": open_command_threshold,
            "minimum_closure_force_n": minimum_closure_force_n,
            "lift_threshold_m": lift_threshold_m,
            "slip_distance_m": slip_distance_m,
            "settle_position_delta_m": settle_position_delta_m,
            "settle_orientation_delta_rad": settle_orientation_delta_rad,
            "settle_linear_speed_m_s": settle_linear_speed_m_s,
            "settle_angular_speed_rad_s": settle_angular_speed_rad_s,
        }
        if not all(math.isfinite(float(value)) for value in finite_values.values()):
            raise ValueError("OSC gripper detector thresholds must be finite")
        if (
            float(open_command_threshold) >= float(close_command_threshold)
            or float(minimum_closure_force_n) < 0.0
            or float(lift_threshold_m) <= 0.0
            or float(slip_distance_m) <= 0.0
            or float(settle_position_delta_m) < 0.0
            or float(settle_orientation_delta_rad) < 0.0
            or float(settle_linear_speed_m_s) < 0.0
            or float(settle_angular_speed_rad_s) < 0.0
        ):
            raise ValueError("OSC gripper detector thresholds are inconsistent")
        self.acquire_steps = int(acquire_steps)
        self.carry_steps = int(carry_steps)
        self.release_steps = int(release_steps)
        self.settle_min_steps = int(settle_min_steps)
        self.settle_stable_steps = int(settle_stable_steps)
        self.close_command_threshold = float(close_command_threshold)
        self.open_command_threshold = float(open_command_threshold)
        self.minimum_closure_force_n = float(minimum_closure_force_n)
        self.lift_threshold_m = float(lift_threshold_m)
        self.slip_distance_m = float(slip_distance_m)
        self.settle_position_delta_m = float(settle_position_delta_m)
        self.settle_orientation_delta_rad = float(
            settle_orientation_delta_rad
        )
        self.settle_linear_speed_m_s = float(settle_linear_speed_m_s)
        self.settle_angular_speed_rad_s = float(
            settle_angular_speed_rad_s
        )
        self.reset()

    def reset(self) -> None:
        self.phase = "idle"
        self.obj_id: str | None = None
        self._candidate_id: str | None = None
        self._candidate_steps = 0
        self._candidate_position: np.ndarray | None = None
        self._acquisition_position: np.ndarray | None = None
        self._acquisition_relative_z: float | None = None
        self._carry_steps = 0
        self._missing_steps = 0
        self._creep_steps = 0
        self._release_requested = False
        self._release_onset_tool_position: np.ndarray | None = None
        self._settle_steps = 0
        self._stable_steps = 0
        self._previous_settle_position: np.ndarray | None = None
        self._previous_settle_orientation: np.ndarray | None = None
        self._reacquire_steps = 0
        self._settling_candidate_id: str | None = None
        self._settling_candidate_steps = 0
        self._settling_candidate_position: np.ndarray | None = None

    @property
    def active_obj_id(self) -> str | None:
        return self.obj_id

    @property
    def settle_steps(self) -> int:
        return self._settle_steps

    @property
    def release_in_progress(self) -> bool:
        return bool(
            self.phase == "settling"
            or (
                self.phase in ("acquired", "carried")
                and (
                    self._release_requested
                    or self._missing_steps > 0
                    or self._creep_steps > 0
                )
            )
        )

    @staticmethod
    def _position(
        obj_positions: Mapping[str, Any],
        obj_id: str,
    ) -> np.ndarray:
        if obj_id not in obj_positions:
            raise ValueError(f"missing OSC detector position for {obj_id!r}")
        position = np.asarray(obj_positions[obj_id], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(
                "OSC detector object positions must contain finite xyz values"
            )
        return position

    @staticmethod
    def _orientation(
        obj_orientations: Mapping[str, Any],
        obj_id: str,
    ) -> np.ndarray:
        if obj_id not in obj_orientations:
            raise ValueError(
                f"missing OSC detector orientation for {obj_id!r}"
            )
        orientation = np.asarray(obj_orientations[obj_id], dtype=float)
        if orientation.shape != (4,) or not np.isfinite(orientation).all():
            raise ValueError(
                "OSC detector object orientations must be finite quaternions"
            )
        norm = float(np.linalg.norm(orientation))
        if norm <= 1.0e-12:
            raise ValueError("OSC detector object quaternion has zero length")
        return orientation / norm

    @staticmethod
    def _speed(
        values: Mapping[str, Any],
        obj_id: str,
        *,
        label: str,
    ) -> float:
        value = float(values.get(obj_id, math.inf))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"OSC detector {label} values must be finite and non-negative"
        )
        return value

    @staticmethod
    def _scalar(
        values: Mapping[str, Any],
        obj_id: str,
        *,
        label: str,
    ) -> float:
        if obj_id not in values:
            raise ValueError(f"missing OSC detector {label} for {obj_id!r}")
        value = float(values[obj_id])
        if not math.isfinite(value):
            raise ValueError(f"OSC detector {label} must be finite")
        return value

    @staticmethod
    def _orientation_delta(first: np.ndarray, second: np.ndarray) -> float:
        cosine = float(np.clip(abs(float(first @ second)), 0.0, 1.0))
        return 2.0 * math.acos(cosine)

    def _activate_acquisition(
        self,
        obj_id: str,
        *,
        contact_steps: int,
        position: np.ndarray,
        relative_z: float,
        forces: np.ndarray,
        closure_force_min: float,
    ) -> dict[str, Any]:
        self.phase = "acquired"
        self.obj_id = obj_id
        self._candidate_id = obj_id
        self._candidate_steps = int(contact_steps)
        self._candidate_position = position.copy()
        self._acquisition_position = position.copy()
        self._acquisition_relative_z = float(relative_z)
        self._carry_steps = 0
        self._missing_steps = 0
        self._creep_steps = 0
        self._release_requested = False
        self._release_onset_tool_position = None
        return {
            "kind": "grasp_acquired",
            "obj_id": obj_id,
            "contact_steps": int(contact_steps),
            "contact_sides": ["1", "2"],
            "closure_force_n": forces.tolist(),
            "closure_force_min_abs_n": float(closure_force_min),
            "acquisition_position": position.tolist(),
        }

    def update(
        self,
        *,
        command: float,
        contact_sides: Mapping[str, Iterable[str]],
        closure_forces_n: Iterable[float],
        tool_position: Any,
        obj_positions: Mapping[str, Any],
        obj_orientations: Mapping[str, Any],
        relative_z_by_obj: Mapping[str, Any],
        linear_speeds_m_s: Mapping[str, Any],
        angular_speeds_rad_s: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Advance one control tick and return conservative phase transitions."""

        command_value = float(command)
        forces = np.asarray(list(closure_forces_n), dtype=float)
        if (
            not math.isfinite(command_value)
            or forces.ndim != 1
            or not np.isfinite(forces).all()
        ):
            raise ValueError("OSC detector command and forces must be finite")
        tool = np.asarray(tool_position, dtype=float)
        if tool.shape != (3,) or not np.isfinite(tool).all():
            raise ValueError("OSC detector tool position must be finite xyz")
        normalized_contacts = {
            str(obj_id): {str(side) for side in sides}
            for obj_id, sides in contact_sides.items()
        }
        bilateral_ids = sorted(
            obj_id
            for obj_id, sides in normalized_contacts.items()
            if {"1", "2"}.issubset(sides)
        )
        closure_force_min = (
            float(np.min(np.abs(forces))) if forces.size else 0.0
        )
        closing_with_force = bool(
            command_value >= self.close_command_threshold
            and closure_force_min >= self.minimum_closure_force_n
        )
        transitions: list[dict[str, Any]] = []

        if self.phase == "idle":
            candidate = (
                bilateral_ids[0]
                if closing_with_force and len(bilateral_ids) == 1
                else None
            )
            if candidate is None:
                self._candidate_id = None
                self._candidate_steps = 0
                self._candidate_position = None
                return transitions
            position = self._position(obj_positions, candidate)
            if candidate != self._candidate_id:
                self._candidate_id = candidate
                self._candidate_steps = 1
                self._candidate_position = position.copy()
            else:
                self._candidate_steps += 1
            if self._candidate_steps < self.acquire_steps:
                return transitions
            acquisition_position = (
                position.copy()
                if self._candidate_position is None
                else self._candidate_position.copy()
            )
            transitions.append(
                self._activate_acquisition(
                    candidate,
                    contact_steps=self._candidate_steps,
                    position=acquisition_position,
                    relative_z=self._scalar(
                        relative_z_by_obj,
                        candidate,
                        label="relative z",
                    ),
                    forces=forces,
                    closure_force_min=closure_force_min,
                )
            )
            return transitions

        obj_id = self.obj_id
        if obj_id is None:
            raise RuntimeError("active OSC detector phase has no object")

        if self.phase in ("acquired", "carried"):
            target_bilateral = obj_id in bilateral_ids
            if command_value <= self.open_command_threshold:
                self._release_requested = True
            elif target_bilateral and closing_with_force:
                self._release_requested = False
            if target_bilateral:
                self._missing_steps = 0
            else:
                if (
                    self._missing_steps == 0
                    and self._release_onset_tool_position is None
                ):
                    self._release_onset_tool_position = tool.copy()
                self._missing_steps += 1

            relative_z = self._scalar(
                relative_z_by_obj,
                obj_id,
                label="relative z",
            )
            if self._acquisition_relative_z is None:
                raise RuntimeError(
                    "active OSC detector phase has no relative-z reference"
                )
            creeping = bool(
                relative_z - self._acquisition_relative_z
                > self.slip_distance_m
            )
            if creeping:
                if (
                    self._creep_steps == 0
                    and self._release_onset_tool_position is None
                ):
                    self._release_onset_tool_position = tool.copy()
                self._creep_steps += 1
            else:
                self._creep_steps = 0
                if target_bilateral:
                    self._release_onset_tool_position = None

            if self.phase == "acquired":
                if target_bilateral and closing_with_force:
                    if self._acquisition_position is None:
                        raise RuntimeError(
                            "acquired OSC detector phase has no reference pose"
                        )
                    position = self._position(obj_positions, obj_id)
                    lift_delta = float(
                        position[2] - self._acquisition_position[2]
                    )
                    if lift_delta >= self.lift_threshold_m:
                        self._carry_steps += 1
                    else:
                        self._carry_steps = 0
                    if self._carry_steps >= self.carry_steps:
                        self.phase = "carried"
                        transitions.append(
                            {
                                "kind": "carry",
                                "obj_id": obj_id,
                                "carry_steps": self._carry_steps,
                                "lift_delta": lift_delta,
                                "contact_sides": ["1", "2"],
                                "closure_force_n": forces.tolist(),
                                "closure_force_min_abs_n": closure_force_min,
                                "acquisition_position": (
                                    self._acquisition_position.tolist()
                                ),
                                "carry_position": position.tolist(),
                            }
                        )
                else:
                    self._carry_steps = 0
                if self.phase == "acquired" and (
                    self._missing_steps >= self.release_steps
                    or self._creep_steps >= self.release_steps
                ):
                    transitions.append(
                        {
                            "kind": "grasp_abandoned",
                            "obj_id": obj_id,
                            "missing_contact_steps": self._missing_steps,
                            "creep_steps": self._creep_steps,
                            "trigger": (
                                "opening"
                                if self._release_requested
                                else (
                                    "vertical_creep"
                                    if self._creep_steps
                                    >= self.release_steps
                                    else "contact_loss"
                                )
                            ),
                        }
                    )
                    self.reset()
                return transitions

            if (
                self._missing_steps < self.release_steps
                and self._creep_steps < self.release_steps
            ):
                return transitions
            self.phase = "settling"
            self._settle_steps = 0
            self._stable_steps = 0
            self._reacquire_steps = 0
            self._previous_settle_position = self._position(
                obj_positions,
                obj_id,
            ).copy()
            self._previous_settle_orientation = self._orientation(
                obj_orientations,
                obj_id,
            ).copy()
            transitions.append(
                {
                    "kind": "release",
                    "obj_id": obj_id,
                    "missing_contact_steps": self._missing_steps,
                    "creep_steps": self._creep_steps,
                    "trigger": (
                        "opening"
                        if self._release_requested
                        else (
                            "vertical_creep"
                            if self._creep_steps >= self.release_steps
                            else "contact_loss"
                        )
                    ),
                    "release_tool_position": (
                        tool.tolist()
                        if self._release_onset_tool_position is None
                        else self._release_onset_tool_position.tolist()
                    ),
                }
            )
            return transitions

        if self.phase != "settling":
            raise RuntimeError(f"unknown OSC detector phase {self.phase!r}")
        target_sides = normalized_contacts.get(obj_id, set())
        target_bilateral = {"1", "2"}.issubset(target_sides)
        if target_sides:
            self._settle_steps = 0
            self._stable_steps = 0
            self._settling_candidate_id = None
            self._settling_candidate_steps = 0
            self._settling_candidate_position = None
            self._previous_settle_position = self._position(
                obj_positions,
                obj_id,
            ).copy()
            self._previous_settle_orientation = self._orientation(
                obj_orientations,
                obj_id,
            ).copy()
            if target_bilateral and closing_with_force:
                self._reacquire_steps += 1
                if self._reacquire_steps >= self.acquire_steps:
                    self.phase = "carried"
                    self._acquisition_position = self._position(
                        obj_positions,
                        obj_id,
                    ).copy()
                    self._acquisition_relative_z = self._scalar(
                        relative_z_by_obj,
                        obj_id,
                        label="relative z",
                    )
                    self._missing_steps = 0
                    self._creep_steps = 0
                    self._release_requested = False
                    self._release_onset_tool_position = None
                    transitions.append(
                        {
                            "kind": "release_reacquired",
                            "obj_id": obj_id,
                            "contact_steps": self._reacquire_steps,
                            "contact_sides": ["1", "2"],
                            "closure_force_n": forces.tolist(),
                            "closure_force_min_abs_n": closure_force_min,
                        }
                    )
            else:
                self._reacquire_steps = 0
            return transitions
        self._reacquire_steps = 0
        next_candidates = [
            candidate
            for candidate in bilateral_ids
            if candidate != obj_id
        ]
        next_candidate = (
            next_candidates[0]
            if closing_with_force and len(next_candidates) == 1
            else None
        )
        if next_candidate is None:
            self._settling_candidate_id = None
            self._settling_candidate_steps = 0
            self._settling_candidate_position = None
        else:
            next_position = self._position(
                obj_positions,
                next_candidate,
            )
            if next_candidate != self._settling_candidate_id:
                self._settling_candidate_id = next_candidate
                self._settling_candidate_steps = 1
                self._settling_candidate_position = next_position.copy()
            else:
                self._settling_candidate_steps += 1
        self._settle_steps += 1
        linear_speed = self._speed(
            linear_speeds_m_s,
            obj_id,
            label="linear speed",
        )
        angular_speed = self._speed(
            angular_speeds_rad_s,
            obj_id,
            label="angular speed",
        )
        position = self._position(obj_positions, obj_id)
        orientation = self._orientation(obj_orientations, obj_id)
        position_delta = (
            math.inf
            if self._previous_settle_position is None
            else float(
                np.linalg.norm(position - self._previous_settle_position)
            )
        )
        orientation_delta = (
            math.inf
            if self._previous_settle_orientation is None
            else self._orientation_delta(
                orientation,
                self._previous_settle_orientation,
            )
        )
        self._previous_settle_position = position.copy()
        self._previous_settle_orientation = orientation.copy()
        stable = bool(
            position_delta <= self.settle_position_delta_m
            and orientation_delta <= self.settle_orientation_delta_rad
            and linear_speed <= self.settle_linear_speed_m_s
            and angular_speed <= self.settle_angular_speed_rad_s
        )
        self._stable_steps = self._stable_steps + 1 if stable else 0
        if (
            self._settle_steps < self.settle_min_steps
            or self._stable_steps < self.settle_stable_steps
        ):
            return transitions
        transitions.append(
            {
                "kind": "placement",
                "obj_id": obj_id,
                "settle_steps": self._settle_steps,
                "stable_steps": self._stable_steps,
                "linear_speed_m_s": linear_speed,
                "angular_speed_rad_s": angular_speed,
                "position_delta_m": position_delta,
                "orientation_delta_rad": orientation_delta,
                "position": position.tolist(),
            }
        )
        next_candidate = self._settling_candidate_id
        next_candidate_steps = self._settling_candidate_steps
        next_candidate_position = (
            None
            if self._settling_candidate_position is None
            else self._settling_candidate_position.copy()
        )
        self.reset()
        if next_candidate is not None and next_candidate_position is not None:
            if next_candidate_steps >= self.acquire_steps:
                transitions.append(
                    self._activate_acquisition(
                        next_candidate,
                        contact_steps=next_candidate_steps,
                        position=next_candidate_position,
                        relative_z=self._scalar(
                            relative_z_by_obj,
                            next_candidate,
                            label="relative z",
                        ),
                        forces=forces,
                        closure_force_min=closure_force_min,
                    )
                )
            else:
                self._candidate_id = next_candidate
                self._candidate_steps = next_candidate_steps
                self._candidate_position = next_candidate_position
        return transitions


def validate_pick_place_action(
    action: Any,
    *,
    tool_name: str,
    allow_pick_plan: bool = False,
    allow_stage: bool = False,
    allow_yaw_reorientation: bool = False,
) -> dict[str, Any]:
    """Validate and canonicalize the dialect shared by suction and gripper."""

    allowed = [{"goto"}, {"pick"}, {"place"}]
    if allow_stage:
        allowed.append({"stage"})
    if allow_yaw_reorientation:
        allowed.append({"accept_reoriented_yaw"})
    if not isinstance(action, dict) or set(action) not in allowed:
        raise ValueError(
            f"{tool_name} action must be exactly {{'goto': [x,y]}}, "
            "{'pick': True}, or {'place': True}"
            + (", or {'stage': True}" if allow_stage else "")
            + (
                ", or {'accept_reoriented_yaw': {...}}"
                if allow_yaw_reorientation
                else ""
            )
        )
    clean = canonicalize(action, "action")
    if "goto" in clean:
        point = clean["goto"]
        if not isinstance(point, list) or len(point) != 2 or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in point
        ):
            raise ValueError("goto must contain two finite numbers")
    elif "pick" in clean:
        pick_value = clean["pick"]
        if pick_value is not True:
            if not allow_pick_plan or not isinstance(pick_value, dict):
                raise ValueError("pick action value must be true")
            base_fields = {"target_xy", "preapproach_xy"}
            ingress_fields = base_fields | {
                "closing_yaw",
                "grasp_extent_m",
                "pregrasp_span_m",
            }
            optional_ingress_fields = {
                "finger_swap",
                "grasp_midpoint_xy",
                "grasp_height_bias_m",
            }
            if (
                set(pick_value) != base_fields
                and (
                    not ingress_fields.issubset(pick_value)
                    or not set(pick_value).issubset(
                        ingress_fields | optional_ingress_fields
                    )
                )
            ):
                raise ValueError(
                    "planned pick must contain target_xy and preapproach_xy, "
                    "optionally with the complete safe-ingress geometry and "
                    "a bounded grasp midpoint"
                )
            for name in ("target_xy", "preapproach_xy"):
                point = pick_value[name]
                if not isinstance(point, list) or len(point) != 2 or not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    for value in point
                ):
                    raise ValueError(f"pick.{name} must contain two finite numbers")
            if ingress_fields.issubset(pick_value):
                closing_yaw = pick_value["closing_yaw"]
                if (
                    not isinstance(closing_yaw, (int, float))
                    or isinstance(closing_yaw, bool)
                    or not math.isfinite(float(closing_yaw))
                ):
                    raise ValueError("pick.closing_yaw must be finite")
                for name in ("grasp_extent_m", "pregrasp_span_m"):
                    value = pick_value[name]
                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(float(value))
                        or float(value) <= 0.0
                    ):
                        raise ValueError(f"pick.{name} must be finite and positive")
                midpoint = pick_value.get("grasp_midpoint_xy")
                if midpoint is not None and (
                    not isinstance(midpoint, list)
                    or len(midpoint) != 2
                    or not all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                        for value in midpoint
                    )
                ):
                    raise ValueError(
                        "pick.grasp_midpoint_xy must contain two finite numbers"
                    )
                height_bias = pick_value.get("grasp_height_bias_m")
                if height_bias is not None and (
                    not isinstance(height_bias, (int, float))
                    or isinstance(height_bias, bool)
                    or not math.isfinite(float(height_bias))
                ):
                    raise ValueError(
                        "pick.grasp_height_bias_m must be finite"
                    )
                finger_swap = pick_value.get("finger_swap")
                if finger_swap is not None and not isinstance(
                    finger_swap, bool
                ):
                    raise ValueError("pick.finger_swap must be boolean")
    elif "stage" in clean:
        if clean["stage"] is not True:
            raise ValueError("stage action value must be true")
    elif "accept_reoriented_yaw" in clean:
        value = clean["accept_reoriented_yaw"]
        if (
            not allow_yaw_reorientation
            or not isinstance(value, dict)
            or set(value) != {"block_id", "yaw"}
        ):
            raise ValueError(
                "accept_reoriented_yaw action must contain block_id and yaw"
            )
        block_id = value["block_id"]
        if isinstance(block_id, bool) or not isinstance(
            block_id, (str, int, float)
        ) or not str(block_id):
            raise ValueError("accept_reoriented_yaw.block_id must name a Block id")
        yaw = value["yaw"]
        if (
            not isinstance(yaw, (int, float))
            or isinstance(yaw, bool)
            or not math.isfinite(float(yaw))
        ):
            raise ValueError("accept_reoriented_yaw.yaw must be finite")
    elif clean["place"] is not True and not isinstance(clean["place"], dict):
        raise ValueError(
            "place action value must be true or a Block placement object"
        )
    return clean


def nearest_pick_obj(
    objects: list[dict[str, Any]],
    commanded_xy: np.ndarray | list[float],
    *,
    held_obj: str | None,
    radius: float,
) -> str | None:
    """Return the same stable nearest-object selection used by both tools."""

    if held_obj is not None:
        return None
    point = np.asarray(commanded_xy, dtype=float)
    candidates: list[tuple[float, int, str]] = []
    for index, obj in enumerate(objects):
        obj_xy = obj.get("xy", obj.get("pose", {}).get("xy"))
        if obj_xy is None:
            raise ValueError("object is missing xy / pose.xy")
        distance = float(np.linalg.norm(point - np.asarray(obj_xy, dtype=float)))
        if distance <= float(radius):
            candidates.append((distance, index, str(obj["id"])))
    return min(candidates, default=(math.inf, -1, None), key=lambda value: (value[0], value[1]))[2]


def nearest_open_receptacle(
    receptacles: list[dict[str, Any]],
    occupancy: dict[str, str | None],
    commanded_xy: np.ndarray | list[float],
) -> dict[str, Any] | None:
    """Return the stable nearest empty receptacle containing the commanded XY."""

    point = np.asarray(commanded_xy, dtype=float)
    candidates: list[tuple[float, int, dict[str, Any]]] = []
    for index, receptacle in enumerate(receptacles):
        receptacle_id = str(receptacle["id"])
        distance = float(np.linalg.norm(point - np.asarray(receptacle["xy"], dtype=float)))
        if distance <= float(receptacle["radius"]) and occupancy[receptacle_id] is None:
            candidates.append((distance, index, receptacle))
    if not candidates:
        return None
    return min(candidates, key=lambda value: (value[0], value[1]))[2]


def measure_released_receptacle_assignment(
    *,
    receptacles: list[dict[str, Any]],
    occupancy: Mapping[str, str | None],
    release_xy: np.ndarray | list[float],
    actual_xy: np.ndarray | list[float],
    target_receptacle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure a settled release with the same receptacle test used by the oracle."""

    release_point = np.asarray(release_xy, dtype=float)
    actual_point = np.asarray(actual_xy, dtype=float)
    if (
        release_point.shape != (2,)
        or actual_point.shape != (2,)
        or not np.isfinite(release_point).all()
        or not np.isfinite(actual_point).all()
    ):
        raise ValueError("release and actual XY values must be finite 2-vectors")
    selected = (
        nearest_open_receptacle(receptacles, dict(occupancy), release_point)
        if target_receptacle is None
        else target_receptacle
    )
    intended_receptacle_id = (
        None if selected is None else str(selected["id"])
    )
    placement_error: float | None = None
    receptacle_id: str | None = None
    if selected is not None:
        placement_error = float(
            np.linalg.norm(
                actual_point - np.asarray(selected["xy"], dtype=float)
            )
        )
        if placement_error <= float(selected["radius"]):
            receptacle_id = intended_receptacle_id
    result: dict[str, Any] = {
        "receptacle_id": receptacle_id,
        "success": receptacle_id is not None,
        "intended_slot_id": intended_receptacle_id,
        "release_xy": release_point.tolist(),
    }
    if placement_error is not None:
        result["placement_error"] = placement_error
    if receptacle_id is None:
        result["failure_channel"] = (
            "outside_slot" if selected is None else "placement_error"
        )
    return result


def pick_place_event(
    kind: str,
    obj_id: str | None,
    receptacle_id: str | None,
    success: bool,
    *,
    xy: np.ndarray | list[float],
    index: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the flat event schema shared by the physical demonstrators."""

    if kind not in ("pick", "place", "stage"):
        raise ValueError("pick/place event kind must be 'pick', 'place', or 'stage'")
    event = {
        "kind": kind,
        "obj_id": obj_id,
        "receptacle_id": receptacle_id,
        "success": bool(success),
        "xy": [float(value) for value in np.asarray(xy, dtype=float)],
        "index": int(index),
    }
    if extra:
        event.update(copy.deepcopy(extra))
    return event


def pick_place_state(
    *,
    objects: list[dict[str, Any]],
    receptacles: list[dict[str, Any]],
    occupancy: dict[str, str | None],
    held_obj: str | None,
    events: list[dict[str, Any]],
    tool_xy: np.ndarray | list[float],
) -> dict[str, Any]:
    """Build the common object/receptacle public state before family-specific additions."""

    copied_objects = copy.deepcopy(objects)
    copied_receptacles = copy.deepcopy(receptacles)
    parts = [
        {
            "id": str(obj["id"]),
            "spec": copy.deepcopy(obj["spec"]),
            "pose": copy.deepcopy(obj["pose"]),
        }
        for obj in copied_objects
    ]
    terminal = {
        "objects": copy.deepcopy(copied_objects),
        "occupancy": copy.deepcopy(occupancy),
        "held_obj": held_obj,
    }
    point = [float(value) for value in np.asarray(tool_xy, dtype=float)]
    return {
        "parts": parts,
        "objects": copied_objects,
        "receptacles": copied_receptacles,
        "occupancy": copy.deepcopy(occupancy),
        "held_obj": held_obj,
        "pick_place_events": copy.deepcopy(events),
        "tool_xy": point,
        "tool": {"xy": copy.deepcopy(point), "held_obj": held_obj},
        "physical_state": copy.deepcopy(terminal),
        "terminal_state": terminal,
        "touch_events": [],
    }


def normalize_antipodal_yaw(yaw: float) -> float:
    """Normalize a direction angle modulo pi into [-pi/2, pi/2)."""

    value = float(yaw)
    if not math.isfinite(value):
        raise ValueError("yaw must be finite")
    return (value + math.pi / 2.0) % math.pi - math.pi / 2.0


def antipodal_yaw_error(current: float, target: float) -> float:
    """Smallest signed rotation between two undirected table-plane axes."""

    return normalize_antipodal_yaw(float(target) - float(current))


def pregrasp_closure_geometry(
    grasp_extent_m: float,
    *,
    pregrasp_span_m: float | None = None,
    extra_span_m: float = DEFAULT_PREGRASP_EXTRA_SPAN_M,
    control_step_m: float = DEFAULT_PREGRASP_CONTROL_STEP_M,
    finger_span_m: float = DEFAULT_GRIPPER_FINGER_SPAN_M,
    span_margin_m: float = DEFAULT_GRASP_SPAN_MARGIN_M,
) -> dict[str, float | bool]:
    """Return symmetric closure travel for a narrowed parallel-jaw pick.

    ``pregrasp_span_m`` and ``finger_span_m`` are inner-face spans. The
    geometry is simulator-independent: bilateral contact is feasible exactly
    when the object passes full-jaw admission and each finger retains positive
    inward travel from the pregrasp pose.
    """

    extent = float(grasp_extent_m)
    full_span = float(finger_span_m)
    margin = float(span_margin_m)
    extra = float(extra_span_m)
    control_step = float(control_step_m)
    values = (extent, full_span, margin, extra, control_step)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("pregrasp geometry values must be finite")
    if (
        extent <= 0.0
        or full_span <= 0.0
        or margin < 0.0
        or extra <= 0.0
        or control_step <= 0.0
    ):
        raise ValueError(
            "pregrasp extents/spans must be positive and margins non-negative"
        )
    if pregrasp_span_m is None:
        # Both pinned grippers integrate a binary close command in at most
        # 8 mm full-span ticks. Choose the narrowest reachable aperture that
        # retains at least the existing 5 mm fit margin. This is no
        # wider than the nominal extent + 14 mm request for admitted R5 Blocks,
        # while avoiding a one-tick overshoot into the target.
        safe_threshold = extent + margin
        available_steps = (full_span - safe_threshold) / control_step
        close_ticks = max(0, int(math.floor(available_steps + 1e-12)))
        selected_span = full_span - close_ticks * control_step
        nominal_span = min(full_span, extent + extra)
    else:
        selected_span = float(pregrasp_span_m)
        nominal_span = selected_span
    if not math.isfinite(selected_span) or selected_span <= 0.0:
        raise ValueError("pregrasp span must be finite and positive")
    total_travel = selected_span - extent
    admitted = full_span > extent + margin
    within_full_span = selected_span <= full_span + 1e-12
    bilateral = admitted and within_full_span and total_travel > 0.0
    return {
        "grasp_extent_m": extent,
        "finger_span_m": full_span,
        "span_margin_m": margin,
        "extra_span_m": extra,
        "control_step_m": control_step,
        "nominal_pregrasp_span_m": nominal_span,
        "pregrasp_span_m": selected_span,
        "total_closure_travel_m": max(0.0, total_travel),
        "per_finger_closure_travel_m": max(0.0, total_travel / 2.0),
        "full_span_admitted": admitted,
        "within_full_span": within_full_span,
        "bilateral_contact_feasible": bilateral,
    }


def pregrasp_width_acceptance(
    grasp_extent_m: float,
    measured_span_m: float,
    *,
    nominal_pregrasp_span_m: float,
    span_margin_m: float = DEFAULT_GRASP_SPAN_MARGIN_M,
    width_slack_m: float = DEFAULT_PREGRASP_WIDTH_SLACK_M,
    numerical_tolerance_m: float = 1.0e-6,
) -> dict[str, float | bool]:
    """Check a settled aperture against the physical pregrasp band.

    The binary command lattice selects a controller target, not an exact
    physical jaw position.  Force-limited position actuators can settle away
    from that target, so descent admission is based on the measured aperture:
    it must retain the fit margin without exceeding the nominal request (plus
    a small settling allowance).
    """

    extent = float(grasp_extent_m)
    measured = float(measured_span_m)
    nominal = float(nominal_pregrasp_span_m)
    margin = float(span_margin_m)
    slack = float(width_slack_m)
    tolerance = float(numerical_tolerance_m)
    if not all(
        math.isfinite(value)
        for value in (extent, measured, nominal, margin, slack, tolerance)
    ):
        raise ValueError("pregrasp width acceptance values must be finite")
    if (
        extent <= 0.0
        or measured < 0.0
        or nominal <= 0.0
        or margin < 0.0
        or slack < 0.0
        or tolerance < 0.0
    ):
        raise ValueError(
            "pregrasp widths must be positive and tolerances non-negative"
        )
    minimum = extent + margin
    maximum = nominal + slack
    above_minimum = measured >= minimum - tolerance
    below_maximum = measured <= maximum + tolerance
    return {
        "grasp_extent_m": extent,
        "measured_span_m": measured,
        "span_margin_m": margin,
        "nominal_pregrasp_span_m": nominal,
        "width_slack_m": slack,
        "numerical_tolerance_m": tolerance,
        "minimum_accepted_span_m": minimum,
        "maximum_accepted_span_m": maximum,
        "above_fit_minimum": above_minimum,
        "below_nominal_maximum": below_maximum,
        "accepted": above_minimum and below_maximum and minimum <= maximum,
    }


def parallel_jaw_finger_sweeps(
    target_xy: list[float] | tuple[float, float],
    closing_yaw: float,
    grasp_extent_m: float,
    pregrasp_span_m: float,
    *,
    finger_thickness_m: float = DEFAULT_PICK_FINGER_THICKNESS_M,
    finger_width_m: float = DEFAULT_PICK_FINGER_WIDTH_M,
    grasp_midpoint_offset_closing_m: float = 0.0,
) -> list[dict[str, Any]]:
    """Return both fingertip XY volumes over descent and closure.

    Descent keeps each finger at the pregrasp span. Closure then sweeps its
    complete collision rectangle inward until the inner face reaches the
    selected object extent. The union is one oriented rectangle per side.
    """

    point = tuple(float(value) for value in target_xy)
    yaw = float(closing_yaw)
    extent = float(grasp_extent_m)
    pregrasp = float(pregrasp_span_m)
    thickness = float(finger_thickness_m)
    width = float(finger_width_m)
    midpoint_offset = float(grasp_midpoint_offset_closing_m)
    if len(point) != 2 or not all(math.isfinite(value) for value in (*point, yaw)):
        raise ValueError("finger sweep target and yaw must be finite")
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (extent, pregrasp, thickness, width)
    ) or not math.isfinite(midpoint_offset):
        raise ValueError("finger sweep dimensions must be finite and positive")
    if pregrasp <= extent:
        raise ValueError("pregrasp span must exceed the grasp extent")

    closing_axis = (math.cos(yaw), math.sin(yaw))
    tangent_axis = (-closing_axis[1], closing_axis[0])
    tangent_half = width / 2.0
    outer = pregrasp / 2.0 + thickness
    negative_contact = -extent / 2.0 - midpoint_offset
    positive_contact = extent / 2.0 - midpoint_offset
    if negative_contact <= -pregrasp / 2.0 or positive_contact >= pregrasp / 2.0:
        raise ValueError("off-center grasp leaves no bilateral closure travel")
    sweeps: list[dict[str, Any]] = []
    for side, low, high in (
        ("negative", -outer, negative_contact),
        ("positive", positive_contact, outer),
    ):
        corners = []
        for along, tangent in (
            (low, -tangent_half),
            (high, -tangent_half),
            (high, tangent_half),
            (low, tangent_half),
        ):
            corners.append(
                [
                    point[0]
                    + along * closing_axis[0]
                    + tangent * tangent_axis[0],
                    point[1]
                    + along * closing_axis[1]
                    + tangent * tangent_axis[1],
                ]
            )
        sweeps.append(
            {
                "side": side,
                "corners": corners,
                "closing_axis_interval_m": [low, high],
                "tangent_half_width_m": tangent_half,
                "grasp_midpoint_offset_closing_m": midpoint_offset,
            }
        )
    return sweeps


def _parallel_jaw_midpoint_translation_sweeps(
    target_center_xy: list[float] | tuple[float, float],
    start_midpoint_xy: list[float] | tuple[float, float],
    end_midpoint_xy: list[float] | tuple[float, float],
    closing_yaw: float,
    grasp_extent_m: float,
    pregrasp_span_m: float,
    *,
    finger_thickness_m: float = DEFAULT_PICK_FINGER_THICKNESS_M,
    finger_width_m: float = DEFAULT_PICK_FINGER_WIDTH_M,
) -> list[dict[str, Any]]:
    """Conservatively enclose each finger during a straight midpoint correction."""

    start = [float(value) for value in start_midpoint_xy]
    end = [float(value) for value in end_midpoint_xy]
    center = [float(value) for value in target_center_xy]
    if (
        len(center) != 2
        or len(start) != 2
        or len(end) != 2
        or not all(math.isfinite(value) for value in (*center, *start, *end))
    ):
        raise ValueError("midpoint correction endpoints must be finite XY")
    if math.dist(start, end) <= 1.0e-12:
        return []

    del center, grasp_extent_m

    def fixed_finger_rectangles(midpoint_xy: list[float]) -> list[dict[str, Any]]:
        closing_axis = (math.cos(closing_yaw), math.sin(closing_yaw))
        tangent_axis = (-closing_axis[1], closing_axis[0])
        tangent_half = finger_width_m / 2.0
        inner = pregrasp_span_m / 2.0
        outer = inner + finger_thickness_m
        rectangles: list[dict[str, Any]] = []
        for side, low, high in (
            ("negative", -outer, -inner),
            ("positive", inner, outer),
        ):
            rectangles.append(
                {
                    "side": side,
                    "corners": [
                        [
                            midpoint_xy[0]
                            + along * closing_axis[0]
                            + tangent * tangent_axis[0],
                            midpoint_xy[1]
                            + along * closing_axis[1]
                            + tangent * tangent_axis[1],
                        ]
                        for along, tangent in (
                            (low, -tangent_half),
                            (high, -tangent_half),
                            (high, tangent_half),
                            (low, tangent_half),
                        )
                    ],
                }
            )
        return rectangles

    start_sweeps = fixed_finger_rectangles(start)
    end_sweeps = fixed_finger_rectangles(end)
    result: list[dict[str, Any]] = []
    for start_sweep, end_sweep in zip(start_sweeps, end_sweeps):
        if start_sweep["side"] != end_sweep["side"]:
            raise RuntimeError("parallel-jaw sweep sides changed during translation")
        points = [
            *start_sweep["corners"],
            *end_sweep["corners"],
        ]
        x_values = [float(point[0]) for point in points]
        y_values = [float(point[1]) for point in points]
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = min(y_values), max(y_values)
        result.append(
            {
                "side": str(start_sweep["side"]),
                "sweep_phase": "midpoint_correction",
                "corners": [
                    [x_min, y_min],
                    [x_max, y_min],
                    [x_max, y_max],
                    [x_min, y_max],
                ],
                "start_finger_midpoint_xy": start,
                "end_finger_midpoint_xy": end,
            }
        )
    return result


def parallel_jaw_rotation_arc_sweeps(
    target_xy: list[float] | tuple[float, float],
    start_yaw: float,
    closing_yaw: float,
    pregrasp_span_m: float,
    *,
    finger_thickness_m: float = DEFAULT_PICK_FINGER_THICKNESS_M,
    finger_width_m: float = DEFAULT_PICK_FINGER_WIDTH_M,
    rotation_pivot_xy: list[float] | tuple[float, float] | None = None,
    start_finger_midpoint_xy: list[float] | tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Conservatively enclose both narrowed fingers over a yaw rotation.

    The servo follows the shortest antipodal jaw-axis rotation, whose magnitude
    is at most pi/2.  For each physical finger, this evaluates every rotating
    corner at both endpoints and at all analytic world-X/world-Y extrema.  The
    returned AABB therefore contains the complete continuous arc, without a
    sampling gap.  It is intentionally conservative between those extrema.
    """

    point = tuple(float(value) for value in target_xy)
    pivot = tuple(
        float(value)
        for value in (target_xy if rotation_pivot_xy is None else rotation_pivot_xy)
    )
    midpoint = tuple(
        float(value)
        for value in (
            target_xy
            if start_finger_midpoint_xy is None
            else start_finger_midpoint_xy
        )
    )
    start = float(start_yaw)
    desired = float(closing_yaw)
    pregrasp = float(pregrasp_span_m)
    thickness = float(finger_thickness_m)
    width = float(finger_width_m)
    if any(len(value) != 2 for value in (point, pivot, midpoint)) or not all(
        math.isfinite(value)
        for value in (*point, *pivot, *midpoint, start, desired)
    ):
        raise ValueError("rotation-arc target, pivot, midpoint, and yaw must be finite")
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (pregrasp, thickness, width)
    ):
        raise ValueError("rotation-arc dimensions must be finite and positive")

    rotation = antipodal_yaw_error(start, desired)
    if abs(rotation) <= 1.0e-12:
        return []
    effective_end = start + rotation
    interval_low = min(start, effective_end)
    interval_high = max(start, effective_end)
    tangent_half = width / 2.0
    inner = pregrasp / 2.0
    outer = inner + thickness
    midpoint_dx = midpoint[0] - pivot[0]
    midpoint_dy = midpoint[1] - pivot[1]
    start_cosine = math.cos(start)
    start_sine = math.sin(start)
    midpoint_along = midpoint_dx * start_cosine + midpoint_dy * start_sine
    midpoint_tangent = -midpoint_dx * start_sine + midpoint_dy * start_cosine

    def critical_angles(along: float, tangent: float) -> list[float]:
        phase = math.atan2(tangent, along)
        values = [start, effective_end]
        # x = r cos(theta + phase), y = r sin(theta + phase).
        for base in (-phase, math.pi / 2.0 - phase):
            first = int(math.ceil((interval_low - base) / math.pi - 1.0e-12))
            last = int(math.floor((interval_high - base) / math.pi + 1.0e-12))
            values.extend(
                base + index * math.pi for index in range(first, last + 1)
            )
        return values

    sweeps: list[dict[str, Any]] = []
    for side, low, high in (
        ("negative", -outer, -inner),
        ("positive", inner, outer),
    ):
        world_points: list[tuple[float, float]] = []
        for along, tangent in (
            (low, -tangent_half),
            (high, -tangent_half),
            (high, tangent_half),
            (low, tangent_half),
        ):
            pivot_along = along + midpoint_along
            pivot_tangent = tangent + midpoint_tangent
            for angle in critical_angles(pivot_along, pivot_tangent):
                cosine = math.cos(angle)
                sine = math.sin(angle)
                world_points.append(
                    (
                        pivot[0]
                        + pivot_along * cosine
                        - pivot_tangent * sine,
                        pivot[1]
                        + pivot_along * sine
                        + pivot_tangent * cosine,
                    )
                )
        x_values = [value[0] for value in world_points]
        y_values = [value[1] for value in world_points]
        x_min, x_max = min(x_values), max(x_values)
        y_min, y_max = min(y_values), max(y_values)
        sweeps.append(
            {
                "side": side,
                "sweep_phase": "rotation_arc",
                "corners": [
                    [x_min, y_min],
                    [x_max, y_min],
                    [x_max, y_max],
                    [x_min, y_max],
                ],
                "arc_start_yaw": start,
                "arc_end_yaw": effective_end,
                "requested_closing_yaw": desired,
                "rotation_rad": rotation,
                "rotation_pivot_xy": list(pivot),
                "start_finger_midpoint_xy": list(midpoint),
                "closing_axis_interval_m": [low, high],
                "tangent_half_width_m": tangent_half,
            }
        )
    return sweeps


def finger_sweep_aabb_separation(
    sweep: dict[str, Any],
    bounds: tuple[float, float, float, float] | list[float],
    *,
    clearance_m: float = 0.0,
) -> float:
    """Return zero for overlap, otherwise a positive SAT separation.

    The neighbor AABB is inflated by ``clearance_m`` before the separating-axis
    test. Testing both returned finger sweeps covers the complete vertical
    descent footprint and all intermediate closure poses without sampling.
    """

    raw_corners = sweep.get("corners")
    if not isinstance(raw_corners, list) or len(raw_corners) != 4:
        raise ValueError("finger sweep must contain four corners")
    corners = [tuple(float(value) for value in corner) for corner in raw_corners]
    if any(len(corner) != 2 for corner in corners) or not all(
        math.isfinite(value) for corner in corners for value in corner
    ):
        raise ValueError("finger sweep corners must be finite XY points")
    box = tuple(float(value) for value in bounds)
    clearance = float(clearance_m)
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError("neighbor bounds must contain four finite numbers")
    if (
        box[0] > box[1]
        or box[2] > box[3]
        or not math.isfinite(clearance)
        or clearance < 0.0
    ):
        raise ValueError("neighbor bounds and clearance are invalid")
    expanded = (
        box[0] - clearance,
        box[1] + clearance,
        box[2] - clearance,
        box[3] + clearance,
    )
    box_corners = [
        (expanded[0], expanded[2]),
        (expanded[1], expanded[2]),
        (expanded[1], expanded[3]),
        (expanded[0], expanded[3]),
    ]
    first_edge = (
        corners[1][0] - corners[0][0],
        corners[1][1] - corners[0][1],
    )
    second_edge = (
        corners[3][0] - corners[0][0],
        corners[3][1] - corners[0][1],
    )
    raw_axes = [(1.0, 0.0), (0.0, 1.0), first_edge, second_edge]
    separations: list[float] = []
    for raw_axis in raw_axes:
        norm = math.hypot(raw_axis[0], raw_axis[1])
        if norm <= 1e-12:
            raise ValueError("finger sweep contains a collapsed edge")
        axis = (raw_axis[0] / norm, raw_axis[1] / norm)
        finger_projection = [
            corner[0] * axis[0] + corner[1] * axis[1]
            for corner in corners
        ]
        box_projection = [
            corner[0] * axis[0] + corner[1] * axis[1]
            for corner in box_corners
        ]
        separations.append(
            max(
                min(box_projection) - max(finger_projection),
                min(finger_projection) - max(box_projection),
                0.0,
            )
        )
    # Convex rectangles overlap iff no tested axis separates them. When they
    # do not overlap, the largest positive gap is a deterministic score.
    return max(separations, default=0.0)


def block_pregrasp_sweep_clearance(
    parts: Iterable[dict[str, Any]],
    target_id: str,
    closing_yaw: float,
    grasp_extent_m: float,
    pregrasp_span_m: float,
    *,
    clearance_m: float = DEFAULT_PICK_SWEEP_CLEARANCE_M,
    rotation_yaw_segments: Iterable[Any] | None = None,
    finger_midpoint_xy: list[float] | tuple[float, float] | None = None,
    grasp_midpoint_xy: list[float] | tuple[float, float] | None = None,
    finger_thickness_m: float = DEFAULT_PICK_FINGER_THICKNESS_M,
    finger_width_m: float = DEFAULT_PICK_FINGER_WIDTH_M,
) -> dict[str, Any]:
    """Check both jaw sweeps against current Block yaw-AABBs.

    ``pregrasp_span_m`` is deliberately an input so callers can use either a
    planned controller target or the aperture measured after settling.  The
    runtime Block path uses the latter immediately before descent.
    """

    materialized = sorted(
        [value for value in parts], key=lambda value: str(value.get("id"))
    )
    selected_id = str(target_id)
    targets = [
        value for value in materialized if str(value.get("id")) == selected_id
    ]
    if len(targets) != 1:
        raise ValueError(
            f"pregrasp sweep requires exactly one target {selected_id!r}"
        )
    target_xy = targets[0].get("pose", {}).get("xy")
    if not isinstance(target_xy, (list, tuple)) or len(target_xy) != 2:
        raise ValueError("pregrasp sweep target pose.xy must contain two numbers")
    point = [float(value) for value in target_xy]
    if not all(math.isfinite(value) for value in point):
        raise ValueError("pregrasp sweep target pose.xy must be finite")
    grasp_midpoint = [
        float(value)
        for value in (
            point if grasp_midpoint_xy is None else grasp_midpoint_xy
        )
    ]
    if len(grasp_midpoint) != 2 or not all(
        math.isfinite(value) for value in grasp_midpoint
    ):
        raise ValueError("pregrasp sweep grasp midpoint must be finite XY")
    midpoint = [
        float(value)
        for value in (
            point if finger_midpoint_xy is None else finger_midpoint_xy
        )
    ]
    if len(midpoint) != 2 or not all(math.isfinite(value) for value in midpoint):
        raise ValueError("pregrasp sweep finger midpoint must be finite XY")

    sweeps = parallel_jaw_finger_sweeps(
        grasp_midpoint,
        closing_yaw,
        grasp_extent_m,
        pregrasp_span_m,
        finger_thickness_m=finger_thickness_m,
        finger_width_m=finger_width_m,
        grasp_midpoint_offset_closing_m=(
            (grasp_midpoint[0] - point[0]) * math.cos(closing_yaw)
            + (grasp_midpoint[1] - point[1]) * math.sin(closing_yaw)
        ),
    )
    midpoint_correction_sweeps = _parallel_jaw_midpoint_translation_sweeps(
        point,
        midpoint,
        grasp_midpoint,
        closing_yaw,
        grasp_extent_m,
        pregrasp_span_m,
        finger_thickness_m=finger_thickness_m,
        finger_width_m=finger_width_m,
    )
    materialized_segments: list[dict[str, Any]] = []
    rotation_sweeps: list[dict[str, Any]] = []
    for segment_index, raw_segment in enumerate(rotation_yaw_segments or ()):
        if isinstance(raw_segment, dict):
            required = {"start_yaw", "end_yaw"}
            allowed = required | {
                "rotation_pivot_xy",
                "start_finger_midpoint_xy",
            }
            if not required.issubset(raw_segment) or not set(raw_segment) <= allowed:
                raise ValueError(
                    "rotation yaw segment mapping has invalid fields"
                )
            start_yaw = float(raw_segment["start_yaw"])
            end_yaw = float(raw_segment["end_yaw"])
            pivot_xy = raw_segment.get("rotation_pivot_xy", point)
            midpoint_xy = raw_segment.get(
                "start_finger_midpoint_xy",
                midpoint,
            )
        else:
            if not isinstance(raw_segment, (list, tuple)) or len(raw_segment) != 2:
                raise ValueError("rotation yaw segment must contain start and end")
            start_yaw, end_yaw = (float(value) for value in raw_segment)
            pivot_xy = point
            midpoint_xy = midpoint
        pivot_values = [float(value) for value in pivot_xy]
        midpoint_values = [float(value) for value in midpoint_xy]
        if (
            len(pivot_values) != 2
            or len(midpoint_values) != 2
            or not all(
                math.isfinite(value)
                for value in (
                    start_yaw,
                    end_yaw,
                    *pivot_values,
                    *midpoint_values,
                )
            )
        ):
            raise ValueError("rotation yaw segment geometry must be finite XY")
        materialized_segments.append(
            {
                "start_yaw": start_yaw,
                "end_yaw": end_yaw,
                "rotation_pivot_xy": pivot_values,
                "start_finger_midpoint_xy": midpoint_values,
            }
        )
        for sweep in parallel_jaw_rotation_arc_sweeps(
            grasp_midpoint,
            start_yaw,
            end_yaw,
            pregrasp_span_m,
            finger_thickness_m=finger_thickness_m,
            finger_width_m=finger_width_m,
            rotation_pivot_xy=pivot_values,
            start_finger_midpoint_xy=midpoint_values,
        ):
            sweep["segment_index"] = segment_index
            rotation_sweeps.append(sweep)
    collisions: dict[str, list[str]] = {
        str(sweep["side"]): [] for sweep in sweeps
    }
    rotation_collisions: dict[str, list[str]] = {
        str(sweep["side"]): [] for sweep in sweeps
    }
    midpoint_correction_collisions: dict[str, list[str]] = {
        str(sweep["side"]): [] for sweep in sweeps
    }
    separations: list[float] = []
    neighbor_ids: list[str] = []
    for part in materialized:
        part_id = str(part.get("id"))
        if part_id == selected_id:
            continue
        spec = part.get("spec", {})
        pose = part.get("pose", {})
        width, depth, _height = block_dimensions(spec)
        raw_xy = pose.get("xy")
        yaw = float(pose.get("yaw", 0.0))
        if not isinstance(raw_xy, (list, tuple)) or len(raw_xy) != 2:
            raise ValueError(
                f"pregrasp sweep neighbor {part_id!r} has no usable pose.xy"
            )
        xy = [float(value) for value in raw_xy]
        if not all(math.isfinite(value) for value in (*xy, yaw)):
            raise ValueError(
                f"pregrasp sweep neighbor {part_id!r} pose is non-finite"
            )
        cosine = abs(math.cos(yaw))
        sine = abs(math.sin(yaw))
        half_x = cosine * width / 2.0 + sine * depth / 2.0
        half_y = sine * width / 2.0 + cosine * depth / 2.0
        bounds = (
            xy[0] - half_x,
            xy[0] + half_x,
            xy[1] - half_y,
            xy[1] + half_y,
        )
        neighbor_ids.append(part_id)
        for sweep in sweeps:
            separation = finger_sweep_aabb_separation(
                sweep,
                bounds,
                clearance_m=clearance_m,
            )
            separations.append(separation)
            if separation <= 1.0e-12:
                collisions[str(sweep["side"])].append(part_id)
        for sweep in rotation_sweeps:
            separation = finger_sweep_aabb_separation(
                sweep,
                bounds,
                clearance_m=clearance_m,
            )
            separations.append(separation)
            if separation <= 1.0e-12:
                rotation_collisions[str(sweep["side"])].append(part_id)
        for sweep in midpoint_correction_sweeps:
            separation = finger_sweep_aabb_separation(
                sweep,
                bounds,
                clearance_m=clearance_m,
            )
            separations.append(separation)
            if separation <= 1.0e-12:
                midpoint_correction_collisions[
                    str(sweep["side"])
                ].append(part_id)
    combined_collisions = {
        side: sorted(
            set(collisions[side])
            | set(rotation_collisions[side])
            | set(midpoint_correction_collisions[side])
        )
        for side in collisions
    }
    colliding_ids = sorted(
        {
            part_id
            for values in combined_collisions.values()
            for part_id in values
        }
    )
    minimum = min(separations, default=math.inf)
    return {
        "clear": not colliding_ids,
        "target_id": selected_id,
        "target_xy": point,
        "grasp_midpoint_xy": grasp_midpoint,
        "finger_midpoint_xy": midpoint,
        "closing_yaw": float(closing_yaw),
        "grasp_extent_m": float(grasp_extent_m),
        "pregrasp_span_m": float(pregrasp_span_m),
        "sweep_clearance_m": float(clearance_m),
        "finger_sweeps": copy.deepcopy(sweeps),
        "midpoint_correction_sweeps": copy.deepcopy(
            midpoint_correction_sweeps
        ),
        "rotation_yaw_segments": copy.deepcopy(materialized_segments),
        "rotation_arc_sweeps": copy.deepcopy(rotation_sweeps),
        "neighbor_ids_checked": neighbor_ids,
        "collisions_by_side": combined_collisions,
        "descent_closure_collisions_by_side": collisions,
        "midpoint_correction_collisions_by_side": (
            midpoint_correction_collisions
        ),
        "rotation_arc_collisions_by_side": rotation_collisions,
        "colliding_neighbor_ids": colliding_ids,
        "minimum_neighbor_separation_m": (
            None if not math.isfinite(minimum) else minimum
        ),
        "total_neighbor_separation_m": float(sum(separations)),
    }


def grasp_pose_for_object(
    spec: dict[str, Any],
    pose: dict[str, Any],
    *,
    finger_span_m: float = DEFAULT_GRIPPER_FINGER_SPAN_M,
    span_margin_m: float = DEFAULT_GRASP_SPAN_MARGIN_M,
) -> dict[str, Any]:
    """Return a top-down antipodal plan for a supported rigid object."""

    kind = str(spec.get("kind"))
    if kind not in PICK_PLACE_KINDS:
        raise ValueError(f"unsupported gripper object kind: {kind!r}")
    xy = pose.get("xy")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2:
        raise ValueError("object pose.xy must contain two numbers")
    yaw = float(pose.get("yaw", 0.0))
    if not all(math.isfinite(float(value)) for value in (*xy, yaw)):
        raise ValueError("object pose values must be finite")

    finger_span = float(finger_span_m)
    span_margin = float(span_margin_m)
    if (
        not math.isfinite(finger_span)
        or finger_span <= 0.0
        or not math.isfinite(span_margin)
        or span_margin < 0.0
    ):
        raise ValueError("finger span must be positive and span margin non-negative")

    bbox = spec.get("asset_bbox_m")
    center_offset = [0.0, 0.0, 0.0]
    if bbox is not None:
        if not isinstance(bbox, dict):
            raise ValueError("asset_bbox_m must be a mapping")

        def bbox_side(name: str) -> tuple[float, float, float]:
            raw = bbox.get(name)
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError(f"asset_bbox_m.{name} must contain three numbers")
            values = tuple(float(value) for value in raw)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"asset_bbox_m.{name} must contain finite numbers"
                )
            return values

        scale = float(spec.get("asset_scale", 1.0))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("asset_scale must be finite and positive")
        low = tuple(value * scale for value in bbox_side("min"))
        high = tuple(value * scale for value in bbox_side("max"))
        dimensions = tuple(right - left for left, right in zip(low, high))
        if any(value <= 0.0 for value in dimensions):
            raise ValueError("asset_bbox_m must have three positive dimensions")
        width, depth, height = dimensions
        center_offset = [
            (low[0] + high[0]) / 2.0,
            (low[1] + high[1]) / 2.0,
            height / 2.0,
        ]
        if width <= depth:
            closing_yaw = yaw
            minor_extent = width
        else:
            closing_yaw = yaw + math.pi / 2.0
            minor_extent = depth
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        grasp_xy = [
            float(xy[0]) + cosine * center_offset[0] - sine * center_offset[1],
            float(xy[1]) + sine * center_offset[0] + cosine * center_offset[1],
        ]
        graspable = finger_span > minor_extent + span_margin
        shape = "box"
    elif kind == "Block":
        width, depth, height = block_dimensions(spec)
        if width <= depth:
            closing_yaw = yaw
            minor_extent = width
        else:
            closing_yaw = yaw + math.pi / 2.0
            minor_extent = depth
        graspable = finger_span > minor_extent + span_margin
        shape = "box"
    elif kind == "Token":
        radius = float(spec.get("radius", 0.020))
        height = float(spec.get("thickness", 0.007))
        minor_extent = 2.0 * radius
        closing_yaw = yaw
        shape = "cylinder"
    else:
        radius = float(spec.get("radius", 0.024))
        height = float(spec.get("bezel_height", 0.010)) + float(
            spec.get("cap_height", 0.007)
        )
        minor_extent = 2.0 * radius
        closing_yaw = yaw
        shape = "cylinder"
    if bbox is None:
        center_offset[2] = height / 2.0
        grasp_xy = [float(xy[0]), float(xy[1])]
        if kind != "Block":
            graspable = True
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (minor_extent, height)
    ):
        raise ValueError("object grasp dimensions must be finite and positive")
    result = {
        "xy": grasp_xy,
        "closing_yaw": normalize_antipodal_yaw(closing_yaw),
        "minor_extent": float(minor_extent),
        "height": float(height),
        "shape": shape,
    }
    if bbox is not None or kind == "Block":
        result.update(
            {
                "finger_span_m": finger_span,
                "span_margin_m": span_margin,
                "graspable": graspable,
            }
        )
        if bbox is not None:
            result.update(
                {
                    "center_offset_m": [
                        float(value) for value in center_offset
                    ],
                    "grasp_height_m": float(center_offset[2]),
                }
            )
        if not graspable:
            result["ungraspable_reason"] = (
                "minor_extent_exceeds_finger_span"
            )
    return result


def carry_eef_height(
    *,
    hover_z: float,
    resting_top_z: float,
    hang_distance: float,
    clearance: float,
) -> float:
    """Compute an EE carry plane from the realized friction-grasp geometry."""

    values = tuple(float(value) for value in (hover_z, resting_top_z, hang_distance, clearance))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("carry-plane inputs must be finite")
    if hang_distance < 0.0 or clearance < 0.0:
        raise ValueError("hang distance and clearance must be non-negative")
    return max(hover_z, resting_top_z + hang_distance + clearance)


def error_distribution(errors: Iterable[float]) -> dict[str, float | int | None]:
    """Return a JSON-safe descriptive summary without implying uncertainty."""

    values = np.asarray([float(value) for value in errors], dtype=float)
    if values.size == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "p95": None,
        }
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("placement errors must be finite and non-negative")
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
    }


__all__ = [
    "DEFAULT_GRASP_SPAN_MARGIN_M",
    "DEFAULT_GRIPPER_FINGER_SPAN_M",
    "DEFAULT_PICK_SWEEP_CLEARANCE_M",
    "DEFAULT_PICK_FINGER_THICKNESS_M",
    "DEFAULT_PICK_FINGER_WIDTH_M",
    "DEFAULT_PREGRASP_CONTROL_STEP_M",
    "DEFAULT_PREGRASP_EXTRA_SPAN_M",
    "DEFAULT_PREGRASP_WIDTH_SLACK_M",
    "DEFAULT_SETTLE_STABLE_STEPS",
    "DEFAULT_SETTLE_POSITION_DELTA_M",
    "DEFAULT_SETTLE_ORIENTATION_DELTA_RAD",
    "DEFAULT_SETTLE_LINEAR_SPEED_M_S",
    "DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S",
    "PoseRestTracker",
    "GripperOscEventDetector",
    "PICK_PLACE_KINDS",
    "antipodal_yaw_error",
    "block_pregrasp_sweep_clearance",
    "carry_eef_height",
    "error_distribution",
    "finger_sweep_aabb_separation",
    "grasp_pose_for_object",
    'measure_released_receptacle_assignment',
    'nearest_open_receptacle',
    'nearest_pick_obj',
    "normalize_antipodal_yaw",
    "parallel_jaw_finger_sweeps",
    "parallel_jaw_rotation_arc_sweeps",
    "pick_place_event",
    "pick_place_state",
    "pregrasp_closure_geometry",
    "pregrasp_width_acceptance",
    "validate_pick_place_action",
]


def legacy_token_resting_on_table(obj: dict[str, Any], held_obj: str | None) -> bool:
    """Rest for the archived Token gripper/demo components, not native Organize.

    Preserve the original shared detector limits. Current OrganizeEnv and its
    evaluator use their separate released half-second native-state criterion.
    """
    from .receptacle_geometry import MAX_ORGANIZE_REST_HEIGHT_M
    values = [float(obj["pose"]["z"]), float(obj["linear_speed_m_s"]),
              float(obj["angular_speed_rad_s"])]
    if not all(math.isfinite(value) for value in values) or min(values[1:]) < 0:
        raise ValueError("organize rest measurements must be finite with nonnegative speeds")
    stable_ticks = obj["rest_stable_ticks"]
    if type(stable_ticks) is not int or stable_ticks < 0:
        raise ValueError("organize rest requires a nonnegative integer stable-tick count")
    return (stable_ticks >= DEFAULT_SETTLE_STABLE_STEPS
            and str(obj["id"]) != held_obj and not bool(obj.get("held", False))
            and values[0] <= MAX_ORGANIZE_REST_HEIGHT_M
            and values[1] <= DEFAULT_SETTLE_LINEAR_SPEED_M_S
            and values[2] <= DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S)

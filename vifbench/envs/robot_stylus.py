"""Welded-stylus robosuite execution for the stylus tracing contract (winding_trace)."""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.core.scene import Scene, canonicalize

from .robot import (
    DEMO_MAX_EE_SPEED,
    TABLE_TOP_Z,
    RobotTabletopEnv,
    _min_jerk,
    _part_height,
)
from .rendering import DEFAULT_SUPERSAMPLE
from .tabletop import Trajectory, footprint_radius


STYLUS_RADIUS = 0.0035
STYLUS_SHAFT_START = 0.015
STYLUS_SHAFT_END = 0.135
STYLUS_TIP_OFFSET = STYLUS_SHAFT_END + STYLUS_RADIUS
STYLUS_BODY_NAME = "vif_stylus"
STYLUS_GEOM_NAME = "vif_stylus_geom"
STYLUS_TIP_SITE = "vif_stylus_tip"
STYLUS_PEN_TARGET_Z = TABLE_TOP_Z + 0.0045
STYLUS_WAYPOINT_SETTLE_STEPS = 16
STYLUS_DEMO_GOTO_SETTLE_MAX = 16
STYLUS_FINAL_VISIT_SAMPLE_SETTLE_STEPS = 32
OSC_PEN_DOWN_THRESHOLD = 0.5
OSC_PEN_UP_THRESHOLD = 0.3


def stylus_command_transition(
    active: bool,
    command: float,
) -> tuple[bool, str | None]:
    """Advance the raw-OSC pen latch with an explicit deadband."""

    if not isinstance(active, (bool, np.bool_)):
        raise TypeError("active must be boolean")
    value = float(command)
    if not math.isfinite(value):
        raise ValueError("pen command must be finite")
    if not bool(active) and value > OSC_PEN_DOWN_THRESHOLD:
        return True, "down"
    if bool(active) and value < OSC_PEN_UP_THRESHOLD:
        return False, "up"
    return bool(active), None


def append_stylus(robot_model: Any) -> None:
    """Weld one capsule stylus to a Panda or Sawyer grip-site body."""

    from robosuite.utils.mjcf_utils import array_to_string

    if robot_model.worldbody.find(f".//site[@name='{STYLUS_TIP_SITE}']") is not None:
        return
    grip_body: ET.Element | None = None
    for body in robot_model.worldbody.iter("body"):
        if any(
            str(site.get("name", "")).endswith("grip_site")
            for site in body.findall("site")
        ):
            grip_body = body
            break
    if grip_body is None:
        raise RuntimeError("robot gripper exposes no named grip_site body")

    stylus = ET.SubElement(grip_body, "body", name=STYLUS_BODY_NAME)
    ET.SubElement(
        stylus,
        "geom",
        name=STYLUS_GEOM_NAME,
        type="capsule",
        fromto=array_to_string(
            [0.0, 0.0, STYLUS_SHAFT_START, 0.0, 0.0, STYLUS_SHAFT_END]
        ),
        size=array_to_string([STYLUS_RADIUS]),
        rgba="0.08 0.08 0.10 1",
        mass="0.025",
        friction="0.8 0.004 0.0001",
        solref="0.004 1",
        solimp="0.98 0.997 0.0003",
        contype="2",
        conaffinity="2",
        group="1",
    )
    ET.SubElement(
        stylus,
        "site",
        name=STYLUS_TIP_SITE,
        type="sphere",
        pos=array_to_string([0.0, 0.0, STYLUS_TIP_OFFSET]),
        size="0.0022",
        rgba="0.10 0.10 0.12 1",
        group="1",
    )


def stylus_hover_z(scene: Scene) -> float:
    """Return the same obstacle-clearing hover plane used by the robot env."""

    return TABLE_TOP_Z + max(_part_height(spec) for spec, _ in scene.parts) + 0.060


def stylus_surface_target_z(scene: Scene, xy: np.ndarray) -> float:
    """Return the calibrated contact plane under one requested tip point."""

    point = np.asarray(xy, dtype=float)
    target = STYLUS_PEN_TARGET_Z
    for spec, pose in scene.parts:
        if spec["kind"] != "LatchedPanel":
            continue
        center = np.asarray(pose["xy"], dtype=float)
        if float(np.linalg.norm(point - center)) > footprint_radius(spec):
            continue
        # The route crosses the broad plate surface; narrow corner posts
        # contribute to overhead clearance but not the center contact z.
        plate_top = TABLE_TOP_Z + 0.003 + float(spec.get("thickness", 0.010))
        target = max(target, plate_top - 0.001)
    return float(target)


def stylus_panel_crossing(
    scene: Scene, start: np.ndarray, end: np.ndarray
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
] | None:
    """Return padded entry/exit points for the first crossed physical panel."""

    segment = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    length_sq = float(segment @ segment)
    if length_sq <= 1e-16:
        return None
    for spec, pose in scene.parts:
        if spec["kind"] != "LatchedPanel":
            continue
        center = np.asarray(pose["xy"], dtype=float)
        surface_radius = footprint_radius(spec)
        radius = surface_radius + STYLUS_RADIUS + 0.003
        relative = np.asarray(start, dtype=float) - center
        linear = float(2.0 * relative @ segment)

        def interval(selected_radius: float) -> tuple[float, float] | None:
            discriminant = float(
                linear**2
                - 4.0
                * length_sq
                * (relative @ relative - selected_radius**2)
            )
            if discriminant < 0.0:
                return None
            root = math.sqrt(discriminant)
            first = float((-linear - root) / (2.0 * length_sq))
            second = float((-linear + root) / (2.0 * length_sq))
            lower = max(0.0, min(first, second))
            upper = min(1.0, max(first, second))
            if lower > upper or upper < 0.0 or lower > 1.0:
                return None
            return lower, upper

        padded = interval(radius)
        surface = interval(surface_radius)
        if padded is None or surface is None:
            continue
        entry = np.asarray(start, dtype=float) + padded[0] * segment
        surface_entry = np.asarray(start, dtype=float) + surface[0] * segment
        surface_exit = np.asarray(start, dtype=float) + surface[1] * segment
        exit_point = np.asarray(start, dtype=float) + padded[1] * segment
        plate_top = TABLE_TOP_Z + 0.003 + float(spec.get("thickness", 0.010))
        return (
            entry,
            surface_entry,
            surface_exit,
            exit_point,
            plate_top - 0.001,
            TABLE_TOP_Z + _part_height(spec) + 0.012,
        )
    return None


def stylus_timed_surface_targets(
    scene: Scene, start: np.ndarray, destination: np.ndarray
) -> list[np.ndarray]:
    """Expand a 2-D scripted leg into its collision-clearing 3-D targets."""

    crossing = stylus_panel_crossing(scene, start, destination)
    if crossing is None:
        return [
            np.asarray(
                [
                    destination[0],
                    destination[1],
                    stylus_surface_target_z(scene, destination),
                ]
            )
        ]
    entry, surface_entry, surface_exit, exit_point, top_z, clearance_z = crossing
    targets: list[np.ndarray] = []

    def add(xy: np.ndarray, z: float) -> None:
        value = np.asarray([xy[0], xy[1], z], dtype=float)
        if not targets or not np.allclose(value, targets[-1], atol=1e-12, rtol=0.0):
            targets.append(value)

    if float(np.linalg.norm(entry - start)) > 1e-9:
        add(entry, STYLUS_PEN_TARGET_Z)
    add(entry, clearance_z)
    add(surface_entry, clearance_z)
    add(surface_exit, clearance_z)
    if float(np.linalg.norm(exit_point - destination)) <= 1e-9:
        add(destination, top_z)
        return targets
    add(exit_point, clearance_z)
    add(exit_point, STYLUS_PEN_TARGET_Z)
    if float(np.linalg.norm(destination - exit_point)) > 1e-9:
        add(destination, STYLUS_PEN_TARGET_Z)
    return targets


def stylus_demo_minimum_steps(
    scene: Scene,
    start: np.ndarray,
    target: np.ndarray,
    *,
    pen: str,
    dt: float,
    max_speed: float = 0.30,
) -> int:
    """Minimum control steps for a timestamped scripted stylus leg."""

    first = np.asarray(start, dtype=float)
    destination = np.asarray(target, dtype=float)
    if pen == "down":
        targets = stylus_timed_surface_targets(scene, first, destination)
        previous = np.asarray(
            [first[0], first[1], stylus_surface_target_z(scene, first)],
            dtype=float,
        )
    elif pen == "up":
        hover_z = stylus_hover_z(scene)
        targets = [np.asarray([destination[0], destination[1], hover_z])]
        previous = np.asarray([first[0], first[1], hover_z], dtype=float)
    else:
        raise ValueError("pen must be 'up' or 'down'")
    minimum_steps = 0
    for value in targets:
        distance = float(np.linalg.norm(value - previous))
        if distance > 1e-12:
            minimum_steps += max(
                1,
                int(math.ceil(distance / (max_speed * dt) - 1e-12)),
            )
        previous = value
    return minimum_steps


def _allocate_stylus_goto_steps(
    distances: list[float],
    control_steps: int,
    *,
    dt: float,
    settle_cap: int = STYLUS_DEMO_GOTO_SETTLE_MAX,
) -> list[tuple[int, int]]:
    """Split fixed demo leg budgets into travel steps and capped settles."""

    if control_steps <= 0:
        raise ValueError("timed goto requires positive control_steps")
    if settle_cap < 0:
        raise ValueError("settle_cap must be non-negative")
    nonempty = [
        index
        for index, value in enumerate(distances)
        if float(value) > 1e-12
    ]
    if not nonempty:
        return [(0, 0) for _ in distances]
    minimum_travel = [0 for _ in distances]
    for index in nonempty:
        minimum_travel[index] = max(
            1,
            int(
                math.ceil(
                    float(distances[index]) / (DEMO_MAX_EE_SPEED * dt) - 1e-12
                )
            ),
        )
    minimum_total = sum(minimum_travel)
    if control_steps < minimum_total:
        raise RuntimeError(
            "timed stylus goto has fewer control steps than physical legs: "
            f"{control_steps} < {minimum_total}"
        )

    travel = minimum_travel.copy()
    settle = [0 for _ in distances]
    remaining = control_steps - minimum_total
    while remaining > 0 and any(settle[index] < settle_cap for index in nonempty):
        progressed = False
        for index in nonempty:
            if remaining <= 0:
                break
            if settle[index] >= settle_cap:
                continue
            settle[index] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            break

    if remaining > 0:
        distance_sum = sum(float(distances[index]) for index in nonempty)
        raw = [
            remaining * float(distances[index]) / distance_sum
            if index in nonempty
            else 0.0
            for index in range(len(distances))
        ]
        for index in nonempty:
            extra = int(math.floor(raw[index]))
            travel[index] += extra
            remaining -= extra
        while remaining > 0:
            index = max(
                nonempty,
                key=lambda item: raw[item] - math.floor(raw[item]),
            )
            travel[index] += 1
            raw[index] = math.floor(raw[index])
            remaining -= 1

    return list(zip(travel, settle))


class RobotStylusEnv(RobotTabletopEnv):
    """Robot execution skin with the exact Stage-1 stylus action/schema dialect."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_contract = "channel7_pen_hysteresis_trace_v1"

    def __init__(
        self,
        *,
        seed: int = 0,
        robot: str = "Panda",
        camera_width: int | None = None,
        camera_height: int | None = None,
        control_freq: int = 20,
        max_command_step: float = 0.030,
        max_ee_step: float = 0.030,
        position_tolerance: float = 0.004,
        contact_height_threshold: float = 0.006,
        hold_speed_threshold: float = 0.012,
        hold_min_duration: float = 0.3,
        trail_capacity: int = 0,
        supersample: int = DEFAULT_SUPERSAMPLE,
    ) -> None:
        for name, value in (
            ("contact_height_threshold", contact_height_threshold),
            ("hold_speed_threshold", hold_speed_threshold),
            ("hold_min_duration", hold_min_duration),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        super().__init__(
            seed=seed,
            robot=robot,
            camera_width=camera_width,
            camera_height=camera_height,
            control_freq=control_freq,
            motion_speed=0.12,
            max_command_step=max_command_step,
            max_ee_step=max_ee_step,
            position_tolerance=position_tolerance,
            translation_gain=4.0,
            robot_model_hook=append_stylus,
            tip_site_name=STYLUS_TIP_SITE,
            tip_geom_name=STYLUS_GEOM_NAME,
            trail_capacity=trail_capacity,
            supersample=supersample,
        )
        self.contact_height_threshold = float(contact_height_threshold)
        self.hold_speed_threshold = float(hold_speed_threshold)
        self.hold_min_duration = float(hold_min_duration)
        # The calibrated reference stays clear of lateral Coulomb stick-slip
        # while its realized control-rate samples remain inside the 6 mm rule.
        self.pen_target_z = STYLUS_PEN_TARGET_Z
        self._pen_command = "up"
        self._trail_sample_count = 0
        self._osc_pen_command_active = False

    def reset(self, scene: Scene) -> dict[str, Any]:
        self._pen_command = "up"
        self._trail_sample_count = 0
        self._osc_pen_command_active = False
        super().reset(scene)
        actual = self._eef_pos()
        self._tool_xy = actual[:2].copy()
        self._trajectory = Trajectory(
            times=[0.0],
            tool_xy=[self._tool_xy.tolist()],
            tool_extra={
                "pen": ["up"],
                "pen_command": ["up"],
                "tip_z": [float(actual[2])],
                "tip_contact": [bool(self._tip_contact())],
                "qpos": [self._qpos()],
            },
        )
        return self.state()

    def _set_scripted_aux_action(self, action: np.ndarray) -> None:
        """Encode the dialect pen state in channel 7 for action-only replay."""

        if action.size > 6:
            action[6:] = 1.0 if self._pen_command == "down" else -1.0

    def _before_public_osc_step(self, command: np.ndarray) -> None:
        active, transition = stylus_command_transition(
            self._osc_pen_command_active,
            float(command[6]),
        )
        self._osc_pen_command_active = active
        if transition is None:
            return
        self._pen_command = transition
        self._trajectory.events.append(
            {
                "kind": f"pen_{transition}",
                "t": float(self._trajectory.times[-1]),
                "xy": self._eef_pos()[:2].tolist(),
            }
        )

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if isinstance(action, dict) and set(action) == {"osc"}:
            return super().step(action)
        self._require_reset()
        if not isinstance(action, dict):
            raise TypeError("action must be a dictionary")
        if set(action) == {"pen"}:
            if action["pen"] not in ("down", "up"):
                raise ValueError("action.pen must be 'down' or 'up'")
            clean = canonicalize(action, "action")
            started = self._sim_time
            self._set_pen(str(clean["pen"]))
            self._trajectory.actions.append(clean)
            self._trajectory.events.append(
                {
                    "kind": f"pen_{self._pen_command}",
                    "t": float(self._trajectory.times[-1]),
                    "xy": self._tool_xy.tolist(),
                }
            )
            return self.state(), False, {"elapsed": self._sim_time - started}

        if set(action) != {"goto", "speed"}:
            raise ValueError(
                "stylus action must be {'pen': ...} or {'goto': [x,y], 'speed': s}"
            )
        clean = canonicalize(action, "action")
        point = clean["goto"]
        speed = clean["speed"]
        if not isinstance(point, list) or len(point) != 2 or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in point
        ):
            raise ValueError("goto must contain two numbers")
        if (
            not isinstance(speed, (int, float))
            or isinstance(speed, bool)
            or not math.isfinite(speed)
            or speed <= 0.0
        ):
            raise ValueError("speed must be a finite positive number")
        target = np.asarray(point, dtype=float)
        if not np.isfinite(target).all():
            raise ValueError("goto must contain finite numbers")

        start = self._tool_xy.copy()
        distance = float(np.linalg.norm(target - start))
        started = self._sim_time
        commanded_down = self._pen_command == "down"
        if commanded_down:
            self._move_surface_segment(
                target,
                record_samples=True,
                settle_steps=STYLUS_WAYPOINT_SETTLE_STEPS,
                motion_speed=float(speed),
            )
        else:
            self._move_segment(
                np.asarray([target[0], target[1], self.hover_z], dtype=float),
                record_samples=True,
                settle_steps=12,
                motion_speed=float(speed),
            )
        self._commanded_tool_xy = target.copy()
        self._tool_xy = self._eef_pos()[:2]
        self._trajectory.actions.append(clean)
        return self.state(), False, {
            "elapsed": self._sim_time - started,
            "distance": distance,
        }

    def hold(self, duration: float) -> None:
        """Accumulate the requested evaluator-recognizable low-speed hold."""

        self._require_reset()
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not math.isfinite(duration)
            or duration <= 0.0
        ):
            raise ValueError("duration must be a finite positive number")
        position = self._eef_pos()
        target = np.asarray(
            [
                position[0],
                position[1],
                self._surface_target_z(position[:2])
                if self._pen_command == "down"
                else self.hover_z,
            ],
            dtype=float,
        )
        required_steps = max(1, int(math.ceil(float(duration) / self.dt - 1e-12)))
        qualified_duration = 0.0
        current_start: float | None = None
        for _ in range(required_steps + 80):
            self._servo_once(target, record_samples=True)
            first = np.asarray(self._trajectory.tool_xy[-2], dtype=float)
            second = np.asarray(self._trajectory.tool_xy[-1], dtype=float)
            realized_down = self._trajectory.tool_extra["pen"][-1] == "down"
            speed = float(np.linalg.norm(second - first) / self.dt)
            if realized_down and speed < self.hold_speed_threshold:
                if current_start is None:
                    current_start = float(self._trajectory.times[-2])
            else:
                if current_start is not None:
                    segment_duration = float(
                        self._trajectory.times[-2] - current_start
                    )
                    if segment_duration >= self.hold_min_duration:
                        qualified_duration += segment_duration
                current_start = None
            current_duration = (
                float(self._trajectory.times[-1] - current_start)
                if current_start is not None
                else 0.0
            )
            detected = qualified_duration + (
                current_duration
                if current_duration >= self.hold_min_duration
                else 0.0
            )
            if detected + 1e-12 >= float(duration):
                return
        raise PhysicalActionIncompletableError(
            "stylus failed to stabilize for the requested hold"
        )

    def _set_pen(self, pen: str) -> None:
        self._pen_command = pen
        position = self._eef_pos()
        target = np.asarray(
            [
                self._commanded_tool_xy[0],
                self._commanded_tool_xy[1],
                self._surface_target_z(self._commanded_tool_xy)
                if pen == "down"
                else self.hover_z,
            ],
            dtype=float,
        )
        if pen == "up":
            self._move_segment(
                target,
                record_samples=True,
                settle_steps=6,
                motion_speed=0.10,
            )
            self._tool_xy = self._eef_pos()[:2]
            return

        distance = abs(float(target[2] - position[2]))
        steps = max(2, int(math.ceil(distance / (0.10 * self.dt))))
        for index in range(1, steps + 1):
            desired = position + _min_jerk(index / steps) * (target - position)
            self._servo_once(desired, record_samples=True)
            if self._tip_engaged():
                for _ in range(4):
                    self._servo_once(target, record_samples=True)
                self._tool_xy = self._eef_pos()[:2]
                return
        for _ in range(6):
            self._servo_once(target, record_samples=True)
            if self._tip_engaged():
                for _ in range(4):
                    self._servo_once(target, record_samples=True)
                self._tool_xy = self._eef_pos()[:2]
                return
        raise PhysicalActionIncompletableError(
            "stylus failed to reach a tabletop surface or the pen-down height threshold"
        )

    def _tip_engaged(
        self,
        *,
        commanded_down: bool | None = None,
        contact: bool | None = None,
    ) -> bool:
        command = (
            self._pen_command == "down"
            if commanded_down is None
            else bool(commanded_down)
        )
        actual_contact = self._tip_contact() if contact is None else bool(contact)
        position = self._eef_pos()
        within_threshold = (
            float(position[2] - self._contact_plane_z(position[:2]))
            <= self.contact_height_threshold
        )
        return actual_contact or (command and within_threshold)

    def _contact_plane_z(self, xy: np.ndarray) -> float:
        assert self.scene is not None
        point = np.asarray(xy, dtype=float)
        plane = TABLE_TOP_Z
        for spec, pose in self.scene.parts:
            if spec["kind"] != "LatchedPanel":
                continue
            center = np.asarray(pose["xy"], dtype=float)
            if float(np.linalg.norm(point - center)) <= footprint_radius(spec):
                plane = max(
                    plane,
                    TABLE_TOP_Z + 0.003 + float(spec.get("thickness", 0.010)),
                )
        return float(plane)

    def _move_surface_segment(
        self,
        target_xy: np.ndarray,
        *,
        record_samples: bool,
        settle_steps: int,
        motion_speed: float | None = None,
        control_steps: int | None = None,
    ) -> None:
        """Trace on the board, lifting locally over a physical panel crossing."""

        start_xy = self._eef_pos()[:2]
        destination = np.asarray(target_xy, dtype=float)
        speed = self.motion_speed if motion_speed is None else float(motion_speed)
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError("motion_speed must be finite and positive")
        if control_steps is not None and control_steps <= 0:
            raise ValueError("control_steps must be positive")
        crossing = self._panel_crossing(start_xy, destination)
        if crossing is None or control_steps is not None:
            target_z = self._surface_target_z(destination)
            self._move_segment(
                np.asarray([destination[0], destination[1], target_z]),
                record_samples=record_samples,
                settle_steps=settle_steps,
                control_steps=control_steps,
                motion_speed=speed,
                linear_blend=1.0,
            )
            return

        entry, surface_entry, surface_exit, exit_point, top_z, clearance_z = crossing
        if float(np.linalg.norm(entry - start_xy)) > 1e-9:
            self._move_segment(
                np.asarray([entry[0], entry[1], self.pen_target_z]),
                record_samples=record_samples,
                settle_steps=12,
                motion_speed=speed,
                linear_blend=1.0,
            )
        self._move_segment(
            np.asarray([entry[0], entry[1], clearance_z]),
            record_samples=record_samples,
            settle_steps=4,
            motion_speed=0.10,
        )
        self._move_segment(
            np.asarray([surface_entry[0], surface_entry[1], clearance_z]),
            record_samples=record_samples,
            settle_steps=2,
            motion_speed=speed,
            linear_blend=1.0,
        )
        self._move_segment(
            np.asarray([surface_exit[0], surface_exit[1], clearance_z]),
            record_samples=record_samples,
            settle_steps=(
                12
                if float(np.linalg.norm(exit_point - destination)) <= 1e-9
                else 2
            ),
            motion_speed=speed,
            linear_blend=1.0,
        )
        if float(np.linalg.norm(exit_point - destination)) <= 1e-9:
            self._move_segment(
                np.asarray([destination[0], destination[1], top_z]),
                record_samples=record_samples,
                settle_steps=12,
                motion_speed=0.10,
            )
            return
        if float(np.linalg.norm(exit_point - surface_exit)) > 1e-9:
            self._move_segment(
                np.asarray([exit_point[0], exit_point[1], clearance_z]),
                record_samples=record_samples,
                settle_steps=2,
                motion_speed=speed,
                linear_blend=1.0,
            )
            self._move_segment(
                np.asarray([exit_point[0], exit_point[1], self.pen_target_z]),
                record_samples=record_samples,
                settle_steps=6,
                motion_speed=0.10,
            )
        if float(np.linalg.norm(destination - exit_point)) > 1e-9:
            self._move_segment(
                np.asarray([destination[0], destination[1], self.pen_target_z]),
                record_samples=record_samples,
                settle_steps=settle_steps,
                motion_speed=speed,
                linear_blend=1.0,
            )

    def _ensure_pen_down_sample_inside(
        self, target_xy: np.ndarray, radius: float
    ) -> None:
        """Record a final down sample strictly inside one visit radius."""

        point = np.asarray(target_xy, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("target_xy must be a finite 2-D point")
        if (
            not isinstance(radius, (int, float))
            or isinstance(radius, bool)
            or not math.isfinite(radius)
            or radius <= 0.0
        ):
            raise ValueError("radius must be finite and positive")
        if self._pen_command != "down":
            raise RuntimeError("final visit sample requires the pen command down")

        target = np.asarray(
            [point[0], point[1], self._surface_target_z(point)],
            dtype=float,
        )

        def latest_sample_inside() -> bool:
            pen = self._trajectory.tool_extra.get("pen", [])
            if not pen or pen[-1] != "down":
                return False
            xy = np.asarray(self._trajectory.tool_xy[-1], dtype=float)
            return float(np.linalg.norm(xy - point)) < float(radius)

        if latest_sample_inside():
            return
        for _ in range(STYLUS_FINAL_VISIT_SAMPLE_SETTLE_STEPS):
            self._servo_once(target, record_samples=True)
            if latest_sample_inside():
                return
        raise PhysicalActionIncompletableError(
            "stylus failed to record a pen-down sample inside the final landmark radius"
        )

    def _surface_target_z(self, xy: np.ndarray) -> float:
        """Reference the panel top only when the requested xy is on a panel."""

        assert self.scene is not None
        return stylus_surface_target_z(self.scene, xy)

    def _panel_crossing(
        self, start: np.ndarray, end: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
    ] | None:
        """Return padded entry/exit points for the first crossed physical panel."""

        assert self.scene is not None
        return stylus_panel_crossing(self.scene, start, end)

    def _tip_contact(self) -> bool:
        self._require_backend()
        assert self._backend is not None
        sim = self._backend.sim
        tip_id = self._backend.vif_tip_geom_id
        surface_ids = {
            self._backend.vif_table_geom_id,
            *self._backend.vif_part_geom_ids.keys(),
        }
        for index in range(int(sim.data.ncon)):
            contact = sim.data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            if tip_id in (first, second) and (
                second if first == tip_id else first
            ) in surface_ids and float(contact.dist) <= 1e-6:
                return True
        return False

    def _append_control_trajectory_sample(self) -> None:
        position = self._eef_pos()
        contact = self._tip_contact()
        engaged = self._tip_engaged(contact=contact)
        pen = "down" if engaged else "up"
        self._tool_xy = position[:2].copy()
        self._trajectory.times.append(float(self._sim_time))
        self._trajectory.tool_xy.append(self._tool_xy.tolist())
        self._trajectory.tool_extra.setdefault("pen", []).append(pen)
        self._trajectory.tool_extra.setdefault("pen_command", []).append(
            self._pen_command
        )
        self._trajectory.tool_extra.setdefault("tip_z", []).append(
            float(position[2])
        )
        self._trajectory.tool_extra.setdefault("tip_contact", []).append(
            bool(contact)
        )
        self._trajectory.tool_extra.setdefault("qpos", []).append(self._qpos())
        if engaged:
            self._reveal_trail_point(position[:2])

    def _reveal_trail_point(self, xy: np.ndarray) -> None:
        assert self._backend is not None
        ids = self._backend.vif_trail_geom_ids
        if self._trail_sample_count < len(ids):
            geom_id = ids[self._trail_sample_count]
            self._backend.sim.model.geom_pos[geom_id] = [
                float(xy[0]),
                float(xy[1]),
                TABLE_TOP_Z + 0.003,
            ]
        self._trail_sample_count += 1

    def _demo_goto(self, target: np.ndarray, control_steps: int) -> None:
        if control_steps <= 0:
            raise ValueError("timed goto requires positive control_steps")
        point = np.asarray(target, dtype=float)
        commanded_down = self._pen_command == "down"
        if commanded_down:
            targets = self._timed_surface_targets(
                self._commanded_tool_xy, point
            )
        else:
            targets = [np.asarray([point[0], point[1], self.hover_z])]
        start = self._eef_pos()
        distances: list[float] = []
        previous = start
        for destination in targets:
            distance = float(np.linalg.norm(destination - previous))
            distances.append(distance)
            previous = destination
        nonempty = [
            index for index, value in enumerate(distances) if value > 1e-12
        ]
        if not nonempty:
            self._hold(control_steps * self.dt, record_samples=True)
            self._commanded_tool_xy = point.copy()
            self._tool_xy = self._eef_pos()[:2]
            return
        allocations = _allocate_stylus_goto_steps(
            distances,
            control_steps,
            dt=self.dt,
        )
        for destination, (travel_steps, settle_steps) in zip(targets, allocations):
            if travel_steps:
                self._move_segment(
                    destination,
                    record_samples=True,
                    settle_steps=0,
                    control_steps=travel_steps,
                    linear_blend=1.0,
                )
            for _ in range(settle_steps):
                self._servo_once(destination, record_samples=True)
        self._commanded_tool_xy = point.copy()
        self._tool_xy = self._eef_pos()[:2]

    def demo_goto_minimum_steps(
        self, start: np.ndarray, target: np.ndarray, *, pen: str
    ) -> int:
        """Minimum 20 Hz steps for a timestamped stylus segment."""

        assert self.scene is not None
        return stylus_demo_minimum_steps(
            self.scene,
            start,
            target,
            pen=pen,
            dt=self.dt,
        )

    def _timed_surface_targets(
        self, start: np.ndarray, destination: np.ndarray
    ) -> list[np.ndarray]:
        assert self.scene is not None
        return stylus_timed_surface_targets(self.scene, start, destination)

    def _demo_hold(self, control_steps: int) -> None:
        if control_steps < 0:
            raise ValueError("control_steps must be non-negative")
        position = self._eef_pos()
        target = np.asarray(
            [
                position[0],
                position[1],
                self._surface_target_z(position[:2])
                if self._pen_command == "down"
                else self.hover_z,
            ]
        )
        for _ in range(control_steps):
            self._servo_once(target, record_samples=True)

    def _demo_set_pen(self, pen: str, control_steps: int) -> None:
        if pen not in ("up", "down"):
            raise ValueError("pen must be 'up' or 'down'")
        if control_steps <= 0:
            raise ValueError("pen transition requires positive control_steps")
        self._pen_command = pen
        target = np.asarray(
            [
                self._commanded_tool_xy[0],
                self._commanded_tool_xy[1],
                self._surface_target_z(self._commanded_tool_xy)
                if pen == "down"
                else self.hover_z,
            ],
            dtype=float,
        )
        self._move_segment(
            target,
            record_samples=True,
            settle_steps=0,
            control_steps=control_steps,
        )
        self._tool_xy = self._eef_pos()[:2]
        self._trajectory.events.append(
            {
                "kind": f"pen_{pen}",
                "t": float(self._trajectory.times[-1]),
                "xy": self._tool_xy.tolist(),
            }
        )

    def state(self) -> dict[str, Any]:
        self._require_reset()
        assert self.scene is not None
        terminal = [
            {"id": str(spec["id"]), "pose": copy.deepcopy(pose)}
            for spec, pose in self.scene.parts
        ]
        pen_track = self._trajectory.tool_extra.get("pen", [])
        return {
            "parts": [
                {
                    "id": str(spec["id"]),
                    "spec": copy.deepcopy(spec),
                    "pose": copy.deepcopy(pose),
                    "touch_count": 0,
                    "first_touch_order": None,
                }
                for spec, pose in self.scene.parts
            ],
            "tool_xy": self._tool_xy.tolist(),
            "stylus": {"xy": self._tool_xy.tolist(), "pen": self._pen_command},
            "trace": [
                {"t": float(time), "xy": copy.deepcopy(xy), "pen": "down"}
                for time, xy, pen in zip(
                    self._trajectory.times,
                    self._trajectory.tool_xy,
                    pen_track,
                )
                if pen == "down"
            ],
            "forbidden_regions": copy.deepcopy(
                self.scene.table.get("forbidden_regions", [])
            ),
            "obstacles": [
                {
                    "id": str(spec["id"]),
                    "spec": copy.deepcopy(spec),
                    "pose": copy.deepcopy(pose),
                }
                for spec, pose in self.scene.parts
                if spec["kind"] == "LatchedPanel"
            ],
            "touch_events": copy.deepcopy(self._trajectory.events),
            "physical_state": copy.deepcopy(terminal),
            "terminal_state": terminal,
        }


__all__ = [
    "OSC_PEN_DOWN_THRESHOLD",
    "OSC_PEN_UP_THRESHOLD",
    "RobotStylusEnv",
    "STYLUS_DEMO_GOTO_SETTLE_MAX",
    "STYLUS_FINAL_VISIT_SAMPLE_SETTLE_STEPS",
    "STYLUS_BODY_NAME",
    "STYLUS_GEOM_NAME",
    "STYLUS_TIP_OFFSET",
    "STYLUS_TIP_SITE",
    "STYLUS_WAYPOINT_SETTLE_STEPS",
    "_allocate_stylus_goto_steps",
    "append_stylus",
    "stylus_command_transition",
]

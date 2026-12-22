"""Driver-tool robot execution for the fastener_pattern Family (spec 5b).

A rigid 17 cm shaft welded to the grip site (the tool-hook pattern,
third user after the stylus) presses fastener studs from directly above.
Press REGISTRATION is geometric — tip xy inside the stud footprint and the
tip driven to stud-top minus the 2 mm engage depth — mirroring the spec
layer's D7 semantics with no contact-force flakiness. The workpiece and
studs remain real collision geometry for the shaft and the gripper:
striking the casting is a physical event recorded as a violation.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.core.scene import Scene
from assetgen.workpiece import BOLT_ADVANCE_PER_RAD, BOLT_SEAT_TOLERANCE, BOLT_SINK
from vifbench.envs.robot import (
    TABLE_TOP_Z,
    RobotTabletopEnv,
    _min_jerk,
    _tool_axis_world_from_site_matrix,
    part_body_name,
    part_geom_name,
)
from vifbench.envs.rendering import DEFAULT_SUPERSAMPLE
from vifbench.envs.tabletop import Trajectory, footprint_radius


DRIVER_RADIUS = 0.0035
# The shaft anchors at the hand-base body origin; roughly the first 10 cm
# runs inside the hand, leaving >= 17 cm of protrusion below the
# fingertips on both stock arms. The CONTROL offset (eef frame -> tip) is
# MEASURED at reset rather than derived from these constants, so gripper
# geometry differences between robots cannot skew press depths.
DRIVER_SHAFT_START = 0.020
DRIVER_SHAFT_END = 0.275
DRIVER_TIP_LENGTH = 0.004
DRIVER_TIP_OFFSET = DRIVER_SHAFT_END + DRIVER_TIP_LENGTH
# NOTE: the base env's _eef_pos returns the TIP site whenever a tip site
# is configured (the stylus convention), so every motion target below is
# expressed directly in the tip frame - no grip-frame offset arithmetic.
DRIVER_BODY_NAME = "vif_driver"
DRIVER_GEOM_NAME = "vif_driver_geom"
DRIVER_TIP_GEOM_NAME = "vif_driver_tip_geom"
DRIVER_TIP_SITE = "vif_driver_tip"
ENGAGE_DEPTH = 0.002
ENGAGE_TOLERANCE = 0.004
TIP_CLEARANCE = 0.030
MISS_DIP = 0.045
PANDA_WRIST_LIMIT = math.radians(166.0)
RATCHET_LIMIT_MARGIN = math.radians(8.0)
RATCHET_RETRACT = 0.006
RATCHET_TOLERANCE = 1e-9


def _plan_ratchet_turn(
    radians: float,
    *,
    start_angle: float = 0.0,
    lower: float = -PANDA_WRIST_LIMIT,
    upper: float = PANDA_WRIST_LIMIT,
    margin: float = RATCHET_LIMIT_MARGIN,
) -> list[dict[str, float | str]]:
    """Plan delivered wrist strokes without counting disengaged counter-rolls."""

    commanded = float(radians)
    if not math.isfinite(commanded):
        raise ValueError("radians must be finite")
    if abs(commanded) <= RATCHET_TOLERANCE:
        return []
    lo = float(lower) + float(margin)
    hi = float(upper) - float(margin)
    current = float(start_angle)
    if not all(math.isfinite(value) for value in (lo, hi, current)) or lo >= hi:
        raise ValueError("invalid wrist limits")
    if current < lo - RATCHET_TOLERANCE or current > hi + RATCHET_TOLERANCE:
        raise ValueError("start_angle lies outside the ratchet-safe wrist range")
    current = min(max(current, lo), hi)
    sign = 1.0 if commanded > 0.0 else -1.0
    drive_limit = hi if sign > 0.0 else lo
    reset_target = lo if sign > 0.0 else hi
    remaining = abs(commanded)
    segments: list[dict[str, float | str]] = []

    while remaining > RATCHET_TOLERANCE:
        available = sign * (drive_limit - current)
        if available <= RATCHET_TOLERANCE:
            reset_rotation = reset_target - current
            segments.extend(
                [
                    {"phase": "retract", "rotation": 0.0},
                    {"phase": "reset", "rotation": reset_rotation},
                    {"phase": "engage", "rotation": 0.0},
                ]
            )
            current = reset_target
            available = sign * (drive_limit - current)
            if available <= RATCHET_TOLERANCE:
                raise PhysicalActionIncompletableError(
                    "ratchet planner has no usable wrist stroke"
                )
        stroke = min(remaining, available)
        rotation = sign * stroke
        segments.append({"phase": "drive", "rotation": rotation})
        current += rotation
        remaining -= stroke
        if remaining > RATCHET_TOLERANCE:
            reset_rotation = reset_target - current
            segments.extend(
                [
                    {"phase": "retract", "rotation": 0.0},
                    {"phase": "reset", "rotation": reset_rotation},
                    {"phase": "engage", "rotation": 0.0},
                ]
            )
            current = reset_target
    return segments


def append_driver(robot_model: Any) -> None:
    """Weld the 17 cm driver to a Panda or Sawyer grip-site body."""

    from robosuite.utils.mjcf_utils import array_to_string

    if robot_model.worldbody.find(f".//site[@name='{DRIVER_TIP_SITE}']") is not None:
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

    driver = ET.SubElement(grip_body, "body", name=DRIVER_BODY_NAME)
    ET.SubElement(
        driver,
        "geom",
        name=DRIVER_GEOM_NAME,
        type="capsule",
        fromto=array_to_string(
            [0.0, 0.0, DRIVER_SHAFT_START, 0.0, 0.0, DRIVER_SHAFT_END]
        ),
        size=array_to_string([DRIVER_RADIUS]),
        rgba="0.10 0.10 0.12 1",
        mass="0.022",
        friction="0.8 0.004 0.0001",
        solref="0.004 1",
        solimp="0.98 0.997 0.0003",
        contype="2",
        conaffinity="2",
        group="1",
    )
    ET.SubElement(
        driver,
        "geom",
        name=DRIVER_TIP_GEOM_NAME,
        type="cylinder",
        size=array_to_string([0.0030, DRIVER_TIP_LENGTH / 2.0]),
        pos=array_to_string(
            [0.0, 0.0, DRIVER_SHAFT_END + DRIVER_TIP_LENGTH / 2.0]
        ),
        rgba="0.55 0.56 0.60 1",
        mass="0.003",
        friction="0.8 0.004 0.0001",
        solref="0.004 1",
        solimp="0.98 0.997 0.0003",
        contype="2",
        conaffinity="2",
        group="1",
    )
    ET.SubElement(
        driver,
        "site",
        name=DRIVER_TIP_SITE,
        type="sphere",
        pos=array_to_string([0.0, 0.0, DRIVER_TIP_OFFSET]),
        size="0.0022",
        rgba="0.55 0.56 0.60 1",
        group="1",
    )


class RobotDriverEnv(RobotTabletopEnv):
    """Touch-dialect robot skin pressing studs through the driver tool."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_contract = "physical_driver_stud_contact_edges_v1"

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
        trail_capacity: int = 0,
        supersample: int = DEFAULT_SUPERSAMPLE,
    ) -> None:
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
            translation_gain=1.0,
            robot_model_hook=append_driver,
            tip_site_name=DRIVER_TIP_SITE,
            tip_geom_name=DRIVER_GEOM_NAME,
            trail_capacity=trail_capacity,
            supersample=supersample,
        )
        self.hover_margin = TIP_CLEARANCE  # tip-frame hover plane
        self._studs: list[dict[str, Any]] = []
        self._casting_geom_ids: set[int] = set()
        self._tool_geom_ids: set[int] = set()
        self._casting_contact_active = False
        self._sunk_studs: set[str] = set()
        self._bolt_states: dict[str, dict[str, Any]] = {}
        self._engaged_stud: str | None = None
        self._fastener_drive_active = False
        self._ratchet_wrist_angle = 0.0
        self._wrist_angle_track: list[float] = []
        self._osc_stud_contact_id: str | None = None

    def _reset_simulator(self) -> None:
        super()._reset_simulator()
        # The robosuite home pose parks the EEF over the table center, which
        # puts the 17 cm tool tip INSIDE a tall workpiece; the first physics
        # step would then eject the arm. Lift vertically to the hover plane
        # with tool collisions temporarily disabled; every subsequent motion
        # runs fully collidable.
        self._casting_geom_ids = set()
        sim = self._backend.sim
        tool_ids = [
            int(sim.model.geom_name2id(DRIVER_GEOM_NAME)),
            int(sim.model.geom_name2id(DRIVER_TIP_GEOM_NAME)),
        ]
        saved = [
            (gid, int(sim.model.geom_contype[gid]), int(sim.model.geom_conaffinity[gid]))
            for gid in tool_ids
        ]
        for gid in tool_ids:
            sim.model.geom_contype[gid] = 0
            sim.model.geom_conaffinity[gid] = 0
        start = self._eef_pos()
        self._move_segment(
            np.asarray([start[0], start[1], self.hover_z]),
            record_samples=False,
        )
        for gid, contype, conaffinity in saved:
            sim.model.geom_contype[gid] = contype
            sim.model.geom_conaffinity[gid] = conaffinity

    def reset(self, scene: Scene) -> dict[str, Any]:
        result = super().reset(scene)
        assert self.scene is not None
        self._studs = [
            {
                "id": str(spec["id"]),
                "xy": np.asarray(pose["xy"], dtype=float),
                "rest_top_z": TABLE_TOP_Z + float(spec["mount_z"]) + 0.0084,
                "top_z": TABLE_TOP_Z + float(spec["mount_z"]) + 0.0084,
                "footprint": footprint_radius(spec),
                "seat_depth": 0.0,
                "turn_radians": 0.0,
                "advance_per_rad": float(
                    spec.get("advance_per_rad", BOLT_ADVANCE_PER_RAD)
                ),
                "seat_target": float(spec.get("seat_depth", BOLT_SINK)),
                "seat_tolerance": float(
                    spec.get("seat_tolerance", BOLT_SEAT_TOLERANCE)
                ),
            }
            for spec, pose in self.scene.parts
            if spec["kind"] == "WorkpieceBolt"
        ]
        if not self._studs:
            raise ValueError("RobotDriverEnv requires WorkpieceBolt parts")
        self._bolt_states = {str(stud["id"]): stud for stud in self._studs}
        self._engaged_stud = None
        self._fastener_drive_active = False
        self._ratchet_wrist_angle = self._current_wrist_angle(default=0.0)
        self._wrist_angle_track = [float(self._ratchet_wrist_angle)]
        self._sunk_studs = set()
        self._osc_stud_contact_id = None
        self.press_z = min(stud["top_z"] for stud in self._studs) - ENGAGE_DEPTH
        sim = self._backend.sim
        casting_ids: set[int] = set()
        for spec, _ in self.scene.parts:
            if spec["kind"] != "Workpiece":
                continue
            base = part_geom_name(str(spec["id"]))
            for solid_index in range(len(spec["geoms"])):
                casting_ids.add(
                    int(sim.model.geom_name2id(f"{base}_solid_{solid_index}"))
                )
        self._casting_geom_ids = casting_ids
        self._tool_geom_ids = {
            int(sim.model.geom_name2id(DRIVER_GEOM_NAME)),
            int(sim.model.geom_name2id(DRIVER_TIP_GEOM_NAME)),
            *self._backend.vif_fingertip_geom_ids,
        }
        self._casting_contact_active = False
        return result

    # -- collision monitoring -------------------------------------------

    def _after_osc_step(self) -> None:
        self._scan_casting_contacts()
        # Cover the complete oracle rollout, not only authored roll strokes:
        # engage, tool-axis retract, re-engage, and hover motion can all move
        # the last joint through IK and therefore belong in the wrist gate.
        self._wrist_angle_track.append(
            self._current_wrist_angle(default=self._ratchet_wrist_angle)
        )

    def _after_public_osc_step(self, command: np.ndarray) -> None:
        """Register one raw-OSC touch when the driver enters a stud."""

        del command
        tip = self._tip_pos()
        current: str | None = None
        if self._osc_stud_contact_id is not None:
            latched = self._bolt_states[self._osc_stud_contact_id]
            within_latched_footprint = float(
                np.linalg.norm(tip[:2] - latched["xy"])
            ) <= float(latched["footprint"])
            below_release_height = tip[2] <= (
                float(latched["rest_top_z"]) + ENGAGE_TOLERANCE
            )
            if within_latched_footprint and below_release_height:
                current = self._osc_stud_contact_id
        if current is None:
            stud = self._target_stud(tip[:2])
            if stud is not None and self._tip_engaged_with_stud(stud):
                current = str(stud["id"])
        if current is not None and current != self._osc_stud_contact_id:
            event = {
                "kind": "touch",
                "part_id": current,
                "xy": [float(tip[0]), float(tip[1])],
                "index": len(self._trajectory.events),
            }
            self._trajectory.events.append(event)
            self._touch_counts[current] += 1
            if current not in self._first_touch:
                self._first_touch[current] = len(self._first_touch)
            self._sink_stud(current)
        self._osc_stud_contact_id = current

    def _scan_casting_contacts(self) -> None:
        sim = self._backend.sim
        touching = False
        for contact_index in range(int(sim.data.ncon)):
            contact = sim.data.contact[contact_index]
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in self._tool_geom_ids and second in self._casting_geom_ids) or (
                second in self._tool_geom_ids and first in self._casting_geom_ids
            ):
                touching = True
                break
        if touching and not self._casting_contact_active:
            tip = self._tip_pos()
            self._trajectory.events.append(
                {
                    "kind": "collision",
                    "xy": [float(tip[0]), float(tip[1])],
                    "index": len(self._trajectory.events),
                }
            )
        self._casting_contact_active = touching

    # -- geometric press -------------------------------------------------

    def _set_stud_depth(self, part_id: str, depth: float) -> tuple[float, float]:
        stud = self._bolt_states[part_id]
        before = float(stud["seat_depth"])
        after = max(0.0, float(depth))
        delta = after - before
        if abs(delta) <= 1e-12:
            return before, after
        sim = self._backend.sim
        body_id = int(sim.model.body_name2id(part_body_name(part_id)))
        sim.model.body_pos[body_id][2] -= delta
        hub_id = int(sim.model.geom_name2id(f"{part_geom_name(part_id)}_hub"))
        target = float(stud["seat_target"])
        tolerance = float(stud["seat_tolerance"])
        sim.model.geom_rgba[hub_id][3] = (
            0.0 if after >= target - tolerance else 1.0
        )
        sim.forward()
        stud["seat_depth"] = after
        stud["top_z"] = float(stud["rest_top_z"]) - after
        return before, after

    def _sink_stud(self, part_id: str) -> None:
        """A driven stud seats near-flush: progress is visible in pixels.

        Static bodies repositioned via model.body_pos; static-static
        penetration carries no dynamics, and a (surplus) re-press still
        resolves to the same stud geometrically.
        """

        if part_id in self._sunk_studs:
            return
        self._set_stud_depth(part_id, BOLT_SINK)
        self._sunk_studs.add(part_id)

    def _tip_pos(self) -> np.ndarray:
        sim = self._backend.sim
        return np.asarray(
            sim.data.site_xpos[self._backend.vif_tip_site_id], dtype=float
        ).copy()

    def _target_stud(
        self,
        xy: np.ndarray | list[float] | None = None,
    ) -> dict[str, Any] | None:
        point = np.asarray(
            self._commanded_tool_xy if xy is None else xy,
            dtype=float,
        )
        candidates = [
            stud
            for stud in self._studs
            if float(np.linalg.norm(point - stud["xy"])) <= stud["footprint"]
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda stud: float(np.linalg.norm(point - stud["xy"])),
        )

    # -- screw-drive dialect --------------------------------------------

    @staticmethod
    def _finite_action_number(value: Any, name: str, *, positive: bool = False) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{name} must be a number")
        result = float(value)
        if not math.isfinite(result) or (positive and result <= 0.0):
            qualifier = "finite positive" if positive else "finite"
            raise ValueError(f"{name} must be {qualifier}")
        return result

    def _require_stud_id(self, value: Any, action_name: str) -> str:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError(f"{action_name} must name a WorkpieceBolt id")
        part_id = str(value)
        if part_id not in self._bolt_states:
            raise ValueError(f"{action_name} target is not a WorkpieceBolt id: {part_id!r}")
        return part_id

    def _screw_event(self, kind: str, **fields: Any) -> dict[str, Any]:
        tip = self._tip_pos()
        event = {
            "kind": kind,
            "xy": [float(tip[0]), float(tip[1])],
            "index": len(self._trajectory.events),
            **fields,
        }
        self._trajectory.events.append(event)
        return event

    def _wrist_joint_name(self) -> str | None:
        if self._backend is None:
            return None
        robot = self._backend.robots[0]
        for owner in (robot, getattr(robot, "robot_model", None)):
            if owner is None:
                continue
            for attr in ("robot_joints", "joint_names", "joints"):
                names = getattr(owner, attr, None)
                if names:
                    return str(list(names)[-1])
        return None

    def _current_wrist_angle(self, *, default: float | None = None) -> float:
        try:
            assert self._backend is not None
            name = self._wrist_joint_name()
            if name is None:
                raise RuntimeError("no robot wrist joint name")
            sim = self._backend.sim
            joint_id = int(sim.model.joint_name2id(name))
            qpos_index = int(sim.model.jnt_qposadr[joint_id])
            return float(np.asarray(sim.data.qpos, dtype=float)[qpos_index])
        except Exception:
            if default is not None:
                return float(default)
            return float(self._ratchet_wrist_angle)

    def _wrist_limits(self) -> tuple[float, float]:
        try:
            assert self._backend is not None
            name = self._wrist_joint_name()
            if name is None:
                raise RuntimeError("no robot wrist joint name")
            sim = self._backend.sim
            joint_id = int(sim.model.joint_name2id(name))
            lower, upper = np.asarray(sim.model.jnt_range[joint_id], dtype=float)
            if math.isfinite(float(lower)) and math.isfinite(float(upper)) and lower < upper:
                return float(lower), float(upper)
        except Exception:
            pass
        return -PANDA_WRIST_LIMIT, PANDA_WRIST_LIMIT

    def _tool_axis_world(self) -> np.ndarray:
        return _tool_axis_world_from_site_matrix(self._eef_matrix())

    def _tip_engaged_with_stud(self, stud: dict[str, Any]) -> bool:
        tip = self._tip_pos()
        within_footprint = float(np.linalg.norm(tip[:2] - stud["xy"])) <= float(
            stud["footprint"]
        )
        at_depth = tip[2] <= float(stud["top_z"]) - ENGAGE_DEPTH + ENGAGE_TOLERANCE
        return bool(within_footprint and at_depth)

    def _seat_stud_tip(
        self,
        part_id: str,
        *,
        record_event: bool,
        via_hover: bool = True,
    ) -> bool:
        stud = self._bolt_states[part_id]
        xy = np.asarray(stud["xy"], dtype=float)
        self._commanded_tool_xy = xy.copy()
        if via_hover:
            hover = np.asarray([xy[0], xy[1], self.hover_z], dtype=float)
            self._move_segment(hover, record_samples=True)
        target = np.asarray(
            [xy[0], xy[1], float(stud["top_z"]) - ENGAGE_DEPTH],
            dtype=float,
        )
        start = self._eef_pos()
        distance = float(np.linalg.norm(target - start))
        steps = max(6, int(math.ceil(distance / (0.10 * self.dt))))
        for index in range(1, steps + 1):
            desired = start + _min_jerk(index / steps) * (target - start)
            self._servo_once(desired, record_samples=True)
        for _ in range(24):
            self._servo_once(target, record_samples=True)
            if self._tip_engaged_with_stud(stud):
                break
        success = self._tip_engaged_with_stud(stud)
        self._engaged_stud = part_id if success else None
        self._fastener_drive_active = True
        if record_event:
            self._screw_event(
                "engage",
                target_part_id=part_id,
                part_id=part_id if success else None,
                success=success,
                seat_depth=float(stud["seat_depth"]),
            )
        return success

    def _retract_along_tool_axis(self, distance: float) -> None:
        current = self._eef_pos()
        target = current - self._tool_axis_world() * float(distance)
        self._move_segment(target, record_samples=True, linear_blend=1.0)

    def _apply_stud_rotation(
        self,
        part_id: str,
        radians: float,
        *,
        command_radians: float,
    ) -> tuple[float, float]:
        stud = self._bolt_states[part_id]
        before = float(stud["seat_depth"])
        delta = float(radians) * float(stud["advance_per_rad"])
        after = max(0.0, before + delta)
        target = float(stud["seat_target"])
        tolerance = float(stud["seat_tolerance"])
        # The physical and symbolic skins share exact fully-home semantics.
        # Different ratchet partitions may differ by one float ulp; values
        # already inside the seat band canonicalize to its target, while an
        # actual over-run stays unsnapped and visible to the failure channel.
        if abs(after - target) <= tolerance:
            after = target
        self._set_stud_depth(part_id, after)
        stud["turn_radians"] = float(stud["turn_radians"]) + float(radians)
        if abs(radians) > 1e-9 and abs(after - before) <= 1e-9 and abs(delta) <= 1e-9:
            self._screw_event(
                "cross_thread",
                part_id=part_id,
                radians=float(radians),
                commanded_radians=float(command_radians),
                seat_depth_before=before,
                seat_depth_after=after,
            )
        if before <= target + tolerance and after > target + tolerance:
            self._screw_event(
                "over_run",
                part_id=part_id,
                seat_depth_before=before,
                seat_depth_after=after,
                target_depth=target,
                tolerance=tolerance,
            )
        return before, after

    def _roll_in_place(self, radians: float, speed: float) -> None:
        if abs(radians) <= 1e-12:
            return
        steps = max(1, int(math.ceil(abs(radians) / (float(speed) * self.dt))))
        per_step = float(radians) / steps
        for _ in range(steps):
            target = self._eef_pos()
            self._servo_once(
                target,
                record_samples=True,
                tool_roll_radians=per_step,
            )
            self._ratchet_wrist_angle += per_step

    def _drive_roll(self, part_id: str, radians: float, speed: float) -> float:
        if abs(radians) <= 1e-12:
            return 0.0
        steps = max(1, int(math.ceil(abs(radians) / (float(speed) * self.dt))))
        per_step = float(radians) / steps
        delivered = 0.0
        cam_out_recorded = False
        for _ in range(steps):
            stud = self._bolt_states[part_id]
            target = np.asarray(
                [
                    float(stud["xy"][0]),
                    float(stud["xy"][1]),
                    float(stud["top_z"]) - ENGAGE_DEPTH,
                ],
                dtype=float,
            )
            self._servo_once(
                target,
                record_samples=True,
                tool_roll_radians=per_step,
            )
            self._ratchet_wrist_angle += per_step
            contact = self._tip_engaged_with_stud(stud)
            if not contact:
                if not cam_out_recorded:
                    self._screw_event(
                        "cam_out",
                        part_id=part_id,
                        commanded_radians=float(radians),
                        delivered_radians=delivered,
                    )
                    cam_out_recorded = True
                continue
            self._apply_stud_rotation(
                part_id,
                per_step,
                command_radians=float(radians),
            )
            delivered += per_step
        return delivered

    def _turn_stud(self, radians: float, speed: float) -> dict[str, Any]:
        self._fastener_drive_active = True
        if self._engaged_stud is None:
            event = self._screw_event(
                "cam_out",
                part_id=None,
                commanded_radians=float(radians),
                delivered_radians=0.0,
            )
            return {
                "part_id": None,
                "commanded_radians": float(radians),
                "delivered_radians": 0.0,
                "ratchet_cycles": 0,
                "event": event,
            }
        part_id = self._engaged_stud
        lower, upper = self._wrist_limits()
        start_angle = self._current_wrist_angle(default=self._ratchet_wrist_angle)
        self._ratchet_wrist_angle = start_angle
        segments = _plan_ratchet_turn(
            float(radians),
            start_angle=start_angle,
            lower=lower,
            upper=upper,
            margin=RATCHET_LIMIT_MARGIN,
        )
        delivered = 0.0
        ratchet_cycles = 0
        before_depth = float(self._bolt_states[part_id]["seat_depth"])
        for segment in segments:
            phase = str(segment["phase"])
            rotation = float(segment["rotation"])
            if phase == "drive":
                delivered += self._drive_roll(part_id, rotation, speed)
            elif phase == "retract":
                self._retract_along_tool_axis(RATCHET_RETRACT)
            elif phase == "reset":
                self._roll_in_place(rotation, speed)
                ratchet_cycles += 1
            elif phase == "engage":
                if not self._seat_stud_tip(
                    part_id,
                    record_event=False,
                    via_hover=False,
                ):
                    self._screw_event(
                        "cam_out",
                        part_id=part_id,
                        commanded_radians=float(radians),
                        delivered_radians=float(delivered),
                    )
                    break
        after_depth = float(self._bolt_states[part_id]["seat_depth"])
        event = self._screw_event(
            "turn",
            part_id=part_id,
            commanded_radians=float(radians),
            delivered_radians=float(delivered),
            speed=float(speed),
            ratchet_cycles=ratchet_cycles,
            seat_depth_before=before_depth,
            seat_depth_after=after_depth,
        )
        return {
            "part_id": part_id,
            "commanded_radians": float(radians),
            "delivered_radians": float(delivered),
            "ratchet_cycles": ratchet_cycles,
            "seat_depth": after_depth,
            "event": event,
        }

    def _disengage_stud(self, value: Any) -> dict[str, Any]:
        if value is not True:
            raise ValueError("disengage action value must be true")
        previous = self._engaged_stud
        if previous is not None:
            self._retract_along_tool_axis(TIP_CLEARANCE)
        self._engaged_stud = None
        self._fastener_drive_active = True
        event = self._screw_event(
            "disengage",
            part_id=previous,
            success=previous is not None,
        )
        return {"part_id": previous, "engaged": False, "event": event}

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if isinstance(action, dict) and set(action) in (
            {"goto"},
            {"touch"},
            {"touch", "hold"},
            {"osc"},
        ):
            return super().step(action)
        self._require_reset()
        if not isinstance(action, dict) or set(action) not in (
            {"engage"},
            {"turn", "speed"},
            {"disengage"},
        ):
            raise ValueError(
                "action must be {'goto': [x,y]}, {'touch': True}, "
                "{'touch': True, 'hold': seconds}, {'engage': id}, "
                "{'turn': radians, 'speed': rad/s}, or {'disengage': True}"
            )
        from vifbench.core.scene import canonicalize

        clean = canonicalize(action, "action")
        if "engage" in clean:
            part_id = self._require_stud_id(clean["engage"], "engage")
            success = self._seat_stud_tip(part_id, record_event=True, via_hover=True)
            info: dict[str, Any] = {"part_id": part_id if success else None, "engaged": success}
        elif "turn" in clean:
            radians = self._finite_action_number(clean["turn"], "turn")
            speed = self._finite_action_number(clean["speed"], "turn speed", positive=True)
            info = self._turn_stud(radians, speed)
        else:
            info = self._disengage_stud(clean["disengage"])
        self._tool_xy = self._eef_pos()[:2]
        self._trajectory.actions.append(clean)
        self._trajectory.tool_xy.append(self._tool_xy.tolist())
        return self.state(), False, info

    def _bolt_state_payload(self, part_id: str) -> dict[str, Any]:
        if not self._fastener_drive_active or part_id not in self._bolt_states:
            return {}
        stud = self._bolt_states[part_id]
        seat_depth = float(stud["seat_depth"])
        target = float(stud["seat_target"])
        tolerance = float(stud["seat_tolerance"])
        return {
            "seat_depth": seat_depth,
            "turn_radians": float(stud["turn_radians"]),
            "seat_target": target,
            "driven_home": abs(seat_depth - target) <= tolerance,
        }

    def state(self) -> dict[str, Any]:
        result = super().state()
        if not self._fastener_drive_active:
            return result
        for key in ("parts", "physical_state", "terminal_state"):
            entries = result.get(key, [])
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict) and "id" in entry:
                    entry.update(self._bolt_state_payload(str(entry["id"])))
        return result

    @property
    def wrist_angle_track(self) -> tuple[float, ...]:
        """Measured last-joint samples used by the stage-2 wrist gate."""

        return tuple(float(value) for value in self._wrist_angle_track)

    @property
    def wrist_limits(self) -> tuple[float, float]:
        """The active robot model's hard last-joint limits."""

        self._require_backend()
        assert self._backend is not None
        name = self._wrist_joint_name()
        if name is None:
            raise RuntimeError("active robot exposes no wrist joint name")
        sim = self._backend.sim
        joint_id = int(sim.model.joint_name2id(name))
        lower, upper = np.asarray(sim.model.jnt_range[joint_id], dtype=float)
        if not (
            math.isfinite(float(lower))
            and math.isfinite(float(upper))
            and lower < upper
        ):
            raise RuntimeError("active robot wrist joint has no finite hard range")
        return float(lower), float(upper)

    def _demo_goto(self, target: np.ndarray, control_steps: int) -> None:
        # Square transit, half 2: never move laterally below the hover
        # plane. The timed scheduler's diagonal goto is safe for cursor
        # demos but drives a 17 cm shaft through anything tall.
        current = self._eef_pos()
        ascend = np.asarray([current[0], current[1], self.hover_z], dtype=float)
        for _ in range(60):
            if self._tip_pos()[2] >= self.hover_z - 0.004:
                break
            self._servo_once(ascend, record_samples=True)
        super()._demo_goto(target, control_steps)

    def _touch(
        self,
        *,
        control_steps: tuple[int, int, int] | None = None,
        hold_seconds: float | None = None,
    ) -> str | None:
        stud = self._target_stud()
        if stud is not None:
            tip_target_z = stud["top_z"] - ENGAGE_DEPTH
        else:
            tip_target_z = self.hover_z - MISS_DIP
        target = np.asarray(
            [
                self._commanded_tool_xy[0],
                self._commanded_tool_xy[1],
                tip_target_z,
            ],
            dtype=float,
        )
        start = self._eef_pos()
        extra_hold_steps = (
            0
            if hold_seconds is None
            else int(math.ceil(float(hold_seconds) / self.dt))
        )
        if control_steps is None:
            distance = float(np.linalg.norm(target - start))
            steps = max(6, int(math.ceil(distance / (0.11 * self.dt))))
            for index in range(1, steps + 1):
                desired = start + _min_jerk(index / steps) * (target - start)
                self._servo_once(desired, record_samples=True)
            # The OSC end effector lags long approaches; keep servoing the
            # press target until the tip converges (bounded, deterministic).
            for _ in range(40):
                self._servo_once(target, record_samples=True)
                tip_now = self._tip_pos()
                if (
                    float(np.linalg.norm(tip_now[:2] - target[:2])) <= 0.002
                    and tip_now[2] <= target[2] + 0.002
                ):
                    break
            for _ in range(4 + extra_hold_steps):
                self._servo_once(target, record_samples=True)
        else:
            travel_steps, hold_steps, retract_steps = control_steps
            if travel_steps <= 0 or retract_steps <= 0 or hold_steps < 0:
                raise ValueError("timed press requires positive travel/retract steps")
            for index in range(1, travel_steps + 1):
                desired = start + _min_jerk(index / travel_steps) * (target - start)
                self._servo_once(desired, record_samples=True)
            for _ in range(hold_steps):
                self._servo_once(target, record_samples=True)
            # The scheduler's allocation is demonstrator-independent; the deep
            # relief presses need the same bounded convergence guarantee as
            # the untimed branch or the press ends mid-descent (the failure
            # the user saw on the relief tier).
            for _ in range(40):
                tip_now = self._tip_pos()
                if (
                    float(np.linalg.norm(tip_now[:2] - target[:2])) <= 0.002
                    and tip_now[2] <= target[2] + 0.002
                ):
                    break
                self._servo_once(target, record_samples=True)

        tip = self._tip_pos()
        part_id: str | None = None
        if stud is not None:
            within_footprint = (
                float(np.linalg.norm(tip[:2] - stud["xy"])) <= stud["footprint"]
            )
            engaged = tip[2] <= stud["top_z"] - ENGAGE_DEPTH + ENGAGE_TOLERANCE
            if within_footprint and engaged:
                part_id = stud["id"]
        event: dict[str, Any] = {
            "kind": "touch",
            "part_id": part_id,
            "xy": [float(tip[0]), float(tip[1])],
            "index": len(self._trajectory.events),
        }
        if hold_seconds is not None:
            event["hold"] = float(hold_seconds)
        self._trajectory.events.append(event)
        if part_id is not None:
            self._touch_counts[part_id] += 1
            if part_id not in self._first_touch:
                self._first_touch[part_id] = len(self._first_touch)
            self._sink_stud(part_id)

        retract = np.asarray(
            [self._commanded_tool_xy[0], self._commanded_tool_xy[1], self.hover_z],
            dtype=float,
        )
        if control_steps is None:
            self._move_segment(retract, record_samples=True)
        else:
            self._move_segment(
                retract,
                record_samples=True,
                settle_steps=0,
                control_steps=control_steps[2],
            )
        # Square transit, half 1: the laggy EE can end the allocated retract
        # several centimetres low; a lateral move started there sweeps the
        # shaft through tall structure (user-observed on the relief tier).
        # Converge to the hover plane before handing control back.
        for _ in range(60):
            if self._tip_pos()[2] >= self.hover_z - 0.004:
                break
            self._servo_once(retract, record_samples=True)
        return part_id


__all__ = [
    "DRIVER_TIP_OFFSET",
    "DRIVER_TIP_SITE",
    "ENGAGE_DEPTH",
    "RobotDriverEnv",
    "append_driver",
]

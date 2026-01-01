from __future__ import annotations

import copy
import html
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from assetgen.parts import PART_TYPES, write_obj
from assetgen.textures import cap_texture_name, is_cap_texture, render_bank
from assetgen.workpiece import BOLT_ADVANCE_PER_RAD, BOLT_SEAT_TOLERANCE, BOLT_SINK
from vifbench.core.scene import Scene, canonicalize

from .asset_objects import (
    asset_object_dimensions,
    emit_asset_object_mjcf,
    is_realistic_object,
)
from .backdrop import (
    backdrop_descriptor,
    emit_backdrop_mjcf,
    tabletop_model_statistic,
)
from .decals import part_decals, table_decals, to_xml as decals_to_xml
from .rendering import DEFAULT_SUPERSAMPLE, SupersampledRenderer
from .tv_remote_state import (
    display_ids as tv_display_ids,
    initial_state as tv_initial_state,
    record_press as tv_record_press,
    script_state_at as tv_script_state_at,
    update_display as tv_update_display,
)
from .receptacle_geometry import (
    receptacle_geometry_primitives,
    receptacle_material_finish,
    receptacle_material_colors,
    receptacle_plate_shoulder_mesh,
    receptacle_rest_height,
)


VIDEO_FPS = 8
A3_OBJECT_RENDER_CONTRACT = "vifbench.a3_token_support_rest_after_final_action.v1"
BUTTON_VISUAL_TRAVEL = 0.0035
DEFAULT_BLOCK_SNAP_TOLERANCE = 0.006
DEFAULT_BLOCK_VERTICAL_TOLERANCE = 1e-5
DEFAULT_BLOCK_CONTACT_EPSILON = 1e-9
TABLE_SUPPORT_ID = "__table__"


@dataclass
class Trajectory:
    actions: list[dict[str, Any]] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    tool_xy: list[list[float]] = field(default_factory=list)
    tool_extra: dict[str, list[Any]] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "actions": self.actions,
                "times": self.times,
                "tool_xy": self.tool_xy,
                "tool_extra": self.tool_extra,
                "events": self.events,
            },
            "trajectory",
        )


def footprint_radius(spec: dict[str, Any]) -> float:
    if spec.get("asset_ref"):
        width, depth, _height = asset_object_dimensions(spec)
        return math.hypot(width / 2.0, depth / 2.0)
    kind = spec["kind"]
    if kind == "Toy":
        from .touch_toys import toy_radius

        return toy_radius(spec)
    if kind == "BezelButton":
        return float(spec.get("radius", 0.024))
    if kind == "HexBolt":
        return float(spec.get("washer_radius", 0.016))
    if kind == "Token":
        return float(spec.get("radius", 0.020))
    if kind == "Block":
        width, depth, _height = block_dimensions(spec)
        return math.hypot(width / 2.0, depth / 2.0)
    if kind == "LatchedPanel":
        width = float(spec.get("width", 0.064))
        height = float(spec.get("height", 0.048))
        return math.hypot(width / 2 + 0.003, height / 2 + 0.003)
    if kind == "Workpiece":
        # The workpiece body is decor for the touch dialect: only its
        # fastener studs are touchable, so it exposes no touch footprint.
        return 0.0
    if kind == "WorkpieceBolt":
        return float(spec.get("footprint", 0.009))
    raise ValueError(f"unknown assetgen part kind: {kind!r}")


def block_dimensions(spec: dict[str, Any]) -> tuple[float, float, float]:
    """Return positive width/depth/height for a Block spec."""

    if str(spec["kind"]) != "Block":
        raise ValueError(f"expected Block spec, got {spec['kind']!r}")
    values = (
        float(spec.get("width", 0.040)),
        float(spec.get("depth", 0.040)),
        float(spec.get("height", 0.024)),
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("Block width/depth/height must be finite and positive")
    return values


def _block_half_extents(spec: dict[str, Any], yaw: float) -> tuple[float, float]:
    width, depth, _height = block_dimensions(spec)
    quarter_turn = int(round(float(yaw) / (math.pi / 2.0))) % 2
    if quarter_turn:
        width, depth = depth, width
    return width / 2.0, depth / 2.0


def _rect_for_block(block: dict[str, Any]) -> tuple[float, float, float, float]:
    pose = block["pose"]
    xy = np.asarray(pose["xy"], dtype=float)
    hx, hy = _block_half_extents(block["spec"], float(pose.get("yaw", 0.0)))
    return (
        float(xy[0] - hx),
        float(xy[0] + hx),
        float(xy[1] - hy),
        float(xy[1] + hy),
    )


def _rect_intersection(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    x0 = max(left[0], right[0])
    x1 = min(left[1], right[1])
    y0 = max(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 - x0 <= DEFAULT_BLOCK_CONTACT_EPSILON or y1 - y0 <= DEFAULT_BLOCK_CONTACT_EPSILON:
        return None
    return x0, x1, y0, y1


def _rect_corners(rect: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    x0, x1, y0, y1 = rect
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted(set((float(x), float(y)) for x, y in points))
    if len(ordered) <= 1:
        return ordered

    def cross(
        origin: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (
            a[1] - origin[1]
        ) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _support_polygon_margin(
    point: np.ndarray,
    polygon: list[tuple[float, float]],
) -> float:
    """Signed distance from a point to a CCW convex polygon boundary."""

    if len(polygon) < 3:
        return -math.inf
    px, py = float(point[0]), float(point[1])
    margins: list[float] = []
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        edge = np.asarray([end[0] - start[0], end[1] - start[1]], dtype=float)
        length = float(np.linalg.norm(edge))
        if length <= 0.0:
            continue
        inward = np.asarray([-(edge[1]), edge[0]], dtype=float) / length
        margins.append(
            float(np.dot(np.asarray([px - start[0], py - start[1]]), inward))
        )
    return min(margins) if margins else -math.inf


def block_mark_offsets(spec: dict[str, Any]) -> list[tuple[float, float]]:
    """Small top-pip positions used by render backends for Block identity."""

    width, depth, _height = block_dimensions(spec)
    raw_mark = spec.get("mark", 1)
    if isinstance(raw_mark, bool) or not isinstance(raw_mark, (int, float, str)):
        raw_mark = 1
    try:
        mark = int(raw_mark)
    except ValueError:
        mark = sum(ord(char) for char in str(raw_mark))
    count = max(1, min(5, abs(mark)))
    spacing = min(width, depth) * 0.16
    start = -0.5 * spacing * (count - 1)
    return [(start + index * spacing, 0.0) for index in range(count)]


class SpecTabletopEnv:
    """Deterministic touch, stylus, suction, or gripper spec environment."""

    def __init__(self, mode: str | None = None, dt: float = 0.05) -> None:
        if mode not in (None, "touch", "stylus", "suction", "gripper"):
            raise ValueError(
                "mode must be None, 'touch', 'stylus', 'suction', or 'gripper'"
            )
        if (
            not isinstance(dt, (int, float))
            or isinstance(dt, bool)
            or not math.isfinite(dt)
            or dt <= 0.0
        ):
            raise ValueError("dt must be a finite positive number")
        self.dt = float(dt)
        self._configured_mode = mode
        self._mode = mode or "touch"
        self.scene: Scene | None = None
        self._tool_xy = np.zeros(2, dtype=float)
        self._pen = "up"
        self._trajectory = Trajectory()
        self._touch_counts: Counter[str] = Counter()
        self._first_touch: dict[str, int] = {}
        self._tv_remote_state: dict[str, Any] | None = None
        self._objects: list[dict[str, Any]] = []
        self._receptacles: list[dict[str, Any]] = []
        self._occupancy: dict[str, str | None] = {}
        self._held_obj: str | None = None
        self._pick_place_events: list[dict[str, Any]] = []
        self._suction_radius = 0.034
        self._has_blocks = False
        self._block_snap_tolerance = DEFAULT_BLOCK_SNAP_TOLERANCE
        self._block_vertical_tolerance = DEFAULT_BLOCK_VERTICAL_TOLERANCE
        self._topple_events: list[dict[str, Any]] = []
        self._bolt_states: dict[str, dict[str, Any]] = {}
        self._engaged_bolt: str | None = None
        self._fastener_drive_active = False
        self._ratchet_wrist_angle = 0.0
        self._metadata: dict[str, Any] = {}
        self._toy_touch_shapes: dict[str, list[dict[str, Any]]] | None = None

    def reset(self, scene: Scene) -> dict[str, Any]:
        self.scene = Scene.from_dict(scene.to_dict())
        self._toy_touch_shapes = None
        self._metadata = {"backdrop": backdrop_descriptor(self.scene.seed)}
        inferred = str(self.scene.table.get("mode", "touch"))
        self._mode = self._configured_mode or inferred
        if self._mode not in ("touch", "stylus", "suction", "gripper"):
            raise ValueError(
                "scene table mode must be 'touch', 'stylus', 'suction', or "
                "'gripper'"
            )
        start = self.scene.table.get("start_marker", [-0.20, -0.15])
        self._tool_xy = np.asarray(start, dtype=float)
        self._pen = "up"
        self._touch_counts = Counter()
        self._first_touch = {}
        self._tv_remote_state = tv_initial_state(self.scene.table)
        self._objects = []
        self._receptacles = []
        self._occupancy = {}
        self._held_obj = None
        self._pick_place_events = []
        self._has_blocks = False
        self._block_snap_tolerance = DEFAULT_BLOCK_SNAP_TOLERANCE
        self._block_vertical_tolerance = DEFAULT_BLOCK_VERTICAL_TOLERANCE
        self._topple_events = []
        self._reset_bolt_states()
        self._engaged_bolt = None
        self._fastener_drive_active = False
        self._ratchet_wrist_angle = 0.0
        if self._mode in ("suction", "gripper"):
            self._reset_suction()
            self._trajectory = Trajectory(
                times=[0.0],
                tool_xy=[self._tool_xy.tolist()],
                tool_extra={"held_obj": [None]},
            )
        else:
            self._trajectory = Trajectory(
                times=[0.0],
                tool_xy=[self._tool_xy.tolist()],
                tool_extra={"pen": [self._pen]},
            )
        return self.state()

    def _reset_bolt_states(self) -> None:
        assert self.scene is not None
        self._bolt_states = {}
        for spec, pose in self.scene.parts:
            if spec["kind"] != "WorkpieceBolt":
                continue
            part_id = str(spec["id"])
            advance = float(spec.get("advance_per_rad", BOLT_ADVANCE_PER_RAD))
            seat_depth = float(spec.get("seat_depth", BOLT_SINK))
            tolerance = float(spec.get("seat_tolerance", BOLT_SEAT_TOLERANCE))
            self._bolt_states[part_id] = {
                "id": part_id,
                "xy": np.asarray(pose["xy"], dtype=float),
                "seat_depth": 0.0,
                "turn_radians": 0.0,
                "advance_per_rad": advance,
                "seat_target": seat_depth,
                "seat_tolerance": tolerance,
            }

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if self.scene is None:
            raise RuntimeError("reset(scene) must be called before step")
        if self._mode in ("suction", "gripper"):
            return self._suction_step(action)
        if self._mode == "stylus":
            return self._stylus_step(action)
        return self._touch_step(action)

    def _reset_suction(self) -> None:
        from .robot_pick_place import DEFAULT_SETTLE_STABLE_STEPS

        assert self.scene is not None
        if not self.scene.parts:
            raise ValueError("pick/place scenes require at least one object")
        self._has_blocks = any(spec["kind"] == "Block" for spec, _pose in self.scene.parts)
        for spec, pose in self.scene.parts:
            if spec["kind"] not in ("Token", "BezelButton", "Block"):
                raise ValueError(
                    "pick/place scene parts must be Token, BezelButton, or Block assets"
                )
            obj_pose = copy.deepcopy(pose)
            obj_pose.setdefault("z", 0.0)
            if spec["kind"] == "Block":
                obj_pose["z"] = float(obj_pose.get("z", 0.0))
                obj_pose.setdefault("yaw", 0.0)
            self._objects.append(
                {
                    "id": str(spec["id"]),
                    "spec": copy.deepcopy(spec),
                    "pose": obj_pose,
                    "xy": copy.deepcopy(obj_pose["xy"]),
                    "held": False,
                    # Spec placements are instantaneous kinematic rest states.
                    **({"linear_speed_m_s": 0.0, "angular_speed_rad_s": 0.0,
                        "rest_stable_ticks": DEFAULT_SETTLE_STABLE_STEPS}
                       if self.scene.table.get("family") == "organize" else {}),
                    **({"toppled": False} if spec["kind"] == "Block" else {}),
                }
            )
        raw_receptacles = self.scene.table.get("receptacles")
        if (not isinstance(raw_receptacles, list) or not raw_receptacles) and not self._has_blocks:
            raise ValueError("pick/place scenes require table.receptacles")
        if raw_receptacles is None:
            raw_receptacles = []
        if not isinstance(raw_receptacles, list):
            raise TypeError("table.receptacles must be a list")
        obj_ids = {str(obj["id"]) for obj in self._objects}
        receptacle_ids: set[str] = set()
        for index, raw in enumerate(raw_receptacles):
            if not isinstance(raw, dict):
                raise TypeError("each pick/place receptacle must be a dictionary")
            receptacle = canonicalize(raw, f"table.slots[{index}]")
            receptacle_id = receptacle.get("id")
            xy = receptacle.get("xy")
            radius = receptacle.get("radius")
            if not isinstance(receptacle_id, str) or not receptacle_id:
                raise ValueError("receptacle.id must be a non-empty string")
            if receptacle_id in receptacle_ids or receptacle_id in obj_ids:
                raise ValueError("object and receptacle ids must be unique and disjoint")
            if not isinstance(xy, list) or len(xy) != 2 or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in xy
            ):
                raise ValueError("receptacle.xy must contain two numbers")
            if (
                not isinstance(radius, (int, float))
                or isinstance(radius, bool)
                or not math.isfinite(float(radius))
                or float(radius) <= 0.0
            ):
                raise ValueError("receptacle.radius must be a finite positive number")
            receptacle_ids.add(receptacle_id)
            self._receptacles.append(receptacle)
        raw_radius = (
            self.scene.table.get(
                "grasp_radius",
                self.scene.table.get("suction_radius", 0.034),
            )
            if self._mode == "gripper"
            else self.scene.table.get("suction_radius", 0.034)
        )
        if (
            not isinstance(raw_radius, (int, float))
            or isinstance(raw_radius, bool)
            or not math.isfinite(float(raw_radius))
            or float(raw_radius) <= 0.0
        ):
            raise ValueError(
                "table grasp_radius / suction_radius must be a finite positive number"
            )
        self._suction_radius = float(raw_radius)
        initial = self.scene.table.get("occupancy", {})
        if not isinstance(initial, dict):
            raise TypeError("table.occupancy must be a dictionary")
        unknown = set(initial).difference(receptacle_ids)
        if unknown:
            raise ValueError(f"occupancy contains unknown receptacles: {sorted(unknown)}")
        self._occupancy = {receptacle_id: initial.get(receptacle_id) for receptacle_id in sorted(receptacle_ids)}
        occupants = [value for value in self._occupancy.values() if value is not None]
        if any(value not in obj_ids for value in occupants) or len(occupants) != len(set(occupants)):
            raise ValueError("occupancy must contain distinct known object ids")
        if self._has_blocks:
            snap = self.scene.table.get(
                "block_snap_tolerance", DEFAULT_BLOCK_SNAP_TOLERANCE
            )
            if (
                not isinstance(snap, (int, float))
                or isinstance(snap, bool)
                or not math.isfinite(float(snap))
                or float(snap) < 0.0
            ):
                raise ValueError("table.block_snap_tolerance must be finite and nonnegative")
            self._block_snap_tolerance = float(snap)
            vertical = self.scene.table.get(
                "block_vertical_tolerance", DEFAULT_BLOCK_VERTICAL_TOLERANCE
            )
            if (
                not isinstance(vertical, (int, float))
                or isinstance(vertical, bool)
                or not math.isfinite(float(vertical))
                or float(vertical) < 0.0
            ):
                raise ValueError("table.block_vertical_tolerance must be finite and nonnegative")
            self._block_vertical_tolerance = float(vertical)

    def _suction_step(
        self, action: dict[str, Any], *, observed_pick_id: str | None = None,
        observed_release: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        allowed = [{"goto"}, {"pick"}, {"place"}]
        block_gripper = self._mode == "gripper" and self._has_blocks
        if block_gripper:
            allowed.append({"stage"})
            allowed.append({"accept_reoriented_yaw"})
        if not isinstance(action, dict) or set(action) not in allowed:
            raise ValueError(
                f"{self._mode} action must be exactly {{'goto': [x,y]}}, "
                "{'pick': True}, or {'place': True}"
                + (", or {'stage': True}" if block_gripper else "")
                + (
                    ", or {'accept_reoriented_yaw': {...}}"
                    if block_gripper
                    else ""
                )
            )
        clean = canonicalize(action, "action")
        info: dict[str, Any] = {}
        if "goto" in clean:
            point = clean["goto"]
            if not isinstance(point, list) or len(point) != 2 or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in point
            ):
                raise ValueError("goto must contain two numbers")
            self._tool_xy = np.asarray(point, dtype=float)
            if self._held_obj is not None:
                obj = next(
                    value for value in self._objects if value["id"] == self._held_obj
                )
                self._set_obj_xy(obj, self._tool_xy.tolist())
        elif "pick" in clean:
            pick_value = clean["pick"]
            if pick_value is not True:
                if not block_gripper or not isinstance(pick_value, dict):
                    raise ValueError("pick action value must be true")
                base_fields = {"target_xy", "preapproach_xy"}
                ingress_fields = base_fields | {
                    "closing_yaw",
                    "grasp_extent_m",
                    "pregrasp_span_m",
                }
                if set(pick_value) not in (base_fields, ingress_fields):
                    raise ValueError(
                        "planned pick must contain target_xy and preapproach_xy, "
                        "optionally with the complete safe-ingress geometry"
                    )
                for name in ("target_xy", "preapproach_xy"):
                    point = pick_value[name]
                    if not isinstance(point, list) or len(point) != 2 or not all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                        for value in point
                    ):
                        raise ValueError(
                            f"pick.{name} must contain two finite numbers"
                        )
                if set(pick_value) == ingress_fields:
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
                            raise ValueError(
                                f"pick.{name} must be finite and positive"
                            )
                self._tool_xy = np.asarray(pick_value["target_xy"], dtype=float)
            obj_id: str | None = None
            previous_receptacle: str | None = None
            block_pick_extra: dict[str, Any] | None = None
            if self._held_obj is None:
                candidates: list[tuple[float, int, dict[str, Any]]] = []
                for index, obj in enumerate(self._objects):
                    if observed_pick_id is not None and str(obj["id"]) != observed_pick_id:
                        continue
                    distance = float(
                        np.linalg.norm(
                            self._tool_xy
                            - np.asarray(obj["pose"]["xy"], dtype=float)
                        )
                    )
                    if distance <= self._suction_radius:
                        candidates.append((distance, index, obj))
                if candidates:
                    obj = min(candidates, key=lambda value: (value[0], value[1]))[2]
                    obj_id = str(obj["id"])
                    previous_receptacle = next(
                        (
                            receptacle_id
                            for receptacle_id, occupant in self._occupancy.items()
                            if occupant == obj_id
                        ),
                        None,
                    )
                    if previous_receptacle is not None:
                        self._occupancy[previous_receptacle] = None
                    if obj["spec"]["kind"] == "Block":
                        stability = self._block_stability(obj)
                        block_pick_extra = {
                            "block_id": obj_id,
                            "support_set": copy.deepcopy(stability["support_set"]),
                            "support_margin": float(stability["support_margin"]),
                            "supported_children": self._children_supported_by(obj_id),
                        }
                    self._held_obj = obj_id
                    obj["held"] = True
                    if obj["spec"]["kind"] == "Block":
                        obj["toppled"] = False
                    self._set_obj_xy(obj, self._tool_xy.tolist())
            event = self._pick_place_event(
                "pick",
                obj_id,
                previous_receptacle,
                obj_id is not None,
                block_pick_extra,
            )
            if obj_id is not None and block_pick_extra is not None:
                self._settle_blocks(
                    trigger="pick",
                    trigger_event_index=int(event["index"]),
                )
            info["picked"] = copy.deepcopy(event)
        elif "accept_reoriented_yaw" in clean:
            result = self._accept_reoriented_yaw(
                clean["accept_reoriented_yaw"]
            )
            info["accepted_yaw"] = copy.deepcopy(result)
        elif "stage" in clean:
            if clean["stage"] is not True:
                raise ValueError("stage action value must be true")
            obj_id = self._held_obj
            if obj_id is None:
                event = self._pick_place_event(
                    "stage",
                    None,
                    None,
                    False,
                    {"failure_channel": "empty_gripper"},
                )
            else:
                obj = next(
                    value for value in self._objects if value["id"] == obj_id
                )
                if obj["spec"]["kind"] != "Block":
                    raise ValueError("stage action requires a held Block")
                event = self._place_held_block(
                    obj,
                    True,
                    event_kind="stage",
                )
            info["staged"] = copy.deepcopy(event)
        else:
            if clean["place"] is not True and not isinstance(clean["place"], dict):
                raise ValueError("place action value must be true or a Block placement object")
            obj_id = self._held_obj
            receptacle_id: str | None = None
            if obj_id is None and clean["place"] is not True:
                raise ValueError("Block placement object requires a held Block")
            if obj_id is not None:
                obj = next(value for value in self._objects if value["id"] == obj_id)
                if obj["spec"]["kind"] == "Block":
                    event = (self._place_held_block(obj, clean["place"])
                             if observed_release is None else self._place_held_block(
                                 obj, clean["place"], observed_release=observed_release))
                    info["placed"] = copy.deepcopy(event)
                    self._trajectory.actions.append(clean)
                    self._append_sample(self._trajectory.times[-1] + self.dt, self._tool_xy)
                    return self.state(), False, info
                if clean["place"] is not True:
                    raise ValueError("Block placement object requires a held Block")
                candidates: list[tuple[float, int, dict[str, Any]]] = []
                for index, receptacle in enumerate(self._receptacles):
                    distance = float(
                        np.linalg.norm(
                            self._tool_xy - np.asarray(receptacle["xy"], dtype=float)
                        )
                    )
                    if (
                        distance <= float(receptacle["radius"])
                        and self._occupancy[str(receptacle["id"])] is None
                    ):
                        candidates.append((distance, index, receptacle))
                target = (
                    min(candidates, key=lambda value: (value[0], value[1]))[2]
                    if candidates
                    else None
                )
                obj = next(value for value in self._objects if value["id"] == obj_id)
                obj["held"] = False
                if target is None:
                    self._set_obj_xy(obj, self._tool_xy.tolist())
                else:
                    receptacle_id = str(target["id"])
                    self._set_obj_xy(obj, target["xy"])
                    self._occupancy[receptacle_id] = obj_id
                self._held_obj = None
            event = self._pick_place_event(
                "place", obj_id, receptacle_id, receptacle_id is not None
            )
            info["placed"] = copy.deepcopy(event)
        self._trajectory.actions.append(clean)
        self._append_sample(self._trajectory.times[-1] + self.dt, self._tool_xy)
        return self.state(), False, info

    def _robot_observed_pick(
        self, obj_id: str, *, support_context: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Synchronize an identity already established by native grasp physics.

        This is not a public action field and never chooses an object from a
        family target. The robot passes its physically detected held Block ID.
        """
        if self.scene is None or self.scene.table.get("block_build_large") is not True:
            raise ValueError("observed Block mirror requires the large scene mode")
        obj = self._block_by_id(str(obj_id))
        if obj is None or self._held_obj is not None:
            raise ValueError("observed Block pick requires a known Block and an empty mirror")
        self._tool_xy = np.asarray(obj["pose"]["xy"], dtype=float).copy()
        previous = getattr(self, "_robot_support_context", None)
        self._robot_support_context = support_context
        try:
            return self._suction_step({"pick": True}, observed_pick_id=str(obj_id))
        finally:
            self._robot_support_context = previous

    def _robot_observed_release(
        self, obj_id: str, context: dict[str, Any], *,
        support_context: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Commit one measured release plane, without changing physical state."""
        if self.scene is None or self.scene.table.get("block_build_large") is not True:
            raise ValueError("observed Block mirror requires the large scene mode")
        if self._held_obj != str(obj_id) or self._block_by_id(str(obj_id)) is None:
            raise ValueError("observed Block release must match the physically held identity")
        z = context.get("semantic_reference_top_z")
        yaw = context.get("release_yaw")
        xy = np.asarray(context.get("release_xy"), dtype=float)
        allowed = context.get("allowed_parent_ids")
        if (isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z)
                or z < 0 or isinstance(yaw, bool) or not isinstance(yaw, (int, float))
                or not math.isfinite(yaw) or xy.shape != (2,) or not np.isfinite(xy).all()
                or not isinstance(allowed, list) or not allowed
                or len(set(allowed)) != len(allowed)
                or any(not isinstance(name, str) or name == str(obj_id)
                       or (name != TABLE_SUPPORT_ID and self._block_by_id(name) is None)
                       for name in allowed)):
            raise ValueError("observed release needs a finite measured plane and known supports")
        observed_child = support_context.get(str(obj_id)) if isinstance(support_context, dict) else None
        if (not isinstance(observed_child, dict)
                or {str(item.get("parent_id")) for item in observed_child.get("supports", [])} != set(allowed)):
            raise ValueError("observed release requires matching measured support polygons")
        self._tool_xy = xy.copy()
        # The measured release orientation is the fixed future deviation
        # reference, not a family-supplied desired orientation.
        self._block_by_id(str(obj_id))["pose"]["yaw"] = float(yaw)
        previous = getattr(self, "_robot_support_context", None)
        self._robot_support_context = support_context
        try:
            return self._suction_step({"place": True}, observed_release=context)
        finally:
            self._robot_support_context = previous

    def _pick_place_event(
        self,
        kind: str,
        obj_id: str | None,
        receptacle_id: str | None,
        success: bool,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "kind": kind,
            "obj_id": obj_id,
            "receptacle_id": receptacle_id,
            "success": bool(success),
            "xy": self._tool_xy.tolist(),
            "index": len(self._pick_place_events),
        }
        if extra:
            event.update(extra)
        self._pick_place_events.append(event)
        self._trajectory.events.append(copy.deepcopy(event))
        return event

    def _block_objects(self) -> list[dict[str, Any]]:
        return [
            obj
            for obj in self._objects
            if obj["spec"]["kind"] == "Block"
        ]

    def _block_by_id(self, block_id: str) -> dict[str, Any] | None:
        return next(
            (
                block
                for block in self._block_objects()
                if str(block["id"]) == str(block_id)
            ),
            None,
        )

    @staticmethod
    def _block_height(block: dict[str, Any]) -> float:
        return block_dimensions(block["spec"])[2]

    def _block_top_z(self, block: dict[str, Any]) -> float:
        return float(block["pose"].get("z", 0.0)) + self._block_height(block)

    def _parse_block_place_parent(self, value: Any) -> str | None:
        if value is True:
            return None
        if not isinstance(value, dict):
            raise ValueError("Block place action must be true or {'on': block_id}")
        allowed = {"on"}
        if not set(value).issubset(allowed):
            raise ValueError("Block place action supports only the 'on' field")
        parent = value.get("on")
        if parent is None:
            return None
        if isinstance(parent, bool) or not isinstance(parent, (str, int, float)):
            raise ValueError("place.on must name a Block id")
        parent_id = str(parent)
        if self._block_by_id(parent_id) is None:
            raise ValueError(f"place.on target is not a Block id: {parent_id!r}")
        return parent_id

    def _candidate_block_lattice_points(
        self,
        parent: dict[str, Any],
        child: dict[str, Any],
    ) -> list[np.ndarray]:
        parent_xy = np.asarray(parent["pose"]["xy"], dtype=float)
        parent_hx, parent_hy = _block_half_extents(
            parent["spec"], float(parent["pose"].get("yaw", 0.0))
        )
        child_hx, child_hy = _block_half_extents(
            child["spec"], float(child["pose"].get("yaw", 0.0))
        )
        raw_step = self.scene.table.get("block_lattice_step") if self.scene else None
        if raw_step is None:
            step = min(child_hx * 2.0, child_hy * 2.0)
        else:
            if (
                not isinstance(raw_step, (int, float))
                or isinstance(raw_step, bool)
                or not math.isfinite(float(raw_step))
                or float(raw_step) <= 0.0
            ):
                raise ValueError("table.block_lattice_step must be finite and positive")
            step = float(raw_step)
        x_limit = max(parent_hx - child_hx, 0.0)
        y_limit = max(parent_hy - child_hy, 0.0)
        points = [parent_xy.copy()]
        if x_limit > 0.0 or y_limit > 0.0:
            ix_max = int(math.floor(x_limit / step + 1e-12))
            iy_max = int(math.floor(y_limit / step + 1e-12))
            for ix in range(-ix_max, ix_max + 1):
                for iy in range(-iy_max, iy_max + 1):
                    point = parent_xy + np.asarray([ix * step, iy * step])
                    if (
                        abs(float(point[0] - parent_xy[0])) <= x_limit + 1e-12
                        and abs(float(point[1] - parent_xy[1])) <= y_limit + 1e-12
                    ):
                        points.append(point)
        unique: dict[tuple[float, float], np.ndarray] = {}
        for point in points:
            key = (round(float(point[0]), 12), round(float(point[1]), 12))
            unique[key] = np.asarray(point, dtype=float)
        return [unique[key] for key in sorted(unique)]

    def _snap_block_xy(
        self,
        child: dict[str, Any],
        release_xy: np.ndarray,
        requested_parent: str | None,
        observed_release: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        candidates: list[tuple[float, str, np.ndarray]] = []
        for parent in self._block_objects():
            parent_id = str(parent["id"])
            if parent_id == str(child["id"]) or parent.get("toppled") is True:
                continue
            if parent_id == self._held_obj:
                continue
            if requested_parent is not None and parent_id != requested_parent:
                continue
            if observed_release is not None and (
                parent_id not in observed_release["allowed_parent_ids"]
                or abs(self._block_top_z(parent)-observed_release["semantic_reference_top_z"])
                > self._block_vertical_tolerance
            ):
                continue
            for point in self._candidate_block_lattice_points(parent, child):
                distance = float(np.linalg.norm(release_xy - point))
                if distance <= self._block_snap_tolerance:
                    candidates.append((distance, parent_id, point))
        if not candidates:
            return None
        distance, parent_id, point = min(candidates, key=lambda item: (item[0], item[1]))
        return {
            "xy": [float(point[0]), float(point[1])],
            "parent_id": parent_id,
            "distance": distance,
        }

    def _nearest_free_receptacle(self) -> dict[str, Any] | None:
        candidates: list[tuple[float, int, dict[str, Any]]] = []
        for index, receptacle in enumerate(self._receptacles):
            receptacle_id = str(receptacle["id"])
            distance = float(
                np.linalg.norm(self._tool_xy - np.asarray(receptacle["xy"], dtype=float))
            )
            if distance <= float(receptacle["radius"]) and self._occupancy[receptacle_id] is None:
                candidates.append((distance, index, receptacle))
        if not candidates:
            return None
        return min(candidates, key=lambda value: (value[0], value[1]))[2]

    def _support_contacts_for_block(
        self,
        child: dict[str, Any],
    ) -> list[tuple[str, tuple[float, float, float, float]]]:
        if child.get("toppled") is True or str(child["id"]) == self._held_obj:
            return []
        child_z = float(child["pose"].get("z", 0.0))
        child_rect = _rect_for_block(child)
        contacts: list[tuple[str, tuple[float, float, float, float]]] = []
        for parent in self._block_objects():
            parent_id = str(parent["id"])
            if parent_id == str(child["id"]) or parent_id == self._held_obj:
                continue
            if parent.get("toppled") is True:
                continue
            if abs(child_z - self._block_top_z(parent)) > self._block_vertical_tolerance:
                continue
            contact = _rect_intersection(child_rect, _rect_for_block(parent))
            if contact is not None:
                contacts.append((parent_id, contact))
        return sorted(contacts, key=lambda item: item[0])

    def _block_release_base_z(
        self,
        child: dict[str, Any],
        release_xy: np.ndarray,
    ) -> float:
        original_xy = copy.deepcopy(child["pose"]["xy"])
        child["pose"]["xy"] = [float(release_xy[0]), float(release_xy[1])]
        try:
            child_rect = _rect_for_block(child)
        finally:
            child["pose"]["xy"] = original_xy
        top_candidates: list[float] = []
        for parent in self._block_objects():
            parent_id = str(parent["id"])
            if parent_id == str(child["id"]) or parent_id == self._held_obj:
                continue
            if parent.get("toppled") is True:
                continue
            if _rect_intersection(child_rect, _rect_for_block(parent)) is not None:
                top_candidates.append(self._block_top_z(parent))
        return max(top_candidates, default=0.0)

    def _table_support_margin(self, block: dict[str, Any]) -> float:
        assert self.scene is not None
        size = self.scene.table.get("size", [0.24, 0.20, 0.008])
        half_x, half_y = float(size[0]), float(size[1])
        xy = np.asarray(block["pose"]["xy"], dtype=float)
        return min(half_x - abs(float(xy[0])), half_y - abs(float(xy[1])))

    def _block_stability(
        self,
        block: dict[str, Any],
        _visiting: frozenset[str] = frozenset(),
    ) -> dict[str, Any]:
        if block.get("toppled") is True or str(block["id"]) == self._held_obj:
            return {
                "support_set": [],
                "support_polygon": [],
                "support_margin": -math.inf,
                "stable": False,
            }
        contexts = getattr(self, "_robot_support_context", None)
        observed = contexts.get(str(block["id"])) if contexts is not None else None
        if observed is not None:
            block_id = str(block["id"])
            if block_id in _visiting or not observed.get("valid", False):
                return {"support_set": [], "support_polygon": [], "support_margin": -math.inf, "stable": False}
            points, parents = [], []
            for support in observed.get("supports", []):
                parent_id = str(support["parent_id"])
                if parent_id != TABLE_SUPPORT_ID:
                    parent = self._block_by_id(parent_id)
                    if parent is None or not self._block_stability(parent, _visiting | {block_id})["stable"]:
                        continue
                    parents.append(parent_id)
                points.extend(tuple(point) for point in support.get("contact_points_xy", []))
            polygon = _convex_hull(points)
            margin = _support_polygon_margin(np.asarray(observed["xy"], dtype=float), polygon)
            stable = margin >= -DEFAULT_BLOCK_CONTACT_EPSILON
            return {"support_set": sorted(parents) if stable else [],
                    "observed_contact_candidates": sorted(parents),
                    "support_polygon": [list(point) for point in polygon],
                    "support_margin": float(margin), "stable": stable}
        base_z = float(block["pose"].get("z", 0.0))
        if base_z <= self._block_vertical_tolerance:
            margin = self._table_support_margin(block)
            return {
                "support_set": [],
                "support_polygon": [],
                "support_margin": margin,
                "stable": margin >= -DEFAULT_BLOCK_CONTACT_EPSILON,
            }
        contacts = self._support_contacts_for_block(block)
        support_set = sorted(parent_id for parent_id, _rect in contacts)
        points: list[tuple[float, float]] = []
        for _parent_id, rect in contacts:
            points.extend(_rect_corners(rect))
        polygon = _convex_hull(points)
        margin = _support_polygon_margin(
            np.asarray(block["pose"]["xy"], dtype=float), polygon
        )
        return {
            "support_set": support_set,
            "support_polygon": [[float(x), float(y)] for x, y in polygon],
            "support_margin": margin,
            "stable": margin >= -DEFAULT_BLOCK_CONTACT_EPSILON,
        }

    def _record_topple_event(
        self,
        block: dict[str, Any],
        stability: dict[str, Any],
        *,
        trigger: str,
        trigger_event_index: int | None,
    ) -> dict[str, Any]:
        block["toppled"] = True
        event = {
            "kind": "topple",
            "obj_id": str(block["id"]),
            "block_id": str(block["id"]),
            "trigger": trigger,
            "trigger_event_index": trigger_event_index,
            "support_set": copy.deepcopy(stability["support_set"]),
            "support_polygon": copy.deepcopy(stability["support_polygon"]),
            "support_margin": float(stability["support_margin"]),
            "xy": copy.deepcopy(block["pose"]["xy"]),
            "z": float(block["pose"].get("z", 0.0)),
            "index": len(self._trajectory.events),
        }
        self._topple_events.append(copy.deepcopy(event))
        self._trajectory.events.append(copy.deepcopy(event))
        return event

    def _settle_blocks(
        self,
        *,
        trigger: str,
        trigger_event_index: int | None,
    ) -> None:
        for block in self._block_objects():
            if str(block["id"]) == self._held_obj or block.get("toppled") is True:
                continue
            stability = self._block_stability(block)
            if not bool(stability["stable"]):
                self._record_topple_event(
                    block,
                    stability,
                    trigger=trigger,
                    trigger_event_index=trigger_event_index,
                )

    def _children_supported_by(self, parent_id: str) -> list[str]:
        result = []
        for block in self._block_objects():
            child_id = str(block["id"])
            if child_id == parent_id or child_id == self._held_obj:
                continue
            support_set = self._block_stability(block)["support_set"]
            if parent_id in support_set:
                result.append(child_id)
        return sorted(result)

    @staticmethod
    def _parse_yaw_reorientation_action(value: Any) -> tuple[str, float]:
        if not isinstance(value, dict) or set(value) != {"block_id", "yaw"}:
            raise ValueError(
                "accept_reoriented_yaw action must contain block_id and yaw"
            )
        raw_block_id = value["block_id"]
        if isinstance(raw_block_id, bool) or not isinstance(
            raw_block_id, (str, int, float)
        ) or not str(raw_block_id):
            raise ValueError("accept_reoriented_yaw.block_id must name a Block id")
        yaw = value["yaw"]
        if (
            not isinstance(yaw, (int, float))
            or isinstance(yaw, bool)
            or not math.isfinite(float(yaw))
        ):
            raise ValueError("accept_reoriented_yaw.yaw must be finite")
        return str(raw_block_id), float(yaw)

    def _accept_reoriented_yaw(self, value: Any) -> dict[str, Any]:
        block_id, yaw = self._parse_yaw_reorientation_action(value)
        block = self._block_by_id(block_id)
        result: dict[str, Any] = {
            "kind": "accept_reoriented_yaw",
            "obj_id": block_id,
            "block_id": block_id,
            "success": False,
            "counts_toward_family": False,
            "yaw": yaw,
        }
        if block is None:
            result["failure_channel"] = "missing_block"
            return result
        if self._held_obj != block_id:
            result["failure_channel"] = "not_holding_target"
            return result
        block["pose"]["yaw"] = yaw
        result["success"] = True
        return result

    def _place_held_block(
        self,
        obj: dict[str, Any],
        place_value: Any,
        *,
        event_kind: str = "place",
        observed_release: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if event_kind not in ("place", "stage"):
            raise ValueError("block release event must be place or stage")
        obj_id = str(obj["id"])
        requested_parent = (
            None
            if event_kind == "stage"
            else self._parse_block_place_parent(place_value)
        )
        target_receptacle = (
            None
            if (event_kind == "stage" or requested_parent is not None
                or (observed_release is not None
                    and abs(observed_release["semantic_reference_top_z"]) > self._block_vertical_tolerance))
            else self._nearest_free_receptacle()
        )
        receptacle_id: str | None = None
        snap: dict[str, Any] | None = None
        release_xy = self._tool_xy.copy()
        release_z = 0.0
        if target_receptacle is not None:
            receptacle_id = str(target_receptacle["id"])
            release_xy = np.asarray(target_receptacle["xy"], dtype=float)
        else:
            snap = (
                None
                if event_kind == "stage"
                else (self._snap_block_xy(obj, release_xy, requested_parent)
                      if observed_release is None else self._snap_block_xy(
                          obj, release_xy, requested_parent, observed_release))
            )
            if snap is not None:
                release_xy = np.asarray(snap["xy"], dtype=float)
                parent = self._block_by_id(str(snap["parent_id"]))
                assert parent is not None
                release_z = self._block_top_z(parent)
            else:
                release_z = (float(observed_release["semantic_reference_top_z"])
                             if observed_release is not None else self._block_release_base_z(obj, release_xy))
        if observed_release is not None:
            release_z = float(observed_release["semantic_reference_top_z"])
        obj["held"] = False
        obj["toppled"] = False
        self._set_obj_xy(obj, [float(release_xy[0]), float(release_xy[1])])
        obj["pose"]["z"] = float(release_z)
        self._held_obj = None
        if receptacle_id is not None:
            self._occupancy[receptacle_id] = obj_id
        stability = self._block_stability(obj)
        extra = {
            "block_id": obj_id,
            "support_set": copy.deepcopy(stability["support_set"]),
            "support_polygon": copy.deepcopy(stability["support_polygon"]),
            "support_margin": float(stability["support_margin"]),
            "release_pose": {
                "xy": copy.deepcopy(obj["pose"]["xy"]),
                "z": float(obj["pose"].get("z", 0.0)),
                "yaw": float(obj["pose"].get("yaw", 0.0)),
            },
            "snapped": snap is not None or receptacle_id is not None,
            "snap_distance": (
                0.0
                if receptacle_id is not None
                else (float(snap["distance"]) if snap is not None else None)
            ),
            "snap_parent_id": None if snap is None else str(snap["parent_id"]),
            "requested_parent_id": requested_parent,
            "stable": bool(stability["stable"]),
        }
        if event_kind == "stage":
            extra.update(
                {
                    "staged_set_down": True,
                    "counts_toward_family": False,
                }
            )
        if observed_release is not None:
            extra["observed_release_pending_settle"] = True
        event = self._pick_place_event(
            event_kind,
            obj_id,
            receptacle_id,
            True,
            extra,
        )
        if not bool(stability["stable"]) and observed_release is None:
            self._record_topple_event(
                obj,
                stability,
                trigger="release",
                trigger_event_index=int(event["index"]),
            )
        return event

    @staticmethod
    def _finite_action_number(value: Any, name: str, *, positive: bool = False) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{name} must be a number")
        result = float(value)
        if not math.isfinite(result) or (positive and result <= 0.0):
            qualifier = "finite positive" if positive else "finite"
            raise ValueError(f"{name} must be {qualifier}")
        return result

    def _require_bolt_id(self, value: Any, action_name: str) -> str:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError(f"{action_name} must name a WorkpieceBolt id")
        part_id = str(value)
        if part_id not in self._bolt_states:
            raise ValueError(f"{action_name} target is not a WorkpieceBolt id: {part_id!r}")
        return part_id

    def _screw_event(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {
            "kind": kind,
            "xy": self._tool_xy.tolist(),
            "index": len(self._trajectory.events),
            **fields,
        }
        self._trajectory.events.append(event)
        return event

    def _engage_bolt(self, value: Any) -> dict[str, Any]:
        part_id = self._require_bolt_id(value, "engage")
        state = self._bolt_states[part_id]
        self._tool_xy = np.asarray(state["xy"], dtype=float).copy()
        self._engaged_bolt = part_id
        self._fastener_drive_active = True
        event = self._screw_event(
            "engage",
            part_id=part_id,
            success=True,
            seat_depth=float(state["seat_depth"]),
        )
        return {"part_id": part_id, "engaged": True, "event": copy.deepcopy(event)}

    def _disengage_bolt(self, value: Any) -> dict[str, Any]:
        if value is not True:
            raise ValueError("disengage action value must be true")
        previous = self._engaged_bolt
        self._engaged_bolt = None
        self._fastener_drive_active = True
        event = self._screw_event(
            "disengage",
            part_id=previous,
            success=previous is not None,
        )
        return {"part_id": previous, "engaged": False, "event": copy.deepcopy(event)}

    def _advance_bolt(
        self,
        part_id: str,
        radians: float,
        *,
        event_fields: dict[str, Any] | None = None,
    ) -> tuple[float, float]:
        state = self._bolt_states[part_id]
        before = float(state["seat_depth"])
        pitch = float(state["advance_per_rad"])
        depth_delta = radians * pitch
        after = max(0.0, before + depth_delta)
        target = float(state["seat_target"])
        tolerance = float(state["seat_tolerance"])
        # Ratchet stroke partitioning changes floating-point addition order.
        # Canonicalize only values already inside the declared seating band so
        # fully-home terminal states stay byte-identical across action orders;
        # a real over-run remains outside this snap and is still recorded.
        if abs(after - target) <= tolerance:
            after = target
        state["seat_depth"] = after
        state["turn_radians"] = float(state["turn_radians"]) + radians
        fields = dict(event_fields or {})
        if abs(radians) > 1e-9 and abs(after - before) <= 1e-9 and abs(depth_delta) <= 1e-9:
            self._screw_event(
                "cross_thread",
                part_id=part_id,
                radians=float(radians),
                seat_depth_before=before,
                seat_depth_after=after,
                **fields,
            )
        if before <= target + tolerance and after > target + tolerance:
            self._screw_event(
                "over_run",
                part_id=part_id,
                seat_depth_before=before,
                seat_depth_after=after,
                target_depth=target,
                tolerance=tolerance,
                **fields,
            )
        return before, after

    def _turn_bolt(self, radians: float, speed: float) -> dict[str, Any]:
        self._fastener_drive_active = True
        if self._engaged_bolt is None:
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
                "event": copy.deepcopy(event),
            }
        part_id = self._engaged_bolt
        from vifbench.envs.robot_driver import _plan_ratchet_turn

        segments = _plan_ratchet_turn(
            float(radians),
            start_angle=self._ratchet_wrist_angle,
        )
        delivered = 0.0
        ratchet_cycles = 0
        before_depth = float(self._bolt_states[part_id]["seat_depth"])
        for segment in segments:
            rotation = float(segment["rotation"])
            self._ratchet_wrist_angle += rotation
            if segment["phase"] == "drive":
                delivered += rotation
                self._advance_bolt(
                    part_id,
                    rotation,
                    event_fields={"commanded_radians": float(radians)},
                )
            elif segment["phase"] == "reset":
                ratchet_cycles += 1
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
            "event": copy.deepcopy(event),
        }

    @staticmethod
    def _set_obj_xy(obj: dict[str, Any], xy: list[float]) -> None:
        point = [float(xy[0]), float(xy[1])]
        obj["xy"] = point.copy()
        obj["pose"]["xy"] = point

    def _touch_step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if not isinstance(action, dict) or set(action) not in (
            {"goto"},
            {"touch"},
            {"touch", "hold"},
            {"engage"},
            {"turn", "speed"},
            {"disengage"},
        ):
            raise ValueError(
                "action must be {'goto': [x,y]}, {'touch': True}, or "
                "{'touch': True, 'hold': seconds}; screw-drive actions are "
                "{'engage': id}, {'turn': radians, 'speed': rad/s}, or "
                "{'disengage': True}"
            )
        clean = canonicalize(action, "action")
        info: dict[str, Any] = {}
        hold_seconds: float | None = None
        if "goto" in clean:
            point = clean["goto"]
            if not isinstance(point, list) or len(point) != 2 or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in point
            ):
                raise ValueError("goto must contain two numbers")
            self._tool_xy = np.asarray(point, dtype=float)
        elif "touch" in clean:
            if clean["touch"] is not True:
                raise ValueError("touch action value must be true")
            if "hold" in clean:
                hold = clean["hold"]
                if not isinstance(hold, (int, float)) or isinstance(hold, bool):
                    raise ValueError("touch hold must be a number of seconds")
                hold_seconds = float(hold)
                if not math.isfinite(hold_seconds) or hold_seconds < 0.0:
                    raise ValueError("touch hold must be finite and nonnegative")
            part_id = self._touched_part()
            event = {
                "kind": "touch",
                "part_id": part_id,
                "xy": self._tool_xy.tolist(),
                "tool_tip_xy": self._tool_xy.tolist(),
                "index": len(self._trajectory.events),
            }
            if hold_seconds is not None:
                event["hold"] = hold_seconds
                info["hold"] = hold_seconds
            self._trajectory.events.append(event)
            event.update(tv_record_press(self._tv_remote_state, part_id))
            info["part_id"] = part_id
            if part_id is not None:
                self._touch_counts[part_id] += 1
                if part_id not in self._first_touch:
                    self._first_touch[part_id] = len(self._first_touch)
        elif "engage" in clean:
            info.update(self._engage_bolt(clean["engage"]))
        elif "turn" in clean:
            radians = self._finite_action_number(clean["turn"], "turn")
            speed = self._finite_action_number(clean["speed"], "turn speed", positive=True)
            info.update(self._turn_bolt(radians, speed))
        else:
            info.update(self._disengage_bolt(clean["disengage"]))
        self._trajectory.actions.append(clean)
        if "turn" in clean:
            step_dt = max(self.dt, abs(float(clean["turn"])) / float(clean["speed"]))
        else:
            step_dt = self.dt if hold_seconds is None else self.dt + hold_seconds
        self._append_sample(self._trajectory.times[-1] + step_dt, self._tool_xy)
        return self.state(), False, info

    def _touched_part(self) -> str | None:
        """The part a touch at the tool point registers.  touch_in_order
        scenes render as toys on the robot execution backend, so they are judged by the
        toy's collision shape as the Panda fingertip meets it
        (touch_toys.toy_touch_part); every other scene by part footprint."""
        from .touch_toys import toy_touch_part, toy_touch_shapes, toys_applicable

        assert self.scene is not None
        if toys_applicable(self.scene):
            if self._toy_touch_shapes is None:
                self._toy_touch_shapes = toy_touch_shapes(self.scene)
            return toy_touch_part(self.scene, self._tool_xy, self._toy_touch_shapes)
        candidates: list[tuple[float, str]] = []
        for spec, pose in self.scene.parts:
            if self._tv_remote_state is not None and spec.get("collision") is False:
                continue
            distance = float(np.linalg.norm(self._tool_xy - np.asarray(pose["xy"], dtype=float)))
            if distance <= footprint_radius(spec):
                candidates.append((distance, str(spec["id"])))
        return min(candidates, default=(math.inf, None), key=lambda value: (value[0], value[1]))[1]

    def _stylus_step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if not isinstance(action, dict):
            raise TypeError("action must be a dictionary")
        if set(action) == {"pen"}:
            if action["pen"] not in ("down", "up"):
                raise ValueError("action.pen must be 'down' or 'up'")
            clean = canonicalize(action, "action")
            self._pen = str(clean["pen"])
            self._trajectory.actions.append(clean)
            self._append_sample(self._trajectory.times[-1] + self.dt, self._tool_xy)
            self._trajectory.events.append(
                {
                    "kind": f"pen_{self._pen}",
                    "t": self._trajectory.times[-1],
                    "xy": self._tool_xy.tolist(),
                }
            )
            return self.state(), False, {"elapsed": self.dt}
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
        start = self._tool_xy.copy()
        target = np.asarray(point, dtype=float)
        if not np.all(np.isfinite(target)):
            raise ValueError("goto must contain finite numbers")
        distance = float(np.linalg.norm(target - start))
        duration = distance / float(speed) if distance > 0.0 else self.dt
        self._trajectory.actions.append(clean)
        self._sample_segment(start, target, duration)
        self._tool_xy = target
        return self.state(), False, {"elapsed": duration, "distance": distance}

    def _sample_segment(
        self, start: np.ndarray, target: np.ndarray, duration: float
    ) -> None:
        steps = max(1, int(math.ceil(duration / self.dt - 1e-12)))
        start_time = self._trajectory.times[-1]
        for index in range(1, steps + 1):
            elapsed = duration if index == steps else index * self.dt
            alpha = _min_jerk(elapsed / duration)
            self._append_sample(
                start_time + elapsed, start + alpha * (target - start)
            )

    def hold(self, duration: float) -> None:
        """Hold a stylus pose while recording fixed-step samples."""

        if self.scene is None:
            raise RuntimeError("reset(scene) must be called before hold")
        if self._mode != "stylus":
            raise ValueError("hold is available only in stylus mode")
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not math.isfinite(duration)
            or duration <= 0.0
        ):
            raise ValueError("duration must be a finite positive number")
        self._sample_segment(self._tool_xy, self._tool_xy, float(duration))

    def _append_sample(self, time: float, xy: np.ndarray) -> None:
        self._trajectory.times.append(float(time))
        self._trajectory.tool_xy.append([float(xy[0]), float(xy[1])])
        if self._mode in ("suction", "gripper"):
            self._trajectory.tool_extra.setdefault("held_obj", []).append(
                self._held_obj
            )
        else:
            self._trajectory.tool_extra.setdefault("pen", []).append(self._pen)

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    @property
    def metadata(self) -> dict[str, Any]:
        """Visual provenance excluded from Scene identity and evaluator state."""

        if self.scene is None:
            raise RuntimeError("environment has not been reset")
        return copy.deepcopy(self._metadata)

    def _bolt_state_payload(self, part_id: str) -> dict[str, Any]:
        if not self._fastener_drive_active or part_id not in self._bolt_states:
            return {}
        state = self._bolt_states[part_id]
        seat_depth = float(state["seat_depth"])
        target = float(state["seat_target"])
        tolerance = float(state["seat_tolerance"])
        return {
            "seat_depth": seat_depth,
            "turn_radians": float(state["turn_radians"]),
            "seat_target": target,
            "driven_home": abs(seat_depth - target) <= tolerance,
        }

    def state(self) -> dict[str, Any]:
        if self.scene is None:
            raise RuntimeError("environment has not been reset")
        if self._mode in ("suction", "gripper"):
            return self._suction_state()
        parts = []
        for spec, pose in self.scene.parts:
            part_id = str(spec["id"])
            entry = {
                "id": part_id,
                "spec": copy.deepcopy(spec),
                "pose": copy.deepcopy(pose),
                "touch_count": int(self._touch_counts[part_id]),
                "first_touch_order": self._first_touch.get(part_id),
            }
            entry.update(self._bolt_state_payload(part_id))
            parts.append(entry)
        physical_state = []
        for spec, pose in self.scene.parts:
            part_id = str(spec["id"])
            entry = {"id": part_id, "pose": copy.deepcopy(pose)}
            entry.update(self._bolt_state_payload(part_id))
            physical_state.append(entry)
        return {
            "parts": parts,
            "tool_xy": self._tool_xy.tolist(),
            "stylus": {"xy": self._tool_xy.tolist(), "pen": self._pen},
            "trace": [
                {"t": float(time), "xy": copy.deepcopy(xy), "pen": "down"}
                for time, xy, pen in zip(
                    self._trajectory.times,
                    self._trajectory.tool_xy,
                    self._trajectory.tool_extra.get("pen", []),
                )
                if pen == "down"
            ],
            "forbidden_regions": copy.deepcopy(
                self.scene.table.get("forbidden_regions", [])
            ),
            "obstacles": [
                {"id": str(spec["id"]), "spec": copy.deepcopy(spec), "pose": copy.deepcopy(pose)}
                for spec, pose in self.scene.parts
                if spec["kind"] == "LatchedPanel"
            ],
            "touch_events": copy.deepcopy(self._trajectory.events),
            "physical_state": copy.deepcopy(physical_state),
            "terminal_state": copy.deepcopy(physical_state),
            **({"tv_remote": copy.deepcopy(self._tv_remote_state)} if self._tv_remote_state is not None else {}),
        }

    def _support_graph_payload(self) -> dict[str, Any]:
        by_child: dict[str, list[str]] = {}
        for block in self._block_objects():
            if block.get("toppled") is True or str(block["id"]) == self._held_obj:
                continue
            support_set = self._block_stability(block)["support_set"]
            if support_set:
                by_child[str(block["id"])] = copy.deepcopy(support_set)
        rests_on = [
            {"child": child, "parents": copy.deepcopy(parents)}
            for child, parents in sorted(by_child.items())
        ]
        return {"rests_on": rests_on, "by_child": by_child}

    def _block_states_payload(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for block in self._block_objects():
            stability = self._block_stability(block)
            result.append(
                {
                    "id": str(block["id"]),
                    "spec": copy.deepcopy(block["spec"]),
                    "pose": copy.deepcopy(block["pose"]),
                    "held": str(block["id"]) == self._held_obj,
                    "toppled": bool(block.get("toppled", False)),
                    "support_set": copy.deepcopy(stability["support_set"]),
                    "support_polygon": copy.deepcopy(stability["support_polygon"]),
                    "support_margin": float(stability["support_margin"]),
                    "stable": bool(stability["stable"]),
                    "top_z": float(self._block_top_z(block)),
                }
            )
        return result

    def _suction_state(self) -> dict[str, Any]:
        objects = copy.deepcopy(self._objects)
        receptacles = copy.deepcopy(self._receptacles)
        parts = [
            {
                "id": str(obj["id"]),
                "spec": copy.deepcopy(obj["spec"]),
                "pose": copy.deepcopy(obj["pose"]),
            }
            for obj in objects
        ]
        terminal = {
            "objects": copy.deepcopy(objects),
            "occupancy": copy.deepcopy(self._occupancy),
            "held_obj": self._held_obj,
        }
        state = {
            "parts": parts,
            "objects": objects,
            "receptacles": receptacles,
            "occupancy": copy.deepcopy(self._occupancy),
            "held_obj": self._held_obj,
            "pick_place_events": copy.deepcopy(self._pick_place_events),
            "tool_xy": self._tool_xy.tolist(),
            "tool": {"xy": self._tool_xy.tolist(), "held_obj": self._held_obj},
            "physical_state": copy.deepcopy(terminal),
            "terminal_state": terminal,
            "touch_events": [],
        }
        if self._has_blocks:
            support_graph = self._support_graph_payload()
            block_states = self._block_states_payload()
            release_events = [
                copy.deepcopy(event)
                for event in self._pick_place_events
                if event.get("kind") == "place" and event.get("block_id") is not None
            ]
            state.update(
                {
                    "support_graph": support_graph,
                    "block_states": block_states,
                    "release_events": release_events,
                    "topple_events": copy.deepcopy(self._topple_events),
                }
            )
            terminal.update(
                {
                    "support_graph": copy.deepcopy(support_graph),
                    "block_states": copy.deepcopy(block_states),
                    "topple_events": copy.deepcopy(self._topple_events),
                }
            )
            state["physical_state"] = copy.deepcopy(terminal)
        return state


TabletopEnv = SpecTabletopEnv


def _part_instance(spec: dict[str, Any]):
    kind = str(spec["kind"])
    cls = PART_TYPES[kind]
    allowed = set(cls.__dataclass_fields__).difference({"kind", "id"})
    kwargs = {key: value for key, value in spec.items() if key in allowed}
    return cls(**kwargs)


def _asset_directory(scene: Scene) -> Path:
    # Concurrency contract: multiple processes may share this cache. Every
    # file written into it must be published atomically (write to a temp
    # name in the same directory, then os.replace — see assetgen.atomic)
    # and existing files are treated as immutable. Note corrupt files
    # therefore persist until the cache is deleted manually.
    uid = getattr(os, "getuid", lambda: 0)()
    root = Path(tempfile.gettempdir()) / f"vifbench_mj_assets_{uid}" / scene.uid
    root.mkdir(parents=True, exist_ok=True)
    return root


def _material_finish(name: str) -> tuple[float, float, float]:
    """Return a restrained finish that preserves texture while reading in 3D."""

    if name == "alu":
        return 0.82, 0.76, 0.18
    if name == "rubber_cap" or is_cap_texture(name):
        return 0.05, 0.08, 0.0
    if name == "oak":
        return 0.08, 0.10, 0.0
    if name.startswith("powder_"):
        return 0.16, 0.22, 0.0
    return 0.12, 0.18, 0.0


def _xml_for_scene(
    scene: Scene,
    *,
    cursor: bool = False,
    trail_segments: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> str:
    from .touch_toys import require_no_legacy_touch_look

    # touch_in_order is toys-only (2026-10-13): this abstract renderer would
    # draw the archived part look, so touch scenes are refused here (spec
    # execution backend images, a3 cursor clips).
    require_no_legacy_touch_look(scene, "tabletop renderer")
    work = _asset_directory(scene)
    table_material = str(scene.table.get("material", "oak"))
    table_size = scene.table.get("size", [0.24, 0.20, 0.008])
    if len(table_size) != 3:
        raise ValueError("table.size must contain three half-extents")
    statistic_center, statistic_extent = tabletop_model_statistic(table_size)
    # Workpiece kinds are primitive-solid parts emitted inline below; they
    # have no assetgen part class and no texture bank entry.
    parts = [
        None
        if spec["kind"] in ("Workpiece", "WorkpieceBolt")
        or is_realistic_object(scene.table, spec)
        else _part_instance(spec)
        for spec, _ in scene.parts
    ]
    suction = str(scene.table.get("mode", "touch")) in (
        "suction",
        "gripper",
    )
    cap_materials = {
        cap_texture_name(part.material)
        for (spec, _), part in zip(scene.parts, parts)
        if spec["kind"] == "BezelButton" and part is not None
    }
    needed = sorted(
        {
            table_material,
            *(part.material for part in parts if part is not None),
            *cap_materials,
        }
    )
    textures = render_bank(work, seed=scene.seed, names=needed)
    backdrop = emit_backdrop_mjcf(
        scene.seed,
        work,
        prefix="vif_backdrop",
        tabletop_z=0.0,
        table_half_size=table_size,
        absolute_texture_paths=False,
    )
    defaults: list[str] = []
    assets: list[str] = []
    for name, filename in textures.items():
        specular, shininess, reflectance = _material_finish(name)
        assets.append(
            f'<texture name="tex_{name}" type="2d" file="{html.escape(filename)}"/>'
            f'<material name="mat_{name}" texture="tex_{name}" specular="{specular}" '
            f'shininess="{shininess}" reflectance="{reflectance}"/>'
        )
    assets.append(backdrop.assets_xml)
    # Scene material names are also used by family parts (notably ``alu``).  A
    # dedicated table material avoids wood-texturing those parts while giving
    # the household tabletop a genuinely matte finish.
    table_surface_material = "tabletop_surface_material"
    assets.append(
        f'<material name="{table_surface_material}" texture="vif_backdrop_table_tex" '
        'texrepeat="1 1" texuniform="true" rgba="0.6 0.6 0.6 1" '
        'specular="0.08" shininess="0.08" reflectance="0"/>'
    )

    bodies: list[str] = []
    for index, ((spec, pose), part) in enumerate(zip(scene.parts, parts)):
        x, y = (float(value) for value in pose["xy"])
        z = float(pose.get("z", 0.0))
        yaw = float(pose["yaw"])
        part_id = html.escape(str(spec["id"]), quote=True)
        realistic = is_realistic_object(scene.table, spec)
        if realistic:
            bundle = emit_asset_object_mjcf(
                spec,
                instance_name=f"{index}_{spec['id']}",
                collision_name=f"geom_{spec['id']}",
                asset_root=spec.get("asset_root"),
            )
            defaults.append(bundle.defaults_xml)
            assets.append(bundle.assets_xml)
            mocap = ' mocap="true"' if suction else ""
            # Shipped collider geoms are deliberately massless; carry the
            # serialized prior mass on an explicit inertial (mirrors robot.py).
            width, depth, height = asset_object_dimensions(spec)
            mass = float(spec["asset_mass_kg"])
            if not math.isfinite(mass) or mass <= 0.0:
                raise ValueError("asset_mass_kg must be finite and positive")
            inertia = (
                mass * (depth**2 + height**2) / 12.0,
                mass * (width**2 + height**2) / 12.0,
                mass * (width**2 + depth**2) / 12.0,
            )
            inertial = (
                f'<inertial pos="0 0 {height / 2.0:.9g}" mass="{mass:.17g}" '
                f'diaginertia="{inertia[0]:.9g} {inertia[1]:.9g} {inertia[2]:.9g}"/>'
            )
            bodies.append(
                f'<body name="body_{part_id}"{mocap} '
                f'pos="{x:.9g} {y:.9g} {z:.9g}" euler="0 0 {yaw:.9g}">'
                f"{inertial}{bundle.body_children_xml}</body>"
            )
            continue
        marker = ""
        marker_rgb = spec.get("identity_rgb")
        if marker_rgb is not None and not (
            scene.table.get("block_build_large") is True
            and spec.get("identity_marker", True) is False
        ):
            if not isinstance(marker_rgb, list) or len(marker_rgb) != 3:
                raise ValueError("part identity_rgb must contain three channels")
            rgba = [float(value) / 255.0 for value in marker_rgb]
            if not all(0.0 <= value <= 1.0 for value in rgba):
                raise ValueError("part identity_rgb channels must lie in [0,255]")
            marker_name = f"identity_marker_{index}"
            assets.append(
                f'<material name="{marker_name}" rgba="'
                f'{" ".join(f"{value:.6g}" for value in rgba)} 1" emission="0.8"/>'
            )
            top = part_height(spec) + 0.001
            marker = (
                f'<geom name="marker_{part_id}" type="cylinder" size="0.008 0.001" '
                f'pos="0 0 {top:.9g}" material="{marker_name}" '
                'contype="0" conaffinity="0"/>'
            )
        if spec["kind"] == "Block":
            marker_name = f"block_mark_material_{index}"
            marker_rgb = spec.get("identity_rgb", [28, 28, 26])
            if not isinstance(marker_rgb, list) or len(marker_rgb) != 3:
                raise ValueError("Block identity_rgb must contain three channels")
            rgba = [float(value) / 255.0 for value in marker_rgb]
            if not all(0.0 <= value <= 1.0 for value in rgba):
                raise ValueError("Block identity_rgb channels must lie in [0,255]")
            assets.append(
                f'<material name="{marker_name}" rgba="'
                f'{" ".join(f"{value:.6g}" for value in rgba)} 1" emission="0.18"/>'
            )
            top = part_height(spec) + 0.00065
            radius = min(block_dimensions(spec)[:2]) * 0.045
            marker += "".join(
                f'<geom name="block_mark_{part_id}_{mark_index}" type="cylinder" '
                f'size="{radius:.9g} 0.00035" '
                f'pos="{dx:.9g} {dy:.9g} {top:.9g}" material="{marker_name}" '
                'contype="0" conaffinity="0"/>'
                for mark_index, (dx, dy) in enumerate(block_mark_offsets(spec))
            )
        if spec.get("decals") is not None:
            decal_assets, decal_geoms = part_decals(
                spec, yaw=yaw, top_z=part_height(spec), prefix=f"part_decal_{index}"
            )
            assets.append(decals_to_xml(decal_assets))
            marker += decals_to_xml(decal_geoms)
        mocap = ' mocap="true"' if suction else ""
        if spec["kind"] == "Workpiece":
            rgb = [float(value) / 255.0 for value in spec.get("rgb", [90, 110, 140])]
            material_name = f"workpiece_material_{index}"
            assets.append(
                f'<material name="{material_name}" rgba="'
                f'{" ".join(f"{value:.6g}" for value in rgb)} 1" '
                'specular="0.5" shininess="0.45"/>'
            )
            solids = []
            for geom_index, geom in enumerate(spec["geoms"]):
                size = " ".join(f"{float(v):.9g}" for v in geom["size"])
                gpos = " ".join(f"{float(v):.9g}" for v in geom["pos"])
                euler = geom.get("euler")
                euler_attr = (
                    f' euler="{" ".join(f"{float(v):.9g}" for v in euler)}"'
                    if euler is not None
                    else ""
                )
                collision_attr = ' contype="0" conaffinity="0"' if spec.get("collision") is False else ""
                solids.append(
                    f'<geom name="geom_{part_id}_{geom_index}" '
                    f'type="{geom["type"]}" size="{size}" pos="{gpos}"'
                    f'{euler_attr}{collision_attr} material="{material_name}"/>'
                )
            bodies.append(
                f'<body name="body_{part_id}" pos="{x:.9g} {y:.9g} {z:.9g}" '
                f'euler="0 0 {yaw:.9g}">{"".join(solids)}</body>'
            )
            continue
        if spec["kind"] == "WorkpieceBolt":
            mount_z = float(spec["mount_z"])
            head_radius = float(spec.get("head_radius", 0.0062))
            hub_radius = min(0.0030, 0.48 * head_radius)
            bodies.append(
                f'<body name="body_{part_id}" pos="{x:.9g} {y:.9g} {z:.9g}">'
                f'<geom name="geom_{part_id}" type="cylinder" '
                f'size="{head_radius:.9g} 0.0028" pos="0 0 {mount_z + 0.0028:.9g}" '
                'rgba="0.20 0.21 0.25 1"/>'
                f'<geom name="geom_{part_id}_hub" type="cylinder" '
                f'size="{hub_radius:.9g} 0.0014" pos="0 0 {mount_z + 0.0070:.9g}" '
                'rgba="0.20 0.21 0.25 1"/>'
                "</body>"
            )
            continue
        if spec["kind"] == "BezelButton":
            radius = float(spec.get("radius", 0.024))
            bezel_height = float(spec.get("bezel_height", 0.010))
            cap_radius = radius * float(spec.get("cap_radius_ratio", 0.78))
            cap_height = float(spec.get("cap_height", 0.007))
            cap_material = html.escape(cap_texture_name(part.material))
            bezel_mesh = f"bezel_mesh_{index}"
            bezel_obj = work / f"part_{index}_bezel.obj"
            write_obj(bezel_obj, *part.bezel_mesh())
            assets.append(
                f'<mesh name="{bezel_mesh}" file="{html.escape(bezel_obj.name)}"/>'
            )
            bodies.append(
                f'<body name="body_{part_id}"{mocap} pos="{x:.9g} {y:.9g} {z:.9g}">'
                f'<geom name="geom_{part_id}_base" type="mesh" mesh="{bezel_mesh}" '
                f'material="mat_{html.escape(part.material)}" euler="0 0 {yaw:.9g}"/>'
                f'<body name="cap_body_{part_id}" pos="0 0 {bezel_height:.9g}">'
                f'<geom name="geom_{part_id}" type="cylinder" '
                f'size="{cap_radius:.9g} {cap_height / 2.0:.9g}" '
                f'pos="0 0 {cap_height / 2.0:.9g}" '
                f'material="mat_{cap_material}" euler="0 0 {yaw:.9g}"/>'
                f"{marker}"
                "</body>"
                "</body>"
            )
        else:
            bundle = part.compile(work, f"part_{index}")
            assets.append(
                f'<mesh name="mesh_{index}" file="{html.escape(bundle["obj"])}"/>'
            )
            bodies.append(
                f'<body name="body_{part_id}"{mocap} pos="{x:.9g} {y:.9g} {z:.9g}">'
                f'<geom name="geom_{part_id}" type="mesh" mesh="mesh_{index}" '
                f'material="mat_{html.escape(part.material)}" euler="0 0 {yaw:.9g}"/>'
                f"{marker}"
                "</body>"
            )

    receptacle_geoms: list[str] = []
    receptacle_style = scene.table.get("receptacle_geometry_style")
    for receptacle_index, receptacle in enumerate(scene.table.get("receptacles", [])):
        if not isinstance(receptacle, dict):
            raise TypeError("table.receptacles entries must be dictionaries")
        xy = receptacle.get("xy")
        rgb = receptacle.get("rgb", [245, 245, 245])
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or not isinstance(rgb, list)
            or len(rgb) != 3
        ):
            raise ValueError("rendered receptacles require xy and three-channel rgb")
        center = np.asarray(xy, dtype=float)
        receptacle_z = float(receptacle.get("z", 0.0))
        if not math.isfinite(receptacle_z):
            raise ValueError("receptacle z must be finite")
        if receptacle_style is None:
            color = [float(value) / 255.0 for value in rgb]
            if not all(0.0 <= value <= 1.0 for value in color):
                raise ValueError("receptacle rgb channels must lie in [0,255]")
            material_name = f"slot_ring_material_{receptacle_index}"
            assets.append(
                f'<material name="{material_name}" rgba="'
                f'{" ".join(f"{value:.6g}" for value in color)} 1" emission="0.55"/>'
            )
            radius = float(receptacle.get("visual_radius", 0.032))
            width = float(receptacle.get("ring_width", 0.004))
            if radius <= 0.0 or width <= 0.0 or width >= radius:
                raise ValueError("receptacle visual radius and ring width are invalid")
            receptacle_geoms.extend(
                [
                    f'<geom name="slot_ring_{receptacle_index}" type="cylinder" '
                    f'size="{radius:.9g} 0.00055" '
                    f'pos="{center[0]:.9g} {center[1]:.9g} {receptacle_z + 0.00065:.9g}" '
                    f'material="{material_name}" contype="0" conaffinity="0"/>',
                    f'<geom name="slot_ring_hole_{receptacle_index}" type="cylinder" '
                    f'size="{radius - width:.9g} 0.00055" '
                    f'pos="{center[0]:.9g} {center[1]:.9g} {receptacle_z + 0.00125:.9g}" '
                    f'material="{table_surface_material}" '
                    'contype="0" conaffinity="0"/>',
                ]
            )
            continue

        colors = receptacle_material_colors(receptacle, receptacle_style)
        material_names = {
            role: f"slot_{role}_material_{receptacle_index}"
            for role in ("surface", "border")
        }
        specular, shininess, reflectance = receptacle_material_finish(
            str(receptacle_style["kind"])
        )
        for role, rgba in colors.items():
            assets.append(
                f'<material name="{material_names[role]}" rgba="'
                f'{" ".join(f"{value:.6g}" for value in rgba)} 1" '
                f'specular="{specular}" shininess="{shininess}" '
                f'reflectance="{reflectance}" emission="0"/>'
            )
        if receptacle_style["kind"] == "ceramic_plate":
            shoulder_mesh = f"slot_plate_shoulder_mesh_{receptacle_index}"
            shoulder_obj = work / f"{shoulder_mesh}.obj"
            write_obj(
                shoulder_obj,
                *receptacle_plate_shoulder_mesh(receptacle, receptacle_style),
            )
            assets.append(
                f'<mesh name="{shoulder_mesh}" file="{html.escape(shoulder_obj.name)}"/>'
            )
            receptacle_geoms.append(
                f'<geom name="slot_plate_shoulder_visual_{receptacle_index}" type="mesh" '
                f'mesh="{shoulder_mesh}" pos="{center[0]:.9g} {center[1]:.9g} {receptacle_z:.9g}" '
                f'material="{material_names["surface"]}" contype="0" conaffinity="0"/>'
            )
        for primitive in receptacle_geometry_primitives(receptacle, receptacle_style, receptacle_index):
            attributes = [
                f'name="{primitive["name"]}"',
                f'type="{primitive["type"]}"',
            ]
            if primitive["visible"]:
                attributes.append(
                    f'material="{material_names[primitive["role"]]}"'
                )
            else:
                attributes.append('rgba="0 0 0 0"')
            if "size" in primitive:
                attributes.append(
                    'size="' + " ".join(f"{float(v):.9g}" for v in primitive["size"]) + '"'
                )
            if "pos" in primitive:
                local = primitive["pos"]
                attributes.append(
                    f'pos="{center[0] + float(local[0]):.9g} '
                    f'{center[1] + float(local[1]):.9g} '
                    f'{receptacle_z + float(local[2]):.9g}"'
                )
            if "fromto" in primitive:
                local = primitive["fromto"]
                world = [
                    center[0] + float(local[0]), center[1] + float(local[1]), receptacle_z + float(local[2]),
                    center[0] + float(local[3]), center[1] + float(local[4]), receptacle_z + float(local[5]),
                ]
                attributes.append(
                    'fromto="' + " ".join(f"{value:.9g}" for value in world) + '"'
                )
            if primitive["collision"]:
                friction = " ".join(
                    f"{float(value):.9g}" for value in receptacle_style["friction"]
                )
                attributes.extend(
                    [
                        'contype="1"',
                        'conaffinity="1"',
                        f'friction="{friction}"',
                        'solref="0.006 1"',
                        'solimp="0.97 0.995 0.0005"',
                    ]
                )
            else:
                attributes.extend(['contype="0"', 'conaffinity="0"'])
            receptacle_geoms.append("<geom " + " ".join(attributes) + "/>")

    table_decal_assets, table_decal_geoms = table_decals(
        scene.table, prefix="table_decal"
    )
    assets.append(decals_to_xml(table_decal_assets))
    receptacle_geoms.append(decals_to_xml(table_decal_geoms))

    camera = scene.camera
    pos = camera.get("pos", [0.32, -0.42, 0.42])
    xyaxes = camera.get("xyaxes", [0.8, 0.6, 0.0, -0.27, 0.36, 0.89])
    resolution = camera["resolution"]
    fovy = float(camera.get("fovy", 45.0))
    cursor_rgba = "0.88 0.88 0.88 0.68" if suction else "0.95 0.08 0.85 1"
    cursor_body = (
        '<body name="ghost_cursor" mocap="true" pos="0 0 0.05">'
        f'<geom type="sphere" size="0.011" rgba="{cursor_rgba}" '
        'contype="0" conaffinity="0"/></body>'
        if cursor
        else ""
    )
    trail_geoms = []
    for index, (start, end) in enumerate(trail_segments or []):
        values = [
            float(start[0]),
            float(start[1]),
            0.004,
            float(end[0]),
            float(end[1]),
            0.004,
        ]
        # A dwell holds the tool still, so consecutive samples are equal or
        # separated only by float noise, and MuJoCo rejects the degenerate
        # capsule that produces (measured in-scene: a 6.6 um segment is enough
        # to fail compilation). Anything shorter than 0.1 mm is drawn as a dot
        # instead — 25x below the 2.5 mm trail radius, so the trail looks the
        # same either way. The formatted endpoints are compared as well, since
        # %.9g can collapse two distinct floats onto one string.
        # Measured on `values`, not on the source points: the trail is drawn
        # flat, so a caller passing 3D samples would otherwise get a length
        # inflated by a z difference the geom never renders.
        formatted = [f"{value:.9g}" for value in values]
        length = math.hypot(values[3] - values[0], values[4] - values[1])
        if length < 1e-4 or formatted[:3] == formatted[3:]:
            trail_geoms.append(
                f'<geom name="trace_{index}" type="sphere" size="0.0032" '
                f'pos="{formatted[0]} {formatted[1]} 0.004" '
                'rgba="0.05 0.72 0.92 0.88" contype="0" conaffinity="0"/>'
            )
        else:
            trail_geoms.append(
                f'<geom name="trace_{index}" type="capsule" size="0.0025" '
                f'fromto="{" ".join(formatted)}" '
                'rgba="0.05 0.72 0.92 0.88" contype="0" conaffinity="0"/>'
            )
    start_marker = scene.table.get("start_marker", [-0.20, -0.15])
    start_rgba = "0.22 0.22 0.22 1" if suction else "0.2 0.85 0.3 1"
    start_marker_xml = ""
    if bool(scene.table.get("start_marker_visible", True)):
        start_marker_xml = (
            '<geom name="start_marker" type="cylinder" size="0.008 0.001" '
            f'pos="{float(start_marker[0]):.9g} {float(start_marker[1]):.9g} 0.001" '
            f'rgba="{start_rgba}" contype="0" conaffinity="0"/>'
        )
    xml = f"""
<mujoco model="vifbench_tabletop">
  <compiler angle="radian" meshdir="{html.escape(str(work), quote=True)}" texturedir="{html.escape(str(work), quote=True)}"/>
  <statistic center="{' '.join(f'{value:.9g}' for value in statistic_center)}" extent="{statistic_extent:.9g}"/>
  {''.join(defaults)}
  <visual>
    <global offwidth="{int(resolution[0])}" offheight="{int(resolution[1])}"/>
    <headlight ambient="0.32 0.32 0.31" diffuse="0.22 0.22 0.22" specular="0.05 0.05 0.05"/>
    <quality shadowsize="8192"/>
  </visual>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <light pos="-0.42 0.38 1.05" dir="0.18 -0.16 -1.0" diffuse="0.328 0.320 0.300" specular="0.128 0.120 0.112" directional="true" castshadow="true"/>
    <light pos="0.35 -0.35 0.75" dir="-0.25 0.25 -0.85" diffuse="0.152 0.164 0.184" specular="0.040 0.044 0.052" directional="true" castshadow="false"/>
    {backdrop.worldbody_xml}
    <geom name="table" type="box" size="{' '.join(str(float(v)) for v in table_size)}" pos="0 0 {-float(table_size[2]):.9g}" material="{table_surface_material}"/>
    {start_marker_xml}
    {''.join(bodies)}
    {''.join(receptacle_geoms)}
    {''.join(trail_geoms)}
    {cursor_body}
    <camera name="render_camera" pos="{' '.join(str(float(v)) for v in pos)}" xyaxes="{' '.join(str(float(v)) for v in xyaxes)}" fovy="{fovy:.9g}"/>
  </worldbody>
</mujoco>
""".strip()
    from .render_style import style_tabletop_xml

    xml = style_tabletop_xml(xml, camera_pos=pos, work_dir=work)
    return xml


def build_mj_scene(scene: Scene) -> str:
    """Compile assetgen meshes/textures and return deterministic MJCF XML."""
    return _xml_for_scene(scene)


def _apply_tabletop_render_style(model: Any) -> None:
    """Complete the shared cozy tabletop artwork before rendering."""
    from .render_style import apply_render_style

    apply_render_style(model)


def _with_camera(scene: Scene, camera: dict[str, Any] | None) -> Scene:
    if camera is None or camera == scene.camera:
        return scene
    return Scene(
        parts=scene.parts,
        table=scene.table,
        camera=camera,
        seed=scene.seed,
        mujoco_version=scene.mujoco_version,
    )


def _trace_segments(
    points: list[np.ndarray], pen: list[bool]
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[int]]:
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    reveals: list[int] = []
    for index, (point, down) in enumerate(zip(points, pen)):
        if not down:
            continue
        previous = point if index == 0 or not pen[index - 1] else points[index - 1]
        segments.append((np.asarray(previous, dtype=float), np.asarray(point, dtype=float)))
        reveals.append(index)
    return segments, reveals


def render_test_image(
    scene: Scene,
    camera: dict[str, Any] | None = None,
    *,
    trace: Trajectory | list[Any] | None = None,
    stylus_xy: list[float] | None = None,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> np.ndarray:
    import mujoco

    rendered_scene = _with_camera(scene, camera)
    points: list[np.ndarray] = []
    pen: list[bool] = []
    if isinstance(trace, Trajectory):
        points = [np.asarray(value, dtype=float) for value in trace.tool_xy]
        pen = [value == "down" or value is True for value in trace.tool_extra.get("pen", [])]
    elif trace is not None:
        for value in trace:
            if isinstance(value, dict):
                points.append(np.asarray(value["xy"], dtype=float))
                pen.append(value.get("pen", "down") == "down")
            else:
                points.append(np.asarray(value, dtype=float))
                pen.append(True)
    segments, _ = _trace_segments(points, pen)
    cursor = stylus_xy is not None
    model = mujoco.MjModel.from_xml_string(
        _xml_for_scene(rendered_scene, cursor=cursor, trail_segments=segments)
    )
    _apply_tabletop_render_style(model)
    data = mujoco.MjData(model)
    remote_state = tv_initial_state(rendered_scene.table)
    remote_display_ids = tv_display_ids(model, remote_state, robot=False)
    tv_update_display(model, remote_state, remote_display_ids)
    _set_obj_mocaps(model, data, rendered_scene)
    if cursor:
        cursor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "ghost_cursor"
        )
        cursor_mocap = int(model.body_mocapid[cursor_id])
        data.mocap_pos[cursor_mocap] = [
            float(stylus_xy[0]),
            float(stylus_xy[1]),
            0.012,
        ]
    mujoco.mj_forward(model, data)
    width, height = rendered_scene.camera["resolution"]
    with SupersampledRenderer(
        model,
        width=int(width),
        height=int(height),
        supersample=supersample,
        mujoco_module=mujoco,
    ) as renderer:
        return renderer.render(data, camera="render_camera")


def _min_jerk(alpha: float) -> float:
    value = float(np.clip(alpha, 0.0, 1.0))
    return value**3 * (10.0 - 15.0 * value + 6.0 * value**2)


def timed_demo_script(scene: Scene, script: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate timestamps, synthesizing the legacy schedule when necessary."""

    if not isinstance(script, list) or not script:
        raise ValueError("demo script must be a non-empty list")
    has_timestamps = ["t" in step for step in script]
    if any(has_timestamps) and not all(has_timestamps):
        raise ValueError("demo script timestamps must be present on every step")
    if all(has_timestamps):
        result: list[dict[str, Any]] = []
        previous = -math.inf
        for step in script:
            time = float(step["t"])
            if not math.isfinite(time) or time < previous:
                raise ValueError("demo script timestamps must be finite and nondecreasing")
            result.append({**copy.deepcopy(step), "t": time})
            previous = time
        return result

    current = np.asarray(scene.table.get("start_marker", [-0.20, -0.15]), dtype=float)
    time = 0.0
    result = []
    for step in script:
        copied = copy.deepcopy(step)
        if "goto" in step:
            target = np.asarray(step["goto"], dtype=float)
            distance = float(np.linalg.norm(target - current))
            time += max(0.5, math.ceil(distance / 0.18 / 0.25) * 0.25)
            current = target
        elif step.get("touch") is True:
            time += 1.0 if "hold" not in step else 0.5 + float(step["hold"])
        elif "engage" in step:
            time += 0.5
            target = _part_xy(scene, step["engage"])
            if target is not None:
                current = target
        elif "turn" in step:
            radians = float(step["turn"])
            speed = float(step["speed"])
            if not math.isfinite(radians) or not math.isfinite(speed) or speed <= 0.0:
                raise ValueError("turn actions require finite radians and positive speed")
            time += max(0.25, abs(radians) / speed)
        elif step.get("disengage") is True:
            time += 0.5
        elif "xy" in step:
            target = np.asarray(step["xy"], dtype=float)
            distance = float(np.linalg.norm(target - current))
            time += max(0.5, math.ceil(distance / 0.18 / 0.25) * 0.25)
            if step.get("event") == "touch":
                time += 1.0
            current = target
        else:
            raise ValueError(f"unsupported demo script step: {step!r}")
        copied["t"] = time
        result.append(copied)
    return result


def demo_duration(scene: Scene, script: list[dict[str, Any]], fps: float = VIDEO_FPS) -> float:
    timed = timed_demo_script(scene, script)
    return max(float(timed[-1]["t"]), 1.0 / float(fps))


def part_height(spec: dict[str, Any]) -> float:
    """Standing height of an assetgen part (shared with the robot execution backend)."""

    if spec.get("asset_ref"):
        return asset_object_dimensions(spec)[2]
    kind = str(spec["kind"])
    if kind == "Toy":
        from .touch_toys import toy_height

        return toy_height(spec)
    if kind == "BezelButton":
        return float(spec.get("bezel_height", 0.010)) + float(
            spec.get("cap_height", 0.007)
        )
    if kind == "HexBolt":
        return 0.0025 + float(spec.get("head_height", 0.006)) + float(
            spec.get("shank_height", 0.006)
        )
    if kind == "Token":
        return float(spec.get("thickness", 0.007))
    if kind == "Block":
        return block_dimensions(spec)[2]
    if kind == "LatchedPanel":
        base = 0.003 + float(spec.get("thickness", 0.010))
        return base + (
            float(spec.get("post_height", 0.012))
            if spec.get("posts", "diagonal") != "none"
            else 0.0
        )
    if kind == "Workpiece":
        return float(spec["height"])
    if kind == "WorkpieceBolt":
        # mount_z is the scene-frame height of the surface the stud sits on.
        return float(spec["mount_z"]) + 0.0084
    raise ValueError(f"unknown assetgen part kind: {kind!r}")


def _touch_surface_z(scene: Scene, part_id: Any) -> float:
    # The cursor must stay visible at press bottom: pressing to a constant
    # 12 mm sank it INSIDE taller parts (panels/buttons), occluding it from
    # the demo camera and corrupting pixel-policy tracking.  Press to the
    # touched part's top surface plus a margin instead.
    base = 0.012
    if part_id is None:
        return base
    for spec, pose in scene.parts:
        if str(spec["id"]) == str(part_id):
            elevation = float(pose.get("z", 0.0)) if scene.table.get("tv_remote") is not None else 0.0
            return max(base, elevation + part_height(spec) + 0.008)
    return base


def _part_xy(scene: Scene, part_id: Any) -> np.ndarray | None:
    for spec, pose in scene.parts:
        if str(spec["id"]) == str(part_id):
            return np.asarray(pose["xy"], dtype=float)
    return None


def _script_pose(
    scene: Scene,
    script: list[dict[str, Any]],
    time: float,
) -> tuple[np.ndarray, float]:
    # Tall parts (the workpiece family) push the travel plane up so the
    # cursor clears them between presses; for every earlier family the scene
    # maximum stays below the historical 0.055 and renders are unchanged.
    hover_z = max(
        0.055,
        max((part_height(spec) for spec, _ in scene.parts), default=0.0) + 0.030,
    )
    touch_z = 0.012
    current = np.asarray(scene.table.get("start_marker", [-0.20, -0.15]), dtype=float)
    engaged: str | None = None
    previous_time = 0.0
    for step in script:
        end_time = float(step["t"])
        duration = max(end_time - previous_time, 0.0)
        alpha = 1.0 if duration == 0.0 else (time - previous_time) / duration
        if "goto" in step or "xy" in step:
            target = np.asarray(step.get("goto", step.get("xy")), dtype=float)
            if time <= end_time:
                pen_down = step.get("pen") == "down" or step.get("pen") is True
                return (
                    current + _min_jerk(alpha) * (target - current),
                    touch_z if pen_down else hover_z,
                )
            current = target
        elif (
            step.get("touch") is True
            or step.get("pick") is True
            or step.get("place") is True
        ):
            if time <= end_time:
                phase = float(np.clip(alpha, 0.0, 1.0))
                if "hold" in step:
                    elapsed = float(np.clip(time - previous_time, 0.0, duration))
                    hold = max(0.0, float(step["hold"]))
                    transition = min(0.25, max((duration - hold) / 2.0, 0.0))
                    if transition <= 1e-12:
                        dip = 1.0
                    elif elapsed < transition:
                        dip = _min_jerk(elapsed / transition)
                    elif elapsed <= duration - transition:
                        dip = 1.0
                    else:
                        dip = _min_jerk((duration - elapsed) / transition)
                else:
                    dip = _min_jerk(
                        phase * 2.0 if phase <= 0.5 else (1.0 - phase) * 2.0
                    )
                bottom_z = _touch_surface_z(scene, step.get("part_id"))
                return current.copy(), hover_z + dip * (bottom_z - hover_z)
        elif "engage" in step:
            target = _part_xy(scene, step["engage"])
            if target is None:
                target = current.copy()
            if time <= end_time:
                return current + _min_jerk(alpha) * (target - current), hover_z
            current = target
            engaged = str(step["engage"])
        elif "turn" in step:
            if time <= end_time:
                return current.copy(), _touch_surface_z(scene, engaged)
        elif step.get("disengage") is True:
            if time <= end_time:
                return current.copy(), hover_z
            engaged = None
        else:
            raise ValueError(f"unsupported demo script step: {step!r}")
        previous_time = end_time
    return current.copy(), hover_z


def _script_button_offsets(
    scene: Scene,
    script: list[dict[str, Any]],
    time: float,
) -> dict[str, float]:
    """Pose-drive the demonstrated button cap without adding spec physics."""

    current = np.asarray(
        scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
    )
    previous_time = 0.0
    for step in script:
        end_time = float(step["t"])
        duration = max(end_time - previous_time, 0.0)
        if "goto" in step or "xy" in step:
            target = np.asarray(step.get("goto", step.get("xy")), dtype=float)
            if time <= end_time:
                return {}
            current = target
        elif step.get("touch") is True:
            if time <= end_time:
                alpha = 1.0 if duration == 0.0 else (time - previous_time) / duration
                phase = float(np.clip(alpha, 0.0, 1.0))
                if "hold" in step:
                    elapsed = float(np.clip(time - previous_time, 0.0, duration))
                    hold = max(0.0, float(step["hold"]))
                    transition = min(0.25, max((duration - hold) / 2.0, 0.0))
                    if transition <= 1e-12:
                        dip = 1.0
                    elif elapsed < transition:
                        dip = _min_jerk(elapsed / transition)
                    elif elapsed <= duration - transition:
                        dip = 1.0
                    else:
                        dip = _min_jerk((duration - elapsed) / transition)
                else:
                    dip = _min_jerk(
                        phase * 2.0 if phase <= 0.5 else (1.0 - phase) * 2.0
                    )
                candidates: list[tuple[float, str]] = []
                for spec, pose in scene.parts:
                    if spec["kind"] != "BezelButton":
                        continue
                    distance = float(
                        np.linalg.norm(
                            current - np.asarray(pose["xy"], dtype=float)
                        )
                    )
                    if distance <= footprint_radius(spec):
                        candidates.append((distance, str(spec["id"])))
                if candidates:
                    part_id = min(candidates, key=lambda value: (value[0], value[1]))[
                        1
                    ]
                    return {part_id: -BUTTON_VISUAL_TRAVEL * dip}
                return {}
        previous_time = end_time
    return {}


def _set_obj_mocaps(model: Any, data: Any, scene: Scene) -> None:
    """Place suction-scene object mocap bodies at their scene poses."""

    if str(scene.table.get("mode", "touch")) not in ("suction", "gripper"):
        return
    import mujoco

    for spec, pose in scene.parts:
        body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"body_{spec['id']}"
        )
        mocap_id = int(model.body_mocapid[body_id])
        data.mocap_pos[mocap_id] = [
            float(pose["xy"][0]),
            float(pose["xy"][1]),
            float(pose.get("z", 0.0)),
        ]


def _script_obj_positions(
    scene: Scene,
    script: list[dict[str, Any]],
    time: float,
) -> dict[str, np.ndarray]:
    """Return the XY view of the shared non-Block video instruction replay."""
    return {
        part_id: pose["xy"]
        for part_id, pose in _script_obj_poses(scene, script, time).items()
    }


def _script_obj_poses(
    scene: Scene,
    script: list[dict[str, Any]],
    time: float,
) -> dict[str, dict[str, Any]]:
    """Replay XY plus nominal support height after completed placements.

    Event effects apply strictly after their timestamp, matching the original
    XY helper. Only released objects on a named receptacle get its nominal rest
    height; initial, held and off-receptacle objects retain authored elevation.
    This kinematic A3 convention is not a claim about each robot's settled z.
    """
    initial = {str(spec["id"]): pose for spec, pose in scene.parts}
    poses = {
        part_id: {
            "xy": np.asarray(pose["xy"], dtype=float).copy(),
            "z": float(pose.get("z", 0.0)),
            "yaw": float(pose.get("yaw", 0.0)),
        }
        for part_id, pose in initial.items()
    }
    receptacles = {str(receptacle["id"]): receptacle for receptacle in scene.table.get("receptacles", [])}
    style = scene.table.get("receptacle_geometry_style")
    held: str | None = None
    current = np.asarray(scene.table.get("start_marker", [-0.20, -0.15]), dtype=float)
    previous_time = 0.0
    for step in script:
        end_time = float(step["t"])
        duration = max(end_time - previous_time, 0.0)
        if "goto" in step or "xy" in step:
            target = np.asarray(step.get("goto", step.get("xy")), dtype=float)
            if time <= end_time:
                alpha = 1.0 if duration == 0.0 else (time - previous_time) / duration
                point = current + _min_jerk(alpha) * (target - current)
                if held is not None:
                    poses[held]["xy"] = point
                return poses
            current = target
            if held is not None:
                poses[held]["xy"] = current.copy()
        elif step.get("pick") is True:
            if time <= end_time:
                return poses
            held = str(step.get("obj_id", step.get("block_id")))
            poses[held]["xy"] = current.copy()
            poses[held]["z"] = float(initial[held].get("z", 0.0))
        elif step.get("place") is True:
            if held is not None:
                poses[held]["xy"] = current.copy()
            if time <= end_time:
                return poses
            if held is not None:
                receptacle = receptacles.get(str(step.get("receptacle_id")))
                poses[held]["xy"] = np.asarray(receptacle["xy"] if receptacle is not None else current, dtype=float).copy()
                # Asset and primitive body frames have their bottom at z=0.
                # Robot supports translate this same surface by TABLE_TOP_Z;
                # release clearance is an approach height, not a resting z.
                poses[held]["z"] = (
                    float(receptacle.get("z", 0.0)) + receptacle_rest_height(style)
                    if receptacle is not None and style is not None
                    else float(initial[held].get("z", 0.0))
                )
            held = None
        previous_time = end_time
    return poses


def _script_block_poses(
    scene: Scene,
    script: list[dict[str, Any]],
    time: float,
) -> dict[str, dict[str, Any]]:
    """Return semantic Block xyz/yaw poses for an A3 pick/place frame."""

    poses = {
        str(spec["id"]): {
            "xy": np.asarray(pose["xy"], dtype=float).copy(),
            "z": float(pose.get("z", 0.0)),
            "yaw": float(pose.get("yaw", 0.0)),
        }
        for spec, pose in scene.parts
    }
    specs = {str(spec["id"]): spec for spec, _pose in scene.parts}
    receptacles = {
        str(receptacle["id"]): np.asarray(receptacle["xy"], dtype=float)
        for receptacle in scene.table.get("receptacles", [])
    }
    held: str | None = None
    current = np.asarray(
        scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
    )
    previous_time = 0.0

    def carry_z(part_id: str) -> float:
        resting_top = max(
            (
                float(pose["z"] + part_height(specs[other_id]))
                for other_id, pose in poses.items()
                if other_id != part_id
            ),
            default=0.0,
        )
        return resting_top + 0.025

    for step in script:
        end_time = float(step["t"])
        duration = max(end_time - previous_time, 0.0)
        if "goto" in step or "xy" in step:
            target = np.asarray(step.get("goto", step.get("xy")), dtype=float)
            if time <= end_time:
                alpha = (
                    1.0
                    if duration == 0.0
                    else (time - previous_time) / duration
                )
                point = current + _min_jerk(alpha) * (target - current)
                if held is not None:
                    poses[held]["xy"] = point
                    poses[held]["z"] = carry_z(held)
                return poses
            current = target
            if held is not None:
                poses[held]["xy"] = current.copy()
                poses[held]["z"] = carry_z(held)
        elif step.get("pick") is True:
            if time < end_time:
                return poses
            held = str(step.get("block_id", step.get("obj_id")))
            poses[held]["xy"] = current.copy()
            poses[held]["z"] = carry_z(held)
        elif step.get("place") is True:
            if time < end_time:
                return poses
            if held is not None:
                receptacle_id = step.get("receptacle_id")
                poses[held]["xy"] = receptacles.get(str(receptacle_id), current).copy()
                supports = [
                    str(value) for value in step.get("expected_support", [])
                ]
                if scene.table.get("block_build_large") is True and "place_on" in step:
                    from vifbench.families.block_build.common import place_action_for_script_row

                    parent = place_action_for_script_row(step)["place"]["on"]
                    if parent not in poses or parent == held:
                        raise ValueError(f"invalid Block video instruction parent: {parent!r}")
                    supports = [parent]
                poses[held]["z"] = max(
                    (
                        float(
                            poses[parent_id]["z"]
                            + part_height(specs[parent_id])
                        )
                        for parent_id in supports
                    ),
                    default=0.0,
                )
            held = None
        previous_time = end_time
    return poses


def _script_bolt_sinks(
    script: list[dict[str, Any]], time: float
) -> dict[str, float]:
    """Return visible bolt sink depths from binary presses and screw turns."""

    sinks: dict[str, float] = {}
    engaged: str | None = None
    previous_time = 0.0
    for step in script:
        end_time = float(step["t"])
        if step.get("touch") is True:
            part_id = step.get("part_id")
            if part_id is not None and time >= end_time:
                sinks[str(part_id)] = BOLT_SINK
        elif "engage" in step:
            if time >= end_time:
                engaged = str(step["engage"])
        elif "turn" in step:
            if engaged is not None and time > previous_time:
                duration = max(end_time - previous_time, 0.0)
                fraction = 1.0 if duration <= 0.0 else float(
                    np.clip((time - previous_time) / duration, 0.0, 1.0)
                )
                if fraction > 0.0:
                    delta = float(step["turn"]) * fraction * BOLT_ADVANCE_PER_RAD
                    sinks[engaged] = max(0.0, sinks.get(engaged, 0.0) + delta)
            if time < end_time:
                break
        elif step.get("disengage") is True:
            if time >= end_time:
                engaged = None
        previous_time = end_time
        if time < end_time:
            break
    return sinks


def _script_pen(script: list[dict[str, Any]], time: float) -> bool:
    state = False
    for step in script:
        if float(step["t"]) > time:
            break
        if "pen" in step:
            state = step["pen"] == "down" or step["pen"] is True
    if not state:
        future = next((step for step in script if "pen" in step), None)
        if future is not None and float(future["t"]) == 0.0:
            state = future["pen"] == "down" or future["pen"] is True
    return state


def render_demo_video(
    instruction_scene: Scene,
    script: list[dict[str, Any]],
    demonstrator: str = "a3_disembodied",
    fps: float = VIDEO_FPS,
    stylus: bool = False,
    goal_image_only: bool = False,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> np.ndarray:
    if not stylus and demonstrator not in ("a3", "a3_disembodied"):
        raise ValueError("this build stage renders only the a3 ghost cursor")
    import mujoco

    timed = timed_demo_script(instruction_scene, script)
    frame_rate = float(fps)
    if not math.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("fps must be finite and positive")
    duration = demo_duration(instruction_scene, timed, frame_rate)
    frame_count = max(1, int(round(duration * frame_rate)))
    frame_times = (
        np.asarray([duration], dtype=float)
        if goal_image_only
        else np.linspace(0.0, duration, frame_count, endpoint=True)
    )
    poses = [_script_pose(instruction_scene, timed, float(time))[0] for time in frame_times]
    pen = [_script_pen(timed, float(time)) if stylus else False for time in frame_times]
    segments, reveals = _trace_segments(poses, pen)
    model = mujoco.MjModel.from_xml_string(
        _xml_for_scene(instruction_scene, cursor=True, trail_segments=segments)
    )
    _apply_tabletop_render_style(model)
    data = mujoco.MjData(model)
    remote_state = tv_initial_state(instruction_scene.table)
    remote_display_ids = tv_display_ids(model, remote_state, robot=False)
    suction = str(instruction_scene.table.get("mode", "touch")) in (
        "suction",
        "gripper",
    )
    expected_mocap = len(instruction_scene.parts) + 1 if suction else 1
    if model.nmocap != expected_mocap:
        raise RuntimeError(
            f"ghost cursor model must expose {expected_mocap} mocap bodies"
        )
    _set_obj_mocaps(model, data, instruction_scene)
    cursor_body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "ghost_cursor"
    )
    cursor_mocap = int(model.body_mocapid[cursor_body])
    button_caps = {
        str(spec["id"]): (
            mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"cap_body_{spec['id']}",
            ),
            float(spec.get("bezel_height", 0.010)),
        )
        for spec, _ in instruction_scene.parts
        if spec["kind"] == "BezelButton" and not spec.get("asset_ref")
    }
    if any(body_id < 0 for body_id, _rest_z in button_caps.values()):
        raise RuntimeError("primitive BezelButton renderer is missing its cap body")
    bolt_bodies = {
        str(spec["id"]): (
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"body_{spec['id']}"
            ),
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{spec['id']}_hub"
            ),
        )
        for spec, _ in instruction_scene.parts
        if spec["kind"] == "WorkpieceBolt"
    }
    block_scene = any(
        spec["kind"] == "Block" for spec, _pose in instruction_scene.parts
    )
    width, height = instruction_scene.camera["resolution"]
    renderer = SupersampledRenderer(
        model,
        width=int(width),
        height=int(height),
        supersample=supersample,
        mujoco_module=mujoco,
    )
    frames = np.empty(
        (len(frame_times), int(height), int(width), 3),
        dtype=np.uint8,
    )
    try:
        trail_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"trace_{index}")
            for index in range(len(segments))
        ]
        for geom_id in trail_ids:
            model.geom_rgba[geom_id, 3] = 0.0
        for frame_index, time in enumerate(frame_times):
            if remote_state is not None:
                remote_state = tv_script_state_at(instruction_scene, timed, float(time))
                tv_update_display(model, remote_state, remote_display_ids)
            xy, z = _script_pose(instruction_scene, timed, float(time))
            data.mocap_pos[cursor_mocap] = [float(xy[0]), float(xy[1]), z]
            button_offsets = _script_button_offsets(
                instruction_scene, timed, float(time)
            )
            for part_id, (body_id, rest_z) in button_caps.items():
                model.body_pos[body_id, 2] = rest_z + button_offsets.get(
                    part_id, 0.0
                )
            if bolt_bodies:
                bolt_sinks = _script_bolt_sinks(timed, float(time))
                for part_id, (body_id, hub_id) in bolt_bodies.items():
                    depth = bolt_sinks.get(part_id, 0.0)
                    model.body_pos[body_id, 2] = -depth
                    # hide the hub of a driven stud: the visible remainder is
                    # the full-diameter cap face, not the narrow hub top
                    model.geom_rgba[hub_id, 3] = (
                        0.0 if depth >= BOLT_SINK - BOLT_SEAT_TOLERANCE else 1.0
                    )
            if suction:
                obj_poses = (
                    _script_block_poses(instruction_scene, timed, float(time))
                    if block_scene
                    else _script_obj_poses(
                        instruction_scene,
                        timed,
                        # The terminal image is after the final action has
                        # completed, even when duration equals its timestamp.
                        # Preserve all intermediate XY boundary semantics.
                        math.nextafter(float(time), math.inf)
                        if float(time) == duration else float(time),
                    )
                )
                for part_id, pose in obj_poses.items():
                    body_id = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, f"body_{part_id}"
                    )
                    obj_mocap = int(model.body_mocapid[body_id])
                    data.mocap_pos[obj_mocap] = [
                        float(pose["xy"][0]),
                        float(pose["xy"][1]),
                        float(pose["z"]),
                    ]
                    if block_scene:
                        yaw = float(pose["yaw"])
                        data.mocap_quat[obj_mocap] = [
                            math.cos(yaw / 2.0),
                            0.0,
                            0.0,
                            math.sin(yaw / 2.0),
                        ]
            for segment_index, reveal in enumerate(reveals):
                if reveal <= frame_index:
                    model.geom_rgba[trail_ids[segment_index], 3] = 0.88
            mujoco.mj_forward(model, data)
            frames[frame_index] = renderer.render(data, camera="render_camera")
    finally:
        renderer.close()
    return frames


def render_rollout_video(
    scene: Scene,
    trajectory: Trajectory,
    fps: float = VIDEO_FPS,
    *,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> np.ndarray:
    """Render progressive test scene frames from an env-owned stylus trajectory."""

    if not trajectory.times or len(trajectory.times) != len(trajectory.tool_xy):
        raise ValueError("trajectory requires aligned times and tool_xy")
    duration = float(trajectory.times[-1])
    count = max(1, int(round(max(duration, 1.0 / fps) * fps)))
    frame_times = np.linspace(0.0, duration, count)
    source_times = np.asarray(trajectory.times, dtype=float)
    width, height = scene.camera["resolution"]
    frames = np.empty(
        (len(frame_times), int(height), int(width), 3),
        dtype=np.uint8,
    )
    for frame_index, time in enumerate(frame_times):
        end = int(np.searchsorted(source_times, time, side="right"))
        prefix = copy.deepcopy(trajectory)
        prefix.times = prefix.times[:end]
        prefix.tool_xy = prefix.tool_xy[:end]
        prefix.tool_extra = {
            key: values[:end] for key, values in prefix.tool_extra.items()
        }
        xy = trajectory.tool_xy[max(0, min(end - 1, len(trajectory.tool_xy) - 1))]
        frames[frame_index] = render_test_image(
            scene,
            trace=prefix,
            stylus_xy=xy,
            supersample=supersample,
        )
    return frames

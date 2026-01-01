"""Cursor (a3) and human-pointer (a2h) demonstrators for the furniture rooms.

The a1 video instruction of a furniture family is the Panda doing the family in the
family's room render.  This module renders two more demonstrators in the SAME
room (same MJCF, same camera, same resolution, same frame rate), with the
Panda and its base removed:

* ``a3`` -- a disembodied magenta cursor.  It does not do the family: it visits
  each indicated place in turn, dwells there, and a translucent magenta "ghost"
  of what belongs there fades in and stays (a ghost board in a bookcase slot,
  a fill line on a box column, a ghost motif on the window pane, a ghost lamp
  head).  The final frame therefore shows every indication at once.
* ``a2h`` -- a rendered human right arm holding a pointer stick.  It touches
  or points at the same places with the stick tip, one after another, and
  dwells at each.  It leaves no marks.  A stick, not a bare finger, because
  these rooms are wide shots and the arm asset has no body: the shoulder cut
  must stay outside the frame, and from outside the frame a bare hand reaches
  none of the low or central targets (measured, see
  docs/FURNITURE_DEMONSTRATORS.md).

What is indicated, and in which order, is a per-family ``DemoPlan`` built by
``vifbench/families/<family>/demonstrators.py``; this module only animates,
renders and checks it.  Both demonstrators follow the same timeline (same
indication points, same dwell windows), so a3 and a2h clips of one task have
the same length and the same event frames.

The human arm is the CC0 MakeHuman/MPFB2 asset of the a2h work
(``vifbench/envs/human_hand.py``, ported from branch c2-mini-20260928).  The
camera projector and the shoulder-cut rule follow ``envs/human_demo.py`` on
that branch.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .human_hand import (
    FINGERS,
    ArmModel,
    ArmPose,
    _finger,
    _thumb,
    load_arm_model,
    matrix_to_quat,
    rotation_about,
)


def _mujoco() -> Any:
    return importlib.import_module("mujoco")


PREFIX = "a2h"
DEMONSTRATORS = ("a3", "a2h")
RENDER_CONTRACT = {
    "a3": "furniture_cursor_ghost_v1",
    "a2h": "furniture_human_pointer_v1",
}

# geom groups: the families draw their rooms in groups 0-2; the hidden robot
# goes to 5 (never drawn); ghosts and the demonstrator get their own groups so
# the gates can isolate them in segmentation renders.
GHOST_GROUP = 3
EFFECTOR_GROUP = 4
HIDDEN_GROUP = 5

# a3 cursor: the house a3 colour (vifbench/envs/tabletop.py ghost cursor),
# scaled up for room distances (1.3-2.0 m instead of ~0.6 m).
CURSOR_RADIUS = 0.016
CURSOR_RGBA = (0.95, 0.08, 0.85, 1.0)
GHOST_RGBA = (0.95, 0.08, 0.85, 0.42)

# a2h pointer stick, held in a loose fist (grip fitted by eye on renders,
# 2026-10-11: fingers at 0.75 of the house fist curl, stick axis 40 degrees
# from the radial axis toward the fingers, through the curled fingers).
STICK_LENGTH = 0.80  # grip point to tip centre
STICK_BUTT = 0.04  # stick behind the grip point
STICK_RADIUS = 0.005
TIP_RADIUS = 0.008
STICK_RGBA = (0.55, 0.38, 0.20, 1.0)
TIP_RGBA = (0.12, 0.12, 0.13, 1.0)
GRIP_CURL = 0.75
GRIP_AXIS_DEG = 40.0
GRIP_POINT = np.array([0.078, 0.0, -0.036])  # hand frame (forward, radial, dorsal), wrist origin

# timeline (seconds, metres per second)
HEAD_HOLD = 0.4
TAIL_HOLD = 0.6
MIN_DWELL = 1.0
GHOST_FADE = 0.3
PRE_DISTANCE = 0.08  # approach pre-point in front of each indicated point
CURSOR_SPEED = 0.60
HAND_SPEED = 0.60
APPROACH_LEG = 0.35
LEAVE_LEG = 0.25
MIN_TRAVEL = 0.5
HOME_RETRACT = 0.30  # a2h starts and ends with the tip this far back along the stick
# declared reader frame budget the event-coverage gate is certified for: a
# uniform subsample of this many frames lands inside every dwell.  16 for
# clips of up to GATE_EVENTS_16 indications, 32 above (paper_cut hard: 8)
GATE_FRAMES = 16
GATE_FRAMES_LONG = 32
GATE_EVENTS_16 = 6
REPORT_FRAMES = (8, 16, 32)


def gate_frames_for(n_events: int) -> int:
    return GATE_FRAMES if n_events <= GATE_EVENTS_16 else GATE_FRAMES_LONG

# arm placement (the human_demo shoulder rule, adapted to rooms)
REACH_COMFORT = 0.86
REACH_MAX = 0.985
CUT_MARGIN_PX = 4.0
SHOULDER_Z_RANGE = (0.85, 1.65)
POLE_RIGHT = 0.8
POLE_DOWN = 1.0
POLE_BACK = 0.25
MAX_WRIST_SWING_DEG = 70.0
MIN_HAND_TARGET_PX = 45.0  # wrist and grip at least this far from the indicated point in the image
MIN_STICK_SLANT_DEG = 25.0  # stick at least this far from the line of sight (not foreshortened away)
SIDE_SECTORS = 12  # shoulder azimuth sectors for the one-side-per-clip rule

# release gates
MAX_PENETRATION = 0.002
MIN_EFFECTOR_VISIBLE = 0.40
MIN_TARGET_VISIBLE = 0.50
MIN_GHOST_VISIBLE = 0.30
TARGET_DISC_PX = 12


class DemonstratorUnsupported(ValueError):
    """The family/row/cell has no a3 or a2h demonstrator."""


def demonstrator_of(a_value: str) -> str:
    """Cell A value -> "a3" / "a2h"."""

    from vifbench.core.axes import a2h_human, a3_disembodied

    if a_value == a3_disembodied:
        return "a3"
    if a_value == a2h_human:
        return "a2h"
    raise DemonstratorUnsupported(f"no furniture demonstrator for A value {a_value!r}")


# -- small geometry helpers ---------------------------------------------------

def _unit(v: Any) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return rotation_about(perp, math.pi)
    return rotation_about(v, math.atan2(s, c))


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    qa, qb = matrix_to_quat(a), matrix_to_quat(b)
    if qa @ qb < 0.0:
        qb = -qb
    dot = float(np.clip(qa @ qb, -1.0, 1.0))
    if dot > 0.9995:
        q = qa + t * (qb - qa)
    else:
        theta = math.acos(dot)
        q = (math.sin((1.0 - t) * theta) * qa + math.sin(t * theta) * qb) / math.sin(theta)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _slerp_dir(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a, b = _unit(a), _unit(b)
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot > 0.9995:
        return _unit(a + t * (b - a))
    theta = math.acos(dot)
    return _unit((math.sin((1 - t) * theta) * a + math.sin(t * theta) * b) / math.sin(theta))


def sampled_frame_indices(count: int, maximum: int) -> list[int]:
    """The frames a reader receives: the planner's uniform subsample
    (vifbench/eval/mllm_planner.py ``_subsample_frames``), endpoints kept."""

    if count <= maximum:
        return list(range(count))
    if maximum == 1:
        return [0]
    return [index * (count - 1) // (maximum - 1) for index in range(maximum)]


@dataclass(frozen=True)
class Camera:
    """Pinhole model of a fixed MuJoCo camera (u right, v down, pixels)."""

    position: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray
    z_axis: np.ndarray
    focal: float
    width: int
    height: int

    @classmethod
    def from_model(cls, model: Any, name: str, width: int, height: int) -> "Camera":
        mujoco = _mujoco()
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            raise ValueError(f"model has no camera {name!r}")
        if int(model.cam_bodyid[cid]) != 0:
            raise ValueError("furniture demonstrator cameras must be fixed in the world")
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.cam_quat[cid])
        rotation = rotation.reshape(3, 3)
        fovy = math.radians(float(model.cam_fovy[cid]))
        return cls(
            np.asarray(model.cam_pos[cid], dtype=float).copy(),
            rotation[:, 0].copy(),
            rotation[:, 1].copy(),
            rotation[:, 2].copy(),
            0.5 * height / math.tan(fovy / 2.0),
            int(width),
            int(height),
        )

    @classmethod
    def look_at(cls, pos: Any, lookat: Any, fovy_deg: float, width: int, height: int) -> "Camera":
        """The families' ``_cam_xml(pos, lookat, fovy)`` convention, without MuJoCo."""

        pos = np.asarray(pos, dtype=float)
        z = _unit(pos - np.asarray(lookat, dtype=float))
        x = _unit(np.cross([0.0, 0.0, 1.0], z))
        y = np.cross(z, x)
        focal = 0.5 * height / math.tan(math.radians(float(fovy_deg)) / 2.0)
        return cls(pos, x, y, z, focal, int(width), int(height))

    def project(self, points: Any) -> tuple[np.ndarray, np.ndarray]:
        rel = np.atleast_2d(np.asarray(points, dtype=float)) - self.position
        depth = -(rel @ self.z_axis)
        safe = np.where(depth > 1e-9, depth, 1e-9)
        u = 0.5 * self.width + self.focal * (rel @ self.x_axis) / safe
        v = 0.5 * self.height - self.focal * (rel @ self.y_axis) / safe
        return np.column_stack([u, v]), depth

    def pixel(self, point: Any) -> np.ndarray:
        return self.project(point)[0][0]

    def in_frame(self, points: Any, margin: float = 0.0) -> np.ndarray:
        uv, depth = self.project(points)
        return (
            (depth > 0.0)
            & (uv[:, 0] >= -margin)
            & (uv[:, 0] <= self.width + margin)
            & (uv[:, 1] >= -margin)
            & (uv[:, 1] <= self.height + margin)
        )

    def ray(self, pixel: Any) -> tuple[np.ndarray, np.ndarray]:
        """World ray (origin, unit direction) through pixel (u, v)."""

        u, v = float(pixel[0]), float(pixel[1])
        d = (
            (u - 0.5 * self.width) / self.focal * self.x_axis
            - (v - 0.5 * self.height) / self.focal * self.y_axis
            - self.z_axis
        )
        return self.position.copy(), _unit(d)

    def ray_plane(self, pixel: Any, point: Any, normal: Any) -> np.ndarray:
        origin, direction = self.ray(pixel)
        normal = _unit(normal)
        denom = float(direction @ normal)
        if abs(denom) < 1e-9:
            raise ValueError("ray parallel to plane")
        t = float((np.asarray(point, dtype=float) - origin) @ normal) / denom
        return origin + t * direction


# -- the plan a family hands to the renderer ------------------------------------

@dataclass(frozen=True)
class Indication:
    """One indicated place.

    ``point`` is the place itself (on a surface, or the spatial point a ghost
    marks); ``approach`` is the unit direction from it toward the side the
    effector comes from (the cursor hovers and the stick tip rests that far
    out along it).  ``ghost`` names ghost geoms that fade in at this event and
    stay (a3); ``flash`` names ghost geoms shown only while dwelling (a3).
    ``role`` is "target" for places that are part of the task's goal and
    "source" for an object the next target belongs to (paper_cut's tray)."""

    point: tuple[float, float, float]
    approach: tuple[float, float, float]
    label: str
    role: str = "target"
    ghost: tuple[str, ...] = ()
    flash: tuple[str, ...] = ()
    effector_offset: float | None = None
    watch: tuple[str, ...] = ()  # geoms whose visibility is this event's visibility test (no effector tip)
    min_visible: float | None = None  # threshold for ``watch`` (default MIN_TARGET_VISIBLE)


@dataclass
class DemoPlan:
    events: list[Indication]
    cursor_rest: tuple[float, float, float]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoomSpec:
    """A family room for the demonstrators: the a1 room MJCF with the robot
    stripped, ghost geoms added, and the scene state to pose.

    ``mocap`` maps mocap body name -> (pos, quat) for scene objects (boards,
    boxes, cutouts); ``qpos`` maps joint name -> value (the lamp);
    ``collision_bodies`` / ``collision_geoms`` name the furniture the human
    demonstrator must not enter; ``ghost_rgba`` maps ghost geom name -> final
    rgba."""

    xml: str
    camera: str = "maincam"
    width: int = 640
    height: int = 512
    fps: float = 20.0
    mocap: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    qpos: dict[str, float] = field(default_factory=dict)
    collision_bodies: tuple[str, ...] = ()
    collision_geoms: tuple[str, ...] = ()
    ghost_rgba: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    keep_out_y: float | None = None  # shoulders stay below this y (walls)
    keep_out_boxes: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = ()
    station_hints: tuple[tuple[float, float, float], ...] = ()
    stick_length: float = 0.80  # pointer length for this room (grip point to tip centre)
    # simulator -> room coordinates, when the room is moved around a fixed
    # object (desk_lamp base_v1); shoulder height and wall rules are room rules
    to_world: Callable[[np.ndarray], np.ndarray] | None = None


# -- MJCF surgery --------------------------------------------------------------

def strip_bodies(xml: str, body_names: Sequence[str], geom_filter: Callable[[ET.Element], bool] | None = None) -> str:
    """Remove the named bodies (the Panda) and, optionally, geoms matching
    ``geom_filter`` (its pedestal) from a family's room XML."""

    root = ET.fromstring(xml)
    names = set(body_names)
    found: set[str] = set()

    def walk(parent: ET.Element) -> None:
        for child in list(parent):
            if child.tag == "body" and child.get("name") in names:
                found.add(str(child.get("name")))
                parent.remove(child)
                continue
            if child.tag == "geom" and geom_filter is not None and geom_filter(child):
                parent.remove(child)
                continue
            walk(child)

    walk(root.find("worldbody"))
    missing = names - found
    if missing:
        raise ValueError(f"room XML lacks bodies {sorted(missing)}")
    return ET.tostring(root, encoding="unicode")


def add_fragments(xml: str, *, assets: str = "", worldbody: str = "", deformable: str = "") -> str:
    root = ET.fromstring(xml)
    if assets:
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        for element in ET.fromstring(f"<a>{assets}</a>"):
            asset.append(element)
    if worldbody:
        world = root.find("worldbody")
        for element in ET.fromstring(f"<w>{worldbody}</w>"):
            world.append(element)
    if deformable:
        root.append(ET.fromstring(deformable))
    return ET.tostring(root, encoding="unicode")


def _rgba(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.4g}" for v in values)


def cursor_xml() -> str:
    return (
        '<body name="demo_cursor" mocap="true" pos="0 0 -1">'
        f'<geom name="demo_cursor_geom" type="sphere" size="{CURSOR_RADIUS}" '
        f'rgba="{_rgba(CURSOR_RGBA)}" group="{EFFECTOR_GROUP}" contype="0" conaffinity="0"/></body>'
    )


def stick_xml(length: float = STICK_LENGTH) -> str:
    return (
        '<body name="demo_stick" mocap="true" pos="0 0 -1">'
        f'<geom name="demo_stick_geom" type="capsule" fromto="0 0 {-STICK_BUTT} 0 0 {length - TIP_RADIUS}" '
        f'size="{STICK_RADIUS}" rgba="{_rgba(STICK_RGBA)}" group="{EFFECTOR_GROUP}" contype="0" conaffinity="0"/>'
        f'<geom name="demo_tip_geom" type="sphere" pos="0 0 {length}" size="{TIP_RADIUS}" '
        f'rgba="{_rgba(TIP_RGBA)}" group="{EFFECTOR_GROUP}" contype="0" conaffinity="0"/></body>'
    )


def probe_xml() -> str:
    return (
        '<body name="demo_probe" mocap="true" pos="0 0 -5">'
        '<geom name="demo_probe_geom" type="sphere" size="0.0002" group="5" '
        'contype="0" conaffinity="0" rgba="0 0 0 0"/></body>'
    )


def ghost_geom(name: str, geom_type: str, *, size: Sequence[float] | None = None, pos: Sequence[float] = (0, 0, 0),
               quat: Sequence[float] | None = None, mesh: str | None = None, fromto: Sequence[float] | None = None) -> str:
    """A ghost geom, initially hidden (group 5); the renderer moves it to the
    ghost group and fades its alpha in."""

    attrs = [f'name="{name}"', f'type="{geom_type}"', 'group="5"', 'contype="0"', 'conaffinity="0"',
             f'rgba="{_rgba(GHOST_RGBA[:3] + (0.0,))}"']
    if size is not None:
        attrs.append(f'size="{" ".join(f"{float(v):.6g}" for v in size)}"')
    if fromto is not None:
        attrs.append(f'fromto="{" ".join(f"{float(v):.6g}" for v in fromto)}"')
    else:
        attrs.append(f'pos="{" ".join(f"{float(v):.6g}" for v in pos)}"')
    if quat is not None:
        attrs.append(f'quat="{" ".join(f"{float(v):.6g}" for v in quat)}"')
    if mesh is not None:
        attrs.append(f'mesh="{mesh}"')
    return f'<geom {" ".join(attrs)}/>'


# -- timeline ------------------------------------------------------------------

@dataclass
class Leg:
    kind: str  # "hold", "move", "dwell"
    frames: int
    start: np.ndarray
    end: np.ndarray
    event: int | None = None  # dwell: event index; move: index of the event being approached
    stage: str = ""


@dataclass
class Timeline:
    legs: list[Leg]
    fps: float
    dwell: dict[int, tuple[int, int]]  # event -> (first frame, last frame) inclusive
    frame_count: int
    effector_offset: float

    def frame_legs(self) -> list[tuple[Leg, float]]:
        out: list[tuple[Leg, float]] = []
        for leg in self.legs:
            for k in range(leg.frames):
                out.append((leg, (k + 1) / leg.frames if leg.kind == "move" else k / max(leg.frames - 1, 1)))
        return out


def _effector_point(event: Indication, offset: float) -> np.ndarray:
    extra = offset if event.effector_offset is None else float(event.effector_offset)
    return np.asarray(event.point, dtype=float) + _unit(event.approach) * extra


def build_timeline(plan: DemoPlan, demonstrator: str, fps: float, *, start: np.ndarray, end: np.ndarray,
                   gate_frames: int | None = None) -> Timeline:
    """Event legs at fixed speeds; the dwell is long enough that a uniform
    ``gate_frames`` subsample lands at least one frame inside every dwell."""

    speed = CURSOR_SPEED if demonstrator == "a3" else HAND_SPEED
    offset = (CURSOR_RADIUS + 0.004) if demonstrator == "a3" else (TIP_RADIUS + 0.001)
    events = plan.events
    if not events:
        raise ValueError("a video instruction plan needs at least one indication")

    def frames(seconds: float) -> int:
        return max(1, int(round(seconds * fps)))

    legs: list[Leg] = [Leg("hold", frames(HEAD_HOLD), start.copy(), start.copy())]
    position = start.copy()
    for i, event in enumerate(events):
        at = _effector_point(event, offset)
        pre = at + _unit(event.approach) * PRE_DISTANCE
        if i > 0:
            back = _effector_point(events[i - 1], offset) + _unit(events[i - 1].approach) * PRE_DISTANCE
            legs.append(Leg("move", frames(LEAVE_LEG), position.copy(), back, i, "leave"))
            position = back
        travel = max(MIN_TRAVEL, float(np.linalg.norm(pre - position)) / speed)
        legs.append(Leg("move", frames(travel), position.copy(), pre, i, "travel"))
        legs.append(Leg("move", frames(APPROACH_LEG), pre, at, i, "approach"))
        legs.append(Leg("dwell", 0, at, at, i, "dwell"))
        position = at
    last = events[-1]
    back = _effector_point(last, offset) + _unit(last.approach) * PRE_DISTANCE
    legs.append(Leg("move", frames(LEAVE_LEG), position.copy(), back, None, "leave"))
    travel = max(MIN_TRAVEL, float(np.linalg.norm(end - back)) / speed)
    legs.append(Leg("move", frames(travel), back, end.copy(), None, "home"))
    legs.append(Leg("hold", frames(TAIL_HOLD), end.copy(), end.copy()))

    n = len(events)
    if gate_frames is None:
        gate_frames = gate_frames_for(n)
    other = sum(leg.frames for leg in legs if leg.kind != "dwell")
    if n >= gate_frames - 1:
        raise DemonstratorUnsupported(
            f"{n} indications cannot each be caught by a {gate_frames}-frame uniform subsample")
    # D frames per dwell with D >= interval + 1, interval = (T - 1) / (N - 1)
    need = int(math.ceil((other + gate_frames - 2) / (gate_frames - 1 - n)))
    dwell_frames = max(frames(MIN_DWELL), need)
    for leg in legs:
        if leg.kind == "dwell":
            leg.frames = dwell_frames
    dwell: dict[int, tuple[int, int]] = {}
    cursor = 0
    for leg in legs:
        if leg.kind == "dwell":
            dwell[int(leg.event)] = (cursor, cursor + leg.frames - 1)
        cursor += leg.frames
    return Timeline(legs, fps, dwell, cursor, offset)


def effector_path(timeline: Timeline) -> np.ndarray:
    """Effector point per frame (min-jerk inside every move leg)."""

    out = []
    for leg, s in timeline.frame_legs():
        if leg.kind == "move":
            out.append(leg.start + min_jerk(s) * (leg.end - leg.start))
        else:
            out.append(leg.start.copy())
    return np.asarray(out)


def ghost_alpha_schedule(plan: DemoPlan, timeline: Timeline, ghost_names: Sequence[str]) -> np.ndarray:
    """(frames, ghosts) alpha multipliers in [0, 1]."""

    fade = max(1, int(round(GHOST_FADE * timeline.fps)))
    index = {name: k for k, name in enumerate(ghost_names)}
    alpha = np.zeros((timeline.frame_count, len(ghost_names)))
    for e, event in enumerate(plan.events):
        first, last = timeline.dwell[e]
        for name in event.ghost:
            k = index[name]
            for f in range(first, timeline.frame_count):
                alpha[f, k] = min(1.0, (f - first + 1) / fade)
        for name in event.flash:
            k = index[name]
            for f in range(first, timeline.frame_count):
                if f <= last:
                    alpha[f, k] = min(1.0, (f - first + 1) / fade)
                else:
                    alpha[f, k] = max(alpha[f, k], max(0.0, 1.0 - (f - last) / fade))
    return alpha


# -- human pointer -------------------------------------------------------------

def grip_local(curl: float = GRIP_CURL) -> dict[str, np.ndarray]:
    local: dict[str, np.ndarray] = {}
    for name, angles in (
        ("index", (1.25, 1.45, 0.90)),
        ("middle", (1.35, 1.55, 0.95)),
        ("ring", (1.40, 1.55, 0.95)),
        ("little", (1.45, 1.50, 0.90)),
    ):
        local.update(_finger(name, tuple(curl * a for a in angles)))
    local.update(_thumb(0.55, -0.15, 0.0, 0.45, 0.35))
    return local


def grip_axis_hand() -> np.ndarray:
    a = math.radians(GRIP_AXIS_DEG)
    return np.array([math.sin(a), math.cos(a), 0.0])


@dataclass
class HandPose:
    tip: np.ndarray
    frame: np.ndarray  # hand frame (forward, radial, dorsal columns)
    shoulder_dir: np.ndarray  # unit direction wrist -> shoulder
    reach: float  # shoulder-wrist distance as a fraction of the arm length


@dataclass
class HumanFrame:
    tip: np.ndarray
    stick_dir: np.ndarray
    hand_frame: np.ndarray
    wrist: np.ndarray
    shoulder: np.ndarray
    pole: np.ndarray
    pose: ArmPose
    swing_deg: float
    cut_in_frame: bool


class PointerSolver:
    """Places the arm for a stick tip and stick direction."""

    def __init__(self, arm: ArmModel, camera: Camera, keep_out_y: float | None = None,
                 keep_out_boxes: Sequence[tuple[Sequence[float], Sequence[float]]] = (),
                 stick_length: float = STICK_LENGTH, grip_point: np.ndarray | None = None,
                 axis_hand: np.ndarray | None = None, local: dict[str, np.ndarray] | None = None,
                 to_world: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        """Defaults: the pointer-stick fist grip.  A grasping demonstrator
        passes its own grip point / held-axis (hand frame), finger pose and
        ``stick_length=0`` (the held point is the "tip")."""

        self.arm = arm
        self.camera = camera
        self.keep_out_y = keep_out_y
        self.stick_length = float(stick_length)
        self.grip_point = GRIP_POINT if grip_point is None else np.asarray(grip_point, dtype=float)
        self.keep_out_boxes = [(np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in keep_out_boxes]
        self.local = grip_local() if local is None else local
        self.axis_hand = grip_axis_hand() if axis_hand is None else _unit(axis_hand)
        self.length = arm.upper_length + arm.fore_length
        self.to_world = to_world

    def wrist_of(self, tip: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        stick = frame @ self.axis_hand
        grip = tip - self.stick_length * stick
        return grip - frame @ self.grip_point, stick

    @staticmethod
    def pole(shoulder_dir: np.ndarray) -> np.ndarray:
        facing = -np.array([shoulder_dir[0], shoulder_dir[1], 0.0])
        if float(np.linalg.norm(facing)) < 1e-6:
            facing = np.array([0.0, 1.0, 0.0])
        facing = _unit(facing)
        right = np.array([facing[1], -facing[0], 0.0])
        return _unit(POLE_RIGHT * right - POLE_BACK * facing - POLE_DOWN * np.array([0.0, 0.0, 1.0]))

    def frame_for(self, stick_dir: np.ndarray, roll: float) -> np.ndarray:
        """Hand frame whose stick axis is ``stick_dir``; ``roll`` turns the
        hand about the stick (0 = back of the hand as high as possible)."""

        base = _rotation_between(self.axis_hand, stick_dir)
        # roll so that the dorsal axis points as far up as it can
        dorsal = base[:, 2]
        up = np.array([0.0, 0.0, 1.0])
        u = _unit(stick_dir)
        d_perp = dorsal - (dorsal @ u) * u
        up_perp = up - (up @ u) * u
        if np.linalg.norm(d_perp) > 1e-6 and np.linalg.norm(up_perp) > 1e-6:
            d_perp, up_perp = _unit(d_perp), _unit(up_perp)
            angle = math.atan2(float(np.cross(d_perp, up_perp) @ u), float(d_perp @ up_perp))
        else:
            angle = 0.0
        return rotation_about(u, angle + roll) @ base

    def place(self, pose: HandPose, local: dict[str, np.ndarray] | None = None) -> HumanFrame:
        frame = pose.frame
        wrist, stick = self.wrist_of(pose.tip, frame)
        shoulder = wrist + pose.reach * self.length * _unit(pose.shoulder_dir)
        pole = self.pole(pose.shoulder_dir)
        arm_pose = self.arm.arm_pose(shoulder, wrist, self.arm.wrist_rotation(frame),
                                     self.local if local is None else local, pole)
        swing = math.degrees(self.arm.wrist_swing(arm_pose))
        cut = self.arm.cut_points(shoulder, wrist, pole)
        cut_in = bool(self.camera.in_frame(np.vstack([shoulder, cut]), margin=CUT_MARGIN_PX).any())
        return HumanFrame(pose.tip.copy(), stick, frame, wrist, shoulder, pole, arm_pose, swing, cut_in)

    def candidates(self, tip: np.ndarray, approach: np.ndarray, hints: Sequence[np.ndarray]) -> list[tuple[float, HandPose]]:
        """Feasible (cost, pose) for an indication, cheapest first (no
        collision test here; the caller tests the cheapest ones)."""

        u0 = -_unit(approach)
        target_px = self.camera.pixel(tip)
        e1 = _unit(np.cross(u0, [0.0, 0.0, 1.0]) if abs(u0[2]) < 0.95 else np.cross(u0, [1.0, 0.0, 0.0]))
        e2 = np.cross(u0, e1)
        directions = [u0]
        for tilt in (20.0, 40.0):
            for k in range(8):
                phi = 2 * math.pi * k / 8
                t = math.radians(tilt)
                directions.append(_unit(math.cos(t) * u0 + math.sin(t) * (math.cos(phi) * e1 + math.sin(phi) * e2)))
        shoulder_dirs = []
        for el in (10.0, 30.0, 50.0, 70.0):
            for k in range(12):
                az = 2 * math.pi * k / 12
                shoulder_dirs.append(np.array([math.cos(math.radians(el)) * math.cos(az),
                                               math.cos(math.radians(el)) * math.sin(az),
                                               math.sin(math.radians(el))]))
        out: list[tuple[float, HandPose]] = []
        for stick_dir in directions:
            for roll in (0.0, -0.6, 0.6):
                frame = self.frame_for(stick_dir, roll)
                wrist, _ = self.wrist_of(tip, frame)
                forearm_hint = -(frame @ np.array([1.0, 0.0, 0.0]))  # hand forward points away from the elbow
                for sdir in shoulder_dirs:
                    for reach in (REACH_COMFORT, REACH_MAX):
                        shoulder = wrist + reach * self.length * sdir
                        room = shoulder if self.to_world is None else self.to_world(shoulder)
                        if not (SHOULDER_Z_RANGE[0] <= room[2] <= SHOULDER_Z_RANGE[1]):
                            continue
                        if self.keep_out_y is not None and room[1] > self.keep_out_y:
                            continue
                        if any(np.all(room > lo) and np.all(room < hi) for lo, hi in self.keep_out_boxes):
                            continue
                        pose = HandPose(tip.copy(), frame, sdir, reach)
                        placed = self.place(pose)
                        if placed.cut_in_frame or placed.swing_deg > MAX_WRIST_SWING_DEG:
                            continue
                        # the indication must stay readable: the hand away
                        # from the target in the image, and the stick not
                        # pointing along the line of sight
                        hand_px = float(np.min(np.linalg.norm(
                            self.camera.project(np.vstack([placed.wrist, placed.tip - self.stick_length * stick_dir]))[0]
                            - target_px, axis=1)))
                        if hand_px < MIN_HAND_TARGET_PX:
                            continue
                        view = _unit(tip - self.camera.position)
                        slant = math.degrees(math.acos(min(1.0, abs(float(stick_dir @ view)))))
                        if slant < MIN_STICK_SLANT_DEG:
                            continue
                        hint_cost = 0.0
                        if hints:
                            hint_cost = min(float(np.linalg.norm(shoulder - h)) for h in hints)
                        cost = (
                            placed.swing_deg
                            + 0.5 * max(0.0, 90.0 - hand_px)
                            + 0.5 * max(0.0, 50.0 - slant)
                            + 0.4 * math.degrees(math.acos(float(np.clip(stick_dir @ u0, -1, 1))))
                            + 25.0 * (reach > REACH_COMFORT)
                            + 20.0 * hint_cost
                            + 0.2 * math.degrees(math.acos(float(np.clip(_unit(forearm_hint) @ sdir, -1, 1))))
                        )
                        out.append((cost, pose))
        out.sort(key=lambda item: item[0])
        return out


# -- the rendering session -------------------------------------------------------

class Session:
    """One compiled room with one demonstrator, ready to pose and render."""

    def __init__(self, room: RoomSpec, demonstrator: str, ghost_names: Sequence[str] = (), *, stick: bool = True) -> None:
        if demonstrator not in DEMONSTRATORS:
            raise DemonstratorUnsupported(f"unknown furniture demonstrator {demonstrator!r}")
        mujoco = _mujoco()
        self.room = room
        self.demonstrator = demonstrator
        self.arm = load_arm_model() if demonstrator == "a2h" else None
        worldbody = probe_xml()
        assets = deformable = ""
        if demonstrator == "a3":
            worldbody += cursor_xml()
        else:
            a_assets, a_bodies, deformable = self.arm.mjcf(PREFIX)
            assets = a_assets
            worldbody += a_bodies + (stick_xml(room.stick_length) if stick else "")
        self.xml = add_fragments(room.xml, assets=assets, worldbody=worldbody, deformable=deformable)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.camera = Camera.from_model(self.model, room.camera, room.width, room.height)
        self.ghost_names = list(ghost_names)
        self.ghost_ids = [self._geom(name) for name in self.ghost_names]
        self._ghost_rgba = {
            name: np.asarray(room.ghost_rgba.get(name, GHOST_RGBA), dtype=float) for name in self.ghost_names
        }
        for name, (pos, quat) in room.mocap.items():
            self.set_mocap(name, pos, quat)
        for joint, value in room.qpos.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if jid < 0:
                raise ValueError(f"room has no joint {joint!r}")
            self.data.qpos[self.model.jnt_qposadr[jid]] = float(value)
        if demonstrator == "a2h":
            self.mocap_ids = [
                int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)])
                for name in self.arm.body_names(PREFIX)
            ]
            if stick:
                self.stick_geom = self._geom("demo_stick_geom")
                self.tip_geom = self._geom("demo_tip_geom")
                self.effector_geoms = [self.stick_geom, self.tip_geom]
            else:
                self.stick_geom = self.tip_geom = None
                self.effector_geoms = []
        else:
            self.cursor_geom = self._geom("demo_cursor_geom")
            self.effector_geoms = [self.cursor_geom]
        self.probe_geom = self._geom("demo_probe_geom")
        self.collision = self._collision_geoms()
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, room.height, room.width)

    def close(self) -> None:
        self.renderer.close()

    def _geom(self, name: str) -> int:
        mujoco = _mujoco()
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise ValueError(f"room has no geom {name!r}")
        return int(gid)

    def _collision_geoms(self) -> list[int]:
        mujoco = _mujoco()
        out: set[int] = set()
        prefixes = tuple(self.room.collision_bodies)
        for gid in range(self.model.ngeom):
            body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or ""
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if prefixes and body.startswith(prefixes):
                out.add(gid)
            if name and name in self.room.collision_geoms:
                out.add(gid)
        return sorted(out)

    def set_mocap(self, body: str, pos: Any, quat: Any = (1.0, 0.0, 0.0, 0.0)) -> None:
        mujoco = _mujoco()
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
        if bid < 0 or int(self.model.body_mocapid[bid]) < 0:
            raise ValueError(f"room has no mocap body {body!r}")
        mid = int(self.model.body_mocapid[bid])
        self.data.mocap_pos[mid] = np.asarray(pos, dtype=float)
        self.data.mocap_quat[mid] = np.asarray(quat, dtype=float)

    def set_ghost_alphas(self, alphas: Sequence[float]) -> None:
        for gid, name, a in zip(self.ghost_ids, self.ghost_names, alphas):
            rgba = self._ghost_rgba[name].copy()
            if a <= 1e-6:
                self.model.geom_group[gid] = HIDDEN_GROUP
                rgba[3] = 0.0
            else:
                self.model.geom_group[gid] = GHOST_GROUP
                rgba[3] = rgba[3] * float(a)
            self.model.geom_rgba[gid] = rgba

    def set_joint(self, joint: str, value: float) -> None:
        mujoco = _mujoco()
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if jid < 0:
            raise ValueError(f"room has no joint {joint!r}")
        self.data.qpos[self.model.jnt_qposadr[jid]] = float(value)

    def set_cursor(self, point: np.ndarray) -> None:
        self.set_mocap("demo_cursor", point)

    def set_human(self, frame: HumanFrame) -> None:
        for index, mocap in enumerate(self.mocap_ids):
            self.data.mocap_pos[mocap] = frame.pose.positions[index]
            self.data.mocap_quat[mocap] = matrix_to_quat(frame.pose.rotations[index])
        if self.stick_geom is None:
            return
        # stick body: local +z along the stick, origin at the grip point
        grip = frame.tip - self.room.stick_length * frame.stick_dir
        rot = _rotation_between(np.array([0.0, 0.0, 1.0]), frame.stick_dir)
        self.set_mocap("demo_stick", grip, matrix_to_quat(rot))

    def forward(self) -> None:
        _mujoco().mj_forward(self.model, self.data)

    def option(self, *, groups: Sequence[int] = (0, 1, 2, GHOST_GROUP, EFFECTOR_GROUP), skin: bool = True) -> Any:
        mujoco = _mujoco()
        option = mujoco.MjvOption()
        for g in range(6):
            option.geomgroup[g] = 1 if g in groups else 0
        option.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 1 if skin else 0
        return option

    def render(self, option: Any | None = None) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.room.camera, scene_option=option or self.option())
        return self.renderer.render().copy()

    def segmentation(self, option: Any) -> np.ndarray:
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, camera=self.room.camera, scene_option=option)
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()

    def depth(self, option: Any) -> np.ndarray:
        self.renderer.enable_depth_rendering()
        try:
            self.renderer.update_scene(self.data, camera=self.room.camera, scene_option=option)
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()

    # -- collision ---------------------------------------------------------
    def stick_penetration(self) -> tuple[float, str]:
        mujoco = _mujoco()
        worst = (0.0, "")
        fromto = np.zeros(6)
        for own in self.effector_geoms:
            for gid in self.collision:
                dist = mujoco.mj_geomDistance(self.model, self.data, own, gid, 0.05, fromto)
                if -dist > worst[0]:
                    worst = (-float(dist), mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}")
        return worst

    def points_penetration(self, points: np.ndarray, exclude: Sequence[str] = ()) -> tuple[float, str]:
        mujoco = _mujoco()
        worst = (0.0, "")
        if len(points) == 0 or not self.collision:
            return worst
        fromto = np.zeros(6)
        lo, hi = points.min(axis=0), points.max(axis=0)
        self.data.geom_xmat[self.probe_geom] = np.eye(3).ravel()
        skip = {self._geom(name) for name in exclude}
        for gid in self.collision:
            if gid in skip:
                continue
            centre = self.data.geom_xpos[gid]
            radius = float(self.model.geom_rbound[gid])
            if radius > 0.0 and (np.any(centre + radius < lo) or np.any(centre - radius > hi)):
                continue
            near = np.flatnonzero(np.linalg.norm(points - centre, axis=1) <= radius + 0.002) if radius > 0 else range(len(points))
            for k in near:
                self.data.geom_xpos[self.probe_geom] = points[k]
                dist = mujoco.mj_geomDistance(self.model, self.data, self.probe_geom, gid, 0.01, fromto)
                depth = -(float(dist) + 0.0002)
                if depth > worst[0]:
                    worst = (depth, mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}")
        return worst


# -- clip construction -----------------------------------------------------------

@dataclass
class ClipTrace:
    demonstrator: str
    timeline: Timeline
    effector: np.ndarray  # per-frame cursor centre / stick tip
    ghost_names: list[str]
    ghost_alpha: np.ndarray
    human: list[HumanFrame] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    qpos: dict[str, np.ndarray] = field(default_factory=dict)  # joint -> per-frame value (a posed object)
    exclude_geoms: tuple[str, ...] = ()  # geoms the hand may touch (what it holds)


def _choose_poses(session: Session, plan: DemoPlan, offset: float) -> tuple[list[HandPose], list[dict[str, Any]]]:
    """One arm configuration per indication: the cheapest candidate (with a
    continuity preference for the previous one) whose stick and skin stay
    out of the furniture."""

    solver = _solver(session)
    hints = [np.asarray(h, dtype=float) for h in session.room.station_hints]
    chosen: list[HandPose] = []
    log: list[dict[str, Any]] = []
    previous: HandPose | None = None
    all_options = [solver.candidates(_effector_point(event, offset), np.asarray(event.approach, float), hints)
                   for event in plan.events]

    def sector(pose: HandPose) -> int:
        az = math.atan2(float(pose.shoulder_dir[1]), float(pose.shoulder_dir[0]))
        return int(round(az / (2 * math.pi / SIDE_SECTORS))) % SIDE_SECTORS

    def near(a: int, b: int) -> bool:
        return min((a - b) % SIDE_SECTORS, (b - a) % SIDE_SECTORS) <= 1

    # the person stays on one side of the room for the whole clip: pick the
    # shoulder sector whose neighbourhood serves every indication cheapest
    best_side, best_total = None, None
    for side in range(SIDE_SECTORS):
        total = 0.0
        for options in all_options:
            costs = [c for c, pose in options if near(sector(pose), side)]
            total += min(costs) if costs else 1e4
        if best_total is None or total < best_total:
            best_side, best_total = side, total
    for e, event in enumerate(plan.events):
        options = [item for item in all_options[e] if near(sector(item[1]), best_side)] or all_options[e]
        if previous is not None:
            prev = previous
            options = sorted(
                options,
                key=lambda item: item[0]
                + 30.0 * float(np.linalg.norm(item[1].shoulder_dir - prev.shoulder_dir))
                + 15.0 * float(np.linalg.norm(item[1].frame - prev.frame)),
            )
        picked = None
        tested = 0
        for cost, pose in options[:60]:
            placed = solver.place(pose)
            session.set_human(placed)
            session.forward()
            stick = session.stick_penetration()
            skin = session.points_penetration(_skin_points(session, placed))
            tested += 1
            if stick[0] <= MAX_PENETRATION and skin[0] <= MAX_PENETRATION:
                picked = (cost, pose)
                break
        if picked is None:
            raise DemonstratorUnsupported(
                f"no collision-free pointer pose for indication {event.label!r} "
                f"({len(options)} candidates, {tested} collision-tested)")
        chosen.append(picked[1])
        previous = picked[1]
        log.append({"event": e, "label": event.label, "cost": round(float(picked[0]), 3),
                    "reach": round(float(picked[1].reach), 3), "tested": tested,
                    "sector": sector(picked[1]), "side": best_side})
    return chosen, log


def _solver(session: Session) -> PointerSolver:
    room = session.room
    return PointerSolver(session.arm, session.camera, room.keep_out_y, room.keep_out_boxes,
                         stick_length=room.stick_length, to_world=room.to_world)


def _retracted(pose: HandPose) -> HandPose:
    stick = pose.frame @ grip_axis_hand()
    return HandPose(pose.tip - HOME_RETRACT * stick, pose.frame, pose.shoulder_dir, pose.reach)


def _human_frames(session: Session, chosen: list[HandPose], timeline: Timeline, path: np.ndarray) -> list[HumanFrame]:
    """Interpolate stick direction, hand frame and shoulder direction
    between the chosen configurations, frame by frame; the tip follows the
    timeline's path."""

    solver = _solver(session)
    home_start, home_end = _retracted(chosen[0]), _retracted(chosen[-1])
    first_dwell = timeline.dwell[0][0]
    frames: list[HumanFrame] = []
    for f, (leg, s) in enumerate(timeline.frame_legs()):
        t = 0.0
        if leg.kind == "dwell":
            a = b = chosen[int(leg.event)]
        elif leg.kind == "hold":
            a = b = home_start if f < first_dwell else home_end
        elif leg.event is None:  # after the last indication: leave, then go home
            a, b = chosen[-1], home_end
            t = 0.0 if leg.stage == "leave" else min_jerk(s)
        else:
            e = int(leg.event)
            if leg.stage == "leave":
                a = b = chosen[e - 1]
            elif leg.stage == "travel":
                a, b = (chosen[e - 1] if e > 0 else home_start), chosen[e]
                t = min_jerk(s)
            else:  # approach
                a = b = chosen[e]
        frame_rot = _slerp(a.frame, b.frame, t)
        sdir = _slerp_dir(a.shoulder_dir, b.shoulder_dir, t)
        reach = (1 - t) * a.reach + t * b.reach
        placed = solver.place(HandPose(path[f], frame_rot, sdir, reach))
        if placed.cut_in_frame:
            placed = _keep_cut_out(solver, path[f], frame_rot, sdir, reach) or placed
        frames.append(placed)
    return frames


def _keep_cut_out(solver: PointerSolver, tip: np.ndarray, frame: np.ndarray, sdir: np.ndarray,
                  reach: float) -> HumanFrame | None:
    """In transit the interpolated shoulder direction can bring the cut into
    the frame; turn it the least (straighter arm first, then up to 90 deg
    of azimuth, then raised, then with the hand rolled about the stick)
    until the cut is off screen."""

    sdir = _unit(sdir)
    tries = []
    for extra_el in (0.0, 15.0, 30.0, 45.0, 60.0):
        for az in (0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0, 90.0, -90.0):
            tries.append((abs(az) + extra_el, az, extra_el))
    tries.sort()
    up = np.array([0.0, 0.0, 1.0])
    stick = frame @ solver.axis_hand
    for roll in (0.0, 0.4, -0.4, 0.8, -0.8):
        hand = rotation_about(stick, roll) @ frame if roll else frame
        for _cost, az, extra_el in tries:
            d = rotation_about(up, math.radians(az)) @ sdir
            if extra_el:
                side = np.cross(d, up)
                if np.linalg.norm(side) > 1e-6:
                    d = rotation_about(side, math.radians(extra_el)) @ d
            for r in sorted({reach, REACH_MAX}):
                placed = solver.place(HandPose(tip, hand, _unit(d), r))
                if not placed.cut_in_frame and placed.swing_deg <= 100.0:
                    return placed
    return None


_SKIN_SUBSAMPLE: dict[int, np.ndarray] = {}


def _skin_points(session: Session, frame: HumanFrame) -> np.ndarray:
    arm = session.arm
    key = id(arm)
    if key not in _SKIN_SUBSAMPLE:
        _SKIN_SUBSAMPLE[key] = np.arange(0, len(arm.vertices), 5)
    return arm.skin(frame.pose, _SKIN_SUBSAMPLE[key])


def trace_clip(session: Session, plan: DemoPlan) -> ClipTrace:
    """Timeline, effector path, ghost schedule and (a2h) arm frames."""

    if session.demonstrator == "a3":
        start = end = np.asarray(plan.cursor_rest, dtype=float)
        timeline = build_timeline(plan, "a3", session.room.fps, start=start, end=end)
        path = effector_path(timeline)
        alpha = ghost_alpha_schedule(plan, timeline, session.ghost_names)
        return ClipTrace("a3", timeline, path, session.ghost_names, alpha)
    # a2h: choose one arm configuration per indication, then start and end
    # with the tip pulled back along the stick of the first / last one
    offset = TIP_RADIUS + 0.001
    chosen, log = _choose_poses(session, plan, offset)
    start, end = _retracted(chosen[0]).tip, _retracted(chosen[-1]).tip
    timeline = build_timeline(plan, "a2h", session.room.fps, start=start, end=end)
    path = effector_path(timeline)
    frames = _human_frames(session, chosen, timeline, path)
    alpha = np.zeros((timeline.frame_count, len(session.ghost_names)))
    return ClipTrace("a2h", timeline, path, session.ghost_names, alpha, frames, {"pose_choices": log})


def apply_frame(session: Session, trace: ClipTrace, f: int) -> None:
    if trace.demonstrator == "a3":
        session.set_cursor(trace.effector[f])
    else:
        session.set_human(trace.human[f])
    if trace.ghost_names:
        session.set_ghost_alphas(trace.ghost_alpha[f])
    for joint, values in trace.qpos.items():
        session.set_joint(joint, float(values[f]))
    session.forward()


def render_clip(room: RoomSpec, plan: DemoPlan, demonstrator: str, *, ghost_names: Sequence[str] = (),
                goal_image_only: bool = False) -> tuple[np.ndarray, ClipTrace]:
    session = Session(room, demonstrator, ghost_names if demonstrator == "a3" else ())
    try:
        trace = trace_clip(session, plan)
        indices = [trace.timeline.frame_count - 1] if goal_image_only else range(trace.timeline.frame_count)
        frames = []
        for f in indices:
            apply_frame(session, trace, f)
            frames.append(session.render())
        return np.asarray(frames, dtype=np.uint8), trace
    finally:
        session.close()


def instruction_meta(trace: ClipTrace) -> dict[str, Any]:
    """Instruction metadata of an a3/a2h furniture clip."""

    return {
        "demo_robots": [],
        "demonstrator": trace.demonstrator,
        "render_contract": RENDER_CONTRACT[trace.demonstrator],
        "indication_dwell_frames": {str(k): list(v) for k, v in trace.timeline.dwell.items()},
    }


CELL_EXCLUSION_NON_C2 = "a3/a2h demonstrators are registered on c2 (video-only) cells; c3/c4c keep the a1 video"


# -- release gates ---------------------------------------------------------------

def _visible_fraction(session: Session, geom_ids: Sequence[int], solo_groups: Sequence[int]) -> float:
    """Pixels of ``geom_ids`` in the full render over pixels when only
    ``solo_groups`` are drawn (no skin): 1.0 unoccluded, 0.0 hidden."""

    mujoco = _mujoco()
    full = session.segmentation(session.option())
    solo = session.segmentation(session.option(groups=solo_groups, skin=False))
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    ids = np.asarray(list(geom_ids))

    def count(seg: np.ndarray) -> int:
        return int(np.sum(np.isin(seg[..., 0], ids) & (seg[..., 1] == geom_type)))

    total = count(solo)
    return 0.0 if total == 0 else count(full) / total


def _target_visible_fraction(session: Session, point: np.ndarray) -> float:
    """Share of a disc around the target's pixel that the arm and hand
    (skin) do not cover, by depth test against a skin-free render."""

    with_skin = session.depth(session.option(groups=(0, 1, 2, GHOST_GROUP), skin=True))
    without = session.depth(session.option(groups=(0, 1, 2, GHOST_GROUP), skin=False))
    u, v = session.camera.pixel(point)
    h, w = with_skin.shape
    yy, xx = np.mgrid[0:h, 0:w]
    disc = (xx - u) ** 2 + (yy - v) ** 2 <= TARGET_DISC_PX ** 2
    if not disc.any():
        return 0.0
    covered = (with_skin < without - 0.01) & disc
    return 1.0 - float(covered.sum()) / float(disc.sum())


def qc_trace(session: Session, plan: DemoPlan, trace: ClipTrace, *, render_again: Callable[[], np.ndarray] | None = None,
             gate_frames: int | None = None, keep_frames: int = 0) -> dict[str, Any]:
    """Machine-check one traced clip (see ``qc_clip``).  ``keep_frames`` > 0
    returns that many uniformly sampled rendered frames under the report key
    ``"_frames"`` (a numpy array; pop it before serialising)."""

    demonstrator = trace.demonstrator
    report: dict[str, Any] = {"demonstrator": demonstrator, "contract": RENDER_CONTRACT[demonstrator]}
    T = trace.timeline.frame_count
    report["frame_count"] = T
    if gate_frames is None:
        gate_frames = gate_frames_for(len(plan.events))
    report["gate_frames"] = gate_frames
    coverage = {}
    for n in REPORT_FRAMES:
        sampled = sampled_frame_indices(T, n)
        coverage[str(n)] = sum(
            1 for e in range(len(plan.events))
            if any(trace.timeline.dwell[e][0] <= f <= trace.timeline.dwell[e][1] for f in sampled))
    report["events_covered_at"] = coverage
    sampled = sampled_frame_indices(T, gate_frames)
    digest = hashlib.sha256()
    keep = set(sampled_frame_indices(T, keep_frames)) if keep_frames > 0 else set()
    kept = []
    for f in range(T):
        apply_frame(session, trace, f)
        img = session.render()
        digest.update(img.tobytes())
        if f in keep:
            kept.append(img)
    report["clip_sha256"] = digest.hexdigest()
    if keep_frames > 0:
        report["_frames"] = np.asarray(kept, dtype=np.uint8)
        report["kept_frame_indices"] = sorted(keep)
    events = []
    for e, event in enumerate(plan.events):
        first, last = trace.timeline.dwell[e]
        inside = [f for f in sampled if first <= f <= last]
        rec: dict[str, Any] = {"event": e, "label": event.label, "role": event.role,
                               "dwell": [first, last], "sampled_frames": inside}
        ok = bool(inside)
        if inside:
            f = inside[len(inside) // 2]
            apply_frame(session, trace, f)
            if event.watch:
                ids = [session._geom(name) for name in event.watch]
                rec["watched_visible"] = round(_visible_fraction(session, ids, (0, 1, 2, GHOST_GROUP)), 4)
                floor = MIN_TARGET_VISIBLE if event.min_visible is None else float(event.min_visible)
                ok = ok and rec["watched_visible"] >= floor
            elif demonstrator == "a3":
                rec["effector_visible"] = round(_visible_fraction(session, [session.cursor_geom], (EFFECTOR_GROUP,)), 4)
                ok = ok and rec["effector_visible"] >= MIN_EFFECTOR_VISIBLE
            else:
                rec["effector_visible"] = round(_visible_fraction(session, [session.tip_geom], (EFFECTOR_GROUP,)), 4)
                rec["target_visible"] = round(_target_visible_fraction(session, np.asarray(event.point, float)), 4)
                ok = ok and rec["effector_visible"] >= MIN_EFFECTOR_VISIBLE and rec["target_visible"] >= MIN_TARGET_VISIBLE
            if trace.human is not None:
                rec["wrist_swing_deg"] = round(trace.human[f].swing_deg, 2)
        rec["pass"] = ok
        events.append(rec)
    report["events"] = events
    gates = {"events": all(r["pass"] for r in events)}
    apply_frame(session, trace, T - 1)
    if demonstrator == "a3":
        # each indication's ghost must be visible at the end; an indication
        # with several ghost parts (box panel + bar, lamp shade + beam + pole)
        # passes on its most visible part
        ghost_vis = {}
        event_vis = []
        for event in plan.events:
            parts = [round(_visible_fraction(session, [session._geom(name)], (GHOST_GROUP,)), 4) for name in event.ghost]
            ghost_vis.update(zip(event.ghost, parts))
            if parts:
                event_vis.append(max(parts))
        report["ghost_visible_final"] = ghost_vis
        gates["ghosts"] = all(v >= MIN_GHOST_VISIBLE for v in event_vis)
    watched_final = {}
    for event in plan.events:
        if event.watch:
            ids = [session._geom(name) for name in event.watch]
            watched_final[event.label] = round(_visible_fraction(session, ids, (0, 1, 2, GHOST_GROUP)), 4)
    if watched_final:
        report["watched_visible_final"] = watched_final
        gates["final_frame"] = all(v >= MIN_TARGET_VISIBLE for v in watched_final.values())
    if trace.human is not None:
        cut_frames = [f for f, frame in enumerate(trace.human) if frame.cut_in_frame]
        worst = (0.0, "", -1)
        swing = 0.0
        for f, frame in enumerate(trace.human):
            apply_frame(session, trace, f)
            stick = session.stick_penetration()
            skin = session.points_penetration(_skin_points(session, frame), exclude=trace.exclude_geoms)
            depth, where = max(stick, skin)
            if depth > worst[0]:
                worst = (depth, where, f)
            swing = max(swing, frame.swing_deg)
        report["cut_frames"] = cut_frames
        report["max_penetration_m"] = round(worst[0], 5)
        report["penetration_where"] = {"geom": worst[1], "frame": worst[2]}
        report["max_wrist_swing_deg"] = round(swing, 2)
        report["pose_choices"] = trace.meta.get("pose_choices", [])
        gates["cut"] = not cut_frames
        gates["penetration"] = worst[0] <= MAX_PENETRATION
    if render_again is not None:
        frames2 = render_again()
        d2 = hashlib.sha256()
        for img in frames2:
            d2.update(img.tobytes())
        report["deterministic"] = d2.hexdigest() == report["clip_sha256"]
        gates["determinism"] = bool(report["deterministic"])
    report["gates"] = gates
    report["pass"] = all(gates.values())
    return report


def qc_clip(room: RoomSpec, plan: DemoPlan, demonstrator: str, *, ghost_names: Sequence[str] = (),
            check_determinism: bool = False, gate_frames: int | None = None, keep_frames: int = 0) -> dict[str, Any]:
    """Render a clip and machine-check it.

    * ``events``: every indication's dwell contains a frame of the uniform
      ``gate_frames`` subsample (by construction; re-checked), and at that
      frame the effector is visible (cursor / stick tip visible fraction) and,
      for a2h, the indicated place is not covered by the arm or hand.
    * ``ghosts`` (a3): every target ghost is visible in the final frame.
    * ``cut`` (a2h): the open shoulder end never projects into the image.
    * ``penetration`` (a2h): stick and skin stay out of the furniture
      (<= 2 mm), every frame.
    * ``determinism`` (optional): a second render is byte-identical.
    """

    session = Session(room, demonstrator, ghost_names if demonstrator == "a3" else ())
    try:
        trace = trace_clip(session, plan)
        again = (lambda: render_clip(room, plan, demonstrator, ghost_names=ghost_names)[0]) if check_determinism else None
        return qc_trace(session, plan, trace, render_again=again, gate_frames=gate_frames, keep_frames=keep_frames)
    finally:
        session.close()


__all__ = [
    "Camera",
    "ClipTrace",
    "DEMONSTRATORS",
    "DemoPlan",
    "DemonstratorUnsupported",
    "GATE_FRAMES",
    "gate_frames_for",
    "Indication",
    "RENDER_CONTRACT",
    "RoomSpec",
    "add_fragments",
    "build_timeline",
    "cursor_xml",
    "demonstrator_of",
    "instruction_meta",
    "ghost_geom",
    "qc_clip",
    "qc_trace",
    "render_clip",
    "sampled_frame_indices",
    "strip_bodies",
    "trace_clip",
]

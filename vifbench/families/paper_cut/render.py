"""paper_cut v2 contract renderer: a white suction Panda on a desk sticks four
chuanghua cutouts onto a vertical window pane.

Split architecture (box_modules v3 / bookcase_shelves v2 precedent): scoring
lives in the abstract spec environment; this module is the a1 demo renderer
AND the motion source of the OSC arm execution backend (`vifbench/envs/paper_cut_arm.py`
shares execute_pick / execute_stick verbatim).

World geometry (owner decisions 2026-09-09/10): pane 0.96 x 0.48 m centred
on the base at sill height 1.16 m (the largest 10 mm-plannable rectangle of
the planner's own reach map -- the naive probe's "dead zone" in front of the
base vanishes once wrist yaw and IK seeds are searched), base 0.57 m from the
pane, a 2 x 2 kit on a 0.44 m tray (slight overlap allowed; the kit is
layered so the cutout picked first lies on top).  Cutouts are one extruded
mesh each (assets via `patterns` / `mesh`), 0.205-0.22 m.

Animation contract (2026-08-22 chuanghua rules + the box v3 rig):
  1. attach only after a converged P landing (ATTACH_TOL), never on a timer;
  2. a common measured-pose kinematic attachment aligns the carried cutout
     from flat to upright as the wrist turns, for both rendering and OSC;
  3. wrist orientation is commanded in full (Rdes) and SLERP-interpolated, so
     the motif lands upright and the cup meets the pane square-on;
  4. the press approaches the pane and converges to PRESS_TOL; a geometric
     glass barrier preserves measured x/z, followed by a short seat slide;
  5. joint acceleration clamp, joint-limit braking, end-brakes everywhere;
  6. every frame is audited: cutout-vs-pane depth, cutout-vs-cutout overlap
     on the pane; the render raises on any contract miss.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .common import CUT_SIZE, PANE_GAP
from .mesh import cutout_mesh_xml
from .patterns import MOTIF_IDS, motifs_overlap, family_masks


def _mujoco() -> Any:
    import mujoco

    return mujoco


FPS = 20
FRAME_W, FRAME_H = 640, 512

# ---- world geometry (m) -----------------------------------------------------
PANE_C = np.array([0.05, 0.952, 1.40])     # glass centre (sill 1.16 m)
PANE_HALF = (0.48, 0.24)                   # glass half extents (x, z)
GLASS_T = 0.006                            # glass half thickness
FRAME_M = 0.035                            # window frame bar width
PANE_FRONT_Y = PANE_C[1] - GLASS_T         # room-side glass surface
DESK_TOP = 0.760
DESK_C = (0.0, 0.52)
DESK_HALF = (0.75, 0.32)
BASE = np.array([0.05, 0.38, DESK_TOP + 0.002])
TRAY_C = np.array([-0.45, 0.42])
TRAY_HALF = (0.22, 0.22, 0.008)
TRAY_TOP = DESK_TOP + 2 * TRAY_HALF[2]
TRAY_CELLS = ((-0.105, -0.105), (0.105, -0.105), (-0.105, 0.105), (0.105, 0.105))
TRAY_YAW = (0.10, -0.15, 0.20, -0.05)      # per-cell resting yaw (deterministic)
CUT_T = 0.0015                             # cutout half thickness
RELEASE_TO_PANE_M = 0.030
CUT_STICK_Y = PANE_FRONT_Y - CUT_T         # centre y of a stuck cutout
RED = "0.77 0.12 0.13 1"
CAMERA = ((-0.90, -1.10, 1.62), (0.02, 0.55, 1.15), 44.0)
PARK = np.array([0.55, 0.30, 1.02])
# Low, far-right tool rest keeps the arm outside the pane in the fixed camera.
REST_VISIBLE_FRACTION = 0.95
REST_POSITIONS = (
    (0.70, 0.50, 0.84), (0.65, 0.50, 0.84), (0.60, 0.50, 0.84),
    (0.70, 0.60, 0.84), (0.65, 0.65, 0.84), (0.55, 0.45, 0.84),
    (0.70, 0.35, 0.84), (0.60, 0.35, 0.84), (0.55, 0.30, 0.84),
    (0.70, 0.50, 0.94), (0.60, 0.40, 0.94), (0.55, 0.20, 0.90),
)

# ---- motion contract --------------------------------------------------------
ATTACH_TOL = 0.006                         # cup-to-cutout landing (vertical gap tracked separately)
PRESS_TOL = 0.015                          # the seat glide covers the residual (bookcase v2: 25 mm)
SAFE_STANDOFF = 0.25                       # first carry waypoint: well clear of the pane
CARRY_PANE_GUARD = 0.03                    # a carried cutout outside the corridor stays this far from the glass
CORRIDOR = 0.003                           # x/z clamp half-width near the pane
PRE_STANDOFF = 0.12                        # pre-point distance in front of the pane
HOVER = 0.10
CUP_GAP = 0.0                              # cup face sits on the cutout
MAX_PANE_DEPTH = 0.001                     # cutout may not enter the glass by more
ZDN = np.array([0.0, 0.0, -1.0])
R_PICK0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # tool z down, x along +x
R_UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # cutout: local z -> -y (faces room), local y -> +z
R_PRESS_NOMINAL = R_UPRIGHT @ R_PICK0.T    # nominal press orientation (the actual one is measured at attach)


def pane_world(xy) -> np.ndarray:
    """Centre of a cutout stuck at pane-relative (x right, y up)."""
    x, y = float(xy[0]), float(xy[1])
    return np.array([PANE_C[0] + x, CUT_STICK_Y, PANE_C[2] + y])


def tray_world(
    cell: int,
    layer: int = 0,
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Cell centre; `layer` stacks the kit so overlapping corners read as
    paper on paper (layer 0 = bottom).

    ``scale`` and ``translate`` are the episode's two rigid-kit jitter
    numbers, the SAME two the abstract plane uses (common.kit_transform).
    The desk is the render's horizontal plane, so the abstract kit row's
    (dx, dy) is the tray's (x, depth); the stack pitch rides on the scaled
    cutout thickness so the layers stay flush at any scale."""
    dx, dy = TRAY_CELLS[cell]
    return np.array([
        TRAY_C[0] + dx * scale + translate[0],
        TRAY_C[1] + dy * scale + translate[1],
        TRAY_TOP + (CUT_T + layer * 2 * CUT_T) * scale,
    ])


def _rz_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b)); sn = float(np.linalg.norm(v))
    if sn < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = v / sn
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sn * K + (1 - c) * K @ K


def _rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    _mujoco().mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def inplane_yaw_deg(quat) -> float:
    """In-plane rotation of a cutout about the pane normal relative to
    R_UPRIGHT, degrees in (-180, 180]."""
    rel = R_UPRIGHT.T @ _mat(np.asarray(quat, float)).reshape(3, 3)
    return float(np.degrees(np.arctan2(rel[1, 0], rel[0, 0])))


def seat_quat(quat) -> np.ndarray:
    """Flat on the glass, KEEPING the in-plane rotation the cutout had at
    release (2026-10-03; before, the seat glide silently snapped it
    upright, so rotation could never be wrong and was never scored)."""
    a = np.radians(inplane_yaw_deg(quat))
    rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return _quat(R_UPRIGHT @ rz)


def _mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    _mujoco().mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _qmul(a, b) -> np.ndarray:
    r = np.zeros(4)
    _mujoco().mju_mulQuat(r, np.asarray(a, float), np.asarray(b, float))
    return r


def _qinv(q) -> np.ndarray:
    r = np.zeros(4)
    _mujoco().mju_negQuat(r, np.asarray(q, float))
    return r


def _slerp(q0, q1, t: float) -> np.ndarray:
    q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def _rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle (rad) between two rotation matrices."""
    c = (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1.0) / 2.0
    return math.acos(min(1.0, max(-1.0, c)))


def _rot_log(Rm: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix (world-frame error vector)."""
    q = _quat(Rm)
    if q[0] < 0:
        q = -q
    v = np.asarray(q[1:], float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3)
    return v / n * (2.0 * math.atan2(n, float(q[0])))


# ---- scene ------------------------------------------------------------------
def _robosuite_assets_root() -> Path:
    import robosuite

    return Path(robosuite.__file__).resolve().parent / "models" / "assets"


def _absify(root, base: Path) -> None:
    for m in root.iter("mesh"):
        f = m.get("file")
        if f and not f.startswith("/"):
            m.set("file", str(base / f))
    for t in root.iter("texture"):
        f = t.get("file")
        if f and not f.startswith("/"):
            t.set("file", str(base / f))


def _panda_suction_xml(base_pos, base_yaw: float = 0.0) -> tuple[str, str]:
    """Panda with the gripper fingers replaced by a suction stick + cup
    (bookcase_shelves v2 merge: group 1 visuals are what the camera sees,
    group 0 collision meshes stay for contact audits but are hidden)."""
    import xml.etree.ElementTree as ET

    rs = _robosuite_assets_root()
    rt = ET.parse(rs / "robots" / "panda" / "robot.xml").getroot()
    _absify(rt, rs / "robots" / "panda")
    gr = ET.parse(rs / "grippers" / "panda_gripper.xml").getroot()
    _absify(gr, rs / "grippers")
    assets = ""
    for el in rt.findall("asset"):
        assets += "".join(ET.tostring(c, encoding="unicode") for c in el)
    for el in gr.findall("asset"):
        assets += "".join(ET.tostring(c, encoding="unicode") for c in el)
    robot_body = rt.find("worldbody")[0]
    hand = next(b for b in robot_body.iter("body") if b.get("name") == "right_hand")
    grip_body = gr.find("worldbody")[0]
    for b in list(grip_body.iter("body")):
        for child in list(b):
            if child.tag == "body" and child.get("name") in ("leftfinger", "rightfinger"):
                b.remove(child)
    eef = next(b for b in grip_body.iter("body") if b.get("name") == "eef")
    gz = abs(float((eef.get("pos") or "0 0 0.097").split()[2]))
    if gz < 0.03:
        gz = 0.097
    eef.append(ET.fromstring(
        f'<geom type="cylinder" size="0.011 {gz/2 - 0.006:.4f}" pos="0 0 {-gz/2:.4f}" '
        f'rgba="0.25 0.26 0.30 1" group="1" contype="0" conaffinity="0"/>'))
    eef.append(ET.fromstring(
        '<geom type="cylinder" size="0.024 0.006" pos="0 0 -0.005" '
        'rgba="0.85 0.60 0.20 1" group="1" contype="0" conaffinity="0"/>'))
    hand.append(grip_body)
    body = ET.tostring(robot_body, encoding="unicode")
    q = (math.cos(base_yaw / 2), 0, 0, math.sin(base_yaw / 2))
    wrapped = (f'<body name="panda_root" pos="{base_pos[0]} {base_pos[1]} {base_pos[2]}" '
               f'quat="{q[0]} {q[1]} {q[2]} {q[3]}">{body}</body>')
    return assets, wrapped


def _cam_xml(pos, lookat, fovy: float) -> str:
    pos = np.asarray(pos, float)
    z = pos - np.asarray(lookat, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return (f'<camera name="maincam" pos="{pos[0]} {pos[1]} {pos[2]}" fovy="{fovy}" '
            f'xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}"/>')


_G2 = 'group="2" contype="0" conaffinity="0"'


def _room_xml(cam: str) -> str:
    wall = "0.86 0.82 0.74 1"
    wy = PANE_C[1] + GLASS_T + 0.05
    fw = FRAME_M
    hx, hz = PANE_HALF
    cx, cz = PANE_C[0], PANE_C[2]
    # the wall is four slabs around the opening; side slabs span only the
    # window band so no two slabs share a face (coplanar overlap = z-fighting)
    return "".join([
        f'<geom name="floor" type="plane" size="6 6 0.1" rgba="0.70 0.60 0.48 1" {_G2}/>',
        f'<geom type="box" size="3 0.05 {(2.8 - (cz + hz + fw)) / 2:.4f}" pos="{cx} {wy} {(2.8 + cz + hz + fw) / 2:.4f}" rgba="{wall}" {_G2}/>',
        f'<geom type="box" size="3 0.05 {(cz - hz - fw) / 2:.4f}" pos="{cx} {wy} {(cz - hz - fw) / 2:.4f}" rgba="{wall}" {_G2}/>',
        f'<geom type="box" size="{(3 - (hx + fw)) / 2:.4f} 0.05 {hz + fw:.4f}" pos="{cx - (3 + hx + fw) / 2:.4f} {wy} {cz}" rgba="{wall}" {_G2}/>',
        f'<geom type="box" size="{(3 - (hx + fw)) / 2:.4f} 0.05 {hz + fw:.4f}" pos="{cx + (3 + hx + fw) / 2:.4f} {wy} {cz}" rgba="{wall}" {_G2}/>',
        f'<geom type="box" size="0.05 2.5 1.4" pos="-2.2 {wy - 2.5} 1.4" rgba="0.90 0.87 0.80 1" {_G2}/>',
        f'<geom type="cylinder" size="1.1 0.005" pos="0.1 -0.2 0.005" rgba="0.55 0.58 0.52 1" {_G2}/>',
        cam,
    ])


def _window_xml() -> str:
    FR = "0.42 0.30 0.20 1"
    fw = FRAME_M
    hx, hz = PANE_HALF
    cx, y, cz = PANE_C
    return "".join([
        f'<geom name="frame_top" type="box" size="{hx + 2 * fw} 0.018 {fw}" pos="{cx} {y + 0.005} {cz + hz + fw}" rgba="{FR}" {_G2}/>',
        f'<geom name="frame_bottom" type="box" size="{hx + 2 * fw} 0.018 {fw}" pos="{cx} {y + 0.005} {cz - hz - fw}" rgba="{FR}" {_G2}/>',
        f'<geom name="frame_left" type="box" size="{fw} 0.018 {hz}" pos="{cx - hx - fw} {y + 0.005} {cz}" rgba="{FR}" {_G2}/>',
        f'<geom name="frame_right" type="box" size="{fw} 0.018 {hz}" pos="{cx + hx + fw} {y + 0.005} {cz}" rgba="{FR}" {_G2}/>',
        f'<geom name="sill" type="box" size="{hx + 2 * fw} 0.03 0.014" pos="{cx} {y - 0.012} {cz - hz - 2 * fw - 0.012}" rgba="{FR}" {_G2}/>',
        f'<geom name="glass" type="box" size="{hx} {GLASS_T} {hz}" pos="{cx} {y} {cz}" rgba="0.72 0.84 0.95 0.55" group="2"/>',
    ])


def _desk_xml(translate: tuple[float, float] = (0.0, 0.0)) -> str:
    wood = "0.55 0.40 0.27 1"
    cx, cy = DESK_C
    hw, hd = DESK_HALF
    legs = "".join(
        f'<geom type="box" size="0.025 0.025 {(DESK_TOP - 0.03) / 2:.4f}" '
        f'pos="{cx + sx * (hw - 0.05)} {cy + sy * (hd - 0.05)} {(DESK_TOP - 0.03) / 2:.4f}" rgba="0.30 0.22 0.15 1" {_G2}/>'
        for sx in (-1, 1) for sy in (-1, 1))
    top = (f'<geom name="desk_top" type="box" size="{hw} {hd} 0.015" pos="{cx} {cy} {DESK_TOP - 0.015}" '
           f'rgba="{wood}" {_G2}/>')
    # the tray plate rides with the kit it holds (its SIZE is furniture and
    # does not scale -- only the kit on top of it does)
    tray = (f'<geom name="tray" type="box" size="{TRAY_HALF[0]} {TRAY_HALF[1]} {TRAY_HALF[2]}" '
            f'pos="{TRAY_C[0] + translate[0]} {TRAY_C[1] + translate[1]} {DESK_TOP + TRAY_HALF[2]}" '
            f'rgba="0.93 0.91 0.86 1" {_G2}/>')
    return legs + top + tray


_MESH_CACHE: dict[float, dict[str, tuple[str, int]]] = {}   # scale -> motif -> (xml, nverts)


def _cutout_assets(scale: float = 1.0) -> tuple[str, str, dict[str, int]]:
    """The episode's cutout meshes. Every cutout takes the SAME uniform
    scale, so the kit's relative geometry survives the jitter exactly."""
    key = round(float(scale), 9)
    if key not in _MESH_CACHE:
        masks = family_masks()
        _MESH_CACHE[key] = {
            k: cutout_mesh_xml(f"{k}_mesh", masks[k], CUT_SIZE[k] * key)
            for k in MOTIF_IDS
        }
    meshes = _MESH_CACHE[key]
    assets = "".join(x for x, _ in meshes.values())
    bodies = "".join(
        f'<body name="{k}" mocap="true" pos="0 0 -1">'
        f'<geom name="{k}_geom" type="mesh" mesh="{k}_mesh" rgba="{RED}" group="2" contype="0" conaffinity="0"/></body>'
        for k in MOTIF_IDS)
    return assets, bodies, {k: n for k, (_, n) in meshes.items()}


def _scene_xml(assets: str, body: str) -> str:
    return f"""<mujoco>
  <compiler angle="radian"/>
  <option gravity="0 0 0"/>
  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.45 0.45 0.45"/>
    <global offwidth="{FRAME_W}" offheight="{FRAME_H}"/><quality shadowsize="4096"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.85 0.87 0.90" width="64" height="64"/>
    {assets}
  </asset>
  <worldbody>
    <light pos="1.5 -2.5 3.5" dir="-0.3 0.5 -0.75" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <light pos="-1.5 -1 3" dir="0.3 0.3 -0.8" diffuse="0.3 0.3 0.3" castshadow="false"/>
    {body}
  </worldbody>
</mujoco>"""


def build_scene_xml(
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> str:
    """The room for ONE episode. ``scale``/``translate`` are that
    episode's rigid-kit jitter, read off its scene by the caller
    (common.kit_transform) -- never a module constant. Defaults are the
    identity, so every pre-jitter caller builds the room it always did."""
    pa, pb = _panda_suction_xml(tuple(BASE), base_yaw=math.radians(90))
    cam = _cam_xml(CAMERA[0], CAMERA[1], CAMERA[2])
    ma, mb, _ = _cutout_assets(scale)
    return _scene_xml(
        pa + ma,
        _room_xml(cam) + _window_xml() + _desk_xml(translate) + pb + mb,
    )


# ---- kinematic rig ----------------------------------------------------------
class _Rig:
    """Kinematic DLS-IK puppet with the box v3 / bookcase v2 ik_step semantics
    (rate-limit reference captured BEFORE the solver iterations, joint
    acceleration clamp, joint-limit braking rule).  Carried objects are
    moved by one measured-tool attachment rule and a glass surface barrier."""

    NEUTRAL = np.array([0.0, -0.35, 0.0, -2.1, 0.0, 1.75, 0.785])
    ACCEL = 0.012
    # Virtual joint limits (rad): the tray is front-left and the pane is
    # straight ahead, so every target is reachable in the arm's natural
    # branch; the Panda's full +-2.9 rad joint-1 range also admits an
    # over-the-shoulder branch that the DLS solver readily falls into and
    # from which the pane is unreachable by a Cartesian (OSC) path.  Both
    # dialects live inside these limits (the joint-limit braking rule
    # enforces them), so a policy's EE path stays in the demo's branch.
    VIRTUAL_LIMITS = {0: (-1.3, 2.1)}

    def __init__(self, xml: str, headless: bool = False) -> None:
        mujoco = _mujoco()
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.jids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
        for k, (lo, hi) in self.VIRTUAL_LIMITS.items():
            self.m.jnt_range[self.jids[k]] = (max(lo, self.m.jnt_range[self.jids[k]][0]),
                                              min(hi, self.m.jnt_range[self.jids[k]][1]))
        self.qadr = [self.m.jnt_qposadr[j] for j in self.jids]
        self.dadr = [self.m.jnt_dofadr[j] for j in self.jids]
        for a, v in zip(self.qadr, self.NEUTRAL):
            self.d.qpos[a] = v
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
        self.m.site_rgba[:, 3] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.frames: list[np.ndarray] = []
        self.headless = headless
        self.renderer = None if headless else mujoco.Renderer(self.m, FRAME_H, FRAME_W)
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[0] = 0      # hide grey collision meshes
        self.frame_hook: Callable[["_Rig", int], None] | None = None
        self.carry: tuple[str, np.ndarray, np.ndarray] | None = None   # (body, rel_pos, rel_quat)
        self._carry_grab: tuple[np.ndarray, np.ndarray] | None = None
        self._tool_edge: tuple[bool, str] | None = None
        self._seating: dict[str, dict[str, Any]] = {}
        self._last_release: dict[str, Any] | None = None
        self.carry_clamp: tuple[np.ndarray, float] | None = None       # legacy press-phase audit marker
        self.max_accel = 0.0
        self.suction_on = False
        self.suction_events: list[tuple[int, bool]] = []
        self._motion_plan_diagnostics: list[dict[str, Any]] = []
        self.osc_emulate = False
        self._sp: np.ndarray | None = None
        self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])

    # -- kinematics --
    def ee(self) -> np.ndarray:
        return self.d.site_xpos[self.sid].copy()

    def R(self) -> np.ndarray:
        return self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik_step(self, target, zdes=None, Rdes=None, iters=20, rate=0.045, ns_gain=0.20) -> None:
        # the frame's REFERENCE (what the primitive is asking for); the OSC
        # drive of the arm env reads it as the command intent
        self._ref = (np.array(target, float), None if Rdes is None else np.array(Rdes, float),
                     None if zdes is None else np.array(zdes, float))
        q0 = np.array([self.d.qpos[a] for a in self.qadr])
        self._ik_iterate(target, zdes, Rdes, iters, ns_gain)
        qf = np.array([self.d.qpos[a] for a in self.qadr])
        self._commit(q0, qf, rate)

    def _ik_iterate(self, target, zdes, Rdes, iters, ns_gain) -> None:
        """The DLS iterations of one ik_step (joints move, nothing is
        committed)."""
        mujoco = _mujoco()
        for _ in range(iters):
            mujoco.mj_forward(self.m, self.d)
            p = self.d.site_xpos[self.sid]
            R = self.d.site_xmat[self.sid].reshape(3, 3)
            ep = np.asarray(target) - p
            rows = [ep]
            jacp = np.zeros((3, self.m.nv)); jacr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.sid)
            J = jacp[:, self.dadr]
            if Rdes is not None:
                er = 0.3 * (np.cross(R[:, 0], Rdes[:, 0]) + np.cross(R[:, 1], Rdes[:, 1]) + np.cross(R[:, 2], Rdes[:, 2]))
                rows.append(er); J = np.vstack([J, 0.6 * jacr[:, self.dadr]])
            elif zdes is not None:
                er = 0.6 * np.cross(R[:, 2], np.asarray(zdes) / np.linalg.norm(zdes))
                rows.append(er); J = np.vstack([J, 0.6 * jacr[:, self.dadr]])
            err = np.concatenate(rows)
            if np.linalg.norm(err[:3]) < 5e-4 and (len(err) == 3 or np.linalg.norm(err[3:]) < 4e-3):
                break
            JJt_inv = np.linalg.solve(J @ J.T + 3e-3 * np.eye(J.shape[0]), np.eye(J.shape[0]))
            Jpinv = J.T @ JJt_inv
            dq = Jpinv @ err
            q = np.array([self.d.qpos[a] for a in self.qadr])
            dq_null = (np.eye(7) - Jpinv @ J) @ (ns_gain * (self.NEUTRAL - q))
            dq = np.clip(dq + dq_null, -0.08, 0.08)
            for k, a in enumerate(self.qadr):
                lo, hi = self.m.jnt_range[self.jids[k]]
                self.d.qpos[a] = np.clip(self.d.qpos[a] + dq[k], lo, hi)

    def _commit(self, q0: np.ndarray, qf: np.ndarray, rate: float = 0.045) -> None:
        """Rate clamp, acceleration clamp and joint-limit braking between
        the frame's start configuration q0 and the desired qf."""
        mujoco = _mujoco()
        dq_f = np.clip(qf - q0, -rate, rate)
        if not hasattr(self, "_dq_prev"):
            self._dq_prev = np.zeros(7)
        A = self.ACCEL
        dq_f = np.clip(dq_f, self._dq_prev - A, self._dq_prev + A)
        # joint-limit braking rule, LAST, discrete-safe form
        for k in range(7):
            lo, hi = self.m.jnt_range[self.jids[k]]
            up_room = max(hi - 0.005 - q0[k], 0.0)
            dn_room = max(q0[k] - (lo + 0.005), 0.0)
            cap_up = -A / 2 + math.sqrt(A * A / 4 + 2 * A * up_room)
            cap_dn = -A / 2 + math.sqrt(A * A / 4 + 2 * A * dn_room)
            dq_f[k] = np.clip(dq_f[k], -cap_dn, cap_up)
        qf = q0 + dq_f
        for k, a in enumerate(self.qadr):
            lo, hi = self.m.jnt_range[self.jids[k]]
            self.d.qpos[a] = np.clip(qf[k], lo, hi)
        mujoco.mj_forward(self.m, self.d)

    # -- mocap objects --
    def set_mocap(self, name: str, pos=None, quat=None) -> None:
        mujoco = _mujoco()
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        mid = self.m.body_mocapid[b]
        if pos is not None:
            self.d.mocap_pos[mid] = pos
        if quat is not None:
            self.d.mocap_quat[mid] = quat

    def get_mocap(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        mujoco = _mujoco()
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        mid = self.m.body_mocapid[b]
        return self.d.mocap_pos[mid].copy(), self.d.mocap_quat[mid].copy()

    def attach(self, name: str) -> None:
        """Freeze the object's pose relative to the tool frame."""
        pos, quat = self.get_mocap(name)
        R = self.R(); p = self.ee()
        rel_pos = R.T @ (pos - p)
        rel_quat = _qmul(_qinv(_quat(R)), quat)
        self.carry = (name, rel_pos, rel_quat)
        self._carry_grab = (rel_pos.copy(), rel_quat.copy())
        self._seating.pop(name, None)

    def release(self) -> None:
        self.carry = None
        self._carry_grab = None
        self.carry_clamp = None

    def tool_event(self, on: bool, name: str) -> None:
        """Queue one public suction edge; do not change its pre-action state."""
        self._tool_edge = (bool(on), name)
        self._ref = (self.ee(), self.R(), None)
        self.snap()
        if on and (self.carry is None or self.carry[0] != name):
            raise RuntimeError(f"paper_cut suction failed to attach {name}")
        if not on and (self.carry is not None or self._last_release is None
                       or self._last_release["name"] != name):
            raise RuntimeError(f"paper_cut suction failed to release {name}")

    def begin_release(self) -> dict[str, Any] | None:
        """Detach once and schedule seating/drop motion on later control ticks."""
        if self.carry is None:
            return None
        name = self.carry[0]
        position, quaternion = self.get_mocap(name)
        self.release()
        on_pane = (position[1] >= PANE_FRONT_Y - RELEASE_TO_PANE_M
                   and abs(position[0] - PANE_C[0]) <= PANE_HALF[0]
                   and abs(position[2] - PANE_C[2]) <= PANE_HALF[1])
        target = position.copy()
        if on_pane:
            target[1] = CUT_STICK_Y
            target_quaternion = seat_quat(quaternion)
            duration = SEAT_GLIDE
        else:
            over_desk = (abs(position[0] - DESK_C[0]) <= DESK_HALF[0]
                         and abs(position[1] - DESK_C[1]) <= DESK_HALF[1])
            target[2] = (DESK_TOP if over_desk else 0.0) + CUT_T
            target_quaternion = _quat(np.eye(3))
            duration = 0.25
        record = {"name": name, "on_pane": on_pane,
                  "position": position.copy(), "quaternion": quaternion.copy(),
                  "target": target.copy(), "target_quaternion": target_quaternion.copy()}
        self._last_release = record
        if (np.linalg.norm(target - position) > 1e-9
                or _rot_angle(_mat(target_quaternion), _mat(quaternion)) > 1e-7):
            self._seating[name] = {**record, "tick": 0, "ticks": max(1, math.ceil(duration * FPS))}
        else:
            self.set_mocap(name, pos=target, quat=target_quaternion)
        return record

    def _advance_seating(self) -> None:
        """Exactly one object-motion update for each public control tick."""
        for name, motion in list(self._seating.items()):
            motion["tick"] += 1
            progress = min(1.0, motion["tick"] / motion["ticks"])
            blend = 10 * progress ** 3 - 15 * progress ** 4 + 6 * progress ** 5
            position = motion["position"] + (motion["target"] - motion["position"]) * blend
            quaternion = _slerp(motion["quaternion"], motion["target_quaternion"], blend)
            self.set_mocap(name, pos=position, quat=quaternion)
            if progress == 1.0:
                self._seating.pop(name)

    def _apply_tool_edge(self) -> None:
        """The renderer's geometric counterpart of the native public edge."""
        if self._tool_edge is None:
            return
        on, _expected = self._tool_edge
        self._tool_edge = None
        self.suction(on)
        if on:
            candidates = []
            for name in MOTIF_IDS:
                position, _ = self.get_mocap(name)
                if position[2] < 0.0 or position[1] >= PANE_FRONT_Y - RELEASE_TO_PANE_M:
                    continue
                gap = float(np.linalg.norm(self.ee() - position - [0.0, 0.0, CUT_T]))
                if gap < 0.030:
                    candidates.append((gap, name))
            if candidates:
                self.attach(min(candidates)[1])
        else:
            self.begin_release()

    def carried_pose(self) -> tuple[np.ndarray, np.ndarray]:
        name, rel_pos, rel_quat = self.carry
        R = self.R(); p = self.ee()
        pos = p + R @ rel_pos
        # The glass is a geometric barrier shared by semantic and public
        # actions. It never clamps the cutout to a mission's target x/z.
        if (abs(pos[0] - PANE_C[0]) <= PANE_HALF[0]
                and abs(pos[2] - PANE_C[2]) <= PANE_HALF[1]):
            pos = pos.copy()
            pos[1] = min(pos[1], CUT_STICK_Y)
        return pos, _qmul(_quat(R), rel_quat)

    def _apply_carry(self) -> None:
        if self.carry is not None:
            # One measured-pose attachment rule for video, semantic oracle
            # and public OSC replay. No timed oracle-only upright blend.
            if self._carry_grab is not None:
                rotation = self.R()
                angle = math.acos(float(np.clip(np.dot(rotation[:, 2], ZDN), -1.0, 1.0)))
                progress = min(1.0, max(0.0, angle / (math.pi / 2)))
                blend = progress * progress * (3 - 2 * progress)
                initial_pos, initial_quat = self._carry_grab
                upright_pos = rotation.T @ np.array([0.0, CUT_T + CUP_GAP, 0.0])
                upright_quat = _qmul(_qinv(_quat(rotation)), _quat(R_UPRIGHT))
                self.carry = (self.carry[0], initial_pos + (upright_pos - initial_pos) * blend,
                              _slerp(initial_quat, upright_quat, blend))
            pos, quat = self.carried_pose()
            self.set_mocap(self.carry[0], pos=pos, quat=quat)

    # -- frame bookkeeping --
    def _track_step(self) -> None:
        cur = np.array([self.d.qpos[a] for a in self.qadr])
        if hasattr(self, "_q_last"):
            dq = cur - self._q_last
            if hasattr(self, "_dq_prev"):
                self.max_accel = max(self.max_accel, float(np.abs(dq - self._dq_prev).max()))
            self._dq_prev = dq
        self._q_last = cur

    # ---- OSC re-execution (paper_cut OSC contract v2) -------------------
    # With osc_emulate on, every frame is re-executed the way the arm env's
    # raw-OSC dialect executes a command: the primitive's reference for the
    # frame (or, without one, the pose it moved to) becomes the command,
    # the joints are put back where the frame started, and ONE dialect IK
    # step (full tool frame, no null-space pull, joint rate 0.06) plus the
    # dialect's setpoint bookkeeping (30 mm step clamp, 30 mm anti-windup)
    # produces the frame.  The demo renderer and the plan sandbox use it,
    # so the demo motion is the motion the arm env records.
    OSC_STEP = 0.030
    OSC_RATE = 0.10

    def osc_intent(self) -> tuple[np.ndarray, np.ndarray]:
        ref = getattr(self, "_ref", None)
        self._ref = None
        if ref is None:
            return self.ee(), self.R()
        R_int = self.R()
        if ref[1] is not None:
            R_int = ref[1]
        elif ref[2] is not None:
            z = ref[2] / np.linalg.norm(ref[2])
            R_int = _rz_between(R_int[:, 2], z) @ R_int
        return ref[0], np.array(R_int, float)

    def osc_reexec(self) -> None:
        p_int, R_int = self.osc_intent()
        for a, v in zip(self.qadr, self._q_frame):
            self.d.qpos[a] = v
        _mujoco().mj_forward(self.m, self.d)
        ee = self.ee()
        sp = self._sp if getattr(self, "_sp", None) is not None else ee
        dpos = p_int - sp
        n = float(np.linalg.norm(dpos))
        cap = P_STEP_CAP if getattr(self, "_p_loop", False) else self.OSC_STEP
        if n > cap:
            dpos *= cap / n
        sp = sp + dpos                 # pure integration (no leash), the arm env's dialect
        self._sp = sp
        self._last_cmd = dpos
        self.ik_step(sp, Rdes=R_int, ns_gain=0.0, rate=self.OSC_RATE)
        self._ref = None
        # the arm env's stall rule (paper_cut_arm STALL_ERR_M / STALL_FRAMES):
        # the renderer has no recovery, it counts where the dialect would
        # have needed one (metrics['osc_stalls'])
        err = float(np.linalg.norm(self.ee() - sp))
        self._stall_run = getattr(self, "_stall_run", 0) + 1 if err > self.STALL_ERR else 0
        if self._stall_run >= self.STALL_FRAMES:
            self._stall_run = 0
            self._stall_events = getattr(self, "_stall_events", 0) + 1

    STALL_ERR = 0.025
    STALL_FRAMES = 5

    def log_frame(self, cmd=None) -> None:
        """Motion log of one control frame (EE after the frame, commanded
        displacement, suction): the sandbox's and the episode's motion
        audit (motion_audit) read it."""
        log = getattr(self, "_motion_log", None)
        if log is None:
            log = self._motion_log = []
        log.append((self.ee(), None if cmd is None else np.asarray(cmd, float)[:3].copy(), bool(self.suction_on),
                    getattr(self, "_segment", None), _quat(self.R())))

    def _sandbox_snap(self) -> None:
        """A frame inside a plan sandbox: OSC re-execution + bookkeeping +
        the carry/pane checks, no hooks, no rendering, no frame list."""
        self.osc_reexec()
        self._track_step()
        self._apply_carry()
        self._apply_tool_edge()
        self._apply_carry()
        self._advance_seating()
        self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])
        self._sandbox_frames += 1
        self.log_frame(getattr(self, "_last_cmd", None))
        if self.carry is not None:
            pos, _ = self.get_mocap(self.carry[0])
            if self.carry_clamp is None and pos[1] > PANE_FRONT_Y - CARRY_PANE_GUARD:
                raise RuntimeError("sandbox: carry intrusion")
            if pos[1] - CUT_STICK_Y > MAX_PANE_DEPTH:
                raise RuntimeError("sandbox: pane depth")
        if self._sandbox_frames > self._sandbox_budget:
            raise RuntimeError("sandbox: frame budget")

    def snap(self) -> None:
        if getattr(self, "_sandbox", False):
            return self._sandbox_snap()
        emulate = getattr(self, "osc_emulate", False)
        if emulate:
            self.osc_reexec()
        self._track_step()
        self._apply_carry()
        self._apply_tool_edge()
        self._apply_carry()
        self._advance_seating()
        self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])
        _mujoco().mj_forward(self.m, self.d)   # forward BEFORE rendering (freshness rule)
        self.log_frame(getattr(self, "_last_cmd", None) if emulate else None)
        if self.frame_hook is not None:
            self.frame_hook(self, len(self.frames))
        if self.renderer is not None:
            self.renderer.update_scene(self.d, camera="maincam", scene_option=self.scene_option)
            self.frames.append(self.renderer.render().copy())
        else:
            self.frames.append(None)

    def brake(self, max_frames: int = 10) -> None:
        mujoco = _mujoco()
        A = self.ACCEL
        for _ in range(max_frames):
            prev = getattr(self, "_dq_prev", np.zeros(7))
            mag = np.maximum(np.abs(prev) - A, 0.0)
            if mag.max() <= 1e-6:
                break
            dq = np.sign(prev) * mag
            for k, a in enumerate(self.qadr):
                lo, hi = self.m.jnt_range[self.jids[k]]
                self.d.qpos[a] = np.clip(self.d.qpos[a] + dq[k], lo, hi)
            mujoco.mj_forward(self.m, self.d)
            self._ref = None
            self.snap()

    def move(self, target, Rdes=None, zdes=None, seconds: float = 1.0) -> None:
        """Min-jerk translation with SLERP'd orientation, end-brake."""
        p0 = self.ee(); q0 = _quat(self.R()); z0 = self.R()[:, 2].copy()
        q1 = _quat(Rdes) if Rdes is not None else None
        target = np.asarray(target, float)
        n = max(2, int(seconds * FPS))
        for i in range(n):
            t = (i + 1) / n
            s = 10 * t**3 - 15 * t**4 + 6 * t**5
            if q1 is not None:
                self.ik_step(p0 + (target - p0) * s, Rdes=_mat(_slerp(q0, q1, s)))
            elif zdes is not None:
                zt = (1 - s) * z0 + s * np.asarray(zdes, float); zt /= np.linalg.norm(zt)
                self.ik_step(p0 + (target - p0) * s, zdes=zt)
            else:
                self.ik_step(p0 + (target - p0) * s)
            self.snap()
        self.brake()

    EE_STEP_MAX = 0.024        # per-frame EE displacement bound on joint-space transits
    Q_STEP_MAX = 0.055         # per-frame JOINT displacement bound: move_joints commits
                               # through _commit(rate=0.06), so a planned step above this
                               # would be silently clipped and the emitted motion would
                               # lag the path it was rehearsed from
    JP_BISECT = 14             # bisection depth for the phase advance

    def joint_path(self, q1, seconds: float, speed: float = 1.0) -> list[np.ndarray]:
        """Shared configuration solver on the direct native joint path."""
        q0 = _snapshot(self)
        q1 = np.asarray(q1, dtype=float)
        return self._profile(lambda parameter: q0 + (q1 - q0) * parameter,
                             seconds, speed)

    VIA_BLEND = 0.30           # max corner-blend half-length (rad, joint-space 2-norm) at a via point
    VIA_BLEND_FRAC = 0.45      # ... and never more than this fraction of either adjacent segment

    def via_curve(self, q0, via, q1) -> Callable[[float], np.ndarray]:
        """C1 joint-space curve q0 -> via... -> q1: the polyline through the
        rehearsed configurations with every interior corner replaced by a
        quadratic Bezier (tangent-continuous), arc-length parameterised on
        [0, 1].  The end points are exact; a via point is passed within its
        blend (the arm does not STOP there -- that is the point).  Kinematics
        only; the caller samples it with the same bounds as joint_path."""
        pts = [np.asarray(q0, float)] + [np.asarray(v, float) for v in via] + [np.asarray(q1, float)]
        # drop repeated points (a zero-length segment has no direction)
        clean = [pts[0]]
        for p in pts[1:]:
            if float(np.linalg.norm(p - clean[-1])) > 1e-9:
                clean.append(p)
        pts = clean
        if len(pts) == 1:
            return lambda s: pts[0].copy()
        seg_len = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
        cut = [0.0] * len(pts)
        for i in range(1, len(pts) - 1):
            cut[i] = min(self.VIA_BLEND, self.VIA_BLEND_FRAC * seg_len[i - 1], self.VIA_BLEND_FRAC * seg_len[i])
        dense: list[np.ndarray] = []

        def line(a, b, n=64):
            for k in range(n):
                dense.append(a + (b - a) * (k / n))

        start = pts[0]
        for i in range(1, len(pts)):
            p = pts[i]
            if i == len(pts) - 1:
                line(start, p)
                dense.append(p.copy())
                break
            a_dir = (p - pts[i - 1]) / seg_len[i - 1]
            b_dir = (pts[i + 1] - p) / seg_len[i]
            c0 = p - cut[i] * a_dir
            c1 = p + cut[i] * b_dir
            line(start, c0)
            for k in range(48):
                t = k / 48
                dense.append((1 - t) ** 2 * c0 + 2 * (1 - t) * t * p + t * t * c1)
            start = c1
        D = np.asarray(dense)
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]
        s /= s[-1]

        def curve(u: float) -> np.ndarray:
            u = min(1.0, max(0.0, float(u)))
            k = int(np.searchsorted(s, u, side="right")) - 1
            k = min(max(k, 0), len(s) - 2)
            w = (u - s[k]) / max(s[k + 1] - s[k], 1e-12)
            return D[k] + (D[k + 1] - D[k]) * w

        return curve

    # Native limits passed to the shared configuration trajectory solver.
    VIA_EE_STEP = 0.023        # m per 20 Hz sample; the adapter also caps speed at 0.45 m/s
    VIA_Q_STEP = 0.052         # rad per sample, below the native commit clamp

    def joint_path_via(self, via, q1, seconds: float, speed: float = 1.0) -> list[np.ndarray]:
        """Blend native geometric vias and solve their shared TOPP-RA timing."""
        if not via:
            return self.joint_path(q1, seconds, speed)
        q0 = np.array([self.d.qpos[a] for a in self.qadr])
        curve = self.via_curve(q0, via, q1)
        return self._profile(curve, seconds, speed)

    def _profile(self, curve: Callable[[float], np.ndarray], seconds: float, speed: float = 1.0,
                 rot_step: float | None = None) -> list[np.ndarray]:
        """Time native joint keys with the shared C2/TOPP-RA solver.

        ``seconds`` remains a caller-compatible hint; solved motion no longer
        receives the legacy fixed duration floor. This changes planning only,
        not the kinematic public controller or geometric tool model.
        """
        from .motion import configuration_samples
        scratch = _mujoco().MjData(self.m)
        scratch.qpos[:] = self.d.qpos
        scratch.mocap_pos[:] = self.d.mocap_pos
        scratch.mocap_quat[:] = self.d.mocap_quat
        samples, diagnostics = configuration_samples(
            curve, limits=np.asarray([self.m.jnt_range[joint] for joint in self.jids]),
            pose=lambda configuration: self._fk_pose(scratch, configuration),
            rotation_angle=_rot_angle, residual_offsets=self.residual_offsets,
            dt=1.0 / FPS, joint_step=self.VIA_Q_STEP, acceleration_step=self.ACCEL,
            tool_step=min(self.VIA_EE_STEP, 0.45 / FPS), rotation_step=rot_step,
            residual_step=self.RESID_STEP, speed=speed,
        )
        diagnostics.update(geometry=("native_geodesic_joint_curve" if rot_step is not None
                                     else "native_joint_curve"),
                           requested_duration_hint_s=float(seconds))
        self._shared_trajectory_diagnostics = copy.deepcopy(diagnostics)
        if not getattr(self, "_sandbox", False):
            self._motion_plan_diagnostics.append({**copy.deepcopy(diagnostics),
                "phase": getattr(self, "_segment", None), "cache_hit": False})
        return samples

    # ---- geodesic tool orientation along a transit ----
    # Owner review of data_v4: a joint-space transit swings the tool about
    # its axis (measured: easy 10000 m0 empty return 306 deg of integrated
    # rotation for a 125 deg start->goal change).  The transit path keeps
    # its EE POSITIONS (the collision-audited shape through the rehearsed
    # configurations) but each configuration is re-solved so the tool
    # orientation is slerp(R_start, R_goal, lam) with lam non-decreasing:
    # the orientation goes monotonically along the geodesic, and its timing
    # follows the original path's own progress toward the goal orientation
    # (the lift keeps the grab orientation, the hover already has the pick
    # orientation).  The 7th DoF (null space) is pulled toward the original
    # configuration, so the arm stays in the rehearsed branch.  The re-timed
    # curve goes through the same time law (_profile).
    ORIENT_PROJECT = True      # VIF_PAPER_GEODESIC=0 (unprojected samplers) removed 2026-10-05
    OP_SAMPLES = 240           # dense samples of the projected curve
    OP_ITERS = 60              # DLS iterations per sample
    OP_NULL_STEP = 0.03        # rad: null-space posture step per sample at most
    OP_BISECT = 5              # halvings of a sample step before a jump refuses the projection
    OP_LAM_SMOOTH = 0.20       # moving-average width of the orientation progress (fraction of the samples)
    OP_ROT_STEP = math.radians(2.0)   # planned tool rotation per frame cap on a projected transit (time law)
    # a dialect whose rotation command is a clamped per-frame change of a
    # residual over a position schedule (the paper arm env) sets this to a
    # fraction of that clamp and implements residual_offsets; the time law
    # then never asks for more residual change per frame than the dialect
    # can command (measured: crossing the schedule band at 23 mm/frame the
    # residual command saturated at the 0.20 rad clamp for 4 frames, the
    # dialect trailed the plan by up to 5.3 deg and caught up afterwards --
    # the ~14 deg excess floor of the first transit)
    RESID_STEP: float | None = None

    def residual_offsets(self, ees, Rs):
        """Per-sample rotation residuals the dialect commands (None: no
        such dialect, e.g. the plain demo renderer)."""
        return None
    OP_POS_TOL = 0.003         # m: accepted position residual per sample
    OP_ROT_TOL = math.radians(6.0)   # a joint-limited sample may trail the geodesic by this much
    OP_LIMIT_MARGIN = 0.25     # rad: the null-space motion pushes joints out of this band at their limits
    OP_JUMP = 0.12             # rad: max joint change between adjacent samples (branch-jump guard)

    def _fk_pose(self, scratch, q) -> tuple[np.ndarray, np.ndarray]:
        mujoco = _mujoco()
        for a, v in zip(self.qadr, q):
            scratch.qpos[a] = v
        mujoco.mj_kinematics(self.m, scratch)
        return scratch.site_xpos[self.sid].copy(), scratch.site_xmat[self.sid].reshape(3, 3).copy()

    def orient_project(self, curve: Callable[[float], np.ndarray]) -> Callable[[float], np.ndarray] | None:
        """``curve`` (joint space, u in [0, 1]) re-solved so its tool
        orientation follows the start->goal geodesic monotonically, with the
        same EE positions.  None when a sample cannot be solved within
        OP_POS_TOL / OP_ROT_TOL, jumps branch, or ends too far from q1 in
        the null space (the caller keeps the original curve)."""
        mujoco = _mujoco()
        scratch = mujoco.MjData(self.m)
        scratch.qpos[:] = self.d.qpos
        scratch.mocap_pos[:] = self.d.mocap_pos
        scratch.mocap_quat[:] = self.d.mocap_quat
        K = self.OP_SAMPLES
        us = np.linspace(0.0, 1.0, K + 1)
        Q = np.array([curve(u) for u in us])
        P, Rs = zip(*[self._fk_pose(scratch, q) for q in Q])
        R0, R1 = Rs[0], Rs[-1]
        q0q, q1q = _quat(R0), _quat(R1)
        # orientation progress of the original path, made monotone
        lam = np.zeros(K + 1)
        for k in range(1, K + 1):
            a0 = _rot_angle(R0, Rs[k]); a1 = _rot_angle(Rs[k], R1)
            raw = a0 / (a0 + a1) if a0 + a1 > 1e-9 else lam[k - 1]
            lam[k] = max(lam[k - 1], min(1.0, raw))
        lam[-1] = 1.0
        # smooth the progress (a moving average of a non-decreasing sequence
        # stays non-decreasing): where the joint curve turned the tool
        # quickly, the running max jumps, and the raw-OSC dialect (weakly
        # weighted orientation in its IK) lags such a jump by up to 5 deg and
        # catches up afterwards -- measured as the residual excess
        W = max(3, int(self.OP_LAM_SMOOTH * K)) | 1
        pad = np.r_[np.zeros(W // 2), lam, np.ones(W // 2)]
        lam = np.convolve(pad, np.ones(W) / W, mode="valid")
        lam[0], lam[-1] = 0.0, 1.0
        lo = np.array([self.m.jnt_range[j][0] for j in self.jids])
        hi = np.array([self.m.jnt_range[j][1] for j in self.jids])
        out = [Q[0].copy()]
        jacp = np.zeros((3, self.m.nv)); jacr = np.zeros((3, self.m.nv))

        def jac(q):
            self._fk_pose(scratch, q)
            mujoco.mj_comPos(self.m, scratch)
            mujoco.mj_jacSite(self.m, scratch, jacp, jacr, self.sid)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            return J, J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.eye(6))

        def solve(q, Pk, Rt):
            """DLS on the 6-mission type only (no null-space term), to a tight
            tolerance; returns (q, converged).  TIGHT, not merely within
            tolerance: the samples are a curve the time law differentiates
            twice and a loose stop leaves ripple it reads as curvature
            (measured: a 0.3 x tolerance stop doubled the transit frames)."""
            for _ in range(self.OP_ITERS):
                p, Rm = self._fk_pose(scratch, q)
                ep = Pk - p
                er = _rot_log(Rt @ Rm.T)
                if float(np.linalg.norm(ep)) < 2e-5 and float(np.linalg.norm(er)) < 2e-4:
                    return q, True
                _J, Jpinv = jac(q)
                q = np.clip(q + np.clip(Jpinv @ np.r_[ep, er], -0.1, 0.1), lo, hi)
            return q, False

        def null_step(q, Qk):
            """ONE bounded null-space posture step: follow the original
            configuration and leave the joint-limit band (a pinned wrist
            cannot turn the tool along the geodesic; measured joint 7 at
            2.90 rad).  Applied per DLS iteration instead, the posture terms
            piled up into single-sample jumps (measured 0.16 rad)."""
            J, Jpinv = jac(q)
            near_lo = np.clip(self.OP_LIMIT_MARGIN - (q - lo), 0.0, None)
            near_hi = np.clip(self.OP_LIMIT_MARGIN - (hi - q), 0.0, None)
            dn = (np.eye(7) - Jpinv @ J) @ (0.3 * (Qk - q) + 0.5 * (near_lo - near_hi))
            return np.clip(q + np.clip(dn, -self.OP_NULL_STEP, self.OP_NULL_STEP), lo, hi)

        # adaptive sampling: a sample whose solution jumps more than OP_JUMP
        # from the previous one is re-approached through midpoints (measured:
        # 0.13-0.24 rad jumps at the first sample of transits starting at a
        # joint limit); a jump that survives OP_BISECT halvings is a branch
        # change and refuses the projection
        u_prev, q_prev, Q_prev = 0.0, Q[0].copy(), Q[0].copy()
        pending = list(us[1:])
        du_min = 1.0 / (K * 2 ** self.OP_BISECT)
        while pending:
            u = float(pending[0])
            Qu = np.asarray(curve(u), float)
            Pu, _Ru = self._fk_pose(scratch, Qu)
            Rt = _mat(_slerp(q0q, q1q, float(np.interp(u, us, lam))))
            q, ok = solve(np.clip(q_prev + (Qu - Q_prev), lo, hi), Pu, Rt)
            q, ok = solve(null_step(q, Qu), Pu, Rt)
            if not ok:
                p, Rm = self._fk_pose(scratch, q)
                if float(np.linalg.norm(Pu - p)) > self.OP_POS_TOL or _rot_angle(Rm, Rt) > self.OP_ROT_TOL:
                    self._op_fail = ("solve", round(u, 4), round(float(np.linalg.norm(Pu - p)) * 1000, 2),
                                     round(math.degrees(_rot_angle(Rm, Rt)), 2), [round(float(v), 2) for v in q])
                    return None
            if float(np.abs(q - q_prev).max()) > self.OP_JUMP:
                if u - u_prev > du_min:
                    pending.insert(0, 0.5 * (u_prev + u))
                    continue
                self._op_fail = ("jump", round(u, 4), round(float(np.abs(q - q_prev).max()), 3))
                return None
            out.append(q.copy())
            u_prev, q_prev, Q_prev = u, q, Qu
            pending.pop(0)
        Q = np.asarray([Q[0]] + [Q[-1]])      # only the ends are used below
        # the projected path reaches q1's POSE; its configuration may differ
        # in the null space (pushed off the joint limits).  End THERE: a
        # joint-space fade back to q1 does not hold the pose in between
        # (measured: up to ~14 deg of excess rotation inside a projected
        # transit).  Only a limit-pinned end is refused.
        def margin(q):
            return float(min((q - lo).min(), (hi - q).min()))

        # a pinned end is refused only when the rehearsed q1 is not pinned
        # the same way (measured: pick ends whose q_low has joint 7 at its
        # limit were refused although the original transit ends there too)
        if margin(out[-1]) < 0.02 and margin(out[-1]) < margin(Q[-1]) - 1e-3:
            self._op_fail = ("end", 1.0, round(float(np.linalg.norm(out[-1] - Q[-1])), 3))
            return None
        if float(np.linalg.norm(out[-1] - Q[-1])) > 1e-3:
            self._op_branch_ends = getattr(self, "_op_branch_ends", 0) + 1
        D = np.asarray(out)
        # light smoothing (ends fixed): a joint-limited stretch still solves
        # to a slightly different residual per sample
        for _ in range(3):
            D[1:-1] = 0.25 * D[:-2] + 0.5 * D[1:-1] + 0.25 * D[2:]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]
        if s[-1] < 1e-9:
            return None
        s /= s[-1]

        def projected(u: float) -> np.ndarray:
            u = min(1.0, max(0.0, float(u)))
            k = int(np.searchsorted(s, u, side="right")) - 1
            k = min(max(k, 0), len(s) - 2)
            w = (u - s[k]) / max(s[k + 1] - s[k], 1e-12)
            return D[k] + (D[k + 1] - D[k]) * w

        return projected

    def transit_path(self, q1, seconds: float, via=(), speed: float = 1.0) -> list[np.ndarray]:
        """The frames of a joint-space transit (move_joints): the via /
        straight joint curve, orientation-projected (ORIENT_PROJECT) and
        timed by the shared configuration solver; unprojected geometry uses
        that same solver rather than a legacy timing fallback."""
        via = list(via)
        # the chosen plan's sandboxed run and the real run start each transit
        # from the SAME state (the sandbox restores qpos bit for bit), so the
        # real run reuses the path instead of re-projecting it (pure caching:
        # the key is everything the path depends on)
        key = (np.array([self.d.qpos[a] for a in self.qadr]).tobytes(), np.asarray(q1, float).tobytes(),
               b"".join(np.asarray(v, float).tobytes() for v in via), float(seconds), float(speed),
               bool(self.ORIENT_PROJECT), self.RESID_STEP, getattr(self, "_R_ref", np.eye(3)).tobytes())
        cache = getattr(self, "_tp_cache", None)
        if cache is None:
            cache = self._tp_cache = {}
        hit = cache.get(key)
        if hit is not None:
            path, diagnostics = hit
            self._shared_trajectory_diagnostics = copy.deepcopy(diagnostics)
            if not getattr(self, "_sandbox", False):
                self._motion_plan_diagnostics.append({**copy.deepcopy(diagnostics),
                    "phase": getattr(self, "_segment", None), "cache_hit": True})
            return [q.copy() for q in path]
        path = self._transit_path(q1, seconds, via, speed)
        if len(cache) > 64:
            cache.pop(next(iter(cache)))
        cache[key] = ([q.copy() for q in path], copy.deepcopy(self._shared_trajectory_diagnostics))
        return path

    def _transit_path(self, q1, seconds: float, via: list, speed: float) -> list[np.ndarray]:
        if self.ORIENT_PROJECT:
            q0 = np.array([self.d.qpos[a] for a in self.qadr])
            curve = self.via_curve(q0, via, q1)
            proj = self.orient_project(curve)
            self._orient_projected = getattr(self, "_orient_projected", 0) + int(proj is not None)
            self._orient_kept = getattr(self, "_orient_kept", 0) + int(proj is None)
            if proj is None:
                fails = getattr(self, "_op_fails", None)
                if fails is None:
                    fails = self._op_fails = []
                fails.append((bool(getattr(self, "_sandbox", False)), getattr(self, "_segment", None), getattr(self, "_op_fail", None)))
            if proj is not None:
                return self._profile(proj, seconds, speed, rot_step=self.OP_ROT_STEP)
        return self.joint_path_via(via, q1, seconds, speed) if via else self.joint_path(q1, seconds, speed)

    def move_joints(self, q1, seconds: float, via=(), on_frame: Callable[[int, int], None] | None = None,
                    speed: float = 1.0) -> None:
        """Joint-space transit to a rehearsed configuration (same
        rate/accel/limit clamps).  Used for the tray -> pane carry: a
        Cartesian path with a turning wrist lets the DLS solver wind joint 1
        the long way into its limit; the joint path cannot change branch.

        ``via``: rehearsed configurations passed THROUGH without a stop
        (joint_path_via).  ``on_frame(i, n)`` runs before each frame's
        snap (the carry attachment blend rides the transit this way)."""
        path = self.transit_path(q1, seconds, via, speed)
        n = len(path)
        for i, q in enumerate(path):
            qs = np.array([self.d.qpos[a] for a in self.qadr])
            self._commit(qs, q, rate=0.06)
            if on_frame is not None:
                on_frame(i, n)
            # the frame intent is the PATH point's pose, not the pose this
            # commit reached from the achieved configuration (see path_ref)
            self._ref = self.path_ref(q) if self.PATH_REF else None
            self.snap()
        self.brake()

    PATH_REF = True            # VIF_PAPER_PATHREF=0 removed 2026-10-05

    def path_ref(self, q) -> tuple[np.ndarray, np.ndarray, None]:
        mujoco = _mujoco()
        scratch = getattr(self, "_fk_scratch", None)
        if scratch is None:
            scratch = self._fk_scratch = mujoco.MjData(self.m)
        scratch.qpos[:] = self.d.qpos
        for a, v in zip(self.qadr, q):
            scratch.qpos[a] = v
        mujoco.mj_kinematics(self.m, scratch)
        return (scratch.site_xpos[self.sid].copy(), scratch.site_xmat[self.sid].reshape(3, 3).copy(), None)

    def settle(self, target, Rdes=None, zdes=None, seconds: float = 0.4, ns_gain: float = 0.20) -> None:
        for _ in range(int(seconds * FPS)):
            self.ik_step(target, Rdes=Rdes, zdes=zdes, ns_gain=ns_gain)
            self.snap()
        self.brake()

    def hold(self, seconds: float) -> None:
        for _ in range(int(seconds * FPS)):
            self._ref = None
            self.snap()

    def glide(self, name: str, pos1, quat1, seconds: float = 0.35) -> None:
        """Animated seat slide of a released object to its exact pose."""
        pos0, quat0 = self.get_mocap(name)
        n = max(2, int(seconds * FPS))
        for i in range(n):
            t = (i + 1) / n
            s = t * t * (3 - 2 * t)
            self.set_mocap(name, pos=pos0 + (np.asarray(pos1) - pos0) * s, quat=_slerp(quat0, quat1, s))
            self._ref = None
            self.snap()

    def suction(self, on: bool) -> None:
        self.suction_on = on
        self.suction_events.append((len(self.frames), on))

    def render_now(self) -> np.ndarray:
        """One frame of the current state (a temporary renderer when headless)."""
        mujoco = _mujoco()
        mujoco.mj_forward(self.m, self.d)
        renderer = self.renderer or mujoco.Renderer(self.m, FRAME_H, FRAME_W)
        try:
            renderer.update_scene(self.d, camera="maincam", scene_option=self.scene_option)
            return renderer.render().copy()
        finally:
            if renderer is not self.renderer:
                renderer.close()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


# ---- motion vocabulary ------------------------------------------------------
import os as _os
DEBUG = bool(_os.environ.get("VIF_PAPER_CUT_DEBUG"))


def _dbg(msg: str) -> None:
    if DEBUG:
        print(msg, flush=True)


def _secs(rig: _Rig, target, v: float = 0.25, floor: float = 0.45) -> float:
    dist = float(np.linalg.norm(np.asarray(target, float) - rig.ee()))
    return max(floor, dist / v)


P_STEP_CAP = 0.010     # m: per-frame command cap of a proportional-loop frame under OSC drive / emulation


def _p_step(rig: _Rig, target, **kw) -> None:
    """One frame of a proportional loop (landing, converge, pre-point
    settle).  Its reference is the loop's FIXED target, so under OSC drive
    the raw command would jump to it (clamped at 30 mm) and a dialect that
    cannot move that fast stalls.  The command is capped at P_STEP_CAP instead (a
    reference governor: the setpoint walks to the target)."""
    rig._p_loop = True
    try:
        rig.ik_step(target, **kw)
        rig.snap()
    finally:
        rig._p_loop = False


def _approach(rig: _Rig, target: np.ndarray, Rdes, seconds: float, tol: float,
              zdes=None, ns_gain: float = 0.20) -> None:
    """Proportional landing: full-error ik_step every frame.  With `zdes`
    (instead of Rdes) only the tool axis is constrained: the wrist yaw is
    left where the Rdes descent put it, so position converges tightly."""
    target = np.asarray(target, float)
    for _ in range(int(seconds * FPS)):
        _p_step(rig, target, Rdes=Rdes, zdes=zdes, ns_gain=ns_gain)
        if float(np.linalg.norm(rig.ee() - target)) < 0.5 * tol:
            break
    rig.brake()


def _converge(rig: _Rig, target: np.ndarray, Rdes, tol: float, label: str, retry_off,
              zdes=None, ns_gain: float = 0.20) -> float:
    _approach(rig, target, Rdes, 1.5, tol, zdes=zdes, ns_gain=ns_gain)
    for _attempt in range(2):
        gap = float(np.linalg.norm(rig.ee() - target))
        if gap < tol:
            return gap
        rig.move(target + np.asarray(retry_off, float), Rdes=Rdes if Rdes is not None else rig.R(), seconds=0.55)
        _approach(rig, target, Rdes, 2.2, tol, zdes=zdes, ns_gain=ns_gain)
    gap = float(np.linalg.norm(rig.ee() - target))
    if gap >= tol:
        raise RuntimeError(f"paper_cut v2 render: {label} did not converge ({gap * 1000:.1f} mm)")
    return gap


def _r_pick(yaw: float) -> np.ndarray:
    return _rz(yaw) @ R_PICK0


def _warmup(rig: _Rig) -> None:
    for _ in range(int(3.0 * FPS)):
        rig.ik_step(PARK, zdes=ZDN)
        rig._track_step()
    rig.max_accel = 0.0
    rig._dq_prev = np.zeros(7)
    rig._q_frame = _snapshot(rig)
    rig._sp = None


def reset_kit(
    rig: _Rig,
    kit_order: list[str],
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Lay the episode's cutouts flat on the tray: kit_order[c] sits in
    cell c. The scene xml always carries all four motif bodies; the ones
    an easy episode does not use stay parked below the floor at z = -1,
    where the per-frame audit already skips them.

    ``scale``/``translate`` are the episode's rigid-kit jitter and MUST
    match the ones the rig's xml was built with."""
    if len(set(kit_order)) != len(kit_order) or not set(kit_order) <= set(MOTIF_IDS):
        raise ValueError(f"kit_order must be distinct ids drawn from {MOTIF_IDS}")
    top = len(kit_order) - 1
    for cell, name in enumerate(kit_order):
        # the cutout picked first (cell 0) lies on top
        rig.set_mocap(name, pos=tray_world(cell, layer=top - cell, scale=scale, translate=translate),
                      quat=_quat(_rz(TRAY_YAW[cell])))
    for name in MOTIF_IDS:
        if name not in kit_order:
            rig.set_mocap(name, pos=np.array([0.0, 0.0, -1.0]), quat=_quat(np.eye(3)))
    _mujoco().mj_forward(rig.m, rig.d)


PICK_PHIS = (math.pi / 2, math.pi, 0.0, -math.pi / 2)   # preference order from the first sweeps (pi/2 wins most)
CUP_TILTS = (0.0, -0.12, 0.12, -0.20)      # cup flex (rad, pitch about world x); 0 preferred


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _snapshot(rig: _Rig) -> np.ndarray:
    return np.array([rig.d.qpos[a] for a in rig.qadr])


def _restore(rig: _Rig, q: np.ndarray) -> None:
    for a, v in zip(rig.qadr, q):
        rig.d.qpos[a] = v
    _mujoco().mj_forward(rig.m, rig.d)


def press_frames(xy, phi: float, tilt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R_tool, press_ee, pre) for sticking a cutout at pane-relative `xy`
    when it was grabbed with tool yaw offset `phi` and the cup is allowed a
    pitch flex `tilt`.  The cup face centre meets the cutout's centre; the
    cutout itself is always exactly upright and flat on the pane."""
    target = pane_world(xy)
    rel_R = R_PICK0 @ _rz(-phi)                      # tool^T cut at attach (nominal)
    R_tool = _rx(tilt) @ R_UPRIGHT @ rel_R.T
    press_ee = target + np.array([0.0, -(CUT_T + CUP_GAP), 0.0])
    pre = press_ee + np.array([0.0, -PRE_STANDOFF, 0.0])
    return R_tool, press_ee, pre


def _save_anchors(rig: _Rig) -> tuple:
    return (getattr(rig, "_dq_prev", None), getattr(rig, "_q_last", None), rig.max_accel)


def _load_anchors(rig: _Rig, saved: tuple) -> None:
    dq_prev, q_last, max_accel = saved
    if dq_prev is not None:
        rig._dq_prev = dq_prev
    elif hasattr(rig, "_dq_prev"):
        del rig._dq_prev
    if q_last is not None:
        rig._q_last = q_last
    elif hasattr(rig, "_q_last"):
        del rig._q_last
    rig.max_accel = max_accel


def _rehearse_pose(rig: _Rig, waypoints: list[tuple[np.ndarray, np.ndarray]], q_seed: np.ndarray,
                   axis_only: bool = False) -> tuple[float, list[np.ndarray]]:
    """From q_seed, drive the tool through (target, Rdes) waypoints with a
    moving reference (60 min-jerk steps) plus 60 static steps each, no
    frames.  Returns (final residual, joint configuration at each waypoint)."""
    q_seed = _seed_value(q_seed)   # tolerate a `_seeds` thunk from any caller
    _restore(rig, q_seed)
    # the rehearsal must advance the rate/accel anchors like real frames do
    # (ik_step clamps each step to +-ACCEL around _dq_prev; frozen anchors
    # make the rehearsal crawl at 0.012 rad/step and report 300+ mm)
    rig._dq_prev = np.zeros(7)
    rig._q_last = _snapshot(rig)
    qs = []
    residuals: list[float] = []
    for target, Rdes in waypoints:
        kw = {"zdes": Rdes} if axis_only else {"Rdes": Rdes}
        p0 = rig.ee().copy()
        for i in range(60):
            t = (i + 1) / 60
            sm = 10 * t**3 - 15 * t**4 + 6 * t**5
            rig.ik_step(p0 + (target - p0) * sm, **kw)
            rig._track_step()
        for _ in range(60):
            rig.ik_step(target, **kw)
            rig._track_step()
        qs.append(_snapshot(rig))
        residuals.append(float(np.linalg.norm(rig.ee() - target)))
    # EVERY waypoint must be reached: a rehearsal that misses the pre-point
    # by 700 mm (joints at their limits) and then claws its way to the press
    # point still reported 6 mm and seeded the real transit with garbage
    return max(residuals), qs


def _seed_value(entry) -> np.ndarray:
    """Resolve one entry of `_seeds` (the park seed is a thunk)."""
    return entry() if callable(entry) else entry


def _seeds(rig: _Rig, q0: np.ndarray):
    """IK start configurations for the rehearsals, in preference order.

    The park seed costs 120 ik_step calls and the sweep usually settles on
    an earlier seed, so it is returned as a THUNK and paid for only when
    the sweep actually reaches it.  It is NOT hoisted out of the episode:
    ik_step commits through _commit, which clamps against rig._dq_prev, and
    _restore resets qpos but not that anchor -- so q_park genuinely depends
    on the motion that preceded the call (measured over a hard episode: 8
    calls, only 2 bit-identical, spread 1.28e-01 rad).  The thunk therefore
    snapshots the rig state it was BORN in and computes from that, then
    puts the rig back, which makes deferring it bit-identical to computing
    it eagerly."""
    entry_qpos = np.array(rig.d.qpos, copy=True)
    entry_dq = getattr(rig, "_dq_prev", None)
    entry_ql = getattr(rig, "_q_last", None)
    cached: list[np.ndarray] = []

    def _anchors(dq, ql) -> None:
        if dq is None:
            rig.__dict__.pop("_dq_prev", None)
        else:
            rig._dq_prev = np.array(dq, copy=True)
        if ql is None:
            rig.__dict__.pop("_q_last", None)
        else:
            rig._q_last = np.array(ql, copy=True)

    def park() -> np.ndarray:
        if cached:
            return cached[0]
        here_qpos = np.array(rig.d.qpos, copy=True)
        here_dq = getattr(rig, "_dq_prev", None)
        here_ql = getattr(rig, "_q_last", None)
        rig.d.qpos[:] = entry_qpos
        _anchors(entry_dq, entry_ql)
        _restore(rig, _Rig.NEUTRAL)
        for _ in range(120):
            rig.ik_step(PARK, zdes=ZDN)
        q_park = _snapshot(rig)
        rig.d.qpos[:] = here_qpos
        _anchors(here_dq, here_ql)
        _mujoco().mj_forward(rig.m, rig.d)
        cached.append(q_park)
        return q_park

    return [("cur", q0), ("park", park), ("neutral", _Rig.NEUTRAL.copy())]


PIN_MARGIN = 0.01   # rad: a rehearsed configuration this close to a joint limit is "pinned"


def _pinned(rig: _Rig, qs) -> bool:
    """True when any rehearsed configuration sits on a joint limit.  Such a
    rehearsal can report a small residual (the limit-braked solver stops
    near the target) and still be a dead end for the real motion: measured
    (oracle smoothing, paper_cut_easy seed 12025 task 2) a 'cur'-seed plan
    with 6.3 mm residual had joint 6 at its 3.75 rad limit at the press
    pose; the settle rang 6 -> 17 mm and the press missed PRESS_TOL at
    15.9 mm, where the next seed reaches every waypoint off the limits."""
    for q in qs:
        for k, a in enumerate(q):
            lo, hi = rig.m.jnt_range[rig.jids[k]]
            if a - lo < PIN_MARGIN or hi - a < PIN_MARGIN:
                return True
    return False


def phi_order(rig: _Rig, name: str, xy, tilt: float) -> list[float]:
    """The grab yaw offsets in the order the plan search tries them.  Lane
    F (owner review 2026-09-26: the pick yaw is free, the only hard
    orientation constraint is the motif upright/flat at the press): least
    total tool rotation first -- geodesic angle from the current tool
    orientation to the pick orientation plus pick -> press -- with the
    previous fixed preference (PICK_PHIS) as the tie-break."""
    _pos, quat = rig.get_mocap(name)
    yaw0 = 2 * math.atan2(quat[3], quat[0])
    R_now = rig.R()

    def cost(i_phi):
        i, phi = i_phi
        Rp = _r_pick(yaw0 + phi)
        R_tool, _p, _pre = press_frames(xy, phi, tilt)
        return (round(math.degrees(_rot_angle(R_now, Rp) + _rot_angle(Rp, R_tool)), 1), i)

    return [phi for _i, phi in sorted(enumerate(PICK_PHIS), key=cost)]


def plan_pick_phi(rig: _Rig, name: str, xy) -> dict[str, Any]:
    """The suction cup is symmetric, so the tool may grab the cutout at any
    yaw offset phi about its axis; phi fixes the wrist yaw needed to hold
    the cutout UPRIGHT on the pane, and the Panda's last joint cannot reach
    every yaw.  A perpendicular cup also cannot reach every pane point, so
    a bounded cup flex (CUP_TILTS) is the second search axis, and the IK
    start configuration the third (cur / park / neutral: a static solve
    from an awkward previous pose can park in a wound-up branch).  Rehearse
    the press (moving-reference pre-point -> press, no frames) in
    preference order; keep the first that converges, else the best.  The
    rehearsed configurations seed the real motion (joint-space transit),
    because a Cartesian carry with a turning wrist lets the DLS solver wind
    joint 1 the long way round into its limit (measured: q1 = q7 = -2.89 at
    the pre-point, 327 mm off)."""
    q0 = _snapshot(rig)
    saved = _save_anchors(rig)
    best: dict[str, Any] = {"phi": 0.0, "tilt": 0.0, "residual": float("inf"), "q_safe": q0, "q_pre": q0, "q_press": q0, "seed": None}
    orders = {t: phi_order(rig, name, xy, t) for t in CUP_TILTS}   # before any rehearsal moves the rig
    seeds = _seeds(rig, q0)
    done = False
    for tilt in CUP_TILTS:
        for phi in orders[tilt]:
            R_tool, press_ee, pre = press_frames(xy, phi, tilt)
            safe = press_ee + np.array([0.0, -SAFE_STANDOFF, 0.0])
            for seed_name, seed_entry in seeds:
                q_seed = _seed_value(seed_entry)
                res, (q_safe, q_pre, q_press) = _rehearse_pose(
                    rig, [(safe, R_tool), (pre, R_tool), (press_ee, R_tool)], q_seed)
                pinned = _pinned(rig, (q_safe, q_pre, q_press))
                _dbg(f"  rehearsal {name} tilt={tilt:+.2f} phi={phi:+.2f} seed={seed_name}: worst waypoint {res * 1000:.1f} mm"
                     + (" (joint-limit pinned)" if pinned else ""))
                if (pinned, res) < (best.get("pinned", True), best["residual"]):
                    best = {"phi": phi, "tilt": tilt, "residual": res, "q_safe": q_safe, "q_pre": q_pre,
                            "q_press": q_press, "seed": seed_name, "pinned": pinned}
                if res < 0.6 * PRESS_TOL and not pinned:
                    done = True
                    break
            if done:
                break
        if done:
            break
    _restore(rig, q0)
    _load_anchors(rig, saved)
    return best


def plan_hover(rig: _Rig, hover: np.ndarray, Rp: np.ndarray) -> tuple[float, np.ndarray]:
    """Rehearse the pick hover pose (same seed fallback); returns
    (residual, configuration) for a joint-space transit."""
    q0 = _snapshot(rig)
    saved = _save_anchors(rig)
    best = (float("inf"), q0)
    for seed_name, seed_entry in _seeds(rig, q0):
        q_seed = _seed_value(seed_entry)
        res, (q_h,) = _rehearse_pose(rig, [(hover, Rp)], q_seed)
        _dbg(f"  hover rehearsal seed={seed_name}: {res * 1000:.1f} mm")
        if res < best[0]:
            best = (res, q_h)
        if res < 0.004:
            break
    _restore(rig, q0)
    _load_anchors(rig, saved)
    return best


def plan_pick_approach(rig: _Rig, hover: np.ndarray, low: np.ndarray, Rp: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Rehearse the pick approach hover -> 12 mm above the cutout (same seed
    fallback as plan_hover); returns (worst waypoint residual, q_hover,
    q_low) for ONE joint-space transit through q_hover."""
    q0 = _snapshot(rig)
    saved = _save_anchors(rig)
    best = (float("inf"), q0, q0)
    for seed_name, seed_entry in _seeds(rig, q0):
        q_seed = _seed_value(seed_entry)
        res, (q_h, q_l) = _rehearse_pose(rig, [(hover, Rp), (low, Rp)], q_seed)
        _dbg(f"  pick-approach rehearsal seed={seed_name}: {res * 1000:.1f} mm")
        if res < best[0]:
            best = (res, q_h, q_l)
        if res < 0.004:
            break
    _restore(rig, q0)
    _load_anchors(rig, saved)
    return best


def _rehearse_from(rig: _Rig, q_seed, waypoints: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, list[np.ndarray]]:
    """A frameless rehearsal from ``q_seed`` (None = the current
    configuration) that leaves the rig (qpos and rate/accel anchors)
    exactly as it found it."""
    q0 = _snapshot(rig)
    saved = _save_anchors(rig)
    try:
        return _rehearse_pose(rig, waypoints, q0 if q_seed is None else q_seed)
    finally:
        _restore(rig, q0)
        _load_anchors(rig, saved)


def _rehearse_from_here(rig: _Rig, waypoints: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, list[np.ndarray]]:
    return _rehearse_from(rig, None, waypoints)




LAND_AIR = 0.001           # m: the landing continues while the cup is more than this above the paper
SANDBOX = True             # validate plans by sandboxed dialect execution (plan_piece)
SEAT_GLIDE = 0.20          # s of the continuous-adhesion seat animation (was 0.35)
BLEND_FROM = 0.55          # the carry attachment blend runs over the last 45% of the transit frames
PRE_SETTLE_TOL = 0.0025     # under the 3 mm corridor half-width: the clamp cannot jump the cutout


def _with_extra_via(q0, via: list, extra, q1) -> list:
    """Insert re-plan via configurations into a transit's via list where they add the
    least joint-space path length; the original vias keep their order."""
    via = [np.asarray(v, float) for v in via]
    for e in extra:
        e = np.asarray(e, float)
        best = None
        for k in range(len(via) + 1):
            cand = via[:k] + [e] + via[k:]
            pts = [np.asarray(q0, float)] + cand + [np.asarray(q1, float)]
            L = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
            if best is None or L < best[0]:
                best = (L, cand)
        via = best[1]
    return via


LAND_DESCENT_S = 0.4       # s of the timed pick descent before the P landing (0 = the previous P-only landing)


def _axis_to(Rm: np.ndarray, z) -> np.ndarray:
    """Rm turned by the minimal rotation that takes its z axis onto z."""
    a = np.asarray(Rm, float)[:, 2]
    b = np.asarray(z, float) / np.linalg.norm(z)
    ax = np.cross(a, b)
    n = float(np.linalg.norm(ax))
    th = math.atan2(n, float(np.dot(a, b)))
    if n < 1e-12:
        return np.array(Rm, float)
    q = np.r_[math.cos(th / 2), ax / n * math.sin(th / 2)]
    return _mat(q) @ np.asarray(Rm, float)


@dataclass(frozen=True)
class OracleKeyPose:
    """World tool pose for the pending shared-solver furniture adapter.

    Stops belong to suction attach/release and final rest. Clearance keys
    are pass-through points. The current rig executes these through its
    kinematic planner; this is not a physics or shared-solver migration.
    """
    label: str
    position: np.ndarray
    rotation: np.ndarray
    stop: bool = False
    aux: float = 1.0
    approach: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "position": self.position.tolist(),
                "rotation": self.rotation.tolist(), "stop": self.stop,
                "aux": self.aux, "approach": self.approach}

    def as_solver_key(self):
        """Convert after a native actuated plant provides the solver API."""
        from vifbench.motion import KeyPose
        return KeyPose(position=self.position, rotation=self.rotation,
                       stop=self.stop, aux=self.aux, approach=self.approach)


def piece_key_poses(rig: _Rig, name: str, xy, plan: dict[str, Any]) -> list[OracleKeyPose]:
    """The complete pick/place skeleton, independent of interpolation."""
    pos, quat = rig.get_mocap(name)
    yaw = 2 * math.atan2(quat[3], quat[0]) + plan["phi"]
    pick_rotation = _r_pick(yaw)
    attach = pos + [0.0, 0.0, CUT_T + CUP_GAP]
    rotation, press, pre = press_frames(xy, plan["phi"], plan["tilt"])
    return [
        OracleKeyPose("pick_hover", attach + [0.0, 0.0, HOVER], pick_rotation, aux=-1.0),
        OracleKeyPose("attach", attach, pick_rotation, stop=True, approach="line"),
        OracleKeyPose("lift", attach + [0.0, 0.0, HOVER + 0.02], pick_rotation),
        OracleKeyPose("clearance", press + [0.0, -SAFE_STANDOFF, 0.0], rotation),
        OracleKeyPose("pre_press", pre, rotation),
        OracleKeyPose("release", press, rotation, stop=True, aux=-1.0, approach="line"),
        OracleKeyPose("retract", press + [0.0, -PRE_STANDOFF, 0.02], rotation, aux=-1.0),
    ]


def execute_pick(rig: _Rig, name: str, metrics: dict[str, Any], phi: float = 0.0,
                 plan: dict[str, Any] | None = None) -> None:
    """Transit to 12 mm above the cutout THROUGH the hover pose (one joint
    path, no stop at the hover), P-land, attach.  The tool x axis is aligned
    with the cutout's resting yaw plus `phi` (see plan_pick_phi) so the
    tool-frame attachment is R_PICK0 @ rz(-phi).

    oracle-smooth (2026-09-24): the hover used to be a full stop (transit
    ends at rest, a separate min-jerk descent starts from rest); measured,
    each such segment boundary is 3-6 frames under 1 mm/frame.  The hover
    is now a via point of the transit: the last leg (hover -> 12 mm, 88 mm
    straight down in the same orientation) is still a near-vertical line in
    joint space, so the cup still comes down onto the paper from above."""
    keys = piece_key_poses(rig, name, (plan or {}).get("target_xy", (0.0, 0.0)),
                           {**(plan or {}), "phi": phi, "tilt": (plan or {}).get("tilt", 0.0)})
    metrics.setdefault("oracle_key_poses", []).extend(key.to_dict() for key in keys)
    Rp = keys[1].rotation
    att = keys[1].position
    hover = keys[0].position
    low = att + np.array([0.0, 0.0, 0.012])
    res, q_hover, q_low = plan_pick_approach(rig, hover, low, Rp)
    if res > 0.02:
        raise RuntimeError(f"paper_cut v2 render: {name} hover pose unreachable ({res * 1000:.1f} mm)")
    rig._segment = "pick"
    via = _with_extra_via(_snapshot(rig), [q_hover], (plan or {}).get("pick_via", ()), q_low)
    if (plan or {}).get("pick_retreat"):
        # re-plan variant: keep backing away from the pane first (the joint
        # path from the press pose to the hover can swing back toward the
        # glass -- a reversal right after the retract)
        back = rig.ee() + np.array([0.0, -float(plan["pick_retreat"]), 0.03])
        res_b, (q_back,) = _rehearse_from_here(rig, [(back, rig.R())])
        if res_b < 0.01:
            via = [q_back] + via
    rig.move_joints(q_low, seconds=0.8, via=via, speed=(plan or {}).get("speed", 1.0))
    if LAND_DESCENT_S > 0:
        # : the last 12 mm as a TIMED descent holding the
        # frame the transit arrived with (axis snapped down, yaw kept), then
        # the P landing below closes the residual.  Measured (easy 10004 m0):
        # the P landing alone -- a dead-beat reference the raw-OSC dialect
        # chases under its acceleration clamp -- moved 22.7 mm in 3 frames
        # for a 12 mm descent, overshot, triggered the converge retry (10 cm
        # up and back down: an outside-grip reversal) and turned the tool
        # 64 deg on the way (the axis-only reference has no yaw anchor)
        rig.move(att, Rdes=_axis_to(rig.R(), ZDN), seconds=LAND_DESCENT_S)
    # landing: tool axis only, no null-space pull (the wrist yaw stays where
    # the transit put it; the attachment below is measured, not assumed)
    try:
        gap = _converge(rig, att, None, ATTACH_TOL, f"{name} attach", (0, 0, 0.10), zdes=ZDN, ns_gain=0.0)
    except RuntimeError:
        # Rehearsal fallback: the pre-smoothing choreography (joint transit
        # to the hover, Cartesian descent in full orientation, landing).
        # Measured need: paper_cut_easy seed 10947 tasks 0/1 (kit scale
        # 1.048, far tray corner): the rehearsed 12 mm pose is 6.9 mm off
        # and the axis-only landing from it stalls at 8.5 mm, while the
        # Cartesian descent lands.  Counted in metrics['attach_fallbacks'].
        metrics["attach_fallbacks"] = metrics.get("attach_fallbacks", 0) + 1
        _dbg(f"  {name}: attach fallback (hover -> Cartesian descent)")
        res_h, q_h = plan_hover(rig, hover, Rp)
        if res_h <= 0.02:
            rig.move_joints(q_h, seconds=0.8)
        rig.move(low, Rdes=Rp, seconds=_secs(rig, low, v=0.10))
        gap = _converge(rig, att, None, ATTACH_TOL, f"{name} attach", (0, 0, 0.10), zdes=ZDN, ns_gain=0.0)
    # finish the landing onto the paper: the converge exits on the 3-D gap
    # (< ATTACH_TOL / 2 then a brake), which can leave the cup hovering --
    # measured at the kit-scale-1.06 corner, 4.3 mm above the paper against
    # the 2 mm attach_air contract (the baseline tree hit 2.1-2.3 mm on the
    # easy row at the same corners).  Same P landing, a few more frames.
    landed = 0
    while rig.ee()[2] - att[2] > LAND_AIR and landed < 10:
        _p_step(rig, att, zdes=ZDN, ns_gain=0.0)
        landed += 1
    if landed:
        rig.brake()
        gap = float(np.linalg.norm(rig.ee() - att))
    rig.tool_event(True, name)
    metrics["attach_mm"].append(gap * 1000)
    metrics["attach_air_mm"].append(float(rig.ee()[2] - att[2]) * 1000)   # + = cup hovering above the paper


# ---- motion audit ---------------------------------------
REV_WINDOW = 10               # frames per displacement window of the reversal count
REV_COS = -0.5                # consecutive windows with cos below this are a reversal
REV_MIN_M = 1e-3              # windows shorter than this carry no direction
GRIP_RADIUS_M = 0.15          # the approach/retract leg around a suction flip
STUCK_CMD_M = 0.010           # a commanded step above this ...
STUCK_MOVE_M = 0.002          # ... realised below this is a stuck frame


ROT_EXCESS_MAX_DEG = 15.0     # acceptance: per suction segment, integrated - geodesic tool rotation


def rotation_audit(quat: Any, suction: Any = None, start: int = 0) -> dict[str, Any]:
    """Excess tool rotation per suction segment (owner review 2026-09-26):
    the segments are split at every suction flip; a segment's excess is its
    integrated frame-to-frame rotation minus the geodesic angle between its
    first and last frame's orientation (0 = the tool turned monotonically
    along the geodesic).  ``quat`` (n, 4) w-x-y-z (the recorded
    states[:, 3:7]); ``suction`` (n,) >0 = on (actions[:, 6]).  ``start``:
    only segments reaching frame ``start`` or later count (the plan
    sandbox audits its own frames on top of the episode's history)."""
    qs = np.asarray(quat, float).reshape(-1, 4)
    n = len(qs)
    out: dict[str, Any] = {"rotation_deg_total": 0.0, "excess_rotation_deg_max": 0.0,
                           "excess_rotation_deg_total": 0.0, "rotation_segments": []}
    if n < 2:
        return out
    qs = qs / np.linalg.norm(qs, axis=1, keepdims=True)
    dots = np.abs(np.sum(qs[1:] * qs[:-1], axis=1)).clip(0.0, 1.0)
    step = np.degrees(2.0 * np.arccos(dots))
    cuts = [0]
    if suction is not None:
        on = np.asarray(suction, float).reshape(-1)[:n] > 0.0
        cuts += [int(f) for f in np.nonzero(on[1:] != on[:-1])[0] + 1]
    cuts.append(n - 1)
    total_ex, max_ex = 0.0, 0.0
    segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a or b < start:
            continue
        integ = float(step[a:b].sum())
        geo = float(np.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qs[a], qs[b])))))))
        ex = max(0.0, integ - geo)
        segs.append([int(a), int(b), round(integ, 2), round(geo, 2), round(ex, 2)])
        total_ex += ex
        max_ex = max(max_ex, ex)
    out.update(rotation_deg_total=float(step[max(0, start - 1):].sum()), excess_rotation_deg_max=max_ex,
               excess_rotation_deg_total=total_ex, rotation_segments=segs)
    return out


def motion_audit(ee: Any, cmd: Any = None, suction: Any = None, start: int = 0, quat: Any = None) -> dict[str, Any]:
    """Per-episode motion statistics of an EE path (one row per control
    frame).  ``ee`` (n, 3) EE positions (the recorded states[:, :3]);
    ``cmd`` (n, 3) the commanded displacements (actions[:, :3]; stuck frame
    = |cmd[t]| > 10 mm while |ee[t+1] - ee[t]| < 2 mm); ``suction`` (n,)
    the suction command channel (actions[:, 6]).

    reversals: consecutive 10-frame displacement windows with cos < -0.5.
    outside_grip_reversals: the same, excluding the intrinsic ones at a
    grip -- the contiguous run of frames around each suction flip during
    which the EE stays within GRIP_RADIUS_M of its position at the flip
    (the approach-down/lift leg of a pick, press-in/retract of a place).
    ``start``: count reversals and stuck frames only from this frame on
    (the plan sandbox audits its own frames on top of the episode's
    history, window-aligned with the episode's frame 0).
    Frames/path cover the whole input."""
    ee = np.asarray(ee, float).reshape(-1, 3)
    n = len(ee)
    out: dict[str, Any] = {"frames": int(n)}
    if n < 2:
        out.update(path_m=0.0, reversals=0, outside_grip_reversals=0, reversal_frames=[], stuck_frames=0)
        return out
    step = np.linalg.norm(np.diff(ee, axis=0), axis=1)
    out["path_m"] = float(step.sum())
    grip = np.zeros(n, bool)
    if suction is not None:
        sc = np.asarray(suction, float).reshape(-1)[:n]
        on = sc > 0.0
        for f in np.nonzero(on[1:] != on[:-1])[0] + 1:
            g = ee[f]
            lo = f
            while lo > 0 and np.linalg.norm(ee[lo - 1] - g) < GRIP_RADIUS_M:
                lo -= 1
            hi = f
            while hi < n - 1 and np.linalg.norm(ee[hi + 1] - g) < GRIP_RADIUS_M:
                hi += 1
            grip[lo:hi + 1] = True
    w = ee[::REV_WINDOW]
    v = np.diff(w, axis=0)
    nv = np.linalg.norm(v, axis=1)
    rev, rev_out, frames_out = 0, 0, []
    for i in range(1, len(v)):
        if nv[i] > REV_MIN_M and nv[i - 1] > REV_MIN_M and float(np.dot(v[i], v[i - 1])) / (nv[i] * nv[i - 1]) < REV_COS:
            f = i * REV_WINDOW                 # the frame the two windows share
            if (i + 1) * REV_WINDOW < start:   # both windows lie wholly before `start`
                continue
            rev += 1
            if not grip[min(f, n - 1)]:
                rev_out += 1
                frames_out.append(int(f))
    out["reversals"] = rev
    out["outside_grip_reversals"] = rev_out
    out["reversal_frames"] = frames_out
    if cmd is not None:
        c = np.linalg.norm(np.asarray(cmd, float).reshape(-1, 3)[: n - 1], axis=1)
        stuck = (c > STUCK_CMD_M) & (step[: len(c)] < STUCK_MOVE_M)
        out["stuck_frames"] = int(np.sum(stuck[max(0, start - 1):]))
    if quat is not None:
        out.update(rotation_audit(quat, suction, start=start))
    return out



def audit_log(log, start: int = 0) -> dict[str, Any]:
    """motion_audit of a rig motion log (_Rig.log_frame rows): the
    commanded displacement of row t is compared with the EE step INTO
    row t (the command moved the arm from row t-1 to row t)."""
    if not log:
        return motion_audit(np.zeros((0, 3)))
    ee = np.array([r[0] for r in log])
    suc = np.array([1.0 if r[2] else -1.0 for r in log])
    cmd = np.array([np.zeros(3) if r[1] is None else r[1] for r in log])
    quat = np.array([r[4] if len(r) > 4 else _quat(np.eye(3)) for r in log]) if any(len(r) > 4 for r in log) else None
    if quat is not None and len(log[0]) <= 4 and len(log) > 1:
        quat[0] = quat[1]      # a log seeded without orientation: no rotation into row 1
    # motion_audit pairs cmd[t] with ee[t+1]-ee[t]: shift by one
    return motion_audit(ee, np.r_[cmd[1:], np.zeros((1, 3))], suc, start=start, quat=quat)


_SANDBOX_KEYS = ("_stall_run", "_stall_events", "_dq_prev", "_q_last", "_q_frame", "_sp", "max_accel", "carry", "_carry_grab", "_tool_edge", "_seating", "_last_release", "_motion_plan_diagnostics", "_shared_trajectory_diagnostics", "carry_clamp", "suction_on",
                 "NEUTRAL", "_ref", "frame_hook", "_ee_last", "_off_last")


def sandbox_piece(rig: _Rig, name: str, xy, plan: dict[str, Any], budget: int = 900) -> tuple[bool, str, int, dict[str, Any]]:
    """Execute pick + carry + press for one cutout in a SANDBOX: frameless,
    every frame OSC re-executed (the arm env's dialect arithmetic), then
    put the rig back exactly as it was.  Returns (ok, reason, frames, motion)
    where motion = {"recoveries", "stuck_frames", "outside_grip_reversals",
    "recovery_q"} of the sandboxed frames (the arm env's dialect
    recoveries; in the renderer the stall events that would have been
    one), audited on top of the episode's motion history.
    Used to choose the grab yaw / cup flex whose Cartesian execution the
    policy dialect can actually carry out (paper_cut OSC contract v2) and,
    since , whose execution needs no recovery at all."""
    mujoco = _mujoco()
    if getattr(rig, "_motion_log", None) is None:
        rig._motion_log = []
    n_log = len(rig._motion_log)
    qpos = rig.d.qpos.copy(); mpos = rig.d.mocap_pos.copy(); mquat = rig.d.mocap_quat.copy()
    saved = {k: (getattr(rig, k) if k == "frame_hook" else copy.deepcopy(getattr(rig, k)))
             for k in _SANDBOX_KEYS if hasattr(rig, k)}
    n_ev = len(rig.suction_events)
    env = getattr(rig, "_env", None)
    env_saved = None
    if env is not None:
        env_saved = env.dialect_state()
    rig._sandbox = True
    rig._sandbox_frames = 0
    rig._sandbox_budget = budget
    rig.frame_hook = None
    rig._sbx_recovery_q = []
    stall0 = getattr(rig, "_stall_events", 0)
    m = new_metrics()
    try:
        execute_pick(rig, name, m, phi=plan["phi"], plan=plan)
        execute_carry(rig, name, xy, m, plan)
        if env is not None:
            env.close_semantic_step()      # the goto step ends here, the place step starts
        execute_press(rig, name, xy, m, plan)
        if env is not None:
            env.close_semantic_step()
        ok, why = True, f"press {max(m['press_mm']):.1f} mm"
    except RuntimeError as err:
        ok, why = False, str(err)[:120]
    finally:
        frames = rig._sandbox_frames
        if env is not None:
            recov = int(env._recoveries - env_saved["_recoveries"])
        else:
            recov = int(getattr(rig, "_stall_events", 0) - stall0)
        aud = audit_log(rig._motion_log, start=n_log)
        segs = [r[3] if len(r) > 3 else None for r in rig._motion_log]
        motion = {"recoveries": recov, "stuck_frames": int(aud.get("stuck_frames", 0)),
                  "outside_grip_reversals": int(aud["outside_grip_reversals"]),
                  "excess_rotation_deg_max": float(aud.get("excess_rotation_deg_max", 0.0)),
                  "recovery_q": list(rig._sbx_recovery_q),
                  "reversal_segments": [segs[min(f + REV_WINDOW, len(segs) - 1)] for f in aud["reversal_frames"]]}
        del rig._motion_log[n_log:]
        rig._sandbox = False
        rig.d.qpos[:] = qpos; rig.d.mocap_pos[:] = mpos; rig.d.mocap_quat[:] = mquat
        for k in _SANDBOX_KEYS:
            if k in saved:
                setattr(rig, k, saved[k])
            elif k in vars(rig):
                delattr(rig, k)
        del rig.suction_events[n_ev:]
        if env is not None:
            env.load_dialect_state(env_saved)
        mujoco.mj_forward(rig.m, rig.d)
    return ok, why, frames, motion


def motion_clean(motion: dict[str, Any]) -> bool:
    return (motion["recoveries"] == 0 and motion["stuck_frames"] == 0 and motion["outside_grip_reversals"] == 0
            and motion.get("excess_rotation_deg_max", 0.0) <= ROT_EXCESS_MAX_DEG)


def _motion_key(motion: dict[str, Any]) -> tuple:
    return (motion["recoveries"], motion["outside_grip_reversals"], motion["stuck_frames"],
            int(max(0.0, motion.get("excess_rotation_deg_max", 0.0) - ROT_EXCESS_MAX_DEG)))


def candidate_plans(rig: _Rig, name: str, xy):
    """Every rehearsed (tilt, phi, seed) plan whose rehearsal converges, in
    plan_pick_phi's preference order (joint-limit-pinned ones last);
    rig state is restored between rehearsals.  Lazy."""
    q0 = _snapshot(rig)
    saved = _save_anchors(rig)
    orders = {t: phi_order(rig, name, xy, t) for t in CUP_TILTS}   # before any rehearsal moves the rig
    seeds = _seeds(rig, q0)
    pinned_ones = []
    try:
        for tilt in CUP_TILTS:
            for phi in orders[tilt]:
                R_tool, press_ee, pre = press_frames(xy, phi, tilt)
                safe = press_ee + np.array([0.0, -SAFE_STANDOFF, 0.0])
                for seed_name, seed_entry in seeds:
                    q_seed = _seed_value(seed_entry)
                    res, (q_safe, q_pre, q_press) = _rehearse_pose(
                        rig, [(safe, R_tool), (pre, R_tool), (press_ee, R_tool)], q_seed)
                    _restore(rig, q0)
                    _load_anchors(rig, saved)
                    if res >= 0.6 * PRESS_TOL:
                        continue
                    plan = {"phi": phi, "tilt": tilt, "residual": res, "q_safe": q_safe, "q_pre": q_pre,
                            "q_press": q_press, "seed": seed_name, "target_xy": tuple(xy)}
                    if _pinned(rig, (q_safe, q_pre, q_press)):
                        pinned_ones.append(plan)
                        continue
                    yield plan
        for plan in pinned_ones:
            yield plan
    finally:
        _restore(rig, q0)
        _load_anchors(rig, saved)


SANDBOX_MAX = 12
REPLAN_BASES = 3        # least-bad completing candidates the re-plan varies
REPLAN_MAX = 12         # sandboxed variants per piece
REPLAN_RETREATS = (0.10, 0.22)   # m: the pick_retreat variants' extra back-off from the pane
REPLAN_VIA_DEPTH = 2    # recovery-steered via points per plan at most
REPLAN_SPEEDS = (0.6, 0.4)


def _variant(plan: dict[str, Any], **kw) -> dict[str, Any]:
    v = {k: val for k, val in plan.items() if k not in ("motion", "sandbox", "motion_fallback")}
    v.update(kw)
    return v


def _replan_variants(rig: _Rig, name: str, xy, bases: list[dict[str, Any]], tried: list) -> dict[str, Any] | None:
    queue: list[dict[str, Any]] = []

    def from_recovery(plan: dict[str, Any], motion: dict[str, Any]) -> list[dict[str, Any]]:
        if not motion.get("recovery_q"):
            return []
        _frame, seg, _q_cur, q_goal = motion["recovery_q"][0]
        if seg == "pick":
            return [_variant(plan, pick_via=list(plan.get("pick_via", ())) + [q_goal])]
        if seg == "carry":
            return [_variant(plan, carry_via=list(plan.get("carry_via", ())) + [q_goal])]
        if seg == "retract":
            return [_variant(plan, retract_joint=True)]
        # a press stall: re-rehearse the carry targets from the recovered
        # configuration (a different IK seed puts the pre-point on its branch)
        R_tool, press_ee, pre = press_frames(xy, plan["phi"], plan["tilt"])
        safe = press_ee + np.array([0.0, -SAFE_STANDOFF, 0.0])
        res, (q_safe, q_pre, q_press) = _rehearse_from(rig, q_goal, [(safe, R_tool), (pre, R_tool), (press_ee, R_tool)])
        if res >= 0.6 * PRESS_TOL:
            return []
        return [_variant(plan, q_safe=q_safe, q_pre=q_pre, q_press=q_press, residual=res, seed="recovery")]

    for b in bases:
        queue.extend(from_recovery(b, b["motion"]))
        queue.append(_variant(b, retract_joint=True))
        queue.extend(_variant(b, pick_retreat=r) for r in REPLAN_RETREATS)
        queue.extend(_variant(b, speed=s) for s in REPLAN_SPEEDS)
        queue.append(_variant(b, pick_retreat=REPLAN_RETREATS[-1], speed=REPLAN_SPEEDS[0]))
    n = 0
    done_sigs: set = set()
    while queue and n < REPLAN_MAX:
        cand = queue.pop(0)
        sig = (round(cand["phi"], 3), round(cand["tilt"], 3), tuple(np.round(cand["q_press"], 3)), cand.get("speed", 1.0),
               cand.get("pick_retreat", 0), len(cand.get("pick_via", ())), len(cand.get("carry_via", ())), cand["seed"],
               bool(cand.get("retract_joint")))
        if sig in done_sigs or len(cand.get("pick_via", ())) + len(cand.get("carry_via", ())) > REPLAN_VIA_DEPTH:
            continue
        done_sigs.add(sig)
        n += 1
        ok, why, nfr, motion = sandbox_piece(rig, name, xy, cand)
        tag = (f"replan speed={cand.get('speed', 1.0)} via={len(cand.get('pick_via', ()))}/{len(cand.get('carry_via', ()))} "
               f"retreat={cand.get('pick_retreat', 0)} rj={int(bool(cand.get('retract_joint')))} seed={cand['seed']}")
        tried.append((round(cand["phi"], 2), cand["tilt"], tag, ok, why, nfr, _motion_key(motion)))
        _dbg(f"  sandbox {name} {tag}: {'OK' if ok else 'FAIL'} {why} ({nfr} frames, rec/rev/stuck {_motion_key(motion)}) "
             f"rec@{[(r[0], r[1]) for r in motion['recovery_q']]} rev@{motion['reversal_segments']}")
        if not ok:
            continue
        cand["motion"] = motion
        if motion_clean(motion):
            cand["replanned"] = True
            return cand
        # iterate: a via-steered run that still recovers is steered again
        queue[:0] = from_recovery(cand, motion)
    return None


def plan_piece(rig: _Rig, name: str, xy) -> dict[str, Any]:
    """plan_pick_phi, validated by EXECUTION: with OSC re-execution on (the
    demo renderer) or the arm env's OSC drive, a plan is only as good as
    the policy dialect's execution of it, and the dialect cannot reproduce
    the oracle's elbow motion (a 7-D EE command does not carry it).  So
    each rehearsed candidate (preference order) is executed in a sandbox
    under the dialect's arithmetic and the first that completes the piece
    is used (paper_cut OSC contract v2).  Falls back to plan_pick_phi.

    Rule (a recovery yields a new one-shot
    plan): "completes" is not enough -- the chosen plan's sandboxed run
    must have zero dialect recoveries, zero stuck frames and zero direction
    reversals outside the grip legs (motion_clean).  Candidates are tried
    in preference order (duplicates skipped); if none is clean, the least-bad
    completing ones are re-planned (_replan_variants: via point at the
    configuration a sandboxed recovery reached, press re-seed from it,
    joint-space retract, pick retreat, slower transits) and sandboxed again;
    only if no variant is clean does the least-bad plan run, marked
    plan["motion_fallback"] (counted in the metrics)."""
    base = plan_pick_phi(rig, name, xy)
    base["target_xy"] = tuple(xy)
    if not SANDBOX:
        return base
    tried = []
    best = None                     # (motion key, frames, plan) of the best completing candidate
    dirty = []
    seen: list[np.ndarray] = []
    k = 0
    for cand in candidate_plans(rig, name, xy):
        if k >= SANDBOX_MAX:
            break
        # rehearsals from different seeds often converge to the same
        # configurations: a duplicate executes identically, skip it
        sig = np.concatenate([cand["q_safe"], cand["q_pre"], cand["q_press"], [cand["phi"], cand["tilt"]]])
        if any(float(np.abs(sig - o).max()) < 1e-3 for o in seen):
            continue
        seen.append(sig)
        k += 1
        ok, why, nfr, motion = sandbox_piece(rig, name, xy, cand)
        tried.append((round(cand["phi"], 2), cand["tilt"], cand["seed"], ok, why, nfr, _motion_key(motion)))
        _dbg(f"  sandbox {name} phi={cand['phi']:+.2f} tilt={cand['tilt']:+.2f} seed={cand['seed']}: {'OK' if ok else 'FAIL'} {why} "
             f"({nfr} frames, rec/rev/stuck {_motion_key(motion)}) "
             f"rec@{[(r[0], r[1]) for r in motion['recovery_q']]} rev@{motion['reversal_segments']}")
        if not ok:
            continue
        cand["motion"] = motion
        if motion_clean(motion):
            cand["sandbox"] = tried
            return cand
        dirty.append((_motion_key(motion), nfr, cand))
        if best is None or (_motion_key(motion), nfr) < best[:2]:
            best = (_motion_key(motion), nfr, cand)
    if best is not None:
        # re-plan (owner direction 2026-09-26: "a recovery yields a new
        # one-shot plan"): vary the least-bad completing candidates and
        # sandbox again -- steer the transit through the configuration the
        # sandboxed recovery reached (via point on the segment that stalled;
        # for a press stall, re-rehearse the carry targets from it), and/or
        # slow the transits/press (speed) -- until a run is clean
        found = _replan_variants(rig, name, xy, [c for _k, _n, c in sorted(dirty, key=lambda t: (t[0], t[1]))[:REPLAN_BASES]],
                                 tried)
        if found is not None:
            found["sandbox"] = tried
            return found
        # no clean variant within the budget: the least-bad completing
        # plan runs and the fallback is recorded (metrics motion_fallbacks)
        plan = best[2]
        plan["sandbox"] = tried
        plan["motion_fallback"] = True
        return plan
    base["sandbox"] = tried
    return base


def execute_stick(rig: _Rig, name: str, xy, metrics: dict[str, Any], plan: dict[str, Any]) -> None:
    """Carry then press (the demo renderer's sequence; the arm env runs the
    two halves on its goto-to-pane and place steps)."""
    execute_carry(rig, name, xy, metrics, plan)
    execute_press(rig, name, xy, metrics, plan)


def execute_carry(rig: _Rig, name: str, xy, metrics: dict[str, Any], plan: dict[str, Any]) -> None:
    """Lift, joint-space transit through the 25 cm safe waypoint to the
    rehearsed pre-point configuration while the cutout turns upright with
    the wrist and the attachment blends into its flat-on-pane pose
    (cup flex + attach-yaw correction). Shared verbatim with the arm
    execution backend."""
    R_tool, press_ee, pre = press_frames(xy, plan["phi"], plan["tilt"])
    neutral0 = rig.NEUTRAL
    rig.NEUTRAL = np.asarray(plan["q_press"], float)
    try:
        # oracle-smooth (2026-09-24): lift, safe waypoint and pre-point used
        # to be three motions that each started and ended at rest (a
        # Cartesian lift, then two joint transits), followed by a 0.5 s
        # stationary blend of the attachment at the pre-point.  They are
        # now ONE joint path q_attach -> q_lift -> q_safe -> q_pre through
        # the rehearsed configurations (the lift is rehearsed frameless in
        # the same orientation, so the first leg still rises straight off
        # the kit), and the attachment blend rides the last 45% of that
        # path. Attachment alignment follows the measured cup angle; the
        # contact approach handles error without a stationary settle.
        lift = rig.ee() + np.array([0.0, 0.0, HOVER + 0.02])
        _res_lift, (q_lift,) = _rehearse_from_here(rig, [(lift, rig.R())])
        q_safe = np.asarray(plan["q_safe"], float)
        # refine the rehearsed pre-point configuration frameless under the
        # null-space target the settle below uses (NEUTRAL = q_press), so
        # the transit ends where the settle would converge: measured, the
        # plan's q_pre sat up to ~40 mm of settle travel away (a 4-11 mm
        # per-frame twitch right after the transit came to rest)
        q_pre = np.asarray(plan["q_pre"], float)
        res_ref, (q_pre_ref,) = _rehearse_from(rig, q_pre, [(pre, R_tool)])
        _dbg(f"  {name}: q_pre refine residual {res_ref * 1000:.1f} mm")
        if res_ref < 0.002:
            q_pre = q_pre_ref
        rig._segment = "carry"
        via = _with_extra_via(_snapshot(rig), [q_lift, q_safe], plan.get("carry_via", ()), q_pre)
        rig.move_joints(q_pre, seconds=0.8, via=via, speed=plan.get("speed", 1.0))
        metrics.setdefault("pre_arrive_mm", []).append(float(np.linalg.norm(rig.ee() - pre)) * 1000)
        _dbg(f"  {name}: after transit {np.linalg.norm(rig.ee() - pre) * 1000:.1f} mm; plan seed={plan.get('seed')} "
             f"tilt={plan['tilt']:+.2f} phi={plan['phi']:+.2f} res={plan['residual'] * 1000:.1f}")
        metrics.setdefault("pre_settle_frames", []).append(0)
        metrics["flex_deg"].append(abs(plan["tilt"]) * 180 / math.pi)
        _dbg(f"  {name}: carry endpoint error {np.linalg.norm(rig.ee() - pre) * 1000:.1f} mm")
    finally:
        rig.NEUTRAL = neutral0


RETRACT_HOLDS_R = True


def execute_press(rig: _Rig, name: str, xy, metrics: dict[str, Any], plan: dict[str, Any]) -> None:
    """From the pre-point: y-monotone press inside the corridor, converge,
    release, seat glide, retract.  Shared verbatim with the arm execution backend."""
    target = pane_world(xy)
    R_tool, press_ee, _pre = press_frames(xy, plan["phi"], plan["tilt"])
    neutral0 = rig.NEUTRAL
    rig.NEUTRAL = np.asarray(plan["q_press"], float)
    try:
        rig.carry_clamp = (target, CORRIDOR)
        rig._segment = "press"
        spd = plan.get("speed", 1.0)
        rig.move(press_ee, Rdes=R_tool, seconds=_secs(rig, press_ee, v=0.14 * spd, floor=0.9 / spd))
        _dbg(f"  {name}: after press move {np.linalg.norm(rig.ee() - press_ee) * 1000:.1f} mm")
        gap = _converge(rig, press_ee, R_tool, PRESS_TOL, f"{name} press at {xy}", (0, -0.05, 0))
        metrics["press_mm"].append(gap * 1000)
        before, before_q = rig.get_mocap(name)
        rig.tool_event(False, name)
        # These ticks animate the released cutout, using the same one-tick
        # seating update as public OSC. No nested or duplicate glide clock.
        while name in rig._seating:
            rig._ref = (rig.ee(), rig.R(), None)
            rig.snap()
        seat, _ = rig.get_mocap(name)
        metrics["seat_glide_mm"].append(float(np.linalg.norm(seat - before)) * 1000)
        metrics["place_err_mm"].append(float(np.linalg.norm((seat - target)[[0, 2]])) * 1000)
        back = press_ee + np.array([0.0, -PRE_STANDOFF, 0.02])
        rig._segment = "retract"
        # the retract keeps the orientation the tool HAS at release (
        # owner review 2026-09-26): commanding the nominal R_tool made the
        # retract correct the press's residual orientation on the way out
        # (measured up to 32 deg of turn-and-brake in a 12 cm retract)
        R_back = rig.R() if RETRACT_HOLDS_R else R_tool
        if plan.get("retract_joint"):
            # re-plan variant: the retract as a rehearsed joint-space
            # transit (its frames command the path's poses)
            res_b, (q_back,) = _rehearse_from_here(rig, [(back, R_back)])
            if res_b < 0.005:
                rig.move_joints(q_back, seconds=_secs(rig, back, v=0.20 * spd), speed=spd)
            else:
                rig.move(back, Rdes=R_back, seconds=_secs(rig, back, v=0.20 * spd))
        else:
            rig.move(back, Rdes=R_back, seconds=_secs(rig, back, v=0.20 * spd))
    finally:
        rig.NEUTRAL = neutral0


def result_visibility(rig: _Rig, configuration: np.ndarray | None = None) -> dict[str, Any]:
    """Measure each installed motif's visible area with and without the arm.

    Segmentation uses the native camera and the same area conservation as
    resizing its masks to224. This checks camera readability, not collisions.
    A scratch state checks a proposed posture without moving the live rig.
    """
    mujoco = _mujoco()
    data = rig.d
    if configuration is not None:
        data = mujoco.MjData(rig.m)
        data.qpos[:] = rig.d.qpos
        data.mocap_pos[:] = rig.d.mocap_pos
        data.mocap_quat[:] = rig.d.mocap_quat
        for address, value in zip(rig.qadr, configuration):
            data.qpos[address] = value
        mujoco.mj_forward(rig.m, data)

    def geoms_under(name: str) -> np.ndarray:
        root = mujoco.mj_name2id(rig.m, mujoco.mjtObj.mjOBJ_BODY, name)
        bodies = {int(root)}
        for body in range(root + 1, rig.m.nbody):
            if int(rig.m.body_parentid[body]) in bodies:
                bodies.add(body)
        return np.flatnonzero(np.isin(rig.m.geom_bodyid, list(bodies)))

    active = [name for name in MOTIF_IDS if rig.get_mocap(name)[0][2] >= 0.0]
    installed = [name for name in active if rig.get_mocap(name)[0][1] >= PANE_FRONT_Y - 0.02]
    complete = bool(active) and len(installed) == len(active)
    # ID colors must remain discrete: MSAA edge blends can decode as an
    # unrelated object's ID and bias the rest-pose acceptance test.
    previous_samples = int(rig.m.vis.quality.offsamples)
    try:
        rig.m.vis.quality.offsamples = 0
        renderer = mujoco.Renderer(rig.m, FRAME_H, FRAME_W)
    finally:
        rig.m.vis.quality.offsamples = previous_samples
    option = copy.deepcopy(rig.scene_option)
    groups = rig.m.geom_group.copy()
    counts: list[dict[str, int]] = []
    try:
        renderer.enable_segmentation_rendering()
        for hidden in (False, True):
            if hidden:
                rig.m.geom_group[geoms_under("panda_root")] = 5
                option.geomgroup[5] = 0
            renderer.update_scene(data, camera="maincam", scene_option=option)
            segmentation = renderer.render()
            counts.append({name: int((np.isin(segmentation[..., 0], geoms_under(name))
                                     & (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))).sum())
                           for name in installed})
    finally:
        rig.m.geom_group[:] = groups
        renderer.close()
    scale = 224.0 * 224.0 / (FRAME_W * FRAME_H)
    fractions = {name: (min(1.0, counts[0][name] / counts[1][name])
                        if counts[1][name] * scale >= 4 else 0.0)
                 for name in installed}
    return {"per_cutout": fractions, "minimum_fraction": min(fractions.values(), default=0.0),
            "id_pass_multisample_count": 0,
            "cutout_count": len(installed), "all_active_cutouts_on_pane": complete,
            "threshold": REST_VISIBLE_FRACTION,
            "clear": complete and bool(fractions) and all(value >= REST_VISIBLE_FRACTION for value in fractions.values())}


def _move_to_rest(rig: _Rig, configuration: np.ndarray) -> None:
    """Follow the joint curve without jumping the integrated public goal.

    A previous contact/retract can leave a small goal lead over measured
    position. Decay that existing offset smoothly through the first quarter
    of this transit, rather than spending a stationary sample resetting it.
    The recorded public actions include the complete transition.
    """
    path = rig.transit_path(configuration, seconds=0.8)
    env = getattr(rig, "_env", None)
    goal = getattr(env, "_osc_sp", None) if env is not None else getattr(rig, "_sp", None)
    offset = np.zeros(3) if goal is None else np.asarray(goal) - rig.ee()
    blend_frames = max(2, math.ceil(len(path) / 4))
    for index, configuration_sample in enumerate(path):
        rig._commit(_snapshot(rig), configuration_sample, rate=0.06)
        position, rotation, _ = rig.path_ref(configuration_sample)
        progress = min(1.0, (index + 1) / blend_frames)
        smooth = 10 * progress ** 3 - 15 * progress ** 4 + 6 * progress ** 5
        rig._ref = (position + (1.0 - smooth) * offset, rotation, None)
        rig.snap()
    rig.brake()


def _rest_trial(rig: _Rig, configuration: np.ndarray) -> dict[str, Any]:
    """Try a rest through the real public controller, then restore everything.

    Like the existing piece sandbox, this emits no episode samples or frames.
    It therefore tests the end posture that the recorded actions can realize,
    rather than the redundant IK configuration alone.
    """
    mujoco = _mujoco()
    qpos, mpos, mquat = rig.d.qpos.copy(), rig.d.mocap_pos.copy(), rig.d.mocap_quat.copy()
    tracked = tuple(dict.fromkeys((*_SANDBOX_KEYS, "_sandbox", "_sandbox_frames", "_sandbox_budget",
                                  "_sbx_recovery_q", "_segment", "_tp_cache", "_orient_projected",
                                  "_orient_kept", "_op_fails", "_op_fail")))
    saved = {name: copy.deepcopy(getattr(rig, name)) if name != "frame_hook" else rig.frame_hook
             for name in tracked if hasattr(rig, name)}
    env = getattr(rig, "_env", None)
    env_saved = env.dialect_state() if env is not None else None
    n_log = len(getattr(rig, "_motion_log", []))
    stall_count = int(env._recoveries if env is not None else getattr(rig, "_stall_events", 0))
    rig._sandbox = True
    rig._sandbox_frames, rig._sandbox_budget = 0, 400
    rig._sbx_recovery_q = []
    rig.frame_hook = None
    result: dict[str, Any] = {"pass": False}
    try:
        rig._segment = "rest"
        _move_to_rest(rig, configuration)
        rig.hold(0.5)
        visibility = result_visibility(rig)
        recoveries = int(env._recoveries if env is not None else getattr(rig, "_stall_events", 0)) - stall_count
        motion = audit_log(rig._motion_log, start=n_log)
        unchanged = np.array_equal(mpos, rig.d.mocap_pos) and np.array_equal(mquat, rig.d.mocap_quat)
        result = {"pass": visibility["clear"] and recoveries == 0 and unchanged
                  and int(motion.get("stuck_frames", 0)) == 0
                  and int(motion.get("outside_grip_reversals", 0)) == 0
                  and float(motion.get("excess_rotation_deg_max", 0.0)) <= ROT_EXCESS_MAX_DEG,
                  "visibility": visibility, "recoveries": recoveries,
                  "objects_unchanged": unchanged, "motion": motion,
                  "frames": int(rig._sandbox_frames)}
    except RuntimeError as error:
        result["error"] = str(error)
    finally:
        del rig._motion_log[n_log:]
        rig.d.qpos[:] = qpos
        rig.d.mocap_pos[:], rig.d.mocap_quat[:] = mpos, mquat
        for name in tracked:
            if name in saved:
                setattr(rig, name, saved[name])
            elif name in vars(rig):
                delattr(rig, name)
        if env is not None:
            env.load_dialect_state(env_saved)
        mujoco.mj_forward(rig.m, rig.d)
    return result


def plan_rest(rig: _Rig) -> tuple[np.ndarray, dict[str, Any]]:
    """Find a reachable, camera-clear rest without changing the mission.

    Candidate positions bias the free wrist low and to the right. They are
    search hints, never mission goals: the accepted key is the actual FK pose
    of an IK configuration, verified through the public controller sandbox.
    """
    neutral = rig.NEUTRAL
    rig.NEUTRAL = _snapshot(rig)
    initial = rig.R().copy()
    down = _axis_to(initial, ZDN)
    rotations = [_mat(_slerp(_quat(initial), _quat(down), fraction))
                 for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)]
    rotations.extend(down @ _rz(angle) for angle in (math.pi / 4, -math.pi / 4,
                     math.pi / 2, -math.pi / 2, 3 * math.pi / 4, -3 * math.pi / 4, math.pi))
    tried = []
    seen = []
    try:
        for position in REST_POSITIONS:
            for rotation in rotations:
                error, (configuration,) = _rehearse_from_here(rig, [(position, rotation)])
                if any(np.max(np.abs(configuration - other)) < 1e-3 for other in seen):
                    continue
                seen.append(configuration)
                predicted = result_visibility(rig, configuration)
                row = {"requested_position": list(position), "rehearsal_error_m": error,
                       "predicted_visibility": predicted}
                tried.append(row)
                if not predicted["clear"]:
                    continue
                trial = _rest_trial(rig, configuration)
                row["public_controller_trial"] = trial
                if trial["pass"]:
                    return configuration, {"candidate_count": len(tried), "selected": row}
    finally:
        rig.NEUTRAL = neutral
    raise RuntimeError(f"paper_cut no camera-clear public rest after {len(tried)} candidates")


def finish_oracle(rig: _Rig, metrics: dict[str, Any] | None = None) -> None:
    """One verified clear rest and the evaluator's final half second."""
    configuration, evidence = plan_rest(rig)
    scratch = _mujoco().MjData(rig.m)
    scratch.qpos[:] = rig.d.qpos
    position, rotation = rig._fk_pose(scratch, configuration)
    if metrics is not None:
        metrics.setdefault("oracle_key_poses", []).append(
            OracleKeyPose("rest", position, rotation, stop=True, aux=-1.0).to_dict())
        metrics["rest_plan"] = evidence
    rig._segment = "rest"
    _move_to_rest(rig, configuration)
    rig.hold(0.5)
    visibility = result_visibility(rig)
    if metrics is not None:
        metrics["rest_visibility"] = visibility
    if not visibility["clear"]:
        raise RuntimeError(f"paper_cut executed rest hides result: {visibility}")


# ---- per-frame audit --------------------------------------------------------
def _audit_hook(metrics: dict[str, Any], scale: float = 1.0) -> Callable[[_Rig, int], None]:
    """``scale`` is the episode's rigid-kit scale: the meshes are built at
    CUT_SIZE * scale (_cutout_assets), so the overlap audit has to test the
    same size or it checks a cutout that is not on the pane."""
    size = {k: CUT_SIZE[k] * float(scale) for k in MOTIF_IDS}
    half = {k: size[k] / 2 for k in MOTIF_IDS}

    def hook(rig: _Rig, frame: int) -> None:
        if rig.carry is not None and rig.carry_clamp is None:
            pos, _ = rig.get_mocap(rig.carry[0])
            intrusion = pos[1] - (PANE_FRONT_Y - CARRY_PANE_GUARD)
            if intrusion > metrics["max_carry_intrusion_mm"] / 1000:
                metrics["max_carry_intrusion_mm"] = intrusion * 1000
                metrics["carry_intrusion_detail"] = {"frame": frame, "cutout": rig.carry[0], "pos": np.round(pos, 4).tolist()}
        stuck = []
        for k in MOTIF_IDS:
            pos, _ = rig.get_mocap(k)
            if pos[2] < 0:
                continue
            depth = pos[1] - CUT_STICK_Y            # >0: pushed into the glass
            if depth > 0:
                metrics["max_pane_depth_mm"] = max(metrics["max_pane_depth_mm"], depth * 1000)
            if pos[1] > PANE_FRONT_Y - 0.02:
                stuck.append((k, pos))
        # cutouts on (or within 2 cm of) the pane may not overlap each other:
        # true red areas, no gap (the generator keeps PANE_GAP between them)
        for i in range(len(stuck)):
            for j in range(i + 1, len(stuck)):
                (a, pa), (b, pb) = stuck[i], stuck[j]
                if abs(pa[0] - pb[0]) < half[a] + half[b] and abs(pa[2] - pb[2]) < half[a] + half[b]:
                    xa = (pa[0] - PANE_C[0], pa[2] - PANE_C[2]); xb = (pb[0] - PANE_C[0], pb[2] - PANE_C[2])
                    if motifs_overlap(a, xa, size[a], b, xb, size[b], gap_m=0.0):
                        metrics["max_cutout_overlap_mm"] = max(metrics["max_cutout_overlap_mm"], 1.0)
                        metrics.setdefault("overlap_detail", {"frame": frame, "pair": (a, b), "a": np.round(pa, 4).tolist(),
                                                              "b": np.round(pb, 4).tolist(), "carry": rig.carry[0] if rig.carry else None})

    return hook


def _check_contract(rig: _Rig, metrics: dict[str, Any]) -> None:
    if rig.max_accel > _Rig.ACCEL + 1e-6:
        raise RuntimeError(f"paper_cut v2 render: joint acceleration contract violated ({rig.max_accel:.4f} > {_Rig.ACCEL})")
    if metrics["max_pane_depth_mm"] > MAX_PANE_DEPTH * 1000:
        raise RuntimeError(f"paper_cut v2 render: cutout entered the glass by {metrics['max_pane_depth_mm']:.1f} mm")
    if metrics["attach_air_mm"] and max(metrics["attach_air_mm"]) > 2.0:
        raise RuntimeError(f"paper_cut v2 render: cup attached {max(metrics['attach_air_mm']):.1f} mm above the paper")
    if metrics["max_carry_intrusion_mm"] > 0.0:
        raise RuntimeError(f"paper_cut v2 render: a carried cutout came within {CARRY_PANE_GUARD * 1000:.0f} mm of the glass outside the "
                           f"press corridor by {metrics['max_carry_intrusion_mm']:.1f} mm ({metrics.get('carry_intrusion_detail')})")
    if metrics["max_cutout_overlap_mm"] > 0.0:
        raise RuntimeError(f"paper_cut v2 render: cutouts overlapped on the pane by {metrics['max_cutout_overlap_mm']:.1f} mm "
                           f"({metrics.get('overlap_detail')})")


def new_metrics() -> dict[str, Any]:
    return {"attach_mm": [], "press_mm": [], "seat_glide_mm": [], "place_err_mm": [], "attach_air_mm": [], "rehearsal_mm": [], "pick_phi": [], "flex_deg": [],
            "max_pane_depth_mm": 0.0, "max_cutout_overlap_mm": 0.0, "max_carry_intrusion_mm": 0.0, "max_accel": 0.0, "frames": 0}


# ---- entry points -----------------------------------------------------------
def render_placements(
    placements: dict[str, Any],
    kit_order: list[str],
    *,
    goal_image_only: bool = False,
    headless: bool = False,
    frame_hook: Callable[[_Rig, int], None] | None = None,
    transform: tuple[float, tuple[float, float]] = (1.0, (0.0, 0.0)),
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Stick every cutout at its pane-relative target (order = kit cell
    order). Returns (frames, metrics); frames is None when headless.
    ``headless`` suppresses saved video frames, but readability admission
    still needs an offscreen EGL or OSMesa context for the visibility masks.

    ``transform`` is the episode's (scale, (dx, dy)) rigid-kit jitter as
    ``common.kit_transform(scene)`` returns it. The pane targets are NOT
    transformed: they are the episode's semantic goal and the jitter
    moves only the kit (see the jitter note in common.py)."""
    if set(placements) != set(kit_order):
        raise ValueError("placements must cover exactly the episode's kit cutouts")
    if not set(kit_order) <= set(MOTIF_IDS):
        raise ValueError(f"kit_order must be drawn from {MOTIF_IDS}")
    scale, translate = float(transform[0]), tuple(transform[1])
    metrics = new_metrics()
    # goal_image_only runs the whole contract headless and renders one frame
    rig = _Rig(build_scene_xml(scale, translate), headless=headless or goal_image_only)
    audit = _audit_hook(metrics, scale)

    def hook(r: _Rig, f: int) -> None:
        audit(r, f)
        if frame_hook is not None:
            frame_hook(r, f)

    rig.frame_hook = hook
    try:
        reset_kit(rig, kit_order, scale, translate)
        _warmup(rig)
        rig.osc_emulate = SANDBOX
        for name in kit_order:
            plan = plan_piece(rig, name, placements[name])
            metrics["rehearsal_mm"].append(plan["residual"] * 1000)
            metrics["pick_phi"].append(plan["phi"])
            if plan["residual"] > 0.02:
                raise RuntimeError(
                    f"paper_cut v2 render: no wrist yaw / cup flex reaches {name} upright at {placements[name]} "
                    f"(best rehearsal {plan['residual'] * 1000:.1f} mm)")
            execute_pick(rig, name, metrics, phi=plan["phi"], plan=plan)
            execute_stick(rig, name, placements[name], metrics, plan)
            metrics["motion_fallbacks"] = metrics.get("motion_fallbacks", 0) + int(bool(plan.get("motion_fallback")))
        finish_oracle(rig, metrics)
        metrics["max_accel"] = rig.max_accel
        metrics["frames"] = len(rig.frames)
        metrics["suction_events"] = list(rig.suction_events)
        # motion audit of the demo (the arm env's accounting): the
        # renderer has no recovery, osc_stalls counts where the dialect
        # would have needed one
        motion = audit_log(getattr(rig, "_motion_log", None) or [])
        motion.pop("reversal_frames", None)
        motion["osc_stalls"] = int(getattr(rig, "_stall_events", 0))
        motion["motion_fallbacks"] = int(metrics.get("motion_fallbacks", 0))
        metrics["motion"] = motion
        metrics["motion_plans"] = copy.deepcopy(rig._motion_plan_diagnostics)
        _check_contract(rig, metrics)
        if headless:
            return None, metrics
        if goal_image_only:
            return rig.render_now()[None], metrics
        return np.asarray(rig.frames, dtype=np.uint8), metrics
    finally:
        rig.close()


def render_test(
    kit_order: list[str],
    transform: tuple[float, tuple[float, float]] = (1.0, (0.0, 0.0)),
) -> np.ndarray:
    """A still of the start scene (bare pane, full kit) -- the test image."""
    scale, translate = float(transform[0]), tuple(transform[1])
    rig = _Rig(build_scene_xml(scale, translate))
    try:
        reset_kit(rig, kit_order, scale, translate)
        _warmup(rig)
        rig.snap()
        return np.asarray(rig.frames[-1])
    finally:
        rig.close()


__all__ = ["CUT_SIZE", "FPS", "MOTIF_IDS", "PANE_GAP", "PANE_HALF", "TRAY_CELLS", "build_scene_xml",
           "execute_carry", "execute_pick", "execute_press", "execute_stick", "plan_hover", "plan_pick_phi", "press_frames", "new_metrics", "pane_world", "render_placements",
           "render_test", "reset_kit", "tray_world"]

"""Realistic room render for box_modules v3: floor-mounted Panda, raised
platform, TEN procedural open boxes stacked in an initial column-height
profile and REARRANGED into the target profile -- kinematic IK puppet (no
contact physics; mocap bodies follow the gripper), separate from the
abstract scoring Scene.

v3 replaces v2's kit-fill (five pre-seated column boxes + a staging row)
with rearrangement: all ten boxes start stacked per the initial profile
and the motion is the deterministic shortest move list from
common.rearrange_moves. The staging row -- source of v2's worst measured
IK failure clusters (65/101 profiles failed the convergence asserts,
dominated by right-staged and freed-column grasps) -- no longer exists,
and the build columns sit at a 4mm gap (visually flush, the owner's
requested look; the near-flush pitch was also measured to improve IK
convergence over the spread v2 pitch). Boxes are WIDE and LOW (second
owner review round): lower towers are what make a collision-free carry
plane reachable at all -- see the geometry block below.

The rig keeps v2's proven ik_step semantics (rate-limit anchored BEFORE
the solver iterations; 0.012 rad/frame^2 per-joint acceleration clamp)
and adds the two animation-contract rules v2 violated (both measured):
every settle ends in a brake ramp, so the settle->fingers transition
cannot spike joint acceleration (v2: 0.045 rad/frame^2, 3.7x the clamp);
and a placed box is never teleported to its seat -- after the place
settle converges the box SLIDES the residual (< PLACE_TOL) over ~0.35s
while the arm holds (v2: up to 57mm single-frame pops at every place)."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .common import (COLS, HARD_GRID, MAX_LAYERS, Grid, grid_of_heights,
                     heights_of, rearrange_moves, valid_heights)

# Repo convention: family packages must import without a MuJoCo runtime.


def _mujoco() -> Any:
    return importlib.import_module("mujoco")


FPS = 20
FRAME_W, FRAME_H = 640, 512

# v3 geometry: WIDE, LOW boxes (owner direction, second review round).
# The tall v2 crates made collision-free lateral carries unreachable: a
# carried box hangs RIM_z + BOX_HALF_Z below the grasp point, so a
# traverse plane whose carried-box BOTTOM clears a full tower sat at
# ~1.0m -- outside the Panda annulus. Wider, shorter boxes lower the
# towers and bring the safe plane back inside reach (measured below).
# Width is the MEASURED maximum of the size ladder (48 hard pairs per
# rung): 170mm and 180mm boxes stay fully clean; at 190mm the outer
# columns sit close enough to the reach edge that the acceleration
# clamp is violated 10x -- 180mm is the largest smooth size.
BOX_HALF_XY = 0.090
BOX_HALF_Z = 0.055
WALL_HALF = 0.004
# 4mm column gap (2.6% of box width -- reads flush at viewing distance):
# at exactly zero gap the descend between towers shows occasional few-mm
# AABB overlap from lateral IK tracking error (measured 4.6mm max).
PITCH = 2 * BOX_HALF_XY + 0.004
# FLOOR scene (owner direction, round 5): boxes stand directly on the
# floor and the arm on a thin base plate beside them -- no platform, no
# pedestal. The wide-low boxes make this reachable: the full tower tops
# out at 0.33m and the carry plane at 0.46m, well inside the annulus
# even from a floor-level base (geometric grid-search margin > 0.14 at
# every cell and plane waypoint).
ROW_Y = 0.50
# boxes sit ON the rug: the rug disc spans z 0..0.010 and the 4mm box
# bottom panel spans 0..0.008 at a bare-floor reference -- fully buried
# inside the rug, which renders over it (the open box showed rug colour
# instead of its bottom; owner-caught from the elevated camera)
BZ0 = BOX_HALF_Z + 0.012
# 0.15m squat base: at a literal z=0 root the top-of-tall-tower grasps
# press the wrist joints into their limits and the limit clip truncates
# the brake ramp (measured 97/303 episodes with acceleration spikes up
# to 0.042 at move->brake, all clustered on tall-left profiles); the
# raised base keeps every posture off the limits and still reads as a
# floor-standing unit.
BASE = np.array([0.0, -0.10, 0.15])
LAYER_DZ = 2 * BOX_HALF_Z

# rim grasp ON the front wall's centre plane, near the top edge: the
# closed fingers straddle the 8mm panel (inner finger inside the cavity,
# outer finger on the outside face). The v2 offset floated the grip
# 27mm OUTSIDE the wall, so the closed pinch hung in the air next to the
# box (owner-caught on the v3 smoke video).
_RIM = np.array([0.0, -(BOX_HALF_XY - WALL_HALF), BOX_HALF_Z - 0.017])

GRASP_TOL = 0.020
DESCENT_SPEED = 0.15          # single straight-descent cap for grasp and release (m/s)
PLACE_TOL = 0.035

# uniform traverse plane: the CARRIED BOX's bottom face must clear the
# top of a full-height tower (the first-cut plane only cleared the grasp
# point; measured 34mm of carried-box interpenetration on lateral
# carries, owner-caught). The carried box centre rides _RIM[2] below the
# grasp point.
_TOWER_TOP = BZ0 + (MAX_LAYERS - 1) * LAYER_DZ + BOX_HALF_Z
_CARRY_CLEAR = 0.04
_PLANE_Z = _TOWER_TOP + _CARRY_CLEAR + _RIM[2] + BOX_HALF_Z


# ---------------------------------------------------- per-episode geometry
# The scene jitter (2026-09-20) is COMMON MODE on both planes: the kit is
# one rigid unit that translates by (tx, ty) and scales uniformly by
# `scale`. Nothing inside the kit moves relative to anything else, so the
# flush row stays flush at every draw -- the column gap is scale * 4mm,
# which never closes -- and the whole interpenetration question the
# earlier per-cell scheme raised (measured 0.631mm at +-1.5mm per cell,
# against 0.000mm unjittered) disappears by construction rather than by
# budget. Everything the kit is made of scales together: pitch, box
# half-extents, panel thickness, layer spacing, rim grasp height and the
# traverse plane. Everything the ROBOT is made of does not: the finger
# width, the grasp/place tolerances, the carry corridor clamp and the
# reach annulus are fixed, which is what bounds the scale range.
@dataclass(frozen=True)
class Geom:
    """One episode's kit geometry. ``Geom`` is the unjittered kit, so
    every default argument below reproduces the pre-jitter render."""

    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0

    @property
    def half_xy(self) -> float:
        return self.scale * BOX_HALF_XY

    @property
    def half_z(self) -> float:
        return self.scale * BOX_HALF_Z

    @property
    def wall(self) -> float:
        return self.scale * WALL_HALF

    @property
    def pitch(self) -> float:
        return self.scale * PITCH

    @property
    def gap(self) -> float:
        """Edge-to-edge clearance between neighbouring columns."""
        return self.pitch - 2 * self.half_xy

    @property
    def row_y(self) -> float:
        return ROW_Y + self.ty

    @property
    def bz0(self) -> float:
        # the bottom panel still sits in the rug at any scale
        return self.half_z + 0.012

    @property
    def layer_dz(self) -> float:
        return 2 * self.half_z

    @property
    def rim(self) -> np.ndarray:
        # the wall the fingers straddle scales with the box; the 17mm
        # inset below the top edge is FINGER geometry and does not
        return np.array([0.0, -(self.half_xy - self.wall),
                         self.half_z - 0.017])

    @property
    def plane_z(self) -> float:
        tower_top = self.bz0 + (MAX_LAYERS - 1) * self.layer_dz + self.half_z
        return tower_top + _CARRY_CLEAR + self.rim[2] + self.half_z


BASE_GEOM = Geom()


def geom_for(transform: Any = None) -> Geom:
    """(scale, tx, ty) as the scene spec carries it -> Geom. ``None`` is
    the unjittered kit."""
    if transform is None:
        return BASE_GEOM
    if isinstance(transform, Geom):
        return transform
    scale, tx, ty = transform
    return Geom(float(scale), float(tx), float(ty))


def _cell_world(col: int, layer: int, cols: int = COLS,
                geom: Geom = BASE_GEOM) -> np.ndarray:
    """World pose of grid cell (col, layer). ``cols`` is the episode's own
    column count -- the row stays centred on the robot for both the hard
    five-column and the easy three-column scene -- and ``geom`` is the
    episode's own rigid transform, recovered from the scene spec by the
    caller (this module never draws it). The kit scales about the row's
    centre line in x and about the floor in z, so a scaled kit still
    stands on the rug."""
    return np.array([(col - (cols - 1) / 2.0) * geom.pitch + geom.tx,
                     geom.row_y,
                     geom.bz0 + layer * geom.layer_dz])


def _reach_ok(p: np.ndarray) -> bool:
    return 0.30 < float(np.linalg.norm(p - BASE)) < 0.79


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


def _make_R(z_hint, y_hint) -> np.ndarray:
    z = np.asarray(z_hint, float)
    z = z / np.linalg.norm(z)
    x = np.cross(np.asarray(y_hint, float), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _rotate_z90(R: np.ndarray) -> np.ndarray:
    """Fingers close along the wall's NORMAL, not parallel to its face
    (the measured grasp-orientation fix)."""
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    return np.column_stack([y, -x, z])


def _panda_xml(base_pos, base_yaw: float = 0.0) -> tuple[str, str]:
    import xml.etree.ElementTree as ET

    rs = _robosuite_assets_root()
    rt = ET.parse(rs / "robots" / "panda" / "robot.xml").getroot()
    _absify(rt, rs / "robots" / "panda")
    gr = ET.parse(rs / "grippers" / "panda_gripper.xml").getroot()
    _absify(gr, rs / "grippers")
    # keep VISUAL geoms only (group 1, textured): robosuite XMLs carry the
    # grey group-0 collision meshes too, and rendering both z-fights into
    # a mottled arm (owner-caught). The rig is kinematic -- the arm needs
    # no collision geometry.
    for tree in (rt, gr):
        for parent in tree.iter():
            for geom in list(parent.findall("geom")):
                if geom.get("group") != "1":
                    parent.remove(geom)
    assets = ""
    for el in rt.findall("asset"):
        assets += "".join(ET.tostring(c, encoding="unicode") for c in el)
    for el in gr.findall("asset"):
        assets += "".join(ET.tostring(c, encoding="unicode") for c in el)
    robot_body = rt.find("worldbody")[0]
    hand = next(b for b in robot_body.iter("body") if b.get("name") == "right_hand")
    grip_body = gr.find("worldbody")[0]
    hand.append(grip_body)
    body = ET.tostring(robot_body, encoding="unicode")
    q = (math.cos(base_yaw / 2), 0, 0, math.sin(base_yaw / 2))
    wrapped = (
        f'<body name="panda_root" pos="{base_pos[0]} {base_pos[1]} {base_pos[2]}" '
        f'quat="{q[0]} {q[1]} {q[2]} {q[3]}">{body}</body>'
    )
    return assets, wrapped


def _room_xml(cam_xml: str) -> str:
    # floor scene: rug under the work area, no platform, no pedestal --
    # the arm sits on a thin round base plate like a real floor unit
    return f"""
    <geom name="floor" type="plane" size="6 6 0.1" rgba="0.72 0.62 0.50 1"/>
    <geom type="box" size="3 0.05 1.4" pos="0 1.05 1.4" rgba="0.82 0.78 0.70 1"/>
    <geom type="box" size="0.05 2.5 1.4" pos="-2.0 -0.95 1.4" rgba="0.86 0.83 0.77 1"/>
    <geom type="box" size="0.5 0.012 0.35" pos="-1.2 0.995 1.6" rgba="0.95 0.95 0.97 1"/>
    <geom type="box" size="0.52 0.010 0.37" pos="-1.2 1.005 1.6" rgba="0.35 0.30 0.25 1"/>
    <geom type="cylinder" size="1.15 0.005" pos="0 0.3 0.005" rgba="0.55 0.58 0.52 1"/>
    <geom type="cylinder" size="0.16 0.075" pos="0 -0.10 0.075" rgba="0.42 0.42 0.46 1"/>
    {cam_xml}
    """


def _cam_xml(pos, lookat, fovy: float = 46.0) -> str:
    pos = np.asarray(pos, float)
    z = pos - np.asarray(lookat, float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return (
        f'<camera name="maincam" pos="{pos[0]} {pos[1]} {pos[2]}" fovy="{fovy}" '
        f'xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}"/>'
    )


def _box_body(name: str, rgba: str, geom: Geom = BASE_GEOM) -> str:
    """Open rectangular container as five flat panels -- procedural
    primitives sized to the validated concept scale, times the episode's
    uniform scale."""
    hx, hy, hz, w = geom.half_xy, geom.half_xy, geom.half_z, geom.wall
    geoms = [
        f'<geom type="box" size="{hx} {hy} {w}" pos="0 0 {-hz + w:.4f}" rgba="{rgba}"/>',
        f'<geom type="box" size="{w} {hy} {hz}" pos="{-hx + w:.4f} 0 0" rgba="{rgba}"/>',
        f'<geom type="box" size="{w} {hy} {hz}" pos="{hx - w:.4f} 0 0" rgba="{rgba}"/>',
        f'<geom type="box" size="{hx} {w} {hz}" pos="0 {-hy + w:.4f} 0" rgba="{rgba}"/>',
        f'<geom type="box" size="{hx} {w} {hz}" pos="0 {hy - w:.4f} 0" rgba="{rgba}"/>',
    ]
    return f'<body name="{name}" mocap="true" pos="0 0 0">{"".join(geoms)}</body>'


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


class _Rig:
    """Kinematic DLS-IK puppet with home_families ik_step SEMANTICS: the
    rate-limit reference is the joint state captured BEFORE the solver
    iterations. (The v1 port captured it after, which silently disabled
    rate limiting's anchor and left the arm hundreds of millimetres from
    every waypoint; measured.)"""

    NEUTRAL = np.array([0.0, -0.35, 0.0, -2.1, 0.0, 1.75, 0.785])

    def __init__(self, xml: str) -> None:
        mujoco = _mujoco()
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.jids = [
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
            for i in range(1, 8)
        ]
        self.qadr = [self.m.jnt_qposadr[j] for j in self.jids]
        self.dadr = [self.m.jnt_dofadr[j] for j in self.jids]
        for a, v in zip(self.qadr, self.NEUTRAL):
            self.d.qpos[a] = v
        for fj, v in (("finger_joint1", 0.04), ("finger_joint2", -0.04)):
            j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, fj)
            if j >= 0:
                self.d.qpos[self.m.jnt_qposadr[j]] = v
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
        self.m.site_rgba[:, 3] = 0.0
        mujoco.mj_forward(self.m, self.d)
        # The first control sample needs a measured previous configuration.
        # Previously an initial hold populated this anchor; starting motion
        # directly must preserve its first achieved joint displacement too.
        self._q_last = np.asarray([self.d.qpos[a] for a in self.qadr]).copy()
        self._dq_prev = np.zeros(7)
        self.frames: list[np.ndarray] = []
        self.renderer = mujoco.Renderer(self.m, FRAME_H, FRAME_W)

    def ee(self) -> np.ndarray:
        return self.d.site_xpos[self.sid].copy()

    ACCEL = 0.012                 # joint acceleration clamp, rad/frame^2

    def ik_step(self, target, zdes=None, Rdes=None, iters=20, rate=0.045,
                ns_gain=0.20, feedforward=None) -> None:
        """One control frame toward `target`.

        Default (`feedforward=None`; every primitive of the demo renderer
        and the oracle): the joint step is the full IK error, rate- and
        acceleration-clamped -- a dead-beat demand under an acceleration
        clamp, so whenever the arm lags a target that then stops it
        overshoots and rings (the primitives avoid it with min-jerk
        targets and brake).

        `feedforward` (metres, the target's displacement this frame; the
        raw-OSC setpoint tracker of the arm execution backend, same rule as
        bookcase_shelves.render._Rig.ik_step): the joint step is the
        feed-forward J+ @ feedforward plus a feedback term on the remaining
        IK error capped per joint at the discrete stop-safe speed
        -A/2 + sqrt(A^2/4 + 2 A |err|), so no joint moves faster than it
        can still stop on its IK goal. Same solver, same rate/acceleration
        clamps, same joint-limit braking rule."""
        mujoco = _mujoco()
        q0 = np.array([self.d.qpos[a] for a in self.qadr])
        ff = None
        if feedforward is not None:
            ff = self._feedforward_dq(feedforward, zdes=zdes, Rdes=Rdes)
        for _ in range(iters):
            mujoco.mj_forward(self.m, self.d)
            p = self.d.site_xpos[self.sid]
            R = self.d.site_xmat[self.sid].reshape(3, 3)
            ep = np.asarray(target) - p
            rows = [ep]
            jacp = np.zeros((3, self.m.nv))
            jacr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.sid)
            J = jacp[:, self.dadr]
            if Rdes is not None:
                er = 0.3 * (
                    np.cross(R[:, 0], Rdes[:, 0])
                    + np.cross(R[:, 1], Rdes[:, 1])
                    + np.cross(R[:, 2], Rdes[:, 2])
                )
                rows.append(er)
                J = np.vstack([J, 0.6 * jacr[:, self.dadr]])
            elif zdes is not None:
                zc = R[:, 2]
                er = 0.6 * np.cross(zc, np.asarray(zdes) / np.linalg.norm(zdes))
                rows.append(er)
                J = np.vstack([J, 0.6 * jacr[:, self.dadr]])
            err = np.concatenate(rows)
            if np.linalg.norm(err[:3]) < 5e-4 and (
                len(err) == 3 or np.linalg.norm(err[3:]) < 4e-3
            ):
                break
            JJt_inv = np.linalg.solve(
                J @ J.T + 3e-3 * np.eye(J.shape[0]), np.eye(J.shape[0]))
            Jpinv = J.T @ JJt_inv
            dq = Jpinv @ err
            q = np.array([self.d.qpos[a] for a in self.qadr])
            dq_null = (np.eye(7) - Jpinv @ J) @ (ns_gain * (self.NEUTRAL - q))
            dq = np.clip(dq + dq_null, -0.08, 0.08)
            for k, a in enumerate(self.qadr):
                lo, hi = self.m.jnt_range[self.jids[k]]
                self.d.qpos[a] = np.clip(self.d.qpos[a] + dq[k], lo, hi)
        qf = np.array([self.d.qpos[a] for a in self.qadr])
        A = self.ACCEL
        if ff is None:
            dq_f = np.clip(qf - q0, -rate, rate)
        else:
            err = (qf - q0) - ff
            stop_safe = -A / 2 + np.sqrt(A * A / 4 + 2 * A * np.abs(err))
            dq_f = np.clip(ff + np.sign(err) * np.minimum(np.abs(err), stop_safe),
                           -rate, rate)
        if not hasattr(self, "_dq_prev"):
            self._dq_prev = np.zeros(7)
        # joint-limit braking-distance rule: speed toward a limit is
        # capped at sqrt(2*A*room), so the acceleration clamp can always
        # stop the joint before the range clip truncates it. (Without
        # this, joint7 sailed past its limit under the rate clamp and
        # the clip snapped it back: 0.041 rad/frame^2 spikes on 97/303
        # floor-scene episodes, all on tall-left-tower wrist swings.)
        dq_f = np.clip(dq_f, self._dq_prev - A, self._dq_prev + A)
        # the limit cap is applied LAST, as a hard constraint: applied
        # before the acceleration clamp it gets overridden and never
        # actually engages (measured). By induction the cap itself never
        # cuts more than A per frame: if the previous speed obeyed
        # sqrt(2*A*room_prev), the braking lemma gives cap_now >= prev-A.
        # discrete-safe braking cap: v = -A/2 + sqrt(A^2/4 + 2*A*room)
        # (exact triangular-deceleration bound; the continuous
        # sqrt(2*A*room) exceeds the room itself once room < 2A and lets
        # a joint jump into the clipped margin in one frame -- measured)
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

    def _feedforward_dq(self, dpos, zdes=None, Rdes=None) -> np.ndarray:
        """Joint velocity realising EE displacement `dpos` at the current
        posture with no orientation change (the solver's damped
        pseudo-inverse and row weights)."""
        mujoco = _mujoco()
        mujoco.mj_forward(self.m, self.d)
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.sid)
        J = jacp[:, self.dadr]
        rhs = [np.asarray(dpos, float).reshape(3)]
        if Rdes is not None or zdes is not None:
            J = np.vstack([J, 0.6 * jacr[:, self.dadr]])
            rhs.append(np.zeros(3))
        Jpinv = J.T @ np.linalg.solve(
            J @ J.T + 3e-3 * np.eye(J.shape[0]), np.eye(J.shape[0]))
        return Jpinv @ np.concatenate(rhs)

    # While a carried box enters or leaves a slot, the arm's IK tracking
    # error at the reach edge can be tens of mm -- rigidly riding ee+off
    # dragged the box 44.5mm through the neighbouring tower (and 15mm
    # into the platform) on every empty-c0 placement, measured. Object
    # legality beats rigid attachment (the desk_lamp barrier rule): inside a
    # slot corridor the carried box is clamped to the vertical channel
    # above its cell; the seat slide already decouples box from hand
    # at release, this applies the same principle on the way in and out.
    carry_clamp: tuple | None = None

    def _carried_pos(self, eff) -> np.ndarray:
        pos = self.ee() + np.asarray(eff, float)
        if self.carry_clamp is not None:
            anchor, dx, dy = self.carry_clamp
            pos = pos.copy()
            pos[0] = anchor[0] + np.clip(pos[0] - anchor[0], -dx, dx)
            pos[1] = anchor[1] + np.clip(pos[1] - anchor[1], -dy, dy)
            pos[2] = max(pos[2], anchor[2])
        return pos

    def set_mocap(self, name: str, pos=None, quat=None) -> None:
        mujoco = _mujoco()
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        mid = self.m.body_mocapid[b]
        if pos is not None:
            self.d.mocap_pos[mid] = pos
        if quat is not None:
            self.d.mocap_quat[mid] = quat

    def get_mocap(self, name: str) -> np.ndarray:
        mujoco = _mujoco()
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        return self.d.mocap_pos[self.m.body_mocapid[b]].copy()

    def fingers(self, width: float, seconds: float = 0.3) -> None:
        mujoco = _mujoco()
        ids = []
        for fj, sign in (("finger_joint1", 1), ("finger_joint2", -1)):
            j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, fj)
            ids.append((self.m.jnt_qposadr[j], sign))
        cur = [self.d.qpos[a] for a, _ in ids]
        tgt = [sign * width / 2 for _, sign in ids]
        n = max(2, int(seconds * FPS))
        for i in range(n):
            before = getattr(self, "before_control_step", None)
            if before is not None:
                before()
            t = (i + 1) / n
            for (a, _), c0, c1 in zip(ids, cur, tgt):
                self.d.qpos[a] = c0 + (c1 - c0) * t
            mujoco.mj_forward(self.m, self.d)
            self.snap()

    def brake(self, max_frames: int = 10, carry=None, carry_off=None) -> None:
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
            if carry:
                self.set_mocap(carry, pos=self._carried_pos(carry_off))
            self.snap()

    def _track_step(self) -> None:
        cur = np.array([self.d.qpos[a] for a in self.qadr])
        if hasattr(self, "_q_last"):
            self._dq_prev = cur - self._q_last
        self._q_last = cur

    def snap(self) -> None:
        self._track_step()
        # forward BEFORE rendering: set_mocap only writes the mocap
        # target, and the renderer reads body poses from the last
        # mj_forward -- without this the initial box placement rendered
        # as an empty scene until the first ik_step (owner-caught), the
        # seat slide rendered frozen, and carried boxes lagged a frame.
        _mujoco().mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="maincam")
        self.frames.append(self.renderer.render().copy())

    @staticmethod
    def _slerp_R(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
        """Geodesic interpolation between rotation matrices (Rodrigues).
        Passing the FULL Rdes from frame one makes the solver's
        orientation term spin the wrist at the rate clamp for the whole
        error angle -- measured as a 40-frame saturation run on the first
        approach. Interpolating the orientation target with the same
        min-jerk s-curve as the position removes it."""
        Rrel = R0.T @ R1
        cosang = (float(np.trace(Rrel)) - 1.0) / 2.0
        angle = float(np.arccos(np.clip(cosang, -1.0, 1.0)))
        if angle < 1e-8:
            return R1
        axis = np.array([
            Rrel[2, 1] - Rrel[1, 2],
            Rrel[0, 2] - Rrel[2, 0],
            Rrel[1, 0] - Rrel[0, 1],
        ]) / (2.0 * math.sin(angle))
        a = angle * s
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        Rs = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)
        return R0 @ Rs

    def move(self, target, zdes=None, Rdes=None, seconds=1.0, carry=None,
             carry_off=(0, 0, -0.06), carry_seat=None, stop=True) -> None:
        p0 = self.ee().copy()
        R0 = self.d.site_xmat[self.sid].reshape(3, 3).copy()
        z0 = R0[:, 2].copy()
        target = np.asarray(target, float)
        n = max(2, int(seconds * FPS))
        for i in range(n):
            t = (i + 1) / n
            s = 10 * t**3 - 15 * t**4 + 6 * t**5
            zt = None
            Rt = None
            if Rdes is not None:
                Rt = self._slerp_R(R0, np.asarray(Rdes, float), s)
            elif zdes is not None:
                zt = (1 - s) * z0 + s * np.asarray(zdes, float)
                zt = zt / np.linalg.norm(zt)
            self.ik_step(p0 + (target - p0) * s, zdes=zt, Rdes=Rt)
            if carry:
                if carry_seat is not None:
                    off0, off1 = carry_seat
                    w = min(1.0, t / 0.9)
                    eff = np.asarray(off0) + (np.asarray(off1) - np.asarray(off0)) * w
                else:
                    eff = np.asarray(carry_off)
                self.set_mocap(carry, pos=self._carried_pos(eff))
            self.snap()
        if not stop:
            return
        if carry:
            eff_end = np.asarray(carry_off if carry_seat is None else carry_seat[1])
            self.brake(carry=carry, carry_off=eff_end)
        else:
            self.brake()

    def seat(self, name: str, dest, seconds: float = 0.35) -> None:
        """Slide a released box from wherever the converged carry left it
        to its exact seat: the visible residual is the place tolerance
        (< PLACE_TOL), animated instead of teleported (contract rule;
        v2's set_mocap pop measured up to 57mm in a single frame)."""
        start = self.get_mocap(name)
        dest = np.asarray(dest, float)
        n = max(2, int(seconds * FPS))
        for i in range(n):
            before = getattr(self, "before_control_step", None)
            if before is not None:
                before()
            t = (i + 1) / n
            s = t * t * (3 - 2 * t)
            self.set_mocap(name, pos=start + (dest - start) * s)
            self.snap()

    def hold(self, seconds: float) -> None:
        for _ in range(int(seconds * FPS)):
            self.snap()

    def close(self) -> None:
        self.renderer.close()


def _initial_layout(initial_heights: tuple[int, ...]) -> dict[str, tuple[int, int]]:
    """box name -> (col, layer): box0.. fill the occupied cells in
    (column, layer) order, matching common.initial_cell_assignment."""
    cells = [
        (col, layer)
        for col in range(len(initial_heights))
        for layer in range(initial_heights[col])
    ]
    return {f"box{k}": cell for k, cell in enumerate(cells)}


# (pos, lookat, fovy) of the room camera; module constant so the a3/a2h
# demonstrators (demonstrators.py) can project without compiling the room
CAMERA = ((0.68, -0.52, 0.78), (0.02, 0.40, 0.16), 52)


def _build_scene(n_box: int, geom: Geom = BASE_GEOM) -> str:
    rgbas = ["0.58 0.69 0.83 1" if k % 2 == 0 else "0.68 0.77 0.87 1"
             for k in range(n_box)]
    boxes = "".join(_box_body(f"box{k}", rgbas[k], geom) for k in range(n_box))
    pa, pb = _panda_xml(tuple(BASE), base_yaw=math.radians(90))
    # box-dominant, elevated right-front framing (owner direction, four
    # rounds): high enough that the sightline to the far-left column
    # passes OVER the arm (a lower right-front view hid c0 behind the
    # body; frontal views are worse -- the arm stands between camera and
    # row). The arm may crop; the five columns and the carried box at
    # plane height stay visible.
    cam = _cam_xml(CAMERA[0], CAMERA[1], fovy=CAMERA[2])
    body = _room_xml(cam) + pb + boxes
    return _scene_xml(pa, body)


def _secs(rig: _Rig, target, v: float = 0.25, floor: float = 0.45,
          Rdes=None, omega: float = 0.7) -> float:
    """Duration scaled to travel distance AND wrist rotation: a fixed
    duration lets long segments saturate the 0.045 rad/frame joint rate
    clamp, and the clamp entry/exit reads as jitter (owner-observed on
    the long early travels -- the first approach also swings the wrist
    from NEUTRAL to the pinch pose, which alone saturated 113 frames).
    v=0.25 m/s and omega=0.7 rad/s keep the min-jerk peak (~1.9x average)
    under the clamp."""
    dist = float(np.linalg.norm(np.asarray(target, float) - rig.ee()))
    seconds = max(floor, dist / v)
    if Rdes is not None:
        R = rig.d.site_xmat[rig.sid].reshape(3, 3)
        cosang = (float(np.trace(R.T @ np.asarray(Rdes, float))) - 1.0) / 2.0
        angle = float(np.arccos(np.clip(cosang, -1.0, 1.0)))
        seconds = max(seconds, angle / omega)
    return seconds


def _approach(rig: _Rig, target: np.ndarray, R_pinch: np.ndarray,
              seconds: float, tol: float, carry=None, carry_off=None) -> None:
    """Proportional landing: full-error ik_step every frame IS a damped
    P controller -- rate-clamped (~constant speed) while far, error-driven
    exponential deceleration when close, so it lands without overshoot.
    The reversal the owner saw came from the min-jerk move that ENDED at
    the target: its end brake carried the residual velocity through the
    target and the settle pulled back. (A capped-step glide variant was
    tried first and rejected: small commanded steps stall against the
    null-space pull at the reach edge, and with the pull released the
    posture drifts -- measured 19/303 failures and 68mm p90 wander.)"""
    target = np.asarray(target, float)
    for _ in range(int(seconds * FPS)):
        rig.ik_step(target, Rdes=R_pinch)
        if carry:
            rig.set_mocap(carry, pos=rig._carried_pos(carry_off))
        rig.snap()
        if float(np.linalg.norm(rig.ee() - target)) < 0.5 * tol:
            break
    rig.brake(carry=carry, carry_off=carry_off)


def _converge(rig: _Rig, target: np.ndarray, R_pinch: np.ndarray, tol: float,
              label: str, carry=None, carry_off=None) -> None:
    """Approach the target (no-overshoot P landing); on a near-miss,
    lift and re-enter -- up to three attempts before raising."""
    _approach(rig, target, R_pinch, 1.5, tol, carry=carry, carry_off=carry_off)
    for _attempt in range(2):
        gap = float(np.linalg.norm(rig.ee() - target))
        if gap < tol:
            return
        rig.move(target + [0, 0, 0.12], Rdes=R_pinch, seconds=0.55,
                 carry=carry, carry_off=carry_off)
        _approach(rig, target, R_pinch, 2.2, tol, carry=carry,
                  carry_off=carry_off)
    gap = float(np.linalg.norm(rig.ee() - target))
    if gap >= tol:
        raise RuntimeError(
            f"box_modules v3 render: {label} did not converge "
            f"({gap * 1000:.1f} mm)")



@dataclass(frozen=True)
class KeyPose:
    """Shared-planner key; the executing rig remains kinematic.

    Clearance keys pass through; grasps, releases and final rest stop.
    """
    position: np.ndarray
    rotation: np.ndarray
    stop: bool = False
    event: str | None = None
    speed: float = 0.40
    tolerance: float | None = None
    approach: bool = False
    configuration: np.ndarray | None = None


def execute_keyposes(rig: _Rig, keys: list[KeyPose], *, carry=None,
                     carry_off=None, carry_seat=None, carry_clamps=None) -> None:
    """Shared scratch mink IK and TOPP-RA timing; native rig stays kinematic."""
    from .solver_motion import execute_joint_keyposes

    def carried(index, fraction):
        if carry_clamps is not None:
            rig.carry_clamp = carry_clamps[index]
        if carry:
            offset = carry_off
            if carry_seat is not None and index == 0:
                initial, final = carry_seat
                weight = min(1., fraction / .9)
                offset = np.asarray(initial) + (np.asarray(final) - initial) * weight
            rig.set_mocap(carry, pos=rig._carried_pos(offset))

    fixed_rest = any(key.configuration is not None for key in keys)
    if fixed_rest and carry is not None:
        raise ValueError("fixed rest configuration cannot carry a box")
    execute_joint_keyposes(rig, keys, on_sample=carried, allow_fixed_rest=fixed_rest)
    for key in keys[-1:]:
        if key.tolerance is not None and np.linalg.norm(rig.ee() - key.position) >= key.tolerance:
            raise RuntimeError(f"box shared-solver {key.event} did not reach its tolerance")


PARK = np.array([0.35, 0.05, 0.95])  # historical tool goal; rest is fixed in joint space
# Known clear native end pose from the pre-solver hard seed-12000 sibling 1.
# A Cartesian target alone leaves the redundant elbow branch unspecified.
REST_Q = np.array([-0.4505114296173148, -0.16572984366356394,
                   -0.66129030042267, -0.9549606783067874,
                   0.11473100745773994, 0.9322383615735899,
                   1.3195590021437567])


def departure_keyposes(rig: _Rig, R_pinch: np.ndarray, geom: Geom) -> list[KeyPose]:
    """A measured vertical departure, blended into the next free transit."""
    current = rig.ee().copy()
    if current[2] >= geom.plane_z - .002:
        return []
    return [KeyPose(np.array([current[0], current[1], geom.plane_z]), R_pinch)]


def rest_keypose(rig: _Rig) -> KeyPose:
    """Declare the fixed clear branch by its actual native FK pose."""
    mujoco = _mujoco()
    scratch = mujoco.MjData(rig.m)
    scratch.qpos[:] = rig.d.qpos
    scratch.mocap_pos[:] = rig.d.mocap_pos
    scratch.mocap_quat[:] = rig.d.mocap_quat
    scratch.qpos[rig.qadr] = REST_Q
    mujoco.mj_forward(rig.m, scratch)
    return KeyPose(scratch.site_xpos[rig.sid].copy(),
                   scratch.site_xmat[rig.sid].reshape(3, 3).copy(),
                   stop=True, event="rest", configuration=REST_Q.copy())


def finish_oracle(rig: _Rig, R_pinch: np.ndarray, geom: Geom = BASE_GEOM) -> None:
    """Plan to a fixed clear elbow branch, then retain the final witness."""
    execute_keyposes(rig, departure_keyposes(rig, R_pinch, geom) + [rest_keypose(rig)])
    rig.hold(0.5)


def execute_pick(rig: _Rig, name: str, R_pinch: np.ndarray,
                 geom: Geom = BASE_GEOM):
    """Validated approach-converge-pinch of resting box `name`.
    Returns (src_world, off, off0) for the matching execute_place.
    Shared verbatim by render_shape and the arm execution backend env."""
    src_world = rig.get_mocap(name)
    grasp = src_world + geom.rim
    off = src_world - grasp
    entry = np.array([grasp[0], grasp[1], geom.plane_z])
    # Decisive approach: transit to the
    # pre-grasp pose straight above the rim and stop there, then ONE descent
    # (a single joint-space segment between the two solved poses, so TOPP-RA
    # gives one accelerate-cruise-decelerate profile; the 2 mm Cartesian line
    # nodes made the tool crawl while the joints caught up) to the exact grasp
    # pose, one close, lift.
    # (The former pass-through entry and +12 mm keys made the tool slow down
    # and re-accelerate three times on the way in.)
    execute_keyposes(rig, departure_keyposes(rig, R_pinch, geom) + [
        KeyPose(entry, R_pinch, stop=True, event=f"{name} pre-grasp"),
    ])
    execute_keyposes(rig, [
        KeyPose(grasp, R_pinch, stop=True, event=f"{name} grasp",
                speed=DESCENT_SPEED, tolerance=GRASP_TOL),
    ])
    rig.fingers(0.013)
    off0 = rig.get_mocap(name) - rig.ee()
    return src_world, off, off0


def execute_place(rig: _Rig, name: str, dest, R_pinch: np.ndarray,
                  src_world, off, off0, geom: Geom = BASE_GEOM) -> None:
    """Validated lift-carry-descend-seat-release of held box `name`
    into cell centre `dest`. Shared verbatim (see execute_pick)."""
    dest = np.asarray(dest, float)
    dest_grasp = dest + geom.rim
    grasp = src_world + geom.rim
    lift = np.array([grasp[0], grasp[1], geom.plane_z])
    over = np.array([dest_grasp[0], dest_grasp[1], geom.plane_z])
    # Lift straight up, carry to the pose straight above the destination and
    # stop, then ONE straight descent to the exact release pose (see above).
    execute_keyposes(rig, [
        KeyPose(lift, R_pinch, speed=0.40),
        KeyPose(over, R_pinch, speed=0.40, stop=True, event=f"{name} pre-place"),
    ], carry=name, carry_off=off, carry_seat=(off0, off),
       carry_clamps=[(src_world, 0.003, 0.010), None])
    execute_keyposes(rig, [
        KeyPose(dest_grasp, R_pinch, stop=True, event=f"{name} release",
                speed=DESCENT_SPEED, tolerance=PLACE_TOL),
    ], carry=name, carry_off=off, carry_clamps=[(dest, 0.003, 0.010)])
    rig.seat(name, dest)
    rig.carry_clamp = None
    rig.fingers(0.08, seconds=0.25)
    # The next grasp/rest batches the vertical departure with its transit.


def execute_move(rig: _Rig, name: str, dest, R_pinch: np.ndarray,
                 geom: Geom = BASE_GEOM) -> None:
    """One validated pick-carry-seat (execute_pick + execute_place)."""
    src_world, off, off0 = execute_pick(rig, name, R_pinch, geom)
    execute_place(rig, name, dest, R_pinch, src_world, off, off0, geom)


def render_shape(initial_heights, target_cells: list[str], *, seed: int = 0,
                 goal_image_only: bool = False,
                 transform: Any = None) -> np.ndarray:
    del seed  # the geometry is the episode's own (transform); the seed
              # stays for interface parity
    geom = geom_for(transform)
    initial = tuple(int(h) for h in initial_heights)
    # the profile itself declares the grid: length = columns, sum = boxes
    grid = grid_of_heights(initial)
    cols = grid.cols
    if not valid_heights(initial, grid):
        raise ValueError("box_modules v3 render: invalid initial profile")
    target = heights_of(target_cells, cols)
    moves = rearrange_moves(initial, target, grid)
    for src, sl, dst, dl in moves:
        for point in (
            _cell_world(src, sl, cols, geom) + geom.rim,
            _cell_world(dst, dl, cols, geom) + geom.rim,
        ):
            if not _reach_ok(point):
                raise ValueError(
                    f"box_modules v3: waypoint out of reach at {point}")
    n_box = grid.box_count
    layout = _initial_layout(initial)
    at_cell = {cell: name for name, cell in layout.items()}
    rig = _Rig(_build_scene(n_box, geom))
    try:
        for name, (col, layer) in layout.items():
            rig.set_mocap(name, pos=_cell_world(col, layer, cols, geom),
                          quat=(1, 0, 0, 0))
        R_pinch = _rotate_z90(_make_R((0, 0.22, -1), (0, 1, 0)))
        for src, sl, dst, dl in moves:
            name = at_cell.pop((src, sl))
            execute_move(rig, name, _cell_world(dst, dl, cols, geom),
                         R_pinch, geom)
        finish_oracle(rig, R_pinch, geom)
        if goal_image_only:
            return np.asarray(rig.frames[-1])[None]
        return np.asarray(rig.frames, dtype=np.uint8)
    finally:
        rig.close()


def render_test(initial_heights=(3, 3, 2, 1, 1), transform: Any = None) -> np.ndarray:
    """A single still of the start scene: ten boxes stacked in the initial
    profile."""
    mujoco = _mujoco()
    initial = tuple(int(h) for h in initial_heights)
    grid = grid_of_heights(initial)
    if not valid_heights(initial, grid):
        raise ValueError("box_modules v3 render_test: invalid profile")
    geom = geom_for(transform)
    rig = _Rig(_build_scene(grid.box_count, geom))
    try:
        for name, (col, layer) in _initial_layout(initial).items():
            rig.set_mocap(
                name,
                pos=_cell_world(col, layer, grid.cols, geom),
                quat=(1, 0, 0, 0),
            )
        mujoco.mj_forward(rig.m, rig.d)
        rig.snap()
        return np.asarray(rig.frames[-1])
    finally:
        rig.close()


__all__ = ["BASE_GEOM", "FPS", "Geom", "execute_move", "execute_pick",
           "execute_place", "geom_for", "render_test", "render_shape"]

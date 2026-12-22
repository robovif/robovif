"""Realistic room render for bookcase_shelves v2: a FLOOR scene -- a
floor-standing two-column bookcase with misaligned slot rows, a pile of
three shelf boards flat on the rug beside a floor-mounted Panda on a
squat base -- driven by the box_modules v3 contract rig (kinematic DLS-IK
puppet; mocap-carried shelves; no contact physics for motion, but full
contact GEOMETRY for the audit). Same split-scoring-from-rendering
architecture as v1: this module owns rendering, common.py owns
scoring, both driven by one semantic target (a set of slot ids).

v2 keeps v1's family semantics unchanged (boards are taken from the pile
and seated into 2-3 of 8 slots) and replaces the engineering:

- floor scene instead of platform + side table (the owner's furniture
  family direction: "arm and objects on the floor"), white visual-only
  arm (group-1 geoms rendered; group-0 collision meshes kept for the
  audit but hidden from the camera -- rendering both z-fights into a
  mottled arm, measured on box_modules);
- the box_modules v3 rig: rate limit anchored before the solver
  iterations, 0.012 rad/frame^2 joint acceleration clamp, joint-limit
  braking rule, orientation SLERP, every settle ends in a brake ramp;
- no teleports: v1 popped the shelf onto its seat with set_mocap after
  the insertion settle; v2 SLIDES the residual (seat) and asserts the
  insertion converged (< PLACE_TOL) before releasing;
- corridor clamp while a carried shelf is inside the case: object
  legality beats rigid attachment (the desk_lamp barrier rule) -- the shelf is
  clamped to its slot's channel (x, z) during the straight +y insertion
  and the straight -y retract, so IK tracking error can never drag it
  through the divider or a neighbouring shelf;
- a contact audit hook on the rig (four classes: robot-vs-case,
  shelf-vs-case, shelf-vs-robot, robot self) so the 30-seed sweep can
  gate on measured penetration instead of eyeballing.

The v1 motion recipe survives because its three dead-ends were geometry,
not taste (see docs/tasks/bookcase_shelves.md): vertical tool, cup on the
shelf's top face 2cm from the NEAR edge; strictly y-monotone carries
(attach -> staging in front of the slot -> straight +y insertion);
recessed centre divider.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .common import parse_slot

# Repo convention: family packages must import without a
# MuJoCo runtime so config/video_instruction tooling works on render-less boxes.


def _mujoco() -> Any:
    return importlib.import_module("mujoco")


FPS = 20
FRAME_W, FRAME_H = 640, 512

# ---------------------------------------------------------------- case
SCALE = 0.55
HGT, DEP = 1.83 * SCALE, 0.368 * SCALE
PANEL_T = 0.018 * SCALE
BACK_T = 0.006 * SCALE
CASE_LIFT = 0.05                       # plinth height (the case stands on the floor)
COL_W = 0.24                           # inner width of each column
WID = 2 * COL_W + 3 * PANEL_T
CX, CY = 0.0, 0.31
SX = WID / 2 - PANEL_T / 2
FRONT_Y = CY - DEP / 2
BACK_Y = CY + DEP / 2
SIDE_HALF = (PANEL_T / 2, DEP / 2, HGT / 2)
TOPBOT_HALF = ((WID - 2 * PANEL_T) / 2, DEP / 2, PANEL_T / 2)
BACK_HALF = ((WID - 2 * PANEL_T) / 2, BACK_T / 2, (HGT - 2 * PANEL_T) / 2)
DIVIDER_SETBACK = 0.035
DIVIDER_HALF = (PANEL_T / 2, DEP / 2 - DIVIDER_SETBACK / 2, (HGT - 2 * PANEL_T) / 2)
SHELF_HALF = (COL_W / 2 - 0.008, DEP / 2 - 0.008, 0.015)
SHELF_SEATED_Y = FRONT_Y + SHELF_HALF[1]

# two columns, row heights misaligned by half a pitch
COL_X = {"l": -(COL_W + PANEL_T) / 2, "r": (COL_W + PANEL_T) / 2}
ROW_Z_BASE = {"l": [0.12, 0.27, 0.42, 0.57], "r": [0.195, 0.345, 0.495, 0.645]}
ROW_Z = {c: list(v) for c, v in ROW_Z_BASE.items()}   # per-scene (see apply_scene_seed)
# v3: every scene seed jitters each slot height independently by up to
# ROW_JITTER_M, so a policy cannot memorise absolute seat heights and must
# read the target slot from the image; the ordinal slot identity (1st..4th
# from the bottom) and the l/r half-pitch offset are unchanged (150 mm pitch,
# 30 mm boards, +-12 mm jitter keeps every corridor and the reach envelope).
ROW_JITTER_M = 0.012
_ACTIVE_SCENE_SEED: int | None = None


def row_z_for_seed(seed: int | None) -> dict[str, list[float]]:
    if seed is None:
        return {c: list(v) for c, v in ROW_Z_BASE.items()}
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    return {
        c: [float(z + rng.uniform(-ROW_JITTER_M, ROW_JITTER_M)) for z in v]
        for c, v in ROW_Z_BASE.items()
    }


def apply_scene_seed(seed: int | None) -> None:
    """Select the slot-height layout of scene `seed` (module state: one scene
    per process at a time, the renderer / arm-env convention)."""
    global _ACTIVE_SCENE_SEED
    _ACTIVE_SCENE_SEED = None if seed is None else int(seed)
    for c, v in row_z_for_seed(seed).items():
        ROW_Z[c][:] = v

GRIP_BACK = SHELF_HALF[1] - 0.02       # cup offset behind the shelf centre (near edge)

# ---------------------------------------------------------------- floor scene
# 0.15m squat base beside the case (the box_modules floor-unit choice: a
# literal z=0 root pushes wrist joints into their limits on high reaches).
# base set back to y=-0.32 (v1 sat at -0.24): the left column's staging
# points (x=-0.125, y=STAGE_Y) were only 27cm from the base axis, at the
# INNER edge of the workspace -- the elbow (joint4) folded onto its
# -3.07 rad limit during the l1 carry and the EE tracking error reached
# 174mm, bulging the carried shelf 40mm through the case front (frame-
# level diagnosis; speed and null-space gain made no difference). At
# -0.32 every staging point is >= 0.33m from the axis (asserted below).
BASE = np.array([0.0, -0.32, 0.15])
RUG_TOP = 0.010                        # rug disc spans z 0..0.010
PILE_C = (0.47, 0.01)                  # pile of boards flat on the rug
N_PILE = 3

ZDN = (0.0, 0.0, -1.0)
# EE y of the staging point in front of the case. The carried shelf's FAR
# edge sits GRIP_BACK + SHELF_HALF[1] = 0.166 ahead of the cup: v1's 0.05
# put that edge 7mm INSIDE the case front plane at staging, so the lateral
# IK lag of the stage approach pressed the shelf 4-10mm into the right
# side panel (measured with the explicit-distance audit; v1's contact
# audit could not see shelf-vs-case at all -- mocap and static geoms never
# reach the broadphase). At 0.0 the far edge clears the front by 43mm.
STAGE_Y = 0.0
GRASP_TOL = 0.020                      # cup-to-attach-point convergence (v1's 2cm gate)
PLACE_TOL = 0.025                      # insertion convergence before the seat slide
CORRIDOR_DX = 0.003                    # slot channel half-width for a carried shelf
CORRIDOR_DZ = 0.004


def _pile_center(k: int) -> np.ndarray:
    """Centre of pile shelf k (0=bottom .. N_PILE-1=top) on the rug."""
    return np.array([PILE_C[0], PILE_C[1], RUG_TOP + SHELF_HALF[2] * (2 * k + 1)])


def _slot_world(name: str) -> np.ndarray:
    column, row = parse_slot(name)
    return np.array([COL_X[column], SHELF_SEATED_Y, ROW_Z[column][row]])


def _attach_of(shelf_center: np.ndarray) -> np.ndarray:
    return shelf_center + np.array([0.0, -GRIP_BACK, SHELF_HALF[2] + 0.002])


def _reach_ok(p: np.ndarray) -> bool:
    return 0.30 < float(np.linalg.norm(np.asarray(p, float) - BASE)) < 0.79


# reach-envelope proof (module-load asserts, the v1 convention): every seat
# pose and every pile attach must be well inside the Panda's ~0.855m
# envelope (targets at the limit converge slowly and read as jitter)
for _c in COL_X:
    for _mission in ROW_Z[_c]:
        assert _reach_ok(_attach_of(np.array([COL_X[_c], SHELF_SEATED_Y, _mission]))), (_c, _mission)
for _k in range(N_PILE):
    assert _reach_ok(_attach_of(_pile_center(_k))), _k
# strict y-monotonicity of every carry: attach -> staging -> seat
assert _attach_of(_pile_center(0))[1] < STAGE_Y < SHELF_SEATED_Y - GRIP_BACK
# inner workspace edge: every staging point must sit >= 0.33m from the base
# (the elbow-limit failure above)
for _c in COL_X:
    for _mission in ROW_Z[_c]:
        _stage = np.array([COL_X[_c], STAGE_Y, _mission + SHELF_HALF[2] + 0.002])
        assert float(np.linalg.norm(_stage - BASE)) >= 0.33, (_c, _mission)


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
    """Panda with the gripper fingers replaced by a suction stick + cup.
    Both robosuite geom groups are kept: group 1 (textured visuals) is
    what the camera sees, group 0 (grey collision meshes) is hidden from
    the renderer (see _Rig) but feeds the contact audit."""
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
    eef.append(
        ET.fromstring(
            f'<geom type="cylinder" size="0.011 {gz/2 - 0.006:.4f}" pos="0 0 {-gz/2:.4f}" '
            f'rgba="0.25 0.26 0.30 1" group="1" contype="0" conaffinity="0"/>'
        )
    )
    eef.append(
        ET.fromstring(
            '<geom type="cylinder" size="0.024 0.006" pos="0 0 -0.005" '
            'rgba="0.85 0.60 0.20 1" group="1" contype="0" conaffinity="0"/>'
        )
    )
    hand.append(grip_body)
    body = ET.tostring(robot_body, encoding="unicode")
    q = (math.cos(base_yaw / 2), 0, 0, math.sin(base_yaw / 2))
    wrapped = (
        f'<body name="panda_root" pos="{base_pos[0]} {base_pos[1]} {base_pos[2]}" '
        f'quat="{q[0]} {q[1]} {q[2]} {q[3]}">{body}</body>'
    )
    return assets, wrapped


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


def _room_xml(cam: str, wall_y: float = 0.85) -> str:
    # scenery is group 2 (rendered, never collides): the audit only wants
    # case / shelf / robot contacts
    g = 'group="2" contype="0" conaffinity="0"'
    return f"""
    <geom name="floor" type="plane" size="6 6 0.1" rgba="0.72 0.62 0.50 1" {g}/>
    <geom type="box" size="3 0.05 1.4" pos="0 {wall_y + 0.05} 1.4" rgba="0.82 0.78 0.70 1" {g}/>
    <geom type="box" size="0.05 2.5 1.4" pos="-2.0 {wall_y - 2.0} 1.4" rgba="0.86 0.83 0.77 1" {g}/>
    <geom type="box" size="0.5 0.012 0.35" pos="-1.3 {wall_y - 0.005} 1.6" rgba="0.95 0.95 0.97 1" {g}/>
    <geom type="box" size="0.52 0.010 0.37" pos="-1.3 {wall_y + 0.005} 1.6" rgba="0.35 0.30 0.25 1" {g}/>
    <geom type="cylinder" size="1.05 {RUG_TOP/2:.4f}" pos="0.1 0.05 {RUG_TOP/2:.4f}" rgba="0.55 0.58 0.52 1" {g}/>
    <geom type="cylinder" size="0.16 {BASE[2]/2:.4f}" pos="{BASE[0]} {BASE[1]} {BASE[2]/2:.4f}" rgba="0.42 0.42 0.46 1" {g}/>
    {cam}
    """


def _box_body(name: str, half, pos, rgba: str, mocap: bool = False) -> str:
    tag = ' mocap="true"' if mocap else ""
    body_pos = "0 0 0" if mocap else f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
    geom_pos = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" if mocap else "0 0 0"
    return (
        f'<body name="{name}"{tag} pos="{body_pos}">'
        f'<geom type="box" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
        f'pos="{geom_pos}" rgba="{rgba}" group="2"/></body>'
    )


def _case_xml() -> str:
    wood = "0.82 0.70 0.53 1"
    lift = CASE_LIFT
    parts = [
        _box_body("case_side_l", SIDE_HALF, (CX - SX, CY, lift + HGT / 2), wood),
        _box_body("case_side_r", SIDE_HALF, (CX + SX, CY, lift + HGT / 2), wood),
        _box_body(
            "case_divider",
            DIVIDER_HALF,
            (CX, CY + DIVIDER_SETBACK / 2, lift + HGT / 2),
            wood,
        ),
        _box_body("case_top", TOPBOT_HALF, (CX, CY, lift + HGT - PANEL_T / 2), wood),
        _box_body("case_bottom", TOPBOT_HALF, (CX, CY, lift + PANEL_T / 2), wood),
        _box_body("case_back", BACK_HALF, (CX, BACK_Y - BACK_T / 2, lift + HGT / 2), wood),
        _box_body(
            "case_plinth", (WID / 2, DEP / 2 - 0.01, lift / 2), (CX, CY, lift / 2),
            "0.55 0.44 0.32 1",
        ),
    ]
    marks = "".join(
        f'<geom type="sphere" size="{0.011*SCALE:.4f}" '
        f'pos="{COL_X[c] + sxx:.4f} {FRONT_Y + 0.015:.4f} {z:.4f}" '
        f'rgba="0.30 0.32 0.38 1" group="2" contype="0" conaffinity="0"/>'
        for c in COL_X
        for z in ROW_Z[c]
        for sxx in (-COL_W / 2 + 0.018, COL_W / 2 - 0.018)
    )
    return "".join(parts) + marks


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


# full case in frame from the right-front, elevated so the sightline
# passes over the arm (owner-approved concept framing, 2026-09-08)
CAMERA = ((1.00, -1.10, 0.95), (0.05, 0.20, 0.42), 48.0)


def _build_scene() -> str:
    shelves = "".join(
        _box_body(f"shelf{k}", SHELF_HALF, (0, 0, 0), "0.46 0.30 0.18 1", mocap=True)
        for k in range(N_PILE)
    )
    pa, pb = _panda_suction_xml(tuple(BASE), base_yaw=math.radians(90))
    cam = _cam_xml(CAMERA[0], CAMERA[1], fovy=CAMERA[2])
    body = _room_xml(cam) + _case_xml() + pb + shelves
    return _scene_xml(pa, body)


class _Rig:
    """Kinematic DLS-IK puppet with the box_modules v3 ik_step semantics
    (rate-limit reference captured BEFORE the solver iterations, joint
    acceleration clamp, joint-limit braking rule) plus a per-axis carry
    corridor and an optional contact-audit hook."""

    NEUTRAL = np.array([0.0, -0.35, 0.0, -2.1, 0.0, 1.75, 0.785])
    ACCEL = 0.012
    _motion_native_z_only = True  # the existing suction inverse constrains only the cup normal

    def posture(self, column: str) -> None:
        """Null-space posture per target column. With the plain NEUTRAL the
        forearm reaching a LOW RIGHT slot dips through the left column's
        open front and presses a shelf already seated at l2 by 7.8mm
        (link5~shelf, explicit-distance audit); a +0.4 rad elbow-swivel
        (joint3) bias swings the elbow right of the divider. Bias ladder
        with l2+l3 pre-seated: -0.8/-0.4 worsen it (16mm, plus link1~link5
        self-collision at -0.8), 0.0 = 7.8mm, +0.4/+0.8 clean. The bias is
        column-scoped because it wrecks the LEFT column's low carries
        (l0 set-back waypoint: -60..-90mm front-plane clearance at
        +0.2..+0.4 vs +24mm at 0.0)."""
        self.NEUTRAL = _Rig.NEUTRAL.copy()
        self.NEUTRAL[2] = 0.4 if column == "r" else 0.0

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
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
        self.m.site_rgba[:, 3] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.frames: list[np.ndarray] = []
        self.renderer = mujoco.Renderer(self.m, FRAME_H, FRAME_W)
        # hide the grey collision meshes (group 0) from the camera; they
        # stay in the model so mj_forward reports robot contacts
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[0] = 0
        self.contact_hook: Callable[["_Rig", int], None] | None = None
        self.carry_clamp: tuple | None = None
        self.max_accel = 0.0

    def ee(self) -> np.ndarray:
        return self.d.site_xpos[self.sid].copy()

    def ik_step(self, target, zdes=None, Rdes=None, iters=20, rate=0.045,
                ns_gain=0.20, feedforward=None) -> None:
        """One control frame toward `target`.

        Default (`feedforward=None`; every primitive of the demo renderer
        and the oracle): the joint step is the full IK error, rate- and
        acceleration-clamped. That is a dead-beat demand under an
        acceleration clamp -- nothing plans the stop -- so whenever the
        arm lags a target that then stops, it overshoots and rings (the
        primitives avoid it with min-jerk targets and brake).

        `feedforward` (metres, the target's displacement this frame; the
        raw-OSC setpoint tracker of the arm execution backend): the joint step is the
        feed-forward J+ @ feedforward plus a feedback term on the remaining
        IK error capped per joint at the discrete stop-safe speed
        -A/2 + sqrt(A^2/4 + 2 A |err|), so no joint moves faster than it
        can still stop on its IK goal (no overshoot of a target that
        stops). Same solver, same rate/acceleration clamps, same
        joint-limit braking rule."""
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
        if ff is None:
            dq_f = np.clip(qf - q0, -rate, rate)
        else:
            A = self.ACCEL
            err = (qf - q0) - ff
            stop_safe = -A / 2 + np.sqrt(A * A / 4 + 2 * A * np.abs(err))
            dq_f = np.clip(ff + np.sign(err) * np.minimum(np.abs(err), stop_safe),
                           -rate, rate)
        if not hasattr(self, "_dq_prev"):
            self._dq_prev = np.zeros(7)
        A = self.ACCEL
        dq_f = np.clip(dq_f, self._dq_prev - A, self._dq_prev + A)
        # joint-limit braking rule, applied LAST as a hard constraint and
        # in its discrete-safe form v = -A/2 + sqrt(A^2/4 + 2*A*room)
        # (box_modules v3: applied before the clamp it never engages;
        # the continuous sqrt(2*A*room) jumps into the clipped margin)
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

    def _carried_pos(self, eff) -> np.ndarray:
        """Carried-shelf position: rigidly ee+eff, except inside a slot
        corridor where x and z are clamped to the channel (object
        legality beats rigid attachment; y stays free for the straight
        insertion/retract)."""
        pos = self.ee() + np.asarray(eff, float)
        if self.carry_clamp is not None:
            anchor, dx, dz = self.carry_clamp
            pos = pos.copy()
            pos[0] = anchor[0] + np.clip(pos[0] - anchor[0], -dx, dx)
            pos[2] = anchor[2] + np.clip(pos[2] - anchor[2], -dz, dz)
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
            dq = cur - self._q_last
            if hasattr(self, "_dq_prev"):
                self.max_accel = max(self.max_accel, float(np.abs(dq - self._dq_prev).max()))
            self._dq_prev = dq
        self._q_last = cur

    def snap(self) -> None:
        self._track_step()
        # forward BEFORE rendering: set_mocap only writes the target and
        # the renderer reads body poses from the last mj_forward
        _mujoco().mj_forward(self.m, self.d)
        if self.contact_hook is not None:
            self.contact_hook(self, len(self.frames))
        self.renderer.update_scene(self.d, camera="maincam",
                                   scene_option=self.scene_option)
        self.frames.append(self.renderer.render().copy())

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
            if zdes is not None:
                zt = (1 - s) * z0 + s * np.asarray(zdes, float)
                zt = zt / np.linalg.norm(zt)
            self.ik_step(p0 + (target - p0) * s, zdes=zt, Rdes=Rdes)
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

    def settle(self, target, zdes=None, seconds=0.4, carry=None,
               carry_off=None, ns_gain=0.20) -> None:
        """Converge on target, then ALWAYS ramp joint velocity to zero
        (the animation contract: no instant stops)."""
        for _ in range(int(seconds * FPS)):
            self.ik_step(target, zdes=zdes, ns_gain=ns_gain)
            if carry:
                self.set_mocap(carry, pos=self._carried_pos(carry_off))
            self.snap()
        self.brake(carry=carry, carry_off=carry_off)

    def seat(self, name: str, dest, seconds: float = 0.35) -> None:
        """Slide a released shelf from where the converged insertion left
        it to its exact seat -- animated, never teleported (v1 popped it
        with set_mocap; the residual is bounded by PLACE_TOL)."""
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

    def suction(self, on: bool) -> None:
        """Suction state change hook, called by the primitives AT the
        attach / release frame. No-op for the demo renderer; the arm
        execution backend's sampled rig flips the recorded gripper channel here so
        the training label changes when the cup actually engages or lets
        go (labelling at primitive return time put the flip after the
        lift / after the retract -- measured on the first recorded
        episode: 3 flips for 2 boards, the last release never labelled)."""
        del on

    def close(self) -> None:
        self.renderer.close()


def _secs(rig: _Rig, target, v: float = 0.25, floor: float = 0.45) -> float:
    """Duration scaled to travel distance so long segments do not saturate
    the joint rate clamp (clamp entry/exit reads as jitter)."""
    dist = float(np.linalg.norm(np.asarray(target, float) - rig.ee()))
    return max(floor, dist / v)


def _approach(rig: _Rig, target: np.ndarray, seconds: float, tol: float,
              carry=None, carry_off=None) -> None:
    """Proportional landing: full-error ik_step every frame is a damped P
    controller -- rate-clamped while far, exponential deceleration when
    close, so it lands without the min-jerk end-brake reversal."""
    target = np.asarray(target, float)
    for _ in range(int(seconds * FPS)):
        rig.ik_step(target, zdes=ZDN)
        if carry:
            rig.set_mocap(carry, pos=rig._carried_pos(carry_off))
        rig.snap()
        if float(np.linalg.norm(rig.ee() - target)) < 0.5 * tol:
            break
    rig.brake(carry=carry, carry_off=carry_off)


def _converge(rig: _Rig, target: np.ndarray, tol: float, label: str,
              retry_off, carry=None, carry_off=None) -> None:
    """Approach the target; on a near-miss back off along `retry_off` and
    re-enter -- up to three attempts before raising (hard convergence
    assert: the contract renderer never hides a miss)."""
    _approach(rig, target, 1.5, tol, carry=carry, carry_off=carry_off)
    for _attempt in range(2):
        gap = float(np.linalg.norm(rig.ee() - target))
        if gap < tol:
            return
        rig.move(target + np.asarray(retry_off, float), zdes=ZDN, seconds=0.55,
                 carry=carry, carry_off=carry_off)
        _approach(rig, target, 2.2, tol, carry=carry, carry_off=carry_off)
    gap = float(np.linalg.norm(rig.ee() - target))
    if gap >= tol:
        raise RuntimeError(
            f"bookcase_shelves v2 render: {label} did not converge "
            f"({gap * 1000:.1f} mm)")


PARK = np.array([0.15, -0.12, 0.55])   # reset pose: retain the qualified public tracker start
REST_PARK = np.array([-0.30, -0.15, 0.50])  # final pose, left of the completed result


@dataclass(frozen=True)
class KeyPose:
    """Only grasp, insertion and final rest request task stops."""

    position: np.ndarray
    stop: bool
    event: str | None = None
    speed: float = 0.40
    tolerance: float | None = None
    approach: bool = False


def execute_keyposes(rig: _Rig, keys: list[KeyPose], *, carry=None,
                     carry_off=None, carry_seat=None, carry_clamps=None) -> None:
    """Shared joint-trajectory timing on the existing kinematic backend.

    Native suction IK supplies the geometric keys, including short contact
    lines. No actuators or physical suction are introduced by this adapter.
    """
    from vifbench.families.box_modules.solver_motion import execute_joint_keyposes

    # Keep the current yaw while making the cup vertical. Shelf grasping
    # constrains its normal; it does not introduce another rotate phase.
    x = rig.d.site_xmat[rig.sid].reshape(3, 3)[:, 0].copy()
    x[2] = 0.
    if np.linalg.norm(x) < 1e-8:
        x = np.array([1., 0., 0.])
    x /= np.linalg.norm(x)
    rotation = np.column_stack((x, np.cross(ZDN, x), ZDN))
    def carry_sample(index, fraction):
        if carry_clamps is not None:
            rig.carry_clamp = carry_clamps[index]
        if not carry:
            return
        eff = np.asarray(carry_off)
        if carry_seat is not None and index == 0:
            off0, off1 = carry_seat
            eff = np.asarray(off0) + (np.asarray(off1) - np.asarray(off0)) * min(1., fraction / .9)
        rig.set_mocap(carry, pos=rig._carried_pos(eff))
    execute_joint_keyposes(rig, keys, rotation=rotation,
                           on_sample=carry_sample, native_inverse=True)
    if keys and keys[-1].tolerance is not None:
        if np.linalg.norm(rig.ee() - keys[-1].position) >= keys[-1].tolerance:
            raise RuntimeError(f"bookcase shared timing missed {keys[-1].event}")


def _warmup(rig: _Rig) -> None:
    """The NEUTRAL ready pose parks the wrist inside the case's top panel
    from this base placement; move to the park pose WITHOUT snapping
    frames so recording begins from a clear pose."""
    for _ in range(int(3.0 * FPS)):
        rig.ik_step(PARK, zdes=ZDN)
        rig._track_step()               # keep the rate/accel anchors live
    rig.max_accel = 0.0
    rig._dq_prev = np.zeros(7)


def departure_keyposes(rig: _Rig) -> list[KeyPose]:
    """Continue a released insertion through clearance into the next transit."""
    current = rig.ee()
    if current[1] <= STAGE_Y + .002:
        return []
    return [KeyPose(np.array([current[0], STAGE_Y, current[2] + .02]),
                    stop=False, speed=.40)]


def execute_pick(rig: _Rig, name: str):
    """Validated approach-converge-attach of resting shelf `name` (cup on
    the top face 2cm from the near edge). Returns (src_world, off, off0)
    for the matching execute_place. Shared verbatim by render_slots and
    the arm execution backend env."""
    src_world = rig.get_mocap(name)
    att = _attach_of(src_world)
    off = src_world - att
    rig.posture("l")
    hover = att + np.array([0.0, 0.0, 0.10])
    execute_keyposes(rig, departure_keyposes(rig) + [
        KeyPose(hover, stop=False),
        KeyPose(att + [0, 0, 0.012], stop=False, speed=0.40),
        KeyPose(att, stop=True, event=f"{name} attach", speed=0.10,
                tolerance=GRASP_TOL, approach=True),
    ])
    rig.suction(True)
    rig.snap()                          # record the task event, no wait
    off0 = rig.get_mocap(name) - rig.ee()
    return src_world, off, off0


def execute_place(rig: _Rig, name: str, slot: str, src_world, off, off0) -> None:
    """Validated lift-stage-insert-seat-release of held shelf `name` into
    `slot`: strictly y-monotone (lift straight up, carry to the staging
    point in front of the slot, straight +y insertion inside the slot
    corridor, seat slide, release, straight -y retract). Shared verbatim
    (see execute_pick)."""
    seat_shelf = _slot_world(slot)
    seat_ee = seat_shelf - off
    stage = np.array([seat_ee[0], STAGE_Y, seat_ee[2]])
    att = _attach_of(src_world)
    lift = att + np.array([0.0, 0.0, 0.10])
    rig.posture(parse_slot(slot)[0])
    execute_keyposes(rig, [KeyPose(lift, stop=False, speed=0.40),
                           KeyPose(stage, stop=False, speed=0.40),
                           KeyPose(seat_ee, stop=True, event=f"{name} seat in {slot}",
                                   speed=0.25, tolerance=PLACE_TOL)],
                     carry=name, carry_seat=(off0, off), carry_off=off,
                     carry_clamps=[None, None, (seat_shelf, CORRIDOR_DX, CORRIDOR_DZ)])
    rig.seat(name, seat_shelf)
    rig.carry_clamp = None
    rig.suction(False)
    rig.snap()                          # record release, no timed hold
    # The next grasp/rest batches the clearance departure with its transit.


def finish_oracle(rig: _Rig, park=REST_PARK, *, reset_posture=True) -> None:
    """Clear the furniture, then retain only the final half-second witness."""
    if reset_posture:
        rig.posture("l")
    execute_keyposes(rig, departure_keyposes(rig) +
                     [KeyPose(np.asarray(park), stop=True, event="rest")])
    rig.hold(0.5)


def execute_install(rig: _Rig, name: str, slot: str) -> None:
    """One validated pick-carry-seat (execute_pick + execute_place)."""
    src_world, off, off0 = execute_pick(rig, name)
    execute_place(rig, name, slot, src_world, off, off0)


def _reset_pile(rig: _Rig) -> None:
    for k in range(N_PILE):
        rig.set_mocap(f"shelf{k}", pos=_pile_center(k), quat=(1, 0, 0, 0))


def render_slots(
    target_slots: list[str],
    *,
    seed: int = 0,
    goal_image_only: bool = False,
    contact_hook: Callable[[_Rig, int], None] | None = None,
) -> np.ndarray:
    """Seat len(target_slots) shelves (pile top first, slots in sorted
    order) and return the frame stack."""
    if not 1 <= len(target_slots) <= N_PILE:
        raise ValueError("bookcase_shelves renders 1-3 shelves per episode")
    apply_scene_seed(seed)  # v3: the seed selects the slot-height jitter
    rig = _Rig(_build_scene())
    rig.contact_hook = contact_hook
    try:
        _reset_pile(rig)
        _warmup(rig)
        for j, slot in enumerate(sorted(target_slots)):
            pile_k = N_PILE - 1 - j
            execute_install(rig, f"shelf{pile_k}", slot)
        finish_oracle(rig)
        if rig.max_accel > _Rig.ACCEL + 1e-6:
            raise RuntimeError(
                f"bookcase_shelves v2 render: joint acceleration contract "
                f"violated ({rig.max_accel:.4f} > {_Rig.ACCEL})")
        if goal_image_only:
            return np.asarray(rig.frames[-1])[None]
        return np.asarray(rig.frames, dtype=np.uint8)
    finally:
        rig.close()


def render_test(seed: int | None = None) -> np.ndarray:
    """A single still of the start scene (empty case, full pile) --
    bookcase_shelves' test image."""
    apply_scene_seed(seed)
    rig = _Rig(_build_scene())
    try:
        _reset_pile(rig)
        _warmup(rig)
        rig.snap()
        return np.asarray(rig.frames[-1])
    finally:
        rig.close()


__all__ = ["FPS", "ROW_JITTER_M", "apply_scene_seed", "execute_install", "execute_pick",
           "execute_place", "render_test", "render_slots", "row_z_for_seed"]

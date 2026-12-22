"""Realistic room render for desk_lamp: a five-hinge friction lamp on a
desk, nudged joint by joint into the target pose by a small pointer ball
under REAL contact physics -- separate from the abstract scoring Scene
per the split architecture.

Everything here is the measured product of the desk_lamp bring-up:

- MuJoCo collides meshes as CONVEX HULLS; the bell shade is concave, so
  mesh-vs-mesh depth is a lie (clean touches once read -10..-30mm). The
  lathe profile that authors the visual mesh therefore also authors a
  shell of 80 thin box geoms whose outer faces sit on the visual surface;
  mj_geomDistance over those primitives is a truthful depth gauge.
- A rollback BARRIER makes the no-clipping check constructive: every
  frame is stepped, measured, and rolled back (ball only -- the lamp's
  genuine gains survive) if true depth would exceed DEPTH_HARD. The
  episode records worst shipped penetration and render_pose FAILS beyond
  DEPTH_FAIL: a lesson from box_modules, baked into the pipeline.
- Contact points are chosen by MENTAL SIMULATION (an invisible mini-sweep
  per candidate), because the analytic lever score lies on curved
  surfaces (tiles scoring -0.05 measurably drive +33 deg the right way).
  A hard PUSH-ALIGNMENT filter (press direction along the contact point's
  motion, cos >= 0.6) makes tug-like appearances geometrically
  impossible and kills weak perpendicular-face presses.
- Coarse, legible surfaces only: arm bars and the shade's outer wall
  (rear/mid segments); the bell mouth and the fine neck/knob region are
  never operated.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from vifbench.core.oracle import PhysicalActionIncompletableError

from .common import INIT_DEG, SCHEMES, STAGE_ORDER, scheme_colors


class ContactSafetyRefusal(PhysicalActionIncompletableError):
    """A hypothetical or requested native push has no cap-safe action."""

# Repo convention: family packages must import without a MuJoCo runtime.


def _mujoco() -> Any:
    return importlib.import_module("mujoco")


FPS = 20
FRAME_W, FRAME_H = 640, 512
DT_SUB = 0.002
N_SUB = int((1.0 / FPS) / DT_SUB)

DESK_TOP = 0.72
LAMP_POS = np.array([0.0, 0.10, DESK_TOP])
SPEC = dict(L1=0.20, L2=0.17, arm_w=0.012, pivot_z=0.060, head_off=0.078)

BALL_R = 0.012
DEPTH_TARGET = 0.0018    # steady measured press depth
DEPTH_HARD = 0.004       # the barrier's per-frame ceiling
# The barrier used to be all-or-nothing: a frame whose commanded step would press deeper
# than DEPTH_HARD was discarded whole, so a policy that did not already know to take
# small steps could command 16 mm forever and move nothing (measured: in contact, 98.8%
# of a policy's commands exceeded 4 mm and 0.2% of them moved the ball at all). That made
# the family depend on a policy-side trick. CLAMP instead: advance as far along the
# commanded direction as the barrier allows, which is what a real compliant contact does.
BARRIER_CLAMP_ITERS = 6  # bisection steps; 6 resolves a 25 mm step to 0.4 mm
DEPTH_FAIL = 0.0045      # episode assert

STAGE_ACCEPT_DEG = 6.0   # per-stage residual accepted after retries
FINAL_TOL_DEG = 8.0      # render_pose hard assert on the final pose

# lathe profile shared by the visual mesh and the collision shell
_PROF = [(0.010, -0.030), (0.013, -0.012), (0.019, 0.004),
         (0.029, 0.020), (0.039, 0.034), (0.046, 0.046)]
_MESH_SCALE = 1.35
_PROF_S = [(r * _MESH_SCALE, z * _MESH_SCALE) for r, z in _PROF]
N_CIRC = 16
SHELL_T = 0.002


# ---------------------------------------------------------------- math

def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def _mat2quat(R: np.ndarray) -> np.ndarray:
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                         (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12)) * 2.0
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def _ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def fk(th: np.ndarray) -> dict[str, Any]:
    """Joint vector (radians) -> world frames of the lamp parts."""
    th0, th1, th2, th3, th4 = (float(v) for v in th)
    F0 = _rz(th0)
    pivot = LAMP_POS + np.array([0, 0, SPEC["pivot_z"]])
    F1 = F0 @ _ry(th1)
    p2 = pivot + F1 @ np.array([0, 0, SPEC["L1"]])
    F2 = F0 @ _ry(th1 + th2)
    p3 = p2 + F2 @ np.array([0, 0, SPEC["L2"]])
    F3 = F2 @ _ry(th3) @ _rx(th4)
    return {
        "pivot": pivot,
        "lp_yoke": (LAMP_POS + np.array([0, 0, 0.057]), F0),
        "lp_arm1": (pivot, F1),
        "lp_arm2": (p2, F2),
        "lp_head": (p3, F3),
    }


# ------------------------------------------------------------ scene xml

def _shade_mesh_asset() -> str:
    """The lathe bell as an INLINE vertex/face mesh (no asset files)."""
    n = 40
    prof_out = _PROF
    prof_in = [(r - 0.0035, z) for r, z in prof_out[1:]]
    verts: list[tuple[float, float, float]] = []
    index: dict[tuple[int, int, int], int] = {}

    def vid(p: tuple[float, float, float]) -> int:
        key = (round(p[0] * 1e6), round(p[1] * 1e6), round(p[2] * 1e6))
        if key not in index:
            index[key] = len(verts)
            verts.append(p)
        return index[key]

    def ring(profile: list[tuple[float, float]], k: int):
        r, z = profile[k]
        return [(r * math.cos(2 * math.pi * i / n),
                 r * math.sin(2 * math.pi * i / n), z) for i in range(n)]

    faces: list[tuple[int, int, int]] = []

    def wall(profile: list[tuple[float, float]], flip: bool = False) -> None:
        for k in range(len(profile) - 1):
            a, b = ring(profile, k), ring(profile, k + 1)
            for i in range(n):
                j = (i + 1) % n
                t1, t2 = (a[i], a[j], b[j]), (a[i], b[j], b[i])
                if flip:
                    t1, t2 = t1[::-1], t2[::-1]
                faces.append(tuple(vid(p) for p in t1))
                faces.append(tuple(vid(p) for p in t2))

    wall(prof_out)
    wall(prof_in, flip=True)
    rim_o = ring(prof_out, len(prof_out) - 1)
    rim_i = ring(prof_in, len(prof_in) - 1)
    for i in range(n):
        j = (i + 1) % n
        faces.append(tuple(vid(p) for p in (rim_o[i], rim_o[j], rim_i[j])))
        faces.append(tuple(vid(p) for p in (rim_o[i], rim_i[j], rim_i[i])))
    cap = ring(prof_out, 0)
    c0 = (0.0, 0.0, prof_out[0][1])
    for i in range(n):
        j = (i + 1) % n
        faces.append(tuple(vid(p) for p in (c0, cap[j], cap[i])))
    vtx = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts)
    fac = " ".join(f"{a} {b} {c}" for a, b, c in faces)
    return (f'<mesh name="shade_mesh" scale="{_MESH_SCALE} {_MESH_SCALE} '
            f'{_MESH_SCALE}" vertex="{vtx}" face="{fac}"/>')


def _shade_collision_xml() -> str:
    off = SPEC["head_off"]
    out = []
    for k in range(len(_PROF_S) - 1):
        (r1, z1), (r2, z2) = _PROF_S[k], _PROF_S[k + 1]
        dr, dz = r2 - r1, z2 - z1
        seg = math.hypot(dr, dz)
        nr, nz = dz / seg, -dr / seg
        rm, zm = 0.5 * (r1 + r2), 0.5 * (z1 + z2)
        hx = math.pi * max(r1, r2) / N_CIRC * 1.10
        hy = 0.5 * seg * 1.03
        for i in range(N_CIRC):
            ph = 2.0 * math.pi * i / N_CIRC
            c, s = math.cos(ph), math.sin(ph)
            n3 = np.array([nr * c, nr * s, nz])
            m3 = np.array([dr * c, dr * s, dz]) / seg
            t3 = np.cross(m3, n3)
            ctr = np.array([rm * c, rm * s, zm + off]) - n3 * SHELL_T
            q = _mat2quat(np.column_stack([t3, m3, n3]))
            out.append(
                f'<geom name="lp_shc_{k}_{i}" contype="2" conaffinity="1" '
                f'condim="3" friction="0.8 0.005 0.0001" type="box" mass="0" '
                f'size="{hx:.4f} {hy:.4f} {SHELL_T:.4f}" '
                f'pos="{ctr[0]:.4f} {ctr[1]:.4f} {ctr[2]:.4f}" '
                f'quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}" '
                f'rgba="1 0 0 0"/>')
    return "".join(out)


def _lamp_xml(scheme: int, profile: str = "base") -> str:
    arm, base, _shade = scheme_colors(scheme)
    w = SPEC["arm_w"]
    L1, L2, off = SPEC["L1"], SPEC["L2"], SPEC["head_off"]
    from .common import INIT_DEG, RANGES_DEG, locked_joints
    locked = locked_joints(profile)
    stops = [
        f'limited="true" range="{math.radians(lo - 8.0):.4f} '
        f'{math.radians(hi + 8.0):.4f}"'
        for lo, hi in RANGES_DEG
    ]
    # a PHYSICALLY locked joint (difficulty profile "easy"): the hard
    # stops close onto the rest angle, and _lock_xml welds it there with
    # an <equality> constraint. Both, not one: the stops alone are soft
    # (a limit is a constraint, not a weld) and the weld alone would let
    # the solver drift under a hard press.
    for k in locked:
        rest = math.radians(float(INIT_DEG[k]))
        stops[k] = (f'limited="true" range="{rest - 1e-4:.6f} '
                    f'{rest + 1e-4:.6f}" stiffness="200"')
    # hard stops 8 deg outside the sampling envelope: a real friction
    # lamp has them, and without them a released detent joint can fly
    # 70 deg past the range (measured elbow at -214)
    jd = 'damping="0.10" armature="0.003" frictionloss="0.02"'
    fr = 'condim="3" friction="0.8 0.005 0.0001"'
    return f"""
<body name="lamp_root" pos="{LAMP_POS[0]} {LAMP_POS[1]} {LAMP_POS[2]}">
  <geom contype="2" conaffinity="1" type="cylinder" size="0.065 0.010" pos="0 0 0.010" rgba="{base}" density="4000"/>
  <geom contype="2" conaffinity="1" type="cylinder" size="0.016 0.021" pos="0 0 0.038" rgba="{base}"/>
  <body name="lp_yaw" pos="0 0 {SPEC['pivot_z']}">
    <joint name="lj0" type="hinge" axis="0 0 1" {jd} {stops[0]}/>
    <geom contype="2" conaffinity="1" type="box" size="0.024 0.010 0.011" pos="0.019 0 -0.008" rgba="{base}"/>
    <body name="lp_arm1" pos="0 0 0">
      <joint name="lj1" type="hinge" axis="0 1 0" {jd} {stops[1]}/>
      <geom contype="2" conaffinity="1" name="lp_arm1_bar" {fr} type="box" size="{w} {w} {L1/2}" pos="0 0 {L1/2}" rgba="{arm}"/>
      <body name="lp_arm2" pos="0 0 {L1}">
        <joint name="lj2" type="hinge" axis="0 1 0" {jd} {stops[2]}/>
        <geom contype="2" conaffinity="1" type="cylinder" size="0.017 0.014" {fr} pos="0 0 0" quat="0.70711 0.70711 0 0" rgba="{base}"/>
        <geom contype="2" conaffinity="1" name="lp_arm2_bar" {fr} type="box" size="{w*0.92} {w*0.92} {L2/2}" pos="0 0 {L2/2}" rgba="{arm}"/>
        <body name="lp_head" pos="0 0 {L2}">
          <joint name="lj3" type="hinge" axis="0 1 0" {jd} {stops[3]}/>
          <joint name="lj4" type="hinge" axis="1 0 0" {jd} {stops[4]}/>
          <geom contype="2" conaffinity="1" type="cylinder" size="0.015 0.012" {fr} pos="0 0 0" quat="0.70711 0.70711 0 0" rgba="{base}"/>
          <geom contype="2" conaffinity="1" name="lp_neck" {fr} type="capsule" fromto="0 0 0 0 0 {off-0.028:.4f}" size="0.0095" rgba="{base}"/>
          <geom contype="0" conaffinity="0" name="lp_shade" type="mesh" mesh="shade_mesh" pos="0 0 {off}" material="shade_mat"/>
          {_shade_collision_xml()}
          <geom name="lp_bulb" type="cylinder" size="0.032 0.004" pos="0 0 {off+0.038:.4f}"
                material="bulb_mat" contype="0" conaffinity="0"/>
          <light pos="0 0 {off+0.065:.4f}" dir="0 0 1" cutoff="58" castshadow="false"
                 diffuse="1.0 0.88 0.62" specular="0.25 0.22 0.16" attenuation="0.45 0.05 0.18"/>
          <light pos="0 0 {off+0.050:.4f}" directional="false" cutoff="180" castshadow="false"
                 diffuse="0.42 0.34 0.20" specular="0 0 0" attenuation="0.2 0.9 2.2"/>
        </body>
      </body>
    </body>
  </body>
</body>"""


def _cam_xml() -> str:
    pos = np.array([0.72, -0.80, 1.10])
    lookat = np.array([0.00, 0.09, 0.94])
    z = pos - lookat
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return (f'<camera name="maincam" pos="{pos[0]} {pos[1]} {pos[2]}" fovy="44" '
            f'xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} '
            f'{y[0]:.4f} {y[1]:.4f} {y[2]:.4f}"/>')


def _lock_xml(profile: str) -> str:
    """<equality> welds for the joints a difficulty profile locks."""

    from .common import locked_joints
    locked = locked_joints(profile)
    if not locked:
        return ""
    welds = "".join(
        f'<joint name="lp_lock_lj{k}" joint1="lj{k}" polycoef="0 0 0 0 0"/>'
        for k in locked
    )
    return f"<equality>{welds}</equality>"


def scene_xml(scheme: int, profile: str = "base", base_transform: dict | None = None) -> str:
    """The lamp stands directly on the desk in both episodes."""
    if base_transform and any(float(value) != 0.0 for value in base_transform.values()):
        raise ValueError("desk_lamp base_v1 was withdrawn; regenerate the scene")
    return _scene_xml(scheme, profile)


def _scene_xml(scheme: int, profile: str = "base") -> str:
    shade = scheme_colors(scheme)[2]
    leg_h = DESK_TOP - 0.03
    legs = "".join(
        f'<geom type="cylinder" size="0.022 {leg_h/2:.4f}" '
        f'pos="{0.06 + sx*0.25:.4f} {0.10 + sy*0.19:.4f} {leg_h/2:.4f}" '
        f'rgba="0.35 0.30 0.26 1"/>'
        for sx in (-1, 1) for sy in (-1, 1))
    desk = (f'<geom type="box" size="0.30 0.24 0.015" '
            f'pos="0.06 0.10 {DESK_TOP-0.015:.4f}" rgba="0.62 0.48 0.35 1"/>'
            + legs)
    ball = (f'<body name="pusher" mocap="true" pos="0.42 -0.25 1.15">'
            f'<geom name="ball" type="sphere" size="{BALL_R}" contype="2" '
            'conaffinity="2" condim="3" friction="0.8 0.005 0.0001" '
            'rgba="0.15 0.38 0.90 1"/></body>')
    room = (
        '<geom name="floor" type="plane" size="6 6 0.1" rgba="0.72 0.62 0.50 1"/>'
        '<geom type="box" size="3 0.05 1.4" pos="0 0.90 1.4" rgba="0.82 0.78 0.70 1"/>'
        '<geom type="box" size="0.05 2.5 1.4" pos="-2.0 -1.15 1.4" rgba="0.86 0.83 0.77 1"/>'
        '<geom type="box" size="0.5 0.012 0.35" pos="-1.2 0.845 1.6" rgba="0.95 0.95 0.97 1"/>'
        '<geom type="box" size="0.52 0.010 0.37" pos="-1.2 0.855 1.6" rgba="0.35 0.30 0.25 1"/>'
        + _cam_xml())
    assets = (
        '<texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" '
        'rgb2="0.85 0.87 0.90" width="64" height="64"/>'
        + _shade_mesh_asset()
        + f'<material name="shade_mat" rgba="{shade}" specular="0.35" shininess="0.5"/>'
        '<material name="bulb_mat" rgba="1.0 0.96 0.82 1" emission="4.0"/>'
    )
    return f"""<mujoco>
  <compiler angle="radian"/>
  <option gravity="0 0 0"/>
  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.45 0.45 0.45"/>
    <global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>
  <asset>{assets}</asset>
  <worldbody>
    <light pos="1.5 -2.5 3.5" dir="-0.3 0.5 -0.75" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <light pos="-1.5 -1 3" dir="0.3 0.3 -0.8" diffuse="0.3 0.3 0.3" castshadow="false"/>
    {room}{desk}{_lamp_xml(scheme, profile)}{ball}
  </worldbody>{_lock_xml(profile)}
</mujoco>"""


# ------------------------------------------- candidates (numpy only)

def _bar_candidates() -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    w = SPEC["arm_w"]
    for frame, length, hw in (("lp_arm1", SPEC["L1"], w),
                              ("lp_arm2", SPEC["L2"], w * 0.92)):
        for t in (0.55, 0.72, 0.88):
            for nv in ((1.0, 0, 0), (-1.0, 0, 0), (0, 1.0, 0), (0, -1.0, 0)):
                n = np.array(nv, float)
                out.append((frame, np.array([0.0, 0.0, t * length]) + n * hw, n))
    return out


def _shell_wall_candidates() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Shade outer wall, rear cone + mid segments (0-2): the legible large
    surface for head-joint (and folded-shoulder) pushes. The mouth-side
    segments stay off limits."""
    off = SPEC["head_off"]
    out = []
    for k in (0, 1, 2):
        (r1, z1), (r2, z2) = _PROF_S[k], _PROF_S[k + 1]
        dr, dz = r2 - r1, z2 - z1
        seg = math.hypot(dr, dz)
        nr, nz = dz / seg, -dr / seg
        rm, zm = 0.5 * (r1 + r2), 0.5 * (z1 + z2)
        for i in range(N_CIRC):
            ph = 2.0 * math.pi * i / N_CIRC
            c, s = math.cos(ph), math.sin(ph)
            out.append(("lp_head", np.array([rm * c, rm * s, zm + off]),
                        np.array([nr * c, nr * s, nz])))
    return out


_BAR_CAND = _bar_candidates()
_SHELL_CAND = _shell_wall_candidates()

# only bodies DISTAL to a joint can transmit torque to it
_ALLOWED = {0: ("lp_arm1", "lp_arm2", "lp_head"),
            1: ("lp_arm1", "lp_arm2", "lp_head"),
            2: ("lp_arm2", "lp_head"),
            3: ("lp_head",),
            4: ("lp_head",)}


def _joint_frames(th: np.ndarray):
    kk = fk(th)
    ax_y = _rz(float(th[0])) @ np.array([0.0, 1.0, 0.0])
    axes = [np.array([0.0, 0.0, 1.0]), ax_y, ax_y, ax_y,
            kk["lp_head"][1] @ np.array([1.0, 0.0, 0.0])]
    cents = [kk["pivot"], kk["pivot"], kk["lp_arm2"][0],
             kk["lp_head"][0], kk["lp_head"][0]]
    return kk, axes, cents


def cand_world(cand, kk) -> tuple[np.ndarray, np.ndarray]:
    frame, lp, ln = cand
    pos, R = kk[frame]
    return pos + R @ lp, R @ ln


def _pt_seg(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(1e-12, np.dot(ab, ab)), 0, 1))
    return float(np.linalg.norm(p - (a + ab * t)))


def bell_clear(q: np.ndarray, kk) -> float:
    """Approximate signed distance from a point to the lathe surface
    (negative inside the bell airspace/wall)."""
    p3, R3 = kk["lp_head"]
    ql = R3.T @ (np.asarray(q, float) - p3)
    zloc = ql[2] - SPEC["head_off"]
    rad = math.hypot(ql[0], ql[1])
    zs = [z for _, z in _PROF_S]
    rs = [r for r, _ in _PROF_S]
    if zloc <= zs[0]:
        return math.hypot(max(rad - rs[0], 0.0), zs[0] - zloc)
    if zloc >= zs[-1]:
        return math.hypot(max(rad - rs[-1], 0.0), zloc - zs[-1])
    return rad - float(np.interp(zloc, zs, rs))


def _parts(kk) -> list[tuple[np.ndarray, np.ndarray, float, str]]:
    p2 = kk["lp_arm2"][0]
    p3, R3 = kk["lp_head"]
    return [
        (LAMP_POS, LAMP_POS + np.array([0, 0, 0.06]), 0.070, "base"),
        (kk["pivot"], p2, 0.017, "lp_arm1"),
        (p2, p3, 0.016, "lp_arm2"),
        (p3, p3 + R3 @ np.array([0, 0, SPEC["head_off"] - 0.028]), 0.0095,
         "lp_head"),
    ]


def _feasible(cand, pw: np.ndarray, nw: np.ndarray, kk, skip_bell: bool) -> bool:
    if pw[2] < DESK_TOP + BALL_R + 0.004:
        return False
    own = cand[0]
    for t in (0.0, 0.022, 0.048, 0.075):
        q = pw + nw * (BALL_R + t)
        if q[2] < DESK_TOP + BALL_R:
            return False
        # sub-radius clearance let approach grazes kick the free joint the
        # wrong way (measured on the shallow elbow); head-joint candidates
        # skip this prescreen -- the probe and the barrier judge them
        if not skip_bell and bell_clear(q, kk) < (
                0.75 * BALL_R if t < 0.01 else BALL_R + 0.004):
            return False
    for a, b, cr, name in _parts(kk):
        if name == own:
            continue
        for t in (0.0, 0.022, 0.048, 0.075):
            q = pw + nw * (BALL_R + t)
            if _pt_seg(q, a, b) - cr - 0.85 * BALL_R < 0.0:
                return False
    return True


# ---------------------------------------------------------------- rig

class _BallRig:
    """Lamp + mocap pointer ball with a truthful penetration gauge and the
    rollback barrier."""

    def __init__(self, xml: str, th0_deg) -> None:
        mujoco = _mujoco()
        self._mj = mujoco
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        names = ["lj0", "lj1", "lj2", "lj3", "lj4"]
        self.lj_q = [self.m.jnt_qposadr[
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in names]
        self.lj_d = [self.m.jnt_dofadr[
            mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in names]
        th0 = np.radians(np.asarray(th0_deg, float))
        for adr, v in zip(self.lj_q, th0):
            self.d.qpos[adr] = float(v)
        self.hold_q = th0.copy()
        self.free = np.zeros(5, bool)
        self.vel_cap = 0.45
        bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pusher")
        self.mc = self.m.body_mocapid[bid]
        self.ball_g = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        self.lamp_g = [gi for gi in range(self.m.ngeom)
                       if gi != self.ball_g and self.m.geom_contype[gi] == 2]
        self.pen_min = 1e9
        self.last_cmd_dpos = np.zeros(3)
        self.frames: list[np.ndarray] = []
        self._renderer = None
        mujoco.mj_forward(self.m, self.d)

    @property
    def renderer(self):
        if self._renderer is None:
            self._renderer = self._mj.Renderer(self.m, FRAME_H, FRAME_W)
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def ball(self) -> np.ndarray:
        return self.d.mocap_pos[self.mc].copy()

    def set_ball(self, p) -> None:
        self.d.mocap_pos[self.mc] = p

    def lamp_th(self) -> np.ndarray:
        return np.array([self.d.qpos[a] for a in self.lj_q])

    def hold_angles(self) -> None:
        self.hold_q[:] = self.lamp_th()
        self.free[:] = False

    def step_frame(self) -> None:
        strict = getattr(self, "depth_hard", DEPTH_HARD) <= .001
        if strict:
            self._frame_min_distance = self.measure()
            self._frame_substep_distances = [self._frame_min_distance]
        for _ in range(N_SUB):
            for k in range(5):
                if not self.free[k]:
                    self.d.qpos[self.lj_q[k]] = self.hold_q[k]
                    self.d.qvel[self.lj_d[k]] = 0.0
            self._mj.mj_step(self.m, self.d)
            for k in range(5):
                if not self.free[k]:
                    self.d.qpos[self.lj_q[k]] = self.hold_q[k]
                    self.d.qvel[self.lj_d[k]] = 0.0
            if strict:
                self._mj.mj_forward(self.m, self.d)
                distance = self.measure()
                self._frame_substep_distances.append(distance)
                self._frame_min_distance = min(self._frame_min_distance, distance)
        for k in range(5):
            if self.free[k]:
                self.d.qvel[self.lj_d[k]] = float(
                    np.clip(self.d.qvel[self.lj_d[k]],
                            -self.vel_cap, self.vel_cap))

    def measure(self) -> float:
        best = 1e9
        fromto = np.zeros(6)
        for g2 in self.lamp_g:
            best = min(best, float(self._mj.mj_geomDistance(
                self.m, self.d, self.ball_g, g2, 0.1, fromto)))
        return best

    def guarded(self, target, phys: bool = False) -> bool:
        """Move the ball; roll the BALL back if true depth would exceed
        DEPTH_HARD -- the lamp keeps whatever it genuinely gained (a full
        rollback silently deletes contact-driven progress; measured).

        The commanded step is speed-limited to 25mm/frame (0.5 m/s): the
        transit governor may inflate its dodge by 20 iterations inside
        one frame, which otherwise ships as a 1/20s teleport (measured
        0.28m) -- unsmooth on video and unreplayable as an OSC action."""
        b_save = self.ball()
        w_save = self.d.qacc_warmstart.copy()
        target = np.asarray(target, float)
        step_v = target - b_save
        step_n = float(np.linalg.norm(step_v))
        if step_n > 0.025:
            target = b_save + step_v * (0.025 / step_n)
        # the COMMANDED displacement is what a demo sample must carry:
        # on a barrier-rollback frame the lamp still felt the trial press
        # (ball-only rollback keeps its gains), so recording the realized
        # ball delta (~0) makes the episode unreplayable (measured: a 4deg
        # elbow gain on a rolled-back frame that replay never reproduced)
        self.last_cmd_dpos = np.asarray(target, float) - b_save
        q_save = self.d.qpos.copy()
        v_save = self.d.qvel.copy()
        # the detent memory is plant state too (_probe restores it for the same reason):
        # step_frame rewrites _released on every trial, and a re-run that starts from a
        # trial's released joint lets the lamp swing into the ball -- measured 9-11 mm past
        # DEPTH_FAIL on 6% (base) / 13% (easy) of tasks before this line existed
        r_save = getattr(self, "_released", None)
        strict = getattr(self, "depth_hard", DEPTH_HARD) <= .001
        if strict:
            specification = self._mj.mjtState.mjSTATE_INTEGRATION
            state_save = np.empty(self._mj.mj_stateSize(self.m, specification))
            self._mj.mj_getState(self.m, self.d, state_save, specification)
            hold_save = self.hold_q.copy()
            damping_save = self.m.dof_damping.copy()
            sweep_queries = [0]
            self._sweep_budget_exhausted = False
            scratch = self._mj.MjData(self.m)
            self._mj.mj_setState(self.m, scratch, state_save, specification)

        def sweep_safe(endpoint):
            if not strict:
                return True
            # The controlled object is a sphere translated by a mocap target.
            # Native signed distance is 1-Lipschitz in sphere translation.
            # End-point lower bounds certify each entire segment, including
            # thin colliders between the public control targets.
            def distance(position):
                if sweep_queries[0] >= 4096:
                    self._sweep_budget_exhausted = True
                    return -math.inf
                sweep_queries[0] += 1
                scratch.mocap_pos[self.mc] = position
                self._mj.mj_forward(self.m, scratch)
                return min(float(self._mj.mj_geomDistance(
                    self.m, scratch, self.ball_g, geom, .03, None))
                    for geom in self.guard_geoms)
            def clear(a, ga, b, gb, depth=0):
                length = float(np.linalg.norm(b-a))
                if (ga + gb - length) / 2 >= -self.depth_hard:
                    return True
                if ga < -self.depth_hard or gb < -self.depth_hard or depth >= 28:
                    return False
                mid = (a+b)/2
                gm = distance(mid)
                return clear(a, ga, mid, gm, depth+1) and clear(mid, gm, b, gb, depth+1)
            return clear(b_save, distance(b_save), endpoint, distance(endpoint))

        def _restore() -> None:
            self.d.qpos[:] = q_save
            self.d.qvel[:] = v_save
            self.d.qacc_warmstart[:] = w_save
            if strict:
                self._mj.mj_setState(self.m, self.d, state_save, specification)
                self.hold_q[:] = hold_save
                self.m.dof_damping[:] = damping_save
            if hasattr(self, "_released"):
                self._released = r_save

        target = np.asarray(target, float)
        self.set_ball(target)
        if phys:
            self.step_frame()
        else:
            self._mj.mj_forward(self.m, self.d)
        hard = getattr(self, "depth_hard", DEPTH_HARD)
        def measured_distance():
            gap = self.measure()
            return min(gap, getattr(self, "_frame_min_distance", gap)) if phys and hard <= .001 else gap
        best = measured_distance() if sweep_safe(target) else -math.inf
        if best < -hard:
            # the full step presses too deep: find the longest prefix of it that does not.
            # Each trial restarts from the saved state, so the accepted frame is one physics
            # step from where the frame began -- exactly like an accepted full step.
            lo, hi = 0.0, 1.0
            best_ok, ok_t = None, None
            for _ in range(BARRIER_CLAMP_ITERS):
                mid = 0.5 * (lo + hi)
                _restore()
                self.set_ball(b_save + (target - b_save) * mid)
                if phys:
                    self.step_frame()
                else:
                    self._mj.mj_forward(self.m, self.d)
                d_mid = measured_distance() if sweep_safe(b_save + (target - b_save) * mid) else -math.inf
                if d_mid < -hard:
                    hi = mid
                else:
                    lo, best_ok, ok_t = mid, d_mid, mid
            if strict and self._sweep_budget_exhausted:
                _restore()
                self._mj.mj_forward(self.m, self.d)
                self._frame_min_distance = self.measure()
                self._frame_substep_distances = [self._frame_min_distance]
                raise RuntimeError("native strict swept-distance query budget exceeded")
            if best_ok is None:
                # even a vanishing step is too deep (the lamp moved INTO the ball): full rollback
                _restore()
                self.set_ball(b_save)
                self._mj.mj_forward(self.m, self.d)
                if strict:
                    self._frame_min_distance = self.measure()
                    self._frame_substep_distances = [self._frame_min_distance]
                    if self._sweep_budget_exhausted:
                        raise RuntimeError("native strict swept-distance query budget exceeded")
                return False
            # re-run the accepted fraction so the shipped state is the one we measured
            _restore()
            self.set_ball(b_save + (target - b_save) * ok_t)
            if phys:
                self.step_frame()
            else:
                self._mj.mj_forward(self.m, self.d)
            if strict and measured_distance() < -hard - 1e-9:
                _restore()
                self._mj.mj_forward(self.m, self.d)
                self._frame_min_distance = self.measure()
                self._frame_substep_distances = [self._frame_min_distance]
                raise RuntimeError("native strict contact barrier re-run exceeded 1mm")
            self.last_cmd_dpos = (target - b_save) * ok_t
            self.pen_min = min(self.pen_min, measured_distance())
            return False
        self.pen_min = min(self.pen_min, best)
        return True

    def snap(self) -> None:
        self.renderer.update_scene(self.d, camera="maincam")
        self.frames.append(self.renderer.render())

    def hold(self, seconds: float) -> None:
        for _ in range(int(seconds * FPS)):
            self.snap()


# ------------------------------------------------------- push selection

def _probe_body(rig: _BallRig, k: int, sign: float, cand, kk) -> float:
    th0 = rig.lamp_th()[k]
    rig.free[:] = False
    rig.free[k] = True
    pw0, nw0 = cand_world(cand, kk)
    rig.set_ball(pw0 + nw0 * (BALL_R + 0.004))
    rig._mj.mj_forward(rig.m, rig.d)
    press = -0.004
    hist = [th0]
    for _ in range(60):
        th_m = rig.lamp_th()
        pj, nj = cand_world(cand, fk(th_m))
        gap = rig.measure()
        press = float(np.clip(press + 0.5 * ((rig.depth_target if getattr(rig, "depth_hard", DEPTH_HARD) <= .001 else .0022) + gap), -0.035, 0.030))
        target = pj + nj * (BALL_R - press)
        if getattr(rig, "depth_hard", DEPTH_HARD) <= .001:
            if hasattr(rig, "_continuous_guarded"):
                rig._continuous_guarded(target)
            else:
                _BallRig.guarded(rig, target, phys=True)
        else:
            rig.set_ball(target)
            rig.step_frame()
        hist.append(rig.lamp_th()[k])
        if len(hist) > 12 and abs(hist[-1] - hist[-13]) < math.radians(0.2):
            break
    return float(sign * (rig.lamp_th()[k] - th0))


def _probe(rig: _BallRig, k: int, sign: float, cand, kk) -> float:
    """MENTAL SIMULATION of one push: the probe IS the sweep, miniaturized
    (same standoff entry, same depth servo, same measured-pose tracking).
    A fixed-point press has different dynamics and lies about the outcome;
    and the ball must park at the standoff BEFORE the first measurement
    (measuring the idle-corner ball once slammed the servo to full press
    and the impact kicked the joint the wrong way).

    State handling: the recorded plant = the an earlier revision save/restore below,
    byte-for-byte, with ONE
    exception on the robot plant (rigs with ``live_hold_after_probe``):
    ``hold_q``. The an earlier revision save/restore did not restore it, so the
    probe's HYPOTHETICAL end pose stayed in ``hold_q`` and the next live
    ``_SampledRig.step_frame`` pinned the lamp there for its contact-torque
    measurement: a release decision taken on a pose the lamp never had.
    A policy never runs this probe, so a recorded demo whose release
    decision flipped that way could not be replayed (measured on the v4
    data: easy seed 10319 task 1 frame 296, released joint elbow
    (recorded) vs shoulder (replay)).
    The LIVE ``hold_q`` is now restored. The oracle's own
    hypothetical chain is kept byte-for-byte: the leaked value is carried
    into the NEXT probe as long as no live frame ran in between (exactly
    when an earlier revision would still have seen it), so every probe verdict, and
    with it every oracle choice, is the an earlier revision one."""
    if getattr(rig,"depth_hard",DEPTH_HARD) <= .001:
        # Every strict candidate starts from the SAME actual plant state.
        # Hypothetical hold chaining remains only in the legacy calibration.
        hold = rig.hold_q.copy()
        in_probe = getattr(rig,"_in_probe",False)
        live = rig.d
        specification = rig._mj.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(rig._mj.mj_stateSize(rig.m,specification))
        rig._mj.mj_getState(rig.m,live,integration,specification)
        hypothetical = rig._mj.MjData(rig.m)
        rig._mj.mj_setState(rig.m,hypothetical,integration,specification)
        rig._mj.mj_forward(rig.m,hypothetical)
        rig._mj.mj_setState(rig.m,hypothetical,integration,specification)
        diagnostics = {name: getattr(rig,name) for name in (
            "pen_min", "last_cmd_dpos", "_frame_min_distance",
            "_frame_substep_distances", "_last_scratch_torque_min_distance")
            if hasattr(rig,name)}
        rig._in_probe = True
        rig.d = hypothetical
        try:
            return _probe_recorded(rig,k,sign,cand,kk)
        finally:
            rig.d = live
            rig.hold_q[:] = hold
            rig._in_probe = in_probe
            rig._probe_hold = None
            for name in ("pen_min", "last_cmd_dpos", "_frame_min_distance",
                         "_frame_substep_distances", "_last_scratch_torque_min_distance"):
                if name in diagnostics:
                    setattr(rig,name,diagnostics[name])
                elif hasattr(rig,name):
                    delattr(rig,name)
    carry = bool(getattr(rig, "live_hold_after_probe", False))
    if carry:
        live_hold = rig.hold_q.copy()
        carried = getattr(rig, "_probe_hold", None)
        if carried is not None:
            rig.hold_q[:] = carried
        rig._in_probe = True
    try:
        return _probe_recorded(rig, k, sign, cand, kk)
    finally:
        if carry:
            rig._in_probe = False
            rig._probe_hold = rig.hold_q.copy()
            rig.hold_q[:] = live_hold


def _probe_recorded(rig: _BallRig, k: int, sign: float, cand, kk) -> float:
    """The an earlier revision save / probe / restore, unchanged."""
    strict = getattr(rig, "depth_hard", DEPTH_HARD) <= .001
    if strict:
        specification = rig._mj.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(rig._mj.mj_stateSize(rig.m, specification))
        rig._mj.mj_getState(rig.m, rig.d, integration, specification)
        damping = rig.m.dof_damping.copy()
    q_s = rig.d.qpos.copy()
    v_s = rig.d.qvel.copy()
    w_s = rig.d.qacc_warmstart.copy()
    b_s = rig.ball()
    f_s = rig.free.copy()
    r_s = getattr(rig, "_released", None)   # detent memory is plant state
    try:
        return _probe_body(rig, k, sign, cand, kk)
    finally:
        if strict:
            rig._mj.mj_setState(rig.m, rig.d, integration, specification)
            rig.m.dof_damping[:] = damping
        rig.d.qpos[:] = q_s
        rig.d.qvel[:] = v_s
        rig.d.qacc_warmstart[:] = w_s
        rig.set_ball(b_s)
        rig.free = f_s
        if hasattr(rig, "_released"):
            rig._released = r_s
        rig._mj.mj_forward(rig.m, rig.d)
        if strict:
            rig._mj.mj_setState(rig.m, rig.d, integration, specification)


def best_push(rig: _BallRig, k: int, th: np.ndarray, sign: float, avoid: set):
    kk, axes, cents = _joint_frames(th)
    if k in (3, 4):
        cands = _SHELL_CAND
        skip_bell = True
    else:
        cands = _BAR_CAND + _SHELL_CAND
        skip_bell = False
    scored = []
    for ci, cand in enumerate(cands):
        if ci in avoid:
            continue
        if cand[0] not in _ALLOWED[k]:
            continue
        pw, nw = cand_world(cand, kk)
        # PUSH-ALIGNMENT hard filter: the press must point along the
        # contact point's motion under the intended joint move
        vel = sign * np.cross(axes[k], pw - cents[k])
        vn = float(np.linalg.norm(vel))
        if vn < 0.010:
            continue
        align = float(np.dot(-nw, vel / vn))
        if align < 0.6:
            continue
        score = vn * align
        if score <= 0.010:
            continue
        if not _feasible(cand, pw, nw, kk, skip_bell):
            continue
        scored.append((score, ci, cand))
    scored.sort(key=lambda item: -item[0])
    best_d, best_c, best_i = math.radians(2.0), None, None
    pool = scored if k in (3, 4) else scored[:24]
    for _score, ci, cand in pool:
        try:
            dth = _probe(rig, k, sign, cand, kk)
        except ContactSafetyRefusal:
            # A native unsafe hypothetical is a rejected candidate, never
            # permission to clip deeper or silently swallow unrelated bugs.
            continue
        if dth > best_d:
            best_d, best_c, best_i = dth, cand, ci
    return best_c, best_i


# ------------------------------------------------------------- motion

@dataclass(frozen=True)
class PointerKeyPose:
    position: tuple[float, float, float]
    stop: bool = False
    event: str = "clearance"
    clearance_checked: bool = False
    contact_escape: bool = False


POINTER_REST = (0.42, -0.25, 1.15)


def rest_key_poses(rig: _BallRig) -> list[PointerKeyPose]:
    """Choose a free-space retreat without brushing the reached lamp.

    The old transit's heuristic dodge can cross a folded link or leave the
    ball inside one at the end of its retract. Check native geometry on owned
    scratch data. A bounded outward action first exits any remaining contact;
    free-space segments then maintain the full 8 mm surface clearance.
    This is a native adapter, not a shared solver migration.
    """
    start = rig.ball()
    destination = np.asarray(POINTER_REST)
    if np.linalg.norm(destination - start) < 1e-9:
        return []
    mj = rig._mj
    scratch = mj.MjData(rig.m)
    specification = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(rig.m, specification))
    mj.mj_getState(rig.m, rig.d, state, specification)
    mj.mj_setState(rig.m, scratch, state, specification)
    geoms = [index for index in range(rig.m.ngeom) if index != rig.ball_g
             and (rig.m.geom_contype[index] or rig.m.geom_conaffinity[index])]

    def gap(point):
        scratch.mocap_pos[rig.mc] = point
        mj.mj_forward(rig.m, scratch)
        return min(float(mj.mj_geomDistance(rig.m, scratch, rig.ball_g, index, .1, None))
                   for index in geoms)

    def clear(a, b):
        count = max(2, int(np.ceil(np.linalg.norm(b - a) / .002)) + 1)
        for t in np.linspace(0.0, 1.0, count):
            point = a + t * (b - a)
            if gap(point) < .008:
                return False
        return True

    escape = []
    initial_gap = gap(start)
    if initial_gap < .008:
        # The preserved legacy plant permits 4 mm contact depth. Do not pin
        # or rewrite the reached lamp pose to leave it. Find a <=22 mm public
        # ball action that exits contact, with nondecreasing static clearance.
        # Its first physical sample is already separated, avoiding an eased
        # departure that would keep applying force inside the old contact.
        candidates = []
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                for z in (-1, 0, 1):
                    direction = np.array([x, y, z], float)
                    length = np.linalg.norm(direction)
                    if length == 0:
                        continue
                    endpoint = start + .022 * direction / length
                    end_gap = gap(endpoint)
                    if end_gap < .008:
                        continue
                    previous = initial_gap
                    for t in np.linspace(0.0, 1.0, 12)[1:]:
                        current = gap(start + t * (endpoint - start))
                        if current < previous - 1e-7:
                            break
                        previous = current
                    else:
                        candidates.append((end_gap, endpoint))
        if not candidates:
            raise RuntimeError("desk_lamp has no bounded outward final contact escape")
        _, endpoint = max(candidates, key=lambda item: item[0])
        escape = [PointerKeyPose(tuple(endpoint), False, "final contact escape", True, True)]
        start = endpoint

    routes = [[start, destination]]
    # A folded lamp can obstruct a high straight retreat. Try escape routes
    # on either side as well as above; all segments receive the same check.
    for height in (1.28, 1.42, 1.60):
        for x, y in ((.42, -.25), (.42, .40), (-.42, -.25), (-.42, .40)):
            via = np.array([x, y, height])
            routes.append([start, via, destination])
            routes.append([start, np.array([start[0], start[1], height]), via, destination])
    for route in routes:
        if all(clear(a, b) for a, b in zip(route, route[1:])):
            if bool(getattr(getattr(rig, "_env", None), "motion_solver", False)):
                from vifbench.motion.configuration import configuration_trajectory, collision_samples
                plan = configuration_trajectory(route, velocity=np.full(3, .45),
                    acceleration=np.full(3, 1.5), metric_speed_limit=.42)
                if any(gap(point) < .008 for point in collision_samples(plan, spacing=.002)):
                    continue
            return escape + [PointerKeyPose(tuple(p), i == len(route) - 1,
                    "released final rest" if i == len(route) - 1 else "rest clearance", True)
                    for i, p in enumerate(route) if i]

    # Keep the original candidates first: already recorded successful episodes
    # must retain exactly their keys, timing and public actions. A folded shade
    # can leave a narrow exit that none of those long initial segments enters.
    # Search short departures before turning toward a raised clearance key.
    # The sphere has an identity XYZ configuration, so the shared solver times
    # all pass-through keys together; checking the polyline alone is insufficient.
    def checked_route(route):
        if not all(clear(a, b) for a, b in zip(route, route[1:])):
            return None
        if bool(getattr(getattr(rig, "_env", None), "motion_solver", False)):
            from vifbench.motion.configuration import configuration_trajectory, collision_samples
            plan = configuration_trajectory(route, velocity=np.full(3, .45),
                acceleration=np.full(3, 1.5), metric_speed_limit=.42)
            if any(gap(point) < .008 for point in collision_samples(plan, spacing=.002)):
                return None
        return escape + [PointerKeyPose(tuple(p), i == len(route) - 1,
                "released final rest" if i == len(route) - 1 else "rest clearance", True)
                for i, p in enumerate(route) if i]

    directions = []
    for z in (-1., 0., 1.):
        for angle in np.linspace(0., 2. * np.pi, 16, endpoint=False):
            direction = np.array([np.cos(angle), np.sin(angle), z])
            directions.append(direction / np.linalg.norm(direction))
    directions.extend((np.array([0., 0., 1.]), np.array([0., 0., -1.])))

    # Alternative parking is beyond the right camera edge, including the ball's
    # radius. Derive it from the actual transformed camera, never a scene seed.
    camera = mj.mj_name2id(rig.m, mj.mjtObj.mjOBJ_CAMERA, "maincam")
    mj.mj_forward(rig.m, scratch)
    axes = scratch.cam_xmat[camera].reshape(3, 3)
    depth = 1.0
    half_width = depth * np.tan(np.radians(rig.m.cam_fovy[camera] / 2.)) * FRAME_W / FRAME_H
    parking = (scratch.cam_xpos[camera] - depth * axes[:, 2]
               + (half_width + BALL_R + .06) * axes[:, 0])
    for distance in (.04, .08, .14, .22):
        departures = [start + distance * direction for direction in directions]
        # Trying the widest measured endpoint gaps first is deterministic.
        departures.sort(key=gap, reverse=True)
        for departure in departures:
            if not clear(start, departure):
                continue
            keys = checked_route([start, departure, parking])
            if keys is not None:
                return keys
            for lift in (.08, .16, .28):
                raised = departure + np.array([0., 0., lift])
                keys = checked_route([start, departure, raised, parking])
                if keys is not None:
                    return keys
    raise RuntimeError("desk_lamp has no checked clear final retreat")


def execute_key_poses(rig: _BallRig, keys: list[PointerKeyPose]) -> None:
    """Execute strict rest keys as shared C2/TOPP-RA configuration trajectories.

    Non-stop clearance keys belong to one continuous spline. Legacy replay
    retains its explicit old actuator/controller branch.
    """
    native = getattr(rig, "_env", None)
    if keys and bool(getattr(native, "motion_solver", False)):
        from vifbench.motion.configuration import configuration_trajectory, collision_samples
        step = getattr(rig, "_oracle_public_step", native.step)
        pending = []
        def execute_pending():
            if not pending:
                return
            vertices = [rig.ball(), *[np.asarray(key.position) for key in pending]]
            vertices = [point for i, point in enumerate(vertices)
                        if i == 0 or np.linalg.norm(point - vertices[i-1]) > 1e-9]
            if len(vertices) < 2:
                pending.clear()
                return
            plan = configuration_trajectory(vertices, velocity=np.full(3, .45),
                acceleration=np.full(3, 1.5), metric_speed_limit=.42)
            mj = rig._mj
            scratch = mj.MjData(rig.m)
            spec = mj.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mj.mj_stateSize(rig.m, spec))
            mj.mj_getState(rig.m, rig.d, state, spec)
            mj.mj_setState(rig.m, scratch, state, spec)
            for point in collision_samples(plan, spacing=.002):
                scratch.mocap_pos[rig.mc] = point
                mj.mj_forward(rig.m, scratch)
                if any(float(mj.mj_geomDistance(rig.m, scratch, rig.ball_g, geom, .1, None)) < .008
                       for geom in rig.guard_geoms):
                    raise PhysicalActionIncompletableError("planned lamp rest lost its8mm clearance")
            native.motion_diagnostics.append({"kind": "rest", "duration": plan.duration,
                                              "keys": len(pending), "solver": "configuration_trajectory"})
            for _timestamp, point in plan.samples():
                action = np.zeros(7, np.float32)
                action[:3] = point - rig.ball()
                if np.linalg.norm(action[:3]) > .025 + 1e-9:
                    raise PhysicalActionIncompletableError("planned lamp rest exceeds public step cap")
                step({"osc": action.tolist()})
                if np.linalg.norm(rig.ball() - point) > 1e-5:
                    raise PhysicalActionIncompletableError("native lamp did not track its planned rest")
            pending.clear()
        for key in keys:
            if not hasattr(rig, "motion_key_poses"):
                rig.motion_key_poses = []
            rig.motion_key_poses.append(key)
            if key.contact_escape:
                execute_pending()
                action = np.zeros(7, np.float32)
                action[:3] = np.asarray(key.position) - rig.ball()
                if np.linalg.norm(action[:3]) > .022 + 1e-9:
                    raise PhysicalActionIncompletableError("lamp contact escape exceeds22mm bound")
                step({"osc": action.tolist()})
            else:
                pending.append(key)
                if key.stop:
                    execute_pending()
        execute_pending()
        return
    for key in keys:
        _transit(rig, key.position, stop=key.stop, event=key.event,
                 clearance_checked=key.clearance_checked, contact_escape=key.contact_escape)


def _transit(rig: _BallRig, dest, seconds: float | None = None, *,
             stop: bool = False, event: str = "clearance",
             clearance_checked: bool = False, contact_escape: bool = False) -> None:
    key = PointerKeyPose(tuple(float(v) for v in dest), stop, event, clearance_checked, contact_escape)
    if not hasattr(rig, "motion_key_poses"):
        rig.motion_key_poses = []
    rig.motion_key_poses.append(key)
    p0 = rig.ball()
    d = np.asarray(dest, float)
    dist = float(np.linalg.norm(d - p0))
    if contact_escape:
        if dist > .022 + 1e-9 or not rig.guarded(d, phys=True):
            raise RuntimeError("desk_lamp final contact escape rejected by the native guard")
        rig.snap()
        return
    if seconds is None:
        seconds = max(0.7, dist / 0.30)
    n = max(2, int(seconds * FPS))
    dodge = np.zeros(3)
    for i in range(n):
        s = _ease((i + 1) / n)
        p = p0 + (d - p0) * s
        if clearance_checked:
            if not rig.guarded(p, phys=True):
                raise RuntimeError("desk_lamp final retreat was rejected by the native guard")
            rig.snap()
            continue
        p[2] += 0.5 * min(0.08, 0.3 * dist) * math.sin(math.pi * s)
        kk = fk(rig.lamp_th())
        out = p - LAMP_POS
        out[2] = 0.0
        nn = np.linalg.norm(out)
        out = out / nn if nn > 1e-9 else np.array([1.0, 0.0, 0.0])
        step = np.array([0.0, 0.0, 0.007]) + out * 0.005
        if s < 0.85:
            for _ in range(20):
                q = p + dodge
                clear = min(bell_clear(q, kk),
                            min(_pt_seg(q, a, b) - r
                                for a, b, r, _n in _parts(kk)))
                if clear > BALL_R + 0.008 or np.linalg.norm(dodge) > 0.15:
                    break
                dodge += step
            if np.linalg.norm(dodge) > 0:
                q = p + dodge
                clear = min(bell_clear(q, kk),
                            min(_pt_seg(q, a, b) - r
                                for a, b, r, _n in _parts(kk)))
                if clear > BALL_R + 0.03:
                    dodge *= 0.90
        else:
            dodge *= 0.80
        if not rig.guarded(p + dodge, phys=True):
            dodge += step * 1.5
        rig.snap()


def _stage(rig: _BallRig, k: int, goal_rad: np.ndarray, *, transit=None) -> float:
    used: set = set()
    err = abs(rig.lamp_th()[k] - goal_rad[k])
    for _attempt in range(5):
        th = rig.lamp_th()
        tgt = th.copy()
        tgt[k] = goal_rad[k]
        delta = tgt - th
        if abs(delta[k]) < math.radians(4.0):
            return abs(delta[k])
        sign = float(np.sign(delta[k]))
        cand, ci = best_push(rig, k, th, sign, used)
        if cand is None:
            break

        def ball_of(th_c, press):
            pw, nw = cand_world(cand, fk(th_c))
            return pw + nw * (BALL_R - press), nw

        c0, nw0 = ball_of(th, -0.004)
        # Only the last 3cm of strict contact entry/withdrawal is straight.
        # Longer free-space travel belongs to the curved transit solver.
        strict_contact = getattr(rig, "depth_hard", DEPTH_HARD) <= .001
        contact_standoff = .03 if strict_contact else .06
        key = PointerKeyPose(tuple(c0 + nw0 * contact_standoff), False, "contact approach")
        from vifbench.motion.lamp_ball import TransitPlanningError
        before_ball, before_angles = rig.ball().copy(), rig.lamp_th().copy()
        before_time = float(rig.d.time)
        backend = getattr(rig, "_env", None)
        before_public_time = getattr(backend, "_sim_time", None)
        try:
            if transit is None:
                execute_key_poses(rig, [key])
            else:
                if not hasattr(rig, "motion_key_poses"):
                    rig.motion_key_poses = []
                rig.motion_key_poses.append(key)
                transit(rig, key.position)
        except TransitPlanningError:
            # This candidate has no pre-action free-space route. Try another
            # contact within the existing five-attempt budget. Tracking and
            # actual physics failures are intentionally not retried here.
            if (float(rig.d.time) != before_time
                    or getattr(backend, "_sim_time", None) != before_public_time
                    or not np.array_equal(rig.ball(), before_ball)
                    or not np.array_equal(rig.lamp_th(), before_angles)):
                raise
            used.add(ci)
            continue
        p0 = rig.ball()
        n_dn = max(2, int((.25 if strict_contact else .5) * FPS))
        idn = 0
        for _ in range(n_dn * 3):
            if idn >= n_dn:
                break
            s = _ease((idn + 1) / n_dn)
            if rig.guarded(p0 + (c0 - p0) * s, phys=True):
                idn += 1
            rig.snap()

        arc = 0.0
        prev = c0
        for ss in np.linspace(0.1, 1.0, 10):
            cur, _n = ball_of(th + delta * ss, 0.0)
            arc += float(np.linalg.norm(cur - prev))
            prev = cur
        n = max(2, int(np.clip(arc / 0.11, 2.0, 8.0) * FPS))
        rig.free[:] = False
        rig.free[k] = True
        press = 0.0
        strict_progress = getattr(rig, "depth_hard", DEPTH_HARD) <= .001
        if strict_progress:
            from vifbench.motion.configuration import configuration_trajectory
            progress = configuration_trajectory(
                [[th[k]], [tgt[k]]], velocity=[.30], acceleration=[.60])
        hist: list[float] = []
        s_cnt = 0
        wrong = False
        for _i in range(int(n * 2.2)):
            th_m = rig.lamp_th()
            hist.append(float(th_m[k]))
            if abs(tgt[k] - th_m[k]) < math.radians(1.2):
                break
            if sign * (th_m[k] - th[k]) < -math.radians(8.0):
                wrong = True
                break
            if sign * (th_m[k] - tgt[k]) > math.radians(2.5):
                break
            # near-target slow-down is a CONTROL choice that must not leak
            # into plant dynamics on backends whose recorded actions must
            # replay exactly (the detent env pins nothing; its vel cap is
            # part of the plant and stays constant)
            if not getattr(rig, "plant_constant_velcap", False):
                rig.vel_cap = (
                    0.15 if abs(tgt[k] - th_m[k]) < math.radians(12.0)
                    else 0.45)
            d_meas = -rig.measure()
            stalled = (len(hist) > 6
                       and abs(hist[-1] - hist[-7]) < math.radians(0.25))
            if (len(hist) > 30
                    and abs(hist[-1] - hist[-31]) < math.radians(0.3)):
                break   # this grip is spent: release, re-select
            s_cnt = min(s_cnt + 1, 40) if stalled else max(s_cnt - 2, 0)
            target_depth = getattr(rig, "depth_target", DEPTH_TARGET)
            d_want = target_depth if getattr(rig, "depth_hard", DEPTH_HARD) <= .001 else min(target_depth + 0.00005 * s_cnt, 0.0035)
            if abs(tgt[k] - th_m[k]) < math.radians(10.0):
                d_want = min(d_want, target_depth)
            press = float(np.clip(press + 0.5 * (d_want - d_meas),
                                  -0.035, 0.030))
            th_contact = th_m.copy()
            if strict_progress:
                desired = float(progress.configuration(min(
                    (_i+1)/FPS, progress.duration))[0])
                # Future contact arc is planner output, not a hidden plant
                # hinge target. Bound lead by the actual measured hinge.
                lead = float(np.clip(sign*(desired-th_m[k]), 0., .015))
                th_contact[k] += sign*min(lead, abs(tgt[k]-th_m[k]))
            cmd, _n2 = ball_of(th_contact, press)
            prev_b = rig.ball()
            step_v = cmd - prev_b
            nrm = float(np.linalg.norm(step_v))
            if nrm > 0.008:
                cmd = prev_b + step_v * (0.008 / nrm)
            if not rig.guarded(cmd, phys=True):
                press = max(press - 0.004, -0.035)
            rig.snap()

        if not getattr(rig, "plant_constant_velcap", False):
            rig.vel_cap = 0.45
        th_end = rig.lamp_th()
        rig.hold_angles()
        _pw, nw_e = cand_world(cand, fk(th_end))
        p0 = rig.ball()
        up = p0 + nw_e * contact_standoff
        n_up = max(2, int((.15 if strict_contact else .3) * FPS))
        for i in range(n_up):
            s = _ease((i + 1) / n_up)
            rig.guarded(p0 + (up - p0) * s, phys=True)
            rig.snap()
        if getattr(rig, "depth_hard", DEPTH_HARD) <= .001:
            th_end = rig.lamp_th()
            if rig.measure() < .01:
                raise PhysicalActionIncompletableError(
                    "native withdrawal did not reach the 1cm free-space buffer")
        err = float(abs(th_end[k] - tgt[k]))
        moved = sign * (th_end[k] - th[k])
        if wrong or moved < math.radians(2.0):
            used.add(ci)
        if err < math.radians(STAGE_ACCEPT_DEG):
            return err
    return err


# --------------------------------------------------------------- api

def render_pose(
    goal_deg,
    *,
    scheme: int = 0,
    goal_image_only: bool = False,
    profile: str = "base",
) -> np.ndarray:
    """Render the pointer-ball manipulation from the rest pose to
    goal_deg on the given color scheme. Hard-asserts the two contracts a
    silent regression could otherwise break: worst shipped penetration
    under DEPTH_FAIL, and a final pose within FINAL_TOL_DEG of the goal."""
    goal = np.asarray(goal_deg, float)
    if goal.shape != (5,):
        raise ValueError("desk_lamp render_pose requires five joint angles")
    goal_rad = np.radians(goal)
    rig = _BallRig(scene_xml(int(scheme), profile), INIT_DEG)
    try:
        rig.hold(0.4)
        for k in STAGE_ORDER:
            if abs(goal_rad[k] - math.radians(INIT_DEG[k])) < math.radians(2.5):
                continue
            _stage(rig, k, goal_rad)
        # polish rounds: a stage near the envelope edge can stall in the
        # mid-episode geometry (measured: yaw-to-84 at 11.7 deg residual
        # under a deep elbow) yet free up once every other joint is home
        # -- re-run only the out-of-tolerance joints on the final pose
        for _round in range(2):
            errs = np.abs(rig.lamp_th() - goal_rad)
            stuck = [k for k in STAGE_ORDER
                     if errs[k] > math.radians(STAGE_ACCEPT_DEG)]
            if not stuck:
                break
            for k in stuck:
                _stage(rig, k, goal_rad)
        _transit(rig, np.array([0.42, -0.25, 1.15]), seconds=0.9)
        rig.hold(0.4)
        final_err = np.degrees(np.abs(rig.lamp_th() - goal_rad))
        assert float(final_err.max()) <= FINAL_TOL_DEG, (
            f"desk_lamp render did not reach the goal: "
            f"max joint error {final_err.max():.1f} deg > {FINAL_TOL_DEG}")
        pen = max(0.0, -rig.pen_min) * 1000.0
        assert rig.pen_min > -DEPTH_FAIL, (
            f"desk_lamp render shipped clipping: {pen:.1f} mm")
        frames = np.asarray(rig.frames, dtype=np.uint8)
    finally:
        rig.close()
    if goal_image_only:
        return frames[-1:]
    return frames


def render_test(scheme: int = 0, profile: str = "base") -> np.ndarray:
    """Single still of the test-scheme lamp at the rest pose."""
    rig = _BallRig(scene_xml(int(scheme), profile), INIT_DEG)
    try:
        rig.snap()
        return np.asarray(rig.frames, dtype=np.uint8)[0]
    finally:
        rig.close()


__all__ = [
    "FINAL_TOL_DEG",
    "FPS",
    "bell_clear",
    "best_push",
    "cand_world",
    "fk",
    "render_pose",
    "render_test",
    "scene_xml",
]

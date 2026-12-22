from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from assetgen.parts import Token
from vifbench.core.scene import Scene
from vifbench.envs.tabletop import Trajectory


# desk_lamp: a five-hinge friction desk lamp is
# nudged, joint by joint, from a canonical rest pose until its HEAD reaches
# a target height and beam direction (family d7_head). The manipulator is a small pointer ball
# that can only PUSH (owner decision: contact legibility over dexterity);
# the demo instance is a different COLOR SCHEME of the same lamp topology
# -- the cross-instance transfer this family was built to probe.
#
# Scoring runs on an abstract joint-vector Scene through LampSpecEnv (a
# nudge sets a joint; nothing is rendered). The realistic render (test
# image / demo video) is desk_lamp.render, driven by the same semantic
# target -- the split-scoring-from-rendering architecture box_modules
# established.

JOINTS = ("yaw", "shoulder", "elbow", "head_pitch", "head_lateral")
INIT_DEG = (0.0, 8.0, -16.0, 55.0, 0.0)

# validated manipulation envelope: every bound was reached by the pointer
# pipeline during bring-up (worst residual 5.8 deg, penetration <= 4mm)
RANGES_DEG = ((-85.0, 85.0), (15.0, 62.0), (-145.0, -25.0),
              (20.0, 150.0), (-36.0, 36.0))

# ------------------------------------------------- difficulty profiles
#
# A difficulty ROW is a second registry entry on this SAME family package
# (the box_modules_easy / paper_cut_easy precedent): the A x B cell
# taxonomy, oracle, evaluator and materializer are the same objects, and
# only the generated scene changes. The profile therefore rides on the
# scene spec -- table["lamp"]["profile"] -- so every consumer that
# already reads the Scene (the renderer, the ball env, the recorder)
# picks the difficulty up with no second channel.
#
# "easy" makes the plant PLANAR: yaw (0) and head_lateral (4) are
# PHYSICALLY locked -- render._lamp_xml closes their hard stops onto the
# rest angle and welds them with a MuJoCo <equality> joint constraint,
# and the detent plant in envs.lamp_ball never releases them. Merely
# leaving them un-commanded is not enough: the unpinned plant lets an
# un-commanded joint give way under a neighbour's press, which would
# take the head off-plane and confound the comparison. What is left --
# shoulder, elbow, head_pitch -- all rotate about the same axis, so the
# lamp is a genuine 3-link planar arm.
PROFILE_BASE = "base"
PROFILE_EASY = "easy"
PROFILES = (PROFILE_BASE, PROFILE_EASY)
LOCKED_JOINTS: dict[str, tuple[int, ...]] = {
    PROFILE_BASE: (),
    PROFILE_EASY: (0, 4),
}


def locked_joints(profile: str | None) -> tuple[int, ...]:
    key = PROFILE_BASE if profile is None else str(profile)
    if key not in LOCKED_JOINTS:
        raise ValueError(f"unknown desk_lamp profile: {profile!r}")
    return LOCKED_JOINTS[key]


def ranges_for(profile: str | None) -> tuple[tuple[float, float], ...]:
    """The SAMPLING envelope under a profile. A locked joint may only be
    commanded to its rest angle, which is where the weld holds it."""

    locked = locked_joints(profile)
    return tuple(
        (float(INIT_DEG[index]), float(INIT_DEG[index]))
        if index in locked
        else (float(low), float(high))
        for index, (low, high) in enumerate(RANGES_DEG)
    )

# elbow first (clean at the rest pose); the folded shoulder is then
# shade-driven; yaw needs the folded lever; head joints last
STAGE_ORDER = (2, 0, 1, 3, 4)
STAGE_SKIP_DEG = 2.5     # RENDERER-only: joints closer than this to init
                         # get no physical stage (the abstract script
                         # includes every joint that differs at all --
                         # the own-score-exactly-1.0 contract)

TOL_DEG = 10.0           # per-joint tolerance of the pose_* diagnostics (not the criterion)
SCALE_DEG = 60.0         # per-joint credit falloff of the pose_* diagnostics

# minimum joint-space separation, degrees
SEP_INIT_LINF = 25.0     # every goal vs the rest pose
SEP_PAIR_LINF = 25.0     # each task pair, largest joint difference
SEP_PAIR_L1 = 70.0       # each task pair, total difference

# six color schemes of the SAME lamp topology: (arm, base, shade) rgba
SCHEMES = (
    ("0.78 0.24 0.18 1", "0.30 0.32 0.36 1", "0.93 0.72 0.32 1"),
    ("0.16 0.16 0.18 1", "0.14 0.14 0.16 1", "0.22 0.22 0.24 1"),
    ("0.88 0.86 0.82 1", "0.62 0.62 0.64 1", "0.94 0.90 0.80 1"),
    ("0.34 0.42 0.55 1", "0.30 0.34 0.42 1", "0.75 0.77 0.80 1"),
    ("0.20 0.36 0.28 1", "0.22 0.28 0.24 1", "0.80 0.62 0.28 1"),
    ("0.55 0.40 0.26 1", "0.38 0.28 0.20 1", "0.22 0.34 0.28 1"),
)


def evaluation_scheme(seed: int) -> int:
    """reserved instances; none of the six training finishes is reused."""
    if not (10600 <= seed < 10650 or 11000 <= seed < 11055):  # 10630-10649: val spares/hard; 11050-11054: he spares
        raise ValueError('no reserved lamp scene at this allocation seed')
    return 100000 + seed


def scheme_colors(scheme: int) -> tuple[str, str, str]:
    if 0 <= scheme < len(SCHEMES):
        return SCHEMES[scheme]
    seed = scheme - 100000
    evaluation_scheme(seed)  # Refuse arbitrary or training-seed instance IDs.
    import colorsys
    index = seed - 10600 if seed < 10630 else 30 + seed - 11000
    hue = (0.08 + index * 0.61803398875) % 1.0
    return tuple(' '.join(f'{v:.6f}' for v in (*colorsys.hsv_to_rgb(
        hue, saturation, value), 1.0)) for saturation, value in
        ((0.22, 0.58), (0.15, 0.34), (0.16, 0.74)))


def camera(rng: np.random.Generator) -> dict[str, Any]:
    azimuth = math.radians(float(rng.uniform(126.0, 140.0)))
    distance = float(rng.uniform(0.55, 0.62))
    height = float(rng.uniform(0.46, 0.52))
    position = np.asarray(
        [distance * math.cos(azimuth), distance * math.sin(azimuth), height]
    )
    forward = -position / np.linalg.norm(position)
    xaxis = np.cross(forward, np.asarray([0.0, 0.0, 1.0]))
    xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(xaxis, forward)
    return {
        "name": "test",
        "pos": position.tolist(),
        "xyaxes": np.concatenate((xaxis, yaxis)).tolist(),
        "resolution": [640, 512],
        "fovy": float(rng.uniform(34.0, 38.0)),
        "rotation_deg": math.degrees(azimuth),
        "distance": distance,
        "height": height,
    }


def scene(
    rng: np.random.Generator,
    video_instruction: bool,
    schemes: tuple[int, int],
    profile: str = PROFILE_BASE,
    init_deg: Any = None,
) -> Scene:
    """Query lamp and demo lamp are the SAME topology in different color
    schemes (schemes = (test_scheme, demo_scheme), always distinct):
    the layout perturbation of this family is the instance swap itself.

    ``init_deg`` is the lamp's start pose. The hard row samples one per
    test case (initvar.py) and passes it to both scenes; None keeps the
    canonical INIT_DEG (the easy row)."""
    scheme = int(schemes[1] if video_instruction else schemes[0])
    marker = Token(sides=6, radius=0.030, thickness=0.020,
                   material="powder_sand").spec()
    marker.update({"id": "lamp_marker"})
    table: dict[str, Any] = {
        "size": [0.30, 0.24, 0.010],
        "material": "oak",
        "mode": "lamp",
        "start_marker": [-0.20, -0.15],
        "start_marker_visible": False,
        "lamp": {
            "scheme": scheme,
            "init_deg": [float(v) for v in (INIT_DEG if init_deg is None else init_deg)],
        },
    }
    # the base row's Scene is byte-identical to the pre-difficulty one:
    # the key appears only when a non-default profile is asked for, so
    # every recorded uid, goal bank and golden dump stays valid
    if str(profile) != PROFILE_BASE:
        locked_joints(profile)          # validate
        table["lamp"]["profile"] = str(profile)
    return Scene(
        parts=[(marker, {"xy": [0.0, 0.10], "yaw": 0.0})],
        table=table,
        camera=camera(rng),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


# the instruction lamp shares the test lamp's base and start pose.
# Accept the old environment value as an inert alias so inherited a simulator machine settings
# cannot restore the withdrawn wedge. Frame helpers below still read old states.
DEMO_TRANSFORM_ENV = "VIF_LAMP_DEMO_TRANSFORM"
DEMO_TRANSFORMS = ("", "base_v1")
BASE_POINT = (0.0, 0.10, 0.72)


def demo_transform_mode() -> str:
    import os

    mode = os.environ.get(DEMO_TRANSFORM_ENV, "").strip().lower()
    if mode not in DEMO_TRANSFORMS:
        raise ValueError(f"{DEMO_TRANSFORM_ENV} must be one of {DEMO_TRANSFORMS}, got {mode!r}")
    return ""


def base_transform_of(scene_value: Any) -> dict[str, float] | None:
    """The scene's lamp base transform, or None (the unmoved lamp)."""

    value = _lamp_config(scene_value).get("base_transform")
    return None if value is None else {k: float(v) for k, v in value.items()}


def base_rotation(transform: dict[str, float] | None) -> np.ndarray:
    """R(yaw about z) @ R(tilt about the lamp's y axis)."""

    if not transform:
        return np.eye(3)
    yaw = math.radians(float(transform.get("yaw_deg", 0.0)))
    tilt = math.radians(float(transform.get("tilt_deg", 0.0)))
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(tilt), math.sin(tilt)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return rz @ ry


def world_from_sim(points: Any, transform: dict[str, float] | None) -> np.ndarray:
    """Room coordinates of lamp-frame (simulator) points."""

    pts = np.asarray(points, dtype=float)
    if not transform:
        return pts.copy()
    base = np.asarray(BASE_POINT)
    lift = np.array([0.0, 0.0, float(transform.get("riser_m", 0.0))])
    return (pts - base) @ base_rotation(transform).T + base + lift


def sim_from_world(points: Any, transform: dict[str, float] | None) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if not transform:
        return pts.copy()
    base = np.asarray(BASE_POINT)
    lift = np.array([0.0, 0.0, float(transform.get("riser_m", 0.0))])
    return (pts - base - lift) @ base_rotation(transform) + base


def world_head_pose(joints_deg: Any, transform: dict[str, float] | None) -> tuple[float, list[float]]:
    """head_pose of a lamp whose base is moved by ``transform``."""

    if not transform:
        return head_pose(joints_deg)
    from . import render          # lazy: render imports this module

    position, frame = render.fk(np.radians(np.asarray(joints_deg, dtype=float)))["lp_head"]
    world = world_from_sim(np.asarray(position, dtype=float), transform)
    axis = base_rotation(transform) @ (np.asarray(frame, dtype=float) @ np.array([0.0, 0.0, 1.0]))
    axis = axis / float(np.linalg.norm(axis))
    return float(world[2]) * 1000.0, [float(v) for v in axis]


def _lamp_config(scene_value: Any) -> dict[str, Any]:
    if hasattr(scene_value, "table") and not isinstance(scene_value, dict):
        return scene_value.table["lamp"]
    return scene_value["table"]["lamp"]


def scene_profile(scene_value: Any) -> str:
    """The difficulty profile a generated Scene carries (default base)."""

    profile = str(_lamp_config(scene_value).get("profile", PROFILE_BASE))
    locked_joints(profile)              # validate
    return profile


class LampSpecEnv:
    """Abstract nudge machine over the five lamp joints.

    A step {"nudge": [joint, target_deg]} sets one joint to the target,
    clamped to the plant's PHYSICAL hard stops (``stop_ranges_for``: the
    sampling envelope plus the stop slop, a locked joint collapsed onto
    its rest angle). Not to the sampling envelope: a d7_head goal is a
    RECORDED pose and the physical plant genuinely rests up to
    HEAD_STOP_SLOP_DEG past the envelope (the elbow on its -153 deg
    stop in most easy-row tasks), so an env that clamped to the
    envelope could not reach the goal it is scored against. Measured
    2026-09-24 (spec oracle, first 30 bank seeds): easy 73/81 own-goal,
    base 82/87, every miss a task whose goal_deg sat past the
    envelope; every miss a 30-45 mm head-height error from the 8 deg
    the clamp took off. Nothing renders; the K x K gate and calibration
    run here (split scoring from rendering)."""

    def __init__(self) -> None:
        self.joints: list[float] = list(INIT_DEG)
        self.scheme = 0
        self.profile = PROFILE_BASE
        self.trajectory = Trajectory()

    def reset(self, scene_value: Any) -> dict[str, Any]:
        lamp = _lamp_config(scene_value)
        init = [float(v) for v in lamp["init_deg"]]
        if len(init) != len(JOINTS):
            raise ValueError("desk_lamp scene must carry five init angles")
        self.joints = init
        self.scheme = int(lamp["scheme"])
        self.profile = scene_profile(scene_value)
        self.base_transform = base_transform_of(scene_value)
        self.trajectory = Trajectory()
        return self.state()

    def state(self) -> dict[str, Any]:
        state = {
            "family": "desk_lamp",
            "joints_deg": [round(float(v), 6) for v in self.joints],
            "scheme": int(self.scheme),
        }
        if getattr(self, "base_transform", None):
            state["base_transform"] = dict(self.base_transform)
        return state

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        nudge = action.get("nudge")
        if not isinstance(nudge, (list, tuple)) or len(nudge) != 2:
            raise ValueError(f"unsupported desk_lamp action: {action!r}")
        joint = int(nudge[0])
        if not 0 <= joint < len(JOINTS):
            raise ValueError(f"desk_lamp joint index out of range: {joint}")
        target = float(nudge[1])
        # the reachable set is the physical plant's: the hard stops, not
        # the sampling envelope. A locked joint's stops collapse onto its
        # rest angle, so the abstract env cannot move it either (the
        # physical plant welds it).
        low, high = stop_ranges_for(self.profile)[joint]
        clamped = min(max(target, low), high)
        self.joints[joint] = clamped
        self.trajectory.actions.append({"nudge": [joint, target]})
        self.trajectory.times.append(float(len(self.trajectory.times)))
        self.trajectory.events.append(
            {
                "kind": "nudge",
                "joint": joint,
                "joint_name": JOINTS[joint],
                "target_deg": clamped,
                "clamped": bool(clamped != target),
            }
        )
        return self.state(), False, {"joint": joint, "target_deg": clamped}

    def close(self) -> None:
        return None


def script_for_pose(
    scene_value: Any,
    goal_deg: list[float],
) -> list[dict[str, Any]]:
    """Deterministic staged-nudge plan; reads the Scene only. One
    stage per joint that must move, in the fixed manipulation order the
    pointer pipeline validated (elbow -> yaw -> shoulder -> head)."""
    lamp = _lamp_config(scene_value)
    init = [float(v) for v in lamp["init_deg"]]
    if len(goal_deg) != len(JOINTS):
        raise ValueError("desk_lamp goal must have five joint angles")
    script: list[dict[str, Any]] = []
    timestamp = 0.0
    # TWO passes over the stage order. On the abstract env the second
    # pass is an idempotent re-set (the own-score contract is
    # unchanged); on the physical detent-joint execution backend it repairs the
    # cross-joint drift a firm press can cause (measured: the shoulder
    # stage intermittently tripping the yaw detent).
    for _pass in range(2):
        for joint in STAGE_ORDER:
            target = float(goal_deg[joint])
            if abs(target - init[joint]) <= 1e-9:
                continue
            timestamp += max(0.8, abs(target - init[joint]) / 40.0)
            script.append({"nudge": [joint, target], "t": round(timestamp, 9)})
    return script


def replay_script(
    scene_value: Scene,
    script: list[dict[str, Any]],
) -> tuple[Trajectory, dict[str, Any]]:
    env = LampSpecEnv()
    env.reset(scene_value)
    for row in script:
        if "nudge" in row:
            env.step({"nudge": copy.deepcopy(row["nudge"])})
        else:
            raise ValueError(f"unsupported desk_lamp script row: {row!r}")
    return env.trajectory, env.state()


def pose_metrics(
    final_state: dict[str, Any],
    goal_deg: list[float],
) -> dict[str, Any]:
    joints = final_state.get("joints_deg")
    if not isinstance(joints, list) or len(joints) != len(JOINTS):
        raise TypeError("desk_lamp final_state.joints_deg must have five angles")
    errors = [abs(float(j) - float(g)) for j, g in zip(joints, goal_deg)]
    credits = [min(max(1.0 - err / SCALE_DEG, 0.0), 1.0) for err in errors]
    return {
        "errors_deg": [round(v, 6) for v in errors],
        "max_error_deg": round(max(errors), 6),
        "within_tol": sum(1 for err in errors if err <= TOL_DEG),
        "expected": len(JOINTS),
        "score": float(round(sum(credits) / len(credits), 9)),
    }


def valid_goal(
    goal_deg: list[float] | tuple[float, ...],
    profile: str = PROFILE_BASE,
) -> bool:
    return (
        len(goal_deg) == len(JOINTS)
        and all(
            low - 1e-9 <= float(v) <= high + 1e-9
            for v, (low, high) in zip(goal_deg, ranges_for(profile))
        )
    )


# ----------------------------------------------------------- head pose
#
# The d7_head redefinition of this family. Two changes, both measured:
#
# 1. The criterion is the LAMP HEAD, not the joint vector. The joints
#    are wildly unequal contributors -- 10 deg of head_pitch moves the
#    head 0 mm while 10 deg of shoulder moves it 48 mm -- so a uniform
#    per-joint tolerance scores something the instruction never states.
#    (Redundancy is NOT the reason: the joint->head map is nearly
#    injective, 9 of 16110 recorded pairs collide.)
# 2. The goal is RECORDED, not demanded. The robot execution backend's
#    ``_SampledRig`` disables the helper-hand joint pinning that
#    ``render.render_pose`` relies on, so the scripted oracle fails to
#    move a demanded joint at all in 10.7% of cases and misses the goal
#    in 47% of episodes. ``build_lamp_goalbank.py`` therefore runs the
#    UNPINNED oracle and takes whatever head pose it reaches as the
#    goal: reachability is true by construction and admission is ~100%.
#
# Scoring uses TWO components -- head height and the single angle
# between the achieved and goal beam axes. Azimuth and elevation exist
# only to STATE the goal in words; scoring never splits them, which is
# what removes the near-vertical degeneracy the 3-component scheme had.

HEAD_TAU_HEIGHT_MM = 30.0        # success tolerance: head height
HEAD_TAU_BEAM_DEG = 15.0         # success tolerance: beam-axis angle
HEAD_TAU = (HEAD_TAU_HEIGHT_MM, HEAD_TAU_BEAM_DEG)

# grids the instruction quantises the goal onto before stating it
HEAD_QUANT_HEIGHT_MM = 50.0
HEAD_QUANT_AZIMUTH_DEG = 15.0
HEAD_QUANT_ELEVATION_DEG = 10.0

# Flat top: full credit anywhere inside the error the quantisation
# itself injects (half a height cell = 0.83 tau; the measured median
# axis error of the az/el grid = 0.26 tau). Nothing may be punished for
# the rounding the wording performs.
HEAD_D0 = (0.83, 0.26)

# ------------------------------------------- per-row head parameters
#
# The three numbers above are the FIVE-JOINT row's. A difficulty row is
# a different machine, so its grid, tolerance and flat top are its own
# constants, keyed by profile; the base entry repeats the module-level
# values verbatim so every existing bank, golden dump and caller is
# byte-unchanged.
#
# easy (planar). Welding yaw and head_lateral collapses azimuth
# to exactly {0, 180} deg, and with hard's grid inherited unchanged the
# row had 108 distinct quantised goals against hard's 794. Its
# achieved-pose error was then bounded ENTIRELY by the quantisation and
# not by the plant: height max 24.90 mm against the 25 mm half-cell,
# beam max 5.00 deg = exactly half the 10 deg elevation cell. Halving
# the height and elevation cells doubles the vocabulary to 232 goals
# (13 heights x 2 azimuths x 37 elevations) and halves the most-reused
# goal's share, 7.3% -> 3.7%.
#
# TAU stays (30 mm, 15 deg) for this row, and that is a MEASURED
# result, not an inheritance:
#   * lower bound -- the planar plant imposes none. Measured on 24
#     commanded poses through the unpinned oracle: repeatability over
#     repeats is exactly 0.000 mm / 0.000 deg, and the achieved pose
#     does not depend on the scene draw at all (0.000 mm / 0.000 deg
#     over 72 scenes). The reachable head-pose set is dense -- nearest
#     neighbour over 1363 recorded poses is 0.000 mm / 0.032 deg median.
#     The only floor left is the new grid's own half-cell, 12.5 mm /
#     2.5 deg.
#   * upper bound -- half the smallest within-test-case separation the
#     resample constraint can deliver. Over admissible random triples
#     the first-try pass rate at this grid is 0.43 at (30, 15) and only
#     rises as TAU falls (0.57 at (20, 10), 0.77 at (12.5, 5)), so
#     (30, 15) already sits AT the ceiling.
#   * inside that window the binding quantity is the policy's own
#     precision, and the row's measured within-tolerance rates (0.455
#     height / 0.545 beam) say the top of the window is where the row
#     can still be scored at all. Tightening TAU would buy resample
#     relief the row has already paid for and cost success rate.
# d0 is recomputed from the new grid, as hard's was: the height floor
# is half a height cell in tau (12.5 / 30 = 0.42) and the beam floor is
# the MEASURED median axis error the az/el grid injects (1.217 deg /
# 15 = 0.08), down from (0.83, 0.26).
HEAD_PARAMS: dict[str, dict[str, tuple[float, ...]]] = {
    PROFILE_BASE: {
        "quant": (HEAD_QUANT_HEIGHT_MM, HEAD_QUANT_AZIMUTH_DEG,
                  HEAD_QUANT_ELEVATION_DEG),
        "tau": HEAD_TAU,
        "d0": HEAD_D0,
    },
    PROFILE_EASY: {
        "quant": (25.0, 15.0, 5.0),
        "tau": (30.0, 15.0),
        "d0": (0.42, 0.08),
    },
}


def head_params(profile: str | None = None) -> dict[str, tuple[float, ...]]:
    """The head grid / tolerance / flat top of one difficulty row."""

    key = PROFILE_BASE if profile is None else str(profile)
    if key not in HEAD_PARAMS:
        raise ValueError(f"unknown desk_lamp profile: {profile!r}")
    return HEAD_PARAMS[key]


def head_quant(profile: str | None = None) -> tuple[float, float, float]:
    quant = head_params(profile)["quant"]
    return float(quant[0]), float(quant[1]), float(quant[2])


def head_tau(profile: str | None = None) -> tuple[float, float]:
    tau = head_params(profile)["tau"]
    return float(tau[0]), float(tau[1])


def head_d0(profile: str | None = None) -> tuple[float, float]:
    d0 = head_params(profile)["d0"]
    return float(d0[0]), float(d0[1])

# distinguishability floor used when the goal bank is built: within a
# test case, some scoring component of every ordered task pair must differ
# by more than this many tau
HEAD_SEP_TAU = 2.0

HEAD_OWN_SCORE_FLOOR = 0.90      # an own-goal replay may lose only the
                                 # residual quantisation slack

# RANGES_DEG is the SAMPLING envelope -- what the pointer pipeline is
# allowed to command. render._lamp_xml puts the physical hard stops 8
# deg outside it, and the unpinned plant genuinely rests out there
# (measured: 19 of 60 recorded end states, worst 8.2 deg past). A
# RECORDED pose is therefore validated against the stops, never against
# the sampling envelope: clamping it into RANGES_DEG describes a pose
# the replay does not reach and silently breaks the goal.
HEAD_STOP_SLOP_DEG = 8.0
# MuJoCo joint limits are soft constraints, so a joint driven into its
# stop rests a fraction of a degree past it (measured worst: 0.16 deg
# over 60 recorded end states). One degree of give covers it.
HEAD_STOP_MARGIN_DEG = 1.0


def stop_ranges_for(profile: str | None) -> tuple[tuple[float, float], ...]:
    """The REACHABLE envelope under a profile: the physical hard stops
    (HEAD_STOP_SLOP_DEG outside the sampling envelope) plus the solver's
    soft-limit give, a locked joint collapsed onto its rest angle. This
    is the set a recorded pose may lie in (``valid_achieved_pose``) and
    therefore the set the abstract ``LampSpecEnv`` must be able to set."""

    locked = locked_joints(profile)
    slack = HEAD_STOP_SLOP_DEG + HEAD_STOP_MARGIN_DEG
    return tuple(
        (float(INIT_DEG[index]), float(INIT_DEG[index]))
        if index in locked
        else (float(low) - slack, float(high) + slack)
        for index, (low, high) in enumerate(RANGES_DEG)
    )


def valid_achieved_pose(joints_deg: Any) -> bool:
    """A MEASURED pose is legal anywhere inside the physical hard
    stops, which sit HEAD_STOP_SLOP_DEG outside the sampling envelope,
    plus the solver's soft-limit give (the base row's stops: a locked
    easy-row joint is checked against its rest angle by the caller)."""

    values = list(joints_deg)
    if len(values) != len(JOINTS):
        return False
    return all(
        low <= float(v) <= high
        for v, (low, high) in zip(values, stop_ranges_for(PROFILE_BASE))
    )


def head_pose(joints_deg: Any) -> tuple[float, list[float]]:
    """Joint vector (degrees) -> (head height in mm, unit beam axis).

    The beam axis is the head frame's local +z, which is the real light
    direction: the scene XML lights the head with ``dir="0 0 1"``."""

    from . import render          # lazy: render imports this module

    angles = np.asarray(joints_deg, dtype=float).reshape(-1)
    if angles.shape != (len(JOINTS),):
        raise ValueError("desk_lamp head pose needs five joint angles")
    position, frame = render.fk(np.radians(angles))["lp_head"]
    axis = np.asarray(frame, dtype=float) @ np.array([0.0, 0.0, 1.0])
    norm = float(np.linalg.norm(axis))
    if not norm > 0.0:
        raise ValueError("degenerate desk_lamp head frame")
    axis = axis / norm
    return float(position[2]) * 1000.0, [float(v) for v in axis]


def head_azimuth_elevation(axis: Any) -> tuple[float, float]:
    """Unit beam axis -> (azimuth in [0, 360), elevation in [-90, 90])."""

    vector = np.asarray(axis, dtype=float).reshape(-1)
    if vector.shape != (3,):
        raise ValueError("desk_lamp beam axis must be a 3-vector")
    azimuth = (math.degrees(math.atan2(float(vector[1]), float(vector[0])))
               + 360.0) % 360.0
    elevation = math.degrees(
        math.asin(float(np.clip(float(vector[2]), -1.0, 1.0)))
    )
    return float(azimuth), float(elevation)


def axis_from_azimuth_elevation(
    azimuth_deg: float,
    elevation_deg: float,
) -> list[float]:
    azimuth = math.radians(float(azimuth_deg))
    elevation = math.radians(float(elevation_deg))
    return [
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
    ]


def _snap(value: float, step: float) -> float:
    return float(round(float(value) / float(step)) * float(step)) + 0.0


def quantize_head_goal(
    height_mm: float,
    azimuth_deg: float,
    elevation_deg: float,
    profile: str | None = None,
) -> dict[str, float]:
    height_step, azimuth_step, elevation_step = head_quant(profile)
    return {
        "height_mm": _snap(height_mm, height_step),
        "azimuth_deg": _snap(azimuth_deg, azimuth_step) % 360.0,
        "elevation_deg": _snap(elevation_deg, elevation_step),
    }


def head_goal_from_joints(
    joints_deg: Any,
    profile: str | None = None,
) -> dict[str, float]:
    """The quantised goal an achieved joint vector defines."""

    height_mm, axis = head_pose(joints_deg)
    azimuth, elevation = head_azimuth_elevation(axis)
    return quantize_head_goal(height_mm, azimuth, elevation, profile)


def valid_head_goal(goal_head: Any) -> bool:
    if not isinstance(goal_head, dict):
        return False
    keys = ("height_mm", "azimuth_deg", "elevation_deg")
    if set(goal_head) != set(keys):
        return False
    try:
        values = [float(goal_head[key]) for key in keys]
    except (TypeError, ValueError):
        return False
    return (
        all(math.isfinite(v) for v in values)
        and 0.0 <= values[1] < 360.0
        and -90.0 <= values[2] <= 90.0
    )


def head_errors(
    height_mm: float,
    axis: Any,
    goal_head: dict[str, float],
) -> tuple[float, float]:
    """(height error in mm, beam-axis angle in deg) against a goal."""

    if not valid_head_goal(goal_head):
        raise ValueError(f"malformed desk_lamp head goal: {goal_head!r}")
    goal_axis = np.asarray(
        axis_from_azimuth_elevation(
            goal_head["azimuth_deg"], goal_head["elevation_deg"]
        ),
        dtype=float,
    )
    vector = np.asarray(axis, dtype=float).reshape(-1)
    dot = float(np.clip(float(np.dot(vector, goal_axis)), -1.0, 1.0))
    return (
        abs(float(height_mm) - float(goal_head["height_mm"])),
        float(math.degrees(math.acos(dot))),
    )


def head_u(
    height_mm: float,
    axis: Any,
    goal_head: dict[str, float],
    profile: str | None = None,
) -> tuple[float, float]:
    """The two errors in units of their tolerance (the scoring space)."""

    height_err, beam_err = head_errors(height_mm, axis, goal_head)
    tau_height, tau_beam = head_tau(profile)
    return height_err / tau_height, beam_err / tau_beam


def head_score(u: Any, profile: str | None = None) -> float:
    """Flat-topped Gaussian over the tolerance-normalized errors."""

    values = [float(v) for v in u]
    slack = [max(0.0, value - floor)
             for value, floor in zip(values, head_d0(profile))]
    return float(
        math.exp(-sum(s * s for s in slack) / float(len(slack)) / 2.0)
    )


def head_distinguishable(
    height_mm: float,
    axis: Any,
    goal_head: dict[str, float],
    profile: str | None = None,
) -> bool:
    """True when a head pose is unambiguously NOT at a goal (the goal
    bank's within-test-case resample constraint)."""

    return max(head_u(height_mm, axis, goal_head, profile)) > HEAD_SEP_TAU


def head_metrics(
    final_state: dict[str, Any],
    goal_head: dict[str, float],
    profile: str | None = None,
) -> dict[str, Any]:
    joints = final_state.get("joints_deg")
    if not isinstance(joints, list) or len(joints) != len(JOINTS):
        raise TypeError("desk_lamp final_state.joints_deg must have five angles")
    # a lamp whose base is moved (demo-scene transform base_v1) is scored
    # in the room, like every other lamp
    height_mm, axis = world_head_pose(joints, final_state.get("base_transform"))
    azimuth, elevation = head_azimuth_elevation(axis)
    height_err, beam_err = head_errors(height_mm, axis, goal_head)
    tau_height, tau_beam = head_tau(profile)
    u_height = height_err / tau_height
    u_beam = beam_err / tau_beam
    within_height = bool(u_height <= 1.0)
    within_beam = bool(u_beam <= 1.0)
    return {
        "height_mm": round(height_mm, 6),
        "azimuth_deg": round(azimuth, 6),
        "elevation_deg": round(elevation, 6),
        "axis": [round(float(v), 9) for v in axis],
        "height_err_mm": round(height_err, 6),
        "beam_err_deg": round(beam_err, 6),
        "u_height": round(u_height, 9),
        "u_beam": round(u_beam, 9),
        "within_tol_height": within_height,
        "within_tol_beam": within_beam,
        "within_tol": int(within_height) + int(within_beam),
        "expected": 2,
        "tau_height_mm": float(tau_height),
        "tau_beam_deg": float(tau_beam),
        "score": round(head_score((u_height, u_beam), profile), 9),
        "success": bool(within_height and within_beam),
    }


__all__ = [
    "DEMO_TRANSFORMS",
    "DEMO_TRANSFORM_ENV",
    "HEAD_D0",
    "HEAD_PARAMS",
    "HEAD_OWN_SCORE_FLOOR",
    "HEAD_QUANT_AZIMUTH_DEG",
    "HEAD_QUANT_ELEVATION_DEG",
    "HEAD_QUANT_HEIGHT_MM",
    "HEAD_SEP_TAU",
    "HEAD_STOP_MARGIN_DEG",
    "HEAD_STOP_SLOP_DEG",
    "HEAD_TAU",
    "HEAD_TAU_BEAM_DEG",
    "HEAD_TAU_HEIGHT_MM",
    "INIT_DEG",
    "JOINTS",
    "LOCKED_JOINTS",
    "LampSpecEnv",
    "PROFILES",
    "PROFILE_BASE",
    "PROFILE_EASY",
    "RANGES_DEG",
    "SCALE_DEG",
    "SCHEMES",
    "SEP_INIT_LINF",
    "SEP_PAIR_L1",
    "SEP_PAIR_LINF",
    "STAGE_ORDER",
    "STAGE_SKIP_DEG",
    "TOL_DEG",
    "axis_from_azimuth_elevation",
    "camera",
    "demo_transform_mode",
    "head_azimuth_elevation",
    "head_distinguishable",
    "head_errors",
    "head_d0",
    "head_goal_from_joints",
    "head_metrics",
    "head_params",
    "head_quant",
    "head_pose",
    "head_score",
    "head_tau",
    "head_u",
    "locked_joints",
    "pose_metrics",
    "quantize_head_goal",
    "ranges_for",
    "replay_script",
    "base_transform_of",
    "base_rotation",
    "sim_from_world",
    "world_from_sim",
    "world_head_pose",
    "scene",
    "scene_profile",
    "script_for_pose",
    "stop_ranges_for",
    "valid_achieved_pose",
    "valid_goal",
    "valid_head_goal",
]

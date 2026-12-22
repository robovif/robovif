"""Per-test-case initial lamp pose for the five-joint (hard, profile "base") row.

Decided 2026-10-30. Every hard test case carries its own sampled start
pose in ``table["lamp"]["init_deg"]``; the instruction and test scenes share
it, the fixed pointer-ball start and the three goals. The easy row keeps the
canonical ``INIT_DEG``.

Why: with one start pose every training episode begins from the same lamp
state, so closed-loop errors move the lamp into states no episode covers.

Generation stays simulator-free. ``scripts/build_lamp_initvar_bank.py``
runs the native plant offline: it samples a start pose, rejects poses that
touch the desk or the lamp itself, leave the camera view, sit near the
pointer's start, or drift, then pushes the lamp from that pose toward
sampled commands with the native oracle's nudge sequence. The plant-ACHIEVED
head pose is the goal (as in the recorded v3/v4 banks). The generator only
reads the resulting bank, ``goalbank_head_initvar.json``.

Splits (reservation ``furniture_slabs_v1``, hard cell 975-1025 mm
head height, training goals more than 35 mm outside it):
  train            seeds 10000-10599, goals in the training region
  validation       the training cases themselves: seed 10600+i is train 10000+i
  heldout_scene    seeds 11000-11049: train case 10050+i (same start pose and
                   goals) in a reserved room finish (2026-11-01 option C)
  heldout_mission  seeds 12000-12049, new start poses, goals inside the cell
"""
from __future__ import annotations

import copy
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .common import (PROFILE_BASE, RANGES_DEG,
                     head_azimuth_elevation, head_pose, head_u)

VERSION = "lamp_initvar_v1"
GOAL_SAMPLING = "initvar_achieved_v1"
BANK_PATH = Path(__file__).with_name("goalbank_head_initvar.json")

# Start poses are integer degrees drawn uniformly inside this sub-range of the
# sampling envelope RANGES_DEG (10 deg inset on yaw/elbow/pitch, 5 deg on the
# short shoulder range, 10 deg on head_lateral).
INIT_RANGES_DEG = ((-70.0, 70.0), (20.0, 57.0), (-135.0, -35.0),
                   (30.0, 140.0), (-26.0, 26.0))
INIT_DESK_CLEAR_M = 0.010      # every lamp collision geom vs the desk top
INIT_SELF_CLEAR_M = 0.006      # non-adjacent lamp links vs each other
INIT_POINTER_CLEAR_M = 0.060   # lamp vs the fixed pointer-ball start
INIT_VIEW_MARGIN = 0.04        # head + links inside this fraction of the frame
INIT_STATIC_SECONDS = 1.0      # settle under the detent plant ...
INIT_STATIC_DRIFT_DEG = 0.5    # ... and move less than this on every joint
COMMAND_SEP_INIT_LINF = 25.0   # commanded pose vs start pose (old SEP_INIT_LINF)
COMMAND_SEP_PAIR_LINF = 25.0   # sibling commands (old SEP_PAIR_LINF)
COMMAND_SEP_PAIR_L1 = 70.0     # sibling commands (old SEP_PAIR_L1)

COHORTS = {"train": (10000, 600), "heldout_scene": (11000, 50),
           "heldout_mission": (12000, 50)}
SPARE_SEEDS = 5
VALIDATION_START = 10600
VALIDATION_COUNT = 50
HELDOUT_SCENE_SOURCE = 10050  # train cases 10050-10099, disjoint from validation's 10000-10049
HELDOUT_SCENE_SPARE_SOURCE = 10150  # retained train cases 10150-10154 for heldout_scene spares 11050-11054
SPLIT_REGION = {"train": "train", "heldout_scene": "train",
                "heldout_mission": "reserved"}


def enabled(profile: str | None) -> bool:
    """Start-pose variation applies to the five-joint row only."""

    return str(profile or PROFILE_BASE) == PROFILE_BASE


def bank_key(seed: int, mode: str) -> tuple[str, int]:
    """(cohort, seed) holding a split's case. Validation reuses training cases."""

    seed = int(seed)
    if mode == "validation":
        if not VALIDATION_START <= seed < VALIDATION_START + VALIDATION_COUNT:
            raise ValueError(
                f"desk_lamp hard validation seeds are {VALIDATION_START}.."
                f"{VALIDATION_START + VALIDATION_COUNT - 1} (the first training cases)")
        return "train", COHORTS["train"][0] + seed - VALIDATION_START
    if mode == "heldout_scene":
        # Option C: a held-out scene keeps a training case's
        # start pose and goals; only the room finish is reserved (shape.py).
        start, count = COHORTS[mode]
        limit = count + SPARE_SEEDS
        if not start <= seed < start + limit:
            raise ValueError(f"desk_lamp hard {mode} seeds are {start}..{start + limit - 1}")
        offset = seed - start
        if offset < count:
            return "train", HELDOUT_SCENE_SOURCE + offset
        return "train", HELDOUT_SCENE_SPARE_SOURCE + (offset - count)
    if mode not in COHORTS:
        raise ValueError(f"unknown desk_lamp split: {mode!r}")
    start, count = COHORTS[mode]
    limit = count + (SPARE_SEEDS if mode != "train" else 0)
    if not start <= seed < start + limit:
        raise ValueError(f"desk_lamp hard {mode} seeds are {start}..{start + limit - 1}")
    return mode, seed


def cohort_seeds(mode: str) -> list[int]:
    if mode == "validation":
        return list(range(VALIDATION_START, VALIDATION_START + VALIDATION_COUNT))
    start, count = COHORTS[mode]
    return list(range(start, start + count))


@lru_cache(maxsize=2)
def _load(path: str) -> dict[str, Any]:
    location = Path(path)
    if not location.exists():
        raise FileNotFoundError(
            f"desk_lamp hard needs the start-pose goal bank at {location}; "
            "build it with scripts/build_lamp_initvar_bank.py")
    bank = json.loads(location.read_text())
    if bank.get("meta", {}).get("version") != VERSION:
        raise ValueError(f"desk_lamp start-pose bank at {location} is not {VERSION}")
    return bank


def load_bank() -> dict[str, Any]:
    return _load(str(BANK_PATH))


def case_entry(seed: int, mode: str) -> dict[str, Any]:
    cohort, key = bank_key(seed, mode)
    cases = load_bank()["cohorts"].get(cohort, {})
    if str(key) not in cases:
        raise KeyError(f"desk_lamp start-pose bank has no {cohort} case {key}")
    return copy.deepcopy(cases[str(key)])


def goal_from_joints(joints_deg: Any) -> dict[str, float]:
    """The exact (unquantised) head pose a joint vector reaches."""

    height, axis = head_pose(joints_deg)
    azimuth, elevation = head_azimuth_elevation(axis)
    return {"height_mm": round(float(height), 6),
            "azimuth_deg": round(float(azimuth), 6) % 360.0,
            "elevation_deg": round(float(elevation), 6)}


def init_satisfies(init_deg: Any, goal_head: dict[str, float]) -> bool:
    """True when the start pose already lies in the goal's success region."""

    height, axis = head_pose(init_deg)
    return max(head_u(height, axis, goal_head, PROFILE_BASE)) <= 1.0


def region(goal_head: dict[str, float]) -> str:
    from vifbench.families import furniture_reservation as reservation

    return reservation.region("desk_lamp", "hard", {"goal_head": goal_head})


# ------------------------------------------------------------ geometry gate


@lru_cache(maxsize=1)
def _model():
    from . import render

    mj = render._mujoco()
    model = mj.MjModel.from_xml_string(render.scene_xml(0, PROFILE_BASE))
    body = {mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b): b for b in range(model.nbody)}
    chain = ["lamp_root", "lp_yaw", "lp_arm1", "lp_arm2", "lp_head"]
    rank = {body[name]: index for index, name in enumerate(chain)}
    ball = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ball")
    lamp = [g for g in range(model.ngeom)
            if g != ball and model.geom_contype[g] == 2 and int(model.geom_bodyid[g]) in rank]
    desk = [g for g in range(model.ngeom)
            if model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX
            and np.allclose(model.geom_size[g], (0.30, 0.24, 0.015))]
    if len(desk) != 1:
        raise RuntimeError("desk_lamp start-pose gate cannot find the desk top")
    # Links two or more hinges apart. The lower-arm bar always overlaps the
    # base column at the shoulder hinge (structural, -0.7 mm at INIT_DEG), so
    # that one body pair is not a self-collision.
    structural = {frozenset((body["lamp_root"], body["lp_arm1"]))}
    pairs = [(a, b) for i, a in enumerate(lamp) for b in lamp[i + 1:]
             if abs(rank[int(model.geom_bodyid[a])] - rank[int(model.geom_bodyid[b])]) >= 2
             and frozenset((int(model.geom_bodyid[a]), int(model.geom_bodyid[b]))) not in structural]
    # The base disc stands on the desk; every moving link must clear it.
    moving = [g for g in lamp if int(model.geom_bodyid[g]) != body["lamp_root"]]
    return mj, model, moving, desk[0], ball, pairs


def _project(mj, model, data, points: np.ndarray) -> np.ndarray:
    """Pixel-normalised (u, v) in [0, 1] of world points through maincam."""

    from . import render

    camera = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "maincam")
    position = data.cam_xpos[camera]
    axes = data.cam_xmat[camera].reshape(3, 3)
    local = (np.asarray(points) - position) @ axes      # camera looks along -z
    depth = -local[:, 2]
    half_h = math.tan(math.radians(float(model.cam_fovy[camera]) / 2.0))
    half_w = half_h * render.FRAME_W / render.FRAME_H
    u = 0.5 + 0.5 * local[:, 0] / (depth * half_w)
    v = 0.5 - 0.5 * local[:, 1] / (depth * half_h)
    return np.column_stack((u, v, depth))


def init_geometry(init_deg: Any) -> dict[str, Any]:
    """Static checks of a candidate start pose on the native lamp model."""

    from . import render

    mj, model, moving, desk, ball, pairs = _model()
    data = mj.MjData(model)
    names = ["lj0", "lj1", "lj2", "lj3", "lj4"]
    for name, value in zip(names, init_deg):
        joint = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = math.radians(float(value))
    mj.mj_forward(model, data)

    def distance(a, b):
        return float(mj.mj_geomDistance(model, data, a, b, 0.2, None))

    desk_clear = min(distance(g, desk) for g in moving)
    self_clear = min(distance(a, b) for a, b in pairs)
    pointer_clear = min(distance(ball, g) for g in moving)
    frames = render.fk(np.radians(np.asarray(init_deg, dtype=float)))
    head, head_frame = frames["lp_head"]
    shade = np.asarray(head) + np.asarray(head_frame) @ np.array([0.0, 0.0, render.SPEC["head_off"]])
    points = np.array([frames["lp_arm2"][0], head, shade])
    uv = _project(mj, model, data, points)
    in_view = bool(np.all(uv[:, 2] > 0.05)
                   and np.all(uv[:, :2] >= INIT_VIEW_MARGIN)
                   and np.all(uv[:, :2] <= 1.0 - INIT_VIEW_MARGIN))
    return {
        "desk_clear_m": desk_clear,
        "self_clear_m": self_clear,
        "pointer_clear_m": pointer_clear,
        "view_uv": [[round(float(x), 4) for x in row[:2]] for row in uv],
        "in_view": in_view,
        "pass": bool(desk_clear >= INIT_DESK_CLEAR_M and self_clear >= INIT_SELF_CLEAR_M
                     and pointer_clear >= INIT_POINTER_CLEAR_M and in_view),
    }


def draw_init(rng: np.random.Generator, guard: int = 2000) -> tuple[list[float], dict[str, Any], int]:
    """A start pose passing the static geometry gate (integer degrees)."""

    for attempt in range(int(guard)):
        init = [float(rng.integers(int(lo), int(hi) + 1)) for lo, hi in INIT_RANGES_DEG]
        report = init_geometry(init)
        if report["pass"]:
            return init, report, attempt + 1
    raise RuntimeError("desk_lamp start-pose sampling did not converge")


def draw_command(rng: np.random.Generator, init: list[float],
                 others: list[list[float]], guard: int = 10000) -> list[float]:
    """One commanded pose from the sampling envelope, far from the start pose
    and from every sibling command (the historical draw_goal rule)."""

    for _ in range(int(guard)):
        goal = [float(rng.integers(int(lo), int(hi) + 1)) for lo, hi in RANGES_DEG]
        if max(abs(g - i) for g, i in zip(goal, init)) < COMMAND_SEP_INIT_LINF:
            continue
        if any(max(abs(g - o) for g, o in zip(goal, other)) < COMMAND_SEP_PAIR_LINF
               or sum(abs(g - o) for g, o in zip(goal, other)) < COMMAND_SEP_PAIR_L1
               for other in others):
            continue
        return goal
    raise RuntimeError("desk_lamp command sampling did not converge")


# --------------------------------------------------------- native plant use


def static_drift(env: Any) -> float:
    """Largest joint motion (deg) over INIT_STATIC_SECONDS of zero actions."""

    from . import render

    before = np.asarray(env.state()["joints_deg"], dtype=float)
    for _ in range(int(round(INIT_STATIC_SECONDS * render.FPS))):
        env.step({"osc": [0.0] * 7})
    after = np.asarray(env.state()["joints_deg"], dtype=float)
    return float(np.max(np.abs(after - before)))


def rollout_command(env: Any, commanded: list[float]) -> dict[str, Any]:
    """Push the lamp from its current pose toward ``commanded`` with the native
    strict oracle's nudge order, then clear the pointer and hold, exactly as
    DeskLampOracle does but without a goal to stop early or repair toward."""

    from . import render
    from .common import script_for_pose

    state = env.state()
    script = script_for_pose(
        {"table": {"lamp": {"init_deg": state["joints_deg"], "scheme": state["scheme"]}}},
        commanded)
    middle = len(script) // 2
    passes = (script[:middle], script[middle:])
    order = {joint: rank for rank, joint in enumerate((0, 1, 2, 3, 4))}
    script = [row for one in passes for row in sorted(one, key=lambda r: order[int(r["nudge"][0])])]
    for row in script:
        env.step({"nudge": list(row["nudge"])})
    rig = env._require_reset()
    rig._oracle_public_step = env.step
    try:
        render.execute_key_poses(rig, render.rest_key_poses(rig))
    finally:
        del rig._oracle_public_step
    for _ in range(round(0.5 * render.FPS)):
        env.step({"osc": [0.0] * 7})
    rig = env._require_reset()
    return {"achieved_deg": [float(v) for v in env.state()["joints_deg"]],
            "steps": int(round(env._sim_time * render.FPS)),
            "worst_penetration_m": max(0.0, -float(rig.pen_min))}


__all__ = [
    "BANK_PATH", "COHORTS", "GOAL_SAMPLING", "INIT_RANGES_DEG", "SPLIT_REGION",
    "VALIDATION_COUNT", "VALIDATION_START", "VERSION", "bank_key", "case_entry",
    "cohort_seeds", "draw_command", "draw_init", "enabled", "goal_from_joints",
    "init_geometry", "init_satisfies", "load_bank", "region", "rollout_command",
    "static_drift",
]

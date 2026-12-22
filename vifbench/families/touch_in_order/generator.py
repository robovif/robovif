from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vifbench.core.axes import (
    Cell,
    b1_transport,
    b2_induction,
    c1_text,
    c2_video,
    c4a_additive,
    c4b_disambiguating,
    c4c_corrective,
    d1_selection,
    d2_order,
    d6_temporal_profile,
    d7_relational_structure,
)
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene, canonical_json
from vifbench.envs.demo_video import render_demo_result
from vifbench.envs.rendering import DEFAULT_SUPERSAMPLE
from vifbench.envs.touch_toys import toy_scales, toy_spec

from .position_language import describe_order, ordinary_order_text
from .text import (
    CORRECTION_FORMS,
    correction_text,
    order_text,
    position_order_text,
    position_technical_text,
    toy_names,
)
from . import split as touch_split

TABLE = {"size": [0.24, 0.20, 0.008], "material": "oak", "start_marker": [-0.20, -0.15]}
# a1 demo clip planning speed (m/s between toys).  0.10 m/s while the OSC
# tracked at ~0.12 m/s; since the unified end-effector speed (robot.py
# TOUCH_MOTION_SPEED, 2026-10-17) the demo arm moves at the test pace.
DEMO_PLAN_SPEED = 0.20
# a1 demo clip frame rate (owner decision 2026-10-17, ): the control rate,
# as the furniture families (was the tabletop default VIDEO_FPS = 8).
DEMO_FPS = 20.0


def _camera(rng: np.random.Generator) -> dict[str, Any]:
    azimuth = math.radians(float(rng.uniform(125.0, 145.0)))
    distance = float(rng.uniform(0.48, 0.58))
    height = float(rng.uniform(0.38, 0.48))
    pos = np.array([distance * math.cos(azimuth), distance * math.sin(azimuth), height])
    forward = -pos / np.linalg.norm(pos)
    xaxis = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(xaxis, forward)
    return {
        "name": "test",
        "pos": pos.tolist(),
        "xyaxes": np.concatenate([xaxis, yaxis]).tolist(),
        "resolution": [640, 512],
        "fovy": float(rng.uniform(42.0, 48.0)),
        "rotation_deg": math.degrees(azimuth),
        "distance": distance,
        "height": height,
    }


def sample_toys(rng: np.random.Generator, count: int, pool: tuple[str, ...]) -> list[str]:
    """``count`` distinct toy designs from ``pool`` (the family identity)."""
    return [pool[int(i)] for i in rng.choice(len(pool), count, replace=False)]


# One fixed camera for every touch scene: the standard tabletop camera
# (vifbench/envs/tabletop_camera.py, owner decisions 2026-10-17); it replaces
# the per-scene framing on the toys.  Framed on the tabletop work region, which
# is this family's reach-region box (asserted in tests).
def fixed_camera() -> dict[str, Any]:
    """The touch family's render camera: the standard tabletop camera (a fresh dict)."""
    from vifbench.envs.tabletop_camera import fixed_tabletop_camera

    return fixed_tabletop_camera()


def frame_camera(scene: Scene) -> Scene:
    """Give ``scene`` the family's fixed render camera (``fixed_camera``);
    the robot execution backend reads only ``camera.frame_pos`` / ``frame_quat``."""
    return Scene(parts=scene.parts, table=scene.table, camera=fixed_camera(), seed=scene.seed)


def _toy_parts(designs: dict[str, str], positions: dict[str, list[float]]) -> list[tuple[dict, dict]]:
    scales = toy_scales(positions, designs)
    return [
        (toy_spec(part_id, designs[part_id], scales[part_id]),
         {"xy": [float(v) for v in positions[part_id]], "yaw": 0.0})
        for part_id in designs
    ]


def toy_scene(
    rng: np.random.Generator,
    designs: dict[str, str],
    positions: dict[str, list[float]],
    *,
    table: dict[str, Any] | None = None,
) -> Scene:
    """A touch scene: one toy per part id at its position (scale from the
    layout; toys face the camera, pose yaw 0), a camera and a scene seed.
    The camera is the family's fixed one (``fixed_camera``); the per-scene
    draws of the old random camera are kept (unused) so every seed keeps its
    scene seed and later draws."""
    _camera(rng)
    return Scene(
        parts=_toy_parts(designs, positions),
        table=copy.deepcopy(table or TABLE),
        camera=fixed_camera(),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


# ---------------------------------------------------------------------------
# Panda reach region of the touch vif-full (robot execution backend, toys; 2026-10-13).
#
# Measured, not assumed (the touch design notes): the
# oracle's own goto + touch (RobotTabletopEnv, toys, hover plane of the
# tallest toy, press to first contact) run with the narrowest / tallest toy
# (robot) at ~540 probe positions, each from the reset pose and after 2-3
# earlier presses (scripts/touch_reach_region.py sweep).
#   v1/v2 controller: the elbow (joint 4) sat on its limit near the base and
#   presses landed 33-40 mm short -- sweep misses out to 0.26 m from the base
#   axis, one real-scene miss at 0.271 m (seed 10469 task 2) -> R_MIN 0.30.
#   Current controller (2026-10-13: IK-placed reset, orientation hold,
#   null-space alignment, settle <= 3 mm before a vertical press): 2,695 sweep
#   runs, every miss within 0.21 m of the base axis (only at the table's
#   x = -0.24 edge), landing error <= 23 mm inside the |x| <= 0.18, |y| <= 0.14 box.
# A vif-full toy CENTRE must lie inside the region
#   * distance from the Panda base axis >= REACH_R_MIN = 0.25 m (40 mm beyond
#     the worst sweep miss; verified on 700 test cases, test + demo), and
#   * |x| <= REACH_X_MAX, |y| <= REACH_Y_MAX: the table half-extents (0.24,
#     0.20) less 0.06 m, the widest toy's squashed radius, so a toy stays on
#     the table (the sweep hit everywhere up to the table edge).
# Mainline layouts are genuinely random: every toy centre is drawn uniformly
# (rejection) inside this region with a minimum centre spacing
# MAINLINE_MIN_SPACING (``_sample_free_positions``), so no vif-full test case
# is ever unreachable; the sampler asserts both constraints.
ROBOT_BASE_XY = (-0.40, 0.0)      # robosuite Panda table offset (table 0.48 m long)
REACH_R_MIN = 0.25
REACH_X_MAX = 0.18
REACH_Y_MAX = 0.14
# Minimum toy centre-to-centre distance of a free layout.  At 0.12 m the toy
# scale cap (touch_toys.toy_scales: half the nearest-neighbour distance less
# the 3 mm gap, over the squashed radius) keeps every toy at >= 1.21 x (the
# widest, whale / mouse; all others at the full 1.25 x), so no two toys --
# squashed or not -- overlap visually or in collision.
MAINLINE_MIN_SPACING = 0.12
# rejection budget: per toy, and whole-layout restarts.  8 toys at 0.12 m in
# this region need ~4 restarts on average (31 at most over 300 seeds); the
# budget is far above that, and running out raises instead of placing a toy
# badly.
MAINLINE_PLACE_TRIES = 400
MAINLINE_LAYOUT_RESTARTS = 5000


def in_reach_region(xy: Any, margin: float = 0.0, *, x_max: float = REACH_X_MAX, y_max: float = REACH_Y_MAX,
                    x_min: float | None = None) -> bool:
    """True when a toy centre at ``xy`` is inside the Panda reach region,
    shrunk by ``margin`` (m) on every side.  ``x_max`` / ``y_max``: the
    table-fit box (the hard level's smaller toys use a larger one)."""

    x, y = (float(v) for v in xy)
    radius = math.hypot(x - ROBOT_BASE_XY[0], y - ROBOT_BASE_XY[1])
    return (
        radius >= REACH_R_MIN + margin
        and x <= x_max - margin
        and x >= (-x_max if x_min is None else x_min) + margin
        and abs(y) <= y_max - margin
    )


def reach_region_outline(samples: int = 48) -> list[tuple[float, float]]:
    """Closed boundary of the reach region (for figures / docs): the near
    edge is ``max(-REACH_X_MAX, arc r = REACH_R_MIN)``, the rest the box."""

    bx, by = ROBOT_BASE_XY
    near = []
    for k in range(samples + 1):
        y = -REACH_Y_MAX + 2.0 * REACH_Y_MAX * k / samples
        arc = bx + math.sqrt(max(REACH_R_MIN**2 - (y - by) ** 2, 0.0))
        near.append((max(-REACH_X_MAX, arc), y))
    return [*near, (REACH_X_MAX, REACH_Y_MAX), (REACH_X_MAX, -REACH_Y_MAX)]


def _sample_free_positions(
    rng: np.random.Generator,
    part_ids: list[str],
    *,
    spacing: float | None = None,
    fixed: dict[str, list[float]] | None = None,
    box: tuple[float, float, float] = (-REACH_X_MAX, REACH_X_MAX, REACH_Y_MAX),
) -> dict[str, list[float]]:
    """Random layout: each toy centre uniform inside the reach region
    (rejection from its bounding box), at least ``spacing`` (default
    MAINLINE_MIN_SPACING) from the toys already placed; a toy that finds no
    room restarts the whole layout.  ``fixed`` toys keep their positions and
    the others are placed around them.  Deterministic in ``rng``."""

    # The layout draws from its own child stream (one draw of ``rng``): the
    # rejection loop consumes a variable number of samples, and a shared
    # stream could re-synchronise two layouts drawn from offset positions of
    # one seed (e.g. the test and demo scene).
    rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
    spacing = MAINLINE_MIN_SPACING if spacing is None else float(spacing)
    fixed = dict(fixed or {})
    free_ids = [p for p in part_ids if p not in fixed]
    anchors = [np.asarray(fixed[p], float) for p in part_ids if p in fixed]
    lower = np.array([box[0], -box[2]])
    upper = np.array([box[1], box[2]])
    for _restart in range(MAINLINE_LAYOUT_RESTARTS):
        placed: list[np.ndarray] = list(anchors)
        for _part_id in free_ids:
            for _try in range(MAINLINE_PLACE_TRIES):
                point = rng.uniform(lower, upper)
                if not in_reach_region(point, x_min=box[0], x_max=box[1], y_max=box[2]):
                    continue
                if all(float(np.linalg.norm(point - q)) >= spacing for q in placed):
                    placed.append(point)
                    break
            else:
                break
        if len(placed) == len(part_ids):
            out = dict(zip(free_ids, placed[len(anchors):]))
            return {part_id: (list(fixed[part_id]) if part_id in fixed else out[part_id].tolist())
                    for part_id in part_ids}
    raise RuntimeError(
        f"no layout of {len(part_ids)} toys at {spacing} m spacing "
        "inside the reach region"
    )


def _free_scene(rng: np.random.Generator, designs: dict[str, str]) -> Scene:
    """A touch scene with a random reach-region layout (both the test scene
    and the a1 demo scene are executed by the Panda), fixed camera."""
    positions = _sample_free_positions(rng, list(designs))
    for xy in positions.values():
        if not in_reach_region(xy):
            raise AssertionError("a toy left the Panda reach region")
    for left, right in itertools.combinations(positions.values(), 2):
        if float(np.linalg.norm(np.subtract(left, right))) < MAINLINE_MIN_SPACING:
            raise AssertionError("toys closer than MAINLINE_MIN_SPACING")
    seed = int(rng.integers(0, 2**31 - 1))
    # one uniform draw per toy, unused: the stream position of the per-part
    # yaw this generator drew before toys faced the camera, kept so every
    # seed keeps its camera, demo scene and task shuffle
    for _ in designs:
        rng.uniform(-math.pi, math.pi)
    _camera(rng)  # the old random camera's draws, kept so later draws are unchanged
    return Scene(parts=_toy_parts(designs, positions), table=copy.deepcopy(TABLE), camera=fixed_camera(), seed=seed)


def script_for_order(scene: Scene, order: list[str]) -> list[dict[str, Any]]:
    poses = {str(spec["id"]): pose for spec, pose in scene.parts}
    current = np.asarray(scene.table.get("start_marker", [-0.20, -0.15]), dtype=float)
    time = 0.0
    script: list[dict[str, Any]] = [
        {"goto": current.tolist(), "t": time},
    ]
    for part_id in order:
        target = np.asarray(poses[part_id]["xy"], dtype=float)
        distance = float(np.linalg.norm(target - current))
        # DEMO_PLAN_SPEED planning speed plus a 0.5 s settle margin (the
        # demo goto settles over the toy before pressing; see
        # RobotTabletopEnv._demo_goto)
        time += max(1.0, math.ceil((distance / DEMO_PLAN_SPEED + 0.5) / 0.25) * 0.25)
        script.append(
            {"goto": target.tolist(), "part_id": part_id, "t": time}
        )
        time += 1.0
        script.append({"touch": True, "part_id": part_id, "t": time})
        current = target
    return script


def apply_correction(default: list[str], correction: dict[str, Any]) -> list[str]:
    result = list(default)
    kind = correction["type"]
    if kind == "skip":
        result.remove(correction["x"])
    elif kind == "swap_last_two":
        result[-2:] = result[-2:][::-1]
    elif kind == "touch_twice_instead":
        index = result.index(correction["x"])
        result[index : index + 1] = [correction["y"], correction["y"]]
    elif kind == "do_first":
        result.remove(correction["z"])
        result.insert(0, correction["z"])
    else:
        raise ValueError(f"unknown correction: {kind!r}")
    if result == default:
        raise ValueError("correction must change the demonstrated order")
    return result


def _script_touch_sequence(script: list[dict[str, Any]]) -> list[str]:
    if not isinstance(script, list) or not script:
        raise ValueError("touch instruction scripts must be non-empty lists")
    try:
        return [
            str(step["part_id"])
            for step in script
            if step.get("touch") is True
        ]
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("touch script events require part_id values") from exc


def verify_scripts_encode_mission(test_case: TestCase) -> None:
    """Prove each generated touch script encodes its task's mission family."""

    if not test_case.tasks:
        raise ValueError("touch script verification requires test_case tasks")
    d = test_case.tasks[0].cell.d
    if d == d1_selection:
        from .subset_touch import verify_subset_scripts

        verify_subset_scripts(test_case)
        return
    if d == d7_relational_structure:
        from .relation_touch import verify_relation_scripts

        verify_relation_scripts(test_case)
        return
    if d == d6_temporal_profile:
        from .timed_press import verify_timed_press_scripts

        verify_timed_press_scripts(test_case)
        return

    for task in test_case.tasks:
        mission = task.mission
        selection = [str(value) for value in mission["selection"]]
        order = [str(value) for value in mission["order"]]
        if not set(order).issubset(selection):
            raise ValueError("touch order must be a subset of selection")
        scenes = [
            Scene.from_dict(value)
            for value in task.instruction_spec["instruction_scenes"]
        ]
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(scenes):
            raise ValueError(
                "touch instruction script count must equal instruction scene count"
            )
        if task.cell.c == c4c_corrective:
            default = [str(value) for value in mission["default_order"]]
            if not set(default).issubset(selection):
                raise ValueError("touch default_order must be a subset of selection")
            if apply_correction(default, mission["correction"]) != order:
                raise ValueError(
                    "touch correction does not transform default_order into order"
                )
        else:
            default = order
        for index, script in enumerate(scripts):
            if _script_touch_sequence(script) != default:
                raise ValueError(
                    f"touch script {index} does not encode the declared order"
                )


def _correction_bank(default: list[str]) -> list[dict[str, Any]]:
    return [
        {"type": "skip", "x": default[1]},
        {"type": "swap_last_two"},
        {"type": "touch_twice_instead", "x": default[1], "y": default[0]},
        {"type": "do_first", "z": default[-1]},
    ]


def _distinct_permutations(rng: np.random.Generator, selection: list[str], count: int = 3) -> list[list[str]]:
    values: list[list[str]] = []
    while len(values) < count:
        candidate = [selection[int(index)] for index in rng.permutation(len(selection))]
        if candidate not in values:
            values.append(candidate)
    return values


def _base_mission(selection: list[str]) -> dict[str, Any]:
    return {"selection": sorted(selection), "contact_rule": "toy_touch"}


def _difficulty(test_scene: Scene, selection: list[str]) -> dict[str, Any]:
    return {
        "part_count": len(test_scene.parts),
        "selection_size": len(selection),
        "identity_contrast": "toy_identity",
        "minimum_center_spacing": MAINLINE_MIN_SPACING,
        "camera": "tabletop_fixed_v1",
    }


def _order_family(
    rng: np.random.Generator, mode: str
) -> tuple[dict[str, str], list[str], list[list[str]]]:
    """The mission set of one d2 test case: 4-8 toys (part id -> design), the pressed
    selection (3-5) and K = 3 distinct orders.  Drawn FIRST from the test case rng,
    so the held-out scene split can re-create a training test case's mission set from its seed.

    '' (default): toys from all designs.  train: every toy from the seen pool.
    heldout_mission: toys from all designs and at least one pressed toy held out
    (distractors may be seen).
    """

    count = int(rng.integers(4, 9))
    # one permutation draw, unused: the stream position of the part-identity
    # shuffle this generator drew before parts were toys, kept so every seed
    # keeps its mission set (the recorded training test cases, the held-out scene sources)
    rng.permutation(count)
    ids = [f"p{index}" for index in range(count)]
    pool = touch_split.seen_toys() if mode == "train" else touch_split.all_toys()
    held = touch_split.held_out_toys()
    for _attempt in range(200):
        designs = sample_toys(rng, count, pool)
        size = int(rng.integers(3, min(5, count) + 1))
        selection = [ids[int(i)] for i in rng.permutation(count)[:size]]
        if mode == "heldout_mission" and not any(designs[ids.index(p)] in held for p in selection):
            continue
        break
    else:  # pragma: no cover - P(fail) < 1e-30
        raise RuntimeError("could not draw a held-out toy selection")
    if mode == "train" and held.intersection(designs):
        raise AssertionError("training toy pool leaked a held-out toy")
    orders = _distinct_permutations(rng, selection)
    return dict(zip(ids, designs)), selection, orders


# ---------------------------------------------------------------------------
# Hard level: press by position.
# The easy level's scene, Panda, press bounce, base ring, oracle, evaluator,
# instruction renderer and splits, with two differences only:
#   * objects: HARD_COUNT toys of ONE kind (same kind and scale in the test and
#     the instruction scene, ), so a toy is told apart only by position;
#   * positions: the instruction scene is the test arrangement with an
#     independent per-toy jitter (<= HARD_JITTER_M, uniform disk), instead of an
#     independently drawn layout.  The mission is an ordered list of 3-5 of
#     these positions (part ids of the test scene).
# 8-15 toys do not fit the reach region at the easy level's 0.12 m spacing;
# HARD_MIN_SPACING is the largest spacing whose random layouts of 15 toys stay
# fast (0.25 s per layout, 0.085 m: 3.5 s).  One scale for every toy of both
# scenes: the easy scale rule (touch_toys.toy_scales) on both layouts, the
# smallest value.
# Table-fit box: the easy box (REACH_X_MAX / REACH_Y_MAX) keeps the table
# half-extents (0.24, 0.20) less 0.06 m, the widest squashed EASY toy; the
# hard box keeps HARD_TABLE_MARGIN and the hard scale is capped so a squashed
# toy keeps 3 mm to the table edge (``_hard_scale``), so hard toys spread closer to the table
# edges (2026-10-23: the near/lower part of the table looked empty).  The
# Panda reaches the whole table there (reach sweep: misses only within 0.21 m
# of the base axis; REACH_R_MIN is unchanged).
HARD_COUNT = (8, 15)
HARD_MIN_SPACING = 0.08
HARD_TABLE_MARGIN = 0.045
# (x_min, x_max, |y| max): widened toward the table edges away from the
# robot, but NOT toward the robot: x >= -REACH_X_MAX as easy (with the shared
# motion solver a press at x = -0.185, 0.25 m from the base, found no
# converging inverse kinematics, hard held-out mission seed 12032).
HARD_BOX = (-REACH_X_MAX, 0.24 - HARD_TABLE_MARGIN, 0.20 - HARD_TABLE_MARGIN)
HARD_JITTER_M = 0.004
HARD_SELECTION = (3, 5)
_HARD_JITTER_TRIES = 400


def _min_pair_distance(positions: dict[str, Any]) -> float:
    pts = [np.asarray(v, float) for v in positions.values()]
    return min(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(pts, 2))


def _hard_scale(kind: str, *layouts: dict[str, Any]) -> float:
    """One scale for every toy of both scenes: the easy scale rule
    (touch_toys.toy_scales) on each layout, the smallest value, capped so the
    squashed toy keeps 3 mm to the table edge from the hard box."""
    from vifbench.envs import toys as toy_designs

    scales = [v for pos in layouts for v in toy_scales(pos, {p: kind for p in pos}).values()]
    table_fit = (HARD_TABLE_MARGIN - 0.003) / (toy_designs.toy_xy_radius(kind) * toy_designs.SQUISH_XY)
    return math.floor(min(min(scales), table_fit) * 1e4) / 1e4


def _jitter_layout(rng: np.random.Generator, positions: dict[str, list[float]]) -> dict[str, list[float]]:
    """The instruction arrangement: every toy moved by an independent uniform
    draw in a disk of radius HARD_JITTER_M, kept inside the reach region and
    at least HARD_MIN_SPACING from the toys already jittered."""
    rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
    for _restart in range(_HARD_JITTER_TRIES):
        out: dict[str, np.ndarray] = {}
        for pid, xy in positions.items():
            for _try in range(_HARD_JITTER_TRIES):
                angle = rng.uniform(0.0, 2.0 * math.pi)
                radius = HARD_JITTER_M * math.sqrt(rng.uniform(0.0, 1.0))
                point = np.asarray(xy, float) + radius * np.array([math.cos(angle), math.sin(angle)])
                if in_reach_region(point, x_min=HARD_BOX[0], x_max=HARD_BOX[1], y_max=HARD_BOX[2]) and all(
                    float(np.linalg.norm(point - q)) >= HARD_MIN_SPACING for q in out.values()
                ):
                    out[pid] = point
                    break
            else:
                break
        if len(out) == len(positions):
            return {pid: out[pid].tolist() for pid in positions}
    raise RuntimeError("no jittered instruction arrangement")


def hard_correspondence(test_scene: Scene, instruction_scene: Scene) -> dict[str, float]:
    """Nearest-position correspondence must map every instruction toy to its own test toy."""
    a = {str(spec["id"]): np.asarray(pose["xy"], float) for spec, pose in test_scene.parts}
    b = {str(spec["id"]): np.asarray(pose["xy"], float) for spec, pose in instruction_scene.parts}
    if set(a) != set(b):
        raise AssertionError("hard scenes must hold the same part ids")
    own = {p: float(np.linalg.norm(a[p] - b[p])) for p in a}
    margin = min(
        min(float(np.linalg.norm(b[p] - a[q])) for q in a if q != p) - own[p] for p in a
    )
    if max(own.values()) > HARD_JITTER_M + 1e-9 or margin <= 0.0:
        raise AssertionError("ambiguous hard position correspondence")
    return {"max_jitter_m": round(max(own.values()), 6), "correspondence_margin_m": round(margin, 6)}


def _hard_orders(rng: np.random.Generator, selection: list[str], positions: dict[str, Any], mode: str) -> list[list[str]] | None:
    """K = 3 distinct orders of ``selection`` that the plain-language generator
    can describe; training-side splits avoid every reserved zone transition,
    held-out mission orders each contain one."""
    perms = [list(p) for p in itertools.permutations(selection)]
    # every order must have a plain-language description (position_language)
    perms = [p for p in perms if describe_order(positions, p, "robot") is not None]
    if mode == "":
        ok = perms
    else:
        want_reserved = mode == "heldout_mission"
        ok = [p for p in perms if bool(touch_split.hard_reserved_in(p, positions)) == want_reserved]
    if len(ok) < 3:
        return None
    return [ok[int(i)] for i in rng.choice(len(ok), 3, replace=False)]


def _hard_family(rng: np.random.Generator, mode: str) -> tuple[str, dict[str, list[float]], list[str], list[list[str]]]:
    """The mission set of one hard test case, drawn first from the test case rng:
    the kind, the test arrangement (8-15 toys, HARD_MIN_SPACING), the pressed
    selection (3-5) and K = 3 orders.  Kinds: the easy level's seen toys in
    every split (the easy held-out toys appear in no hard scene)."""
    count = int(rng.integers(HARD_COUNT[0], HARD_COUNT[1] + 1))
    pool = touch_split.all_toys() if mode == "" else touch_split.seen_toys()
    kind = pool[int(rng.integers(len(pool)))]
    ids = [f"p{index}" for index in range(count)]
    for _layout in range(50):
        positions = _sample_free_positions(rng, ids, spacing=HARD_MIN_SPACING, box=HARD_BOX)
        for _attempt in range(50):
            size = int(rng.integers(HARD_SELECTION[0], HARD_SELECTION[1] + 1))
            selection = [ids[int(i)] for i in rng.permutation(count)[:size]]
            orders = _hard_orders(rng, selection, positions, mode)
            if orders is not None:
                return kind, positions, selection, orders
    raise RuntimeError(f"no hard mission set for split {mode!r}")


def _hard_scene(rng: np.random.Generator, kind: str, positions: dict[str, list[float]], scale: float) -> Scene:
    parts = [(toy_spec(pid, kind, scale), {"xy": [float(v) for v in xy], "yaw": 0.0}) for pid, xy in positions.items()]
    return Scene(parts=parts, table=copy.deepcopy(TABLE), camera=fixed_camera(), seed=int(rng.integers(0, 2**31 - 1)))


HARD_KIND_CONFIGS = ("unseen_video", "unseen_test", "unseen_both")


def hard_kinds(kind: str, mode: str, seed: int) -> tuple[str, str, str]:
    """(test kind, video kind, kind configuration) of a hard test case
    (2026-10-24, revising for hard: the video always shows another
    kind than the test scene).  Training / validation: the drawn test kind
    and a video kind uniform over the other seen kinds.  Held-out splits:
    configuration ``HARD_KIND_CONFIGS[seed % 3]`` -- an easy held-out toy
    (bee, chick, fish, snail; never in hard training) in the video only, in
    the test scene only, or in both (two different held-out kinds).  Drawn
    from a stream of its own, so the test arrangement and orders do not move."""
    krng = np.random.default_rng([int(seed), 20261024])
    seen = list(touch_split.seen_toys())
    held = sorted(touch_split.held_out_toys())
    if mode not in ("heldout_scene", "heldout_mission"):
        pool = list(touch_split.all_toys()) if mode == "" else seen
        others = [k for k in pool if k != kind]
        return kind, others[int(krng.integers(len(others)))], "seen"
    config = HARD_KIND_CONFIGS[int(seed) % 3]
    if config == "unseen_video":
        return kind, held[int(krng.integers(len(held)))], config
    test_kind = held[int(krng.integers(len(held)))]
    if config == "unseen_test":
        return test_kind, seen[int(krng.integers(len(seen)))], config
    others = [k for k in held if k != test_kind]
    return test_kind, others[int(krng.integers(len(others)))], config


def _hard_test_case(
    cell: Cell,
    rng: np.random.Generator,
    kind: str,
    positions: dict[str, list[float]],
    selection: list[str],
    orders: list[list[str]],
    *,
    mode: str,
    seed: int = 0,
    extra_mission: dict[str, Any] | None = None,
) -> TestCase:
    test_kind, video_kind, kind_config = hard_kinds(kind, mode, seed)
    instruction_positions = _jitter_layout(rng, positions)
    scale = _hard_scale(test_kind, positions, instruction_positions)
    video_scale = _hard_scale(video_kind, positions, instruction_positions)
    test_scene = _hard_scene(rng, test_kind, positions, scale)
    instruction_scene = _hard_scene(rng, video_kind, instruction_positions, video_scale)
    measured = hard_correspondence(test_scene, instruction_scene)
    for layout in (positions, instruction_positions):
        if not all(in_reach_region(xy, x_min=HARD_BOX[0], x_max=HARD_BOX[1], y_max=HARD_BOX[2]) for xy in layout.values()):
            raise AssertionError("a hard toy left the Panda reach region")
        if _min_pair_distance(layout) < HARD_MIN_SPACING - 1e-9:
            raise AssertionError("hard toys closer than HARD_MIN_SPACING")
    held = touch_split.held_out_toys()
    if test_kind == video_kind:
        raise AssertionError("a hard video must show another kind than the test scene")
    if mode == "train" and held.intersection((test_kind, video_kind)):
        raise AssertionError("a hard training scene uses an easy held-out toy")
    if mode in ("heldout_scene", "heldout_mission") and not held.intersection((test_kind, video_kind)):
        raise AssertionError("a hard held-out test case must show an unseen kind")
    reserved = [touch_split.hard_reserved_in(order, positions) for order in orders]
    if mode in ("train", "heldout_scene") and any(reserved):
        raise AssertionError("a training-side hard mission contains a reserved zone transition")
    if mode == "heldout_mission" and not all(reserved):
        raise AssertionError("a held-out hard mission lacks a reserved zone transition")
    base = {
        **_base_mission(selection),
        "level": "hard",
        "toy_kind": test_kind,
        "video_toy_kind": video_kind,
        "kind_config": kind_config,
        "instruction_text_best_effort": True,
        **({"split": mode} if mode else {}),
        **(extra_mission or {}),
    }
    difficulty = {
        "part_count": len(positions),
        "selection_size": len(selection),
        "identity_contrast": "position",
        "minimum_center_spacing": HARD_MIN_SPACING,
        "camera": "tabletop_fixed_v1",
        "toy_scale": scale,
        "video_toy_scale": video_scale,
        **measured,
        **({"toy_split": mode} if mode else {}),
    }
    tasks = []
    for index, (order, used) in enumerate(zip(orders, reserved)):
        trng = np.random.default_rng([int(seed), 7, index])
        ordinary = ordinary_order_text(test_scene, order, "robot", trng)
        if ordinary is None:
            raise AssertionError("a hard order without a plain-language description")
        structured = position_order_text(order, test_scene)
        tasks.append(Task(
            mission={**base, "order": list(order)},
            cell=cell,
            instruction_spec={
                "instruction_scenes": [instruction_scene.to_dict()],
                "scripts": [script_for_order(instruction_scene, order)],
                "text": None if cell.c == c2_video else ordinary,
                # plain everyday speech (the c1 text), robot's view
                "ordinary_language_text": ordinary,
                # the same order as seen from the camera (alternative viewpoint)
                "ordinary_language_text_camera_view": ordinary_order_text(
                    test_scene, order, "camera", np.random.default_rng([int(seed), 7, index])),
                # semi-technical: 3 x 3 table areas and ranks
                "structured_language_text": structured,
                # technical: table coordinates in metres
                "technical_language_text": position_technical_text(order, test_scene),
                "ambiguity_candidates": [],
                "difficulty": {**difficulty, "reserved_zone_transitions": [list(t) for t in used]},
            },
            test_scene=test_scene,
        ))
    test_case = TestCase(test_scene, shuffle_tasks(rng, tasks), [instruction_scene], ("order",))
    verify_scripts_encode_mission(test_case)
    test_case.validate()
    return test_case


@dataclass
class TouchInOrderGenerator:
    cell: Cell

    def __post_init__(self) -> None:
        if self.cell.c == c4a_additive:
            raise ValueError("touch_in_order declares c4a unsupported")
        # Toys only: cells whose mission rules or ambiguity lived in part
        # attributes (kind / size / material) are archived
        # (archive/touch_legacy/); declared here so the registry reports them.
        if self.cell.b == b2_induction:
            raise ValueError(
                "archived: touch_in_order b2 rules were defined on part size / kind / material, "
                "which toys do not have (archive/touch_legacy/)"
            )
        if self.cell.c == c4b_disambiguating:
            raise ValueError(
                "archived: touch_in_order c4b needs look-alike parts; every toy is unique "
                "(archive/touch_legacy/)"
            )
        if self.cell.d not in (
            d1_selection,
            d2_order,
            d6_temporal_profile,
            d7_relational_structure,
        ):
            raise ValueError("touch_in_order supports only d1, d2, d6, and d7 (d3 part_point is archived)")
        # a3 cursor clips of touch scenes are refused at RENDER time (the
        # tabletop renderer cannot draw toys): generation and symbolic scoring
        # never draw a part, so a3 cells still generate.

    def is_mainline_cell(self) -> bool:
        """The toy-split vif-full cells: d2, b1, c1 text or c2 video."""

        return (
            self.cell.d == d2_order
            and self.cell.b == b1_transport
            and self.cell.c in (c1_text, c2_video)
        )

    def _require_mainline(self, mode: str) -> None:
        if not self.is_mainline_cell():
            raise ValueError(
                f"{touch_split.SPLIT_ENV}={mode!r} defines the touch mainline only "
                "(b1, c1/c2, d2); unset it for other cells"
            )

    def sample_test_case(self, rng: np.random.Generator, seed: int | None = None) -> TestCase:
        mode = touch_split.split_mode()
        if touch_split.level_mode() == "hard":
            self._require_hard()
            if mode == "heldout_scene":
                raise ValueError(
                    "the held-out scene split re-uses a training test_case's family: use generate_test_case(seed, cell)"
                )
            kind, positions, selection, orders = _hard_family(rng, mode)
            return _hard_test_case(self.cell, rng, kind, positions, selection, orders, mode=mode,
                                   seed=0 if seed is None else int(seed))
        if mode:
            self._require_mainline(mode)
            if mode == "heldout_scene":
                raise ValueError(
                    "the held-out scene split re-uses a training test_case's family: use generate_test_case(seed, cell)"
                )
        if self.cell.d == d1_selection:
            from .subset_touch import sample_test_case

            return sample_test_case(self.cell, rng)
        if self.cell.d == d6_temporal_profile:
            from .timed_press import sample_test_case

            return sample_test_case(self.cell, rng)
        if self.cell.d == d7_relational_structure:
            from .relation_touch import sample_test_case

            return sample_test_case(self.cell, rng)
        designs, selection, orders = _order_family(rng, mode)
        return self._order_test_case(rng, designs, selection, orders, mode=mode, seed=seed)

    def _require_hard(self) -> None:
        if not self.is_mainline_cell() or self.cell.c == c4c_corrective:
            raise ValueError(
                f"{touch_split.LEVEL_ENV}=hard defines the touch mainline only (b1, c1/c2, d2)"
            )

    def hard_heldout_scene_test_case(self, seed: int) -> TestCase:
        """Hard held-out scene: training test case ``heldout_scene_source_seed(seed)``'s
        mission set -- kind, the pressed toys at their exact positions and the
        three orders -- among newly placed other toys (a new count in 8-15,
        at least one more than the pressed set), with a new instruction jitter."""
        self._require_hard()
        source = touch_split.heldout_scene_source_seed(seed)
        kind, src_positions, selection, orders = _hard_family(np.random.default_rng(source), "train")
        rng = np.random.default_rng(int(seed))
        count = max(int(rng.integers(HARD_COUNT[0], HARD_COUNT[1] + 1)), len(selection) + 1)
        others = [f"p{i}" for i in range(HARD_COUNT[1] + len(selection)) if f"p{i}" not in selection]
        ids = sorted([*selection, *others[: count - len(selection)]], key=lambda p: int(p[1:]))
        for _layout in range(200):
            positions = _sample_free_positions(
                rng, ids, spacing=HARD_MIN_SPACING, fixed={p: src_positions[p] for p in selection}, box=HARD_BOX
            )
            if all(describe_order(positions, order, "robot") is not None for order in orders):
                break
        else:
            raise RuntimeError("no held-out scene layout in which the training orders can be described")
        return _hard_test_case(
            self.cell, rng, kind, positions, selection, orders,
            mode="heldout_scene", seed=int(seed), extra_mission={"heldout_scene_source_seed": int(source)},
        )

    def mainline_heldout_scene_test_case(self, seed: int) -> TestCase:
        """Held-out scene: the mission set of training test case ``heldout_scene_source_seed(seed)`` -- same
        toys, selection and task orders -- in a new layout drawn from
        ``seed`` (positions, camera, demo scene, task shuffle)."""

        self._require_mainline("heldout_scene")
        source = touch_split.heldout_scene_source_seed(seed)
        designs, selection, orders = _order_family(np.random.default_rng(source), "train")
        return self._order_test_case(
            np.random.default_rng(int(seed)), designs, selection, orders,
            mode="heldout_scene", seed=int(seed), extra_mission={"heldout_scene_source_seed": int(source)},
        )

    def _order_test_case(
        self,
        rng: np.random.Generator,
        designs: dict[str, str],
        selection: list[str],
        orders: list[list[str]],
        *,
        mode: str,
        seed: int | None = None,
        extra_mission: dict[str, Any] | None = None,
    ) -> TestCase:
        test_scene = _free_scene(rng, designs)
        instruction_scene = _free_scene(rng, designs)
        toys = toy_names(test_scene)
        if toy_names(instruction_scene) != toys:
            raise RuntimeError("video instruction and test scenes must show the same toy per part")
        held = touch_split.held_out_toys()
        if mode in ("train", "heldout_scene") and held.intersection(designs.values()):
            raise AssertionError("a training-pool scene contains a held-out toy")
        if mode == "heldout_mission" and not held.intersection(designs[p] for p in selection):
            raise AssertionError("a held-out test_case must press at least one held-out toy")
        base = {
            **_base_mission(selection),
            "toys": dict(sorted(designs.items())),
            **({"split": mode} if mode else {}),
            **(extra_mission or {}),
        }
        difficulty = {
            **_difficulty(test_scene, selection),
            **({"toy_split": mode} if mode else {}),
            "held_out_toys_pressed": sorted({designs[p] for p in selection}.intersection(held)),
        }
        if self.cell.c == c4c_corrective:
            default = orders[0]
            corrections = _correction_bank(default)
            chosen = [corrections[int(index)] for index in rng.permutation(len(corrections))[:3]]
            if {value["type"] for value in chosen}.difference(CORRECTION_FORMS):
                raise RuntimeError("unknown c4c correction form")
            script = script_for_order(instruction_scene, default)
            tasks = [
                Task(
                    mission={**base, "default_order": list(default), "correction": correction,
                       "order": apply_correction(default, correction)},
                    cell=self.cell,
                    instruction_spec={
                        "instruction_scenes": [instruction_scene.to_dict()],
                        "scripts": [copy.deepcopy(script)],
                        "text": correction_text(correction, toys),
                        "ambiguity_candidates": [],
                        "difficulty": copy.deepcopy(difficulty),
                    },
                    test_scene=test_scene,
                )
                for correction in chosen
            ]
            varying_mission_keys: tuple[str, ...] = ("correction", "order")
        else:
            tasks = [
                Task(
                    mission={**base, "order": list(order)},
                    cell=self.cell,
                    instruction_spec={
                        "instruction_scenes": [instruction_scene.to_dict()],
                        "scripts": [script_for_order(instruction_scene, order)],
                        "text": None if self.cell.c == c2_video else order_text(order, toys),
                        "ambiguity_candidates": [],
                        "difficulty": copy.deepcopy(difficulty),
                    },
                    test_scene=test_scene,
                )
                for order in orders
            ]
            varying_mission_keys = ("order",)
        test_case = TestCase(test_scene, shuffle_tasks(rng, tasks), [instruction_scene], varying_mission_keys)
        verify_scripts_encode_mission(test_case)
        test_case.validate()
        if self.cell.c == c4c_corrective and len(
            {canonical_json(task.instruction_spec["scripts"]) for task in tasks}
        ) != 1:
            raise RuntimeError("c4c tasks must share one byte-identical default script")
        return test_case


def generate_test_case(seed: int, cell: Cell | str = "a1.b1.c1.d2") -> TestCase:
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    generator = TouchInOrderGenerator(parsed)
    if touch_split.split_mode() == "heldout_scene":
        if touch_split.level_mode() == "hard":
            return generator.hard_heldout_scene_test_case(int(seed))
        return generator.mainline_heldout_scene_test_case(int(seed))
    return generator.sample_test_case(np.random.default_rng(seed), seed=int(seed))


def materialize_instruction(
    task: Task,
    render: bool = True,
    *,
    supersample: int = DEFAULT_SUPERSAMPLE,
    language: str = "ordinary",
    press_glow: bool = True,
) -> Instruction:
    if language not in ("ordinary", "technical"):
        raise ValueError("language must be 'ordinary' or 'technical'")
    c = task.cell.c
    if language == "technical":
        if c != c1_text:
            raise ValueError("technical language is a separate c1 instruction channel")
        if "technical_language_text" not in task.instruction_spec:
            raise ValueError(
                "this touch_in_order task has no separate technical_language_text "
                "(only touch_in_order/spatial defines a coordinate technical-language channel)"
            )
    videos: list[np.ndarray] = []
    render_meta: dict[str, Any] = {}
    video_instruction_values = task.instruction_spec["instruction_scenes"]
    scripts = task.instruction_spec.get("scripts")
    if not isinstance(scripts, list) or len(scripts) != len(video_instruction_values):
        raise ValueError(
            "touch materialization requires one script per instruction scene"
        )
    if c != c1_text:
        if not render:
            raise ValueError("non-c1 instructions require materialized videos")
        instruction_scenes = [Scene.from_dict(value) for value in video_instruction_values]

        def _render_all() -> list[Any]:
            return [
                render_demo_result(
                    scene,
                    script,
                    demonstrator=task.cell.a,
                    fps=DEMO_FPS,
                    seed=scene.seed,
                    supersample=supersample,
                )
                for scene, script in zip(instruction_scenes, scripts)
            ]

        if press_glow:
            rendered = _render_all()
        else:
            from .press_cue import press_cue_render_mode

            with press_cue_render_mode("off"):
                rendered = _render_all()
        videos = [clip.frames for clip in rendered]
        render_meta = {
            "sim_time_dilations": [float(clip.dilation) for clip in rendered],
            "sim_effective_durations": [
                float(clip.effective_duration) for clip in rendered
            ],
            "sim_executed_touch_counts": [
                int(clip.executed_touch_count) for clip in rendered
            ],
            "sim_touched_part_ids": [
                list(clip.touched_part_ids) for clip in rendered
            ],
            "demo_robots": [clip.robot for clip in rendered],
            "demo_fps": DEMO_FPS,
        }
        if not press_glow:
            render_meta["press_glow"] = False
    text = (
        task.instruction_spec["technical_language_text"]
        if language == "technical"
        else task.instruction_spec.get("text")
    )
    return Instruction(
        videos=videos,
        images=[],
        text=text,
        meta={
            "instruction_scene_uids": [Scene.from_dict(value).uid for value in task.instruction_spec["instruction_scenes"]],
            "scripts": task.instruction_spec["scripts"],
            "difficulty": task.instruction_spec["difficulty"],
            "needs_render": False,
            **render_meta,
        },
        c=c,
    )

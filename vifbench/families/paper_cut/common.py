from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from assetgen.parts import Token
from vifbench.core.scene import Scene
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory

from .patterns import MOTIF_IDS, motifs_overlap


# paper_cut v2 (2026-09-10).  Scoring lives on an abstract spec plane whose
# xy IS the window pane (x right, y up, origin at the pane centre); the
# realistic room render (render.py) maps it onto a vertical 0.96 x 0.48 m
# pane above a desk.  The spec "table" is that plane plus a kit row below
# the pane where the four cutouts start (the tray in the render).
PANE_HALF_X = 0.48
PANE_HALF_Y = 0.24
SPEC_PLANE_HALF = (0.48, 0.36)             # spec table half extents: pane + kit row
SUCTION_RADIUS_M = 0.030

# Cutout footprints (bounding size, m) -- the render's extruded meshes.
CUT_SIZE = {"doily6": 0.205, "doily12": 0.205, "fish": 0.22, "fu": 0.22}
CUT_HALF_MAX = max(CUT_SIZE.values()) / 2
# Minimum paper-to-paper gap inside one arrangement, measured on the true
# red areas (a round doily's bounding-box corners are air).
PANE_GAP = 0.010

# Placement region keeps every cutout fully on the glass (2 cm margin).
REGION_X = PANE_HALF_X - CUT_HALF_MAX - 0.02   # 0.35
REGION_Y = PANE_HALF_Y - CUT_HALF_MAX - 0.02   # 0.11


def placement_region(scale: float = 1.0) -> tuple[float, float]:
    """The sampling region at this episode's cutout scale.  A scaled cutout
    needs a scaled margin to stay fully on the glass, so the region shrinks
    as the pieces grow; ``scale=1.0`` returns (REGION_X, REGION_Y) exactly."""
    half = CUT_HALF_MAX * float(scale)
    return PANE_HALF_X - half - 0.02, PANE_HALF_Y - half - 0.02

# Scoring: per-cutout position tolerance for the binary criterion, and the
# linear falloff width of the graded credit beyond it (scalar-native).
POSITION_TOLERANCE_M = 0.012
CREDIT_FALLOFF_M = 0.050

# Counterfactual separation: every cutout's target moves at least this far
# between any two missions of a test case: 2.75x the 20 mm judge tolerance
# (evaluator.JUDGE_V2_TOL_M), above the 2x that sibling exclusivity needs.
TASK_MIN_DISPLACEMENT_M = 0.055

# The suction dialect requires a non-empty slot list for token scenes.  One
# parking slot in the far corner of the spec plane satisfies it; targets stay
# on the pane, so every product place releases at the free (slot-less) pose.
PARKING_SLOT = {"id": "tray_corner", "xy": [-0.44, 0.32], "radius": 0.012}
PARKING_CLEARANCE_M = 0.070

TOKEN_THICKNESS = 0.003

# Identity = motif, never color: every cutout is the same red.
# (part id, motif id, name used in text)
CUTOUTS: tuple[tuple[str, str, str], ...] = (
    ("doily6", "doily6", "six-fold doily"),
    ("doily12", "doily12", "twelve-fold doily"),
    ("fish", "fish", "fish"),
    ("fu", "fu", "fu character"),
)
assert tuple(part_id for part_id, _m, _n in CUTOUTS) == MOTIF_IDS

# ------------------------------------------------------------ difficulty
# The easy/hard axis (2026-09-20) is a property of the generated SCENE, not
# a cell dimension: the A x B taxonomy is untouched. The cutout roster is
# chosen by the generator and travels on the per-episode scene (its part
# list and kit cells ARE the roster), so nothing downstream reads a module
# global -- which matters because demo recording runs in spawned workers.
EASY_CUTOUTS: tuple[tuple[str, str, str], ...] = CUTOUTS[:2]
PROFILES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "hard": CUTOUTS,
    "easy": EASY_CUTOUTS,
}
DEFAULT_PROFILE = "hard"


def cutouts_for_profile(profile: str | None) -> tuple[tuple[str, str, str], ...]:
    name = DEFAULT_PROFILE if profile is None else str(profile)
    if name not in PROFILES:
        raise ValueError(f"unknown paper_cut difficulty profile: {profile!r}")
    return PROFILES[name]


def cutouts_for_ids(ids: Any) -> tuple[tuple[str, str, str], ...]:
    """The CUTOUTS rows for `ids`, in the canonical CUTOUTS order -- the
    roster read back off a scene, a kit order or a placement dict."""
    wanted = {str(value) for value in ids}
    chosen = tuple(row for row in CUTOUTS if row[0] in wanted)
    if len(chosen) != len(wanted):
        unknown = wanted - {row[0] for row in CUTOUTS}
        raise ValueError(f"unknown paper_cut cutout ids: {sorted(unknown)}")
    return chosen

# ---------------------------------------------------------------- jitter
# Per-episode scene jitter (2026-09-21), the box_modules move ported to
# paper_cut: the kit is ONE RIGID UNIT and an episode draws exactly two
# numbers for it -- a common-mode translation and a uniform scale.
#
# WHAT JITTERS IS THE KIT, NOT THE PANE.  This is the one place paper
# departs from box, and it is forced by what paper's goal IS.  In box the
# goal is a discrete height profile, so the slots may move underneath it
# freely.  In paper the goal is a METRIC POSITION: mission carries
# ``placements`` (cutout id -> pane xy), the evaluator scores the final
# pose against it at a fixed POSITION_TOLERANCE_M, the instruction text is
# compiled FROM it, and compare_golden.semantic carries mission, text
# and difficulty verbatim as "everything a jitter must NOT touch".  A
# jitter that moved or rescaled the targets would therefore rewrite the
# family's semantics, not its geometry.  So the pane side -- targets,
# tolerance, TASK_MIN_DISPLACEMENT_M, the text -- is frozen, and the
# jitter acts on the SOURCE side: where the kit sits and how big it is.
#
#   translate (dx, dy)  one offset for the whole kit: every kit cell and
#                       the parking slot move together;
#   scale s             one factor on the kit pitch AND on every cutout's
#                       dimensions together, so the kit's own relative
#                       geometry is preserved exactly.
#
# THE SAMPLER IS SCALE-AWARE, which is what lets the scale amplitude be set
# at all (owner ruling 2026-09-22: "scaling jitter set normally").  A cutout
# keeps its size from the tray to the pane, so scaling the pieces under a
# FROZEN arrangement eats the PANE_GAP = 10 mm the generator sampled at:
# measured that way, the largest uniform scale the hard row survives is
# 1.0056.  The fix is not to freeze the arrangement -- it is to sample the
# arrangement at the size the pieces actually are, so an episode's targets
# are valid for its own kit.  ``arrangement_clear(..., scale)`` and
# ``placement_region(scale)`` do that, and mission, the instruction text
# and the golden semantics are untouched: the goal stays a metric pane
# position, only its DISTRIBUTION moves with the scale.  (This is the
# second of the two options the earlier note left open; the first, rescaling
# the targets with the kit, would have rewritten the mission and the text.)
#
# Amplitude, measured not guessed, on BOTH planes.
#
# (a) Sampler, abstract plane (40 test cases per point).  The
# scale-aware sampler NEVER fails on either row over s in [0.80, 1.20]
# (40/40 test cases at every point), so on this plane the binding quantity is
# cost, not feasibility -- median point draws per test case, crowded HARD row:
#
#     s     0.80   0.90   1.00   1.05   1.10   1.15   1.20
#     draws   22     46    130    232    803   2396   8316
#
# The easy row is flat (4 -> 5 -> 10) because two cutouts are never
# crowded.  The per-arrangement budget is 20000 draws and the hard row's
# p90 reaches 8690/arrangement at s = 1.20, so the sampler's own limit is
# s <= 1.15 (2230/arrangement).
#
# (b) Render contract, realistic plane (one headless render_placements per
# point, hard row).  This is the side
# that actually binds, and it binds BELOW 1.0:
#
#     s      0.90   0.92   0.94   0.96   0.98   1.00   1.12   1.15   1.20
#     verdict FAIL   pass   pass   pass   pass   pass   pass   pass   pass
#
# s = 0.90 fails "cup attached 3.3 mm above the paper" (the > 2.0 mm
# assert in _check_contract) and it fails at EXACTLY 3.3 mm for three
# independent arrangement draws, so it is deterministic geometry in the
# kit stack, not a sampling accident.  It is NOT diagnosed here and it is
# NOT fixed here: this is an open item.  Taking it as given,
# the feasible interval is (0.91, 1.15] -> binding half-range 0.09 on the
# LOW side.
#
# Amplitude = 0.06, which is 67% of that binding half-range (box_modules
# took 71% of its own).  The realised range is [0.94, 1.06], every point
# of which is measured-pass on both planes, and the nearest measured
# failure sits 0.04 below the low end.  Raising this number requires
# diagnosing the 0.90 render failure first, not a bigger guess.
#
# Like the difficulty roster, the jitter travels ON THE SCENE SPEC: the
# realised kit xy and cutout sizes are written into the scene and the
# draw is recorded under table["jitter"], so every downstream reader
# (script planner, arm env, oracle, evaluator, renderer, policy) rebuilds
# the same kit from the episode it was handed instead of re-drawing it or
# reading a module constant.  The scale is DIMENSIONLESS and the
# translation is in metres, so both the abstract scoring plane and the
# realistic room render use the same two numbers unchanged.
#
# What does NOT scale, because it belongs to the ROBOT rather than the
# kit: SUCTION_RADIUS_M, the parking slot radius, POSITION_TOLERANCE_M,
# CREDIT_FALLOFF_M, TASK_MIN_DISPLACEMENT_M, PANE_GAP and the start
# marker (the tool's home).
JITTER_VERSION = "paper_kit_jitter_v1"
# stream salt: the jitter rng is derived from the scene's OWN seed (which
# the episode rng draws anyway), so switching the jitter on consumes
# nothing from the main stream -- kit order, camera, seed, the sampled
# arrangements and the task order of an unjittered episode all survive
# the change untouched, and only kit geometry moves.
JITTER_STREAM_SALT = 20260921


@dataclass(frozen=True)
class Jitter:
    """Per-episode rigid-kit jitter amplitudes.

    ``translate_m`` is a half-range in metres (the draw is uniform in
    [-a, +a]) and ``scale`` is a dimensionless half-range around 1.0.
    Both planes use both numbers unchanged.  The measured limits behind
    these defaults were recorded during development; the asserts below are the ones
    that can be checked from the constants alone."""

    translate_m: float = 0.030
    scale: float = 0.06

    def __post_init__(self) -> None:
        for name in ("translate_m", "scale"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"jitter {name} must be finite and >= 0")
        if self.scale >= 1.0:
            raise ValueError("jitter scale half-range must stay below 1.0")
        # the kit is rigid, so the only abstract-plane failure mode left is
        # a kit shrunk until the FIXED suction cup can reach a neighbouring
        # cutout from a cell centre
        if (1.0 - self.scale) * KIT_PITCH <= SUCTION_RADIUS_M:
            raise ValueError(
                "jitter scale would shrink the kit inside the fixed "
                f"{SUCTION_RADIUS_M} m suction radius"
            )

    def as_dict(self) -> dict[str, float]:
        return {
            "translate_m": float(self.translate_m),
            "scale": float(self.scale),
        }


# Kit row on the spec plane (below the pane); cell c <-> tray cell c in the
# render.  The kit ORDER (which cutout sits in which cell) is the layout
# perturbation between the test and the demo instance (replay-zero).
KIT_CELLS: tuple[tuple[float, float], ...] = ((-0.30, -0.30), (-0.10, -0.30), (0.10, -0.30), (0.30, -0.30))
KIT_PITCH = 0.20                            # nominal cell-to-cell spacing
START_MARKER = (-0.44, -0.34)               # tool home: robot-side, never jittered

SCENE_JITTER = Jitter()
# BOTH rows are jittered with the same amplitudes: the kit is the same kit
# on hard and easy (the easy row simply leaves two of the four cells
# empty), so the budget that binds one binds the other.  A row mapped to
# None renders and scores exactly as it did before the jitter existed
# (byte-identical scenes).
JITTER_PROFILES: dict[str, Jitter | None] = {
    "hard": SCENE_JITTER,
    "easy": SCENE_JITTER,
}


def jitter_for_profile(profile: str | None) -> Jitter | None:
    name = DEFAULT_PROFILE if profile is None else str(profile)
    if name not in JITTER_PROFILES:
        raise ValueError(f"unknown paper_cut difficulty profile: {profile!r}")
    return JITTER_PROFILES[name]


def draw_jitter(seed: int, jitter: Jitter | None) -> dict[str, Any] | None:
    """The episode's two draws, in a fixed order, from an rng derived from
    the scene's own seed."""
    if jitter is None:
        return None
    rng = np.random.default_rng([int(seed), JITTER_STREAM_SALT])
    translate_unit = [round(float(value), 9) for value in rng.uniform(-1.0, 1.0, 2)]
    scale_unit = round(float(rng.uniform(-1.0, 1.0)), 9)
    return {
        "version": JITTER_VERSION,
        "amplitudes": jitter.as_dict(),
        "translate_unit": translate_unit,
        "scale_unit": scale_unit,
        # realised values, so a reader never has to redo the arithmetic
        "scale": round(1.0 + scale_unit * jitter.scale, 9),
        "translate_m": [
            round(translate_unit[0] * jitter.translate_m, 9),
            round(translate_unit[1] * jitter.translate_m, 9),
        ],
    }


def _jitter_block(table: Any) -> dict[str, Any] | None:
    source = table.table if hasattr(table, "table") else table
    value = source.get("jitter")
    if value is None:
        return None
    if not isinstance(value, dict) or str(value.get("version")) != JITTER_VERSION:
        raise ValueError("paper_cut scene carries an unknown jitter block")
    return value


def kit_transform(table: Any) -> tuple[float, tuple[float, float]]:
    """(scale, (dx, dy)) of this episode's kit, read off the scene it was
    handed.  Identity for a scene generated before the jitter existed."""
    block = _jitter_block(table)
    if block is None:
        return 1.0, (0.0, 0.0)
    dx, dy = block["translate_m"]
    return float(block["scale"]), (float(dx), float(dy))


def kit_cells(
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> tuple[tuple[float, float], ...]:
    """The episode's kit cell centres: the nominal row scaled about its own
    centre and then shifted.  Scaling about the kit centre rather than the
    plane origin keeps the kit where it is instead of sliding it sideways
    as s moves."""
    centre_x = float(np.mean([c[0] for c in KIT_CELLS]))
    centre_y = float(np.mean([c[1] for c in KIT_CELLS]))
    return tuple(
        (
            round(centre_x + (x - centre_x) * scale + translate[0], 9),
            round(centre_y + (y - centre_y) * scale + translate[1], 9),
        )
        for x, y in KIT_CELLS
    )


def parking_slot(
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """The tray-corner parking slot rides with the kit; its RADIUS is the
    robot's, so it never scales."""
    slot = copy.deepcopy(PARKING_SLOT)
    x, y = PARKING_SLOT["xy"]
    slot["xy"] = [
        round(float(x) * scale + translate[0], 9),
        round(float(y) * scale + translate[1], 9),
    ]
    return slot


def cutout_specs(
    cutouts: tuple[tuple[str, str, str], ...] = CUTOUTS,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Every cutout takes the episode's one uniform scale, so the kit's
    relative geometry is preserved exactly."""
    specs = []
    for part_id, motif, shape_name in cutouts:
        radius = CUT_SIZE[motif] / 2
        thickness = TOKEN_THICKNESS
        if scale != 1.0:
            radius = round(radius * scale, 9)
            thickness = round(thickness * scale, 9)
        spec = Token(
            sides=24,
            radius=radius,
            thickness=thickness,
            material="powder_red",
        ).spec()
        spec.update({"id": part_id, "motif": motif, "shape_name": shape_name})
        specs.append(spec)
    return specs


def sample_kit_order(
    rng: np.random.Generator,
    avoid: list[str] | None = None,
    cutouts: tuple[tuple[str, str, str], ...] = CUTOUTS,
) -> list[str]:
    """A permutation of the cutout ids over the kit cells; with `avoid`, a
    derangement of it (no cutout keeps its cell), so video_instruction-frame kit
    coordinates never transfer to the test."""
    ids = [part_id for part_id, _m, _n in cutouts]
    for _ in range(1000):
        order = [ids[i] for i in rng.permutation(len(ids))]
        if avoid is None or all(a != b for a, b in zip(order, avoid)):
            return order
    raise RuntimeError("kit derangement sampling exhausted")


def kit_poses(
    order: list[str],
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> dict[str, dict[str, Any]]:
    cells = kit_cells(scale, translate)
    return {part_id: pose(*cells[cell]) for cell, part_id in enumerate(order)}


def kit_order_of(scene_value: Scene) -> list[str]:
    """Cutout ids by kit cell (cell 0 first), read back from the scene.

    The scene's own part list decides how many cutouts the episode has --
    four on hard, two on easy -- and its own jitter block decides where
    the cells are, so both the roster and the geometry travel with the
    episode instead of being read from a module constant."""
    scale, translate = kit_transform(scene_value)
    cells = kit_cells(scale, translate)
    rounded = [(round(c[0], 4), round(c[1], 4)) for c in cells]
    found: dict[int, str] = {}
    for spec, part_pose in scene_value.parts:
        xy = tuple(round(float(v), 4) for v in part_pose["xy"])
        cell = next(i for i, c in enumerate(rounded) if c == xy)
        found[cell] = str(spec["id"])
    count = len(scene_value.parts)
    if sorted(found) != list(range(count)):
        raise ValueError("paper_cut scene does not place every cutout on a kit cell")
    return [found[i] for i in range(count)]


def pose(x: float, y: float) -> dict[str, Any]:
    return {"xy": [float(x), float(y)], "yaw": 0.0}


def camera(rng: np.random.Generator) -> dict[str, Any]:
    """Scene camera record (the a3 tabletop render is retired in v2; the
    room render has its own fixed camera).  Kept for the Scene contract."""
    azimuth = math.radians(float(rng.uniform(128.0, 142.0)))
    distance = float(rng.uniform(0.52, 0.58))
    height = float(rng.uniform(0.44, 0.49))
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
        "fovy": float(rng.uniform(43.0, 47.0)),
        "rotation_deg": math.degrees(azimuth),
        "distance": distance,
        "height": height,
    }


def scene(
    rng: np.random.Generator,
    kit_order: list[str],
    jitter: Jitter | None = None,
) -> Scene:
    """The scene IS the difficulty carrier: its part list is exactly the
    episode's cutout roster (``kit_order``), so every reader downstream
    recovers the count from the episode it was handed.  It is the jitter
    carrier too: the realised kit geometry is baked into the part poses
    and cutout sizes, and the draw is recorded under table["jitter"].

    The camera and the seed are drawn from ``rng`` in exactly the order
    they always were, and the jitter's own rng hangs off the scene seed,
    so turning the jitter on leaves every other field byte-identical."""
    camera_value = camera(rng)
    scene_seed = int(rng.integers(0, 2**31 - 1))
    block = draw_jitter(scene_seed, jitter)
    scale, translate = (
        (1.0, (0.0, 0.0))
        if block is None
        else (float(block["scale"]), tuple(block["translate_m"]))
    )
    specs = cutout_specs(cutouts_for_ids(kit_order), scale)
    sources = kit_poses(kit_order, scale, translate)
    table: dict[str, Any] = {
        "size": [SPEC_PLANE_HALF[0], SPEC_PLANE_HALF[1], 0.008],
        "material": "oak",
        "mode": "suction",
        "start_marker": list(START_MARKER),
        "suction_radius": SUCTION_RADIUS_M,
        "receptacles": [parking_slot(scale, translate)],
        "pane_half": [PANE_HALF_X, PANE_HALF_Y],
    }
    if block is not None:
        table["jitter"] = copy.deepcopy(block)
    return Scene(
        parts=[
            (copy.deepcopy(spec), copy.deepcopy(sources[str(spec["id"])]))
            for spec in specs
        ],
        table=table,
        camera=camera_value,
        seed=scene_seed,
    )


def arrangement_clear(
    placements: dict[str, Any],
    gap: float = PANE_GAP,
    scale: float = 1.0,
) -> bool:
    """True when no two cutouts' red areas come within `gap` of each other.

    ``scale`` is the episode's uniform cutout scale: a cutout keeps its size
    from the tray to the pane, so the arrangement has to be clear at the size
    the pieces ACTUALLY are this episode, not at the nominal size."""
    size = {part_id: CUT_SIZE[part_id] * float(scale) for part_id in placements}
    ids = list(placements)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            if motifs_overlap(a, placements[a], size[a], b, placements[b], size[b], gap_m=gap):
                return False
    return True


def script_for_placements(
    scene_value: Any,
    placements: dict[str, list[float]],
) -> list[dict[str, Any]]:
    """Deterministic pick-and-stick plan; reads state/Scene only.
    Cutouts are handled in kit-cell order (cell 0 first), the same order the
    room render picks them."""
    if hasattr(scene_value, "parts") and not isinstance(scene_value, dict):
        positions = {
            str(spec["id"]): np.asarray(part_pose["xy"], dtype=float)
            for spec, part_pose in scene_value.parts
        }
        current = np.asarray(scene_value.table["start_marker"], dtype=float)
    else:
        positions = {
            str(part["id"]): np.asarray(part["pose"]["xy"], dtype=float)
            for part in scene_value["parts"]
        }
        current = np.asarray(scene_value["tool_xy"], dtype=float)
    order = sorted(positions, key=lambda pid: (positions[pid][1], positions[pid][0]))
    timestamp = 0.0
    script: list[dict[str, Any]] = [{"goto": current.tolist(), "t": timestamp}]
    for part_id in order:
        source = positions[part_id]
        target = np.asarray(placements[part_id], dtype=float)
        timestamp += max(0.12, float(np.linalg.norm(source - current)) / 1.10)
        script.append(
            {
                "goto": source.tolist(),
                "obj_id": part_id,
                "phase": "approach",
                "t": round(timestamp, 9),
            }
        )
        timestamp += 0.14
        script.append({"pick": True, "obj_id": part_id, "t": round(timestamp, 9)})
        timestamp += max(0.12, float(np.linalg.norm(target - source)) / 1.10)
        script.append(
            {
                "goto": target.tolist(),
                "obj_id": part_id,
                "phase": "carry",
                "t": round(timestamp, 9),
            }
        )
        timestamp += 0.14
        script.append({"place": True, "obj_id": part_id, "t": round(timestamp, 9)})
        positions[part_id] = target
        current = target
    return script


def replay_script(
    scene_value: Scene,
    script: list[dict[str, Any]],
) -> tuple[Trajectory, dict[str, Any]]:
    env = SpecTabletopEnv(mode="suction")
    env.reset(scene_value)
    for row in script:
        if "goto" in row:
            env.step({"goto": copy.deepcopy(row["goto"])})
        elif row.get("pick") is True:
            env.step({"pick": True})
        elif row.get("place") is True:
            env.step({"place": True})
        else:
            raise ValueError(f"unsupported paper_cut script row: {row!r}")
    return env.trajectory, env.state()


def final_positions(final_state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    parts = final_state.get("parts")
    if not isinstance(parts, list):
        raise TypeError("paper_cut final_state.parts must be a list")
    return {str(part["id"]): part for part in parts}


def placement_metrics(
    final_state: dict[str, Any],
    placements: dict[str, list[float]],
) -> dict[str, Any]:
    """Graded position credit per cutout (env place 'success' means slotted,
    which free placement never is -- final poses are the ground truth)."""
    parts = final_positions(final_state)
    errors: dict[str, float] = {}
    credits: dict[str, float] = {}
    held = 0
    for part_id in placements:
        part = parts.get(str(part_id))
        if part is None:
            errors[part_id] = float("inf")
            credits[part_id] = 0.0
            continue
        if bool(part.get("held")):
            held += 1
            errors[part_id] = float("inf")
            credits[part_id] = 0.0
            continue
        error = float(
            np.linalg.norm(
                np.asarray(part["pose"]["xy"], dtype=float)
                - np.asarray(placements[part_id], dtype=float)
            )
        )
        errors[part_id] = error
        if error <= POSITION_TOLERANCE_M:
            credits[part_id] = 1.0
        else:
            credits[part_id] = max(
                0.0, 1.0 - (error - POSITION_TOLERANCE_M) / CREDIT_FALLOFF_M
            )
    finite = [value for value in errors.values() if math.isfinite(value)]
    within = sum(
        1 for value in errors.values() if value <= POSITION_TOLERANCE_M
    )
    return {
        "errors": errors,
        "credits": credits,
        "score": float(sum(credits.values()) / max(len(placements), 1)),
        "within_tolerance": int(within),
        "expected": len(placements),
        "mean_error": float(np.mean(finite)) if finite else float("inf"),
        "max_error": float(max(finite)) if finite else float("inf"),
        "held_at_end": int(held),
    }


def place_attempts(trajectory: Trajectory) -> list[dict[str, Any]]:
    return [
        event
        for event in trajectory.events
        if event.get("kind") == "place" and event.get("obj_id") is not None
    ]


def failed_picks(trajectory: Trajectory) -> list[dict[str, Any]]:
    return [
        event
        for event in trajectory.events
        if event.get("kind") == "pick" and not bool(event.get("success", False))
    ]


__all__ = [
    "CREDIT_FALLOFF_M",
    "CUTOUTS",
    "CUT_SIZE",
    "DEFAULT_PROFILE",
    "EASY_CUTOUTS",
    "JITTER_PROFILES",
    "JITTER_VERSION",
    "KIT_CELLS",
    "KIT_PITCH",
    "Jitter",
    "PROFILES",
    "SCENE_JITTER",
    "TASK_MIN_DISPLACEMENT_M",
    "PANE_GAP",
    "PANE_HALF_X",
    "PANE_HALF_Y",
    "PARKING_CLEARANCE_M",
    "PARKING_SLOT",
    "POSITION_TOLERANCE_M",
    "REGION_X",
    "placement_region",
    "REGION_Y",
    "SUCTION_RADIUS_M",
    "arrangement_clear",
    "cutout_specs",
    "cutouts_for_ids",
    "cutouts_for_profile",
    "draw_jitter",
    "failed_picks",
    "final_positions",
    "jitter_for_profile",
    "kit_cells",
    "kit_order_of",
    "kit_poses",
    "kit_transform",
    "parking_slot",
    "place_attempts",
    "placement_metrics",
    "pose",
    "replay_script",
    "sample_kit_order",
    "scene",
    "script_for_placements",
]

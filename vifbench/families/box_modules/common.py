from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from collections import deque
from collections.abc import Iterable
from typing import Any

import numpy as np

from assetgen.parts import Token
from vifbench.core.scene import Scene
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory


# box_modules v3: REARRANGEMENT. Ten identical
# boxes start ALREADY STACKED in a valid column-height profile P0 on the
# five-column grid; the instruction names a different valid profile P1;
# the family is to restack P0 -> P1. Whenever P0 != P1 there is always both
# an over-height and an under-height column. A breadth-first search over
# legal top-box transfers finds a shortest path, without a staging area.
# The instruction and test start from the SAME profile; scene geometry
# is still drawn independently.
#
# Scoring keeps the v2 split: an abstract flat-table Scene through
# the suction dialect's multi-slot mechanic, with the initial occupancy
# prefilled from P0; the pretty render lives in box_modules.render.
COLS = 5
MAX_LAYERS = 3
BOX_COUNT = 10
CELL_PITCH = 0.09
SLOT_RADIUS = 0.030
SUCTION_RADIUS_M = 0.045

BOX_RADIUS = 0.032
BOX_THICKNESS = 0.024


# ------------------------------------------------------------ difficulty
# The easy/hard axis (2026-09-20) is a property of the generated SCENE, not
# a cell dimension: the A x B taxonomy is untouched. The counts that used to
# be module constants travel as a Grid on the per-episode scene spec, built
# by the generator and read back off the scene (the slot table already spells
# the grid out, so nothing new is written into Scene.table and today's hard
# bytes are unchanged). A module-global mutated by a set_profile would not
# survive demo recording's spawned workers; a value threaded through the
# scene does.
@dataclass(frozen=True)
class Grid:
    """Per-episode box grid: how many columns, how many boxes, how tall."""

    cols: int
    box_count: int
    max_layers: int = MAX_LAYERS

    def __post_init__(self) -> None:
        if self.cols < 2 or self.max_layers < 1:
            raise ValueError("box_modules grid needs >= 2 columns and >= 1 layer")
        if not (0 < self.box_count <= self.cols * self.max_layers):
            raise ValueError("box_modules grid cannot hold that many boxes")

    def as_dict(self) -> dict[str, int]:
        return {
            "cols": int(self.cols),
            "box_count": int(self.box_count),
            "max_layers": int(self.max_layers),
        }


HARD_GRID = Grid(COLS, BOX_COUNT, MAX_LAYERS)
EASY_GRID = Grid(3, 6, MAX_LAYERS)
PROFILES: dict[str, Grid] = {"hard": HARD_GRID, "easy": EASY_GRID}
DEFAULT_PROFILE = "hard"


# ---------------------------------------------------------------- jitter
# (rewritten 2026-09-20, owner correction: the kit is RIGID)
# Per-episode scene jitter. The easy row admits only ten distinct goal
# profiles (3 columns x 6 boxes), so the variety a learner sees cannot
# come from the instruction space; it comes from the SCENE -- the
# bookcase_shelves v3 move, here as a rigid-body jitter of the whole kit.
#
# THE KIT IS ONE RIGID UNIT (owner ruling). Exactly two parameters per
# episode, and both planes of the split use the same two:
#
#   translate (dx, dy)  one offset for the whole grid: every slot and
#                       every box moves together;
#   scale s             one factor on the cell pitch AND on every box's
#                       radius/thickness together, so the row stays
#                       exactly as flush as it was at any s.
#
# Nothing inside the kit moves relative to anything else. That is what
# makes the overlap constraint vanish BY CONSTRUCTION instead of by
# budget: neighbouring boxes are s * (pitch - 2 * radius) apart, which
# never closes. The rejected alternative is kept in the record because it
# was measured: a DIFFERENTIAL scheme (per-cell xy +-8mm, per-box radius
# +-2mm) fits the abstract plane's 26mm of clearance but not the
# render's, where the columns are deliberately flush (4mm) and the carry
# corridor clamp already claims +-3mm of that -- differential lateral
# jitter of only +-1.5mm per cell measured 0.631mm of box-box
# interpenetration against 0.000mm on the unjittered control.
#
# Like the difficulty counts, the jitter travels ON THE SCENE SPEC: the
# realised slot xy and part sizes are written into the scene, and the
# unit draws, the realised (dx, dy, s) and the amplitudes are recorded
# under table["jitter"] so the realistic backends (render.py,
# box_arm.py) reconstruct the same kit from the episode they were handed
# instead of re-drawing or reading a module constant. The scale is
# DIMENSIONLESS and therefore literally the same number on both planes;
# the translation is in metres and each plane has its own amplitude,
# because the abstract lattice (90mm pitch) and the render row (184mm
# pitch) are different sizes.
#
# What does NOT scale: everything that belongs to the ROBOT, not the kit
# -- the suction radius (45mm) and slot radius (30mm) of the scoring
# plane, the finger width, the grasp/place tolerances, the carry
# corridor clamp (+-3mm) and the reach annulus. Those fixed numbers are
# what bound the scale range; the measured limits were recorded during development.
JITTER_VERSION = "box_scene_jitter_v2"
# stream salt: the jitter rng is derived from the scene's OWN seed (which
# is drawn from the episode rng anyway), so switching the jitter on adds
# no draw to the main stream -- profiles, camera and task order stay
# exactly what they were, and only geometry moves.
JITTER_STREAM_SALT = 20260920


@dataclass(frozen=True)
class Jitter:
    """Per-episode rigid-kit jitter amplitudes.

    ``translate_m`` is a half-range in metres (the draw is uniform in
    [-a, +a]) and ``scale`` is a dimensionless half-range around 1.0.
    BOTH planes use both numbers unchanged -- the scale is dimensionless
    and the translation is the same displacement in metres -- so the two
    planes jitter in exactly the same way. The measured limits behind
    these defaults were recorded during development; the asserts below are
    the ones that can be checked from the constants alone."""

    translate_m: float = 0.020
    scale: float = 0.10

    def __post_init__(self) -> None:
        for name in ("translate_m", "scale"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"jitter {name} must be finite and >= 0")
        if self.scale >= 1.0:
            raise ValueError("jitter scale half-range must stay below 1.0")
        # the kit is rigid, so the only abstract-plane failure mode left
        # is a lattice shrunk until the fixed suction radius can reach a
        # NEIGHBOUR's box from a slot centre
        if (1.0 - self.scale) * CELL_PITCH <= SUCTION_RADIUS_M:
            raise ValueError(
                "jitter scale would shrink the lattice inside the fixed "
                f"{SUCTION_RADIUS_M} m suction radius"
            )

    def as_dict(self) -> dict[str, float]:
        return {
            "translate_m": float(self.translate_m),
            "scale": float(self.scale),
        }


SCENE_JITTER = Jitter()
# BOTH rows are jittered (2026-09-20, second owner round). The hard row
# was byte-frozen for one stage while the easy row was verified, then
# given the same amplitudes: 10 boxes over 5 columns sit on the same
# 90mm lattice, so the same budget applies and was re-measured at hard's
# density. A row mapped to None renders and scores exactly as it did
# before the jitter existed (byte-identical scenes).
JITTER_PROFILES: dict[str, Jitter | None] = {
    "hard": SCENE_JITTER,
    "easy": SCENE_JITTER,
}


def grid_for_profile(profile: str | None) -> Grid:
    name = DEFAULT_PROFILE if profile is None else str(profile)
    if name not in PROFILES:
        raise ValueError(f"unknown box_modules difficulty profile: {profile!r}")
    return PROFILES[name]


def jitter_for_profile(profile: str | None) -> Jitter | None:
    name = DEFAULT_PROFILE if profile is None else str(profile)
    if name not in JITTER_PROFILES:
        raise ValueError(f"unknown box_modules difficulty profile: {profile!r}")
    return JITTER_PROFILES[name]


def grid_of_heights(heights: tuple[int, ...], max_layers: int = MAX_LAYERS) -> Grid:
    return Grid(len(heights), sum(int(h) for h in heights), max_layers)


def slot_extents(slots: Any) -> tuple[int, int]:
    """(cols, max_layers) read back off a scene/state slot table: the slot
    ids ``cell_c{col}l{layer}`` already spell out both extents, so the
    scene spec carries the grid without needing a new field."""
    cols = 0
    layers = 0
    for slot in slots:
        body = str(slot["id"])[len("cell_c"):]
        col_text, layer_text = body.split("l")
        cols = max(cols, int(col_text) + 1)
        layers = max(layers, int(layer_text) + 1)
    if cols == 0 or layers == 0:
        raise ValueError("box_modules scene has no cell slots")
    return cols, layers


def valid_heights(heights: tuple[int, ...], grid: Grid = HARD_GRID) -> bool:
    return (
        len(heights) == grid.cols
        and sum(heights) == grid.box_count
        and all(0 <= h <= grid.max_layers for h in heights)
    )


def cell_id(col: int, layer: int) -> str:
    return f"cell_c{col}l{layer}"


def occupied_cells(heights: tuple[int, ...]) -> list[str]:
    return [cell_id(col, layer) for col, h in enumerate(heights) for layer in range(h)]


def heights_of(cells: list[str], cols: int = COLS) -> tuple[int, ...]:
    heights = [0] * cols
    for name in cells:
        body = name[len("cell_c"):]
        col_text, layer_text = body.split("l")
        heights[int(col_text)] = max(heights[int(col_text)], int(layer_text) + 1)
    return tuple(heights)


def rearrange_moves(
    initial: tuple[int, ...],
    target: tuple[int, ...],
    grid: Grid = HARD_GRID,
) -> list[tuple[int, int, int, int]]:
    """Shortest path over layouts: (src_col, src_layer, dst_col, dst_layer).

    Each edge moves one column's top box to another column's top, with
    at most ``grid.max_layers`` boxes per column. Breadth-first search
    minimizes the number of moves. Neighbours are visited in ascending
    (source column, destination column) order, and the first visit wins:
    ties therefore choose the lexicographically first column-move path.
    Both the instruction renderer and test oracle call this planner.
    """
    initial, target = tuple(initial), tuple(target)
    if not valid_heights(initial, grid) or not valid_heights(target, grid):
        raise ValueError("rearrange_moves requires two valid height profiles")
    parents = {initial: None}
    pending = deque([initial])
    while pending:
        current = pending.popleft()
        if current == target:
            moves: list[tuple[int, int, int, int]] = []
            while parents[current] is not None:
                previous, move = parents[current]
                moves.append(move)
                current = previous
            return list(reversed(moves))
        for src in range(grid.cols):
            if current[src] == 0:
                continue
            for dst in range(grid.cols):
                if dst == src or current[dst] == grid.max_layers:
                    continue
                successor = list(current)
                successor[src] -= 1
                successor[dst] += 1
                successor = tuple(successor)
                if successor not in parents:
                    move = (src, current[src] - 1, dst, current[dst])
                    parents[successor] = (current, move)
                    pending.append(successor)
    raise RuntimeError("no legal restack path between valid profiles")


def box_specs(
    box_count: int = BOX_COUNT,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Every box is the same box: the episode's uniform scale is applied
    to all of them identically, so the kit stays a kit."""
    specs = []
    radius = BOX_RADIUS if scale == 1.0 else round(BOX_RADIUS * scale, 9)
    thickness = (
        BOX_THICKNESS if scale == 1.0 else round(BOX_THICKNESS * scale, 9)
    )
    for index in range(box_count):
        spec = Token(
            sides=4,
            radius=radius,
            thickness=thickness,
            material="powder_sand",
        ).spec()
        spec.update({"id": f"box_{index}"})
        specs.append(spec)
    return specs


def initial_cell_assignment(
    heights: tuple[int, ...],
    box_count: int | None = None,
) -> dict[str, str]:
    """box_id -> cell_id for the starting stack: sorted box ids fill the
    occupied cells in (column, layer) order, bottom layer first. Boxes are
    interchangeable, so the assignment only needs to be deterministic."""
    cells = [
        cell_id(col, layer)
        for col in range(len(heights))
        for layer in range(heights[col])
    ]
    total = BOX_COUNT if box_count is None else int(box_count)
    boxes = [f"box_{index}" for index in range(total)]
    if len(cells) != len(boxes):
        raise ValueError("initial profile must place every box")
    return dict(zip(boxes, cells))


def pose(x: float, y: float) -> dict[str, Any]:
    return {"xy": [float(x), float(y)], "yaw": 0.0}


def camera(rng: np.random.Generator) -> dict[str, Any]:
    azimuth = math.radians(float(rng.uniform(128.0, 142.0)))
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
        "fovy": float(rng.uniform(43.0, 47.0)),
        "rotation_deg": math.degrees(azimuth),
        "distance": distance,
        "height": height,
    }


def cell_slots(
    grid: Grid = HARD_GRID,
    scale: float = 1.0,
    translate: tuple[float, float] = (0.0, 0.0),
) -> list[dict[str, Any]]:
    """The episode's cell lattice: the nominal lattice scaled about the
    row centre and then translated as one rigid body. A cell's slot and
    the box sitting in it are the same point, so the plan, the start
    poses and the seats all move together."""
    dx, dy = float(translate[0]), float(translate[1])
    return [
        {
            "id": cell_id(col, layer),
            "xy": [
                round(
                    scale * (col - (grid.cols - 1) / 2.0) * CELL_PITCH + dx, 6
                ),
                round(scale * layer * CELL_PITCH + dy, 6),
            ],
            # the slot's acceptance radius belongs to the TOOL, not the
            # kit: it does not scale (see the jitter note)
            "radius": SLOT_RADIUS,
        }
        for col in range(grid.cols)
        for layer in range(grid.max_layers)
    ]


def draw_jitter(seed: int, jitter: Jitter | None) -> dict[str, Any] | None:
    """The episode's two draws, in a fixed order, from an rng derived
    from the scene's own seed (which the episode rng produced): adding
    the jitter therefore consumes nothing from the main stream, so the
    height profiles, the camera and the task order of an unjittered
    episode survive the change untouched."""
    if jitter is None:
        return None
    rng = np.random.default_rng([int(seed), JITTER_STREAM_SALT])
    translate_unit = [
        round(float(value), 9) for value in rng.uniform(-1.0, 1.0, 2)
    ]
    scale_unit = round(float(rng.uniform(-1.0, 1.0)), 9)
    return {
        "version": JITTER_VERSION,
        "amplitudes": jitter.as_dict(),
        "translate_unit": translate_unit,
        "scale_unit": scale_unit,
        # realised values, so a reader never has to redo the arithmetic;
        # both planes use these two unchanged
        "scale": round(1.0 + scale_unit * jitter.scale, 9),
        "translate_m": [
            round(translate_unit[0] * jitter.translate_m, 9),
            round(translate_unit[1] * jitter.translate_m, 9),
        ],
    }


def _jitter_block(table: Any) -> dict[str, Any] | None:
    value = (table.table if hasattr(table, "table") else table).get("jitter")
    if value is None:
        return None
    if not isinstance(value, dict) or str(value.get("version")) != JITTER_VERSION:
        raise ValueError("box_modules scene carries an unknown jitter block")
    return value


def scene_transform(table: Any) -> tuple[float, tuple[float, float]]:
    """(scale, (dx, dy)) of the ABSTRACT lattice, off the episode."""
    block = _jitter_block(table)
    if block is None:
        return 1.0, (0.0, 0.0)
    dx, dy = block["translate_m"]
    return float(block["scale"]), (float(dx), float(dy))


def render_transform(table: Any) -> tuple[float, float, float]:
    """(scale, tx, ty) of the REALISTIC kit, off the episode.

    Literally the same two numbers as the scoring plane. The render's
    second axis is DEPTH (its layer axis is z, where the boxes rest on
    each other), so the abstract lattice's layer-axis translation
    becomes the row's depth translation."""
    block = _jitter_block(table)
    if block is None:
        return 1.0, 0.0, 0.0
    dx, dy = block["translate_m"]
    return float(block["scale"]), float(dx), float(dy)


def scene(
    rng: np.random.Generator,
    heights: tuple[int, ...],
    grid: Grid = HARD_GRID,
    jitter: Jitter | None = None,
) -> Scene:
    """Abstract scoring Scene whose initial state IS the profile: every
    box sits at its starting cell's slot and the table occupancy is
    prefilled accordingly.

    The scene is the difficulty carrier: its slot table spells out the
    column/layer extents and its part list the box count, so every reader
    downstream (script planner, env, oracle, evaluator) recovers the grid
    from the episode it was handed rather than from a module constant."""
    if not valid_heights(tuple(heights), grid):
        raise ValueError("scene requires a valid initial height profile")
    camera_value = camera(rng)
    scene_seed = int(rng.integers(0, 2**31 - 1))
    block = draw_jitter(scene_seed, jitter)
    scale, translate = (
        (1.0, (0.0, 0.0)) if block is None
        else (float(block["scale"]), tuple(block["translate_m"]))
    )
    specs = box_specs(grid.box_count, scale)
    slots = cell_slots(grid, scale, translate)
    receptacle_xy = {str(slot["id"]): slot["xy"] for slot in slots}
    assignment = initial_cell_assignment(tuple(heights), grid.box_count)
    sources = {
        box_id: pose(*receptacle_xy[cell]) for box_id, cell in assignment.items()
    }
    occupancy = {cell: box_id for box_id, cell in assignment.items()}
    table: dict[str, Any] = {
        "size": [grid.cols * CELL_PITCH / 2 + 0.08, 0.44, 0.010],
        "material": "oak",
        "mode": "suction",
        "start_marker": [0.0, -0.44],
        "start_marker_visible": False,
        "suction_radius": SUCTION_RADIUS_M,
        "receptacles": slots,
        "occupancy": occupancy,
        "initial_heights": [int(h) for h in heights],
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


def script_for_rearrange(
    scene_value: Any,
    target_cells: list[str],
) -> list[dict[str, Any]]:
    """Deterministic restack plan; reads state/Scene only.

    The GRID is derived from the scene's slot table too, so the same
    planner drives an easy (3 x 6) and a hard (5 x 10) episode without a
    module-level switch.

    The initial profile is derived from the scene's slot occupancy, the
    move list from rearrange_moves, and each move relocates whichever box
    currently occupies the source column's top cell (boxes are
    interchangeable; identity = position)."""

    if hasattr(scene_value, "parts") and not isinstance(scene_value, dict):
        slots = scene_value.table["receptacles"]
        receptacle_xy = {
            str(slot["id"]): np.asarray(slot["xy"], dtype=float)
            for slot in slots
        }
        occupancy = {
            str(receptacle_id): occupant
            for receptacle_id, occupant in scene_value.table.get("occupancy", {}).items()
        }
        current = np.asarray(scene_value.table["start_marker"], dtype=float)
    else:
        slots = scene_value["receptacles"]
        receptacle_xy = {
            str(slot["id"]): np.asarray(slot["xy"], dtype=float)
            for slot in slots
        }
        occupancy = {
            str(receptacle_id): occupant
            for receptacle_id, occupant in scene_value.get("occupancy", {}).items()
        }
        current = np.asarray(scene_value["tool_xy"], dtype=float)
    cols, max_layers = slot_extents(slots)
    initial = [0] * cols
    for col in range(cols):
        for layer in range(max_layers):
            if occupancy.get(cell_id(col, layer)) is not None:
                initial[col] = max(initial[col], layer + 1)
    target = heights_of(target_cells, cols)
    grid = Grid(cols, sum(initial), max_layers)
    occ = dict(occupancy)
    timestamp = 0.0
    script: list[dict[str, Any]] = [{"goto": current.tolist(), "t": timestamp}]
    for src, src_layer, dst, dst_layer in rearrange_moves(tuple(initial), target, grid):
        src_cell = cell_id(src, src_layer)
        dst_cell = cell_id(dst, dst_layer)
        box_id = occ.get(src_cell)
        if box_id is None:
            raise RuntimeError(f"rearrange script found no box at {src_cell}")
        source = receptacle_xy[src_cell]
        target_xy = receptacle_xy[dst_cell]
        timestamp += max(0.12, float(np.linalg.norm(source - current)) / 1.10)
        script.append(
            {
                "goto": source.tolist(),
                "obj_id": box_id,
                "phase": "approach",
                "t": round(timestamp, 9),
            }
        )
        timestamp += 0.14
        script.append({"pick": True, "obj_id": box_id, "t": round(timestamp, 9)})
        timestamp += max(0.12, float(np.linalg.norm(target_xy - source)) / 1.10)
        script.append(
            {
                "goto": target_xy.tolist(),
                "obj_id": box_id,
                "phase": "carry",
                "t": round(timestamp, 9),
            }
        )
        timestamp += 0.14
        script.append({"place": True, "obj_id": box_id, "t": round(timestamp, 9)})
        occ[src_cell] = None
        occ[dst_cell] = box_id
        current = target_xy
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
            raise ValueError(f"unsupported box_modules script row: {row!r}")
    return env.trajectory, env.state()


def initial_occupied_cells(source: Any) -> list[str]:
    """The cells occupied when the EPISODE BEGAN, recovered from whatever
    carries that episode.

    ``source`` may be a Scene, a scene dict, a scene ``table`` dict or an
    env state -- anything holding an ``occupancy`` table -- or, failing
    that, a mission/profile dict holding ``initial_heights``. Like every other
    reader in this package, it recovers the per-episode fact from
    the episode it was handed; never from a module constant, because both
    the difficulty profile and the per-episode jitter live on the scene.
    """
    table: Any = None
    if hasattr(source, "test_scene") and getattr(source, "test_scene") is not None:
        source = getattr(source, "test_scene")
    if hasattr(source, "table"):
        table = getattr(source, "table")
    elif isinstance(source, dict):
        if isinstance(source.get("table"), dict):
            table = source["table"]
        elif isinstance(source.get("occupancy"), dict):
            table = source
    if isinstance(table, dict) and isinstance(table.get("occupancy"), dict):
        return sorted(
            str(cell)
            for cell, occupant in table["occupancy"].items()
            if occupant is not None
        )
    heights = None
    if isinstance(table, dict):
        heights = table.get("initial_heights")
    if heights is None and hasattr(source, "mission"):
        heights = getattr(source, "mission").get("initial_heights")
    if heights is None and isinstance(source, dict):
        heights = source.get("initial_heights")
    if heights is None:
        raise TypeError(
            "cannot recover the box_modules episode's initial occupancy from "
            f"{type(source).__name__}: pass a scene, a state or a mission carrying "
            "initial_heights"
        )
    return sorted(occupied_cells(tuple(int(value) for value in heights)))


def shape_metrics(
    final_state: dict[str, Any],
    target_cells: list[str],
    initial_cells: Iterable[str],
) -> dict[str, Any]:
    """Graded credit for the work the episode actually had to do.

    The binary criterion is untouched (``occupied_target == expected`` and
    ``extra_occupied == 0``); only the scalar changed. Crediting every
    occupied target cell hands out points for boxes that never moved --
    measured on the hard row, a do-nothing rollout collected 0.44 that
    way, which is most of what a sibling instruction's rollout collected
    too. So the scalar is re-based on the two piles of work the goal
    implies against THIS episode's starting occupancy:

      must_fill  -- target cells that started empty,
      must_clear -- cells occupied at the start the goal wants empty,

    with ``work = |must_fill| + |must_clear|``, and

      credit = clamp((done - broken - extra_new) / work, 0, 1)

    where ``done`` counts the filled/cleared cells, ``broken`` the cells
    that were already right at the start and ended wrong, and
    ``extra_new`` ONLY the off-target cells the POLICY filled -- not a
    box that started in a must_clear cell and has not been moved yet.
    Charging that box again would not change an idle rollout (its
    numerator is already 0) and would pin the credit at 0 across the
    first third of the work. As it stands each greedy move fills one
    cell and clears one, so k of m moves scores k/m, an idle rollout
    scores 0, and credit reaches 1.0 exactly when the binary criterion
    holds.
    """
    occupancy = final_state.get("occupancy")
    if not isinstance(occupancy, dict):
        raise TypeError("box_modules final_state.occupancy must be a dictionary")
    target_set = set(target_cells)
    initial_set = {str(cell) for cell in initial_cells}
    occupied = {
        str(receptacle_id)
        for receptacle_id, occupant in occupancy.items()
        if occupant is not None
    }
    occupied_target = len(target_set & occupied)
    # the BINARY criterion's counter, unchanged: every occupied cell
    # outside the target set, whoever put it there
    extra_occupied = len(occupied - target_set)
    must_fill = target_set - initial_set
    must_clear = initial_set - target_set
    work = len(must_fill) + len(must_clear)
    if work == 0:
        # sample_test case draws five DISTINCT height profiles (three task
        # targets, the test initial, the demo initial) and shape_gate
        # re-checks that every task's goal differs from BOTH initials,
        # so no generated instance is already solved. An unreachable
        # state, not a policy outcome: the ratio would be 0/0.
        raise ValueError(
            "box_modules shape_metrics needs a goal that differs from the "
            "episode's initial occupancy (work == 0: nothing to fill, "
            "nothing to clear)"
        )
    done = len(must_fill & occupied) + len(must_clear - occupied)
    # the GRADED counter: off-target cells that were empty at the start,
    # i.e. only what the policy itself put in the wrong place
    extra_new = len(occupied - target_set - initial_set)
    broken = len((target_set & initial_set) - occupied) + extra_new
    held = 1 if final_state.get("held_obj") is not None else 0
    credit = (done - broken - extra_new) / work
    return {
        "occupied_target": int(occupied_target),
        "expected": len(target_set),
        "extra_occupied": int(extra_occupied),
        "extra_new": int(extra_new),
        "held_at_end": int(held),
        "must_fill": len(must_fill),
        "must_clear": len(must_clear),
        "work": int(work),
        "done": int(done),
        "broken": int(broken),
        "score": float(min(max(credit, 0.0), 1.0)),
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
    "BOX_COUNT",
    "BOX_RADIUS",
    "BOX_THICKNESS",
    "CELL_PITCH",
    "COLS",
    "DEFAULT_PROFILE",
    "EASY_GRID",
    "HARD_GRID",
    "JITTER_PROFILES",
    "JITTER_VERSION",
    "MAX_LAYERS",
    "PROFILES",
    "SCENE_JITTER",
    "SLOT_RADIUS",
    "SUCTION_RADIUS_M",
    "Grid",
    "Jitter",
    "box_specs",
    "camera",
    "cell_id",
    "cell_slots",
    "draw_jitter",
    "failed_picks",
    "grid_for_profile",
    "jitter_for_profile",
    "render_transform",
    "scene_transform",
    "grid_of_heights",
    "heights_of",
    "initial_cell_assignment",
    "initial_occupied_cells",
    "occupied_cells",
    "place_attempts",
    "pose",
    "rearrange_moves",
    "replay_script",
    "scene",
    "script_for_rearrange",
    "shape_metrics",
    "slot_extents",
    "valid_heights",
]

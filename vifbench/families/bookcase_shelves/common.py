from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from assetgen.parts import Token
from vifbench.core.scene import Scene
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory


# bookcase_shelves: identical shelf boards are
# taken from a pile on a side table and seated into SLOTS of a two-column
# bookcase whose column row-heights are deliberately misaligned, so a
# demonstrated height never maps trivially onto the other column. Each
# target is a 2-3 slot subset of the 8 slots (84 possible targets).
#
# Scoring runs on an abstract flat-table Scene through the existing suction
# dialect's multi-slot mechanic (each slot is a real slot at an ABSTRACT
# xy -- this Scene is never rendered for a human). The pretty render
# (test image / demo video) is a separate module, bookcase_shelves.render,
# that builds the actual floor scene (case, pile, floor-mounted Panda) and
# is driven by the same semantic target -- the split-scoring-from-rendering
# architecture box_modules established; v2 also exposes that
# rig as the family's OSC robot execution backend (vifbench.envs.bookcase_arm).
COLUMNS = ("l", "r")
ROWS_PER_COLUMN = 4
SHELF_COUNT = 3
MIN_TARGET = 2
MAX_TARGET = 3
SLOT_PITCH = 0.085
COLUMN_GAP = 0.20
SLOT_RADIUS = 0.030
SUCTION_RADIUS_M = 0.045

SHELF_RADIUS = 0.030
SHELF_THICKNESS = 0.012


def receptacle_id(column: str, row: int) -> str:
    return f"slot_{column}{row}"


def all_slot_ids() -> list[str]:
    return [receptacle_id(column, row) for column in COLUMNS for row in range(ROWS_PER_COLUMN)]


def parse_slot(name: str) -> tuple[str, int]:
    body = name[len("slot_"):]
    column, row_text = body[0], body[1:]
    if column not in COLUMNS or not row_text.isdigit():
        raise ValueError(f"malformed bookcase slot id: {name!r}")
    row = int(row_text)
    if not 0 <= row < ROWS_PER_COLUMN:
        raise ValueError(f"bookcase slot row out of range: {name!r}")
    return column, row


def shelf_specs() -> list[dict[str, Any]]:
    specs = []
    for index in range(SHELF_COUNT):
        spec = Token(
            sides=4,
            radius=SHELF_RADIUS,
            thickness=SHELF_THICKNESS,
            material="powder_sand",
        ).spec()
        spec.update({"id": f"shelf_{index}"})
        specs.append(spec)
    return specs


def kit_poses(video_instruction: bool) -> dict[str, dict[str, Any]]:
    """Shelves start on a line; the demo instance uses the opposite edge and
    reversed order (layout perturbation, replay-zero)."""
    order = [f"shelf_{index}" for index in range(SHELF_COUNT)]
    xs = np.linspace(-SLOT_PITCH, SLOT_PITCH, SHELF_COUNT)
    if video_instruction:
        edge_y = -0.26
        return {
            shelf_id: pose(x, edge_y)
            for shelf_id, x in zip(reversed(order), xs)
        }
    edge_y = 0.26
    return {shelf_id: pose(x, edge_y) for shelf_id, x in zip(order, xs)}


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


def slot_slots() -> list[dict[str, Any]]:
    """Abstract xy layout: two columns of four, the right column offset by
    half a pitch -- the same misalignment the rendered case has, so even
    the abstract layout never lets a row index line up across columns."""
    entries = []
    for column_index, column in enumerate(COLUMNS):
        x = (column_index - 0.5) * COLUMN_GAP
        y_offset = 0.0 if column == "l" else SLOT_PITCH / 2.0
        for row in range(ROWS_PER_COLUMN):
            entries.append(
                {
                    "id": receptacle_id(column, row),
                    "xy": [
                        round(x, 6),
                        round((row - (ROWS_PER_COLUMN - 1) / 2.0) * SLOT_PITCH + y_offset, 6),
                    ],
                    "radius": SLOT_RADIUS,
                }
            )
    return entries


def scene(rng: np.random.Generator, video_instruction: bool) -> Scene:
    specs = shelf_specs()
    sources = kit_poses(video_instruction)
    table: dict[str, Any] = {
        "size": [COLUMN_GAP / 2 + 0.14, 0.34, 0.010],
        "material": "oak",
        "mode": "suction",
        "start_marker": [0.0, -0.32],
        "start_marker_visible": False,
        "suction_radius": SUCTION_RADIUS_M,
        "receptacles": slot_slots(),
    }
    return Scene(
        parts=[
            (copy.deepcopy(spec), copy.deepcopy(sources[str(spec["id"])]))
            for spec in specs
        ],
        table=table,
        camera=camera(rng),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


def script_for_slots(
    scene_value: Any,
    target_slots: list[str],
    *,
    ordered: bool = False,
) -> list[dict[str, Any]]:
    """Deterministic pick-and-seat plan; reads state/Scene only.

    Shelves are interchangeable (identity = position, not appearance): the
    i-th shelf in the kit seats the i-th target slot in sorted order. The
    slots are frames in a rigid case, so no ordering constraint exists
    between them."""

    if hasattr(scene_value, "parts") and not isinstance(scene_value, dict):
        positions = {
            str(spec["id"]): np.asarray(part_pose["xy"], dtype=float)
            for spec, part_pose in scene_value.parts
        }
        receptacle_xy = {
            str(slot["id"]): np.asarray(slot["xy"], dtype=float)
            for slot in scene_value.table["receptacles"]
        }
        current = np.asarray(scene_value.table["start_marker"], dtype=float)
    else:
        positions = {
            str(part["id"]): np.asarray(part["pose"]["xy"], dtype=float)
            for part in scene_value["parts"]
        }
        receptacle_xy = {
            str(slot["id"]): np.asarray(slot["xy"], dtype=float)
            for slot in scene_value["receptacles"]
        }
        current = np.asarray(scene_value["tool_xy"], dtype=float)
    shelf_ids = sorted(positions)
    # ordered=True keeps the caller's slot order (bookcase_hard installs
    # bottom-up per column in a measured column order); the easy row
    # always passes sorted order
    targets = list(target_slots) if ordered else sorted(target_slots)
    if len(shelf_ids) < len(targets):
        raise ValueError("fewer shelves than target slots")
    timestamp = 0.0
    script: list[dict[str, Any]] = [{"goto": current.tolist(), "t": timestamp}]
    for shelf_id, slot in zip(shelf_ids, targets):
        source = positions[shelf_id]
        target = receptacle_xy[slot]
        timestamp += max(0.12, float(np.linalg.norm(source - current)) / 1.10)
        script.append(
            {
                "goto": source.tolist(),
                "obj_id": shelf_id,
                "phase": "approach",
                "t": round(timestamp, 9),
            }
        )
        timestamp += 0.14
        script.append({"pick": True, "obj_id": shelf_id, "t": round(timestamp, 9)})
        timestamp += max(0.12, float(np.linalg.norm(target - source)) / 1.10)
        script.append(
            {
                "goto": target.tolist(),
                "obj_id": shelf_id,
                "phase": "carry",
                "t": round(timestamp, 9),
            }
        )
        timestamp += 0.14
        script.append({"place": True, "obj_id": shelf_id, "t": round(timestamp, 9)})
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
            raise ValueError(f"unsupported bookcase_shelves script row: {row!r}")
    return env.trajectory, env.state()


def slot_metrics(
    final_state: dict[str, Any],
    target_slots: list[str],
) -> dict[str, Any]:
    occupancy = final_state.get("occupancy")
    if not isinstance(occupancy, dict):
        raise TypeError("bookcase_shelves final_state.occupancy must be a dictionary")
    target_set = set(target_slots)
    occupied_target = sum(1 for slot in target_slots if occupancy.get(slot) is not None)
    extra_occupied = sum(
        1
        for name, occupant in occupancy.items()
        if occupant is not None and name not in target_set
    )
    held = 1 if final_state.get("held_obj") is not None else 0
    credit = max(0, occupied_target - extra_occupied) / max(len(target_slots), 1)
    return {
        "occupied_target": int(occupied_target),
        "expected": len(target_slots),
        "extra_occupied": int(extra_occupied),
        "held_at_end": int(held),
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
    "COLUMNS",
    "MAX_TARGET",
    "MIN_TARGET",
    "ROWS_PER_COLUMN",
    "SHELF_COUNT",
    "SLOT_PITCH",
    "SUCTION_RADIUS_M",
    "all_slot_ids",
    "camera",
    "failed_picks",
    "kit_poses",
    "parse_slot",
    "place_attempts",
    "pose",
    "replay_script",
    "scene",
    "script_for_slots",
    "shelf_specs",
    "receptacle_id",
    "slot_metrics",
    "slot_slots",
]

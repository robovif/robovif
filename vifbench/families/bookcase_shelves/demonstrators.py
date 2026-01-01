"""a3 (cursor) and a2h (human pointer) video instructions for bookcase_shelves.

What is shown: the task's target slots, one after another in sorted slot
order, in the instruction scene (the instruction scene's slot-height jitter).
The cursor dwells in each target slot's opening at board height and a
translucent ghost board fades in where the board will sit; the human touches
the same spot with the tip of a pointer stick.  Nothing is moved: the boards
stay in their pile on the rug.

The clip determines the task because the indicated slot set is the
task's occupied-slot target, siblings have distinct sets, and every
indicated point is decoded back to its slot from its pixel position alone
(``certify_test_case``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vifbench.core.test_case import TestCase, Task
from vifbench.core.scene import Scene
from vifbench.envs import furniture_demo as fd

from . import render
from .common import all_slot_ids, parse_slot

APPROACH = (0.0, -0.96, 0.29)  # from the room side, a little from above
INSET = 0.03  # indicated point: this far inside the slot opening, at board height
CURSOR_REST = (0.45, 0.05, 0.75)
# a pixel-decoded slot must be at least this far from every other slot's
# indicated point (half of it is the decoding's robustness radius)
MIN_SEPARATION_PX = 20.0


def _slot_point(name: str) -> np.ndarray:
    column, row = parse_slot(name)
    return np.array([render.COL_X[column], render.FRONT_Y + INSET, render.ROW_Z[column][row]])


def _ghost_name(slot: str) -> str:
    return f"ghost_{slot}"


def demo_plan(target_slots: list[str], seed: int) -> fd.DemoPlan:
    render.apply_scene_seed(seed)
    events = [
        fd.Indication(
            point=tuple(float(v) for v in _slot_point(slot)),
            approach=APPROACH,
            label=slot,
            ghost=(_ghost_name(slot),),
        )
        for slot in sorted(target_slots)
    ]
    return fd.DemoPlan(events, CURSOR_REST, {"receptacles": sorted(target_slots), "seed": int(seed)})


def _pedestal(geom: Any) -> bool:
    return geom.get("type") == "cylinder" and str(geom.get("size", "")).startswith("0.16 ")


def room_spec(seed: int, target_slots: list[str]) -> tuple[fd.RoomSpec, list[str]]:
    render.apply_scene_seed(seed)
    xml = fd.strip_bodies(render._build_scene(), ["panda_root"], geom_filter=_pedestal)
    ghosts = []
    names = []
    for slot in sorted(target_slots):
        column, row = parse_slot(slot)
        centre = (render.COL_X[column], render.SHELF_SEATED_Y, render.ROW_Z[column][row])
        ghosts.append(fd.ghost_geom(_ghost_name(slot), "box", size=render.SHELF_HALF, pos=centre))
        names.append(_ghost_name(slot))
    xml = fd.add_fragments(xml, worldbody="".join(ghosts))
    mocap = {f"shelf{k}": (render._pile_center(k), (1.0, 0.0, 0.0, 0.0)) for k in range(render.N_PILE)}
    case_lo = (render.CX - render.WID / 2 - 0.03, render.FRONT_Y - 0.02, 0.0)
    case_hi = (render.CX + render.WID / 2 + 0.03, render.BACK_Y + 0.02, render.CASE_LIFT + render.HGT + 0.10)
    room = fd.RoomSpec(
        xml=xml,
        width=render.FRAME_W,
        height=render.FRAME_H,
        fps=float(render.FPS),
        mocap=mocap,
        collision_bodies=("case_", "shelf"),
        collision_geoms=("floor",),
        keep_out_y=0.75,
        keep_out_boxes=((case_lo, case_hi),),
    )
    return room, names


def _instruction_seed(task: Task) -> int:
    return int(Scene.from_dict(task.instruction_spec["instruction_scenes"][0]).seed)


def _demonstrated_slots(task: Task) -> list[str]:
    return list(task.mission["occupied_slots"])


def demonstrator_of(task: Task) -> str:
    return fd.demonstrator_of(task.cell.a)


def _setup(task: Task) -> tuple[fd.RoomSpec, fd.DemoPlan, list[str]]:
    seed = _instruction_seed(task)
    slots = _demonstrated_slots(task)
    room, ghosts = room_spec(seed, slots)
    return room, demo_plan(slots, seed), ghosts


def render_task(task: Task, *, goal_image_only: bool = False) -> tuple[np.ndarray, fd.ClipTrace]:
    room, plan, ghosts = _setup(task)
    return fd.render_clip(room, plan, demonstrator_of(task), ghost_names=ghosts, goal_image_only=goal_image_only)


def qc_task(task: Task, *, check_determinism: bool = False, keep_frames: int = 0) -> dict[str, Any]:
    room, plan, ghosts = _setup(task)
    return fd.qc_clip(room, plan, demonstrator_of(task), ghost_names=ghosts, check_determinism=check_determinism,
                      keep_frames=keep_frames)


def camera() -> fd.Camera:
    pos, lookat, fovy = render.CAMERA
    return fd.Camera.look_at(pos, lookat, fovy, render.FRAME_W, render.FRAME_H)


def decode_plan(plan: fd.DemoPlan, seed: int) -> dict[str, Any]:
    """Slots read back from the indicated points' pixels (nearest slot
    among all eight in the same instruction scene)."""

    cam = camera()
    render.apply_scene_seed(seed)
    candidates = {slot: cam.pixel(_slot_point(slot)) for slot in all_slot_ids()}
    decoded, margins = [], []
    for event in plan.events:
        pixel = cam.pixel(event.point)
        ranked = sorted((float(np.linalg.norm(pixel - c)), slot) for slot, c in candidates.items())
        decoded.append(ranked[0][1])
        margins.append(ranked[1][0] - ranked[0][0])
    return {"decoded": sorted(decoded), "min_separation_px": round(float(min(margins)), 2)}


def certify_test_case(test_case: TestCase) -> dict[str, Any]:
    """The clip of every task indicates exactly that task's target: the
    pixel-decoded slot set equals its own occupied set and no sibling's, and
    every indicated slot is at least MIN_SEPARATION_PX from the next-nearest
    slot in the image."""

    tasks = []
    for index, task in enumerate(test_case.tasks):
        seed = _instruction_seed(task)
        slots = _demonstrated_slots(task)
        decoded = decode_plan(demo_plan(slots, seed), seed)
        own = decoded["decoded"] == sorted(task.mission["occupied_slots"])
        siblings = [
            j for j, other in enumerate(test_case.tasks)
            if j != index and decoded["decoded"] == sorted(other.mission["occupied_slots"])
        ]
        tasks.append({
            "task": index,
            "indicated": decoded["decoded"],
            "own": own,
            "matches_siblings": siblings,
            "min_separation_px": decoded["min_separation_px"],
            "pass": own and not siblings and decoded["min_separation_px"] >= MIN_SEPARATION_PX,
        })
    return {"tasks": tasks, "pass": all(m["pass"] for m in tasks)}


__all__ = ["certify_test_case", "decode_plan", "demo_plan", "qc_task", "render_task", "room_spec"]

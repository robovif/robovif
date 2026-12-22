"""a3 (cursor) and a2h (human pointer) video instructions for box_modules.

What is shown: the task's target height profile, column by column from
left to right, in the instruction scene (the demo instance's own initial
profile and kit jitter).  For each column the demonstrator indicates the
"fill line" -- the height the column's stack must reach, on the column's
front face (the floor in front of the column for an empty column).  The
cursor dwells there and a translucent magenta panel from the floor up to the
fill line, topped by a bright bar, fades in and stays; the human touches the
same spot with a pointer stick.  No box moves.

The clip determines the task because the profile (one height per column)
is the task's target, siblings have distinct profiles, and every
indicated point is decoded back to its (column, height) from its pixel alone
among all column x height candidates (``certify_test_case``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vifbench.core.test_case import TestCase, Task
from vifbench.core.scene import Scene
from vifbench.envs import furniture_demo as fd

from . import render
from .common import MAX_LAYERS, grid_of_heights, heights_of, render_transform

APPROACH = (0.0, -0.91, 0.41)  # from the room side, from above
FRONT_GAP = 0.012  # indicated point: this far in front of the column's front face
FLOOR_Z = 0.016  # fill line of an empty column: just above the rug
CURSOR_REST = (0.55, 0.15, 0.55)
MIN_SEPARATION_PX = 20.0


def _geom(video_instruction: Scene) -> Any:
    return render.geom_for(render_transform(video_instruction.table))


def fill_point(col: int, height: int, cols: int, geom: Any) -> np.ndarray:
    base = render._cell_world(col, 0, cols, geom)
    z = (geom.bz0 - geom.half_z) + height * geom.layer_dz if height > 0 else FLOOR_Z
    return np.array([base[0], geom.row_y - geom.half_xy - FRONT_GAP, z])


def _ghost_names(col: int, height: int) -> tuple[str, ...]:
    return (f"ghost_c{col}_bar",) if height == 0 else (f"ghost_c{col}_panel", f"ghost_c{col}_bar")


def demo_plan(target_heights: tuple[int, ...], video_instruction: Scene) -> fd.DemoPlan:
    geom = _geom(video_instruction)
    cols = len(target_heights)
    events = [
        fd.Indication(
            point=tuple(float(v) for v in fill_point(col, h, cols, geom)),
            approach=APPROACH,
            label=f"c{col}:h{h}",
            ghost=_ghost_names(col, h),
        )
        for col, h in enumerate(target_heights)
    ]
    return fd.DemoPlan(events, CURSOR_REST, {"heights": list(target_heights)})


def _pedestal(element: Any) -> bool:
    return element.get("type") == "cylinder" and str(element.get("size", "")).startswith("0.16 ")


def room_spec(video_instruction: Scene, initial: tuple[int, ...], target_heights: tuple[int, ...]) -> tuple[fd.RoomSpec, list[str], dict[str, tuple]]:
    geom = _geom(video_instruction)
    grid = grid_of_heights(tuple(initial))
    cols = grid.cols
    xml = fd.strip_bodies(render._build_scene(grid.box_count, geom), ["panda_root"], geom_filter=_pedestal)
    ghosts, names, rgba = [], [], {}
    y_front = geom.row_y - geom.half_xy
    for col, h in enumerate(target_heights):
        x = render._cell_world(col, 0, cols, geom)[0]
        top = fill_point(col, h, cols, geom)[2]
        if h > 0:
            bottom = geom.bz0 - geom.half_z
            name = f"ghost_c{col}_panel"
            ghosts.append(fd.ghost_geom(name, "box", size=(geom.half_xy * 0.97, 0.002, (top - bottom) / 2),
                                        pos=(x, y_front - 0.004, (top + bottom) / 2)))
            names.append(name)
            rgba[name] = fd.GHOST_RGBA[:3] + (0.30,)
        name = f"ghost_c{col}_bar"
        ghosts.append(fd.ghost_geom(name, "box", size=(geom.half_xy * 1.04, 0.006, 0.006),
                                    pos=(x, y_front - 0.008, top)))
        names.append(name)
        rgba[name] = fd.GHOST_RGBA[:3] + (0.90,)
    xml = fd.add_fragments(xml, worldbody="".join(ghosts))
    mocap = {
        name: (render._cell_world(col, layer, cols, geom), (1.0, 0.0, 0.0, 0.0))
        for name, (col, layer) in render._initial_layout(tuple(initial)).items()
    }
    half_row = cols * geom.pitch / 2 + 0.05
    row_lo = (geom.tx - half_row, geom.row_y - geom.half_xy - 0.03, 0.0)
    row_hi = (geom.tx + half_row, geom.row_y + geom.half_xy + 0.03, MAX_LAYERS * geom.layer_dz + 0.10)
    room = fd.RoomSpec(
        xml=xml,
        width=render.FRAME_W,
        height=render.FRAME_H,
        fps=float(render.FPS),
        mocap=mocap,
        collision_bodies=("box",),
        collision_geoms=("floor",),
        ghost_rgba=rgba,
        keep_out_y=0.90,
        keep_out_boxes=((row_lo, row_hi),),
    )
    return room, names, {"cols": cols}


def _video_instruction(task: Task) -> Scene:
    return Scene.from_dict(task.instruction_spec["instruction_scenes"][0])


def _target_heights(task: Task) -> tuple[int, ...]:
    cols = len(task.mission["video_instruction_initial_heights"])
    return tuple(heights_of(task.mission["occupied_cells"], cols))


def _setup(task: Task) -> tuple[fd.RoomSpec, fd.DemoPlan, list[str]]:
    video_instruction = _video_instruction(task)
    initial = tuple(int(h) for h in task.mission["video_instruction_initial_heights"])
    target = _target_heights(task)
    room, ghosts, _ = room_spec(video_instruction, initial, target)
    return room, demo_plan(target, video_instruction), ghosts


def render_task(task: Task, *, goal_image_only: bool = False) -> tuple[np.ndarray, fd.ClipTrace]:
    room, plan, ghosts = _setup(task)
    return fd.render_clip(room, plan, fd.demonstrator_of(task.cell.a), ghost_names=ghosts,
                          goal_image_only=goal_image_only)


def qc_task(task: Task, *, check_determinism: bool = False, keep_frames: int = 0) -> dict[str, Any]:
    room, plan, ghosts = _setup(task)
    return fd.qc_clip(room, plan, fd.demonstrator_of(task.cell.a), ghost_names=ghosts,
                      check_determinism=check_determinism, keep_frames=keep_frames)


def camera() -> fd.Camera:
    return fd.Camera.look_at(render.CAMERA[0], render.CAMERA[1], render.CAMERA[2], render.FRAME_W, render.FRAME_H)


def decode_plan(plan: fd.DemoPlan, video_instruction: Scene, cols: int) -> dict[str, Any]:
    """(column, height) read back from each indicated point's pixel: the
    nearest of all cols x (MAX_LAYERS + 1) fill-line candidates."""

    cam = camera()
    geom = _geom(video_instruction)
    candidates = {
        (col, h): cam.pixel(fill_point(col, h, cols, geom)) for col in range(cols) for h in range(MAX_LAYERS + 1)
    }
    heights: dict[int, int] = {}
    margins = []
    for event in plan.events:
        pixel = cam.pixel(event.point)
        ranked = sorted((float(np.linalg.norm(pixel - c)), key) for key, c in candidates.items())
        (col, h) = ranked[0][1]
        heights[col] = h
        margins.append(ranked[1][0] - ranked[0][0])
    decoded = tuple(heights.get(col, -1) for col in range(cols))
    return {"decoded": list(decoded), "min_separation_px": round(float(min(margins)), 2)}


def certify_test_case(test_case: TestCase) -> dict[str, Any]:
    tasks = []
    for index, task in enumerate(test_case.tasks):
        video_instruction = _video_instruction(task)
        target = _target_heights(task)
        decoded = decode_plan(demo_plan(target, video_instruction), video_instruction, len(target))
        own = tuple(decoded["decoded"]) == target
        siblings = [
            j for j, other in enumerate(test_case.tasks)
            if j != index and tuple(decoded["decoded"]) == _target_heights(other)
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


__all__ = ["certify_test_case", "decode_plan", "demo_plan", "fill_point", "qc_task", "render_task", "room_spec"]

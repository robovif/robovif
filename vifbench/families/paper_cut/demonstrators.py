"""a3 (cursor) and a2h (human pointer) video instructions for paper_cut.

What is shown: for every cutout, in the video instruction kit's order, WHICH
cutout and WHERE it goes.  The demonstrator first indicates the cutout on the
tray (the cursor hovers over it while a magenta copy of its motif flashes on
it; the human taps it with the pointer), then the target spot on the window
pane (the cursor dwells there and a translucent magenta ghost of the same
motif, upright, fades in and stays; the human touches the glass there).
Nothing is picked or stuck: the kit stays on the tray.

The clip determines the task because every cutout's indicated pane
position, read back from its pixel by intersecting the camera ray with the
pane plane, lies within the judge's 20 mm tolerance of that cutout's target,
and every sibling arrangement has at least one cutout farther than that (they
differ by >= 55 mm per cutout by construction).  Which cutout a pane spot
belongs to is read from the tray dwell just before it (nearest kit cell in the
image) and, for a3, from the ghost's motif shape (``certify_test_case``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vifbench.core.test_case import TestCase, Task
from vifbench.core.scene import Scene
from vifbench.envs import furniture_demo as fd
from vifbench.envs.human_hand import matrix_to_quat

from . import render
from .common import kit_order_of, kit_transform
from .evaluator import JUDGE_V2_TOL_M

TRAY_APPROACH = (0.0, -0.33, 0.94)  # from above, a little from the room side
PANE_APPROACH = (0.0, -0.99, 0.15)  # from the room, a little from above
CURSOR_REST = (0.62, 0.55, 1.05)
MIN_TRAY_SEPARATION_PX = 20.0
GHOST_LIFT = 0.003  # tray flash: above the cutout; pane ghost: in front of the glass


def _tray_pose(kit_order: list[str], name: str, scale: float, translate: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    cell = kit_order.index(name)
    top = len(kit_order) - 1
    pos = render.tray_world(cell, layer=top - cell, scale=scale, translate=translate)
    return pos, render._rz(render.TRAY_YAW[cell])


def _tray_point(kit_order: list[str], name: str, scale: float, translate: tuple[float, float]) -> np.ndarray:
    pos, _ = _tray_pose(kit_order, name, scale, translate)
    return pos + np.array([0.0, 0.0, render.CUT_T * scale])


def _pane_point(xy: Any) -> np.ndarray:
    return np.array([render.PANE_C[0] + float(xy[0]), render.PANE_FRONT_Y, render.PANE_C[2] + float(xy[1])])


def demo_plan(placements: dict[str, Any], video_instruction: Scene) -> fd.DemoPlan:
    kit_order = kit_order_of(video_instruction)
    scale, translate = kit_transform(video_instruction.table)
    events = []
    for name in kit_order:
        events.append(fd.Indication(
            point=tuple(float(v) for v in _tray_point(kit_order, name, scale, translate)),
            approach=TRAY_APPROACH, label=f"{name}@tray", role="source", flash=(f"flash_{name}",)))
        events.append(fd.Indication(
            point=tuple(float(v) for v in _pane_point(placements[name])),
            approach=PANE_APPROACH, label=f"{name}@pane", role="target", ghost=(f"ghost_{name}",)))
    return fd.DemoPlan(events, CURSOR_REST, {"kit_order": list(kit_order)})


def room_spec(video_instruction: Scene, placements: dict[str, Any]) -> tuple[fd.RoomSpec, list[str]]:
    kit_order = kit_order_of(video_instruction)
    scale, translate = kit_transform(video_instruction.table)
    xml = fd.strip_bodies(render.build_scene_xml(scale, translate), ["panda_root"])
    ghosts, names = [], []
    upright = matrix_to_quat(render.R_UPRIGHT)
    for name in kit_order:
        pos, rot = _tray_pose(kit_order, name, scale, translate)
        ghosts.append(fd.ghost_geom(f"flash_{name}", "mesh", mesh=f"{name}_mesh",
                                    pos=pos + np.array([0.0, 0.0, GHOST_LIFT]), quat=matrix_to_quat(rot)))
        names.append(f"flash_{name}")
        pane = _pane_point(placements[name])
        ghosts.append(fd.ghost_geom(f"ghost_{name}", "mesh", mesh=f"{name}_mesh",
                                    pos=(pane[0], render.CUT_STICK_Y - GHOST_LIFT, pane[2]), quat=upright))
        names.append(f"ghost_{name}")
    xml = fd.add_fragments(xml, worldbody="".join(ghosts))
    top = len(kit_order) - 1
    mocap = {}
    for cell, name in enumerate(kit_order):
        pos = render.tray_world(cell, layer=top - cell, scale=scale, translate=translate)
        mocap[name] = (pos, matrix_to_quat(render._rz(render.TRAY_YAW[cell])))
    for name in render.MOTIF_IDS:
        if name not in kit_order:
            mocap[name] = (np.array([0.0, 0.0, -1.0]), (1.0, 0.0, 0.0, 0.0))
    desk_lo = (render.DESK_C[0] - render.DESK_HALF[0] - 0.05, render.DESK_C[1] - render.DESK_HALF[1] - 0.05, 0.0)
    desk_hi = (render.DESK_C[0] + render.DESK_HALF[0] + 0.05, render.DESK_C[1] + render.DESK_HALF[1] + 0.05,
               render.DESK_TOP + 0.08)
    room = fd.RoomSpec(
        xml=xml,
        width=render.FRAME_W,
        height=render.FRAME_H,
        fps=float(render.FPS),
        mocap=mocap,
        collision_bodies=tuple(render.MOTIF_IDS),
        collision_geoms=("floor", "desk_top", "tray", "glass", "frame_top", "frame_bottom", "frame_left",
                         "frame_right", "sill"),
        keep_out_y=render.PANE_C[1] - 0.12,
        keep_out_boxes=((desk_lo, desk_hi),),
        ghost_rgba={name: fd.GHOST_RGBA[:3] + (0.65,) for name in names},
        # the far pane corner is ~1.45 m from the nearest standing position
        # outside the frame: a 1 m pointer (0.8 m elsewhere)
        stick_length=1.00,
    )
    return room, names


def _video_instruction(task: Task) -> Scene:
    return Scene.from_dict(task.instruction_spec["instruction_scenes"][0])


def _demonstrated(task: Task) -> dict[str, Any]:
    return {k: tuple(v) for k, v in task.instruction_spec["demonstrated_placements"].items()}


def _setup(task: Task) -> tuple[fd.RoomSpec, fd.DemoPlan, list[str]]:
    video_instruction = _video_instruction(task)
    placements = _demonstrated(task)
    room, ghosts = room_spec(video_instruction, placements)
    return room, demo_plan(placements, video_instruction), ghosts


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


def decode_plan(plan: fd.DemoPlan, video_instruction: Scene) -> dict[str, Any]:
    """Placements read back from pixels: each tray dwell -> nearest kit cell
    (-> its cutout in the video instruction kit); the following pane dwell ->
    camera ray x pane plane."""

    cam = camera()
    kit_order = kit_order_of(video_instruction)
    scale, translate = kit_transform(video_instruction.table)
    cells = {name: cam.pixel(_tray_point(kit_order, name, scale, translate)) for name in kit_order}
    decoded: dict[str, list[float]] = {}
    margins = []
    current = None
    for event in plan.events:
        pixel = cam.pixel(event.point)
        if event.role == "source":
            ranked = sorted((float(np.linalg.norm(pixel - c)), name) for name, c in cells.items())
            current = ranked[0][1]
            if len(ranked) > 1:
                margins.append(ranked[1][0] - ranked[0][0])
        else:
            hit = cam.ray_plane(pixel, (0.0, render.PANE_FRONT_Y, 0.0), (0.0, 1.0, 0.0))
            decoded[str(current)] = [float(hit[0] - render.PANE_C[0]), float(hit[2] - render.PANE_C[2])]
    return {"decoded": decoded, "min_tray_separation_px": round(float(min(margins)), 2) if margins else None}


def _within(decoded: dict[str, list[float]], placements: dict[str, Any]) -> tuple[bool, float]:
    if set(decoded) != set(placements):
        return False, float("inf")
    errors = [float(np.hypot(decoded[k][0] - placements[k][0], decoded[k][1] - placements[k][1])) for k in placements]
    return max(errors) <= JUDGE_V2_TOL_M, max(errors)


def certify_test_case(test_case: TestCase) -> dict[str, Any]:
    tasks = []
    for index, task in enumerate(test_case.tasks):
        video_instruction = _video_instruction(task)
        placements = _demonstrated(task)
        decoded = decode_plan(demo_plan(placements, video_instruction), video_instruction)
        own, own_error = _within(decoded["decoded"], task.mission["placements"])
        siblings = [
            j for j, other in enumerate(test_case.tasks)
            if j != index and _within(decoded["decoded"], other.mission["placements"])[0]
        ]
        separation = decoded["min_tray_separation_px"]
        tasks.append({
            "task": index,
            "own": own,
            "own_max_error_m": round(own_error, 5),
            "matches_siblings": siblings,
            "min_tray_separation_px": separation,
            "pass": own and not siblings and (separation is None or separation >= MIN_TRAY_SEPARATION_PX),
        })
    return {"tasks": tasks, "pass": all(m["pass"] for m in tasks)}


__all__ = ["certify_test_case", "decode_plan", "demo_plan", "qc_task", "render_task", "room_spec"]

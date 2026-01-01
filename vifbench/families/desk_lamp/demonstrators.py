"""a3 (cursor + ghost head) video instructions for desk_lamp.

What is shown (a3): the video instruction lamp stays at rest.  The cursor moves
to where the head must end up and dwells in front of the shade's mouth, on
the beam axis; a translucent magenta ghost of the head (neck and shade, at
the task's recorded goal pose), a thin ghost beam line out of the shade
mouth, and a thin vertical "height pole" from the head down to the desk with
a foot disc fade in and stay.  The ghost head is the lamp's own head
geometry, so its position and the direction its mouth faces read like the
real head's.

The clip determines the task because the ghost head is exactly the pose the
task's goal was recorded from (it satisfies the task's head goal and, by
the bank's admission rule, no sibling's), and its key points (head pivot,
shade mouth, beam tip) are at least ``MIN_SEPARATION_PX`` away in the image
from those of every sibling's ghost (``certify_test_case``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from vifbench.core.test_case import TestCase, Task
from vifbench.core.scene import Scene
from vifbench.envs import furniture_demo as fd
from vifbench.envs.human_hand import matrix_to_quat
from vifbench.envs.tabletop import Trajectory

from . import render
from .common import base_rotation, base_transform_of, scene_profile, sim_from_world, world_from_sim
from .evaluator import DeskLampEvaluator

CAMERA = ((0.72, -0.80, 1.10), (0.00, 0.09, 0.94), 44.0)  # render._cam_xml
CURSOR_REST = (0.22, 0.28, 0.85)
NECK_RADIUS = 0.0095
MOUTH_Z = 0.046 * render._MESH_SCALE  # shade mouth along the head axis, past head_off
BEAM_LENGTH = 0.16
MIN_SEPARATION_PX = 15.0


def head_frame(goal_deg: Any) -> tuple[np.ndarray, np.ndarray]:
    """(head pivot, head frame) of a joint vector in degrees, in the
    renderer's coordinates (the lamp never moves there; a base_v1 scene
    moves the room instead)."""

    frames = render.fk(np.radians(np.asarray(goal_deg, dtype=float)))
    p3, f3 = frames["lp_head"]
    return np.asarray(p3, dtype=float), np.asarray(f3, dtype=float)


def shown_pose(task: Task) -> tuple[list[float], dict[str, float] | None]:
    """(joint angles, base transform) of the head pose the video instruction
    shows: the task's recorded goal pose on the unmoved lamp, or -- under
    the base_v1 transform -- the video instruction lamp's own pose on its moved
    base that realizes the goal in the room."""

    transform = task.mission.get("demo_transform")
    if transform is None:
        return [float(v) for v in task.mission["goal_deg"]], None
    return [float(v) for v in transform["achieved_deg"]], dict(transform["base_transform"])


def key_points(goal_deg: Any) -> np.ndarray:
    p3, f3 = head_frame(goal_deg)
    axis = f3[:, 2]
    mouth = p3 + (render.SPEC["head_off"] + MOUTH_Z) * axis
    return np.vstack([p3, mouth, mouth + BEAM_LENGTH * axis])


def demo_plan(goal_deg: Any) -> fd.DemoPlan:
    p3, f3 = head_frame(goal_deg)
    axis = f3[:, 2]
    mouth = p3 + (render.SPEC["head_off"] + MOUTH_Z) * axis
    # the cursor waits half-way along the ghost beam ("the light goes this
    # way"); the indication itself is the ghost head, so the event's
    # visibility gate watches the ghost shade (at the mouth the cursor hid
    # behind it whenever the beam pointed away from the camera)
    event = fd.Indication(
        point=tuple(float(v) for v in mouth + 0.5 * BEAM_LENGTH * axis),
        approach=tuple(float(v) for v in axis),
        label="head",
        ghost=("ghost_shade", "ghost_neck", "ghost_beam", "ghost_pole", "ghost_foot"),
        watch=("ghost_shade",),
    )
    return fd.DemoPlan([event], CURSOR_REST, {"goal_deg": [float(v) for v in goal_deg]})


def room_spec(video_instruction: Scene, goal_deg: Any) -> tuple[fd.RoomSpec, list[str]]:
    lamp = video_instruction.table["lamp"]
    profile = scene_profile(video_instruction)
    base = base_transform_of(video_instruction)
    xml = fd.strip_bodies(render.scene_xml(int(lamp["scheme"]), profile, base_transform=base), ["pusher"])
    p3, f3 = head_frame(goal_deg)
    axis = f3[:, 2]
    off = render.SPEC["head_off"]
    quat = matrix_to_quat(f3)
    shade = p3 + off * axis
    neck_end = p3 + (off - 0.028) * axis
    mouth = p3 + (off + MOUTH_Z) * axis
    beam_end = mouth + BEAM_LENGTH * axis
    # the height pole is vertical in the room and ends on the desk top
    head_world = world_from_sim(p3, base)
    # 3 mm above the desk top: at 1 mm the desk won the depth test
    foot = sim_from_world(np.array([head_world[0], head_world[1], render.DESK_TOP + 0.003]), base)
    foot_quat = matrix_to_quat(base_rotation(base).T)
    ghosts = [
        fd.ghost_geom("ghost_shade", "mesh", mesh="shade_mesh", pos=shade, quat=quat),
        fd.ghost_geom("ghost_neck", "capsule", size=(NECK_RADIUS,), fromto=(*p3, *neck_end)),
        fd.ghost_geom("ghost_beam", "capsule", size=(0.004,), fromto=(*mouth, *beam_end)),
        fd.ghost_geom("ghost_pole", "capsule", size=(0.0025,), fromto=(*p3, *foot)),
        fd.ghost_geom("ghost_foot", "cylinder", size=(0.018, 0.001), pos=foot, quat=foot_quat),
    ]
    names = ["ghost_shade", "ghost_neck", "ghost_beam", "ghost_pole", "ghost_foot"]
    rgba = {
        "ghost_shade": fd.GHOST_RGBA[:3] + (0.50,),
        "ghost_neck": fd.GHOST_RGBA[:3] + (0.50,),
        "ghost_beam": fd.GHOST_RGBA[:3] + (0.70,),
        "ghost_pole": fd.GHOST_RGBA[:3] + (0.55,),
        "ghost_foot": fd.GHOST_RGBA[:3] + (0.70,),
    }
    xml = fd.add_fragments(xml, worldbody="".join(ghosts))
    qpos = {f"lj{k}": math.radians(float(v)) for k, v in enumerate(video_instruction.table["lamp"]["init_deg"])}
    room = fd.RoomSpec(
        xml=xml,
        width=render.FRAME_W,
        height=render.FRAME_H,
        fps=float(render.FPS),
        qpos=qpos,
        ghost_rgba=rgba,
        collision_bodies=("lamp_root", "lp_"),
        keep_out_y=0.75,
        to_world=(None if base is None else (lambda points, _b=base: world_from_sim(points, _b))),
    )
    return room, names


def _video_instruction(task: Task) -> Scene:
    return Scene.from_dict(task.instruction_spec["instruction_scenes"][0])


def _setup(task: Task) -> tuple[fd.RoomSpec, fd.DemoPlan, list[str]]:
    demonstrator = fd.demonstrator_of(task.cell.a)
    if demonstrator != "a3":
        raise fd.DemonstratorUnsupported("desk_lamp a2h is rendered by demonstrators_hand")
    pose, base = shown_pose(task)
    room, ghosts = room_spec(_video_instruction(task), pose)
    plan = demo_plan(pose)
    plan.cursor_rest = tuple(float(v) for v in sim_from_world(np.asarray(CURSOR_REST), base))
    return room, plan, ghosts


def render_task(task: Task, *, goal_image_only: bool = False) -> tuple[np.ndarray, fd.ClipTrace]:
    if fd.demonstrator_of(task.cell.a) == "a2h":
        from . import demonstrators_hand

        return demonstrators_hand.render_task(task, goal_image_only=goal_image_only)
    room, plan, ghosts = _setup(task)
    return fd.render_clip(room, plan, "a3", ghost_names=ghosts, goal_image_only=goal_image_only)


def qc_task(task: Task, *, check_determinism: bool = False, keep_frames: int = 0) -> dict[str, Any]:
    if fd.demonstrator_of(task.cell.a) == "a2h":
        from . import demonstrators_hand

        return demonstrators_hand.qc_task(task, check_determinism=check_determinism, keep_frames=keep_frames)
    room, plan, ghosts = _setup(task)
    return fd.qc_clip(room, plan, "a3", ghost_names=ghosts, check_determinism=check_determinism, keep_frames=keep_frames)


def camera(base: dict[str, float] | None = None) -> fd.Camera:
    """The room camera, in the renderer's coordinates (a base_v1 scene moves
    it with the room)."""

    pos, lookat, fovy = CAMERA
    cam = fd.Camera.look_at(pos, lookat, fovy, render.FRAME_W, render.FRAME_H)
    if not base:
        return cam
    rot_t = base_rotation(base).T
    return fd.Camera(sim_from_world(cam.position, base), rot_t @ cam.x_axis, rot_t @ cam.y_axis,
                     rot_t @ cam.z_axis, cam.focal, cam.width, cam.height)


def certify_test_case(test_case: TestCase) -> dict[str, Any]:
    """Every task's demonstrated head pose (its recorded goal pose, shown
    as the ghost head for a3 and as the posed lamp for a2h) satisfies its
    own head goal and no sibling's, and its image key points are at least
    MIN_SEPARATION_PX from every sibling's."""

    evaluator = DeskLampEvaluator()
    tasks = []
    for index, task in enumerate(test_case.tasks):
        pose, base = shown_pose(task)
        cam = camera(base)
        state = {"family": "desk_lamp", "joints_deg": pose, "scheme": int(task.mission["schemes"]["demo"])}
        if base:
            state["base_transform"] = base
        own = bool(evaluator.score(Trajectory(), state, task).success)
        siblings = [
            j for j, other in enumerate(test_case.tasks)
            if j != index and evaluator.score(Trajectory(), state, other).success
        ]
        mine = cam.project(key_points(pose))[0]
        separation = min(
            float(np.max(np.linalg.norm(mine - cam.project(key_points(shown_pose(other)[0]))[0], axis=1)))
            for j, other in enumerate(test_case.tasks) if j != index
        )
        tasks.append({
            "task": index,
            "own": own,
            "matches_siblings": siblings,
            "min_sibling_separation_px": round(separation, 2),
            "pass": own and not siblings and separation >= MIN_SEPARATION_PX,
        })
    return {"tasks": tasks, "pass": all(m["pass"] for m in tasks)}


__all__ = ["CAMERA", "certify_test_case", "demo_plan", "head_frame", "key_points", "qc_task", "render_task", "room_spec"]

"""a2h video instructions for desk_lamp: a human hand poses the lamp.

Indicating a 3-D head pose by pointing is awkward for a person; what a person
does is take the lamp by the neck and set it.  So the a2h lamp demonstrator
PERFORMS the family (as the a1 pointer ball does), on the video instruction lamp:
the hand reaches in from outside the frame, pinches the lamp's neck between
thumb and index finger (the "pick up a pencil" pinch of the a2h asset), moves
the head along a straight joint-space path from the rest pose to the
task's recorded goal pose, holds it there, lets go and withdraws.  The
final frames show the posed lamp alone.

The lamp is posed kinematically (joint angles set per frame, no contact
physics): the clip ends exactly on ``goal_deg``, the pose the task's goal
was recorded from, so it satisfies the task's head goal and no sibling's
(``demonstrators.certify_test_case``).  Gates: the head is visible at the hold
and in the final frame, the shoulder cut never enters the frame, and the
skin stays out of the lamp (except the neck it holds) and the desk.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from vifbench.core.test_case import Task
from vifbench.core.scene import Scene
from vifbench.envs import furniture_demo as fd
from vifbench.envs.human_hand import FINGERS, load_arm_model, pinch_local

from . import render
from .common import base_transform_of, scene_profile, world_from_sim
from .demonstrators import CAMERA, head_frame, shown_pose

GRASP_ALONG = 0.025  # pinch point along the neck from the head pivot
NECK_RADIUS = 0.0095
PAD_STANDOFF = 0.0008
OPEN_EXTRA = 0.012  # pad separation added while approaching / after release
HOME_DIST = 0.35  # the hand starts and ends this far from the neck, toward the shoulder
APPROACH_S = 1.0
CLOSE_S = 0.3
OPEN_S = 0.3
RETRACT_S = 0.9
MOVE_DEG_PER_S = 40.0
MIN_MOVE_S = 2.0
HELD = ("lp_neck", "lp_head_pivot")
HOLD_MIN_VISIBLE = 0.30  # shade visible while the hand holds the neck
VISUAL_ONLY = ("lp_shade", "lp_bulb")


def _pad_vertices(arm: Any) -> tuple[int, int]:
    """Palmar pad vertex of the thumb and index distal phalanges (the a2h
    pinch convention, envs/human_demo.py on branch c2-mini-20260928)."""

    out = []
    for bone in (FINGERS["thumb"][2], FINGERS["index"][2]):
        i = arm.index[bone]
        ids = arm.bone_vertices[bone]
        rel = arm.vertices[ids] - arm.heads[i]
        score = rel @ arm.rest[i][:, 2] + 0.5 * (rel @ arm.rest[i][:, 1])
        out.append(int(ids[int(np.argmax(score))]))
    return out[0], out[1]


def pinch_geometry(aperture: float) -> tuple[float, np.ndarray, np.ndarray]:
    """(closure, pad midpoint, pad axis) in hand-frame coordinates for a pad
    separation, by bisection on the pinch keyframes."""

    arm = load_arm_model()
    thumb, index = _pad_vertices(arm)
    identity = arm.wrist_rotation(np.eye(3))

    def pads(closure: float) -> np.ndarray:
        pose = arm.hand_pose(identity, np.zeros(3), pinch_local(closure))
        return arm.skin(pose, np.array([thumb, index]))

    def separation(closure: float) -> float:
        p = pads(closure)
        return float(np.linalg.norm(p[1] - p[0]))

    lo, hi = 0.0, 1.0
    if separation(lo) <= aperture:
        closure = lo
    elif separation(hi) >= aperture:
        closure = hi
    else:
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if separation(mid) > aperture:
                lo = mid
            else:
                hi = mid
        closure = 0.5 * (lo + hi)
    p = pads(closure)
    return closure, 0.5 * (p[0] + p[1]), fd._unit(p[1] - p[0])


def _rod_axis(pad_axis: np.ndarray) -> np.ndarray:
    """Held-rod direction in the hand frame: across the hand (radial), square
    to the pinch line -- a pencil picked up from a table."""

    radial = np.array([0.0, 1.0, 0.0])
    return fd._unit(radial - (radial @ pad_axis) * pad_axis)


def _name_geoms(xml: str) -> str:
    """Name the desk geoms and the head pivot so the gates can address them
    (names do not change the render)."""

    root = ET.fromstring(xml)
    legs = 0
    for geom in root.find("worldbody").findall("geom"):
        if geom.get("name"):
            continue
        size = str(geom.get("size", ""))
        if geom.get("type") == "box" and size.startswith("0.30 0.24"):
            geom.set("name", "desk_top")
        elif geom.get("type") == "cylinder" and size.startswith("0.022 "):
            geom.set("name", f"desk_leg_{legs}")
            legs += 1
    for body in root.iter("body"):
        if body.get("name") == "lp_head":
            first = body.find("geom")
            if first is not None and first.get("name") is None:
                first.set("name", "lp_head_pivot")
    return ET.tostring(root, encoding="unicode")


def room_spec(video_instruction: Scene) -> fd.RoomSpec:
    lamp = video_instruction.table["lamp"]
    profile = scene_profile(video_instruction)
    base = base_transform_of(video_instruction)
    xml = _name_geoms(fd.strip_bodies(render.scene_xml(int(lamp["scheme"]), profile, base_transform=base),
                                      ["pusher"]))
    qpos = {f"lj{k}": math.radians(float(v)) for k, v in enumerate(lamp["init_deg"])}
    return fd.RoomSpec(
        xml=xml,
        width=render.FRAME_W,
        height=render.FRAME_H,
        fps=float(render.FPS),
        qpos=qpos,
        collision_bodies=("lamp_root", "lp_"),
        collision_geoms=("floor", "desk_top", "desk_leg_0", "desk_leg_1", "desk_leg_2", "desk_leg_3"),
        keep_out_y=0.78,
        to_world=(None if base is None else (lambda points, _b=base: world_from_sim(points, _b))),
    )


class _Grasp:
    def __init__(self, session: fd.Session) -> None:
        aperture = 2 * NECK_RADIUS + 2 * PAD_STANDOFF
        self.closure, self.mid, pad_axis = pinch_geometry(aperture)
        self.open_closure, _, _ = pinch_geometry(aperture + OPEN_EXTRA)
        self.rod = _rod_axis(pad_axis)
        room = session.room
        self.solver = fd.PointerSolver(
            session.arm, session.camera, room.keep_out_y, room.keep_out_boxes,
            stick_length=0.0, grip_point=self.mid, axis_hand=self.rod, local=pinch_local(self.closure))

    def place(self, point: np.ndarray, axis: np.ndarray, sign: float, roll: float, sdir: np.ndarray,
              reach: float, closure: float) -> fd.HumanFrame:
        frame = self.solver.frame_for(sign * axis, roll)
        return self.solver.place(fd.HandPose(point, frame, sdir, reach), local=pinch_local(closure))


def _grip(goal_deg: Any) -> tuple[np.ndarray, np.ndarray]:
    p3, f3 = head_frame(goal_deg)
    axis = f3[:, 2]
    return p3 + GRASP_ALONG * axis, axis


def _shoulder_dirs() -> list[np.ndarray]:
    out = []
    for el in (10.0, 30.0, 50.0, 70.0):
        for k in range(12):
            az = 2 * math.pi * k / 12
            out.append(np.array([math.cos(math.radians(el)) * math.cos(az),
                                 math.cos(math.radians(el)) * math.sin(az), math.sin(math.radians(el))]))
    return out


MAX_SWING_DEG = 100.0  # wrist bend allowed on any frame of the clip
OPTIONS = 40  # collision-free hold candidates tried per lamp pose
REST_OPTIONS = 15  # rest grasps tried per goal grasp


def _options(session: fd.Session, grasp: _Grasp, q_deg: Any, prefer: dict[str, Any] | None):
    """Collision-free (sign, roll, shoulder direction, reach) choices for
    holding the neck with the lamp at ``q_deg``, cheapest first (a
    generator: the caller stops at the first that works for the whole
    clip)."""

    point, axis = _grip(q_deg)
    options = []
    # the hand keeps its side of the neck through the move: the rest grasp
    # uses the goal grasp's sign
    for sign in ((1.0, -1.0) if prefer is None else (prefer["sign"],)):
        for r in range(12):
            roll = -math.pi + 2 * math.pi * r / 12
            for sdir in _shoulder_dirs():
                for reach in (fd.REACH_COMFORT, fd.REACH_MAX):
                    placed = grasp.place(point, axis, sign, roll, sdir, reach, grasp.closure)
                    if placed.cut_in_frame or placed.swing_deg > fd.MAX_WRIST_SWING_DEG:
                        continue
                    shoulder = placed.shoulder if session.room.to_world is None else session.room.to_world(placed.shoulder)
                    if not (fd.SHOULDER_Z_RANGE[0] <= shoulder[2] <= fd.SHOULDER_Z_RANGE[1]):
                        continue
                    if session.room.keep_out_y is not None and shoulder[1] > session.room.keep_out_y:
                        continue
                    cost = placed.swing_deg + 25.0 * (reach > fd.REACH_COMFORT)
                    if prefer is not None:
                        cost += 10.0 * abs(math.atan2(math.sin(roll - prefer["roll"]), math.cos(roll - prefer["roll"])))
                        cost += 30.0 * float(np.linalg.norm(sdir - prefer["sdir"]))
                    options.append((cost, sign, roll, sdir, reach))
    options.sort(key=lambda o: o[0])
    found = 0
    for cost, sign, roll, sdir, reach in options[:120]:
        choice = {"sign": sign, "roll": roll, "sdir": sdir, "reach": reach, "cost": cost}
        if _sequence_ok(session, grasp, [(np.asarray(q_deg, float), point, choice, choice, 0.0, grasp.closure)]):
            found += 1
            yield choice
            if found >= OPTIONS:
                return


def _pose(grasp: _Grasp, q: np.ndarray, point: np.ndarray, a: dict[str, Any], b: dict[str, Any], t: float,
          closure: float) -> fd.HumanFrame:
    _, axis = _grip(q)
    roll = a["roll"] + t * math.atan2(math.sin(b["roll"] - a["roll"]), math.cos(b["roll"] - a["roll"]))
    sdir = fd._slerp_dir(a["sdir"], b["sdir"], t)
    reach = (1 - t) * a["reach"] + t * b["reach"]
    placed = grasp.place(point, axis, a["sign"], roll, sdir, reach, closure)
    if placed.cut_in_frame and reach < fd.REACH_MAX:
        placed = grasp.place(point, axis, a["sign"], roll, sdir, fd.REACH_MAX, closure)
    return placed


def _sequence_ok(session: fd.Session, grasp: _Grasp, steps: list[tuple]) -> bool:
    """Every (q, point, choice_a, choice_b, t, closure) step: shoulder cut
    off screen, wrist bend <= MAX_SWING_DEG, skin out of the lamp (except the
    neck it holds) and the desk."""

    for q, point, a, b, t, closure in steps:
        placed = _pose(grasp, q, point, a, b, t, closure)
        if placed.cut_in_frame or placed.swing_deg > MAX_SWING_DEG:
            return False
        for k, v in enumerate(q):
            session.set_joint(f"lj{k}", math.radians(float(v)))
        session.set_human(placed)
        session.forward()
        depth, _ = session.points_penetration(fd._skin_points(session, placed), exclude=HELD + VISUAL_ONLY)
        if depth > fd.MAX_PENETRATION:
            return False
    return True


def _home(grasp: _Grasp, choice: dict[str, Any], q: np.ndarray) -> np.ndarray:
    """Where the hand waits before the grasp / after the release: back from
    the neck toward the shoulder, square to the neck."""

    point, axis = _grip(q)
    placed = grasp.place(point, axis, choice["sign"], choice["roll"], choice["sdir"], choice["reach"], grasp.closure)
    away = placed.shoulder - point
    away = away - (away @ axis) * axis
    return point + HOME_DIST * fd._unit(away)


def _phases(grasp: _Grasp, q0: np.ndarray, q1: np.ndarray, at_rest: dict[str, Any], at_goal: dict[str, Any],
            counts: dict[str, int]) -> list[tuple[str, tuple]]:
    """(phase, step) for every frame of the clip."""

    home_start, home_end = _home(grasp, at_rest, q0), _home(grasp, at_goal, q1)
    rest_point, goal_point = _grip(q0)[0], _grip(q1)[0]
    out: list[tuple[str, tuple]] = []
    for _ in range(counts["head"]):
        out.append(("head", (q0, home_start, at_rest, at_rest, 0.0, grasp.open_closure)))
    for k in range(counts["approach"]):
        s = fd.min_jerk((k + 1) / counts["approach"])
        out.append(("approach", (q0, home_start + s * (rest_point - home_start), at_rest, at_rest, 0.0, grasp.open_closure)))
    for k in range(counts["close"]):
        s = (k + 1) / counts["close"]
        out.append(("close", (q0, rest_point, at_rest, at_rest, 0.0, (1 - s) * grasp.open_closure + s * grasp.closure)))
    for k in range(counts["move"]):
        s = fd.min_jerk((k + 1) / counts["move"])
        q = q0 + s * (q1 - q0)
        out.append(("move", (q, _grip(q)[0], at_rest, at_goal, s, grasp.closure)))
    for _ in range(counts["dwell"]):
        out.append(("dwell", (q1, goal_point, at_goal, at_goal, 0.0, grasp.closure)))
    for k in range(counts["open"]):
        s = (k + 1) / counts["open"]
        out.append(("open", (q1, goal_point, at_goal, at_goal, 0.0, (1 - s) * grasp.closure + s * grasp.open_closure)))
    for k in range(counts["retract"]):
        s = fd.min_jerk((k + 1) / counts["retract"])
        out.append(("retract", (q1, goal_point + s * (home_end - goal_point), at_goal, at_goal, 0.0, grasp.open_closure)))
    for _ in range(counts["tail"]):
        out.append(("tail", (q1, home_end, at_goal, at_goal, 0.0, grasp.open_closure)))
    return out


def _sample(steps: list[tuple[str, tuple]], phases: tuple[str, ...], every: int = 3) -> list[tuple]:
    chosen = [step for phase, step in steps if phase in phases]
    return chosen[::every] + chosen[-1:]


def trace_hand(session: fd.Session, video_instruction: Scene, goal_deg: Any) -> fd.ClipTrace:
    """Choose the goal grasp whose release and withdrawal are clean, then the
    rest grasp whose approach, close and move to the goal are clean (every
    third frame screened, then every frame of the chosen clip checked)."""

    grasp = _Grasp(session)
    q0 = np.asarray(video_instruction.table["lamp"]["init_deg"], dtype=float)
    q1 = np.asarray(goal_deg, dtype=float)
    fps = session.room.fps

    def n(seconds: float) -> int:
        return max(1, int(round(seconds * fps)))

    move_s = max(MIN_MOVE_S, float(np.max(np.abs(q1 - q0))) / MOVE_DEG_PER_S)
    counts = {"head": n(fd.HEAD_HOLD), "approach": n(APPROACH_S), "close": n(CLOSE_S), "move": n(move_s),
              "open": n(OPEN_S), "retract": n(RETRACT_S), "tail": n(fd.TAIL_HOLD)}
    gate = fd.gate_frames_for(1)
    counts["dwell"] = max(n(fd.MIN_DWELL), int(math.ceil((sum(counts.values()) + gate - 2) / (gate - 2))))
    chosen = None
    tried = 0
    for at_goal in _options(session, grasp, q1, None):
        end = _phases(grasp, q0, q1, at_goal, at_goal, counts)
        tried += 1
        if not _sequence_ok(session, grasp, _sample(end, ("open", "retract", "tail"))):
            continue
        for k, at_rest in enumerate(_options(session, grasp, q0, at_goal)):
            if k >= REST_OPTIONS:
                break
            steps = _phases(grasp, q0, q1, at_rest, at_goal, counts)
            tried += 1
            # every third frame first (cheap), then every frame of the clip
            if (_sequence_ok(session, grasp, _sample(steps, ("head", "approach", "close", "move")))
                    and _sequence_ok(session, grasp, [step for _, step in steps])):
                chosen = (at_rest, at_goal, steps)
                break
        if chosen is not None:
            break
    if chosen is None:
        raise fd.DemonstratorUnsupported(f"no clean grasp sequence for lamp pose {list(q1)} ({tried} pairs tried)")
    at_rest, at_goal, steps = chosen
    frames = [_pose(grasp, *step) for _, step in steps]
    joints = np.asarray([step[0] for _, step in steps])
    tips = np.asarray([step[1] for _, step in steps])
    first = next(i for i, (phase, _) in enumerate(steps) if phase == "dwell")
    last = max(i for i, (phase, _) in enumerate(steps) if phase == "dwell")
    timeline = fd.Timeline([], fps, {0: (first, last)}, len(frames), 0.0)
    qpos = {f"lj{k}": np.radians(joints[:, k]) for k in range(joints.shape[1])}
    log = [{"key": "goal", **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in at_goal.items()}},
           {"key": "rest", **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in at_rest.items()}},
           {"key": "pairs_tried", "value": tried}]
    return fd.ClipTrace("a2h", timeline, tips, [], np.zeros((len(frames), 0)), frames,
                        {"pose_choices": log, "closure": grasp.closure}, qpos, HELD + VISUAL_ONLY)


def demo_plan_hand(goal_deg: Any) -> fd.DemoPlan:
    point, axis = _grip(goal_deg)
    # at the hold the hand covers part of the shade by nature; the final
    # frame (hand gone, gate "final_frame") must show it at >= 50 %
    event = fd.Indication(point=tuple(float(v) for v in point), approach=tuple(float(v) for v in axis),
                          label="head", watch=("lp_shade",), min_visible=HOLD_MIN_VISIBLE)
    return fd.DemoPlan([event], tuple(float(v) for v in point), {"goal_deg": [float(v) for v in goal_deg]})


def _video_instruction(task: Task) -> Scene:
    return Scene.from_dict(task.instruction_spec["instruction_scenes"][0])


def render_task(task: Task, *, goal_image_only: bool = False) -> tuple[np.ndarray, fd.ClipTrace]:
    video_instruction = _video_instruction(task)
    session = fd.Session(room_spec(video_instruction), "a2h", stick=False)
    try:
        trace = trace_hand(session, video_instruction, shown_pose(task)[0])
        indices = [trace.timeline.frame_count - 1] if goal_image_only else range(trace.timeline.frame_count)
        out = []
        for f in indices:
            fd.apply_frame(session, trace, f)
            out.append(session.render())
        return np.asarray(out, dtype=np.uint8), trace
    finally:
        session.close()


def qc_task(task: Task, *, check_determinism: bool = False, keep_frames: int = 0) -> dict[str, Any]:
    video_instruction = _video_instruction(task)
    session = fd.Session(room_spec(video_instruction), "a2h", stick=False)
    try:
        pose = shown_pose(task)[0]
        trace = trace_hand(session, video_instruction, pose)
        again = (lambda: render_task(task)[0]) if check_determinism else None
        report = fd.qc_trace(session, demo_plan_hand(pose), trace, render_again=again,
                             keep_frames=keep_frames)
        final = {name: float(np.degrees(values[-1])) for name, values in trace.qpos.items()}
        goal = pose
        error = max(abs(final[f"lj{k}"] - goal[k]) for k in range(len(goal)))
        report["final_pose_error_deg"] = round(error, 6)
        report["gates"]["final_pose"] = error <= 1e-6
        report["pass"] = all(report["gates"].values())
        return report
    finally:
        session.close()


__all__ = ["CAMERA", "demo_plan_hand", "pinch_geometry", "qc_task", "render_task", "room_spec", "trace_hand"]

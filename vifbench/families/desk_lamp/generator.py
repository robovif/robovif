from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vifbench.core.axes import (
    Cell,
    a1_co,
    a2h_human,
    a3_disembodied,
    b1_transport,
    b2_induction,
    c1_text,
    c2_video,
    c3_redundant,
    c4a_additive,
    c4b_disambiguating,
    c4c_corrective,
    d7_relational_structure,
)
from vifbench.core.test_case import TestCase, Task
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene

from . import render, shape
from .common import PROFILE_BASE, scene_profile


SUPPORTED_C = (c1_text, c2_video, c3_redundant)
SUPPORTED_D = (d7_relational_structure,)
AXIS_SUPPORT = {
    # a3 (cursor + ghost head, indicates without pushing) and a2h (a human
    # hand that takes the lamp by the neck and poses it) are registered on
    # c2 only (WP5, demonstrators.py / demonstrators_hand.py)
    "a": ("a1", "a3", "a2h"),
    "b": ("b1",),
    "c": ("c1", "c2", "c3"),
    "d": ("d7",),
}
AXIS_EXCLUSIONS = {
    "a2": "only the pointer-ball demo renderer is built (v1 is a1-only); "
    "the cross-demonstrator demonstrator here is the human (a2h); "
    "the robot-arm demonstrator is the planned second step",
    "b2": "no induction rule defined over lamp poses yet",
    "c4a": "an additive split can leak the full target pose through one channel",
    "c4b": "no audited treatment makes the pose-adjustment video genuinely ambiguous",
    "c4c": "owner decision: no demo-void text-correction mode -- the family is "
    "about cross-instance video transfer, and a c4c cell reduces it to c1 "
    "with a distractor video",
}


# the demonstrators other than the a1 pointer ball (WP5): video cells only
DEMONSTRATOR_A = (a3_disembodied, a2h_human)


def cell_exclusion(cell: Cell | str, profile: str | None = None) -> str | None:
    """Why a cell whose A, B and C levels are each supported is still not
    generated (None when it is)."""

    del profile
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    if parsed.a in DEMONSTRATOR_A and parsed.c != c2_video:
        from vifbench.envs.furniture_demo import CELL_EXCLUSION_NON_C2

        return CELL_EXCLUSION_NON_C2
    return None


@dataclass
class DeskLampGenerator:
    cell: Cell
    mission_type: str = shape.MISSION_TYPE_HEAD
    seed: int | None = None
    profile: str = PROFILE_BASE

    def __post_init__(self) -> None:
        if self.mission_type not in shape.MISSION_TYPES:
            raise ValueError(f"unknown desk_lamp mission type: {self.mission_type!r}")
        if self.cell.d not in SUPPORTED_D:
            raise ValueError("desk_lamp supports only D7 pose structure")
        if self.cell.a not in (a1_co,) + DEMONSTRATOR_A:
            raise ValueError(
                f"desk_lamp excludes {self.cell.a}: "
                f"{AXIS_EXCLUSIONS.get(self.cell.format().split('.')[0], 'v1 is a1-only')}"
            )
        reason = cell_exclusion(self.cell)
        if reason is not None:
            raise ValueError(f"desk_lamp excludes {self.cell.format()}: {reason}")
        if self.cell.b == b2_induction:
            raise ValueError(f"desk_lamp excludes b2: {AXIS_EXCLUSIONS['b2']}")
        if self.cell.b != b1_transport:
            raise ValueError("desk_lamp v1 supports only b1 transport")
        if self.cell.c == c4a_additive:
            raise ValueError(f"desk_lamp excludes c4a: {AXIS_EXCLUSIONS['c4a']}")
        if self.cell.c == c4b_disambiguating:
            raise ValueError(f"desk_lamp excludes c4b: {AXIS_EXCLUSIONS['c4b']}")
        if self.cell.c == c4c_corrective:
            raise ValueError(f"desk_lamp excludes c4c: {AXIS_EXCLUSIONS['c4c']}")
        if self.cell.c not in SUPPORTED_C:
            raise ValueError("unsupported desk_lamp C factor")

    def sample_test_case(self, rng: np.random.Generator) -> TestCase:
        test_case = shape.sample_test_case(
            self.cell, rng, mission_type=self.mission_type, seed=self.seed,
            profile=self.profile,
        )
        if self.cell.a in DEMONSTRATOR_A:
            # the a3/a2h test case is the a1 test case with another A value; admitted
            # only if every task's clip indicates exactly its own target
            from . import demonstrators

            certificate = demonstrators.certify_test_case(test_case)
            if not certificate["pass"]:
                raise RuntimeError(f"desk_lamp {self.cell.format()} test_case failed determination: {certificate}")
        return test_case


def _test_case_mission_type(test_case: TestCase) -> str:
    return str(test_case.tasks[0].mission.get("mission_type"))


def verify_scripts_encode_mission(test_case: TestCase) -> None:
    if _test_case_mission_type(test_case) == shape.MISSION_TYPE_HEAD:
        shape.verify_head_scripts(test_case)
        return
    raise ValueError(f"unknown desk_lamp mission type: {_test_case_mission_type(test_case)!r}")


def family_gate(test_case: TestCase) -> dict[str, Any]:
    if _test_case_mission_type(test_case) == shape.MISSION_TYPE_HEAD:
        return shape.head_gate(test_case)
    raise ValueError(f"unknown desk_lamp mission type: {_test_case_mission_type(test_case)!r}")


def default_mission_type() -> str:
    """The instruction family generate_test case builds when the caller does
    not name one: d7_head, the only family (owner ruling 2026-09-22)."""

    return shape.MISSION_TYPE_HEAD


def generate_test_case(
    seed: int,
    cell: Cell | str = "a1.b1.c2.d7",
    mission_type: str | None = None,
    profile: str = PROFILE_BASE,
) -> TestCase:
    """``profile`` is the DIFFICULTY row (base / easy); the easy row is a
    second registry entry on this same package whose scene locks the yaw
    and head_lateral joints, leaving a planar three-link lamp."""

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    chosen = default_mission_type() if mission_type is None else str(mission_type)
    return DeskLampGenerator(
        parsed, chosen, int(seed), str(profile)
    ).sample_test_case(np.random.default_rng(seed))


def _render_reached_demo(
    task: Task,
    video_instruction_value: Any,
    *,
    goal_image_only: bool = False,
) -> np.ndarray:
    """Render public native actions on the instruction scene.

    The default solver plant pursues the recorded achieved goal in both
    the instruction and test scenes. Historical commanded calibration
    belongs to the explicit legacy plant; it is not a strict-mode goal.
    Capture one image per control frame, then check the actual final pose.
    """
    from vifbench.envs.lamp_ball import DeskLampBallEnv

    from .oracle import oracle_rollout

    env = DeskLampBallEnv()
    frames: list[np.ndarray] = []
    try:
        env.reset(Scene.from_dict(video_instruction_value))
        frames.append(env.render())
        env.set_frame_callback(
            lambda _t, frame: frames.append(frame), interval=1.0 / render.FPS
        )
        oracle_rollout(env, task)
        from .evaluator import DeskLampEvaluator
        reached = DeskLampEvaluator().score(env.trajectory, env.state(), task)
        assert reached.success, f"desk_lamp instruction missed its head goal: {reached.notes}"
        rig = env._require_reset()
        assert rig.pen_min > -render.DEPTH_FAIL, (
            f"desk_lamp demo replay shipped clipping: "
            f"{max(0.0, -rig.pen_min) * 1000.0:.1f} mm")
    finally:
        env.close()
    clip = np.asarray(frames, dtype=np.uint8)
    return clip[-1:] if goal_image_only else clip


def materialize_instruction(
    task: Task,
    render_video: bool = True,
    *,
    goal_image_only: bool = False,
    language: str = "ordinary",
) -> Instruction:
    """Like box_modules, this does not call render_demo_result: the demo is
    a realistic room render (render.render_pose) of the DEMO-scheme lamp
    being nudged by the pointer ball, driven by the task's semantic
    target rather than by replaying script rows through the spec env."""

    if language not in ("ordinary", "technical"):
        raise ValueError("language must be 'ordinary' or 'technical'")
    if language == "technical" and task.cell.c != c1_text:
        raise ValueError("technical language is a separate c1 instruction channel")
    video_instruction_values = task.instruction_spec["instruction_scenes"]
    scripts = task.instruction_spec.get("scripts")
    if not isinstance(scripts, list) or len(scripts) != len(video_instruction_values):
        raise ValueError(
            "desk_lamp materialization requires one script per instruction scene"
        )
    videos: list[np.ndarray] = []
    if task.cell.c != c1_text:
        if not render_video:
            raise ValueError("non-c1 desk_lamp instructions require materialized videos")
        if task.cell.a in DEMONSTRATOR_A:
            from . import demonstrators

            frames, trace = demonstrators.render_task(task, goal_image_only=goal_image_only)
            return Instruction(
                videos=[frames],
                images=[],
                text=task.instruction_spec.get("text"),
                meta={
                    "instruction_scene_uids": [Scene.from_dict(value).uid for value in video_instruction_values],
                    "scripts": scripts,
                    "difficulty": task.instruction_spec["difficulty"],
                    "needs_render": False,
                    "demo_tool": None,
                    **demonstrators.fd.instruction_meta(trace),
                },
                c=task.cell.c,
            )
        goal_deg = task.mission["goal_deg"]
        scheme = int(task.mission["schemes"]["demo"])
        # the difficulty profile rides on the video instruction Scene, so the demo
        # video is rendered on the SAME plant the task was built for
        profile = scene_profile(video_instruction_values[0])
        if task.mission.get("mission_type") == "d7_head":
            frames = _render_reached_demo(
                task, video_instruction_values[0], goal_image_only=goal_image_only
            )
        else:
            frames = render.render_pose(
                goal_deg, scheme=scheme, goal_image_only=goal_image_only,
                profile=profile,
            )
        videos = [frames]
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
            "instruction_scene_uids": [
                Scene.from_dict(value).uid for value in video_instruction_values
            ],
            "scripts": scripts,
            "difficulty": task.instruction_spec["difficulty"],
            "needs_render": False,
            "demo_robots": [],
            "demo_tool": "pointer_ball" if videos else None,
        },
        c=task.cell.c,
    )


__all__ = [
    "AXIS_EXCLUSIONS",
    "AXIS_SUPPORT",
    "DEMONSTRATOR_A",
    "DeskLampGenerator",
    "cell_exclusion",
    "SUPPORTED_C",
    "SUPPORTED_D",
    "default_mission_type",
    "family_gate",
    "generate_test_case",
    "materialize_instruction",
    "verify_scripts_encode_mission",
]

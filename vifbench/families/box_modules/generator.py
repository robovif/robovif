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

from . import common, render, shape


SUPPORTED_C = (c1_text, c2_video, c3_redundant, c4c_corrective)
SUPPORTED_D = (d7_relational_structure,)
AXIS_SUPPORT = {
    # a3 (cursor + fill-line ghosts) and a2h (human with a pointer stick)
    # are registered on c2 only (WP5, demonstrators.py)
    "a": ("a1", "a3", "a2h"),
    "b": ("b1",),
    "c": ("c1", "c2", "c3", "c4c"),
    "d": ("d7",),
}
AXIS_EXCLUSIONS = {
    "a2": "only the floor-mounted Panda demo renderer is built (v1 is a1-only); "
    "the cross-demonstrator demonstrator here is the human (a2h)",
    "b2": "no induction rule defined over shape arrangement yet",
    "c4a": "an additive split can leak the full target shape through one channel",
    "c4b": "no audited treatment makes the shape-arrangement video genuinely ambiguous",
}


# the demonstrators other than the a1 Panda (WP5): video cells only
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
class BoxModulesGenerator:
    cell: Cell
    profile: str = common.DEFAULT_PROFILE

    def __post_init__(self) -> None:
        # difficulty is a scene property, not a cell dimension: the A x B
        # taxonomy is untouched and both profiles run the same package
        self.grid = common.grid_for_profile(self.profile)
        # so is the per-episode scene jitter (amplitudes per profile)
        self.jitter = common.jitter_for_profile(self.profile)
        if self.cell.d not in SUPPORTED_D:
            raise ValueError("box_modules supports only D7 shape arrangement")
        if self.cell.a not in (a1_co,) + DEMONSTRATOR_A:
            raise ValueError(f"box_modules excludes {self.cell.a}: {AXIS_EXCLUSIONS.get(self.cell.format().split('.')[0], 'v1 is a1-only')}")
        reason = cell_exclusion(self.cell)
        if reason is not None:
            raise ValueError(f"box_modules excludes {self.cell.format()}: {reason}")
        if self.cell.b == b2_induction:
            raise ValueError(f"box_modules excludes b2: {AXIS_EXCLUSIONS['b2']}")
        if self.cell.b != b1_transport:
            raise ValueError("box_modules v1 supports only b1 transport")
        if self.cell.c == c4a_additive:
            raise ValueError(f"box_modules excludes c4a: {AXIS_EXCLUSIONS['c4a']}")
        if self.cell.c == c4b_disambiguating:
            raise ValueError(f"box_modules excludes c4b: {AXIS_EXCLUSIONS['c4b']}")
        if self.cell.c not in SUPPORTED_C:
            raise ValueError("unsupported box_modules C factor")

    def sample_test_case(self, rng: np.random.Generator) -> TestCase:
        test_case = shape.sample_test_case(self.cell, rng, self.grid, jitter=self.jitter)
        if self.cell.a in DEMONSTRATOR_A:
            # the a3/a2h test case is the a1 test case with another A value; admitted
            # only if every task's clip indicates exactly its own target
            from . import demonstrators

            certificate = demonstrators.certify_test_case(test_case)
            if not certificate["pass"]:
                raise RuntimeError(f"box_modules {self.cell.format()} test_case failed determination: {certificate}")
        return test_case


def verify_scripts_encode_mission(test_case: TestCase) -> None:
    shape.verify_shape_scripts(test_case)


def family_gate(test_case: TestCase) -> dict[str, Any]:
    return shape.shape_gate(test_case)


def generate_test_case(
    seed: int,
    cell: Cell | str = "a1.b1.c2.d7",
    profile: str | None = None,
) -> TestCase:
    """``profile`` selects the scene's difficulty: 'hard' (the default and
    today's behaviour: 10 boxes over 5 columns) or 'easy' (6 boxes over 3).
    It is passed explicitly so the value survives demo recording's spawned
    worker processes, where a module-global would not."""

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    chosen = common.DEFAULT_PROFILE if profile is None else str(profile)
    return BoxModulesGenerator(parsed, chosen).sample_test_case(
        np.random.default_rng(seed)
    )


def render_instruction_with_query_pipeline(
    instruction_scene: Scene,
    target_cells: list[str],
    *,
    goal_image_only: bool = False,
) -> np.ndarray:
    """Film the instruction with exactly the expert pipeline that produces a
    query episode: BoxModulesArmEnv reset on the instruction scene, the
    BoxModulesOracle plan (shared shortest move list) and the arm execution
    backend's frame clock at 20 Hz. Only the
    instruction scene's own camera/kit jitter differs from the test."""
    from vifbench.envs.box_arm import BoxModulesArmEnv

    from .oracle import BoxModulesOracle

    mission = {"mission_type": "d7_shape", "occupied_cells": list(target_cells)}
    env = BoxModulesArmEnv()
    try:
        env.reset(instruction_scene)
        frames = [env.render()]
        env.set_frame_callback(lambda _t, frame: frames.append(frame), interval=1 / render.FPS)
        BoxModulesOracle().run(env, mission)
        final = env.state()
    finally:
        env.close()
    heights = [int(h) for h in final["heights"]]
    if heights != list(common.heights_of(target_cells, len(heights))):
        raise RuntimeError("box_modules instruction did not reach its target profile")
    if goal_image_only:
        return np.asarray(frames[-1:], dtype=np.uint8)
    return np.asarray(frames, dtype=np.uint8)


def materialize_instruction(
    task: Task,
    render_video: bool = True,
    *,
    goal_image_only: bool = False,
) -> Instruction:
    """Unlike every other family, this does not call render_demo_result: the
    demo is a realistic room render (render.render_shape) of the demo
    instance's rearrangement -- the shared initial profile restacked into the
    task's target -- rather than a replay of script rows through
    SpecTabletopEnv's own camera."""

    video_instruction_values = task.instruction_spec["instruction_scenes"]
    scripts = task.instruction_spec.get("scripts")
    if not isinstance(scripts, list) or len(scripts) != len(video_instruction_values):
        raise ValueError("box_modules materialization requires one script per instruction scene")
    videos: list[np.ndarray] = []
    if task.cell.c != c1_text:
        if not render_video:
            raise ValueError("non-c1 box_modules instructions require materialized videos")
        target_cells = (
            task.mission["default_occupied_cells"]
            if task.cell.c == c4c_corrective
            else task.mission["occupied_cells"]
        )
        instruction_scene = Scene.from_dict(video_instruction_values[0])
        seed = int(instruction_scene.seed)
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
                    **demonstrators.fd.instruction_meta(trace),
                },
                c=task.cell.c,
            )
        del seed
        frames = render_instruction_with_query_pipeline(
            instruction_scene, target_cells, goal_image_only=goal_image_only)
        videos = [frames]
    return Instruction(
        videos=videos,
        images=[],
        text=task.instruction_spec.get("text"),
        meta={
            "instruction_scene_uids": [Scene.from_dict(value).uid for value in video_instruction_values],
            "scripts": scripts,
            "difficulty": task.instruction_spec["difficulty"],
            "needs_render": False,
            "demo_robots": ["Panda"] if videos else [],
        },
        c=task.cell.c,
    )


__all__ = [
    "AXIS_EXCLUSIONS",
    "AXIS_SUPPORT",
    "BoxModulesGenerator",
    "DEMONSTRATOR_A",
    "cell_exclusion",
    "SUPPORTED_C",
    "SUPPORTED_D",
    "family_gate",
    "generate_test_case",
    "materialize_instruction",
    "verify_scripts_encode_mission",
]

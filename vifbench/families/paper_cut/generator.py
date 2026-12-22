from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vifbench.core.axes import (
    Cell,
    a1_co,
    a2_cross,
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
    d3_contact_geometry,
)
from vifbench.core.test_case import TestCase, Task
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene
from . import placement
from .common import (
    kit_transform,
    DEFAULT_PROFILE,
    cutouts_for_profile,
    jitter_for_profile,
    kit_order_of,
)


SUPPORTED_C = (c1_text, c2_video, c3_redundant, c4c_corrective)
SUPPORTED_D = (d3_contact_geometry,)
AXIS_SUPPORT = {
    # a3 (cursor + ghost motifs) and a2h (human with a pointer stick) are
    # registered on c2 only, IN THE ROOM render (WP5, demonstrators.py); the
    # retired a3 of v1 was a separate tabletop scene
    "a": ("a1", "a3", "a2h"),
    "b": ("b1",),
    "c": ("c1", "c2", "c3", "c4c"),
    "d": ("d3",),
}
AXIS_EXCLUSIONS = {
    "a2": "only the floor-desk Panda demo renderer is built (v2 is a1-only); "
          "the cross-demonstrator demonstrator here is the human (a2h)",
    "b2": "no induction rules defined over continuous placement yet",
    "c4a": "an additive split can leak the full arrangement through one channel",
    "c4b": "no audited treatment makes the placement video genuinely ambiguous",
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
class PaperCutGenerator:
    cell: Cell
    profile: str = DEFAULT_PROFILE

    def __post_init__(self) -> None:
        # difficulty is a scene property, not a cell dimension: the A x B
        # taxonomy is untouched and both profiles run the same package
        self.cutouts = cutouts_for_profile(self.profile)
        # the per-episode kit jitter is a property of the row, resolved
        # here and threaded explicitly so it survives demo recording's
        # spawned workers exactly as the roster does
        self.jitter = jitter_for_profile(self.profile)
        if self.cell.d not in SUPPORTED_D:
            raise ValueError("paper_cut supports only D3 placement")
        if self.cell.a not in (a1_co,) + DEMONSTRATOR_A:
            raise ValueError(f"paper_cut excludes {self.cell.a}: {AXIS_EXCLUSIONS['a2']}")
        reason = cell_exclusion(self.cell)
        if reason is not None:
            raise ValueError(f"paper_cut excludes {self.cell.format()}: {reason}")
        if self.cell.b == b2_induction:
            raise ValueError(f"paper_cut excludes b2: {AXIS_EXCLUSIONS['b2']}")
        if self.cell.b != b1_transport:
            raise ValueError("paper_cut v1 supports only b1 transport")
        if self.cell.c == c4a_additive:
            raise ValueError(f"paper_cut excludes c4a: {AXIS_EXCLUSIONS['c4a']}")
        if self.cell.c == c4b_disambiguating:
            raise ValueError(f"paper_cut excludes c4b: {AXIS_EXCLUSIONS['c4b']}")
        if self.cell.c not in SUPPORTED_C:
            raise ValueError("unsupported paper_cut C factor")

    def sample_test_case(self, rng: np.random.Generator) -> TestCase:
        test_case = placement.sample_test_case(
            self.cell, rng, self.cutouts, jitter=self.jitter
        )
        if self.cell.a in DEMONSTRATOR_A:
            # the a3/a2h test case is the a1 test case with another A value; admitted
            # only if every task's clip indicates exactly its own target
            from . import demonstrators

            certificate = demonstrators.certify_test_case(test_case)
            if not certificate["pass"]:
                raise RuntimeError(f"paper_cut {self.cell.format()} test_case failed determination: {certificate}")
        return test_case


def verify_scripts_encode_mission(test_case: TestCase) -> None:
    placement.verify_placement_scripts(test_case)


def family_gate(test_case: TestCase) -> dict[str, Any]:
    return placement.placement_gate(test_case)


def calibrate_test_case(test_case: TestCase, **kwargs: Any) -> TestCase:
    return placement.calibrate_test_case(test_case, **kwargs)


def generate_test_case(
    seed: int,
    cell: Cell | str = "a1.b1.c2.d3",
    profile: str | None = None,
) -> TestCase:
    """``profile`` selects the scene's difficulty: 'hard' (the default and
    today's behaviour: four cutouts) or 'easy' (two). It is passed
    explicitly so the value survives demo recording's spawned workers,
    where a module-global would not."""

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    chosen = DEFAULT_PROFILE if profile is None else str(profile)
    return PaperCutGenerator(parsed, chosen).sample_test_case(
        np.random.default_rng(seed)
    )


def materialize_instruction(
    task: Task,
    render: bool = True,
    *,
    goal_image_only: bool = False,
    supersample: int | None = None,
    language: str = "ordinary",
) -> Instruction:
    """Like box_modules / bookcase_shelves, the demo is the realistic room
    render (render.render_placements) of the demo instance: its own kit
    order, stuck at the task's demonstrated placements.  The spec script
    is the reference trajectory; the clip is its embodied rendering."""
    del supersample  # the room render has one fixed resolution
    if language not in ("ordinary", "technical"):
        raise ValueError("language must be 'ordinary' or 'technical'")
    if language == "technical" and task.cell.c != c1_text:
        raise ValueError("technical language is a separate c1 instruction channel")
    video_instruction_values = task.instruction_spec["instruction_scenes"]
    scripts = task.instruction_spec.get("scripts")
    if not isinstance(scripts, list) or len(scripts) != len(video_instruction_values):
        raise ValueError("paper_cut materialization requires one script per instruction scene")
    videos: list[np.ndarray] = []
    render_meta: dict[str, Any] = {}
    if task.cell.c != c1_text:
        if not render:
            raise ValueError("non-c1 paper_cut instructions require materialized videos")
        from . import render as room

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
                    "fps": room.FPS,
                    **demonstrators.fd.instruction_meta(trace),
                },
                c=task.cell.c,
            )
        demonstrated = task.instruction_spec["demonstrated_placements"]
        for value in video_instruction_values:
            instruction_scene = Scene.from_dict(value)
            frames, metrics = room.render_placements(
                {k: tuple(v) for k, v in demonstrated.items()},
                kit_order_of(instruction_scene),
                goal_image_only=goal_image_only,
                # the demo instance's OWN rigid-kit jitter: the instruction scene carries one, and
                # without it every demo clip showed the nominal tray while the test moved
                transform=kit_transform(instruction_scene.table),
            )
            videos.append(frames)
            render_meta = {
                "demo_robots": ["Panda"],
                "fps": room.FPS,
                "render_metrics": {k: v for k, v in metrics.items() if k != "suction_events"},
            }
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
            **render_meta,
        },
        c=task.cell.c,
    )


__all__ = [
    "AXIS_EXCLUSIONS",
    "AXIS_SUPPORT",
    "DEMONSTRATOR_A",
    "PaperCutGenerator",
    "cell_exclusion",
    "SUPPORTED_C",
    "SUPPORTED_D",
    "calibrate_test_case",
    "family_gate",
    "generate_test_case",
    "materialize_instruction",
    "verify_scripts_encode_mission",
]

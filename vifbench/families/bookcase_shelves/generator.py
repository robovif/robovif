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

from . import hard, render, slots


SUPPORTED_C = (c1_text, c2_video, c3_redundant, c4c_corrective)
SUPPORTED_D = (d7_relational_structure,)
AXIS_SUPPORT = {
    # a3 (cursor + ghost boards) and a2h (human with a pointer stick) are
    # registered on c2 only, in the easy row (WP5, demonstrators.py)
    "a": ("a1", "a3", "a2h"),
    "b": ("b1",),
    "c": ("c1", "c2", "c3", "c4c"),
    "d": ("d7",),
}
AXIS_EXCLUSIONS = {
    "a2": "only the floor-mounted Panda demo renderer is built (a1-only); "
    "the cross-demonstrator demonstrator here is the human (a2h)",
    "b2": "no induction rule defined over slot subsets yet",
    "c4a": "an additive split can leak the full slot subset through one channel",
    "c4b": "no audited treatment makes the slot-installation video genuinely ambiguous",
}


PROFILES = ("easy", "hard")
DEFAULT_PROFILE = "easy"

# the demonstrators other than the a1 Panda (WP5): video cells only
DEMONSTRATOR_A = (a3_disembodied, a2h_human)


def cell_exclusion(cell: Cell | str, profile: str = DEFAULT_PROFILE) -> str | None:
    """Why a cell whose A, B and C levels are each supported is still not
    generated (None when it is). a3 and a2h are registered for c2 only: c3
    and c4c keep the a1 robot video."""

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    if parsed.a in DEMONSTRATOR_A:
        if parsed.c != c2_video:
            from vifbench.envs.furniture_demo import CELL_EXCLUSION_NON_C2

            return CELL_EXCLUSION_NON_C2
        if profile == "hard":
            return "bookcase_hard has no a3/a2h demonstrator yet (pin-hole case renderer)"
    return None


@dataclass
class BookcaseShelvesGenerator:
    """``profile`` selects the scene: 'easy' (the default and the registered
    ``bookcase_shelves`` row: 2-3 boards over 8 slots) or 'hard' (the
    ``bookcase_hard`` row: 4-5 boards over a 3 x 10 pin-hole case)."""

    cell: Cell
    profile: str = DEFAULT_PROFILE

    def __post_init__(self) -> None:
        if self.cell.d not in SUPPORTED_D:
            raise ValueError("bookcase_shelves supports only D7 slot subsets")
        if self.cell.a not in (a1_co,) + DEMONSTRATOR_A:
            raise ValueError(
                f"bookcase_shelves excludes {self.cell.a}: "
                f"{AXIS_EXCLUSIONS.get(self.cell.format().split('.')[0], 'v1 is a1-only')}"
            )
        reason = cell_exclusion(self.cell, self.profile if self.profile in PROFILES else DEFAULT_PROFILE)
        if reason is not None:
            raise ValueError(f"bookcase_shelves excludes {self.cell.format()}: {reason}")
        if self.cell.b == b2_induction:
            raise ValueError(f"bookcase_shelves excludes b2: {AXIS_EXCLUSIONS['b2']}")
        if self.cell.b != b1_transport:
            raise ValueError("bookcase_shelves v1 supports only b1 transport")
        if self.cell.c == c4a_additive:
            raise ValueError(f"bookcase_shelves excludes c4a: {AXIS_EXCLUSIONS['c4a']}")
        if self.cell.c == c4b_disambiguating:
            raise ValueError(f"bookcase_shelves excludes c4b: {AXIS_EXCLUSIONS['c4b']}")
        if self.cell.c not in SUPPORTED_C:
            raise ValueError("unsupported bookcase_shelves C factor")
        if self.profile not in PROFILES:
            raise ValueError(f"unknown bookcase_shelves difficulty profile: {self.profile!r}")

    def sample_test_case(self, rng: np.random.Generator) -> TestCase:
        if self.profile == "hard":
            return hard.sample_test_case(self.cell, rng)
        test_case = slots.sample_test_case(self.cell, rng)
        if self.cell.a in DEMONSTRATOR_A:
            # the a3/a2h test case is the a1 test case with another A value; it is
            # admitted only if every task's clip indicates exactly its own
            # target (pixel-decoded, demonstrators.certify_test case)
            from . import demonstrators

            certificate = demonstrators.certify_test_case(test_case)
            if not certificate["pass"]:
                raise RuntimeError(f"bookcase_shelves {self.cell.format()} test_case failed determination: {certificate}")
        return test_case


def verify_scripts_encode_mission(test_case: TestCase) -> None:
    slots.verify_slot_scripts(test_case)


def family_gate(test_case: TestCase) -> dict[str, Any]:
    return slots.slots_gate(test_case)


def generate_test_case(
    seed: int,
    cell: Cell | str = "a1.b1.c2.d7",
    profile: str | None = None,
) -> TestCase:
    """``profile`` is passed explicitly (the box_modules convention) so it
    survives demo recording's spawned workers."""
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    chosen = DEFAULT_PROFILE if profile is None else str(profile)
    return BookcaseShelvesGenerator(parsed, chosen).sample_test_case(np.random.default_rng(seed))


def materialize_instruction(
    task: Task,
    render_video: bool = True,
    *,
    goal_image_only: bool = False,
) -> Instruction:
    """Like box_modules, this does not call render_demo_result: the demo is
    a realistic room render (render.render_slots), driven by the task's
    semantic target rather than by replaying script rows through
    SpecTabletopEnv's own camera."""

    video_instruction_values = task.instruction_spec["instruction_scenes"]
    scripts = task.instruction_spec.get("scripts")
    if not isinstance(scripts, list) or len(scripts) != len(video_instruction_values):
        raise ValueError(
            "bookcase_shelves materialization requires one script per instruction scene"
        )
    videos: list[np.ndarray] = []
    if task.cell.c != c1_text:
        if not render_video:
            raise ValueError("non-c1 bookcase_shelves instructions require materialized videos")
        target_slots = (
            task.mission["default_occupied_slots"]
            if task.cell.c == c4c_corrective
            else task.mission["occupied_slots"]
        )
        seed = int(Scene.from_dict(video_instruction_values[0]).seed)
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
        if str(task.mission.get("mission_type")) == hard.MISSION_TYPE:
            from . import hard_render

            frames = hard_render.render_slots(
                target_slots, seed=seed, goal_image_only=goal_image_only
            )
        else:
            frames = render.render_slots(
                target_slots, seed=seed, goal_image_only=goal_image_only
            )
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
    "DEFAULT_PROFILE",
    "DEMONSTRATOR_A",
    "cell_exclusion",
    "PROFILES",
    "AXIS_EXCLUSIONS",
    "AXIS_SUPPORT",
    "BookcaseShelvesGenerator",
    "SUPPORTED_C",
    "SUPPORTED_D",
    "family_gate",
    "generate_test_case",
    "materialize_instruction",
    "verify_scripts_encode_mission",
]

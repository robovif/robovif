from __future__ import annotations

import copy
import itertools
from typing import Any

import numpy as np

from vifbench.core.axes import Cell, c2_video, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json

from . import split as touch_split
from .text import subset_correction_text, subset_text, toy_names


def subset_distance_gate(test_case: TestCase) -> dict[str, Any]:
    selections = [
        {str(value) for value in task.mission["selection"]}
        for task in test_case.tasks
    ]
    distances = [
        len(left.symmetric_difference(right))
        for left, right in itertools.combinations(selections, 2)
    ]
    minimum = min(distances) if distances else 0
    return {
        "pairwise_set_distances": distances,
        "minimum_set_distance": minimum,
        "pass": minimum >= 2,
    }


def _script_touches(script: list[dict[str, Any]]) -> list[str]:
    if not isinstance(script, list) or not script:
        raise ValueError("subset-touch instruction scripts must be non-empty lists")
    try:
        return [
            str(step["part_id"])
            for step in script
            if step.get("touch") is True
        ]
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("subset-touch script events require part_id values") from exc


def _apply_swap(
    default_selection: list[str], correction: dict[str, Any]
) -> list[str]:
    remove = str(correction["remove"])
    add = str(correction["add"])
    if remove not in default_selection or add in default_selection:
        raise ValueError("subset correction must swap one selected part for one outsider")
    return sorted(
        add if part_id == remove else str(part_id)
        for part_id in default_selection
    )


def verify_subset_scripts(test_case: TestCase) -> None:
    for task in test_case.tasks:
        mission = task.mission
        selection = sorted(str(value) for value in mission["selection"])
        if len(selection) != 3:
            raise ValueError("subset-touch selection must contain exactly three parts")
        scenes = [
            Scene.from_dict(value)
            for value in task.instruction_spec["instruction_scenes"]
        ]
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(scenes):
            raise ValueError(
                "subset-touch instruction script count must equal instruction scene count"
            )

        if task.cell.c == c4c_corrective:
            default = sorted(str(value) for value in mission["default_selection"])
            if _apply_swap(default, mission["correction"]) != selection:
                raise ValueError(
                    "subset-touch correction does not produce the declared selection"
                )
            expected = [default for _ in scenes]
        else:
            expected = [selection for _ in scenes]

        for index, (script, claimed) in enumerate(zip(scripts, expected)):
            actual = _script_touches(script)
            if len(actual) != len(set(actual)) or sorted(actual) != sorted(claimed):
                raise ValueError(
                    f"subset-touch script {index} does not encode the declared subset"
                )


def _instruction(
    *,
    instruction_scenes: list[Scene],
    scripts: list[list[dict[str, Any]]],
    text: str | None,
    difficulty: dict[str, Any],
) -> dict[str, Any]:
    return {
        "instruction_scenes": [scene.to_dict() for scene in instruction_scenes],
        "scripts": scripts,
        "text": text,
        "difficulty": {
            **difficulty,
            "mission_type": "p01_subset_touch",
            "selection_size": 3,
            "minimum_pairwise_set_distance": 2,
            "order_free": True,
        },
    }


def _choose_selections(rng: np.random.Generator, part_ids: list[str]) -> list[list[str]]:
    candidates = [sorted(candidate) for candidate in itertools.combinations(part_ids, 3)]
    order = rng.permutation(len(candidates))
    return [candidates[int(index)] for index in order[:3]]


def sample_test_case(cell: Cell, rng: np.random.Generator) -> TestCase:
    from .generator import _difficulty, _free_scene, sample_toys, script_for_order

    count = int(rng.integers(6, 9))
    ids = [f"p{index}" for index in range(count)]
    designs = dict(zip(ids, sample_toys(rng, count, touch_split.all_toys())))
    test = _free_scene(rng, designs)
    video_instruction = _free_scene(rng, designs)
    toys = toy_names(test)

    if cell.c == c4c_corrective:
        default = _choose_selections(rng, ids)[0]
        outsiders = [value for value in ids if value not in default]
        outsider_order = [outsiders[int(index)] for index in rng.permutation(len(outsiders))]
        remove_order = [default[int(index)] for index in rng.permutation(len(default))]
        corrections = [
            {"remove": remove, "add": add}
            for remove, add in zip(remove_order, outsider_order[:3])
        ]
        default_order = [default[int(index)] for index in rng.permutation(len(default))]
        script = script_for_order(video_instruction, default_order)
        tasks = []
        for correction in corrections:
            selection = _apply_swap(default, correction)
            tasks.append(
                Task(
                    mission={
                        "mission_type": "p01_subset_touch",
                        "selection": selection,
                        "default_selection": default,
                        "correction": correction,
                        "contact_rule": "toy_touch",
                    },
                    cell=cell,
                    instruction_spec=_instruction(
                        instruction_scenes=[video_instruction],
                        scripts=[copy.deepcopy(script)],
                        text=subset_correction_text(correction, toys),
                        difficulty=_difficulty(test, selection),
                    ),
                    test_scene=test,
                )
            )
        test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], ("correction", "selection"))
    else:
        tasks = []
        for selection in _choose_selections(rng, ids):
            video_instruction_order = [selection[int(index)] for index in rng.permutation(len(selection))]
            tasks.append(
                Task(
                    mission={
                        "mission_type": "p01_subset_touch",
                        "selection": selection,
                        "contact_rule": "toy_touch",
                    },
                    cell=cell,
                    instruction_spec=_instruction(
                        instruction_scenes=[video_instruction],
                        scripts=[script_for_order(video_instruction, video_instruction_order)],
                        text=None if cell.c == c2_video else subset_text(selection, toys),
                        difficulty=_difficulty(test, selection),
                    ),
                    test_scene=test,
                )
            )
        test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], ("selection",))

    verify_subset_scripts(test_case)
    test_case.validate()
    if not subset_distance_gate(test_case)["pass"]:
        raise RuntimeError("subset-touch tasks violate the set-distance gate")
    if cell.c == c4c_corrective and len(
        {canonical_json(task.instruction_spec["scripts"]) for task in test_case.tasks}
    ) != 1:
        raise RuntimeError("subset-touch c4c tasks must share byte-identical default scripts")
    return test_case


__all__ = [
    "sample_test_case",
    "subset_distance_gate",
    "verify_subset_scripts",
]

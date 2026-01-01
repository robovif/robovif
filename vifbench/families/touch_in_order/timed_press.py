from __future__ import annotations

import math
from typing import Any

import numpy as np

from vifbench.core.axes import Cell, c2_video, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json

from .text import timed_press_correction_text, timed_press_text, toy_names


LEFT_PART_ID = "timed_press_left"
CENTER_PART_ID = "timed_press_center"
RIGHT_PART_ID = "timed_press_right"
ORDER = (LEFT_PART_ID, CENTER_PART_ID, RIGHT_PART_ID)
SHORT_HOLD_SECONDS = 0.5
LONG_HOLD_SECONDS = 2.0
LONG_HOLD_THRESHOLD_SECONDS = 1.4
SHORT_HOLD_MAX_SECONDS = 1.0

TASK_PROFILES: tuple[tuple[str, tuple[float, float, float], tuple[str, ...]], ...] = (
    (
        "long_first",
        (LONG_HOLD_SECONDS, SHORT_HOLD_SECONDS, SHORT_HOLD_SECONDS),
        (LEFT_PART_ID,),
    ),
    (
        "long_second",
        (SHORT_HOLD_SECONDS, LONG_HOLD_SECONDS, SHORT_HOLD_SECONDS),
        (CENTER_PART_ID,),
    ),
    (
        "long_third",
        (SHORT_HOLD_SECONDS, SHORT_HOLD_SECONDS, LONG_HOLD_SECONDS),
        (RIGHT_PART_ID,),
    ),
)
DEFAULT_PROFILE_NAME = "short_all"
DEFAULT_HOLD_DURATIONS = (
    SHORT_HOLD_SECONDS,
    SHORT_HOLD_SECONDS,
    SHORT_HOLD_SECONDS,
)


def _part_xy(scene: Scene, part_id: str) -> list[float]:
    for spec, pose in scene.parts:
        if str(spec["id"]) == part_id:
            return [float(value) for value in pose["xy"]]
    raise ValueError(f"timed-press part {part_id!r} is absent from the scene")


def _script_for_holds(
    scene: Scene,
    holds: tuple[float, ...],
) -> list[dict[str, Any]]:
    start = np.asarray(scene.table.get("start_marker", [-0.20, -0.15]), dtype=float)
    current = start.copy()
    time = 0.0
    script: list[dict[str, Any]] = [
        {"goto": [float(value) for value in current], "t": time},
    ]
    for part_id, hold in zip(ORDER, holds):
        target = np.asarray(_part_xy(scene, part_id), dtype=float)
        distance = float(np.linalg.norm(target - current))
        time += max(1.0, math.ceil((distance / 0.10 + 0.5) / 0.25) * 0.25)
        script.append(
            {
                "goto": [float(value) for value in target],
                "part_id": part_id,
                "t": float(time),
            }
        )
        time += 0.5 + float(hold)
        script.append(
            {
                "touch": True,
                "part_id": part_id,
                "hold": float(hold),
                "t": float(time),
            }
        )
        current = target
    return script


def _touch_events(script: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(script, list) or not script:
        raise ValueError("timed-press instruction scripts must be non-empty lists")
    return [step for step in script if step.get("touch") is True]


def _touch_sequence(script: list[dict[str, Any]]) -> list[str]:
    try:
        return [str(step["part_id"]) for step in _touch_events(script)]
    except KeyError as exc:
        raise ValueError("timed-press touch events require part_id values") from exc


def _touch_holds(script: list[dict[str, Any]]) -> list[float]:
    values = []
    for step in _touch_events(script):
        if "hold" not in step:
            raise ValueError("timed-press touch events must declare hold durations")
        value = step["hold"]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("timed-press hold durations must be numeric")
        hold = float(value)
        if not math.isfinite(hold) or hold < 0.0:
            raise ValueError("timed-press hold durations must be finite and nonnegative")
        values.append(hold)
    return values


def timed_press_gate(test_case: TestCase) -> dict[str, Any]:
    selections = [tuple(str(value) for value in task.mission["selection"]) for task in test_case.tasks]
    orders = [tuple(str(value) for value in task.mission["order"]) for task in test_case.tasks]
    profiles = [
        tuple(float(value) for value in task.mission["hold_durations"])
        for task in test_case.tasks
    ]
    long_sets = [
        tuple(str(value) for value in task.mission["long_press_part_ids"])
        for task in test_case.tasks
    ]
    long_press_counts = [
        sum(hold >= LONG_HOLD_THRESHOLD_SECONDS for hold in profile)
        for profile in profiles
    ]
    script_touch_counts = [
        sum(
            1
            for script in task.instruction_spec.get("scripts", [])
            for step in script
            if step.get("touch") is True
        )
        for task in test_case.tasks
    ]
    valid_hold_values = {
        float(SHORT_HOLD_SECONDS),
        float(LONG_HOLD_SECONDS),
    }
    return {
        "task_count": test_case.k,
        "selections": selections,
        "same_selection": len(set(selections)) == 1,
        "selection_size": len(selections[0]) if selections else 0,
        "orders": orders,
        "same_order": len(set(orders)) == 1,
        "hold_profiles": profiles,
        "hold_profiles_distinct": len(set(profiles)) == len(profiles),
        "long_press_part_sets": long_sets,
        "long_press_counts": long_press_counts,
        "long_press_counts_equal": len(set(long_press_counts)) == 1,
        "exactly_one_long_press_per_task": all(
            count == 1 for count in long_press_counts
        ),
        "script_touch_counts": script_touch_counts,
        "exactly_three_touches_per_task": all(
            count == len(ORDER) for count in script_touch_counts
        ),
        "valid_hold_values": all(
            hold in valid_hold_values for profile in profiles for hold in profile
        ),
        "pass": (
            test_case.k == 3
            and len(set(selections)) == 1
            and selections[0] == ORDER
            and len(set(orders)) == 1
            and orders[0] == ORDER
            and len(set(profiles)) == len(profiles)
            and len(set(long_press_counts)) == 1
            and all(count == 1 for count in long_press_counts)
            and all(hold in valid_hold_values for profile in profiles for hold in profile)
            and all(count == len(ORDER) for count in script_touch_counts)
        ),
    }


def verify_timed_press_scripts(test_case: TestCase) -> None:
    for task in test_case.tasks:
        mission = task.mission
        if str(mission.get("mission_type")) != "p04_timed_press":
            raise ValueError("timed-press scripts require a p04_timed_press mission")
        selection = [str(value) for value in mission["selection"]]
        order = [str(value) for value in mission["order"]]
        if selection != list(ORDER):
            raise ValueError("timed-press selection must contain the fixed parts")
        if order != list(ORDER):
            raise ValueError("timed-press order must be fixed across tasks")
        holds = [float(value) for value in mission["hold_durations"]]
        if len(holds) != len(order):
            raise ValueError("timed-press hold profile must match the order length")
        long_ids = [
            part_id
            for part_id, hold in zip(order, holds)
            if hold >= LONG_HOLD_THRESHOLD_SECONDS
        ]
        if long_ids != [str(value) for value in mission["long_press_part_ids"]]:
            raise ValueError("timed-press long_press_part_ids do not match holds")
        scenes = [
            Scene.from_dict(value)
            for value in task.instruction_spec["instruction_scenes"]
        ]
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(scenes):
            raise ValueError(
                "timed-press instruction script count must equal instruction scene count"
            )
        if task.cell.c == c4c_corrective:
            expected_holds = [float(value) for value in mission["default_hold_durations"]]
            correction = mission["correction"]
            if [float(value) for value in correction["hold_durations"]] != holds:
                raise ValueError("timed-press correction must name the declared holds")
        else:
            expected_holds = holds
        for index, script in enumerate(scripts):
            actual_order = _touch_sequence(script)
            if actual_order != order:
                raise ValueError(
                    f"timed-press script {index} does not encode the fixed order"
                )
            actual_holds = _touch_holds(script)
            if not np.allclose(np.asarray(actual_holds), np.asarray(expected_holds)):
                raise ValueError(
                    f"timed-press script {index} does not encode the declared holds"
                )


# Layout (scene frame, m): the three pressed toys in a row 0.12 m apart (the
# free-layout spacing, so every toy keeps its full scale) and two context toys;
# all inside the Panda reach region.
TARGET_SPACING_M = 0.12
CONTEXT_XY = {"context_0": (-0.06, -0.12), "context_1": (0.06, 0.12)}


def _scene(
    rng: np.random.Generator,
    designs: dict[str, str],
    center_xy: tuple[float, float],
) -> Scene:
    from .generator import frame_camera, in_reach_region, toy_scene

    cx, cy = center_xy
    positions = {
        LEFT_PART_ID: [float(cx - TARGET_SPACING_M), float(cy)],
        CENTER_PART_ID: [float(cx), float(cy)],
        RIGHT_PART_ID: [float(cx + TARGET_SPACING_M), float(cy)],
        **{key: [float(x), float(y)] for key, (x, y) in CONTEXT_XY.items()},
    }
    if not all(in_reach_region(xy) for xy in positions.values()):
        raise AssertionError("a timed-press toy left the Panda reach region")
    return frame_camera(toy_scene(rng, designs, positions))


_LONG_INDEX = {"long_first": 0, "long_second": 1, "long_third": 2}


def _long_index(name: str) -> int:
    try:
        return _LONG_INDEX[name]
    except KeyError as exc:
        raise ValueError(f"unknown timed-press profile: {name!r}") from exc


def _instruction(
    video_instruction: Scene,
    script: list[dict[str, Any]],
    text: str | None,
) -> dict[str, Any]:
    return {
        "instruction_scenes": [video_instruction.to_dict()],
        "scripts": [script],
        "text": text,
        "difficulty": {
            "mission_type": "p04_timed_press",
            "part_count": len(video_instruction.parts),
            "selection_size": len(ORDER),
            "order": list(ORDER),
            "short_hold_seconds": SHORT_HOLD_SECONDS,
            "long_hold_seconds": LONG_HOLD_SECONDS,
            "long_hold_threshold_seconds": LONG_HOLD_THRESHOLD_SECONDS,
            "short_hold_max_seconds": SHORT_HOLD_MAX_SECONDS,
        },
    }


def _mission(profile_name: str, holds: tuple[float, ...], long_ids: tuple[str, ...]) -> dict[str, Any]:
    return {
        "mission_type": "p04_timed_press",
        "selection": list(ORDER),
        "order": list(ORDER),
        "profile_name": profile_name,
        "hold_durations": [float(value) for value in holds],
        "long_press_part_ids": list(long_ids),
        "contact_rule": "toy_touch",
        "long_hold_threshold_seconds": LONG_HOLD_THRESHOLD_SECONDS,
        "short_hold_max_seconds": SHORT_HOLD_MAX_SECONDS,
    }


def sample_test_case(cell: Cell, rng: np.random.Generator) -> TestCase:
    from . import split as touch_split
    from .generator import sample_toys

    ids = [*ORDER, *CONTEXT_XY]
    designs = dict(zip(ids, sample_toys(rng, len(ids), touch_split.all_toys())))
    test = _scene(rng, designs, (0.0, 0.0))
    video_instruction = _scene(
        rng,
        designs,
        (float(rng.uniform(-0.008, 0.008)), float(rng.uniform(-0.006, 0.006))),
    )
    toys = toy_names(test)
    tasks = []
    for profile_name, holds, long_ids in TASK_PROFILES:
        mission = _mission(profile_name, holds, long_ids)
        if cell.c == c4c_corrective:
            script_holds = DEFAULT_HOLD_DURATIONS
            text = timed_press_correction_text(list(ORDER), _long_index(profile_name), toys)
            mission.update(
                {
                    "default_profile_name": DEFAULT_PROFILE_NAME,
                    "default_hold_durations": [
                        float(value) for value in DEFAULT_HOLD_DURATIONS
                    ],
                    "default_long_press_part_ids": [],
                    "correction": {
                        "type": "use_hold_profile",
                        "profile_name": profile_name,
                        "hold_durations": [float(value) for value in holds],
                    },
                }
            )
        else:
            script_holds = holds
            text = (
                None
                if cell.c == c2_video
                else timed_press_text(list(ORDER), _long_index(profile_name), toys)
            )
        tasks.append(
            Task(
                mission=mission,
                cell=cell,
                instruction_spec=_instruction(
                    video_instruction,
                    _script_for_holds(video_instruction, script_holds),
                    text,
                ),
                test_scene=test,
            )
        )

    varying_mission_keys = (
        ("profile_name", "hold_durations", "long_press_part_ids", "correction")
        if cell.c == c4c_corrective
        else ("profile_name", "hold_durations", "long_press_part_ids")
    )
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], varying_mission_keys)
    verify_timed_press_scripts(test_case)
    test_case.validate()
    gate = timed_press_gate(test_case)
    if not gate["pass"]:
        raise RuntimeError("timed-press test_case violates its family gates")
    if cell.c == c4c_corrective and len(
        {
            canonical_json(task.instruction_spec["scripts"])
            for task in test_case.tasks
        }
    ) != 1:
        raise RuntimeError(
            "timed-press c4c tasks must share byte-identical default scripts"
        )
    return test_case


__all__ = [
    "DEFAULT_HOLD_DURATIONS",
    "DEFAULT_PROFILE_NAME",
    "CENTER_PART_ID",
    "LEFT_PART_ID",
    "LONG_HOLD_SECONDS",
    "LONG_HOLD_THRESHOLD_SECONDS",
    "TASK_PROFILES",
    "ORDER",
    "RIGHT_PART_ID",
    "SHORT_HOLD_MAX_SECONDS",
    "SHORT_HOLD_SECONDS",
    "sample_test_case",
    "timed_press_gate",
    "verify_timed_press_scripts",
]

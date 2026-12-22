from __future__ import annotations

from typing import Any

import numpy as np

from vifbench.core.axes import Cell, c2_video, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json
from vifbench.envs.touch_toys import toy_plan, toy_touch_part

from .text import relation_correction_text, relation_text, toy_names


RELATION_BANK = (
    "nearest-right-same-row",
    "nearest-above-same-column",
    "nearest-euclidean",
)
ROW_TOLERANCE_M = 0.025
COLUMN_TOLERANCE_M = 0.025
ANCHOR_RING_MARGIN_M = 0.008
ANCHOR_RING_WIDTH_M = 0.004


def _maps(scene: Scene) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    return (
        {str(spec["id"]): spec for spec, _ in scene.parts},
        {
            str(spec["id"]): np.asarray(pose["xy"], dtype=float)
            for spec, pose in scene.parts
        },
    )


def apply_relation(
    relation: str,
    scene: Scene,
    anchor_id: str,
    *,
    row_tolerance: float = ROW_TOLERANCE_M,
    column_tolerance: float = COLUMN_TOLERANCE_M,
) -> str:
    _, positions = _maps(scene)
    if anchor_id not in positions:
        raise ValueError("relation anchor is absent from the scene")
    anchor = positions[anchor_id]
    candidates = [
        (part_id, point)
        for part_id, point in positions.items()
        if part_id != anchor_id
    ]
    if relation == "nearest-right-same-row":
        candidates = [
            (part_id, point)
            for part_id, point in candidates
            if point[0] > anchor[0]
            and abs(float(point[1] - anchor[1])) <= row_tolerance
        ]
    elif relation == "nearest-above-same-column":
        candidates = [
            (part_id, point)
            for part_id, point in candidates
            if point[1] > anchor[1]
            and abs(float(point[0] - anchor[0])) <= column_tolerance
        ]
    elif relation != "nearest-euclidean":
        raise ValueError(f"unknown relation predicate: {relation!r}")
    if not candidates:
        raise ValueError(f"relation {relation!r} has no candidate")
    return min(
        candidates,
        key=lambda value: (
            float(np.linalg.norm(value[1] - anchor)),
            value[0],
        ),
    )[0]


def _script_target(script: list[dict[str, Any]]) -> str:
    if not isinstance(script, list) or not script:
        raise ValueError("relation-touch instruction scripts must be non-empty lists")
    touches = [
        str(step["part_id"])
        for step in script
        if step.get("touch") is True
    ]
    if len(touches) != 1:
        raise ValueError("relation-touch scripts must contain exactly one touch")
    return touches[0]


def _last_goto(script: list[dict[str, Any]]) -> list[float]:
    points = [
        [float(value) for value in step["goto"]]
        for step in script
        if "goto" in step
    ]
    if not points:
        raise ValueError("relation-touch script requires a goto")
    return points[-1]


def _part_at_point(scene: Scene, point: list[float]) -> str | None:
    """The toy a press at ``point`` touches (the spec / robot judgement)."""
    return toy_touch_part(scene, point)


def relation_gate(test_case: TestCase) -> dict[str, Any]:
    test_targets = {
        relation: apply_relation(
            relation,
            test_case.test_scene,
            str(test_case.tasks[0].mission["anchor_id"]),
            row_tolerance=float(test_case.tasks[0].mission["row_tolerance_m"]),
            column_tolerance=float(
                test_case.tasks[0].mission["column_tolerance_m"]
            ),
        )
        for relation in RELATION_BANK
    }
    video_instruction_copy_results = []
    for task in test_case.tasks:
        copied_point = _last_goto(task.instruction_spec["scripts"][-1])
        copied_target = _part_at_point(test_case.test_scene, copied_point)
        expected = str(task.mission["selection"][0])
        video_instruction_copy_results.append(
            {
                "relation": str(task.mission["relation"]),
                "copied_target": copied_target,
                "expected_target": expected,
                "misplaced": copied_target != expected,
            }
        )
    misplacements = sum(
        bool(value["misplaced"])
        for value in video_instruction_copy_results
    )
    return {
        "test_targets": test_targets,
        "test_targets_distinct": len(set(test_targets.values())) == 3,
        "video_instruction_copy_results": video_instruction_copy_results,
        "video_instruction_copy_misplacements": misplacements,
        "row_tolerance_m": float(test_case.tasks[0].mission["row_tolerance_m"]),
        "column_tolerance_m": float(
            test_case.tasks[0].mission["column_tolerance_m"]
        ),
        "pass": len(set(test_targets.values())) == 3 and misplacements >= 1,
    }


def verify_relation_scripts(test_case: TestCase) -> None:
    for task in test_case.tasks:
        mission = task.mission
        relation = str(mission["relation"])
        anchor_id = str(mission["anchor_id"])
        row_tolerance = float(mission["row_tolerance_m"])
        column_tolerance = float(mission["column_tolerance_m"])
        expected_test = apply_relation(
            relation,
            test_case.test_scene,
            anchor_id,
            row_tolerance=row_tolerance,
            column_tolerance=column_tolerance,
        )
        if [expected_test] != [str(value) for value in mission["selection"]]:
            raise ValueError(
                "relation-touch selection does not match the test predicate"
            )
        scenes = [
            Scene.from_dict(value)
            for value in task.instruction_spec["instruction_scenes"]
        ]
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(scenes):
            raise ValueError(
                "relation-touch instruction script count must equal instruction scene count"
            )
        if task.cell.c == c4c_corrective:
            expected_video_instruction = [
                str(mission["default_video_instruction_target"])
                for _ in scenes
            ]
            if str(mission["correction"]["relation"]) != relation:
                raise ValueError(
                    "relation-touch correction must name the declared relation"
                )
        else:
            expected_video_instruction = [
                apply_relation(
                    relation,
                    scene,
                    anchor_id,
                    row_tolerance=row_tolerance,
                    column_tolerance=column_tolerance,
                )
                for scene in scenes
            ]
        for index, (script, claimed) in enumerate(
            zip(scripts, expected_video_instruction)
        ):
            if _script_target(script) != claimed:
                raise ValueError(
                    f"relation-touch script {index} does not encode the declared predicate"
                )


ANCHOR_ID = "anchor"
CANDIDATE_IDS = tuple(f"candidate_{index}" for index in range(6))


def _scene(
    rng: np.random.Generator,
    designs: dict[str, str],
    positions: dict[str, list[float]],
) -> Scene:
    from .generator import TABLE, frame_camera, in_reach_region, toy_scene

    if not all(in_reach_region(xy) for xy in positions.values()):
        raise AssertionError("a relation-touch toy left the Panda reach region")
    scene = toy_scene(rng, designs, positions)
    # The anchor ring (the video's anchor cue) is drawn on the table around
    # the anchor toy: radius = its rendered radius plus a visible margin.
    anchor_toy = next(item for item in toy_plan(scene, (0.0, 0.0, 1.0)) if item["part_id"] == ANCHOR_ID)
    visual_radius = float(anchor_toy["toy_radius_m"]) + ANCHOR_RING_MARGIN_M
    ring = {
        "id": "anchor_ring",
        "xy": [float(value) for value in positions[ANCHOR_ID]],
        "radius": visual_radius,
        "visual_radius": visual_radius,
        "ring_width": ANCHOR_RING_WIDTH_M,
        "rgb": [255, 201, 80],
    }
    table = {
        **TABLE,
        "relation_row_tolerance_m": ROW_TOLERANCE_M,
        "relation_column_tolerance_m": COLUMN_TOLERANCE_M,
        "receptacles": [ring],
    }
    return frame_camera(Scene(parts=scene.parts, table=table, camera=scene.camera, seed=scene.seed))


def _test_positions(
    rng: np.random.Generator,
    candidates: list[str],
) -> tuple[dict[str, list[float]], dict[str, str], list[str]]:
    ordered = [
        candidates[int(index)]
        for index in rng.permutation(len(candidates))
    ]
    targets = {
        "nearest-right-same-row": ordered[0],
        "nearest-above-same-column": ordered[1],
        "nearest-euclidean": ordered[2],
    }
    positions = {
        ANCHOR_ID: [0.0, 0.0],
        targets["nearest-right-same-row"]: [0.150, 0.004],
        targets["nearest-above-same-column"]: [0.004, 0.140],
        targets["nearest-euclidean"]: [-0.065, -0.065],
        ordered[3]: [-0.180, 0.120],
        ordered[4]: [0.180, -0.120],
        ordered[5]: [-0.180, -0.135],
    }
    return positions, targets, ordered


def _standard_video_instruction_positions(
    test_targets: dict[str, str],
    ordered: list[str],
) -> tuple[dict[str, list[float]], dict[str, str]]:
    targets = {
        "nearest-right-same-row": test_targets[
            "nearest-above-same-column"
        ],
        "nearest-above-same-column": test_targets["nearest-euclidean"],
        "nearest-euclidean": test_targets["nearest-right-same-row"],
    }
    remaining = [
        part_id
        for part_id in ordered
        if part_id not in targets.values()
    ]
    positions = {
        ANCHOR_ID: [-0.100, -0.060],
        targets["nearest-right-same-row"]: [0.040, -0.055],
        targets["nearest-above-same-column"]: [-0.095, 0.080],
        targets["nearest-euclidean"]: [-0.170, -0.130],
        remaining[0]: [0.130, 0.120],
        remaining[1]: [0.150, -0.130],
        remaining[2]: [-0.170, 0.130],
    }
    return positions, targets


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
            "mission_type": "p05_relation_touch",
            "part_count": len(video_instruction.parts),
            "candidate_count": len(video_instruction.parts) - 1,
            "row_tolerance_m": ROW_TOLERANCE_M,
            "column_tolerance_m": COLUMN_TOLERANCE_M,
            "video_instruction_test_layout_divergence": True,
        },
    }


def sample_test_case(cell: Cell, rng: np.random.Generator) -> TestCase:
    from . import split as touch_split
    from .generator import sample_toys, script_for_order

    ids = [ANCHOR_ID, *CANDIDATE_IDS]
    designs = dict(zip(ids, sample_toys(rng, len(ids), touch_split.all_toys())))
    test_positions, test_targets, ordered = _test_positions(rng, list(CANDIDATE_IDS))
    test = _scene(rng, designs, test_positions)
    video_instruction_positions, video_instruction_targets = _standard_video_instruction_positions(test_targets, ordered)
    video_instruction = _scene(rng, designs, video_instruction_positions)

    default_video_instruction_target = ordered[3]
    anchor_name = toy_names(test)[ANCHOR_ID]
    tasks = []
    for relation in RELATION_BANK:
        target = test_targets[relation]
        if cell.c == c4c_corrective:
            script_target = default_video_instruction_target
            text = relation_correction_text(relation, anchor_name)
        else:
            script_target = video_instruction_targets[relation]
            text = None if cell.c == c2_video else relation_text(relation, anchor_name)
        mission: dict[str, Any] = {
            "mission_type": "p05_relation_touch",
            "selection": [target],
            "relation": relation,
            "anchor_id": ANCHOR_ID,
            "row_tolerance_m": ROW_TOLERANCE_M,
            "column_tolerance_m": COLUMN_TOLERANCE_M,
            "contact_rule": "toy_touch",
        }
        if cell.c == c4c_corrective:
            mission.update(
                {
                    "default_video_instruction_target": default_video_instruction_target,
                    "correction": {"type": "use_relation", "relation": relation},
                }
            )
        tasks.append(
            Task(
                mission=mission,
                cell=cell,
                instruction_spec=_instruction(video_instruction, script_for_order(video_instruction, [script_target]), text),
                test_scene=test,
            )
        )

    varying_mission_keys = (
        ("correction", "relation", "selection")
        if cell.c == c4c_corrective
        else ("relation", "selection")
    )
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], varying_mission_keys)
    verify_relation_scripts(test_case)
    test_case.validate()
    if not relation_gate(test_case)["pass"]:
        raise RuntimeError("relation-touch test_case violates its family gates")
    if cell.c == c4c_corrective and len(
        {canonical_json(task.instruction_spec["scripts"]) for task in test_case.tasks}
    ) != 1:
        raise RuntimeError("relation-touch c4c tasks must share byte-identical default scripts")
    return test_case


__all__ = [
    "COLUMN_TOLERANCE_M",
    "RELATION_BANK",
    "ROW_TOLERANCE_M",
    "apply_relation",
    "relation_gate",
    "sample_test_case",
    "verify_relation_scripts",
]

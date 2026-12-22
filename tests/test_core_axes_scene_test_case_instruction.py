from __future__ import annotations

import copy
import json
import warnings

import numpy as np
import pytest

from assetgen.parts import BezelButton, Token
from vifbench.core.axes import (
    Cell,
    a3_disembodied,
    b1_transport,
    c1_text,
    c2_video,
    c3_redundant,
    c4b_disambiguating,
    c4c_corrective,
    d2_order,
)
from vifbench.core.test_case import TestCase
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.families.touch_in_order import (
    TouchInOrderEvaluator,
    TouchInOrderOracle,
    generate_test_case,
)


def test_cell_parse_format_and_dict_round_trips():
    cell = Cell.parse("a3.b1.c4c.d2")
    assert cell == Cell(a3_disembodied, b1_transport, c4c_corrective, d2_order)
    assert cell.format() == str(cell) == "a3.b1.c4c.d2"
    assert Cell.from_dict(cell.to_dict()) == cell
    with pytest.raises(ValueError):
        Cell.parse("a3.b1.c4c")
    with pytest.raises(ValueError):
        Cell.parse("a9.b1.c4c.d2")


def test_scene_canonical_round_trip_uid_and_version():
    scene = Scene(
        parts=[
            (BezelButton().spec() | {"id": "button"}, (-0.05, 0.02, 0.3)),
            (Token().spec() | {"id": "token"}, {"xy": [0.08, -0.03], "yaw": -0.2}),
        ],
        seed=7,
    )
    clone = Scene.from_dict(json.loads(scene.canonical_json()))
    assert clone.canonical_json() == scene.canonical_json()
    assert clone.uid == scene.uid
    assert scene.mujoco_version


def test_test_case_round_trip_and_generated_invariants():
    test_case = generate_test_case(4, "a3.b1.c3.d2")
    test_case.validate()
    clone = TestCase.from_dict(json.loads(test_case.canonical_json()))
    clone.validate()
    assert clone.canonical_json() == test_case.canonical_json()
    assert len(test_case.tasks) == 3
    assert all(task.test_scene.canonical_json() == test_case.test_scene.canonical_json() for task in test_case.tasks)
    assert len({frozenset(task.mission["selection"]) for task in test_case.tasks}) == 1


def test_test_case_exposes_only_the_test_scene_contract():
    assert "test_scene" in TestCase.__dataclass_fields__
    assert "target_scene" not in TestCase.__dataclass_fields__
    assert "query_scene" not in TestCase.__dataclass_fields__
    assert not hasattr(TestCase, "query")


def test_test_case_validation_catches_every_matched_invariant_violation():
    original = generate_test_case(10, "a3.b1.c3.d2")

    test_case = copy.deepcopy(original)
    test_case.tasks = test_case.tasks[:2]
    with pytest.raises(ValueError, match="K >= 3"):
        test_case.validate()

    test_case = copy.deepcopy(original)
    altered = test_case.test_scene.to_dict()
    altered["seed"] += 1
    test_case.tasks[1].test_scene = Scene.from_dict(altered)
    with pytest.raises(ValueError, match="test scene"):
        test_case.validate()

    test_case = copy.deepcopy(original)
    replacement = next(part_id for part_id in test_case.test_scene.part_ids() if part_id not in test_case.tasks[1].mission["selection"])
    test_case.tasks[1].mission["selection"][0] = replacement
    with pytest.raises(ValueError, match="selected part set|varying_mission_keys only"):
        test_case.validate()

    test_case = copy.deepcopy(original)
    video_instruction = test_case.tasks[2].instruction_spec["instruction_scenes"][0]
    video_instruction["camera"]["fovy"] += 0.5
    with pytest.raises(ValueError, match="instruction scenes"):
        test_case.validate()

    test_case = copy.deepcopy(original)
    test_case.tasks[2].mission["order"] = list(test_case.tasks[0].mission["order"])
    with pytest.raises(ValueError, match="pairwise distinct"):
        test_case.validate()

    test_case = generate_test_case(10, "a3.b1.c2.d2")
    scripts = test_case.tasks[0].instruction_spec["scripts"]
    scripts.append(copy.deepcopy(scripts[0]))
    with pytest.raises(ValueError, match="script count.*instruction scene count"):
        test_case.validate()


def test_retired_selection_alias_is_rejected():
    payload = generate_test_case(12, "a3.b1.c3.d2").to_dict()
    for task in payload["tasks"]:
        task["mission"]["S"] = task["mission"].pop("selection")
    with pytest.raises(ValueError, match="selection"):
        TestCase.from_dict(payload).validate()


def _video() -> np.ndarray:
    return np.zeros((2, 8, 9, 3), dtype=np.uint8)


@pytest.mark.parametrize("c", [c3_redundant, c4b_disambiguating, c4c_corrective])
def test_instruction_dual_modal_cells_require_both(c):
    with pytest.raises(ValueError, match="both text and video"):
        Instruction(videos=[_video()], c=c)
    with pytest.raises(ValueError, match="both text and video"):
        Instruction(text="instruction", c=c)


def test_instruction_modality_purity_and_policy_boundary():
    with pytest.raises(ValueError, match="must not contain videos"):
        Instruction(videos=[_video()], text="instruction", c=c1_text)
    with pytest.raises(ValueError, match="must not contain videos or images"):
        Instruction(
            images=[np.zeros((8, 9, 3), dtype=np.uint8)],
            text="instruction",
            c=c1_text,
        )
    with pytest.raises(ValueError, match="must not contain text"):
        Instruction(videos=[_video()], text="leak", c=c2_video)
    with pytest.raises(ValueError, match="require video"):
        Instruction(c=c2_video)

    instruction = Instruction(videos=[_video()], text="instruction", meta={"answer": [1, 2, 3]}, c=c3_redundant)
    assert "meta" not in instruction.policy_view()
    assert instruction.policy_view()["videos"][0].dtype == np.uint8

    deferred = Instruction(text="text")
    deferred.validate(Cell.parse("a3.b1.c1.d2"))
    assert deferred.c == c1_text

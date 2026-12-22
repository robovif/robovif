from __future__ import annotations

import copy
from itertools import product

import pytest

from vifbench.core.axes import (
    A,
    b1_transport,
    C,
    Cell,
    c4a_additive,
    c4b_disambiguating,
    c4c_corrective,
    d2_order,
)
from vifbench.core.scene import canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.families.touch_in_order import (
    TouchInOrderOracle,
    TouchInOrderGenerator,
    generate_test_case,
)
from vifbench.families.touch_in_order.generator import (
    materialize_instruction,
    verify_scripts_encode_mission,
)


CELLS = [
    Cell(a, b1_transport, c, d2_order)
    for a, c in product(A, C)
    # c4a is a global C factor for route_trace, but touch_in_order cannot
    # materialize additive instructions; b2 and c4b are archived (their rules /
    # ambiguity lived in part attributes toys do not have).
    if c not in (c4a_additive, c4b_disambiguating)
]


def test_supported_cells_match_touch_in_order_spec() -> None:
    assert len(CELLS) == 12
    for cell in ("a3.b2.c2.d2", "a3.b1.c4b.d2", "a3.b2.c4c.d2"):
        with pytest.raises(ValueError, match="archived"):
            TouchInOrderGenerator(Cell.parse(cell))


def test_c4a_cells_are_rejected() -> None:
    with pytest.raises(ValueError, match="touch_in_order declares c4a unsupported"):
        TouchInOrderGenerator(Cell.parse("a3.b1.c4a.d2"))
    with pytest.raises(ValueError, match="touch_in_order declares c4a unsupported"):
        generate_test_case(0, "a3.b1.c4a.d2")


def test_20_seeded_test_cases_per_cell_family_hold_generator_invariants():
    oracle = TouchInOrderOracle()
    for cell in CELLS:
        for seed in range(20):
            test_case = generate_test_case(seed, cell)
            test_case.validate()
            assert len(test_case.tasks) == 3
            assert 4 <= len(test_case.test_scene.parts) <= 8
            assert 3 <= len(test_case.tasks[0].mission["selection"]) <= 5
            assert len({test_case.test_scene.canonical_json() for _ in test_case.tasks}) == 1
            assert len({frozenset(task.mission["selection"]) for task in test_case.tasks}) == 1
            assert {task.mission["contact_rule"] for task in test_case.tasks} == {"toy_touch"}
            assert all(task.instruction_spec["difficulty"]["part_count"] == len(test_case.test_scene.parts) for task in test_case.tasks)
            designs = [spec["toy"] for spec, _ in test_case.test_scene.parts]
            assert len(set(designs)) == len(designs)
            assert all({spec["kind"] for spec, _ in scene.parts} == {"Toy"} for scene in [test_case.test_scene, *test_case.instruction_scenes])
            assert all(
                [spec["toy"] for spec, _ in scene.parts] == designs
                for scene in test_case.instruction_scenes
            )

            terminal_states = []
            for task in test_case.tasks:
                env = SpecTabletopEnv()
                env.reset(test_case.test_scene)
                oracle.run(env, task)
                terminal_states.append(env.state()["terminal_state"])
            assert len({canonical_json(value) for value in terminal_states}) == 1

            if cell.c == c4c_corrective:
                assert len({canonical_json(task.instruction_spec["scripts"]) for task in test_case.tasks}) == 1
                assert len({task.instruction_spec["text"] for task in test_case.tasks}) == 3


def test_task_order_shuffled_across_seeds() -> None:
    # Fixed task emission order would let an episode-counter policy pass
    # strict controllability without reading instructions (review 2026-08-15).
    orders = [
        tuple(tuple(task.mission["order"]) for task in generate_test_case(seed, "a3.b1.c3.d2").tasks)
        for seed in range(10)
    ]
    assert len(set(orders)) > 1


def test_touch_script_verifier_rejects_corruption_and_order_outside_selection():
    test_case = generate_test_case(16, "a3.b1.c3.d2")
    corrupted = copy.deepcopy(test_case)
    touches = [
        step
        for step in corrupted.tasks[0].instruction_spec["scripts"][0]
        if step.get("touch") is True
    ]
    touches[0]["part_id"], touches[1]["part_id"] = (
        touches[1]["part_id"],
        touches[0]["part_id"],
    )
    with pytest.raises(ValueError, match="does not encode the declared order"):
        verify_scripts_encode_mission(corrupted)

    malformed = copy.deepcopy(test_case)
    extra = next(
        part_id
        for part_id in malformed.test_scene.part_ids()
        if part_id not in malformed.tasks[0].mission["selection"]
    )
    malformed.tasks[0].mission["order"].append(extra)
    with pytest.raises(ValueError, match="order must be a subset of selection"):
        verify_scripts_encode_mission(malformed)

    shortened = copy.deepcopy(generate_test_case(16, "a3.b1.c2.d2"))
    shortened.tasks[0].instruction_spec["scripts"].pop()
    with pytest.raises(ValueError, match="one script per instruction scene"):
        materialize_instruction(shortened.tasks[0], render=False)

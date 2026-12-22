"""d1 / d6 / d7 touch texts describe the toys the robot execution_backend renders."""

from __future__ import annotations

import re

import pytest

from vifbench.families.touch_in_order import generate_test_case
from vifbench.families.touch_in_order.text import TOY_DESCRIPTIONS, toy_names
from vifbench.families.touch_in_order.timed_press import ORDER

# words of the archived part look (size + material + kind; "teal" is also a toy colour)
PART_WORDS = re.compile(
    r"\b(button|buttons|bolt|token|tokens|panel|part|parts|sand-colored|silver|small|medium|large|anchor)\b",
    re.IGNORECASE,
)
SEEDS = range(8)


def _named_toys(text: str) -> list[str]:
    """Toy descriptions in ``text``, in order of appearance."""
    hits = []
    for description in TOY_DESCRIPTIONS.values():
        for match in re.finditer(rf"\bthe {re.escape(description)}\b", text):
            hits.append((match.start(), f"the {description}"))
    return [name for _, name in sorted(hits)]


@pytest.mark.parametrize("cell", ["a1.b1.c1.d1", "a1.b1.c3.d1", "a3.b1.c3.d1"])
def test_d1_text_lists_exactly_the_selected_toys(cell: str) -> None:
    for seed in SEEDS:
        test_case = generate_test_case(seed, cell)
        toys = toy_names(test_case.test_scene)
        assert len(set(toys.values())) == len(toys)
        for task in test_case.tasks:
            text = task.instruction_spec["text"]
            assert not PART_WORDS.search(text), text
            assert sorted(_named_toys(text)) == sorted(toys[p] for p in task.mission["selection"]), text


@pytest.mark.parametrize("cell", ["a1.b1.c4c.d1", "a3.b1.c4c.d1"])
def test_d1_correction_text_names_the_swapped_toys(cell: str) -> None:
    for seed in SEEDS:
        test_case = generate_test_case(seed, cell)
        toys = toy_names(test_case.test_scene)
        for task in test_case.tasks:
            text = task.instruction_spec["text"]
            correction = task.mission["correction"]
            assert not PART_WORDS.search(text), text
            assert _named_toys(text) == [toys[correction["add"]], toys[correction["remove"]]], text


@pytest.mark.parametrize("cell", ["a1.b1.c1.d6", "a1.b1.c3.d6", "a1.b1.c4c.d6"])
def test_d6_text_names_the_toys_in_order_and_the_long_press(cell: str) -> None:
    for seed in SEEDS:
        test_case = generate_test_case(seed, cell)
        toys = toy_names(test_case.test_scene)
        for task in test_case.tasks:
            text = task.instruction_spec["text"]
            assert not PART_WORDS.search(text), text
            (long_id,) = task.mission["long_press_part_ids"]
            named = _named_toys(text)
            if task.cell.c == "c4c_corrective":
                assert named == [toys[long_id]], text
            else:
                assert named == [toys[p] for p in ORDER] + [toys[long_id]], text


@pytest.mark.parametrize("cell", ["a1.b1.c1.d7", "a1.b1.c3.d7", "a1.b1.c4c.d7"])
def test_d7_text_names_only_the_anchor_toy(cell: str) -> None:
    for seed in SEEDS:
        test_case = generate_test_case(seed, cell)
        toys = toy_names(test_case.test_scene)
        texts = set()
        for task in test_case.tasks:
            text = task.instruction_spec["text"]
            texts.add(text)
            assert not PART_WORDS.search(text), text
            assert _named_toys(text) == [toys[task.mission["anchor_id"]]], text
        assert len(texts) == 3  # one text per relation


def test_d7_anchor_ring_surrounds_the_anchor_toy() -> None:
    from vifbench.core.scene import Scene
    from vifbench.envs.touch_toys import toy_plan

    test_case = generate_test_case(0, "a1.b1.c2.d7")
    anchor = test_case.tasks[0].mission["anchor_id"]
    for scene in [test_case.test_scene] + [
        Scene.from_dict(v) for v in test_case.tasks[0].instruction_spec["instruction_scenes"]
    ]:
        (ring,) = scene.table["receptacles"]
        radius = next(item["toy_radius_m"] for item in toy_plan(scene, (0.0, 0.0, 1.0)) if item["part_id"] == anchor)
        assert ring["visual_radius"] - ring["ring_width"] > radius


@pytest.mark.parametrize("cell", ["a1.b1.c1.d1", "a1.b1.c1.d6", "a1.b1.c1.d7", "a1.b1.c4c.d7"])
def test_d1_d6_d7_generation_is_deterministic(cell: str) -> None:
    for seed in (0, 5):
        assert generate_test_case(seed, cell).to_dict() == generate_test_case(seed, cell).to_dict()

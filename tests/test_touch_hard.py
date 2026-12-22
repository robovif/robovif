"""touch_in_order hard level: press by position."""
from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from vifbench.core.scene import Scene
from vifbench.families.touch_in_order import generate_test_case
from vifbench.families.touch_in_order import generator as gen
from vifbench.families.touch_in_order import split as touch_split


@pytest.fixture
def hard(monkeypatch):
    monkeypatch.setenv("VIF_TOUCH_LEVEL", "hard")

    def set_split(value):
        monkeypatch.setenv("VIF_TOUCH_SPLIT", value)
    return set_split


def _positions(scene):
    return {str(s["id"]): np.asarray(p["xy"], float) for s, p in scene.parts}


def _check_common(tc):
    test = tc.test_scene
    kinds = {s["toy"] for s, _ in test.parts}
    scales = {s["scale"] for s, _ in test.parts}
    assert len(kinds) == 1 and len(scales) == 1
    assert gen.HARD_COUNT[0] <= len(test.parts) <= gen.HARD_COUNT[1]
    pos = _positions(test)
    for a, b in itertools.combinations(pos.values(), 2):
        assert np.linalg.norm(a - b) >= gen.HARD_MIN_SPACING - 1e-9
    assert all(gen.in_reach_region(v, x_min=gen.HARD_BOX[0], x_max=gen.HARD_BOX[1], y_max=gen.HARD_BOX[2]) for v in pos.values())
    selections = {tuple(t.mission["selection"]) for t in tc.tasks}
    orders = [tuple(t.mission["order"]) for t in tc.tasks]
    assert len(selections) == 1 and len(set(orders)) == 3
    assert 3 <= len(orders[0]) <= 5 and all(set(o) == set(orders[0]) for o in orders)
    for task in tc.tasks:
        assert task.mission["level"] == "hard"
        inst = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
        # 2026-10-24 (revises for hard): the video shows ONE other kind
        vkinds = {s["toy"] for s, _ in inst.parts}
        assert len(vkinds) == 1 and vkinds.isdisjoint(kinds)
        assert vkinds == {task.mission["video_toy_kind"]} and kinds == {task.mission["toy_kind"]}
        assert len({s["scale"] for s, _ in inst.parts}) == 1
        ipos = _positions(inst)
        assert set(ipos) == set(pos)
        for pid in pos:
            assert np.linalg.norm(ipos[pid] - pos[pid]) <= gen.HARD_JITTER_M + 1e-9
            nearest = min(pos, key=lambda q: np.linalg.norm(ipos[pid] - pos[q]))
            assert nearest == pid
        spec = task.instruction_spec
        assert spec["technical_language_text"] and spec["structured_language_text"]
        plain = spec["ordinary_language_text"]
        assert plain  # the camera-view sentence is optional (None when that view cannot describe it)
        # plain speech: no numbers, coordinates, zones or counting formulas
        assert not re.search(r"\d", plain)
        for word in ("area", "counting", "zone", "row", "column", "metre"):
            assert word not in plain, (word, plain)
    return kinds.pop(), pos, orders


@pytest.mark.parametrize("seed", [10000, 10001, 10123, 10599])
def test_hard_train(hard, seed):
    hard("train")
    tc = generate_test_case(seed, "a1.b1.c1.d2")
    kind, pos, orders = _check_common(tc)
    assert kind in touch_split.seen_toys()
    assert tc.tasks[0].mission["video_toy_kind"] in touch_split.seen_toys()
    for order in orders:
        assert not touch_split.hard_reserved_in(order, pos)
    texts = {t.instruction_spec["text"] for t in tc.tasks}
    assert len(texts) == 3 and all(t and t == s.instruction_spec["ordinary_language_text"]
                                   for t, s in zip([x.instruction_spec["text"] for x in tc.tasks], tc.tasks))
    video = generate_test_case(seed, "a1.b1.c2.d2")
    assert all(t.instruction_spec["text"] is None for t in video.tasks)
    assert video.test_scene.uid == tc.test_scene.uid


@pytest.mark.parametrize("seed", [12000, 12017, 12049, 12001, 12002])
def test_hard_heldout_mission_orders_use_a_reserved_transition(hard, seed):
    hard("heldout_mission")
    tc = generate_test_case(seed, "a1.b1.c2.d2")
    kind, pos, orders = _check_common(tc)
    assert all(touch_split.hard_reserved_in(order, pos) for order in orders)
    _check_unseen_kinds(tc, seed)


@pytest.mark.parametrize("seed", [11000, 11031, 11002])
def test_hard_heldout_scene_keeps_the_training_mission(hard, seed):
    hard("heldout_scene")
    tc = generate_test_case(seed, "a1.b1.c1.d2")
    kind, pos, orders = _check_common(tc)
    _check_unseen_kinds(tc, seed)
    source = tc.tasks[0].mission["heldout_scene_source_seed"]
    hard("train")
    src = generate_test_case(source, "a1.b1.c1.d2")
    src_pos = _positions(src.test_scene)
    assert sorted(orders) == sorted(tuple(t.mission["order"]) for t in src.tasks)
    for pid in orders[0]:
        assert np.array_equal(pos[pid], src_pos[pid])
    others = set(pos) - set(orders[0])
    assert others and tc.test_scene.uid != src.test_scene.uid


def _check_unseen_kinds(tc, seed):
    held = touch_split.held_out_toys()
    m = tc.tasks[0].mission
    config = gen.HARD_KIND_CONFIGS[seed % 3]
    assert m["kind_config"] == config
    assert (m["toy_kind"] in held) == (config != "unseen_video")
    assert (m["video_toy_kind"] in held) == (config != "unseen_test")


def test_reserved_transitions_pinned():
    reserved = touch_split.hard_reserved_transitions()
    assert len(reserved) == touch_split.HARD_RESERVED_COUNT
    assert all(a != b and 0 <= a < 9 and 0 <= b < 9 for a, b in reserved)


def test_easy_unchanged_without_level(monkeypatch):
    monkeypatch.delenv("VIF_TOUCH_LEVEL", raising=False)
    monkeypatch.setenv("VIF_TOUCH_SPLIT", "train")
    tc = generate_test_case(10000, "a1.b1.c1.d2")
    assert len({s["toy"] for s, _ in tc.test_scene.parts}) == len(tc.test_scene.parts)
    assert "level" not in tc.tasks[0].mission


def test_hard_rejects_non_mainline_cells(hard):
    hard("train")
    with pytest.raises(ValueError):
        generate_test_case(10000, "a1.b1.c4c.d2")

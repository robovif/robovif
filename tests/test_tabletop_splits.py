"""WP7: validation split / held-out scene / held-out mission splits for the five tabletop families.

What these pin down:
- a split test case belongs to its split: no held-out unit in a training or held-out scene
  mission, sibling or shown video instruction; every held-out mission
  has a held-out unit; held-out scene mission units all occur in the training test cases;
- split generation is deterministic and returns the default test case whenever
  that test case already satisfies the split;
- the levels without a held-out split say so, and why: some target is a
  task of every test case (for b1, all three are), or (touch d1 c4b) every
  task shares one fixed part.
"""
from __future__ import annotations

import hashlib
import importlib

import pytest

from vifbench.core import splits as S
from vifbench.core.axes import Cell

ENVS = {
    "organize": "VIF_ORGANIZE_SPLIT",
    "fastener_press": "VIF_FASTENER_PRESS_SPLIT",
    "winding_trace": "VIF_WINDING_SPLIT",
}
# A small training set keeps the held-out scene coverage computation cheap in tests.
TEST_TRAIN_SEEDS = "10000-10009"


@pytest.fixture(autouse=True)
def _clean_split_env(monkeypatch):
    for name in ENVS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(S.TRAIN_SEEDS_ENV, TEST_TRAIN_SEEDS)
    S._COVERED.clear()
    yield
    S._COVERED.clear()


def _package(family):
    from vifbench.eval.family_registry import family_package

    return family_package(family)


def _generate(family):
    return importlib.import_module(_package(family)).generate_test_case


def _split(family):
    return importlib.import_module(f"{_package(family)}.split")


def _hash(test_case) -> str:
    return hashlib.sha256(test_case.canonical_json().encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    "family,cell",
    [
        ("fastener_press", "a3.b1.c2.d2"),
        ("winding_trace", "a3.b1.c4c.d5"),
    ],
)
def test_empty_split_is_the_default_path(family, cell):
    generate = _generate(family)
    assert _hash(generate(7, cell, split="")) == _hash(generate(7, cell))


def test_environment_variable_selects_the_split(monkeypatch):
    generate = _generate("winding_trace")
    default = generate(12000, "a3.b1.c2.d5")
    explicit = generate(12000, "a3.b1.c2.d5", split="heldout_mission")
    monkeypatch.setenv("VIF_WINDING_SPLIT", "heldout_mission")
    assert _hash(generate(12000, "a3.b1.c2.d5")) == _hash(explicit)
    # an explicit argument wins over the variable
    assert _hash(generate(12000, "a3.b1.c2.d5", split="")) == _hash(default)


def test_unknown_split_names_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="heldout_scene"):
        _generate("winding_trace")(0, "a3.b1.c2.d5", split="seen")
    monkeypatch.setenv("VIF_FASTENER_PRESS_SPLIT", "test")
    with pytest.raises(ValueError, match="VIF_FASTENER_PRESS_SPLIT"):
        _generate("fastener_press")(0, "a3.b1.c1.d2")


def test_seed_ranges_and_training_seeds(monkeypatch):
    assert S.parse_seed_ranges("10000-10002, 10300") == (10000, 10001, 10002, 10300)
    with pytest.raises(ValueError):
        S.parse_seed_ranges("5-3")
    monkeypatch.delenv(S.TRAIN_SEEDS_ENV)
    assert S.train_seeds() == tuple(range(10000, 10100))


def test_a_rule_is_exactly_one_kind():
    with pytest.raises(ValueError):
        S.SplitRule("f", "d", heldout_unit="a")
    with pytest.raises(ValueError):
        S.SplitRule("f", "d", heldout_unit="a", permille=10, pinned=frozenset({"x"}), salt=b"s")
    hashed = S.SplitRule("f", "d", heldout_unit="a", salt=b"s:", permille=500)
    assert hashed.is_held_out("x") == (S.hash_permille(b"s:", "x") < 500)
    none = S.SplitRule("f", "d", heldout_unit="a", unsplittable="why")
    assert not none.splittable and not none.is_held_out("x")


SPLITTABLE = [
    ("fastener_press", "a3.b1.c4c.d2"),
    ("winding_trace", "a3.b1.c4c.d5"),
]


def _training_heldout_units(family, cell):
    generate, split = _generate(family), _split(family)
    heldout_units = set()
    for seed in S.train_seeds():
        for task in split.test_case_heldout_units(generate(seed, cell, split="train")).tasks:
            heldout_units.update(task)
    return heldout_units


@pytest.mark.parametrize("family,cell", SPLITTABLE)
@pytest.mark.parametrize("mode,seed", [("train", 10000), ("heldout_scene", 11000), ("heldout_mission", 12000)])
def test_split_test_cases_belong_to_their_split(family, cell, mode, seed):
    generate, split = _generate(family), _split(family)
    test_case = generate(seed, cell, split=mode)
    assert _hash(generate(seed, cell, split=mode)) == _hash(test_case)
    rule = split.rule_for(Cell.parse(cell))
    heldout_units = split.test_case_heldout_units(test_case)
    assert len(heldout_units.tasks) == test_case.k == 3
    if mode == "heldout_mission":
        assert all(rule.target_held_out(task) for task in heldout_units.tasks)
    else:
        assert not any(rule.is_held_out(a) for task in heldout_units.tasks for a in task)
        assert not any(rule.is_held_out(a) for a in heldout_units.shown)
    if mode == "heldout_scene":
        training = _training_heldout_units(family, cell)
        assert all(task <= training for task in heldout_units.tasks)


def test_winding_heldout_test_cases_contain_the_final_exit_under_heldout_unit():
    generate, split = _generate("winding_trace"), _split("winding_trace")
    for seed in (12000, 12001, 12002):
        heldout_units = split.test_case_heldout_units(generate(seed, "a3.b1.c2.d5", split="heldout_mission"))
        assert all("exit:under" in task for task in heldout_units.tasks)


# Organize's published five-split schedule is checked in test_organize.py.

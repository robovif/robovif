"""Unit tests for core split-rule and seed-range helpers in ``vifbench.core.splits``."""
from __future__ import annotations

import pytest

from vifbench.core import splits as S

TEST_TRAIN_SEEDS = "10000-10009"


@pytest.fixture(autouse=True)
def _clean_split_env(monkeypatch):
    monkeypatch.setenv(S.TRAIN_SEEDS_ENV, TEST_TRAIN_SEEDS)
    S._COVERED.clear()
    yield
    S._COVERED.clear()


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

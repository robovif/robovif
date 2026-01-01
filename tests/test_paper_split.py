"""exact trained-mission reuse and sampled held-out goals."""
import json
import os

import pytest

from vifbench.core.scene import canonical_json
from vifbench.families.paper_cut import placement
from vifbench.families.paper_cut.generator import generate_test_case

BANK = os.path.join(os.path.dirname(placement.__file__), placement.TRAIN_ARRANGEMENTS_FILE)


def _mission(test_case):
    return [m.mission["placements"] for m in test_case.tasks]


def _rows():
    return json.load(open(BANK))["rows"]


def test_bank_shape():
    rows = _rows()
    assert placement.SEEN_RADIUS_M == 0.02
    assert len(rows["easy"]) == 300 and len(rows["hard"]) == 300
    assert all(len(a) == 2 for a in rows["easy"]) and all(len(a) == 4 for a in rows["hard"])


@pytest.mark.parametrize("profile", ["easy", "hard"])
def test_default_is_training_safe_and_empty_equals_unset(monkeypatch, profile):
    monkeypatch.delenv("VIF_PAPER_SPLIT", raising=False)
    a = generate_test_case(12000, "a1.b1.c1.d3", profile)
    monkeypatch.setenv("VIF_PAPER_SPLIT", "")
    b = generate_test_case(12000, "a1.b1.c1.d3", profile)
    assert canonical_json(_mission(a)) == canonical_json(_mission(b))
    assert placement.arrangement_filter("") is placement.is_seen_arrangement
    assert all(placement.nearest_train_distance(p) == 0.0 for p in _mission(a))


@pytest.mark.parametrize("row", ["easy", "hard"])
def test_training_arrangements_are_seen_and_boundary(row):
    arr = _rows()[row][0]
    assert placement.is_seen_arrangement(arr)
    assert placement.nearest_train_distance(arr) == 0.0
    # shift ONE cutout: membership flips exactly at the radius (max over cutouts)
    key = sorted(arr)[0]
    for dx, seen in ((0.019, True), (0.021, False)):
        moved = dict(arr)
        moved[key] = [arr[key][0] + dx, arr[key][1]]
        d = placement.nearest_train_distance(moved)
        if seen:
            assert placement.is_seen_arrangement(moved)
        else:
            # far from THIS episode; seen only if another episode is close
            assert placement.is_seen_arrangement(moved) == (d <= 0.02)
    far = {k: [9.0, 9.0] for k in arr}
    assert placement.is_heldout_arrangement(far)


@pytest.mark.parametrize("profile", ["easy", "hard"])
def test_heldout_membership_deterministic(monkeypatch, profile):
    monkeypatch.setenv("VIF_PAPER_SPLIT", "heldout_mission")
    g1 = generate_test_case(12000, "a1.b1.c2.d3", profile)
    g2 = generate_test_case(12000, "a1.b1.c2.d3", profile)
    assert canonical_json(_mission(g1)) == canonical_json(_mission(g2))
    assert all(placement.nearest_train_distance(p) > 0.02 for p in _mission(g1))


@pytest.mark.parametrize("profile", ["easy", "hard"])
@pytest.mark.parametrize("mode", ["train", "validation", "heldout_scene"])
def test_trained_mission_reuse(monkeypatch, profile, mode):
    monkeypatch.setenv("VIF_PAPER_SPLIT", mode)
    g = generate_test_case(14000, "a1.b1.c2.d3", profile)
    assert all(placement.nearest_train_distance(p) == 0.0 for p in _mission(g))


def test_bad_mode_rejected(monkeypatch):
    monkeypatch.setenv("VIF_PAPER_SPLIT", "nope")
    with pytest.raises(ValueError):
        placement.split_mode()


def test_success_neighbourhood_boundary(monkeypatch):
    """A held-out mission must be outside every complete training mission."""
    import numpy as np

    monkeypatch.setattr(placement, "_train_bank", lambda ids: np.zeros((1, len(ids), 2)))
    at_limit = {"doily6": [0.02, 0.0], "doily12": [0.0, 0.0]}
    outside = {"doily6": [0.020001, 0.0], "doily12": [0.0, 0.0]}
    assert placement.is_seen_arrangement(at_limit)
    assert not placement.is_heldout_arrangement(at_limit)
    assert placement.is_heldout_arrangement(outside)

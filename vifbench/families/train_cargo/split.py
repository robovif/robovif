"""Published schedules and physical training exclusions."""
from __future__ import annotations
import copy
from functools import lru_cache
import json
import os
from pathlib import Path
from .design import heldout, validate, HELDOUT_PAIRS, COLORS, CRATE, support_unit

SCHEDULES = dict(
    train="training_cases",
    validation="validation_cases",
    heldout_scene="heldout_scene_cases",
    heldout_mission="heldout_mission_cases",
    unseen_combination="unseen_combination_cases",
)
STARTS = dict(
    train=10000,
    validation=10600,
    heldout_scene=20000,
    heldout_mission=30000,
    unseen_combination=40000,
)


@lru_cache(None)
def _allocation():
    return json.loads(
        (Path(__file__).parent / "allocations" / "train_cargo.json").read_text()
    )


def allocation():
    return copy.deepcopy(_allocation())


SPARE_SEEDS = 5


def mode(seed, split=None):
    explicit = split or os.environ.get("VIF_TRAIN_CARGO_SPLIT")
    if explicit:
        if explicit not in SCHEDULES:
            raise ValueError(f"unknown train_cargo split: {explicit!r}")
        return explicit
    for name, start in STARTS.items():
        count = 600 if name == "train" else (30 if name == "validation" else 50) + SPARE_SEEDS
        if start <= seed < start + count:
            return name
    raise ValueError(
        "scene seed must be in a published split range, or pass split explicitly"
    )


def case(seed, split=None):
    name = mode(seed, split)
    data = _allocation()
    field = SCHEDULES[name]
    schedule = data[field]
    if not schedule:
        raise ValueError(f"train_cargo has no {name} split")
    index = int(seed) - STARTS[name]
    if 0 <= index < len(schedule):
        entry = copy.deepcopy(schedule[index])
    elif name != "train":
        spares = data.get("spare_cases", {}).get(field, [])
        spare_idx = index - len(schedule)
        if not 0 <= spare_idx < len(spares):
            raise ValueError(f"seed {seed} outside published {name} range")
        entry = copy.deepcopy(spares[spare_idx])
    else:
        raise ValueError(f"seed {seed} outside published {name} range")
    assert entry["seed"] == seed and len(entry["missions"]) == 3
    assert all(
        heldout(p) == (name == "heldout_mission")
        for p in entry["missions"]
    )
    return name, entry["missions"]


def assert_training_mission(parameters):
    validate(parameters)
    if heldout(parameters):
        raise AssertionError("held-out direct-support unit in training episode or video instruction")

def assert_training_rollout(frames):
    """Check every native interval, including a transient reserved support."""
    for frame in frames:
        for event in frame.get("support_events",[]):
            if (event["lower"],event["upper"]) in HELDOUT_PAIRS:
                raise AssertionError("held-out native support witness in training")
        if "support_events" in frame:
            continue
        from scipy.spatial.transform import Rotation
        import numpy as np
        poses=frame["poses"]
        def centre(pid):
            q=poses[pid].get("quat",[1.,0.,0.,0.])
            rotation=Rotation.from_quat([*q[1:],q[0]]).as_matrix()
            return np.asarray(poses[pid]["xyz"])+rotation@np.array([0.,0.,CRATE[2]/2])
        for c in frame.get("interval_contacts",frame["contacts"]):
            a,b=c["a"],c["b"]
            if a not in COLORS or b not in COLORS:
                continue
            pair=support_unit(a,b,centre(a),centre(b),c["xyz"],c["normal"],c["force"])
            if pair in HELDOUT_PAIRS:
                raise AssertionError("held-out direct support in training")

"""Published finite schedules, independent of scene sampling.

The JSON schedules preserve the exact review allocations, translating the
historical bridge/castle identity spelling 'sage' into the displayed 'green'.
"""

from __future__ import annotations
import copy
from functools import lru_cache
import json
import math
import os
from pathlib import Path

from .design import MISSION_TYPES, heldout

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
def _allocation(mission_type):
    if mission_type not in MISSION_TYPES:
        raise ValueError(mission_type)
    return json.loads(
        (Path(__file__).parent / "allocations" / f"{mission_type}.json").read_text()
    )


def allocation(mission_type):
    return copy.deepcopy(_allocation(mission_type))


SPARE_SEEDS = 5


def mode(seed, split=None):
    explicit = split or os.environ.get("VIF_BLOCK_BUILD_SPLIT")
    if explicit:
        if explicit not in SCHEDULES:
            raise ValueError(f"unknown block_build split: {explicit!r}")
        return explicit
    for name, start in STARTS.items():
        count = 600 if name == "train" else (30 if name == "validation" else 50) + SPARE_SEEDS
        if start <= seed < start + count:
            return name
    raise ValueError(
        "scene seed must be in a published split range, or pass split explicitly"
    )


def case(seed, mission_type, split=None):
    name = mode(seed, split)
    data = _allocation(mission_type)
    field = SCHEDULES[name]
    schedule = data[field]
    if not schedule:
        raise ValueError(f"{mission_type} has no {name} split")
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
        heldout(mission_type, p) == (name == "heldout_mission")
        for p in entry["missions"]
    )
    return name, entry["missions"]


def assert_training_rollout(mission_type, frames):
    """Reject a training episode or paired video that physically shows a reserve.

    Cargo units are direct vertical supports. Construction units require the
    actual assembled piers/lintel, so adjacency among loose supplies is not a
    mission unit. This supplements the sampler's symbolic mission assertion.
    """
    from .design import COLORS, HELDOUT_PAIRS
    import math

    for frame in frames:
        poses = frame["poses"]
        if mission_type == "bridge":
            import numpy as np
            from scipy.spatial.transform import Rotation
            from .evaluator import _cube_center, _box_center, _pose_close

            def direct_cube_support(contact, beam):
                if (
                    beam not in (contact["a"], contact["b"])
                    or contact["force"] <= 0.005
                    or abs(contact["normal"][2]) <= 0.7
                ):
                    return False
                cube = contact["a"] if contact["b"] == beam else contact["b"]
                if not cube.startswith("cube"):
                    return False
                raw = frame["poses"][beam]
                q = raw["quat"]
                R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                centre = _box_center(raw, 0.016)
                if not _pose_close(
                    raw,
                    centre - [0, 0, 0.008],
                    flat_height=0.016,
                    yaw=False,
                    angle_tol=math.radians(8),
                    per_axis_tilt=True,
                ):
                    return False
                local = R.T @ (np.asarray(contact["xyz"]) - raw["xyz"])
                return (
                    min(abs(local[2]), abs(local[2] - 0.016)) <= 0.001
                    and _cube_center(frame["poses"][cube])[2] < centre[2]
                )

            supports = {
                p: {
                    c["a"] if c["b"] == p else c["b"]
                    for c in frame.get("interval_contacts", frame["contacts"])
                    if direct_cube_support(c, p)
                }
                for p in COLORS
            }
            for a, b in HELDOUT_PAIRS:
                if (
                    len(supports[a]) < 2
                    or len(supports[b]) < 2
                    or not supports[a] & supports[b]
                ):
                    continue
                pa, pb = _box_center(frame["poses"][a], 0.016), _box_center(
                    frame["poses"][b], 0.016
                )
                headings = []
                for name in (a, b):
                    q = poses[name]["quat"]
                    R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                    headings.append(
                        math.remainder(math.atan2(R[1, 0], R[0, 0]), math.pi)
                    )
                heading = sum(headings) / 2
                delta = pb - pa
                local = (
                    np.array(
                        [
                            [math.cos(heading), math.sin(heading)],
                            [-math.sin(heading), math.cos(heading)],
                        ]
                    )
                    @ delta[:2]
                )
                if (
                    abs(heading) <= math.radians(15)
                    and local[0] > 0.05
                    and abs(local[1]) <= 0.012
                    and abs(delta[2]) <= 0.008
                ):
                    raise AssertionError(
                        f"held-out beam pair in training rollout: {a}->{b}"
                    )
        elif mission_type == "castle":
            import numpy as np
            from scipy.spatial.transform import Rotation

            on_lintel = {
                p
                for p in COLORS
                if any(
                    {c["a"], c["b"]} == {p, "lintel"}
                    and c["force"] > 0.005
                    and abs(c["normal"][2]) > 0.7
                    and abs(c["xyz"][2] - poses[p]["xyz"][2]) <= 0.001
                    for c in frame.get("interval_contacts", frame["contacts"])
                )
            }
            for a, b in HELDOUT_PAIRS:
                if a not in on_lintel or b not in on_lintel:
                    continue
                pa, pb = poses[a]["xyz"], poses[b]["xyz"]
                q = poses["lintel"]["quat"]
                R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                heading = math.remainder(math.atan2(R[1, 0], R[0, 0]), math.pi)
                delta = np.asarray(pa) - pb
                local = (
                    np.array(
                        [
                            [math.cos(heading), math.sin(heading)],
                            [-math.sin(heading), math.cos(heading)],
                        ]
                    )
                    @ delta[:2]
                )
                if (
                    abs(heading) <= math.radians(15)
                    and abs(local[0] - 0.096) <= 0.012
                    and abs(local[1]) <= 0.012
                    and abs(delta[2]) <= 0.008
                ):
                    raise AssertionError(
                        f"held-out left/middle battlements in training rollout: {a}->{b}"
                    )

"""Published schedules, with held-out receptacles.

Only poses are sampled. Mission identity never depends on pose or seed.
"""

from functools import lru_cache
import json
import os
from pathlib import Path

MISSION_TYPES = ("copy_placement", "desk_zones")
SEED_RANGES = {
    "train": (10000, 600),
    "validation": (10600, 30),
    "heldout_scene": (20000, 50),
    "unseen_combinations": (30000, 50),
    "heldout_mission": (40000, 50),
}
SPARE_SEEDS = 5
COPY_HOLD = frozenset(("pear", "banana", "hammer", "strawberry", "grapes"))
COPY_RECEPTACLES = ("shallow_bowl", "wooden_tray", "ceramic_plate", "cork_coaster")
COPY_RECEPTACLE_HOLD = frozenset(("fabric_placemat", "wooden_cutting_board"))
DESK_HOLD = frozenset(
    (
        ("marker", "rear"),
        ("glue_stick", "rear"),
        ("tape", "left"),
        ("sharpener", "right"),
        ("paintbrush", "front"),
    )
)
DESK_POOL = (
    "marker",
    "eraser",
    "stapler",
    "mug",
    "glue_stick",
    "tape",
    "sharpener",
    "paintbrush",
    "screwdriver",
    "wrench",
)
@lru_cache(maxsize=1)
def allocation():
    return json.loads(Path(__file__).with_name("allocation.json").read_text())


def copy_mission_space():
    """Symbolic missions: choose four objects, four kinds, then a bijection.

    The published held-out test pool requires a new receptacle. Object-only
    held-out missions with the four seen receptacles remain valid symbolic
    missions, but are not sampled in that test pool.
    """
    from math import comb, factorial
    from .household import NAMES

    objects = comb(len(NAMES), 4)
    eligible = comb(len(set(NAMES) - COPY_HOLD), 4) * factorial(4)
    new_sets = comb(len(COPY_RECEPTACLES) + len(COPY_RECEPTACLE_HOLD), 4) - 1
    return dict(total=objects * (new_sets + 1) * factorial(4),
                training_eligible=eligible,
                heldout=objects * (new_sets + 1) * factorial(4) - eligible,
                heldout_receptacle_pool=objects * new_sets * factorial(4),
                object_only_heldout=objects * factorial(4) - eligible)


def heldout_units(mission):
    a = mission["assignment"]
    units = {"object:" + n for n in a if n in COPY_HOLD}
    if mission["mission_type"] == "copy_placement":
        units |= {"receptacle:" + n for n in a.values() if n in COPY_RECEPTACLE_HOLD}
    if mission["mission_type"] == "desk_zones":
        units |= {"pair:" + n + ">" + z for n, z in a.items() if (n, z) in DESK_HOLD}
    return frozenset(units)


def schedule_row(mission_type, seed, split=None):
    if mission_type not in MISSION_TYPES:
        raise ValueError(f"unknown organize mission type {mission_type!r}")
    split = split or os.environ.get("VIF_ORGANIZE_SPLIT")
    if split is None:
        split = next(
            (
                s
                for s, (start, n) in SEED_RANGES.items()
                if start <= seed < start + n + (SPARE_SEEDS if s != "train" else 0)
            ),
            None,
        )
    if split not in SEED_RANGES:
        raise ValueError("use a published organize seed and split")
    start, n = SEED_RANGES[split]
    limit = n + (SPARE_SEEDS if split != "train" else 0)
    if not start <= seed < start + limit:
        raise ValueError(f"{split} seeds are {start}..{start+limit-1}")
    key = "training" if split == "train" else split
    data = allocation()[mission_type]
    if seed < start + n:
        row = data[key][seed - start]
    else:
        spares = data.get("spares", {}).get(key, [])
        spare_idx = seed - (start + n)
        if not 0 <= spare_idx < len(spares):
            raise ValueError(f"{split} seeds are {start}..{start+n-1}")
        row = spares[spare_idx]
    missions = []
    for raw in row["missions"]:
        if mission_type == "copy_placement":
            receptacles = row.get("receptacle_kinds", COPY_RECEPTACLES)
            assert len(receptacles) == len(set(receptacles)) == 4
            assert set(receptacles) <= set(COPY_RECEPTACLES) | COPY_RECEPTACLE_HOLD
            assert bool(set(receptacles) & COPY_RECEPTACLE_HOLD) == (split == "heldout_mission")
            assignment = {
                n: receptacles[i]
                for n, i in raw
            }
        elif mission_type == "desk_zones":
            assignment = dict(raw)
        mission = dict(
            family="organize",
            mission_type=mission_type,
            selection=sorted(assignment),
            assignment=assignment,
        )
        if split != "heldout_mission":
            assert not heldout_units(mission), (split, mission)
        else:
            assert heldout_units(mission)
        missions.append(mission)
    return split, row, missions


def training_rollout_violations(scene, states):
    """Held-out units must not be shown accidentally during a training rollout.

    A carried object above a zone is not a placement. Read containment near
    the support plane, including partial arrangements, independently of the
    declared final mission. No event or intended assignment is trusted.
    """
    import numpy as np
    from .geometry import object_bounds

    violations = set()
    if set(scene.part_ids()) & COPY_HOLD:
        violations |= {"object:" + n for n in set(scene.part_ids()) & COPY_HOLD}
    kind = scene.table["mission_type"]
    violations |= {"receptacle:" + f["id"] for f in scene.table["fixtures"]
                   if f["id"] in COPY_RECEPTACLE_HOLD
                   or f.get("style", {}).get("kind") in COPY_RECEPTACLE_HOLD}
    if kind == "copy_placement":
        return sorted(violations)
    fixtures = {f["id"]: f for f in scene.table["fixtures"]}
    for state in states:
        placements = {}
        for ob in state.get("objects", []):
            lo, hi = object_bounds(ob, kind)
            if kind == "desk_zones":
                if abs(lo[2] - 0.003) > 0.002:
                    continue
                local_bounds_by_origin = {}
                for zone, f in fixtures.items():
                    origin_key = tuple(f["origin"])
                    if origin_key not in local_bounds_by_origin:
                        local_bounds_by_origin[origin_key] = object_bounds(
                            ob, kind, [*f["origin"], 0], np.diag([-1.0, -1.0, 1.0])
                        )
                    a, b = local_bounds_by_origin[origin_key]
                    x0, x1, y0, y1 = f["rect"]
                    if (
                        abs(lo[2] - 0.003) <= 0.002
                        and min(a[0] - x0, x1 - b[0], a[1] - y0, y1 - b[1]) >= -1e-9
                    ):
                        if (ob["id"], zone) in DESK_HOLD:
                            violations.add("pair:" + ob["id"] + ">" + zone)
    return sorted(violations)

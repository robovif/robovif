from __future__ import annotations

"""Historical cell-split audit helpers, retained for archived data only.

Current explicit split modes use continuous.py: sampled continuous held-out
goals outside every training success region, exact trained-goal reuse for
validation and held-out scenes. No hash cell defines a current held-out unit.
The functions below reproduce the historical partition and must not select
new training or evaluation missions.

Historical instruction-level split (2026-09-21):

WHY.  Like box_modules and like bookcase_shelves v2, desk_lamp's "held out"
was only a seed convention (in-dist from 10000, held out from 12000), and a
seed range does not partition the instruction space.  Measured on the
recorded bank goalbank_head.json (1458 test_cases, K=3):

    156 of 166 distinct held-out goal bins (94.0%) also occur in the
    training-range seeds; 170 of 180 held-out goal instances (94.4%).

WHAT THE INSTRUCTION IS.  A desk_lamp goal is a QUANTISED head pose --
meta["quant"] buckets azimuth / elevation / height (15 deg, 10 deg, 50 mm on
the hard row; 15 deg, 5 deg, 25 mm on the easy row).  The bin, not the
continuous achieved pose, is what the text names, so the bin is the
instruction and the split partitions the bin lattice.

PARAMETERISED, NOT A PINNED BIN LIST.  The partition is a deterministic
function of the INTEGER BIN INDEX triple (azimuth/q_az, elevation/q_el,
height/q_h):

    held out  <=>  blake2b(index triple, salt) mod 1000 < permille(row)

Stable, reproducible in any process without loading a bank, and it survives
re-quantisation.

------------------------------------------------------------------------
2026-09-21, SECOND CUT.  The first cut held out permille=167 for both rows
and then filtered the TRAINING bank BY WHOLE TEST CASE -- a test_case survived only
if all three of its tasks were train-side.  That threw away 45% of the
hard test_cases and 35% of the easy ones to hold out 18% of the instructions.
This was rejected: too much was thrown away. The held-out part should be
split off first and kept small, training searched within the training side and
testing within the test side.

So, in this cut:

  * the held-out fraction is SMALL and per row -- 20 permille on the hard
    row, 40 on the easy one.  Both are strict subsets of the old 167, so
    nothing that was train-side last night became held out;
  * TRAINING is filtered TASK-LEVEL: an episode trains iff its OWN goal
    bin is train-side.  Training samples are independent (frames +
    instruction + trajectory); test_case structure only matters at evaluation.
    Kept: 98.3% of recorded hard episodes, 96.6% of easy, against 55%/65%;
  * EVALUATION test_cases are formed by REGROUPING tasks within each side
    (``regroup``), from tasks already recorded.  No rejection recording,
    no new oracle rollouts.  Both sides go through the SAME acceptance
    contract (distinct goal bins + ordered-pair ``head_distinguishable`` at
    ``HEAD_SEP_TAU``, the row's own tau/d0), which is what makes the
    in-distribution and held-out numbers comparable.

REGROUPING IS LEGITIMATE BECAUSE THE ACHIEVED POSE DOES NOT DEPEND ON THE
SCENE DRAW.  Measured, not assumed, on both rows: replaying one commanded
pose in six different scene draws moves the achieved joint vector by
0.000000 deg (hard row, n=150 ordered pairs, 30 poses x 6 scenes; quantised
bin changes 0/150; same-scene repeats 0.000000 deg over n=30) and by
0.000 mm / 0.000 deg on the easy row (n=72 across draws, n=48 repeats,
measured 2026-09-20).  A task may therefore be scored under a scene it
was not recorded under.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

# Pinned so the partition is reproducible and auditable.
HELD_OUT_SALT = b"vifbench-desk_lamp-holdout-20260921"

# Per difficulty row, chosen as the SMALLEST fraction that still yields a
# comfortable held-out evaluation set (>= 20 formable test cases) out of the
# tasks already recorded; measured in build_lamp_split_banks_v2.py.
#   hard: 20 permille -> 27 formable test cases / 28 bins, 98.3% of episodes kept
#   easy: 40 permille -> 24 formable test cases / 16 bins, 96.6% of episodes kept
# Both are subsets of the superseded 167.
HELD_OUT_PERMILLE_BY_PROFILE = {"base": 20, "easy": 40}

# Kept as the module-level name older callers import; it is the hard row's.
HELD_OUT_PERMILLE = HELD_OUT_PERMILLE_BY_PROFILE["base"]

# The first cut's fraction.  Retained ONLY so an artefact written last night
# can be re-audited on the predicate it was actually built with.
HELD_OUT_PERMILLE_V1 = 167

SPLIT_ENV = "VIF_LAMP_SPLIT"

QUANT_KEYS = ("azimuth_deg", "elevation_deg", "height_mm")


def held_out_permille(profile: str | None = None) -> int:
    """The row's held-out fraction in permille."""

    key = "base" if profile in (None, "", "base") else str(profile)
    if key not in HELD_OUT_PERMILLE_BY_PROFILE:
        raise ValueError(f"unknown desk_lamp profile: {profile!r}")
    return int(HELD_OUT_PERMILLE_BY_PROFILE[key])


def bin_index(goal_head: dict[str, float], quant: dict[str, float]) -> tuple[int, ...]:
    """The integer lattice coordinates of a goal under the bank's own
    quantisation.  Rounded, not floored: the recorded goal_head values are
    already on the lattice, and rounding is stable against float noise."""

    return tuple(int(round(float(goal_head[k]) / float(quant[k]))) for k in QUANT_KEYS)


def bin_permille(goal_head: dict[str, float], quant: dict[str, float]) -> int:
    """The bin's position in the 0..999 hash lattice.  Exposed so an audit
    can check subset relations between two thresholds without rehashing."""

    key = ",".join(str(i) for i in bin_index(goal_head, quant)).encode()
    digest = hashlib.blake2b(key, salt=HELD_OUT_SALT[:16], digest_size=8).digest()
    return int.from_bytes(digest, "big") % 1000


def is_held_out(
    goal_head: dict[str, float],
    quant: dict[str, float],
    profile: str | None = None,
    permille: int | None = None,
) -> bool:
    """True if this goal bin belongs to the held-out side of the partition."""

    cut = held_out_permille(profile) if permille is None else int(permille)
    return bin_permille(goal_head, quant) < cut


def task_side(
    goal_head: dict[str, float],
    quant: dict[str, float],
    profile: str | None = None,
    permille: int | None = None,
) -> str:
    """'train' or 'heldout_mission' for ONE task, on its own goal.  This is the
    unit the training filter uses: an episode is a task, not a test case."""

    return "heldout_mission" if is_held_out(goal_head, quant, profile, permille) else "train"


def goal_allowed(
    goal_head: dict[str, float],
    quant: dict[str, float],
    mode: str,
    profile: str | None = None,
    permille: int | None = None,
) -> bool:
    """Acceptance predicate for a single goal against a wanted side."""

    if mode == "":
        return True
    held = is_held_out(goal_head, quant, profile, permille)
    return held if mode == "heldout_mission" else not held


def split_mode() -> str:
    """Current split; an unset or empty value safely defaults to training."""

    mode = os.environ.get(SPLIT_ENV, "").strip().lower() or "train"
    if mode not in ("train", "validation", "heldout_scene", "heldout_mission"):
        raise ValueError(f"unsupported {SPLIT_ENV}: {mode!r}")
    return mode


def test_case_side(
    test_case: dict[str, Any],
    quant: dict[str, float],
    profile: str | None = None,
    permille: int | None = None,
) -> str | None:
    """'train', 'heldout_mission', or None when a test case straddles the partition."""

    sides = {
        is_held_out(m["goal_head"], quant, profile, permille)
        for m in test_case["tasks"]
    }
    if len(sides) != 1:
        return None
    return "heldout_mission" if sides.pop() else "train"


def filter_bank(
    bank: dict[str, Any],
    mode: str,
    profile: str | None = None,
    permille: int | None = None,
) -> dict[str, Any]:
    """The sub-bank whose test cases lie ENTIRELY on ``mode``'s side, at the
    ORIGINAL seeds.  With the small permille this is no longer the wasteful
    operation it was at 167, and it is the only form that keeps a test case's
    seed -> scene -> recorded-video_instruction identity intact, so it is what
    the in-distribution evaluation window should be drawn from.  It is NOT
    how the training set is selected any more (see task_side)."""

    quant = bank["meta"]["quant"]
    prof = profile if profile is not None else bank["meta"].get("profile", "base")
    test_cases = {
        k: v
        for k, v in bank["test_cases"].items()
        if test_case_side(v, quant, prof, permille) == mode
    }
    meta = dict(bank["meta"])
    meta["split"] = mode
    meta["split_salt"] = HELD_OUT_SALT.decode()
    meta["split_permille"] = (
        held_out_permille(prof) if permille is None else int(permille)
    )
    meta["split_unit"] = "test_case_intact"
    return {"test_cases": test_cases, "meta": meta}


def write_split_banks(
    src: str | Path,
    out_dir: str | Path,
    profile: str | None = None,
    permille: int | None = None,
) -> dict[str, Path]:
    """Emit <stem>.train.json and <stem>.heldout_mission.json next to each other."""

    src = Path(src)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = json.loads(src.read_text())
    written: dict[str, Path] = {}
    for mode in ("train", "heldout_mission"):
        path = out_dir / f"{src.stem}.{mode}.json"
        path.write_text(json.dumps(filter_bank(bank, mode, profile, permille)))
        written[mode] = path
    return written


# ----------------------------------------------------------------- regroup


def regroup(
    tasks: Sequence[dict[str, Any]],
    profile: str | None = None,
    k: int = 3,
    limit: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Form K-task test cases out of tasks that are ALREADY on one side.

    The acceptance contract is exactly the goal bank's own, re-used rather
    than restated: the K goal bins must be distinct, and for every ordered
    pair (i, j), task i's achieved head pose must be ``head_distinguishable``
    from task j's goal at ``HEAD_SEP_TAU`` under the ROW's tau.  Both sides
    are formed by this same call, which is what makes their numbers
    comparable.

    Deterministic first-fit over ``tasks`` in the order given; each task
    is used at most once.  Repeated BINS across different test cases are
    expected and accepted -- the held-out set needs only a couple of
    instructions, generalisation comes from the scene randomness.

    Each task dict needs "achieved_deg" and "goal_head".
    """

    from .common import head_distinguishable, head_pose

    pool = list(tasks)
    poses = [head_pose(m["achieved_deg"]) for m in pool]
    keys = [json.dumps(m["goal_head"], sort_keys=True) for m in pool]
    used = [False] * len(pool)
    test_cases: list[list[dict[str, Any]]] = []

    def compatible(a: int, b: int) -> bool:
        if keys[a] == keys[b]:
            return False
        ha, axa = poses[a]
        hb, axb = poses[b]
        return head_distinguishable(
            ha, axa, pool[b]["goal_head"], profile
        ) and head_distinguishable(hb, axb, pool[a]["goal_head"], profile)

    for i in range(len(pool)):
        if used[i]:
            continue
        pick = [i]
        for j in range(i + 1, len(pool)):
            if len(pick) == k:
                break
            if used[j]:
                continue
            if all(compatible(j, p) for p in pick):
                pick.append(j)
        if len(pick) == k:
            for p in pick:
                used[p] = True
            test_cases.append([pool[p] for p in pick])
            if limit is not None and len(test_cases) >= limit:
                break
    return test_cases


__all__ = [
    "HELD_OUT_PERMILLE",
    "HELD_OUT_PERMILLE_BY_PROFILE",
    "HELD_OUT_PERMILLE_V1",
    "HELD_OUT_SALT",
    "SPLIT_ENV",
    "bin_index",
    "bin_permille",
    "filter_bank",
    "goal_allowed",
    "test_case_side",
    "held_out_permille",
    "is_held_out",
    "task_side",
    "regroup",
    "split_mode",
    "write_split_banks",
]

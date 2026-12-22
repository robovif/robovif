from __future__ import annotations

"""Toy-identity train / evaluation splits for the touch_in_order vif-full (2026-10-13).

The vif-full mission type is "touch these toys in this order" (d2, b1, K = 3).  A mission
is defined by toy identity -- which toys, in which order -- never by position
(docs/tasks/touch_object.md).  ``VIF_TOUCH_SPLIT`` selects the split, the same
mechanism as VIF_BOOKCASE_SPLIT / VIF_BOX_SPLIT / VIF_LAMP_SPLIT / VIF_PAPER_SPLIT:

  ''        default generator (toys from all 16 designs); not used by the
            vif-full data or the formal rows.
  train     (seen) toys only from the SEEN pool (12 of 16).  The recorded training
            test cases are seeds TRAIN_SEED_START .. +TRAIN_SEED_COUNT-1; the (seen)
            evaluation runs at training seeds (training scenes).
  heldout_scene  a training mission set in a NEW layout: seed s re-uses the toys, selection
            and the three task orders of training test case ``heldout_scene_source_seed(s)``
            (seen toys + seen orders) and draws new positions, yaws, camera and
            instruction scene from seed s.  Evaluation seeds 11000+ (never recorded).
  heldout_mission: toys from all 16 designs, and every test case's pressed set
            (selection) contains at least one HELD-OUT toy; distractors may be
            seen toys.  Evaluation seeds 12000+.

The held-out units is a pinned draw (HELD_OUT_RNG_SEED) over the sorted toy
list, so every process computes the same set.  Training data must contain no
held-out toy anywhere in the scene: the train generator asserts it, and
scripts/touch_vif-full_audit.py re-checks every recorded sidecar.
"""

import itertools
import os
from functools import lru_cache

import numpy as np

SPLIT_ENV = "VIF_TOUCH_SPLIT"
SPLIT_MODES = ("", "train", "heldout_scene", "heldout_mission")
HELD_OUT_RNG_SEED = 20261013
HELD_OUT_COUNT = 4

# Recorded training test cases (clean 10000-10299, DART 10300-10599).  Held-out scene maps its
# seeds onto this range; changing it changes every held-out scene test case.
TRAIN_SEED_START = 10000
TRAIN_SEED_COUNT = 600
HELDOUT_SCENE_SEED_START = 11000
HELDOUT_MISSION_SEED_START = 12000
# multiplier coprime with TRAIN_SEED_COUNT: consecutive held-out scene seeds visit
# training test cases spread over the whole recorded range
_HELDOUT_SCENE_STRIDE = 7919
# Training test cases whose K = 3 tasks are NOT all in the recorded data (a
# task's physical oracle missed, so the recorder did not keep it); held-out scene never
# sources them, so every held-out scene mission set has all three orders in the training data.
# EMPTY since the reach-region layout (2026-10-13, generator.REACH_R_MIN /
# _sample_free_positions): every vif-full toy centre is inside the region the Panda
# oracle reaches, so no test case is unreachable by construction.  The earlier
# 2 x 4 grid lost 10306 task 2 and 10589 task 0 (last press ~33 mm short
# of the far-left column x = -0.18 m, 0.22 m from the Panda base); that
# recording is superseded.  Pin a seed here only if a re-recording audit
# (an audit script) ever finds one incomplete.
INCOMPLETE_TRAIN_SEEDS: frozenset[int] = frozenset()


# ---------------------------------------------------------------- level
# VIF_TOUCH_LEVEL selects the level, orthogonal to VIF_TOUCH_SPLIT (same seed
# ranges and split names for both levels):
#   '' / easy  press in order: distinct toy identities (the default).
#   hard       press by position: 8-15 toys of ONE kind; the instruction scene is
#              the test arrangement up to a small per-toy jitter, same kind.
LEVEL_ENV = "VIF_TOUCH_LEVEL"
LEVEL_MODES = ("", "easy", "hard")
# Hard held-out missions (2026-10-23: an ordered position combination never
# seen in training).  The reach region is cut into 3 x 3 zones (x: near /
# middle / far from the robot; y: robot's right / centre / left); a mission's
# consecutive presses define ordered zone transitions.  A pinned draw of
# HARD_RESERVED_COUNT ordered pairs of distinct zones is reserved: no training,
# validation or held-out-scene mission contains one; every held-out-mission
# mission contains at least one.
HARD_ZONE_X_EDGES = (-0.065, 0.065)            # thirds of the hard box x in [-0.195, 0.195]
HARD_ZONE_Y_EDGES = (-0.155 / 3.0, 0.155 / 3.0)  # thirds of the hard box y in [-0.155, 0.155]
HARD_RESERVED_RNG_SEED = 20261023
HARD_RESERVED_COUNT = 8


def level_mode() -> str:
    mode = os.environ.get(LEVEL_ENV, "").strip().lower()
    if mode not in LEVEL_MODES:
        raise ValueError(f"{LEVEL_ENV} must be one of '', 'easy', 'hard'; got {mode!r}")
    return "hard" if mode == "hard" else ""


def hard_zone(xy) -> int:
    """Zone index 0..8 = 3 * row + column; row 0 near the robot (-x), column 0
    the robot's right (-y)."""
    x, y = float(xy[0]), float(xy[1])
    row = sum(x >= e for e in HARD_ZONE_X_EDGES)
    col = sum(y >= e for e in HARD_ZONE_Y_EDGES)
    return 3 * row + col


@lru_cache(maxsize=None)
def hard_reserved_transitions() -> frozenset[tuple[int, int]]:
    pairs = [p for p in itertools.product(range(9), repeat=2) if p[0] != p[1]]
    rng = np.random.default_rng(HARD_RESERVED_RNG_SEED)
    return frozenset(pairs[int(i)] for i in rng.choice(len(pairs), HARD_RESERVED_COUNT, replace=False))


def hard_order_transitions(order, positions) -> list[tuple[int, int]]:
    zones = [hard_zone(positions[p]) for p in order]
    return list(zip(zones, zones[1:]))


def hard_reserved_in(order, positions) -> list[tuple[int, int]]:
    reserved = hard_reserved_transitions()
    return [t for t in hard_order_transitions(order, positions) if t in reserved]


def split_mode() -> str:
    mode = os.environ.get(SPLIT_ENV, "").strip().lower()
    if mode not in SPLIT_MODES:
        raise ValueError(f"{SPLIT_ENV} must be one of '', 'train', 'heldout_scene', 'heldout_mission'; got {mode!r}")
    return mode


@lru_cache(maxsize=None)
def all_toys() -> tuple[str, ...]:
    from vifbench.envs.toys import TOY_NAMES

    return tuple(sorted(TOY_NAMES))


@lru_cache(maxsize=None)
def held_out_toys() -> frozenset[str]:
    universe = all_toys()
    rng = np.random.default_rng(HELD_OUT_RNG_SEED)
    picked = rng.choice(len(universe), HELD_OUT_COUNT, replace=False)
    return frozenset(universe[int(i)] for i in picked)


@lru_cache(maxsize=None)
def seen_toys() -> tuple[str, ...]:
    held = held_out_toys()
    return tuple(name for name in all_toys() if name not in held)


def heldout_scene_source_seed(seed: int) -> int:
    """The training test case whose mission set a held-out scene seed re-uses in a new layout."""

    for probe in range(TRAIN_SEED_COUNT):
        source = TRAIN_SEED_START + (int(seed) * _HELDOUT_SCENE_STRIDE + probe) % TRAIN_SEED_COUNT
        if source not in INCOMPLETE_TRAIN_SEEDS:
            return source
    raise RuntimeError("no fully recorded training test_case to source a heldout_scene family from")


def provenance() -> dict:
    level = os.environ.get(LEVEL_ENV, "")
    hard = {"hard_reserved_zone_transitions": sorted(list(t) for t in hard_reserved_transitions()),
            "hard_zone_edges": {"x": list(HARD_ZONE_X_EDGES), "y": list(HARD_ZONE_Y_EDGES)},
            "hard_kinds": list(seen_toys())} if level.strip().lower() == "hard" else {}
    return {
        "level_env": LEVEL_ENV,
        "level": level,
        **hard,
        "env": SPLIT_ENV,
        "value": os.environ.get(SPLIT_ENV, ""),
        "held_out_rng_seed": HELD_OUT_RNG_SEED,
        "held_out_toys": sorted(held_out_toys()),
        "seen_toys": list(seen_toys()),
        "train_seeds": [TRAIN_SEED_START, TRAIN_SEED_START + TRAIN_SEED_COUNT - 1],
        "heldout_scene_seed_map": f"source = {TRAIN_SEED_START} + (seed * {_HELDOUT_SCENE_STRIDE} + k) % {TRAIN_SEED_COUNT}, "
                         "smallest k >= 0 whose test_case is fully recorded",
        "incomplete_train_seeds": sorted(INCOMPLETE_TRAIN_SEEDS),
    }


__all__ = [
    "LEVEL_ENV",
    "hard_reserved_in",
    "hard_reserved_transitions",
    "hard_zone",
    "level_mode",
    "HELDOUT_MISSION_SEED_START",
    "HELD_OUT_COUNT",
    "HELD_OUT_RNG_SEED",
    "INCOMPLETE_TRAIN_SEEDS",
    "HELDOUT_SCENE_SEED_START",
    "SPLIT_ENV",
    "SPLIT_MODES",
    "TRAIN_SEED_COUNT",
    "TRAIN_SEED_START",
    "all_toys",
    "held_out_toys",
    "provenance",
    "heldout_scene_source_seed",
    "seen_toys",
    "split_mode",
]

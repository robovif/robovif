from __future__ import annotations

"""Instruction-level train / held-out split for box_modules (2026-09-21).

WHY THIS EXISTS.  bookcase_shelves v2 shipped a "held-out" evaluation whose
unseen instructions had all appeared in training: the split was by SEED, and
seeds do not partition the instruction space -- two disjoint seed ranges draw
from the same goal set and collide almost surely.  Measured on this tree with
the seed convention in use (train 10000-10099, held out 12000-12059, K=3
tasks per test_case):

    box_modules (hard): 82 of 87 distinct held-out target profiles (94.3%)
                        also occur in the training range
    box_modules_easy  : 10 of 10 (100%) -- with |Z| = 10 a seed split cannot
                        possibly be instruction-level

This module is the box_modules answer, following the v3 precedent in
bookcase_shelves.slots (HELD_OUT_SUBSETS + VIF_BOOKCASE_SPLIT).

WHAT IS HELD OUT.  The instruction.  For the v3 rearrange family the text names
exactly one thing -- the TARGET column-height profile. The split partitions
whole target profiles. Instruction and test now share one starting profile
(2026-10-30). That start is scene state and is drawn from the whole
space, so a held-out profile may appear as a training START, never its goal.
The three targets differ from the start and from one another.

The pinned pools remain unchanged: hard has 20 held-out profiles and 81
training profiles; easy has 3 held out and 7 training profiles. Easy's
held-out cases all use the same triple, so that evaluation varies scenes
rather than generalizing across the easy instruction space.

REPRODUCIBILITY.  The held-out tasks are a fixed draw from a pinned rng
seed over the sorted enumeration of the profile space, so every process and
every sweep computes the same set, and the choice is auditable by re-running
held_out_profiles().
"""

import itertools
import os
from functools import lru_cache

import numpy as np

from .common import EASY_GRID, HARD_GRID, Grid, grid_for_profile

# Pinned so the draw is reproducible and auditable .
HELD_OUT_RNG_SEED = 20260921

# Held-out pool size per difficulty row.  See "THE ARITHMETIC" above before
# changing either number; the easy row has a hard floor of 3.
HELD_OUT_SIZES: dict[str, int] = {"hard": 20, "easy": 3}

SPLIT_ENV = "VIF_BOX_SPLIT"


@lru_cache(maxsize=None)
def profile_universe(grid: Grid) -> tuple[tuple[int, ...], ...]:
    """Every legal column-height profile for ``grid``, in sorted order.

    Sorted (not rng order) so the pinned draw below does not depend on how
    itertools happens to enumerate: 101 profiles on the hard grid, 10 on the
    easy one."""

    return tuple(
        sorted(
            h
            for h in itertools.product(range(grid.max_layers + 1), repeat=grid.cols)
            if sum(h) == grid.box_count
        )
    )


@lru_cache(maxsize=None)
def held_out_profiles(profile: str | None = None) -> frozenset[tuple[int, ...]]:
    """The pinned held-out target profiles for one difficulty row."""

    name = "hard" if profile is None else str(profile)
    grid = grid_for_profile(name)
    universe = profile_universe(grid)
    size = HELD_OUT_SIZES[name]
    if size < 3:
        raise ValueError(
            f"box_modules {name} held-out pool of {size} cannot form a test_case: "
            "a test_case needs 3 distinct task targets"
        )
    if size > len(universe) - 3:
        raise ValueError(
            f"box_modules {name} held-out pool of {size} leaves "
            f"{len(universe) - size} train profiles; a test_case consumes 5 distinct"
        )
    rng = np.random.default_rng(HELD_OUT_RNG_SEED)
    picked = rng.choice(len(universe), size, replace=False)
    return frozenset(universe[int(i)] for i in picked)


def split_mode() -> str:
    """'' (default, the whole space -- today's behaviour), 'train' or
    'heldout_mission', selected by VIF_BOX_SPLIT.  Mirrors VIF_BOOKCASE_SPLIT."""

    mode = os.environ.get(SPLIT_ENV, "").strip().lower()
    if mode not in ("", "train", "validation", "heldout_scene", "heldout_mission"):
        raise ValueError(f"{SPLIT_ENV} must be '', 'train' or 'heldout_mission', got {mode!r}")
    return mode


def target_filter(profile: str | None = None):
    """Acceptance predicate for task TARGET profiles, or None when no split
    is selected."""

    mode = split_mode()
    if mode == "":
        return None
    if mode in ('validation', 'heldout_scene'):
        from vifbench.families.recorded_goals import goals
        from .common import grid_for_profile, heights_of
        row = profile or 'hard'
        pool = {tuple(heights_of(goal, grid_for_profile(row).cols))
                for goal in goals('box_modules', row)}
        return lambda heights: tuple(heights) in pool
    pool = held_out_profiles(profile)
    if mode == "heldout_mission":
        return lambda heights: tuple(heights) in pool
    return lambda heights: tuple(heights) not in pool


__all__ = [
    "HELD_OUT_RNG_SEED",
    "HELD_OUT_SIZES",
    "SPLIT_ENV",
    "held_out_profiles",
    "profile_universe",
    "split_mode",
    "target_filter",
]

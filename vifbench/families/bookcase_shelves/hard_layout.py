"""Pure-number layout of the ``bookcase_hard`` row (no MuJoCo): hole ids,
target admissibility, the held-out hash rule and the scoring constants.
Shared by the abstract scoring Scene (hard.py), the renderer
(hard_render.py) and the arm execution backend. Values are the measurements.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Iterable, Sequence

# ------------------------------------------------------------ the case
COLUMNS = ("l", "m", "r")
COLUMN_NAMES = {"l": "left", "m": "middle", "r": "right"}
HOLES_PER_COLUMN = 10
HOLE_PITCH = 0.035             # metres between neighbouring holes of a column
HOLE_Z0 = 0.21                 # underside height of the left column's hole 1
BOARD_T = 0.020                # board thickness
HOLE_SHIFT_M = 0.008           # per-scene global shift of the hole grid (+-)
RENDER_COL_W = 0.18            # inner width of each column
RENDER_BASE_Y = -0.32          # Panda base (the easy row's measured placement)
RENDER_POSTURE_J3 = {"r": 0.4}  # column-scoped elbow swivel (easy: right column +0.4)
PILE_BOARDS = 5
# start/end pose LEFT of the case: the easy row's (0.15, -0.12, 0.55) hides
# 8 of the 60 front hole dots (left + middle columns) in the test camera;
# here 60/60 are visible (measured by rendering with/without the arm)
RENDER_PARK = (-0.30, -0.15, 0.50)
# oracle column order: with l, m, r the forearm reaching a right-column hole
# dips through the middle column's open front onto a seated middle board
# (link5 -1.4..-17.2 mm, 2056 of 6925 audited targets); r, m, l and l, r, m
# are both clean on those 2056 + 400 passing targets. Holes go bottom-up.
INSTALL_COLUMN_ORDER = ("l", "r", "m")

# ------------------------------------------------------------ targets
MIN_BOARDS = 4
MAX_BOARDS = 5
MIN_SEP_HOLES = 4              # boards in one column are >= 4 holes apart

# ------------------------------------------------------------ scoring
# The owner's rule (2026-10-07): a +-1-hole placement may count as SUCCESS
# only when the pitch is <= ~2 cm. At the measured 3.5 cm pitch only the
# exact hole is a success; a +-1-hole board still earns NEAR_CREDIT in the
# scalar score.
SUCCESS_TOL_HOLES = 1 if HOLE_PITCH <= 0.0205 else 0
NEAR_CREDIT = 0.5

# ------------------------------------------------------------ split
SPLIT_SALT = b"vif-bookcase-hard-split-v1:"
HELD_OUT_PERMILLE = 150


def hole_id(column: str, k: int) -> str:
    return f"pin_{column}{int(k):02d}"


def parse_hole(name: str) -> tuple[str, int]:
    if not isinstance(name, str) or not name.startswith("pin_") or len(name) != 7:
        raise ValueError(f"malformed bookcase_hard hole id: {name!r}")
    column, text = name[4], name[5:]
    if column not in COLUMNS or not text.isdigit():
        raise ValueError(f"malformed bookcase_hard hole id: {name!r}")
    k = int(text)
    if not 0 <= k < HOLES_PER_COLUMN:
        raise ValueError(f"bookcase_hard hole out of range: {name!r}")
    return column, k


def all_hole_ids() -> list[str]:
    return [hole_id(c, k) for c in COLUMNS for k in range(HOLES_PER_COLUMN)]


def admissible(target: Iterable[str]) -> bool:
    """No crowding: distinct holes, and boards sharing a column are at least
    MIN_SEP_HOLES apart."""
    holes = list(target)
    if len(set(holes)) != len(holes):
        return False
    by_col: dict[str, list[int]] = {}
    for name in holes:
        c, k = parse_hole(name)
        by_col.setdefault(c, []).append(k)
    for ks in by_col.values():
        ks.sort()
        if any(b - a < MIN_SEP_HOLES for a, b in zip(ks, ks[1:])):
            return False
    return True


def install_order(target: Iterable[str], column_order: Sequence[str] | None = None) -> list[str]:
    """The oracle's installation order: columns in INSTALL_COLUMN_ORDER,
    holes bottom-up inside a column (installing under a seated board is
    infeasible at every spacing)."""
    order = tuple(INSTALL_COLUMN_ORDER if column_order is None else column_order)

    def key(name: str):
        c, k = parse_hole(name)
        return (order.index(c), k)

    return sorted(target, key=key)


def target_key(target: Sequence[str]) -> str:
    return "+".join(sorted(target))


def is_held_out(target: Sequence[str]) -> bool:
    digest = hashlib.sha256(SPLIT_SALT + target_key(target).encode()).digest()
    return int.from_bytes(digest[:8], "big") % 1000 < HELD_OUT_PERMILLE


def all_targets() -> list[tuple[str, ...]]:
    """The whole admissible target space (4-5 boards)."""
    per_col: dict[str, list[tuple[int, ...]]] = {}
    for c in COLUMNS:
        sets: list[tuple[int, ...]] = []
        for size in range(0, MAX_BOARDS + 1):
            for ks in itertools.combinations(range(HOLES_PER_COLUMN), size):
                if all(b - a >= MIN_SEP_HOLES for a, b in zip(ks, ks[1:])):
                    sets.append(ks)
        per_col[c] = sets
    out: list[tuple[str, ...]] = []
    for combo in itertools.product(*(per_col[c] for c in COLUMNS)):
        n = sum(len(ks) for ks in combo)
        if MIN_BOARDS <= n <= MAX_BOARDS:
            out.append(tuple(sorted(
                hole_id(c, k) for c, ks in zip(COLUMNS, combo) for k in ks
            )))
    return out


__all__ = [
    "BOARD_T", "COLUMNS", "COLUMN_NAMES", "HELD_OUT_PERMILLE", "HOLES_PER_COLUMN",
    "HOLE_PITCH", "HOLE_SHIFT_M", "HOLE_Z0", "MAX_BOARDS", "MIN_BOARDS", "MIN_SEP_HOLES",
    "NEAR_CREDIT", "PILE_BOARDS", "SPLIT_SALT", "SUCCESS_TOL_HOLES", "admissible",
    "all_hole_ids", "all_targets", "hole_id", "is_held_out", "parse_hole", "target_key",
]

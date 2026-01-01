"""The one end-effector setpoint windup guard.

Action semantics: ``a[:3]`` (and, where a Family controls orientation,
``a[3:6]``) are deltas of an EE setpoint, integrated onto the previous
setpoint, not onto the measured EE.  An arm that is blocked (pushing into the
table or an object) cannot follow, so pure integration would let the setpoint
run away from the hand and the hand would snap out when the block clears
(integrator windup).  With the guard, after each integration the setpoint is
projected back onto the sphere of radius ``SETPOINT_WINDUP_M`` around the
measured EE (direction kept, distance capped) and the orientation setpoint
within ``SETPOINT_WINDUP_RAD`` of the measured orientation.

Which Families enable it (design decision of 2026-10-18): touch_in_order
and the setpoint-based tabletop Families (once they adopt setpoint
actions).  The furniture Families do NOT: bookcase_shelves (and its hard
row), box_modules and paper_cut keep pure integration re-anchored on reset
and around semantic steps -- their recorded oracle transits outrun the replay
tracker by up to ~18 cm, so a 10 cm guard would change their recorded
replays.  desk_lamp (pointer ball, relative deltas) has no setpoint.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SETPOINT_WINDUP_M = 0.10      # translation: setpoint kept within 10 cm of the measured EE
SETPOINT_WINDUP_RAD = 0.50    # rotation: orientation setpoint kept within 0.5 rad

# family -> guard enabled (the furniture arm envs never call this module)
GUARD_ENABLED: dict[str, bool] = {
    "touch_in_order": True,
    "bookcase_shelves": False,
    "box_modules": False,
    "paper_cut": False,
    "desk_lamp": False,        # no setpoint at all
}


def enabled(family: str) -> bool:
    """Whether ``family`` (contract family name) uses the windup guard."""
    return bool(GUARD_ENABLED.get(str(family), False))


def project(setpoint: Any, ee: Any, limit: float | None = None, *, rebase: bool = False) -> np.ndarray:
    """``setpoint`` if it lies within ``limit`` (default SETPOINT_WINDUP_M) of
    the measured ``ee``; otherwise its projection onto that sphere.

    ``rebase=True`` returns ``ee + (setpoint - ee)`` inside the sphere instead
    of ``setpoint`` itself (equal up to rounding): the arithmetic touch_in_order
    data_v3 was recorded with, kept so those recordings replay bit for bit."""
    cap = SETPOINT_WINDUP_M if limit is None else float(limit)
    sp = np.asarray(setpoint, dtype=float)
    ee = np.asarray(ee, dtype=float)
    d = sp - ee
    n = float(np.linalg.norm(d))
    if n <= cap:
        return ee + d if rebase else sp
    return ee + d * (cap / n)

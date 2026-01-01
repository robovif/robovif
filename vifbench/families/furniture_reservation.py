"""Staged continuous-goal reservation; enable only after review.

Each cell is a slab of the FULL mission space, not a bin of individual
subtasks. One of seven cells is reserved by a fixed, data-independent seed.
The intervening guard band belongs to neither training nor held-out missions.
No scenes, cameras, robot commands or success tolerances are changed.
"""
import hashlib
import os

VERSION = 'furniture_slabs_v1'
SEED = 20261030
ENV = 'VIF_FURNITURE_RESERVATION'
CELL_COUNT = 7
LAMP_HEIGHT_MM = (825., 1175.)
PAPER_X_M = (-.36, .36)
LAMP_GUARD_MM = 35.  # 30 mm tolerance plus 5 mm.
LAMP_GUARD_DEG = 20.  # 15 degrees plus 5; slabs contain every direction.
PAPER_GUARD_M = .025  # 20 mm per-cutout tolerance plus 5 mm.


def enabled():
    value = os.environ.get(ENV, '')
    if value not in ('', VERSION):
        raise ValueError(f'{ENV} must be empty or {VERSION}')
    return value == VERSION


def bounds(family, level):
    if family not in ('desk_lamp', 'paper_cut') or level not in ('easy', 'hard'):
        raise ValueError(f'no continuous reservation for {family}/{level}')
    domain = LAMP_HEIGHT_MM if family == 'desk_lamp' else PAPER_X_M
    key = f'{VERSION}:{SEED}:{family}/{level}'.encode()
    cell = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % CELL_COUNT
    width = (domain[1]-domain[0])/CELL_COUNT
    return domain[0]+cell*width, domain[0]+(cell+1)*width


def scalar(family, mission):
    if family == 'desk_lamp':
        return float(mission['goal_head']['height_mm'])
    if family == 'paper_cut':
        return float(mission['placements']['doily6'][0])
    raise ValueError(f'no continuous reservation for {family}')


def region(family, level, mission):
    """Return reserved, guard or train. Closed boundaries cannot train.

    For lamp's product success region (height AND beam), separation in height
    suffices for every beam. For paper's max-per-cutout distance, separation
    of doily6 alone suffices for the COMPLETE arrangement.
    """
    lo, hi = bounds(family, level)
    x = scalar(family, mission)
    guard = LAMP_GUARD_MM if family == 'desk_lamp' else PAPER_GUARD_M
    if lo-1e-10 <= x <= hi+1e-10:
        return 'reserved'
    if max(lo-x, x-hi) <= guard+1e-10:
        return 'guard'
    return 'train'


def lamp_allowed(goal, profile, side):
    level = 'hard' if profile == 'base' else profile
    found = region('desk_lamp', level, {'goal_head': goal})
    return found == ('reserved' if side == 'heldout_mission' else 'train')


def paper_allowed(placements, side):
    level = 'easy' if len(placements) == 2 else 'hard'
    found = region('paper_cut', level, {'placements': placements})
    return found == ('reserved' if side == 'heldout_mission' else 'train')

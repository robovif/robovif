"""Parametric industrial workpieces for the fastener_press task.

Ten archetypes assembled from primitive solids (boxes and cylinders), each
seed-parametric: one seed is one batch instance of the part. Every fastener
sits on an upward-facing surface with free vertical access (the v1
top-reachability constraint); a machine check for that lives in the task
generator, but the layouts here are designed to satisfy it with margin.

All geometry is expressed in the part frame at scale 1. The scene applies a
global scale and a table pose; fasteners ride the part frame.
"""

from __future__ import annotations

import math
from typing import Any


BOLT_HEAD_RADIUS = 0.0062
BOLT_HEAD_HEIGHT = 0.0056  # cap 0.0028*2
BOLT_HUB_HEIGHT = 0.0028
BOLT_FOOTPRINT = 0.009
# A pressed ("driven") stud sinks by cap_height - 1.4 mm and its hub is
# hidden: what remains is the FULL-diameter cap face sitting 1.4 mm proud,
# like a properly seated screw head - episode progress is fully observable
# in pixels. All members press the same subset, so d2 terminal states
# remain identical and final-frame stays blind.
BOLT_SINK = 0.0042
BOLT_SEAT_TURNS = 1.0
BOLT_ADVANCE_PER_RAD = BOLT_SINK / (2.0 * math.pi * BOLT_SEAT_TURNS)
BOLT_SEAT_TOLERANCE = 0.00025

ARCHETYPES = (
    "vertical_pump",
    "valve_flange",
    "gear_housing",
    "fixture_plate",
    "valve_cover",
    "engine_block",
    "gear_cover",
    "motor",
    "manifold",
    "bracket",
    "stair_block",
)

# Difficulty quadrants: occlusion x height relief (user-reviewed 2026-08-17;
# the pump base corners and motor feet hide behind their barrels from the
# front camera, so both carry the occlusion flag as well as the relief one).
#   flat            - one working plane, nothing hidden
#   occluded        - targets hide behind structure, small height spread
#   relief          - >= 10 cm height differences, everything visible
#                     (the stair block ascends AWAY from the camera, so
#                     every tread stays in view)
#   relief_occluded - large spread AND hidden targets
DIFFICULTY_TIERS = {
    "flat": ("fixture_plate", "manifold", "engine_block", "valve_flange", "gear_housing"),
    "occluded": ("valve_cover", "gear_cover"),
    "relief": ("bracket", "stair_block"),
    "relief_occluded": ("vertical_pump", "motor"),
}
TIER_BY_ARCHETYPE = {
    archetype: tier
    for tier, members in DIFFICULTY_TIERS.items()
    for archetype in members
}
assert set(TIER_BY_ARCHETYPE) == set(ARCHETYPES)


def _box(size, pos):
    return {"type": "box", "size": [float(v) for v in size], "pos": [float(v) for v in pos]}


def _cyl(radius, half_height, pos, euler=None):
    geom = {
        "type": "cylinder",
        "size": [float(radius), float(half_height)],
        "pos": [float(v) for v in pos],
    }
    if euler is not None:
        geom["euler"] = [float(v) for v in euler]
    return geom


def _corner_name(dx: float, dy: float) -> str:
    return ("back" if dy > 0 else "front") + "-" + ("right" if dx > 0 else "left")


def _clock_name(angle: float) -> str:
    """Clock position viewed from above, 12 toward the back (+y)."""

    hour = int(round((math.pi / 2 - angle) / (math.pi / 6))) % 12
    return f"{12 if hour == 0 else hour} o'clock"


def _circle(array: str, cx: float, cy: float, z: float, radius: float, count: int, start: float):
    points = []
    for k in range(count):
        angle = start + 2 * math.pi * k / count
        points.append(
            {
                "name": f"{array}_{k}",
                "array": array,
                "uvw": [cx + radius * math.cos(angle), cy + radius * math.sin(angle), z],
                "descriptor": f"at {_clock_name(angle)}",
            }
        )
    return points


def _corners(array: str, cx: float, cy: float, z: float, hx: float, hy: float):
    return [
        {
            "name": f"{array}_{index}",
            "array": array,
            "uvw": [cx + sx * hx, cy + sy * hy, z],
            "descriptor": f"at the {_corner_name(sx, sy)} corner",
        }
        for index, (sx, sy) in enumerate(
            ((-1, -1), (-1, 1), (1, -1), (1, 1))
        )
    ]


def _grid(array: str, cx: float, cy: float, z: float, nx: int, ny: int, px: float, py: float):
    points = []
    for i in range(nx):
        for j in range(ny):
            points.append(
                {
                    "name": f"{array}_{i}_{j}",
                    "array": array,
                    "uvw": [
                        cx + (i - (nx - 1) / 2) * px,
                        cy + (j - (ny - 1) / 2) * py,
                        z,
                    ],
                    "descriptor": (
                        f"in column {i + 1} from the left, row {j + 1} from the front"
                    ),
                }
            )
    return points


def _row(array: str, xs, y: float, z: float, side: str):
    return [
        {
            "name": f"{array}_{k}",
            "array": array,
            "uvw": [x, y, z],
            "descriptor": f"{k + 1}{'st' if k == 0 else 'nd' if k == 1 else 'rd' if k == 2 else 'th'} from the left in the {side} row",
        }
        for k, x in enumerate(xs)
    ]


def _u(rng, low, high):
    return float(rng.uniform(low, high))


def _vertical_pump(rng):
    base_hx, base_hy = _u(rng, 0.088, 0.102), _u(rng, 0.078, 0.092)
    barrel_r = _u(rng, 0.038, 0.046)
    barrel_hh = _u(rng, 0.048, 0.058)
    flange_r = barrel_r + _u(rng, 0.018, 0.024)
    flange_z = 0.020 + 2 * barrel_hh + 0.008
    count = int(rng.integers(6, 9))  # 6-8 bolt circle
    geoms = [
        _box([base_hx, base_hy, 0.010], [0, 0, 0.010]),
        _cyl(barrel_r, barrel_hh, [0, 0, 0.020 + barrel_hh]),
        _cyl(flange_r, 0.008, [0, 0, flange_z]),
        _cyl(0.018, 0.026, [barrel_r + 0.016, 0, 0.048], euler=[0, math.pi / 2, 0]),
        _box([0.007, base_hy * 0.55, 0.020], [-base_hx * 0.72, 0, 0.030]),
    ]
    points = _circle(
        "flange circle", 0, 0, flange_z + 0.008, flange_r - 0.011, count, math.pi / count
    ) + _corners("base plate", 0, 0, 0.020, base_hx - 0.013, base_hy - 0.013)
    return geoms, points, flange_z + 0.008


def _valve_flange(rng):
    base_h = _u(rng, 0.072, 0.086)
    body_r = _u(rng, 0.052, 0.062)
    flange_r = body_r + _u(rng, 0.016, 0.022)
    flange_z = 0.024 + 0.060 + 0.009
    bonnet_r = _u(rng, 0.026, 0.032)
    outer = int(rng.integers(8, 11))
    geoms = [
        _box([base_h, base_h, 0.012], [0, 0, 0.012]),
        _cyl(body_r, 0.030, [0, 0, 0.054]),
        _cyl(flange_r, 0.009, [0, 0, flange_z]),
        _cyl(bonnet_r, 0.014, [0, 0, flange_z + 0.009 + 0.014]),
        _cyl(0.018, 0.026, [body_r + 0.022, 0, 0.040], euler=[0, math.pi / 2, 0]),
    ]
    points = _circle(
        "outer flange circle", 0, 0, flange_z + 0.009, flange_r - 0.010, outer, math.pi / outer
    ) + _circle("bonnet circle", 0, 0, flange_z + 0.009 + 0.028, bonnet_r - 0.008, 4, 0.0)
    return geoms, points, flange_z + 0.009 + 0.028


def _gear_housing(rng):
    hx, hy = _u(rng, 0.088, 0.100), _u(rng, 0.068, 0.080)
    body_hh = _u(rng, 0.036, 0.044)
    cover_z = 2 * body_hh + 0.008
    collar_x, collar_y = _u(rng, 0.022, 0.036), _u(rng, 0.006, 0.018)
    geoms = [
        _box([hx, hy, body_hh], [0, 0, body_hh]),
        _box([hx, hy, 0.008], [0, 0, cover_z]),
        _cyl(0.033, 0.010, [collar_x, collar_y, cover_z + 0.018]),
        _cyl(0.012, 0.020, [collar_x, collar_y, cover_z + 0.036]),
    ]
    perimeter = [
        {
            "name": f"cover perimeter_{k}",
            "array": "cover perimeter",
            "uvw": [x, y, cover_z + 0.008],
            "descriptor": desc,
        }
        for k, (x, y, desc) in enumerate(
            [
                (-hx + 0.010, -hy + 0.010, "at the front-left corner"),
                (0.0, -hy + 0.008, "at the front middle"),
                (hx - 0.010, -hy + 0.010, "at the front-right corner"),
                (hx - 0.010, hy - 0.010, "at the back-right corner"),
                (0.0, hy - 0.008, "at the back middle"),
                (-hx + 0.010, hy - 0.010, "at the back-left corner"),
            ]
        )
    ]
    points = perimeter + _circle(
        "bearing collar", collar_x, collar_y, cover_z + 0.028, 0.024, 4, math.pi / 4
    )
    return geoms, points, cover_z + 0.028


def _fixture_plate(rng):
    hx, hy = _u(rng, 0.105, 0.120), _u(rng, 0.082, 0.095)
    nx, ny = int(rng.integers(3, 5)), 3
    span = hx - 0.058
    px = 2 * span / (nx - 1)
    py = (2 * hy - 0.070) / (ny - 1)
    rail_x = hx - 0.015
    geoms = [
        _box([hx, hy, 0.014], [0, 0, 0.014]),
        _box([0.012, hy - 0.012, 0.016], [-rail_x, 0, 0.044]),
        _box([0.012, hy - 0.012, 0.016], [rail_x, 0, 0.044]),
    ]
    points = (
        _grid("grid", 0, 0, 0.028, nx, ny, px, py)
        + _row("left rail", [-rail_x], hy * 0.45, 0.060, "back")
        + _row("left rail b", [-rail_x], -hy * 0.45, 0.060, "front")
        + _row("right rail", [rail_x], hy * 0.45, 0.060, "back")
        + _row("right rail b", [rail_x], -hy * 0.45, 0.060, "front")
    )
    return geoms, points, 0.060


def _valve_cover(rng):
    hx, hy = _u(rng, 0.110, 0.126), _u(rng, 0.050, 0.060)
    deck_z = 0.040
    row_count = int(rng.integers(4, 6))
    xs = [(-hx + 0.022) + k * (2 * hx - 0.044) / (row_count - 1) for k in range(row_count)]
    cap_x = hx * 0.52
    geoms = [
        _box([hx, hy, 0.020], [0, 0, 0.020]),
        _box([hx - 0.020, hy - 0.019, 0.012], [0, 0, 0.052]),
        _cyl(0.020, 0.010, [cap_x, 0, 0.074]),
    ]
    points = (
        _row("front row", xs, -hy + 0.008, deck_z, "front")
        + _row("back row", xs, hy - 0.008, deck_z, "back")
        + _circle("filler cap", cap_x, 0, 0.084, 0.013, 3, math.pi / 2)
    )
    return geoms, points, 0.084


def _engine_block(rng):
    hx, hy = _u(rng, 0.095, 0.110), _u(rng, 0.064, 0.075)
    deck_hh = _u(rng, 0.040, 0.050)
    bore_r = _u(rng, 0.030, 0.037)
    bore_dx = hx * 0.46
    geoms = [
        _box([hx, hy, deck_hh], [0, 0, deck_hh]),
        _cyl(bore_r, 0.012, [-bore_dx, 0, 2 * deck_hh + 0.012]),
        _cyl(bore_r, 0.012, [bore_dx, 0, 2 * deck_hh + 0.012]),
        _box([hx, 0.008, 0.020], [0, hy + 0.008, 2 * deck_hh - 0.024]),
        _box([hx, 0.008, 0.020], [0, -hy - 0.008, 2 * deck_hh - 0.024]),
    ]
    xs = [-hx * 0.88, 0.0, hx * 0.88]
    deck_top = 2 * deck_hh
    points = _row("front head row", xs, -hy * 0.74, deck_top, "front") + _row(
        "back head row", xs, hy * 0.74, deck_top, "back"
    )
    return geoms, points, deck_top + 0.024


def _gear_cover(rng):
    hx, hy = _u(rng, 0.098, 0.112), _u(rng, 0.080, 0.092)
    lid_x, lid_y = -hx * 0.28, hy * 0.24
    collar_x, collar_y = hx * 0.55, -hy * 0.42
    geoms = [
        _box([hx, hy, 0.012], [0, 0, 0.012]),
        _box([0.052, 0.042, 0.012], [lid_x, lid_y, 0.036]),
        _cyl(0.033, 0.016, [collar_x, collar_y, 0.040]),
        _cyl(0.012, 0.026, [collar_x, collar_y, 0.062]),
    ]
    perimeter = [
        {
            "name": f"plate perimeter_{k}",
            "array": "plate perimeter",
            "uvw": [x, y, 0.024],
            "descriptor": desc,
        }
        for k, (x, y, desc) in enumerate(
            [
                (-hx + 0.012, -hy + 0.014, "at the front-left corner"),
                (0.0, -hy + 0.010, "at the front middle"),
                (hx - 0.012, -hy + 0.014, "at the front-right corner"),
                (hx - 0.012, hy - 0.014, "at the back-right corner"),
                (0.0, hy - 0.010, "at the back middle"),
                (-hx + 0.012, hy - 0.014, "at the back-left corner"),
            ]
        )
    ]
    points = (
        perimeter
        + _corners("inspection lid", lid_x, lid_y, 0.048, 0.040, 0.030)
        + _circle("shaft collar", collar_x, collar_y, 0.056, 0.024, 3, math.pi / 2)
    )
    return geoms, points, 0.088


def _motor(rng):
    base_hx, base_hy = _u(rng, 0.090, 0.100), _u(rng, 0.066, 0.076)
    barrel_r = _u(rng, 0.040, 0.048)
    barrel_hh = _u(rng, 0.070, 0.080)
    box_z = 0.016 + 2 * barrel_r + 0.018
    geoms = [
        _box([base_hx, base_hy, 0.008], [0, 0, 0.008]),
        _cyl(barrel_r, barrel_hh, [0, 0, 0.016 + barrel_r], euler=[0, math.pi / 2, 0]),
        _cyl(0.010, 0.024, [barrel_hh + 0.024, 0, 0.016 + barrel_r], euler=[0, math.pi / 2, 0]),
        _box([0.026, 0.022, 0.018], [-0.020, 0, box_z]),
    ]
    points = _corners(
        "terminal box lid", -0.020, 0, box_z + 0.018, 0.018, 0.015
    ) + _corners("mounting feet", -0.009, 0, 0.016, base_hx * 0.84, base_hy * 0.93)
    return geoms, points, box_z + 0.018


def _manifold(rng):
    """Hydraulic manifold block: low, with wide-open fastener arrays.

    Replaces the bearing pedestal, whose base bolts sat millimetres from a
    12 cm tower - a driver-corridor squeeze with no margin for tool sway.
    """

    hx = _u(rng, 0.095, 0.110)
    hy = _u(rng, 0.060, 0.070)
    hh = _u(rng, 0.024, 0.030)
    deck = 2 * hh
    station_x = _u(rng, -0.062, -0.054)
    station_hz = _u(rng, 0.012, 0.015)
    station_top = deck + 2 * station_hz
    px = _u(rng, 0.044, 0.048)
    py = _u(rng, 0.040, 0.044)
    geoms = [
        _box([hx, hy, hh], [0, 0, hh]),
        _box([0.022, 0.018, station_hz], [station_x, 0, deck + station_hz]),
        _cyl(0.011, 0.008, [0.036, 0, deck + 0.008]),
    ]
    end_x = hx - 0.012
    end_bolts = [
        {
            "name": "end plugs_0",
            "array": "end plugs",
            "uvw": [end_x, 0.030, deck],
            "descriptor": "at the back of the right end",
        },
        {
            "name": "end plugs_1",
            "array": "end plugs",
            "uvw": [end_x, -0.030, deck],
            "descriptor": "at the front of the right end",
        },
    ]
    points = (
        _corners("station lid", station_x, 0, station_top, 0.015, 0.011)
        + _grid("port grid", 0.036, 0, deck, 2, 3, px, py)
        + end_bolts
    )
    return geoms, points, station_top


def _bracket(rng):
    hx, hy = _u(rng, 0.102, 0.116), _u(rng, 0.074, 0.086)
    shelf_z = _u(rng, 0.132, 0.150)
    boss_x, boss_y = -hx * 0.44, hy * 0.32
    geoms = [
        _box([hx, hy, 0.012], [0, 0, 0.012]),
        _box([0.014, hy, (shelf_z - 0.012) / 2], [-hx + 0.014, 0, 0.012 + (shelf_z - 0.012) / 2]),
        _box([hx * 0.50, hy, 0.011], [-hx * 0.50, 0, shelf_z + 0.011]),
        _cyl(0.028, 0.014, [boss_x, boss_y, shelf_z + 0.022 + 0.014]),
        _box([0.030, 0.030, 0.010], [hx * 0.55, 0, 0.034]),
    ]
    open_x = hx * 0.42
    points = (
        _corners("base plate", open_x + hx * 0.24, 0, 0.024, hx * 0.24, hy - 0.016)
        + _circle("boss circle", boss_x, boss_y, shelf_z + 0.050, 0.019, 4, math.pi / 4)
        + _corners("pad", hx * 0.55, 0, 0.044, 0.020, 0.020)
    )
    return geoms, points, shelf_z + 0.050


def _stair_block(rng):
    """Step gauge block: treads ascend away from the camera, so every stud
    on every level stays visible - large relief with zero occlusion."""

    hx = _u(rng, 0.070, 0.082)
    tread = _u(rng, 0.034, 0.040)
    step_h = _u(rng, 0.034, 0.040)
    count = 4
    depth = count * tread
    y0 = -depth / 2.0
    geoms = []
    points = []
    for k in range(count):
        top = step_h * (k + 1)
        cy = y0 + tread * (k + 0.5)
        geoms.append(_box([hx, tread / 2.0, top / 2.0], [0, cy, top / 2.0]))
        bolt_y = y0 + tread * k + 0.014
        for side, x in (("left", -hx + 0.016), ("right", hx - 0.016)):
            points.append(
                {
                    "name": f"step {k + 1}_{side}",
                    "array": f"step {k + 1}",
                    "uvw": [x, bolt_y, top],
                    "descriptor": f"on the {side} of step {k + 1} from the front",
                }
            )
    return geoms, points, step_h * count


_BUILDERS = {
    "vertical_pump": _vertical_pump,
    "valve_flange": _valve_flange,
    "gear_housing": _gear_housing,
    "fixture_plate": _fixture_plate,
    "valve_cover": _valve_cover,
    "engine_block": _engine_block,
    "gear_cover": _gear_cover,
    "motor": _motor,
    "manifold": _manifold,
    "bracket": _bracket,
    "stair_block": _stair_block,
}


def sample_workpiece(rng, archetype: str | None = None) -> dict[str, Any]:
    """One seeded batch instance: geoms, fastener points, and height."""

    name = archetype or str(ARCHETYPES[int(rng.integers(0, len(ARCHETYPES)))])
    if name not in _BUILDERS:
        raise ValueError(f"unknown workpiece archetype: {name!r}")
    geoms, points, height = _BUILDERS[name](rng)
    return {
        "archetype": name,
        "tier": TIER_BY_ARCHETYPE[name],
        "geoms": geoms,
        "fasteners": points,
        "height": float(height),
    }


__all__ = [
    "ARCHETYPES",
    "DIFFICULTY_TIERS",
    "TIER_BY_ARCHETYPE",
    "BOLT_FOOTPRINT",
    "BOLT_HEAD_HEIGHT",
    "BOLT_HEAD_RADIUS",
    "BOLT_SINK",
    "BOLT_ADVANCE_PER_RAD",
    "BOLT_SEAT_TOLERANCE",
    "BOLT_SEAT_TURNS",
    "BOLT_HUB_HEIGHT",
    "sample_workpiece",
]

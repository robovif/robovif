"""Settled bridge/castle geometry, in metres.

Adapted from earlier table-aligned prototypes. No cursor, mocap object or attachment is used here.
"""

from __future__ import annotations

import copy
import itertools
import math

from assetgen.wooden_blocks import COLORS, HELDOUT_PAIRS, RGBA as WOOD_RGBA, box as wood_box

# Allocation IDs stay stable; instructions name the paint a person sees.
COLOR_WORDS = dict(zip(COLORS, ("rust", "slate blue", "mustard yellow",
                              "sage green", "cream", "muted plum")))
RGBA = dict(WOOD_RGBA)
RGBA.update(zip(COLORS, ((.62, .32, .24, 1), (.30, .43, .55, 1),
                        (.70, .57, .27, 1), (.43, .56, .40, 1),
                        (.87, .82, .67, 1), (.49, .36, .48, 1))))


def box(size, xyz=None, color="wood", **kwargs):
    geom = wood_box(size, xyz, color, **kwargs)
    geom["rgba"] = list(RGBA[color])
    return geom
MISSION_TYPES = ("bridge", "castle")
CUBE = 0.032
BEAM = (0.112, 0.032, 0.016)
BRIDGE_PITCH = 0.116  # 4 mm joints between beams; 14 mm support at each end
LINTEL = (0.112, 0.036, 0.016)
CAP = (0.032, 0.032, 0.026)




def inventory(mission_type):
    def piece(pid, size, color, extra=()):
        return dict(
            kind="Block",
            id=pid,
            size=list(size),
            color=color,
            geoms=[box(size, color=color), *extra],
        )

    if mission_type == "bridge":
        return [piece(f"cube{i}", [CUBE] * 3, "cream") for i in range(12)] + [
            piece(c, BEAM, c) for c in COLORS
        ]
    if mission_type == "castle":
        pieces = [piece(f"cube{i}", [CUBE] * 3, "cream") for i in range(9)]
        pieces.append(piece("lintel", LINTEL, "wood"))
        for c in COLORS:
            p = piece(
                c,
                [0.032, 0.032, 0.016],
                c,
                [box([0.008, 0.032, 0.010], [x, 0, 0.021], c) for x in (-0.012, 0.012)],
            )
            p["size"] = list(CAP)
            pieces.append(p)
        return pieces
    raise ValueError(f"unknown block_build mission type: {mission_type!r}")


def fixtures(mission_type, origin):
    x, y = origin
    gs = []

    def b(size, xyz, col="wood", name=None, visual=False):
        gs.append(
            box(size, [xyz[0] + x, xyz[1] + y, xyz[2]], col, name=name, visual=visual)
        )

    if mission_type == "bridge":
        b([0.395, 0.056, 0.001], [0, 0, -0.0003], "mat", name="mat", visual=True)
        b([0.024, 0.025, 0.022], [-0.224, 0, 0.011], "cream")
        b([0.030, 0.030, 0.006], [-0.224, 0, 0.025], "roof")
        for xx in (-0.11, 0, 0.11):
            b([0.048, 0.053, 0.0003], [xx, 0, 0.00016], "path", visual=True)
    elif mission_type == "castle":
        b([0.290, 0.080, 0.001], [0, 0, -0.0003], "mat", name="mat", visual=True)
        b([0.050, 0.026, 0.0003], [0.048, 0.045, 0.00016], "path", visual=True)
    else:
        raise ValueError(mission_type)
    return gs


def all_missions(mission_type):
    if mission_type == "bridge":
        for n, h in itertools.product((1, 2, 3), repeat=2):
            for p in itertools.permutations(COLORS, n):
                yield dict(spans=n, height=h, decks=list(p))
    elif mission_type == "castle":
        for g, w in itertools.product((1, 2, 3), repeat=2):
            for p in itertools.permutations(COLORS, 3):
                yield dict(gate_height=g, watch_height=w, caps=list(p))
    else:
        raise ValueError(mission_type)


def heldout(mission_type, parameters):
    if mission_type == "bridge":
        pairs = list(zip(parameters["decks"], parameters["decks"][1:]))
    elif mission_type == "castle":
        pairs = [tuple(parameters["caps"][:2])]
    else:
        raise ValueError(mission_type)
    return any(p in HELDOUT_PAIRS for p in pairs)


def placements(mission_type, parameters, origin):
    """Ordered construction poses (bottom reference), with required supports.

    Neutral cubes are interchangeable in the evaluator. These IDs only choose
    which supply cubes the privileged oracle picks.
    """
    x, y = origin
    rows = []

    def add(pid, xx, z, supports):
        rows.append(dict(id=pid, xyz=[x + xx, y, z], yaw=0.0, supports=supports))

    if mission_type == "bridge":
        n, h = parameters["spans"], parameters["height"]
        for j in range(n + 1):
            for k in range(h):
                add(
                    f"cube{j*h+k}",
                    (j - n / 2) * BRIDGE_PITCH,
                    k * CUBE,
                    [f"cube{j*h+k-1}"] if k else ["table"],
                )
        for j, c in enumerate(parameters["decks"]):
            add(
                c,
                (j - (n - 1) / 2) * BRIDGE_PITCH,
                h * CUBE,
                [f"cube{j*h+h-1}", f"cube{(j+1)*h+h-1}"],
            )
    elif mission_type == "castle":
        g, w = parameters["gate_height"], parameters["watch_height"]
        i = 0
        tops = []
        for xx, h in zip((0.096, 0, -0.096), (g, g, w)):
            for k in range(h):
                pid = f"cube{i}"
                i += 1
                add(pid, xx, k * CUBE, [f"cube{i-2}"] if k else ["table"])
            tops.append(pid)
        add("lintel", 0.048, g * CUBE, tops[:2])
        for c, xx, z, s in zip(
            parameters["caps"],
            (0.096, 0, -0.096),
            (g * CUBE + 0.016, g * CUBE + 0.016, w * CUBE),
            ("lintel", "lintel", tops[2]),
        ):
            add(c, xx, z, [s])
    else:
        raise ValueError(mission_type)
    return rows


def instruction(mission_type, p):
    if mission_type == "bridge":
        n, h = p["spans"], p["height"]
        return f"Starting at the little house, build a bridge with {'one opening' if n==1 else str(n)+' openings'}, {'one cube' if h==1 else str(h)+' cubes'} in every pier, and the {', '.join(COLOR_WORDS[c] for c in p['decks'])} {'beam' if n==1 else 'beams in that order'}."
    layers = lambda n: "one layer" if n == 1 else f"{n} layers"
    return f"Build a gatehouse {layers(p['gate_height'])} high and a separate watchtower {layers(p['watch_height'])} high, with {', '.join(COLOR_WORDS[c] for c in p['caps'])} battlements from left to right as seen from outside the gate."

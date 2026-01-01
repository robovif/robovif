"""Top-label crates; capacities, geometry in metres."""
from __future__ import annotations
import itertools
import math
from assetgen.wooden_blocks import COLORS, HELDOUT_PAIRS, RGBA, box, crate_geoms

MISSION_TYPES = ("load",)
CAR_X = (-0.060, 0.030, 0.120)
DECK = 0.029
CRATE = (0.060, 0.038, 0.030)

# Half of the car deck and the height of its guide rails, as built in fixtures.
DECK_HALF = 0.037
GUIDE_HEIGHT = 0.004
LABEL = (.048,.026,.00004)
LABEL_Z = CRATE[2]+.00002

# Stable IDs preserve the allocation; words describe the actual paint.
# Keep this family-local: bridge/castle retain their own appearance contract.
LABEL_WORDS = dict(zip(COLORS, ("rust", "slate blue", "mustard yellow",
                              "sage green", "cream", "muted plum")))
LABEL_RGBA = dict(zip(COLORS, (
    (.62, .32, .24, 1), (.30, .43, .55, 1), (.70, .57, .27, 1),
    (.43, .56, .40, 1), (.87, .82, .67, 1), (.49, .36, .48, 1),
)))

def inventory():
    pieces=[]
    for color in COLORS:
        geoms=crate_geoms(color,CRATE)
        geoms[1]["rgba"]=list(LABEL_RGBA[color])
        pieces.append(dict(kind="Block",id=color,size=list(CRATE),color=color,
                           geoms=geoms))
    return pieces


def fixtures(origin):
    (x, y) = origin
    gs = []

    def b(size, xyz, col='wood', name=None, visual=False):
        gs.append(box(size, [xyz[0] + x, xyz[1] + y, xyz[2]], col, name=name, visual=visual))
    for yy in (-0.026, 0.026):
        b([0.404, 0.006, 0.006], [-0.012, yy, 0.003], 'dark')
    for xx in (-0.195, -0.15, -0.105, -0.06, -0.015, 0.03, 0.075, 0.12, 0.165):
        b([0.012, 0.07, 0.004], [xx, 0, 0.002])
    for (i, cx) in enumerate((-0.155, *CAR_X)):
        b([0.074, 0.074, 0.01], [cx, 0, 0.024], name='locomotive_deck' if i == 0 else f'car{i}')
        for (dx, yy) in itertools.product((-0.024, 0.024), (-0.029, 0.029)):
            gs.append(dict(type='cylinder', size=[0.013, 0.006], xyz=[x + cx + dx, y + yy, 0.014], rgba=list(RGBA['dark']), euler=[math.pi / 2, 0, 0], visual=False, name=f'car{i}_wheel_{dx}_{yy}'))
        if i:
            for (sx, sy) in itertools.product((-1, 1), repeat=2):
                b([0.002, 0.01, 0.004], [cx + sx * 0.033, sy * 0.022, 0.031], 'cream', name=f'car{i}_guide_{sx}_{sy}_x')
                b([0.008, 0.002, 0.004], [cx + sx * 0.03, sy * 0.022, 0.031], 'cream', name=f'car{i}_guide_{sx}_{sy}_y')
    for link, xx in enumerate((-0.108, -0.015, 0.075), 1):
        b([0.023, 0.01, 0.005], [xx, 0, 0.021], 'dark', name=f'coupler{link}')
    b([0.042, 0.052, 0.027], [-0.159, 0, 0.0425], 'dark')
    b([0.026, 0.052, 0.045], [-0.132, 0, 0.0515], 'wood')
    b([0.036, 0.062, 0.006], [-0.132, 0, 0.077], 'dark')
    b([0.011, 0.017, 0.024], [-0.173, 0, 0.065], 'dark')
    return gs

def all_missions():
    for lengths in itertools.product(range(4), repeat=3):
        n = sum(lengths)
        if not 1 <= n <= 6:
            continue
        for perm in itertools.permutations(COLORS, n):
            (a, b) = lengths[:2]
            yield dict(stacks=[list(perm[:a]), list(perm[a:a + b]), list(perm[a + b:])])

def heldout(parameters):
    pairs = [p for s in parameters['stacks'] for p in zip(s, s[1:])]
    return any(p in HELDOUT_PAIRS for p in pairs)

def placements(parameters, origin):
    """Crate bottom poses and direct supports, car by car, bottom to top."""
    (x, y) = origin
    rows = []

    def add(pid, xx, z, supports):
        rows.append(dict(id=pid, xyz=[x + xx, y, z], yaw=0.0, supports=supports))
    for (c, s) in enumerate(parameters['stacks']):
        for (j, p) in enumerate(s):
            add(p, CAR_X[c], DECK + j * 0.03, [s[j - 1]] if j else [f'car{c + 1}'])
    return rows

def instruction(p):
    clauses=[]
    for i,stack in enumerate(p["stacks"]):
        if not stack:
            continue
        car=("first","second","third")[i]+" car behind the locomotive"
        names=", then ".join("the crate with the "+LABEL_WORDS[color]+" label" for color in stack)
        clauses.append("on the "+car+", put "+names+(" from bottom to top" if len(stack)>1 else ""))
    return "; ".join(clauses).capitalize()+"; leave the other crates where they started."


def validate(parameters):
    stacks = parameters.get("stacks")
    if not isinstance(stacks, list) or len(stacks) != 3:
        raise ValueError("exactly three car stacks are required")
    if any(not isinstance(stack, list) or len(stack) > 3 for stack in stacks):
        raise ValueError("at most three crates per car")
    identities = [p for stack in stacks for p in stack]
    if not 1 <= len(identities) <= 6 or len(identities) != len(set(identities)):
        raise ValueError("use one to six different crates")
    if any(p not in COLORS for p in identities):
        raise ValueError("unknown crate label")


def technical_instruction(parameters, origin):
    """Coordinates are test-scene-relative, never copied from the instruction scene."""
    rows = placements(parameters, origin)
    clauses = [f"{LABEL_WORDS[r['id']]}-label crate: table-frame bottom centre ({r['xyz'][0]:.5f}, "
               f"{r['xyz'][1]:.5f}, {r['xyz'][2]:.5f}) m, yaw 0 modulo pi rad"
               for r in rows]
    return "; ".join(clauses) + "; upright, released and settled; leave unused crates at their initial poses."


def support_unit(a,b,centre_a,centre_b,point,normal,force):
    """A direct vertical support from physical box centres, in any orientation."""
    if force<=.005 or abs(normal[2])<=.7 or abs(centre_a[2]-centre_b[2])<.001:
        return None
    lower,upper=(a,b) if centre_a[2]<centre_b[2] else (b,a)
    low,high=sorted((centre_a[2],centre_b[2]))
    if not low-.001<=point[2]<=high+.001:
        return None
    return lower,upper

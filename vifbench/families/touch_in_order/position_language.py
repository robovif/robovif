"""Plain-language referring expressions for the hard level.

The hard toys are identical, so a person names them by where they stand, the
way they would say it out loud: "the leftmost toy", "the one right behind
it", "the toy closest to the robot", "the one in the back-left corner".  No
numbers, coordinates, zones or counting formulas.  One viewpoint per sentence,
said once ("From the robot's side, ..." or "As seen from the camera, ...").

Every description must pick out exactly one toy of the TEST scene with a
quantitative margin (``MARGIN_M`` for extremes / ranks, a +-``CONE_DEG`` cone
with a nearest-in-cone margin for relations); a target with no passing
description makes the whole order undescribable (``describe_order`` returns
None) and the generator rejects it.

Description families, tried in this order for each target:
  1. extremes and landmarks: leftmost / rightmost / nearest / farthest toy, a
     table corner, the middle of the table, next to the green dot;
  2. relative to the previous target: right behind it, just in front of it,
     the next one to its left / right, the one closest to it;
  3. relative to a describable anchor (an extreme toy): just behind the
     leftmost toy, ...;
  4. second from the left / right / front / back (only with clear gaps).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

MARGIN_M = 0.03       # an extreme / ranked toy must lead the runner-up by this much
CONE_DEG = 22.5       # direction relations (8 directions): target within +-22.5 deg
CONE_MARGIN_M = 0.02  # ... and nearer than the next toy in that cone by this much
NEAR_MARGIN_M = 0.025 # "the one closest to X": runner-up farther by this much
CENTRE_MAX_M = 0.06   # "in the middle of the table": within 6 cm of the centre
DOT_MAX_M = 0.12      # "next to the green dot": within 12 cm of the start marker
CAMERA_AZIMUTH_DEG = 75.5  # tabletop_fixed_v1
GREEN_DOT = (-0.20, -0.15)

VIEWS = {
    # name: (preamble, near word, far word)
    "robot": ("From the robot's side", "the robot", "robot"),
    "camera": ("As seen from the camera", "the camera", "camera"),
}


def _frame(view: str) -> tuple[np.ndarray, np.ndarray]:
    """(left, far) unit vectors in table xy for the viewpoint."""
    if view == "robot":            # Panda at -x facing +x; its left is +y
        return np.array([0.0, 1.0]), np.array([1.0, 0.0])
    a = math.radians(CAMERA_AZIMUTH_DEG)
    far = -np.array([math.cos(a), math.sin(a)])     # the camera looks toward -(cos a, sin a)
    left = np.array([-far[1], far[0]])
    return left, far


def _uv(points: dict[str, Any], view: str) -> dict[str, np.ndarray]:
    left, far = _frame(view)
    return {p: np.array([float(np.dot(xy, left)), float(np.dot(xy, far))]) for p, xy in points.items()}


def _extreme(uv, axis: int, sign: float) -> str | None:
    vals = sorted(((sign * v[axis], p) for p, v in uv.items()), reverse=True)
    if len(vals) >= 2 and vals[0][0] - vals[1][0] >= MARGIN_M:
        return vals[0][1]
    return None


def _second(uv, axis: int, sign: float) -> str | None:
    vals = sorted(((sign * v[axis], p) for p, v in uv.items()), reverse=True)
    if len(vals) >= 3 and vals[0][0] - vals[1][0] >= MARGIN_M and vals[1][0] - vals[2][0] >= MARGIN_M:
        return vals[1][1]
    return None


def _corner(uv, su: float, sv: float) -> str | None:
    d = np.array([su, sv]) / math.sqrt(2.0)
    vals = sorted(((float(np.dot(v, d)), p) for p, v in uv.items()), reverse=True)
    if len(vals) >= 2 and vals[0][0] - vals[1][0] >= MARGIN_M:
        return vals[0][1]
    return None


def _nearest_to(points, ref, exclude=(), max_d=None) -> str | None:
    vals = sorted((float(np.linalg.norm(np.asarray(xy) - ref)), p) for p, xy in points.items() if p not in exclude)
    if not vals or (max_d is not None and vals[0][0] > max_d):
        return None
    if len(vals) >= 2 and vals[1][0] - vals[0][0] < NEAR_MARGIN_M:
        return None
    return vals[0][1]


def _in_cone(uv, anchor: str, direction: np.ndarray) -> str | None:
    """Nearest toy within +-CONE_DEG of ``direction`` (in the view frame) from the anchor."""
    a = uv[anchor]
    cands = []
    for p, v in uv.items():
        if p == anchor:
            continue
        d = v - a
        dist = float(np.linalg.norm(d))
        cos = float(np.dot(d, direction)) / max(dist, 1e-9)
        if cos >= math.cos(math.radians(CONE_DEG)):
            cands.append((dist, p))
    cands.sort()
    if not cands or (len(cands) >= 2 and cands[1][0] - cands[0][0] < CONE_MARGIN_M):
        return None
    return cands[0][1]


_D = 1.0 / math.sqrt(2.0)
DIRS = {  # view-frame directions (left, far) and phrasings ("it" = the previous target)
    "behind": (np.array([0.0, 1.0]), ("the one right behind it", "the toy just behind it", "the one directly behind it")),
    "front": (np.array([0.0, -1.0]), ("the one just in front of it", "the toy right in front of it")),
    "left": (np.array([1.0, 0.0]), ("the next one to its left", "the toy just to its left")),
    "right": (np.array([-1.0, 0.0]), ("the next one to its right", "the toy just to its right")),
    "behind-left": (np.array([_D, _D]), ("the one behind it to the left", "the toy diagonally behind it on the left")),
    "behind-right": (np.array([-_D, _D]), ("the one behind it to the right", "the toy diagonally behind it on the right")),
    "front-left": (np.array([_D, -_D]), ("the one in front of it to the left", "the toy diagonally in front of it on the left")),
    "front-right": (np.array([-_D, -_D]), ("the one in front of it to the right", "the toy diagonally in front of it on the right")),
}
ANCHOR_REL = {"behind": "just behind", "front": "just in front of", "left": "just to the left of",
              "right": "just to the right of", "behind-left": "behind and to the left of",
              "behind-right": "behind and to the right of", "front-left": "in front of and to the left of",
              "front-right": "in front of and to the right of"}


def _landmarks(points, uv, view: str):
    """[(part id, phrasings)] of the scene's landmark descriptions that pass their margins."""
    near_word = VIEWS[view][1]
    out = []
    for pid, phr in (
        (_extreme(uv, 0, +1), ("the leftmost toy", "the toy on the far left")),
        (_extreme(uv, 0, -1), ("the rightmost toy", "the toy on the far right")),
        (_extreme(uv, 1, -1), (f"the toy closest to {near_word}", f"the toy nearest {near_word}")),
        (_extreme(uv, 1, +1), (f"the toy farthest from {near_word}", "the toy at the very back")),
        (_corner(uv, +1, +1), ("the toy in the back-left corner",)),
        (_corner(uv, -1, +1), ("the toy in the back-right corner",)),
        (_corner(uv, +1, -1), ("the toy in the front-left corner",)),
        (_corner(uv, -1, -1), ("the toy in the front-right corner",)),
        (_nearest_to(points, np.zeros(2), max_d=CENTRE_MAX_M), ("the toy in the middle of the table",)),
        (_nearest_to(points, np.asarray(GREEN_DOT), max_d=DOT_MAX_M), ("the toy next to the green dot",)),
    ):
        if pid is not None:
            out.append((pid, phr))
    return out


def _seconds(uv):
    out = []
    for pid, phr in (
        (_second(uv, 0, +1), "the second toy from the left"),
        (_second(uv, 0, -1), "the second toy from the right"),
        (_second(uv, 1, -1), "the second toy from the front"),
        (_second(uv, 1, +1), "the second toy from the back"),
    ):
        if pid is not None:
            out.append((pid, phr))
    return out


def describe_order(points: dict[str, Any], order: list[str], view: str = "robot",
                   rng: np.random.Generator | None = None) -> list[str] | None:
    """One phrase per target (in order), or None when some target has no
    description that passes its margin.  ``rng`` picks among equivalent
    phrasings (deterministic per seed)."""
    rng = rng or np.random.default_rng(0)
    uv = _uv(points, view)
    landmarks = _landmarks(points, uv, view)
    phrases: list[str] = []
    prev = None
    for target in order:
        options: list[str] = []
        options += [str(rng.choice(phr)) for pid, phr in landmarks if pid == target]
        if not options and prev is not None:
            for _name, (vec, phr) in DIRS.items():
                if _in_cone(uv, prev, vec) == target:
                    options.append(str(rng.choice(phr)))
            if _nearest_to(points, np.asarray(points[prev]), exclude=(prev,)) == target:
                options.append(str(rng.choice(("the toy closest to it", "the one nearest to it"))))
        if not options:
            for anchor, aphr in landmarks:
                if anchor == target:
                    continue
                for name, (vec, _phr) in DIRS.items():
                    if _in_cone(uv, anchor, vec) == target:
                        options.append(f"the one {ANCHOR_REL[name]} {aphr[0]}")
                if _nearest_to(points, np.asarray(points[anchor]), exclude=(anchor,)) == target:
                    options.append(f"the toy closest to {aphr[0]}")
        if not options:
            options += [phr for pid, phr in _seconds(uv) if pid == target]
        if not options:
            return None
        phrases.append(options[0] if len(options) == 1 else str(options[int(rng.integers(len(options)))]))
        prev = target
    return phrases


def _sequence(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", then ".join(names)


def ordinary_order_text(scene: Any, order: list[str], view: str = "robot",
                        rng: np.random.Generator | None = None) -> str | None:
    """"All the toys look the same. From the robot's side, press the leftmost
    toy, then the one right behind it, ..., in that order. Do not touch any
    other toy." -- or None when the order cannot be described."""
    points = {str(spec["id"]): [float(v) for v in pose["xy"]] for spec, pose in scene.parts}
    phrases = describe_order(points, [str(p) for p in order], view, rng)
    if phrases is None:
        return None
    return (f"All the toys look the same. {VIEWS[view][0]}, press {_sequence(phrases)}, in that order. "
            "Do not touch any other toy.")

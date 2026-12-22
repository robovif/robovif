"""Parametric tabletop manipulanda for benchmark v2 (simulator-agnostic).

Each part is a dataclass of *identity-bearing* parameters (the axes a
counterfactual scene generator may vary one at a time) and compiles to a
neutral artifact bundle: a watertight triangle mesh (OBJ), a material tag,
and a JSON-serializable spec. No simulator imports here — MuJoCo/SAPIEN/USD
adapters consume the bundle downstream.

Units: meters. Parts sit on z=0 (their own base plane).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from assetgen.atomic import atomic_write_text_if_missing


# ---------------------------------------------------------------------------
# Mesh building blocks
# ---------------------------------------------------------------------------

def _prism(polygon: np.ndarray, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    """Extrude a convex CCW polygon (N,2) into a closed prism."""
    n = len(polygon)
    bot = np.column_stack([polygon, np.full(n, z0)])
    top = np.column_stack([polygon, np.full(n, z1)])
    verts = np.vstack([bot, top, [[*polygon.mean(0), z0]], [[*polygon.mean(0), z1]]])
    cb, ct = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, cb, j], [n + i, n + j, ct]]          # caps (bot CW, top CCW)
        faces += [[i, j, n + j], [i, n + j, n + i]]        # side quad
    return verts, np.asarray(faces)


def _annular_prism(
    outer: np.ndarray,
    inner: np.ndarray,
    z0: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrude two same-sized CCW loops into a closed annular prism."""

    if len(outer) != len(inner):
        raise ValueError("annular prism loops must have equal vertex counts")
    n = len(outer)
    outer_bottom = np.column_stack([outer, np.full(n, z0)])
    outer_top = np.column_stack([outer, np.full(n, z1)])
    inner_bottom = np.column_stack([inner, np.full(n, z0)])
    inner_top = np.column_stack([inner, np.full(n, z1)])
    vertices = np.vstack(
        [outer_bottom, outer_top, inner_bottom, inner_top]
    )
    faces = []
    for index in range(n):
        following = (index + 1) % n
        ob, ob_next = index, following
        ot, ot_next = n + index, n + following
        ib, ib_next = 2 * n + index, 2 * n + following
        it, it_next = 3 * n + index, 3 * n + following
        faces += [
            [ob, ob_next, ot_next],
            [ob, ot_next, ot],
            [ib, it_next, ib_next],
            [ib, it, it_next],
            [ot, ot_next, it_next],
            [ot, it_next, it],
            [ob, ib_next, ob_next],
            [ob, ib, ib_next],
        ]
    return vertices, np.asarray(faces)


def _ngon(radius: float, n: int, phase: float = 0.0) -> np.ndarray:
    ang = np.arange(n) * 2 * np.pi / n + phase
    return np.column_stack([radius * np.cos(ang), radius * np.sin(ang)])


def _rounded_rect(w: float, h: float, r: float, seg: int = 4) -> np.ndarray:
    """CCW rounded-rectangle polygon (half-extents w,h; corner radius r)."""
    r = min(r, w * 0.99, h * 0.99)
    cx = [w - r, -(w - r), -(w - r), w - r]
    cy = [h - r, h - r, -(h - r), -(h - r)]
    start = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
    pts = []
    for k in range(4):
        for t in np.linspace(start[k], start[k] + np.pi / 2, seg + 1)[:-1]:
            pts.append([cx[k] + r * np.cos(t), cy[k] + r * np.sin(t)])
    return np.asarray(pts)


def _merge(*pieces: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    verts, faces, off = [], [], 0
    for v, f in pieces:
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    return np.vstack(verts), np.vstack(faces)


def write_obj(path: str | Path, verts: np.ndarray, faces: np.ndarray) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    atomic_write_text_if_missing(path, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------

@dataclass
class Part:
    """Base: subclasses define parameters; compile returns the bundle."""

    material: str = "alu"

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def spec(self) -> dict:
        d = asdict(self)
        d["kind"] = type(self).__name__
        return d

    def compile(self, out_dir: str | Path, name: str) -> dict:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        verts, faces = self.mesh()
        obj = out / f"{name}.obj"
        write_obj(obj, verts, faces)
        bundle = {"spec": self.spec(), "obj": obj.name, "material": self.material}
        atomic_write_text_if_missing(
            out / f"{name}.json",
            json.dumps(bundle["spec"], indent=1, sort_keys=True),
        )
        return bundle


@dataclass
class HexBolt(Part):
    """Hex head + shank + washer flange. Identity axes: head size, height."""

    head_radius: float = 0.011
    head_height: float = 0.006
    shank_radius: float = 0.006
    shank_height: float = 0.006
    washer_radius: float = 0.016
    material: str = "alu"

    def mesh(self):
        washer = _prism(_ngon(self.washer_radius, 24), 0.0, 0.0025)
        head = _prism(_ngon(self.head_radius, 6), 0.0025, 0.0025 + self.head_height)
        z0 = 0.0025 + self.head_height
        shank = _prism(_ngon(self.shank_radius, 16), z0, z0 + self.shank_height)
        return _merge(washer, head, shank)


@dataclass
class BezelButton(Part):
    """Cylindrical bezel + domed cap.

    Identity axes: radius, bezel, material. The cap texture is derived from
    material so visible identity is preserved at the touch point, not only on
    the thin bezel ring.
    """

    radius: float = 0.024
    bezel_height: float = 0.010
    cap_radius_ratio: float = 0.78
    cap_height: float = 0.007
    material: str = "powder_teal"
    cap_material: str = "rubber_cap"

    def bezel_mesh(self):
        cap_radius = self.radius * self.cap_radius_ratio
        clearance = min(0.001, max(0.0003, (self.radius - cap_radius) * 0.25))
        return _annular_prism(
            _ngon(self.radius, 28),
            _ngon(cap_radius + clearance, 28),
            0.0,
            self.bezel_height,
        )

    def cap_mesh(self):
        return _prism(
            _ngon(self.radius * self.cap_radius_ratio, 28),
            0.0,
            self.cap_height,
        )

    def mesh(self):
        bezel = self.bezel_mesh()
        cap_vertices, cap_faces = self.cap_mesh()
        cap_vertices = cap_vertices + np.asarray([0.0, 0.0, self.bezel_height])
        cap = cap_vertices, cap_faces
        return _merge(bezel, cap)


@dataclass
class LatchedPanel(Part):
    """Rounded plate on a base flange with corner posts (fastener bosses).

    Identity axes: width/height, corner radius, post pattern, material.
    """

    width: float = 0.064
    height: float = 0.048
    thickness: float = 0.010
    corner_radius: float = 0.008
    post_radius: float = 0.003
    post_height: float = 0.012
    posts: str = "diagonal"  # diagonal | four | none
    material: str = "powder_sand"

    def mesh(self):
        w, h = self.width / 2, self.height / 2
        flange = _prism(_rounded_rect(w + 0.003, h + 0.003, self.corner_radius), 0.0, 0.003)
        plate = _prism(_rounded_rect(w, h, self.corner_radius), 0.003, 0.003 + self.thickness)
        pieces = [flange, plate]
        corners = {
            "diagonal": [(w - 0.006, h - 0.006), (-(w - 0.006), -(h - 0.006))],
            "four": [(sx * (w - 0.006), sy * (h - 0.006)) for sx in (-1, 1) for sy in (-1, 1)],
            "none": [],
        }[self.posts]
        for cx, cy in corners:
            poly = _ngon(self.post_radius, 12) + np.array([cx, cy])
            pieces.append(_prism(poly, 0.003, 0.003 + self.thickness + self.post_height))
        return _merge(*pieces)


@dataclass
class Token(Part):
    """Flat n-gon token. Identity axes: sides (shape family), radius, material."""

    sides: int = 6
    radius: float = 0.020
    thickness: float = 0.007
    material: str = "powder_red"

    def mesh(self):
        return _prism(_ngon(self.radius, max(3, self.sides)), 0.0, self.thickness)


@dataclass
class Block(Part):
    """Cuboid stacking block.

    Identity axes: width/depth/height, material, and a small top mark code.
    The mesh stays a plain cuboid so the stacking contact surface is flat;
    render backends draw the mark as non-colliding top geometry from ``mark``.
    """

    width: float = 0.040
    depth: float = 0.040
    height: float = 0.024
    material: str = "powder_teal"
    mark: int = 1

    def mesh(self):
        w, d = self.width / 2.0, self.depth / 2.0
        return _prism(
            np.asarray(
                [
                    [-w, -d],
                    [w, -d],
                    [w, d],
                    [-w, d],
                ]
            ),
            0.0,
            self.height,
        )


PART_TYPES = {
    cls.__name__: cls
    for cls in (HexBolt, BezelButton, LatchedPanel, Token, Block)
}


def part_from_spec(spec: dict) -> Part:
    kind = spec.pop("kind")
    return PART_TYPES[kind](**spec)

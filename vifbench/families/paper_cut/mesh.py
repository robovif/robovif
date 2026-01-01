"""Mask -> thin extruded MuJoCo mesh for the paper_cut v2 cutouts.

A cutout is one visual-only mesh geom (owner decision 2026-09-09: extruded
mesh, not pixel strips).  The binary S x S mask is box-filtered to an n x n
grid and its 0.5 isoline is extracted with marching squares, so the outline
interpolates smoothly instead of showing a pixel staircase; each grid cell
contributes its inside polygon (top and bottom faces) and side quads along
the isoline.  No dependency beyond numpy and Pillow.

The mesh is inlined into the MJCF (`<mesh vertex=... face=...>`) so the
renderer needs no asset files on disk (the desk_lamp precedent).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

DEFAULT_N = 120            # grid cells per side (0.15 m cutout -> 1.25 mm cells)
HALF_THICKNESS = 0.0015    # paper slab half thickness (m)
MAX_FACES = 60_000         # hard cap: four cutouts must stay cheap to render
ISO = 0.5


def _cell_polygon(v00, v10, v11, v01, iso=ISO):
    """Inside polygon of one cell in unit coordinates.  Corners are
    (0,0),(1,0),(1,1),(0,1) with values v00,v10,v11,v01.  Returns a list of
    (x, y, on_isoline)."""
    corners = [((0.0, 0.0), v00), ((1.0, 0.0), v10), ((1.0, 1.0), v11), ((0.0, 1.0), v01)]
    poly = []
    for i in range(4):
        (p, a), (q, b) = corners[i], corners[(i + 1) % 4]
        if a >= iso:
            poly.append((p[0], p[1], False))
        if (a >= iso) != (b >= iso):
            t = (iso - a) / (b - a)
            poly.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, True))
    return poly


def extruded_mesh(mask: np.ndarray, size_m: float, n: int = DEFAULT_N,
                  half_t: float = HALF_THICKNESS) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (V, 3) and triangle faces (F, 3) of a slab of side `size_m`
    whose outline is the mask's 0.5 isoline.  Local frame: x right, y up
    (image row 0 = top), z = slab normal; centred on the mask square."""
    mask = np.asarray(mask)
    im = Image.fromarray(((mask > 0.5) * 255).astype(np.uint8)).resize((n, n), Image.BOX)
    g = np.pad(np.asarray(im, float) / 255.0, 1)     # zero border closes the outline
    cell = size_m / n
    verts: dict[tuple, int] = {}
    faces: list[tuple[int, int, int]] = []

    def vid(x, y, z):
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in verts:
            verts[key] = len(verts)
        return verts[key]

    H = g.shape[0]
    for r in range(H - 1):
        for c in range(H - 1):
            v00, v10 = g[r + 1, c], g[r + 1, c + 1]      # rows go down, y goes up
            v11, v01 = g[r, c + 1], g[r, c]
            if max(v00, v10, v11, v01) < ISO:
                continue
            poly = _cell_polygon(v00, v10, v11, v01)
            if len(poly) < 3:
                continue
            pts = [((c + px - H / 2 + 0.5) * cell, (H / 2 - 0.5 - r - 1 + py) * cell, b)
                   for px, py, b in poly]
            top = [vid(x, y, half_t) for x, y, _ in pts]
            bot = [vid(x, y, -half_t) for x, y, _ in pts]
            for i in range(1, len(pts) - 1):
                faces.append((top[0], top[i], top[i + 1]))
                faces.append((bot[0], bot[i + 1], bot[i]))
            for i in range(len(pts)):
                j = (i + 1) % len(pts)
                if pts[i][2] and pts[j][2]:
                    faces.append((top[i], bot[i], bot[j]))
                    faces.append((top[i], bot[j], top[j]))
    V = np.zeros((len(verts), 3))
    for (x, y, z), i in verts.items():
        V[i] = (x, y, z)
    F = np.asarray(faces, int).reshape(-1, 3)
    if len(F) == 0:
        raise ValueError("empty mask: no faces")
    if len(F) > MAX_FACES:
        raise ValueError(f"cutout mesh too dense: {len(F)} faces > {MAX_FACES}")
    return V, F


def mesh_xml(name: str, V: np.ndarray, F: np.ndarray) -> str:
    """Inline `<mesh>` asset element."""
    vs = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in V)
    fs = " ".join(f"{a} {b} {c}" for a, b, c in F)
    return f'<mesh name="{name}" vertex="{vs}" face="{fs}"/>'


def cutout_mesh_xml(name: str, mask: np.ndarray, size_m: float, n: int = DEFAULT_N) -> tuple[str, int]:
    """Asset element for one cutout; returns (xml, n_faces)."""
    V, F = extruded_mesh(mask, size_m, n=n)
    return mesh_xml(name, V, F), len(F)


def mesh_extent(V: np.ndarray) -> tuple[float, float]:
    """(width, height) of the slab footprint in metres."""
    return float(V[:, 0].max() - V[:, 0].min()), float(V[:, 1].max() - V[:, 1].min())

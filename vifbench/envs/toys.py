"""Procedural cute "pressable" toy models for the VIF-bench touch family.

Pure numpy -> MuJoCo MJCF primitives (ellipsoid / sphere / capsule / cylinder
+ tiny generated cone meshes).  No downloaded assets, no licence issues.

Every geom is VISUAL-ONLY (contype=0 conaffinity=0 group=1, zero mass via
density=0 handled by the caller's collision geoms), so a toy can replace a
touch part's visuals without touching its collision geoms.

Frame convention: base rests on z=0, toy centred on the z axis, "face" looks
toward +x.  Footprint ~4-5.5 cm, height ~3-5 cm, matching touch_in_order part
radii (0.018-0.025 m).

API
---
    toy_fragment(name, prefix, pos=(0,0,0), yaw=0.0, mono=False, color=None)
        -> (asset_xml, body_xml)      # splice into any MJCF
    standalone_xml(name, mono=False)  # self-contained model for viewing
    TOY_NAMES                         # ordered design list

mono=True gives the single-colour variant (every part in the body colour,
only the eyes keep their black/white beads) for identical-looking copies;
`color=` overrides the body colour (useful for mono copies in other hues).

    python toys.py OUTDIR    # writes OUTDIR/<name>.xml and <name>_mono.xml
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------- math

def _quat(R: np.ndarray) -> np.ndarray:
    m = R
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def z_to(v) -> np.ndarray:
    """Rotation taking +z onto v."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, v))
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        return Rx(math.pi)
    a = np.cross(z, v)
    s = np.linalg.norm(a)
    k = a / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ang = math.atan2(s, c)
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def surf(c, radii, d):
    """Point + outward normal on an ellipsoid (centre c, radii) along dir d."""
    c, r, d = (np.asarray(x, float) for x in (c, radii, d))
    d = d / np.linalg.norm(d)
    t = 1.0 / math.sqrt(float(np.sum(d * d / (r * r))))
    p = c + t * d
    n = (p - c) / (r * r)
    return p, n / np.linalg.norm(n)


def sph_dir(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


# ------------------------------------------------------------------ palette

BLACK = (0.06, 0.05, 0.07, 1)
WHITE = (0.98, 0.98, 0.96, 1)
PINK = (1.0, 0.55, 0.68, 1)
CHEEK = (1.0, 0.45, 0.55, 1)
ORANGE = (1.0, 0.52, 0.08, 1)


class Toy:
    def __init__(self, name: str, color):
        self.name = name
        self.color = tuple(color)
        self.geoms: list[dict] = []
        self.cones: dict[str, tuple[float, float]] = {}

    def add(self, gtype, size, pos, R=None, color=None, role="part"):
        self.geoms.append(dict(type=gtype, size=np.atleast_1d(size).astype(float), pos=np.asarray(pos, float),
                               R=np.eye(3) if R is None else np.asarray(R, float),
                               color=self.color if color is None else tuple(color), role=role))

    # shorthand
    def sphere(self, r, pos, color=None, role="part"):
        self.add("sphere", [r], pos, None, color, role)

    def ell(self, radii, pos, R=None, color=None, role="part"):
        self.add("ellipsoid", radii, pos, R, color, role)

    def cap(self, a, b, r, color=None, role="part"):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        self.add("capsule", [r, L / 2], (a + b) / 2, z_to(b - a), color, role)

    def cyl(self, r, half, pos, R=None, color=None, role="part"):
        self.add("cylinder", [r, half], pos, R, color, role)

    def cone(self, r, h, base, axis, color=None, role="part"):
        key = f"cone_{int(round(r * 1e5))}_{int(round(h * 1e5))}"
        self.cones[key] = (r, h)
        self.add("mesh:" + key, [0], base, z_to(axis), color, role)

    def chain(self, pts, r, color=None, role="part"):
        for a, b in zip(pts[:-1], pts[1:]):
            self.cap(a, b, r, color, role)

    def eye(self, p, n, r=0.0034, up=(0, 0, 1)):
        n = np.asarray(n, float)
        self.sphere(r, p - n * 0.25 * r, BLACK, "eye")
        upv = np.asarray(up, float)
        upv = upv - np.dot(upv, n) * n
        upv = upv / (np.linalg.norm(upv) + 1e-12)
        self.sphere(r * 0.36, p + n * 0.55 * r + upv * 0.38 * r, WHITE, "eye")

    def dot_on(self, c, radii, d, a, thick, color=None, role="part"):
        p, n = surf(c, radii, d)
        self.ell([a, a, thick], p - n * thick * 0.3, z_to(n), color, role)
        return p, n


# ------------------------------------------------------------------ designs

def mouse():
    t = Toy("mouse", (0.70, 0.52, 1.00, 1))
    C, Rb = np.array([0.0, 0, 0.0175]), np.array([0.026, 0.020, 0.0175])
    t.ell(Rb, C, role="body")
    # snout (front taper)
    t.ell([0.011, 0.010, 0.0085], [0.019, 0, 0.0145])
    t.sphere(0.0036, [0.0305, 0, 0.0150], PINK)
    for s in (-1, 1):
        ep, en = surf(C, Rb, sph_dir(s * 24, 38))
        t.eye(ep, en, 0.0031)
        # round ears: discs facing forward, tilted back
        ec = np.array([0.003, s * 0.0125, 0.0335])
        R = Rz(s * 0.35) @ Ry(math.pi / 2 - 0.35)
        t.cyl(0.0095, 0.0012, ec, R)
        t.cyl(0.0063, 0.0012, ec + R @ np.array([0, 0, 0.0009]), R, PINK)
        t.sphere(0.0022, [0.020, s * 0.007, 0.0130], CHEEK)
    # curly tail: runs back along the table then curls up into a loop
    pts = [[-0.022 - 0.010 * u, 0.0, 0.004] for u in np.linspace(0, 1, 4)]
    for ang in np.linspace(0, 1.7 * math.pi, 16)[1:]:
        pts.append([-0.032 - 0.007 * math.sin(ang), 0.004 * ang / math.pi, 0.004 + 0.007 * (1 - math.cos(ang))])
    t.chain(pts, 0.0017, PINK)
    return t


def duck():
    t = Toy("duck", (1.0, 0.84, 0.08, 1))
    t.ell([0.025, 0.019, 0.0155], [-0.002, 0, 0.0155], role="body")
    t.ell([0.008, 0.006, 0.010], [-0.022, 0, 0.022], Ry(-0.7))     # tail tuft
    for s in (-1, 1):
        t.ell([0.012, 0.004, 0.0075], [-0.004, s * 0.0175, 0.018], Rz(s * 0.12) @ Rx(s * 0.25))  # wings
    H, hr = np.array([0.011, 0, 0.0355]), 0.0125
    t.sphere(hr, H, role="body")
    t.ell([0.0085, 0.0068, 0.0028], H + [0.0125, 0, -0.0025], Ry(0.12), ORANGE)
    for s in (-1, 1):
        ep, en = surf(H, [hr] * 3, sph_dir(s * 42, 18))
        t.eye(ep, en, 0.0028)
        t.sphere(0.0022, surf(H, [hr] * 3, sph_dir(s * 60, -12))[0], CHEEK)
    return t


def chick():
    t = Toy("chick", (1.0, 0.58, 0.10, 1))
    C, Rb = np.array([0, 0, 0.0215]), np.array([0.021, 0.021, 0.022])
    t.ell(Rb, C, role="body")
    for k, (dx, el) in enumerate(((-0.003, 0.0), (0.0, 0.3), (0.003, -0.3))):
        t.ell([0.0022, 0.0022, 0.006], [dx, 0, 0.0445], Ry(el - 0.2))
    t.cone(0.0042, 0.0075, [0.0195, 0, 0.0225], [1, 0, -0.12], (1.0, 0.85, 0.15, 1))
    for s in (-1, 1):
        ep, en = surf(C, Rb, sph_dir(s * 30, 22))
        t.eye(ep, en, 0.0031)
        t.ell([0.008, 0.003, 0.010], surf(C, Rb, sph_dir(s * 95, -5))[0], Rz(s * 0.0) @ Rx(s * 0.3) @ Ry(0.5))
        t.sphere(0.0024, surf(C, Rb, sph_dir(s * 50, 5))[0], CHEEK)
        t.ell([0.006, 0.0035, 0.0018], [0.011, s * 0.008, 0.0015], None, (1.0, 0.85, 0.15, 1))
    return t


def ladybug():
    t = Toy("ladybug", (0.92, 0.10, 0.10, 1))
    C, Rb = np.array([-0.003, 0, 0.002]), np.array([0.024, 0.021, 0.022])
    t.ell(Rb, C, role="body")
    H = np.array([0.019, 0, 0.004])
    t.ell([0.010, 0.012, 0.009], H, None, BLACK)
    # centre seam
    seam = [surf(C, Rb, sph_dir(0, e))[0] + 0 for e in np.linspace(25, 155, 14)]
    t.chain(seam, 0.0009, BLACK)
    for az, el, a in ((40, 50, 0.0042), (-40, 50, 0.0042), (110, 45, 0.0045), (-110, 45, 0.0045),
                      (160, 40, 0.0035), (-160, 40, 0.0035), (70, 22, 0.0035), (-70, 22, 0.0035), (180, 75, 0.0)):
        if a:
            t.dot_on(C, Rb, sph_dir(az, el), a, 0.0012, BLACK)
    for s in (-1, 1):
        ep, en = surf(H, [0.010, 0.012, 0.009], sph_dir(s * 35, 30))
        t.sphere(0.0026, ep, WHITE, "eye")
        t.sphere(0.0013, ep + en * 0.0017, BLACK, "eye")
        a = H + [0.004, s * 0.004, 0.008]
        b = H + [0.012, s * 0.011, 0.016]
        t.cap(a, b, 0.0007, BLACK)
        t.sphere(0.0018, b, BLACK)
    return t


def penguin():
    t = Toy("penguin", (0.16, 0.30, 0.85, 1))
    C, Rb = np.array([0, 0, 0.024]), np.array([0.019, 0.019, 0.024])
    t.ell(Rb, C, role="body")
    t.ell([0.010, 0.014, 0.017], [0.0105, 0, 0.0195], None, (0.98, 0.95, 0.85, 1))
    t.cone(0.0038, 0.0075, [0.0175, 0, 0.0300], [1, 0, -0.15], ORANGE)
    for s in (-1, 1):
        ep, en = surf(C, Rb, sph_dir(s * 28, 28))
        t.eye(ep, en, 0.0030)
        t.sphere(0.0024, surf(C, Rb, sph_dir(s * 48, 14))[0], CHEEK)
        t.ell([0.005, 0.0028, 0.012], [0.000, s * 0.0195, 0.019], Rx(s * -0.35) @ Ry(0.25))
        t.ell([0.0065, 0.0040, 0.0018], [0.012, s * 0.0075, 0.0015], None, ORANGE)
    return t


def frog():
    t = Toy("frog", (0.40, 0.85, 0.18, 1))
    C, Rb = np.array([0, 0, 0.0115]), np.array([0.025, 0.022, 0.0145])
    t.ell(Rb, C, role="body")
    for s in (-1, 1):
        E = np.array([0.010, s * 0.010, 0.025])
        t.sphere(0.0080, E, role="body")
        t.sphere(0.0058, E + [0.0035, s * 0.0007, 0.0012], WHITE, "eye")
        t.eye(E + [0.0086, s * 0.0011, 0.0014], [1, 0, 0.05], 0.0031)
        t.sphere(0.0034, surf(C, Rb, sph_dir(s * 42, 8))[0], CHEEK)
        t.ell([0.007, 0.0045, 0.0022], [0.020, s * 0.014, 0.0018], Rz(s * 0.4))
        t.ell([0.008, 0.005, 0.0025], [-0.012, s * 0.019, 0.0020], Rz(s * -0.5))
    mouth = [surf(C, Rb, sph_dir(a, 6))[0] + np.array([0.0006, 0, 0]) for a in np.linspace(-28, 28, 9)]
    mouth = [m + np.array([0, 0, 0.0018 * (1 - (k - 4) ** 2 / 16) * -1]) for k, m in enumerate(mouth)]
    t.chain(mouth, 0.0008, (0.15, 0.35, 0.05, 1))
    t.dot_on(C, Rb, sph_dir(180, 60), 0.004, 0.001, (0.25, 0.65, 0.10, 1))
    t.dot_on(C, Rb, sph_dir(150, 45), 0.003, 0.001, (0.25, 0.65, 0.10, 1))
    return t


def hedgehog():
    t = Toy("hedgehog", (0.78, 0.38, 0.12, 1))
    C, Rb = np.array([-0.003, 0, 0.0125]), np.array([0.022, 0.020, 0.0165])
    t.ell(Rb, C, role="body")
    face = (1.0, 0.82, 0.55, 1)
    F = np.array([0.013, 0, 0.0115])
    t.ell([0.012, 0.0115, 0.0095], F, Ry(0.15), face)
    t.ell([0.007, 0.0045, 0.0045], F + [0.0105, 0, -0.0005], Ry(0.1), face)
    t.sphere(0.0025, F + [0.0178, 0, 0.0001], BLACK)
    for s in (-1, 1):
        t.eye(F + [0.0093, s * 0.0058, 0.0042], [0.7, s * 0.55, 0.45], 0.0024)
        t.sphere(0.0020, F + [0.0085, s * 0.0085, -0.0010], CHEEK)
    rng = np.random.default_rng(3)
    for el in (20, 40, 60, 80):
        n_az = {20: 16, 40: 13, 60: 9, 80: 4}[el]
        for k in range(n_az):
            az = 360 * (k + 0.5 * (el // 20 % 2)) / n_az
            d = sph_dir(az, el)
            if d[0] > 0.45 and el < 70:   # leave face clear
                continue
            p, n = surf(C, Rb, d)
            t.cone(0.0042, 0.0085 + 0.0012 * rng.random(), p - n * 0.0015, n + np.array([-0.35, 0, 0.15]))
    return t


def fish():
    t = Toy("fish", (0.05, 0.78, 0.88, 1))
    C, Rb = np.array([0.002, 0, 0.0205]), np.array([0.021, 0.0155, 0.0185])
    t.ell(Rb, C, role="body")
    fin = (1.0, 0.45, 0.25, 1)
    for s in (-1, 1):
        t.ell([0.0085, 0.0020, 0.0050], [-0.025, 0, 0.0205 + s * 0.0058], Ry(s * 0.75), fin)
        ep, en = surf(C, Rb, sph_dir(s * 48, 18))
        t.sphere(0.0050, ep - en * 0.001, WHITE, "eye")
        t.eye(ep + en * 0.0028 + np.array([0.0012, 0, 0]), en, 0.0030)
        t.ell([0.006, 0.0012, 0.0035], [0.000, s * 0.0155, 0.0135], Rz(s * 0.35) @ Ry(0.5), fin)
        t.sphere(0.0022, surf(C, Rb, sph_dir(s * 40, -12))[0], CHEEK)
    t.ell([0.0095, 0.0015, 0.0055], [-0.004, 0, 0.0385], Ry(0.4), fin)
    t.ell([0.0032, 0.0040, 0.0026], [0.0225, 0, 0.0170], None, fin)
    for az, el in ((150, 40), (-150, 40), (180, 15), (170, 62)):   # scale dots
        t.dot_on(C, Rb, sph_dir(az, el), 0.0030, 0.0010, (1.0, 0.92, 0.25, 1))
    t.ell([0.010, 0.010, 0.0015], [0, 0, 0.0015], None, fin)   # little stand
    return t


def mushroom():
    t = Toy("mushroom", (0.95, 0.12, 0.18, 1))
    stem = (1.0, 0.93, 0.70, 1)
    t.ell([0.0120, 0.0120, 0.016], [0, 0, 0.0140], None, stem)
    t.cyl(0.013, 0.0015, [0, 0, 0.0015], None, stem)
    C, Rb = np.array([0, 0, 0.0300]), np.array([0.0245, 0.0245, 0.0165])
    t.ell(Rb, C, role="body")
    t.ell([0.023, 0.023, 0.0035], [0, 0, 0.0292], None, (0.98, 0.85, 0.65, 1))
    for az, el, a in ((0, 90, 0.0045), (20, 52, 0.0038), (140, 55, 0.0040), (260, 50, 0.0040),
                      (80, 30, 0.0032), (200, 28, 0.0032), (320, 30, 0.0032), (-30, 25, 0.0030), (110, 70, 0.0030)):
        p, n = surf(C, Rb, sph_dir(az, el))
        if p[2] > 0.0335:
            t.ell([a, a, 0.0011], p - n * 0.0003, z_to(n), WHITE)
    for s in (-1, 1):
        t.eye(np.array([0.0113, s * 0.0045, 0.0165]), [1, s * 0.35, 0.05], 0.0024)
        t.sphere(0.0018, [0.0108, s * 0.0080, 0.0125], CHEEK)
    return t


def bear():
    t = Toy("bear", (1.0, 0.50, 0.62, 1))
    t.ell([0.020, 0.020, 0.012], [0, 0, 0.012], role="body")
    H, hr = np.array([0.003, 0, 0.030]), 0.0155
    t.sphere(hr, H, role="body")
    mz = (1.0, 0.85, 0.80, 1)
    t.ell([0.0065, 0.0085, 0.0055], H + [0.0125, 0, -0.0040], None, mz)
    t.ell([0.0025, 0.0034, 0.0021], H + [0.0186, 0, -0.0020], None, BLACK)
    for s in (-1, 1):
        E = H + np.array([-0.002, s * 0.0115, 0.0110])
        t.sphere(0.0058, E, role="body")
        t.sphere(0.0036, E + [0.0035, s * 0.0005, 0.0], mz)
        ep, en = surf(H, [hr] * 3, sph_dir(s * 30, 20))
        t.eye(ep, en, 0.0028)
        t.sphere(0.0025, surf(H, [hr] * 3, sph_dir(s * 52, -10))[0], CHEEK)
        t.ell([0.007, 0.0045, 0.0040], [0.013, s * 0.010, 0.0040], None)    # feet
        t.ell([0.0035, 0.0028, 0.0024], [0.0192, s * 0.010, 0.0048], None, mz)
        t.ell([0.0045, 0.0045, 0.008], [0.004, s * 0.017, 0.013], Rx(s * -0.5))  # arms
    return t


def whale():
    t = Toy("whale", (0.18, 0.45, 1.0, 1))
    C, Rb = np.array([0.0, 0, 0.0165]), np.array([0.0265, 0.020, 0.0165])
    t.ell(Rb, C, role="body")
    belly = (0.75, 0.90, 1.0, 1)
    t.ell([0.020, 0.016, 0.0075], [0.006, 0, 0.0075], None, belly)
    # tail flukes, raised
    t.cap([-0.022, 0, 0.014], [-0.031, 0, 0.026], 0.0045)
    for s in (-1, 1):
        t.ell([0.0055, 0.0090, 0.0016], [-0.033, s * 0.0068, 0.030], Rz(s * 0.45) @ Ry(-0.35))
        ep, en = surf(C, Rb, sph_dir(s * 42, 12))
        t.eye(ep, en, 0.0030)
        t.sphere(0.0026, surf(C, Rb, sph_dir(s * 54, -4))[0], CHEEK)
        t.ell([0.008, 0.0016, 0.0045], [0.006, s * 0.020, 0.008], Rz(s * 0.4) @ Rx(s * 0.5))
    # water spout
    sp = (0.55, 0.85, 1.0, 1)
    t.cap([0.004, 0, 0.032], [0.004, 0, 0.039], 0.0012, sp)
    for a in (-1, 0, 1):
        t.sphere(0.0022, [0.004 + 0.0025 * abs(a), a * 0.0035, 0.0405 - 0.001 * abs(a)], sp)
    smile = [surf(C, Rb, sph_dir(a, -2))[0] + np.array([0.0005, 0, 0]) for a in np.linspace(-25, 25, 7)]
    t.chain(smile, 0.0007, (0.08, 0.20, 0.55, 1))
    return t


def bee():
    t = Toy("bee", (1.0, 0.76, 0.05, 1))
    C, Rb = np.array([0, 0, 0.019]), np.array([0.024, 0.019, 0.019])
    t.ell(Rb, C, role="body")
    for x in (-0.012, -0.002, 0.008):
        k = math.sqrt(1 - (x / Rb[0]) ** 2) * 1.02
        t.ell([0.0032, Rb[1] * k, Rb[2] * k], C + [x, 0, 0], None, BLACK)
    t.cone(0.0028, 0.006, [-0.0235, 0, 0.0185], [-1, 0, 0], BLACK)
    for s in (-1, 1):
        ep, en = surf(C, Rb, sph_dir(s * 30, 18))
        t.eye(ep, en, 0.0030)
        t.sphere(0.0023, surf(C, Rb, sph_dir(s * 45, 0))[0], CHEEK)
        t.ell([0.0090, 0.0060, 0.0013], [-0.004, s * 0.0085, 0.0405], Rz(s * 0.3) @ Rx(s * 0.45) @ Ry(0.2),
              (0.80, 0.95, 1.0, 1))
        a = np.array([0.016, s * 0.004, 0.032])
        b = a + [0.004, s * 0.004, 0.010]
        t.cap(a, b, 0.0007, BLACK)
        t.sphere(0.0019, b, BLACK)
    return t


def snail():
    t = Toy("snail", (0.45, 0.30, 0.95, 1))
    body = (0.80, 0.95, 0.20, 1)
    t.ell([0.026, 0.0095, 0.0060], [0.002, 0, 0.0060], None, body)
    t.ell([0.0075, 0.0072, 0.0105], [0.019, 0, 0.0135], Ry(-0.25), body)
    for s in (-1, 1):
        a = np.array([0.021, s * 0.0035, 0.022])
        b = a + [0.004, s * 0.003, 0.009]
        t.cap(a, b, 0.0011, body)
        t.sphere(0.0026, b, body)
        t.eye(b + [0.0020, 0, 0.0005], [1, 0, 0.1], 0.0017)
        t.sphere(0.0018, [0.0245, s * 0.0055, 0.0115], CHEEK)
    # spiral shell: big disc-like ellipsoid + raised spiral groove
    S = np.array([-0.005, 0, 0.022])
    t.ell([0.0175, 0.0130, 0.0175], S, role="body")
    pts = []
    for k in range(40):
        u = k / 39
        ang = u * 2.6 * math.pi
        r = 0.0155 * (1 - 0.88 * u)
        pts.append(S + [r * math.cos(ang), 0, r * math.sin(ang)])
    for s in (-1, 1):
        ps = [p + np.array([0, s * (0.0130 * math.sqrt(max(0.05, 1 - ((p[0] - S[0]) ** 2 + (p[2] - S[2]) ** 2) / 0.0175 ** 2))), 0]) for p in pts]
        t.chain(ps, 0.0013, (1.0, 0.55, 0.85, 1))
    return t


def robot():
    t = Toy("robot", (0.98, 0.30, 0.70, 1))
    C, Rb = np.array([0, 0, 0.0225]), np.array([0.0185, 0.0185, 0.0225])
    t.ell(Rb, C, role="body")
    t.cyl(0.0165, 0.0018, [0, 0, 0.0018], None, (0.35, 0.25, 0.60, 1))
    # visor
    visor = (0.12, 0.10, 0.25, 1)
    V = np.array([0.0062, 0, 0.0270])
    t.ell([0.0135, 0.0135, 0.0075], V, None, visor)
    for s in (-1, 1):
        p = np.array([0.0181, s * 0.0058, 0.0285])
        t.sphere(0.0030, p, (0.35, 1.0, 0.95, 1), "eye")
        t.sphere(0.0011, p + [0.0024, s * 0.0003, 0.0011], WHITE, "eye")
        t.cyl(0.0042, 0.0025, [0, s * 0.0190, 0.026], Rx(math.pi / 2), (1.0, 0.85, 0.15, 1))
        t.cap([0.0035, s * 0.017, 0.016], [0.010, s * 0.020, 0.008], 0.0022, (1.0, 0.85, 0.15, 1))
    t.cap([0, 0, 0.0445], [0, 0, 0.0505], 0.0009, (0.35, 0.25, 0.60, 1))
    t.sphere(0.0030, [0, 0, 0.052], (1.0, 0.85, 0.15, 1))
    t.ell([0.0035, 0.0035, 0.0012], surf(C, Rb, sph_dir(0, -10))[0] + [0.0002, 0, 0], Ry(math.pi / 2 + 0.17),
          (0.35, 1.0, 0.95, 1))
    return t


def cat():
    t = Toy("cat", (0.20, 0.82, 0.65, 1))
    C, Rb = np.array([0, 0, 0.0175]), np.array([0.022, 0.022, 0.0185])
    t.ell(Rb, C, role="body")
    inner = PINK
    for s in (-1, 1):
        base = np.array([0.004, s * 0.011, 0.031])
        ax = np.array([0.15, s * 0.45, 1.0])
        t.cone(0.0075, 0.0115, base, ax)
        t.cone(0.0042, 0.0072, base + np.array([0.0035, 0, 0.0005]), ax, inner)
        ep, en = surf(C, Rb, sph_dir(s * 28, 18))
        t.eye(ep, en, 0.0032)
        t.sphere(0.0026, surf(C, Rb, sph_dir(s * 44, 2))[0], CHEEK)
        for dz in (-0.0015, 0.0015):  # whiskers
            a = surf(C, Rb, sph_dir(s * 22, 5))[0] + [0, s * 0.002, dz]
            t.cap(a, a + [0.003, s * 0.010, dz * 1.5], 0.00045, (0.10, 0.35, 0.30, 1))
        t.ell([0.0055, 0.0045, 0.0030], [0.017, s * 0.008, 0.0025], None)
    t.ell([0.0024, 0.0030, 0.0018], surf(C, Rb, sph_dir(0, 8))[0], Ry(math.pi / 2), PINK)
    tail = [[-0.020 - 0.004 * math.sin(u * 2), 0.012 * math.sin(u * 2.6), 0.004 + 0.022 * u * u] for u in np.linspace(0, 1, 12)]
    t.chain(tail, 0.0028)
    # forehead stripes
    for az in (-12, 0, 12):
        t.dot_on(C, Rb, sph_dir(az, 62), 0.0022, 0.0009, (0.10, 0.60, 0.48, 1))
    return t


def turtle():
    t = Toy("turtle", (0.10, 0.62, 0.30, 1))
    skin = (0.70, 0.92, 0.35, 1)
    C, Rb = np.array([-0.003, 0, 0.007]), np.array([0.022, 0.019, 0.019])
    t.ell([0.023, 0.020, 0.0035], [-0.003, 0, 0.0055], None, (1.0, 0.85, 0.30, 1))  # rim
    t.ell(Rb, C, role="body")
    # shell plates
    pl = (0.45, 0.85, 0.35, 1)
    t.dot_on(C, Rb, [0, 0, 1], 0.0068, 0.0013, pl)
    for k in range(6):
        t.dot_on(C, Rb, sph_dir(k * 60 + 30, 42), 0.0050, 0.0013, pl)
    H = np.array([0.0235, 0, 0.012])
    t.sphere(0.0080, H, skin)
    t.cap([0.014, 0, 0.007], H, 0.0055, skin)
    for s in (-1, 1):
        ep, en = surf(H, [0.008] * 3, sph_dir(s * 40, 22))
        t.eye(ep, en, 0.0022)
        t.sphere(0.0016, surf(H, [0.008] * 3, sph_dir(s * 58, -15))[0], CHEEK)
        for x in (0.012, -0.016):
            t.ell([0.0050, 0.0045, 0.0035], [x, s * 0.017, 0.0032], None, skin)
    t.cone(0.0030, 0.006, [-0.022, 0, 0.004], [-1, 0, 0.1], skin)
    return t


DESIGNS = [mouse, duck, chick, ladybug, penguin, frog, hedgehog, fish, mushroom, bear, whale, bee, snail, robot, cat, turtle]
TOY_NAMES = [f.__name__ for f in DESIGNS]
_BY_NAME = dict(zip(TOY_NAMES, DESIGNS))


SQUISH_Z = 0.75                     # full-travel transient; retained height: touch_toys.TOY_PRESSED_HEIGHT
SQUISH_XY = 1.0 / math.sqrt(SQUISH_Z)   # ... and ~1.15x wider (volume-preserving)


def _perp(a):
    p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
    p /= np.linalg.norm(p)
    return p, np.cross(a, p)


def squish(t: Toy, sz: float = SQUISH_Z, sxy: float | None = None) -> Toy:
    """Pressed variant: scale about the base centre by diag(sxy, sxy, sz).

    Ellipsoids/spheres are transformed exactly (SVD of S R diag(r)); capsules,
    cylinders and cones follow their axis; eye beads keep their round shape
    but ride the deformed surface."""
    sxy = (1.0 / math.sqrt(sz)) if sxy is None else sxy
    S = np.diag([sxy, sxy, sz])
    out = Toy(t.name + "_squished", t.color)
    for g in t.geoms:
        g = dict(g)
        typ, R, size = g["type"], g["R"], g["size"]
        g["pos"] = S @ g["pos"]
        if g["role"] == "eye":
            pass
        elif typ in ("sphere", "ellipsoid"):
            radii = np.repeat(size[0], 3) if typ == "sphere" else size[:3]
            U, sig, _ = np.linalg.svd(S @ R @ np.diag(radii))
            if np.linalg.det(U) < 0:
                U[:, 2] *= -1
            g.update(type="ellipsoid", size=sig, R=U)
        else:
            a = R[:, 2]
            na = S @ a
            p1, p2 = _perp(a)
            rs = math.sqrt(np.linalg.norm(S @ p1) * np.linalg.norm(S @ p2))
            ls = float(np.linalg.norm(na))
            g["R"] = z_to(na)
            if typ.startswith("mesh:"):
                r, h = t.cones[typ[5:]]
                key = f"cone_{int(round(r * rs * 1e5))}_{int(round(h * ls * 1e5))}"
                out.cones[key] = (r * rs, h * ls)
                g["type"] = "mesh:" + key
            else:
                g["size"] = np.array([size[0] * rs, size[1] * ls])
        out.geoms.append(g)
    return out


def build(name: str, squished: bool = False) -> Toy:
    t = _BY_NAME[name]()
    return squish(t) if squished else t


# ------------------------------------------------------------------ MJCF out

def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def _cone_vertices(r, h, n=28):
    pts = [[r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0.0] for k in range(n)]
    pts.append([0, 0, h])
    return " ".join(_f(p) for p in pts)


def toy_fragment(name: str, prefix: str, pos=(0, 0, 0), yaw: float = 0.0, mono: bool = False, color=None,
                 group: int = 1, massless: bool = True, scale: float = 1.0,
                 body_name: str | None = None, squished: bool = False) -> tuple[str, str]:
    """(asset_xml, body_xml) for one toy instance; all geoms visual-only.

    `scale` uniformly scales the toy about its base centre; `squished` gives
    the pressed variant (see `squish`)."""
    t = build(name, squished)
    sc = float(scale)
    body_c = tuple(color) if color is not None else t.color
    assets = [f'<material name="{prefix}plastic" specular="0.35" shininess="0.55" reflectance="0"/>']
    for key, (r, h) in t.cones.items():
        assets.append(f'<mesh name="{prefix}{key}" vertex="{_cone_vertices(r * sc, h * sc)}"/>')
    lines = [f'<body name="{body_name or prefix + "toy"}" pos="{_f(pos)}" quat="{_f(_quat(Rz(yaw)))}">']
    for i, g in enumerate(t.geoms):
        if g["role"] == "body" or (color is not None and g["color"] == t.color):
            rgba = body_c
        elif mono and g["role"] != "eye":
            rgba = body_c
        else:
            rgba = g["color"]
        typ = g["type"]
        mass_attr = ' mass="0"' if massless else ""
        extra = ""
        if typ.startswith("mesh:"):
            extra = f' mesh="{prefix}{typ[5:]}"'
            typ = "mesh"
            size_attr = ""
        else:
            size_attr = f' size="{_f(g["size"] * sc)}"'
        lines.append(
            f'  <geom name="{prefix}g{i}" type="{typ}"{size_attr}{extra} pos="{_f(g["pos"] * sc)}" quat="{_f(_quat(g["R"]))}" '
            f'rgba="{_f(rgba)}" material="{prefix}plastic" contype="0" conaffinity="0" group="{group}"{mass_attr}/>'
        )
    lines.append("</body>")
    return "\n".join(assets), "\n".join(lines)


def standalone_xml(name: str, mono: bool = False, squished: bool = False) -> str:
    a, b = toy_fragment(name, f"{name}_", mono=mono, massless=False, squished=squished)
    tag = ("_mono" if mono else "") + ("_squished" if squished else "")
    return (f'<mujoco model="toy_{name}{tag}">\n'
            '<visual><quality shadowsize="4096" numslices="64" numstacks="48"/></visual>\n'
            f'<asset>\n{a}\n</asset>\n<worldbody>\n{b}\n</worldbody>\n</mujoco>\n')


@lru_cache(maxsize=None)
def toy_xy_radius(name: str) -> float:
    """Max horizontal reach (m) of the unscaled toy from its z axis, any yaw."""
    t = build(name)
    best = 0.0
    for a in np.linspace(0, 2 * math.pi, 72, endpoint=False):
        u = np.array([math.cos(a), math.sin(a), 0.0])
        reach = 0.0
        for g in t.geoms:
            p, R, s = g["pos"], g["R"], g["size"]
            ru = R.T @ u
            if g["type"].startswith("mesh:"):
                r, h = t.cones[g["type"][5:]]
                ext = max(r * math.sqrt(max(0.0, 1 - ru[2] ** 2)), h * ru[2])
            elif g["type"] == "sphere":
                ext = s[0]
            elif g["type"] == "ellipsoid":
                ext = math.sqrt(float(np.sum((ru * s[:3]) ** 2)))
            elif g["type"] == "capsule":
                ext = abs(ru[2]) * s[1] + s[0]
            else:  # cylinder
                ext = s[0] * math.sqrt(max(0.0, 1 - ru[2] ** 2)) + abs(ru[2]) * s[1]
            reach = max(reach, float(p @ u) + ext)
        best = max(best, reach)
    return float(best)


@lru_cache(maxsize=None)
def toy_height(name: str) -> float:
    return float(toy_extent(name)["hi"][2])


def toy_extent(name: str) -> dict:
    """Approximate bounding box (m) of the toy, from geom centres + sizes."""
    t = build(name)
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for g in t.geoms:
        r = float(np.max(g["size"])) if not g["type"].startswith("mesh") else max(t.cones[g["type"][5:]])
        if g["type"].startswith("mesh"):
            r = 0.0
            tip = g["pos"] + g["R"] @ np.array([0, 0, t.cones[g["type"][5:]][1]])
            lo = np.minimum(lo, tip); hi = np.maximum(hi, tip)
        lo = np.minimum(lo, g["pos"] - r)
        hi = np.maximum(hi, g["pos"] + r)
    return {"lo": lo.round(4).tolist(), "hi": hi.round(4).tolist()}


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "assets")
    out.mkdir(parents=True, exist_ok=True)
    for n in TOY_NAMES:
        (out / f"{n}.xml").write_text(standalone_xml(n))
        (out / f"{n}_mono.xml").write_text(standalone_xml(n, mono=True))
        (out / f"{n}_squished.xml").write_text(standalone_xml(n, squished=True))
    print("wrote", len(TOY_NAMES) * 3, "MJCF files to", out)

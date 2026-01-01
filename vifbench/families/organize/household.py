"""Hand-modelled household candidates; deliberately independent of organize.

Only numpy and MJCF primitives. No meshes, image textures, downloads or faces.
Design coordinates below are millimetres; public coordinates/sizes are metres.
The local frame is centred in XY and rests on z=0. Long objects lie along X.

fragment(name, prefix, pos, yaw) -> (asset_xml, body_xml), like toys.py.
Visuals are massless group 1, collision masks zero. A separate group 3 proxy
carries density and contact. The fragment is a fixed body; callers may insert
an MJCF freejoint for manipulation. Proxies are coarse solids, including the
vessels' cavities and tape hole: grasp candidates, not validated dynamics.
"""

from __future__ import annotations

import html
import math

import numpy as np

from vifbench.envs.toys import Rx, Ry, Rz, _quat, z_to

CREAM = (0.94, 0.88, 0.74, 1)
STEEL = (0.59, 0.65, 0.68, 1)
DARK = (0.10, 0.13, 0.15, 1)
WOOD = (0.65, 0.37, 0.15, 1)
GREEN = (0.22, 0.43, 0.12, 1)
RED = (0.76, 0.13, 0.09, 1)
BLUE = (0.12, 0.36, 0.62, 1)
YELLOW = (0.96, 0.71, 0.12, 1)


class Household:
    """Primitive recipe in metres, with explicitly separate contact geometry."""

    def __init__(self, name, category, color, notes):
        self.name, self.category, self.color, self.notes = name, category, color, notes
        self.geoms: list[dict] = []
        self.collision: list[dict] = []

    def add(self, kind, size, pos, color=None, R=None, collision=False):
        g = dict(
            type=kind,
            size=np.atleast_1d(size).astype(float) / 1000,
            pos=np.asarray(pos, float) / 1000,
            R=np.eye(3) if R is None else np.asarray(R, float),
            color=self.color if color is None else color,
        )
        (self.collision if collision else self.geoms).append(g)

    def ell(self, size, pos, color=None, R=None):
        self.add("ellipsoid", size, pos, color, R)

    def box(self, size, pos, color=None, R=None):
        self.add("box", size, pos, color, R)

    def cyl(self, radius, half, pos, color=None, R=None):
        self.add("cylinder", [radius, half], pos, color, R)

    def cap(self, a, b, radius, color=None, collision=False):
        a, b = np.asarray(a, float), np.asarray(b, float)
        self.add(
            "capsule",
            [radius, np.linalg.norm(b - a) / 2],
            (a + b) / 2,
            color,
            z_to(b - a),
            collision,
        )

    def proxy(self, kind, size, pos, R=None):
        self.add(kind, size, pos, R=R, collision=True)

    def chain(self, points, radius, color=None):
        for a, b in zip(points[:-1], points[1:]):
            self.cap(a, b, radius, color)

    def ring(self, radius, z, tube, color=None, center=(0, 0), R=None):
        """A smooth-looking ring from 48 short overlapping capsules."""
        rot = np.eye(3) if R is None else R
        pts = [
            np.array([*center, z])
            + rot @ np.array([radius * math.cos(a), radius * math.sin(a), 0])
            for a in np.linspace(0, 2 * math.pi, 49)
        ]
        self.chain(pts, tube, color)

    def vessel(self, profile, thickness=1.5, color=None):
        """Open wall: circumferentially tiled slanted boxes, plus a floor.

        profile is (outer radius, z). Tangential overlaps avoid light leaks.
        The lip is a capsule ring, hiding the wall's tiny polygon corners.
        """
        for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
            tilt = math.atan2(r1 - r0, z1 - z0)
            length = math.hypot(r1 - r0, z1 - z0)
            r = (r0 + r1) / 2 - thickness / 2
            for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
                self.box(
                    [
                        thickness / 2,
                        max(r0, r1) * math.tan(math.pi / 48) * 1.02,
                        length / 2 + 0.2,
                    ],
                    [r * math.cos(a), r * math.sin(a), (z0 + z1) / 2],
                    color,
                    Rz(a) @ Ry(tilt),
                )
        self.cyl(profile[0][0], 1, [0, 0, profile[0][1] + 1], color)
        self.ring(profile[-1][0] - thickness / 2, profile[-1][1], thickness / 2, color)


def _fruit(name):
    colors = dict(
        apple=RED,
        orange=(0.97, 0.39, 0.045, 1),
        lemon=(0.98, 0.79, 0.12, 1),
        pear=(0.63, 0.73, 0.21, 1),
        banana=YELLOW,
        strawberry=(0.83, 0.10, 0.12, 1),
        grapes=(0.37, 0.20, 0.48, 1),
    )
    notes = dict(
        apple="Lobed shoulders, recessed stem and leaf.",
        orange="Round citrus; pebbled peel and green calyx.",
        lemon="Long pointed citrus; two tapered ends.",
        pear="Heavy lower body, tapered neck and stem.",
        banana="Curved tapered crescent with dark tips; lies flat.",
        strawberry="Tapered berry, seed dimples and leafy crown.",
        grapes="Tapered bunch of individual grapes with branching stem.",
    )
    t = Household(name, "fruit", colors[name], notes[name])
    if name == "apple":
        t.ell([22, 21, 19], [0, 0, 19])
        for s in (-1, 1):
            t.ell([14, 15, 12], [s * 7, 0, 26])
        t.cap([0, 0, 34], [2, 0, 44], 1.7, WOOD)
        t.ell([8, 3.2, 0.8], [7, 0, 42], GREEN, Ry(-0.3))
        t.proxy("ellipsoid", [22, 21, 19], [0, 0, 19])
    elif name == "orange":
        t.ell([21, 21, 20], [0, 0, 20])
        # Deterministic, sparse peel pores, never image textures.
        for i in range(130):
            z = 1 - 2 * (i + 0.5) / 130
            a = i * math.pi * (3 - math.sqrt(5))
            d = np.array(
                [
                    math.sqrt(1 - z * z) * math.cos(a),
                    math.sqrt(1 - z * z) * math.sin(a),
                    z,
                ]
            )
            t.ell(
                [0.45, 0.45, 0.18],
                np.array([0, 0, 20]) + d * [21, 21, 20],
                (0.86, 0.30, 0.025, 1),
                z_to(d),
            )
        t.ell([3.4, 3.4, 0.7], [0, 0, 39.8], GREEN)
        t.proxy("ellipsoid", [21, 21, 20], [0, 0, 20])
    elif name == "lemon":
        t.ell([28, 18, 17], [0, 0, 17])
        for s in (-1, 1):
            t.ell([8, 7, 7], [s * 25, 0, 17])
        t.proxy("ellipsoid", [32, 18, 17], [0, 0, 17])
    elif name == "pear":
        # Dense overlapping thin ellipsoids describe one continuous pear
        # profile, avoiding the snowman seam of two intersecting full ovals.
        # Subpixel layer spacing at 640 px keeps the primitive joins subtle.
        for z in np.linspace(0.5, 57.5, 1150):
            c = z / 29 - 1
            r = 20 * math.sqrt(1 - c * c) * (1 - 0.4 * c)
            t.ell([r, r * 0.91, 1.1], [-0.035 * z, 0, z])
        t.cap([-2, 0, 54], [1, 0, 64], 1.6, WOOD)
        t.ell([7, 3, 0.7], [5, 0, 60], GREEN, Ry(-0.4))
        t.proxy("ellipsoid", [21, 19, 21], [0, 0, 21])
        t.proxy("ellipsoid", [12, 11, 19], [0, 0, 38])
    elif name == "banana":
        pts = []
        for u in np.linspace(-1, 1, 61):
            p = [37 * u, 15 * u * u - 7, 9]
            pts.append(p)
            r = 7.7 * (1 - 0.65 * abs(u) ** 2)
            t.ell([6, r, r], p, R=Rz(math.atan2(30 * u, 37)))
        t.cap(pts[0], [-43, 12, 10], 2.5, WOOD)
        t.cap(pts[-1], [42, 12, 10], 2, WOOD)
        for a, b in zip(pts[::15][:-1], pts[::15][1:]):
            t.cap(a, b, 7.7, collision=True)
        t.chain(
            [
                [37 * u, 15 * u * u - 7, 15.2 - 2 * abs(u)]
                for u in np.linspace(-0.9, 0.9, 16)
            ],
            0.45,
            (0.71, 0.47, 0.08, 1),
        )
    elif name == "strawberry":
        t.ell([17, 17, 15], [0, 0, 25])
        t.ell([12, 12, 18], [0, 0, 18])
        t.ell([6, 6, 9], [0, 0, 9])
        for a in np.linspace(0, 2 * math.pi, 6, endpoint=False):
            t.ell(
                [10, 3, 1],
                [7 * math.cos(a), 7 * math.sin(a), 39],
                GREEN,
                Rz(a) @ Ry(0.18),
            )
        t.cap([0, 0, 38], [1, 0, 44], 1.8, GREEN)
        for z, r, count in ((12, 9, 7), (21, 15.8, 10), (30, 16.5, 11)):
            for a in np.linspace(0, 2 * math.pi, count, endpoint=False):
                t.ell(
                    [0.8, 0.45, 1.2],
                    [r * math.cos(a), r * math.sin(a), z],
                    CREAM,
                    Rz(a),
                )
        t.proxy("ellipsoid", [16, 16, 20], [0, 0, 20])
    else:
        for z, count, r in ((9, 1, 0), (20, 3, 8), (32, 5, 13), (43, 3, 9)):
            for a in np.linspace(0, 2 * math.pi, count, endpoint=False):
                p = [r * math.cos(a), r * math.sin(a), z]
                t.ell([7.8, 7.8, 9], p)
        t.cap([0, 0, 40], [2, 0, 59], 1.7, WOOD)
        for s in (-1, 1):
            t.cap([1, 0, 51], [s * 11, 0, 47], 1.2, WOOD)
        t.proxy("ellipsoid", [20, 19, 24], [0, 0, 24])
    return t


def _tool(name):
    notes = dict(
        screwdriver="Ribbed insulated handle and flat steel blade; flat tool.",
        wrench="Adjustable wrench: fixed jaw, sliding jaw and knurled screw.",
        hammer="Wooden handle, flat striking face and split claw.",
        pliers="Two separated grips, pivot rivet and tapered jaws.",
        clamp="C-frame with visible opening, screw and crossbar.",
        paintbrush="Flat bristle bundle, metal ferrule and wooden grip; flat tool.",
    )
    t = Household(name, "hand tools", STEEL, notes[name])
    if name == "screwdriver":
        t.cap([-36, 0, 10], [-10, 0, 10], 10, BLUE)
        for y in (-7, 7):
            t.cap([-34, y, 15], [-13, y, 15], 1.1, DARK)
        t.cap([-2, 0, 10], [35, 0, 10], 2.8, STEEL)
        t.box([5, 4, 1.2], [37, 0, 10])
        t.cap([-36, 0, 10], [-10, 0, 10], 10, collision=True)
        t.cap([0, 0, 10], [38, 0, 10], 3, collision=True)
    elif name == "wrench":
        t.cap([-34, 0, 7], [13, 0, 7], 6.5)
        t.box([10, 9, 7], [16, 0, 7])
        t.box([5, 17, 7], [27, 1, 7.2])
        t.box([10, 4, 7], [21, -13, 7])
        t.box([7, 4, 7], [11, 12, 7.4])
        t.cyl(4, 5, [10, 0, 12], DARK, Rx(math.pi / 2))
        for x in np.linspace(6, 14, 5):
            t.box([0.4, 5, 0.7], [x, 0, 15], CREAM)
        t.cap([-34, 0, 7], [13, 0, 7], 6.5, collision=True)
        t.proxy("box", [12, 18, 7], [20, 1, 7])
    elif name == "hammer":
        t.cap([-38, 0, 9], [22, 0, 9], 6.5, WOOD)
        t.box([8, 13, 9], [24, -3, 10])
        t.cyl(10, 4, [24, -18, 10], STEEL, Rx(math.pi / 2))
        for dx in (-4.5, 4.5):
            t.cap([24 + dx, 8, 10], [20 + dx, 22, 6], 3.5)
        t.cap([-38, 0, 9], [22, 0, 9], 6.5, collision=True)
        t.proxy("box", [10, 22, 9], [24, 0, 10])
    elif name == "pliers":
        for s in (-1, 1):
            t.cap([-32, s * 15, 7], [-4, s * 5, 7], 5.5, RED)
            t.cap([-4, s * 5, 7], [13, s * 7, 7], 4.5)
            t.cap([13, s * 7, 7], [31, s * 3, 7], 3.5)
            t.cap([-32, s * 15, 7], [-4, s * 5, 7], 5.5, collision=True)
            t.cap([-4, s * 5, 7], [30, s * 4, 7], 4, collision=True)
        t.cyl(7, 3, [0, 0, 11], DARK)
        t.cyl(2.2, 0.8, [0, 0, 14.5], STEEL)
    elif name == "clamp":
        t.box([24, 5, 7], [0, -15, 7], BLUE)
        # Tiny height offsets avoid coplanar z-fighting where boxes overlap.
        t.box([5, 18, 7], [-20, 0, 7.2], BLUE)
        t.box([8, 5, 7], [-17, 15, 7.4], BLUE)
        t.box([5, 7, 8], [20, -10, 8], BLUE)
        t.cap([20, -21, 8], [20, 16, 8], 2.6)
        t.cyl(7, 2, [20, 17, 8], STEEL, Rx(math.pi / 2))
        t.cap([10, -25, 8], [30, -25, 8], 2, DARK)
        for y in np.linspace(-16, 12, 10):
            t.cyl(3, 0.4, [20, y, 8], DARK, Rx(math.pi / 2))
        t.proxy("box", [24, 5, 7], [0, -15, 7])
        t.proxy("box", [5, 18, 7], [-20, 0, 7])
        t.proxy("box", [8, 5, 7], [-17, 15, 7])
        t.cap([20, -23, 8], [20, 17, 8], 4, collision=True)
    else:
        t.cap([-35, 0, 6], [4, 0, 6], 6, WOOD)
        t.box([7, 12, 5], [9, 0, 6], STEEL)
        t.box([13, 12, 4.5], [28, 0, 5.5], (0.78, 0.62, 0.32, 1))
        for y in np.linspace(-11, 11, 12):
            t.cap([17, y, 10], [40, y, 10], 0.45, WOOD)
        t.cap([-35, 0, 6], [5, 0, 6], 6, collision=True)
        t.proxy("box", [18, 12, 5], [23, 0, 6])
    return t


def _kitchen(name):
    notes = dict(
        cup="Open tapered tumbler, contrasting rolled rim; solid collision interior.",
        mug="Open ceramic mug with large side handle; solid collision interior.",
        bowl="Shallow open bowl on a foot ring; solid collision interior.",
        spoon="Long slim handle and concave oval scoop; deliberately flat utensil.",
        jar="Squat preserve jar, shoulder, screw lid and paper label; opaque glass.",
        teapot="Small lidded pot, rising spout and loop handle; solid collision body.",
    )
    t = Household(name, "kitchen", (0.25, 0.55, 0.60, 1), notes[name])
    if name in ("cup", "mug", "bowl"):
        if name == "cup":
            t.vessel([(15, 0), (20, 43)], 1.5)
            t.ring(19.3, 43, 1, CREAM)
            t.proxy("ellipsoid", [20, 20, 22], [0, 0, 22])
        elif name == "mug":
            t.color = (0.89, 0.55, 0.29, 1)
            t.vessel([(20, 0), (21, 36)], 2)
            # Loop lies in XZ, opening visible from the oblique camera.
            pts = [
                [25 + 12 * math.cos(a), 0, 19 + 14 * math.sin(a)]
                for a in np.linspace(-math.pi / 2, math.pi / 2, 20)
            ]
            t.chain([[19, 0, 5]] + pts + [[19, 0, 33]], 3.2)
            t.proxy("ellipsoid", [21, 21, 19], [0, 0, 19])
            t.cap([32, 0, 9], [32, 0, 29], 4, collision=True)
        else:
            t.color = (0.85, 0.86, 0.73, 1)
            t.cyl(12, 2, [0, 0, 2])
            t.vessel([(12, 3), (17, 9), (23, 23)], 1.6)
            t.ring(22.2, 23, 1.1, BLUE)
            t.proxy("ellipsoid", [23, 23, 12], [0, 0, 12])
    elif name == "spoon":
        t.color = STEEL
        t.cap([-40, 0, 3], [15, 0, 5], 3)
        # Concave scoop: floor and progressively wider shallow oval rings.
        t.ell([14.2, 9.3, 1.4], [27, 0, 4.2])
        for r in (1.0,):
            pts = [
                [27 + 15 * r * math.cos(a), 10 * r * math.sin(a), 3 + 4 * r * r]
                for a in np.linspace(0, 2 * math.pi, 49)
            ]
            t.chain(pts, 0.9)
        t.cap([-40, 0, 3], [15, 0, 5], 3, collision=True)
        t.proxy("ellipsoid", [16, 11, 3], [27, 0, 5])
    elif name == "jar":
        t.color = (0.46, 0.60, 0.46, 1)
        t.cyl(20, 17, [0, 0, 19])
        t.ell([20, 20, 7], [0, 0, 35])
        t.cyl(17, 3, [0, 0, 42], (0.73, 0.24, 0.16, 1))
        t.ring(17, 42, 0.6, CREAM)
        t.cyl(20.15, 8, [0, 0, 21], CREAM)
        t.box([7, 0.5, 4], [0, -20.1, 21], (0.73, 0.24, 0.16, 1))
        t.proxy("box", [17, 17, 22], [0, 0, 23])
    else:
        t.color = (0.40, 0.57, 0.33, 1)
        t.ell([21, 19, 17], [0, 0, 18])
        t.cyl(13, 2, [0, 0, 34], CREAM)
        t.ell([14, 14, 4], [0, 0, 36])
        t.ell([4, 4, 4], [0, 0, 42], WOOD)
        t.chain([[15, 0, 16], [26, 0, 22], [33, 0, 34]], 5)
        t.cyl(3.7, 0.6, [33, 0, 35], DARK)
        pts = [
            [-22 - 12 * math.cos(a), 0, 21 + 13 * math.sin(a)]
            for a in np.linspace(-math.pi / 2, math.pi / 2, 22)
        ]
        t.chain([[-16, 0, 8]] + pts + [[-16, 0, 34]], 2.8)
        t.proxy("ellipsoid", [21, 19, 18], [0, 0, 18])
        t.cap([16, 0, 17], [33, 0, 33], 5, collision=True)
        t.cap([-31, 0, 11], [-31, 0, 30], 4, collision=True)
    return t


def _stationery(name):
    notes = dict(
        marker="Capped marker with contrasting cap and raised pocket clip; flat.",
        glue_stick="Upright glue tube with broad ribbed twist base and cap.",
        eraser="Rectangular eraser in a paper sleeve; flat.",
        tape="Tape roll with a real visible central hole; proxy fills the hole.",
        sharpener="Rectangular sharpener with slanted blade, screw and side pencil opening.",
        stapler="Hinged arched stapler with steel lower jaw; flat desk tool.",
    )
    t = Household(name, "stationery", BLUE, notes[name])
    if name == "marker":
        t.cyl(7, 27, [0, 0, 7], CREAM, Ry(math.pi / 2))
        t.cyl(8.3, 13, [-32, 0, 8.3], BLUE, Ry(math.pi / 2))
        t.cap([-42, -5, 14], [-20, -5, 14], 1.6, BLUE)
        for x in (-8, 8):
            t.cyl(7.2, 2, [x, 0, 7], BLUE, Ry(math.pi / 2))
        t.cyl(6.8, 2, [29, 0, 7], BLUE, Ry(math.pi / 2))
        t.cap([-37, 0, 8], [26, 0, 8], 8, collision=True)
    elif name == "glue_stick":
        t.cyl(11, 17, [0, 0, 23], CREAM)
        t.cyl(12.5, 4, [0, 0, 4], (0.94, 0.46, 0.10, 1))
        t.cyl(12, 7, [0, 0, 46], (0.94, 0.46, 0.10, 1))
        t.cyl(11.1, 9, [0, 0, 24], BLUE)
        for a in np.linspace(0, 2 * math.pi, 18, endpoint=False):
            t.cap(
                [12.4 * math.cos(a), 12.4 * math.sin(a), 1],
                [12.4 * math.cos(a), 12.4 * math.sin(a), 7],
                0.5,
                CREAM,
            )
        t.proxy("box", [10, 10, 26.5], [0, 0, 26.5])
    elif name == "eraser":
        t.box([22, 11, 7], [0, 0, 7], (0.88, 0.48, 0.42, 1))
        t.box([12, 11.3, 7.3], [0, 0, 7.3], CREAM)
        t.box([7, 11.5, 0.5], [0, 0, 15.1], BLUE)
        t.proxy("box", [22, 11.3, 7.8], [0, 0, 7.8])
    elif name == "tape":
        t.color = (0.86, 0.72, 0.41, 1)
        # Annular wall tiled with boxes; no fake black disk for the hole.
        for a in np.linspace(0, 2 * math.pi, 64, endpoint=False):
            t.box([4.5, 2, 9], [18 * math.cos(a), 18 * math.sin(a), 9], R=Rz(a))
            t.box(
                [0.6, 0.85, 9.1],
                [12.9 * math.cos(a), 12.9 * math.sin(a), 9.1],
                CREAM,
                Rz(a),
            )
        t.ring(14, 18, 0.7, CREAM)
        t.box([5, 5, 0.6], [23, 0, 1], (0.86, 0.72, 0.41, 1), Rz(0.2))
        t.proxy("ellipsoid", [23, 23, 9], [0, 0, 9])
    elif name == "sharpener":
        t.color = (0.22, 0.48, 0.58, 1)
        t.box([17, 12, 10], [0, 0, 10])
        t.box([14, 5.5, 1], [0, -1, 21], STEEL, Ry(-0.12))
        t.box([14, 0.6, 1], [0, -6, 22], DARK, Ry(-0.12))
        t.cyl(2.3, 0.7, [0, 0, 23], DARK)
        t.box([1.6, 0.35, 0.2], [0, 0, 23.8], STEEL)
        t.cyl(5, 0.6, [-17.3, 0, 10], DARK, Ry(math.pi / 2))
        t.ring(5.3, 0, 0.7, STEEL, center=(-17.8, 0), R=Ry(math.pi / 2))
        # The side opening ring uses an explicit translated local frame.
        for g in t.geoms[-48:]:
            g["pos"][2] += 0.010
        t.proxy("box", [17, 12, 11], [0, 0, 11])
    else:
        t.color = (0.67, 0.20, 0.19, 1)
        t.box([32, 11, 2.8], [0, 0, 2.8], DARK)
        t.box([28, 9.5, 1.2], [3, 0, 6], STEEL)
        t.box([30, 10, 5], [-1, 0, 17], R=Ry(-0.12))
        t.ell([29, 10, 5], [-1, 0, 21], R=Ry(-0.12))
        t.cyl(6, 11, [-25, 0, 11], DARK, Rx(math.pi / 2))
        t.box([5, 10, 4], [25, 0, 12], STEEL)
        t.proxy("box", [32, 11, 3], [0, 0, 3])
        t.proxy("box", [30, 10, 6], [-1, 0, 18], Ry(-0.12))
    return t


def _toy(name):
    notes = dict(
        car="Four rubber wheels, distinct cabin, windscreen and headlights.",
        block="Rectangular 2 by 3 stud building brick.",
        ball="Round play ball with broad curved colored panels.",
        rubber_duck="Plain yellow bath duck: beak, tail and wings; no face.",
        spinning_top="Layered broad spinning body, narrow point and upright spindle.",
    )
    t = Household(name, "toys", RED, notes[name])
    if name == "car":
        t.box([32, 14, 6], [0, 0, 12])
        t.box([14, 12, 8], [-3, 0, 23], (0.86, 0.54, 0.18, 1))
        t.box([0.8, 11, 6], [11.5, 0, 24], (0.29, 0.47, 0.56, 1), Ry(-0.18))
        for s in (-1, 1):
            t.box([10, 0.7, 5], [-3, s * 12.3, 24], (0.29, 0.47, 0.56, 1))
            for x in (-21, 21):
                t.cyl(8, 3.5, [x, s * 15, 8], DARK, Rx(math.pi / 2))
                t.cyl(3.4, 0.6, [x, s * 18.6, 8], CREAM, Rx(math.pi / 2))
            t.box([1, 3.5, 2.2], [32.5, s * 8, 14], CREAM)
        t.proxy("box", [32, 18.5, 8], [0, 0, 8])
        t.proxy("box", [15, 12, 8], [-3, 0, 23])
    elif name == "block":
        t.color = (0.19, 0.45, 0.65, 1)
        t.box([27, 18, 10], [0, 0, 10])
        for x in (-18, 0, 18):
            for y in (-9, 9):
                t.cyl(5.5, 2.4, [x, y, 22.4])
        t.proxy("box", [27, 18, 12.4], [0, 0, 12.4])
    elif name == "ball":
        t.color = (0.95, 0.77, 0.27, 1)
        t.ell([22, 22, 22], [0, 0, 22])
        # Broad curved panels made of narrow meridional capsule strips.
        for az, color in ((0, RED), (2.1, BLUE), (4.2, (0.28, 0.57, 0.31, 1))):
            for da in np.linspace(-0.30, 0.30, 9):
                a = az + da
                pts = [
                    [
                        22.05 * math.sin(p) * math.cos(a),
                        22.05 * math.sin(p) * math.sin(a),
                        22 + 22.05 * math.cos(p),
                    ]
                    for p in np.linspace(0.10, math.pi - 0.10, 28)
                ]
                t.chain(pts, 0.95, color)
        t.proxy("ellipsoid", [22, 22, 22], [0, 0, 22])
    elif name == "rubber_duck":
        t.color = YELLOW
        t.ell([23, 17, 15], [-4, 0, 15])
        t.ell([13, 12, 14], [11, 0, 35])
        t.ell([9, 7, 3], [24, 0, 32], (0.94, 0.39, 0.07, 1))
        t.ell([8, 7, 11], [-23, 0, 22], R=Ry(-0.5))
        for s in (-1, 1):
            t.ell([12, 3, 7], [-5, s * 16, 19], (0.90, 0.60, 0.08, 1), Ry(-0.2))
        t.proxy("box", [20, 14, 10], [-4, 0, 10])
        t.proxy("ellipsoid", [14, 12, 15], [12, 0, 34])
    else:
        t.color = (0.65, 0.25, 0.17, 1)
        t.ell([5, 5, 9], [0, 0, 9], WOOD)
        for z in np.linspace(7, 24, 360):
            t.cyl(5 + (z - 7) * 19 / 17, 0.026, [0, 0, z])
        t.ell([24, 24, 8], [0, 0, 25])
        t.cyl(24.2, 1.2, [0, 0, 25], CREAM)
        t.cap([0, 0, 33], [0, 0, 49], 3, WOOD)
        t.proxy("ellipsoid", [24, 24, 15], [0, 0, 22])
        t.cap([0, 0, 3], [0, 0, 48], 3, collision=True)
    return t


CATEGORIES = {
    "fruit": ("apple", "orange", "lemon", "pear", "banana", "strawberry", "grapes"),
    "hand tools": ("screwdriver", "wrench", "hammer", "pliers", "clamp", "paintbrush"),
    "kitchen": ("cup", "mug", "bowl", "spoon", "jar", "teapot"),
    "stationery": ("marker", "glue_stick", "eraser", "tape", "sharpener", "stapler"),
    "toys": ("car", "block", "ball", "rubber_duck", "spinning_top"),
}
NAMES = tuple(name for names in CATEGORIES.values() for name in names)
_FACTORIES = dict(zip(CATEGORIES, (_fruit, _tool, _kitchen, _stationery, _toy)))


def _bounds(geoms):
    """Exact primitive support along each axis; no max-radius approximation."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in geoms:
        s, rot, typ = g["size"], g["R"], g["type"]
        if typ == "box":
            radius = np.abs(rot) @ s
        elif typ == "ellipsoid":
            radius = np.sqrt((rot**2) @ (s**2))
        elif typ == "capsule":
            radius = s[0] + np.abs(rot[:, 2]) * s[1]
        elif typ == "cylinder":
            radius = s[0] * np.linalg.norm(rot[:, :2], axis=1) + s[1] * np.abs(
                rot[:, 2]
            )
        else:
            raise ValueError(typ)
        lo, hi = np.minimum(lo, g["pos"] - radius), np.maximum(hi, g["pos"] + radius)
    return lo, hi


def build(name: str) -> Household:
    """Return a fresh mutable recipe (metres), normalised onto z=0."""
    for category, names in CATEGORIES.items():
        if name in names:
            t = _FACTORIES[category](name)
            # Align initial support planes even when a coarse rounded proxy
            # approximates a sculpted underside (e.g. banana or berry).
            visual_lo, _ = _bounds(t.geoms)
            proxy_lo, _ = _bounds(t.collision)
            for g in t.collision:
                g["pos"][2] += visual_lo[2] - proxy_lo[2]
            # Include proxies: neither the visual nor physical body starts below z=0.
            lo, hi = _bounds(t.geoms + t.collision)
            offset = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            t.design_origin = offset.copy()
            for g in t.geoms + t.collision:
                g["pos"] -= offset
            return t
    raise ValueError(f"unknown household design: {name!r}; choose from {NAMES}")


def extent(name: str) -> dict:
    """Union AABB of visual + proxy in metres, before yaw."""
    t = build(name)
    lo, hi = _bounds(t.geoms + t.collision)
    return {"lo": lo.tolist(), "hi": hi.tolist()}


def size(name: str) -> tuple[float, float, float]:
    e = extent(name)
    return tuple(np.asarray(e["hi"]) - e["lo"])


def grasp_width(name: str) -> float:
    """Whole-object width along its narrower XY axis (m), including proxy.

    A conservative geometric opening requirement at the preferred grasp yaw,
    not a force-closure, finger-clearance or successful-grasp guarantee.
    """
    return float(min(size(name)[:2]))


def _f(values):
    return " ".join(f"{float(x):.9g}" for x in np.atleast_1d(values))


def fragment(
    name: str, prefix: str, pos=(0, 0, 0), yaw: float = 0.0
) -> tuple[str, str]:
    """Return prefixed material and fixed-body MJCF fragments (radians)."""
    t = build(name)
    prefix = html.escape(prefix, quote=True)
    assets = f'<material name="{prefix}finish" specular="0.20" shininess="0.28" reflectance="0"/>'
    lines = [f'<body name="{prefix}body" pos="{_f(pos)}" quat="{_f(_quat(Rz(yaw)))}">']
    for coll, geoms in ((False, t.geoms), (True, t.collision)):
        for i, g in enumerate(geoms):
            attrs = (
                'group="3" contype="1" conaffinity="1" density="450" friction="0.9 0.01 0.001" rgba="0.1 0.7 0.3 0"'
                if coll
                else f'group="1" contype="0" conaffinity="0" mass="0" rgba="{_f(g["color"])}" material="{prefix}finish"'
            )
            lines.append(
                f'<geom name="{prefix}{"c" if coll else "v"}{i}" type="{g["type"]}" '
                f'size="{_f(g["size"])}" pos="{_f(g["pos"])}" quat="{_f(_quat(g["R"]))}" {attrs}/>'
            )
    return assets, "\n".join(lines + ["</body>"])


def standalone_xml(name: str) -> str:
    """Self-contained MJCF for viewing or a later manipulation adapter."""
    a, b = fragment(name, f"{name}_")
    return (
        '<mujoco model="household_' + name + '"><compiler angle="radian"/>'
        '<visual><quality numslices="64" numstacks="48" shadowsize="2048"/></visual>'
        f"<asset>{a}</asset><worldbody>{b}</worldbody></mujoco>"
    )

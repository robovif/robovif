"""Touch toys: the pressable objects of touch_in_order (toys only).

A touch_in_order scene part IS a toy: ``{"kind": "Toy", "id": ..., "toy":
<design>, "scale": <s>}`` (``toy_spec``).  The toy design (``vifbench/envs/toys.py``)
is the family identity; ``scale`` is set by the generator from the layout
(:func:`toy_scales`: as large as TOY_TARGET_SCALE allows while even the
squished toy keeps a gap to the mid-line towards its nearest neighbour).
Nothing else describes a toy -- there is no underlying button / bolt / token
/ panel any more (the legacy part look and its cells are archived in
``archive/touch_legacy/``).

``RobotTabletopEnv`` builds each toy as (:func:`emit_touch_toys_xml`):

* visual: the procedural toy on the part body, yawed so the scene camera sees
  a 3/4 side view;
* physics: one or two enveloping collision ellipsoids per toy
  (TOY_COLLISION_ELLIPSOIDS) on a spring-loaded
  vertical slide (the press model, constants below), excluded against the
  part body and the table and registered in ``geom_to_part``, so the
  fingertip touching the toy surface is the touch event;
* oracle: the press stops at first contact (= toy top); the travel plane
  clears the tallest toy (``toy_tops``);
* render: ``ToyPressSync`` deforms the toy visual continuously from the slide
  displacement (transient squash and rebound; the toy returns to its full
  shape); toys look like frosted silicone until pressed and, from the accepted
  touch on, light up (saturated colour, emission) like a silicone night-light
  (2026-10-23; this replaced an earlier retained flattening and a base
  ring).

Spec / cursor path: :func:`toy_touch_part` judges a point touch by the same
toy collision ellipsoids (yaw, scale) the robot execution backend builds, against the
Panda fingers' footprint (TOUCH_TIP_HALF_X / _Y).

The abstract tabletop renderer (spec execution backend images, a3 cursor clips) cannot
draw toys and refuses touch scenes (:func:`require_no_legacy_touch_look`).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from . import toys

TOY_KIND = "Toy"

SIDE_ANGLE_DEG = 62.0       # toy forward = (direction to camera) rotated by this
TOY_TARGET_SCALE = 1.25     # ~1.45x the first in-scene pass (0.85)
TOY_MIN_SCALE = 0.85
TOY_NEIGHBOUR_GAP = 0.003   # visual gap kept to the mid-line between toys


def _vis(**kw: str) -> dict[str, str]:
    base = {"contype": "0", "conaffinity": "0", "group": "1"}
    base.update(kw)
    return base


def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def toy_spec(part_id: str, toy: str, scale: float) -> dict[str, Any]:
    """The scene spec of one touch toy."""
    if toy not in toys.TOY_NAMES:
        raise ValueError(f"unknown toy design {toy!r}")
    return {"kind": TOY_KIND, "id": str(part_id), "toy": str(toy), "scale": round(float(scale), 4)}


def toy_scales(positions: dict[str, Any], designs: dict[str, str]) -> dict[str, float]:
    """Per toy: TOY_TARGET_SCALE, capped so the squished toy keeps
    TOY_NEIGHBOUR_GAP to the mid-line towards its nearest neighbour, floored
    at TOY_MIN_SCALE.  A layout whose toys would still overlap is refused."""
    xy = {pid: np.asarray(v, float) for pid, v in positions.items()}
    out = {}
    for pid, name in designs.items():
        nn = min((float(np.linalg.norm(xy[pid] - q)) for k, q in xy.items() if k != pid), default=1.0)
        cap = (nn / 2.0 - TOY_NEIGHBOUR_GAP) / (toys.toy_xy_radius(name) * toys.SQUISH_XY)
        out[pid] = round(float(max(TOY_MIN_SCALE, min(TOY_TARGET_SCALE, cap))), 4)
    for a in out:
        for b in out:
            if a < b:
                reach = (toys.toy_xy_radius(designs[a]) * out[a] + toys.toy_xy_radius(designs[b]) * out[b]) * toys.SQUISH_XY
                if reach > float(np.linalg.norm(xy[a] - xy[b])) + 1e-9:
                    raise ValueError(f"toys {a} and {b} overlap at the minimum scale")
    return out


def toy_radius(spec: dict[str, Any]) -> float:
    """Horizontal reach (m) of the toy at rest (any yaw)."""
    return toys.toy_xy_radius(str(spec["toy"])) * float(spec["scale"])


def toy_height(spec: dict[str, Any]) -> float:
    return toys.toy_height(str(spec["toy"])) * float(spec["scale"])


def toy_assignment(scene: Any) -> dict[str, str]:
    """Part id -> toy design (the spec's ``toy``); designs are unique per scene."""
    out = {str(spec["id"]): str(spec["toy"]) for spec, _ in scene.parts}
    if len(set(out.values())) != len(out):
        raise ValueError("two parts of one touch scene share a toy design")
    return out


def toy_plan(scene: Any, camera_pos: Any) -> list[dict[str, Any]]:
    """Per toy: design, scale, yaw (facing the camera) and its rest size."""
    cam = np.asarray([float(v) for v in camera_pos], float)
    plan = []
    for spec, pose in scene.parts:
        xy = np.asarray(pose["xy"], float)
        to_cam = math.atan2(cam[1] - xy[1], cam[0] - xy[0])
        plan.append({
            "part_id": str(spec["id"]), "toy": str(spec["toy"]), "scale": float(spec["scale"]),
            "yaw": to_cam - math.radians(SIDE_ANGLE_DEG),
            "toy_radius_m": round(toy_radius(spec), 4), "toy_height_m": round(toy_height(spec), 4),
        })
    return plan


# spring-loaded toy slide (BezelButton-cap analogue, slower so the bounce reads
# at the 8 fps demo rate): period ~0.5 s, damping ratio ~0.25
TOY_SLIDE_MASS = 0.12
TOY_SLIDE_STIFFNESS = 20.0
TOY_SLIDE_DAMPING = 0.75
TOY_SLIDE_SPRINGREF = 0.0        # rest at 0; free to rebound above rest (bounce)
TOY_REBOUND_FRAC = 0.4           # upper slide limit = 0.4 x travel above rest
# 2026-10-23 (revising the earlier cue): no retained flattening, no base
# ring.  The visual squash follows the slide displacement only (the transient
# squash-and-rebound while the finger presses), so a pressed toy returns to
# its full shape.  The pressed cue is a silicone night-light look, applied to
# the rendered scene only (``ToyPressSync.deform_scene``; the model, physics
# and contacts are untouched):
#   OFF (not yet pressed): frosted, milky silicone -- a paler, less saturated
#       version of the toy's colour, low specular;
#   ON (accepted touch, until reset): the toy's colour, more saturated and lit
#       from inside (emission, ``press_cue_emission``).
# Markings (dark parts, or parts under TOY_MARKING_SIZE: eyes, spots, stripes)
# keep their colour in both states.  The same rule for every toy kind, with a
# per-kind ON strength; says nothing about the order.  Chosen on 2026-10-23
# ("silicone5") over a base ring, a halo disc, toy emission alone,
# point lights, image-space bloom and stronger frosts (too faint at 224 px in
# this high-key scene, ugly, or identity colours lost).
TOY_FROST_SPECULAR = 0.15
TOY_FROST_SHININESS = 0.2
TOY_MARKING_LUMINANCE = 0.3       # rgb luminance below which a part is a marking
TOY_MARKING_SIZE = 0.003          # m: rendered parts smaller than this are markings
# The look is set in CIELCh per body part (``press_cue_rgb``):
#   OFF: chroma x max(0.65, 1 - 0.35 s_off); L* + 4 s_off for colours darker
#        than L* 60, - 3 s_off for lighter ones; then a 6 s_off % grey veil --
#        a mildly milky version of the toy's own colour (identity kept);
#   ON:  chroma x (1 + 0.6 s_on), x (1 + 0.9 s_on) for light colours (L* >= 70);
#        L* lifted by min(1, 0.35 s_on) of its distance to 80 (lit from
#        inside); hue turned warm by 10 s_on degrees for reds (CIELAB h >= 345
#        or < 40) and 8 s_on degrees for purples / magentas (315 <= h < 345);
#        blues keep their hue; out-of-gamut colours lose chroma at constant
#        L* and hue (gamut mapping, never clipping to a hue shift);
#        emission ``press_cue_emission`` (0.35 + 0.25 s_on, max 0.75; 0.35
#        for light colours, so nothing turns white).
# TOY_CUE_STRENGTH[kind] = (s_off, s_on); every kind uses s_off = 1.  The ON
# strengths were chosen with scripts/touch_cue_contrast.py (mean CIEDE2000
# OFF -> ON on the body pixels of the 224 x 224 policy image, table in
# the touch design notes); with the mild OFF the light, already
# saturated yellows / greens and the pastels stay at dE 16-19 (accepted).
TOY_CUE_TARGET_DE = 20.0
TOY_CUE_DEFAULT = (1.0, 1.0)
TOY_CUE_STRENGTH: dict[str, tuple[float, float]] = {
    "bear": (1.0, 0.4), "bee": (1.0, 1.0), "cat": (1.0, 1.0), "chick": (1.0, 0.4),
    "duck": (1.0, 1.0), "fish": (1.0, 1.0), "frog": (1.0, 1.0), "hedgehog": (1.0, 1.0),
    "ladybug": (1.0, 1.0), "mouse": (1.0, 0.4), "mushroom": (1.0, 1.15), "penguin": (1.0, 0.8),
    "robot": (1.0, 1.0), "snail": (1.0, 1.0), "turtle": (1.0, 1.0), "whale": (1.0, 0.4),
}


def _lab_from_srgb(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = m @ lin / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _srgb_from_lab(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    lin = m @ xyz
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.abs(lin) ** (1 / 2.4) - 0.055)
    return np.clip(c, 0.0, 1.0)


def _in_gamut(L: float, C: float, rad: float) -> bool:
    Lab = np.array([L, C * math.cos(rad), C * math.sin(rad)])
    fy = (L + 16) / 116
    f = np.array([fy + Lab[1] / 500, fy, fy - Lab[2] / 200])
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    lin = m @ xyz
    return bool(np.all(lin >= -1e-6) and np.all(lin <= 1.0 + 1e-6))


def press_cue_rgb(rgb: Any, lit: bool, kind: str) -> np.ndarray:
    """The rendered colour (sRGB in [0, 1]) of one body part OFF or ON."""
    s_off, s_on = TOY_CUE_STRENGTH.get(kind, TOY_CUE_DEFAULT)
    L, a, b = _lab_from_srgb(np.asarray(rgb, np.float64)[:3])
    C, h = math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360.0
    if lit:
        C *= 1.0 + (0.6 if L < 70.0 else 0.9) * s_on
        if L < 80.0:
            L += min(1.0, 0.35 * s_on) * (80.0 - L)   # lit from inside: brighter
        if C > 20.0 and (h >= 345.0 or h < 40.0):
            h += 10.0 * s_on                    # red -> hot red-orange
        elif C > 20.0 and 315.0 <= h < 345.0:
            h += 8.0 * s_on                     # purple / magenta -> glowing violet-pink
    else:
        C *= max(0.65, 1.0 - 0.35 * s_off)
        L = L + 4.0 * s_off if L < 60.0 else L - 3.0 * s_off
    rad = math.radians(h)
    out = _srgb_from_lab(np.array([L, C * math.cos(rad), C * math.sin(rad)]))
    if not _in_gamut(L, C, rad):
        # gamut-map by reducing chroma at constant L* and hue (keeps the lift)
        lo, hi = 0.0, C
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if _in_gamut(L, mid, rad) else (lo, mid)
        out = _srgb_from_lab(np.array([L, lo * math.cos(rad), lo * math.sin(rad)]))
    if not lit:
        veil = 0.06 * s_off
        out = (1.0 - veil) * out + veil * 0.8
    return out


def press_cue_emission(rgb: Any, kind: str) -> float:
    """ON emission: stronger for stronger cues, gentler for light colours (no white-out)."""
    _s_off, s_on = TOY_CUE_STRENGTH.get(kind, TOY_CUE_DEFAULT)
    L = float(_lab_from_srgb(np.asarray(rgb, np.float64)[:3])[0])
    return float(min(0.75, 0.35 + 0.25 * s_on) if L < 75.0 else 0.35)


def apply_press_cue(geom: Any, lit: bool, kind: str = "") -> None:
    """Set one rendered toy part (an ``mjvGeom``) to the OFF (frosted) or ON
    (lit) look; markings are left as they are."""
    rgba = geom.rgba
    luminance = 0.3 * float(rgba[0]) + 0.59 * float(rgba[1]) + 0.11 * float(rgba[2])
    if luminance < TOY_MARKING_LUMINANCE or float(np.max(geom.size)) < TOY_MARKING_SIZE:
        return
    base = np.array(rgba[:3])
    rgba[:3] = press_cue_rgb(base, lit, kind)
    if lit:
        geom.emission = press_cue_emission(base, kind)
    else:
        geom.specular = TOY_FROST_SPECULAR
        geom.shininess = TOY_FROST_SHININESS


class LegacyTouchLookArchived(ValueError):
    """A touch scene was about to be drawn by a renderer that cannot draw toys."""


def toys_applicable(scene: Any) -> bool:
    """A touch_in_order scene: touch mode, every part a toy.  Table slots (the
    d7 anchor ring) are table decor."""
    table = getattr(scene, "table", {}) or {}
    if str(table.get("mode", "touch")) != "touch":
        return False
    parts = list(getattr(scene, "parts", []) or [])
    return bool(parts) and all(str(spec.get("kind")) == TOY_KIND for spec, _ in parts)


def require_no_legacy_touch_look(scene: Any, renderer: str) -> None:
    """Refuse to render a touch scene with a renderer that cannot draw toys."""
    if any(str(spec.get("kind")) == TOY_KIND for spec, _ in getattr(scene, "parts", []) or []):
        raise LegacyTouchLookArchived(
            f"{renderer}: touch_in_order scenes are toys; only the robot execution_backend "
            "(RobotTabletopEnv) draws them"
        )


def emit_touch_toys_xml(arena: Any, scene: Any, camera_pos: Any) -> None:
    """Add every toy (visual + press slide + collision) to its part body."""
    from .robot import part_body_name

    root = arena.root
    bodies = {b.get("name"): b for b in root.iter("body")}
    table_body = None
    for b in root.iter("body"):
        if any(g.get("name") == "table_collision" for g in b.findall("geom")):
            table_body = b.get("name")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    geom_to_part = getattr(arena, "_vif_geom_to_part", None)
    cam = np.asarray([float(v) for v in camera_pos], float)
    for index, item in enumerate(toy_plan(scene, cam)):
        spec = scene.parts[index][0]
        pid = item["part_id"]
        pbody = bodies[part_body_name(pid)]
        a_xml, b_xml = toys.toy_fragment(item["toy"], f"vif_toy_{index}_", yaw=item["yaw"],
                                         mono=bool(spec.get("toy_mono", False)), scale=item["scale"],
                                         color=spec.get("toy_color"),
                                         body_name=f"vif_toy_{index}_{item['toy']}_{item['scale']:.4f}_{pid}")
        for el in ET.fromstring(f"<a>{a_xml}</a>"):
            arena.asset.append(el)
        pbody.append(ET.fromstring(b_xml))
        _add_toy_slide(pbody, index, item, contact, table_body, geom_to_part)


def toy_travel(item: dict[str, Any]) -> float:
    """Physical travel at the 0.75 transient squash (full slide travel)."""
    return (1.0 - toys.SQUISH_Z) * float(item["toy_height_m"])


def toy_tops(scene: Any) -> dict[str, float]:
    if not toys_applicable(scene):
        return {}
    return {it["part_id"]: float(it["toy_height_m"]) for it in toy_plan(scene, (0.0, 0.0, 1.0))}


# Collision envelope of each toy design (design decision of 2026-10-17):
# one or two ellipsoids that roughly envelop the toy's main volume -- no thin
# plates / wings / fins / ears / antennae (the bee wings and turtle shell
# plates, 1.6 mm thick, flipped the contact normal and let a fingertip sink
# through them).  Unscaled toy frame (base on z = 0, face +x, mirror-symmetric
# in y): (centre_x, centre_z, semi_a, semi_b, semi_c, pitch about y [rad]).
# Fitted by scripts/touch_toy_ellipsoids.py fit (IoU 0.80-0.96 with the core
# volume, 0.88-1.00 of it covered; figure: ``... figure``); the robot contact
# and the spec / cursor judgement (toy_touch_shapes) both use exactly these.
TOY_COLLISION_ELLIPSOIDS: dict[str, tuple[tuple[float, ...], ...]] = {
    "mouse": ((0.0005, 0.0175, 0.0271, 0.0202, 0.0179, 0.018),),
    "duck": ((-0.0024, 0.0157, 0.0254, 0.0208, 0.0156, 0.031), (0.0111, 0.0352, 0.0130, 0.0125, 0.0131, -1.294),),
    "chick": ((-0.0000, 0.0214, 0.0222, 0.0222, 0.0211, -1.558),),
    "ladybug": ((-0.0011, 0.0079, 0.0271, 0.0204, 0.0145, 0.058),),
    "penguin": ((0.0006, 0.0234, 0.0246, 0.0198, 0.0198, 1.445),),
    "frog": ((0.0005, 0.0121, 0.0255, 0.0225, 0.0154, -0.081),),
    "hedgehog": ((-0.0019, 0.0127, 0.0243, 0.0201, 0.0161, 0.036),),
    "fish": ((0.0021, 0.0205, 0.0214, 0.0157, 0.0188, 0.009),),
    "mushroom": ((-0.0000, 0.0124, 0.0122, 0.0122, 0.0175, -0.000), (-0.0000, 0.0300, 0.0249, 0.0249, 0.0167, 0.000),),
    "bear": ((0.0003, 0.0119, 0.0204, 0.0208, 0.0124, 0.029), (0.0035, 0.0297, 0.0171, 0.0160, 0.0157, 0.969),),
    "whale": ((0.0004, 0.0160, 0.0278, 0.0202, 0.0173, 0.081),),
    "bee": ((-0.0000, 0.0190, 0.0244, 0.0193, 0.0194, -0.000),),
    "snail": ((0.0102, 0.0102, 0.0188, 0.0088, 0.0126, -0.238), (-0.0051, 0.0198, 0.0209, 0.0129, 0.0179, -1.488),),
    "robot": ((0.0001, 0.0209, 0.0253, 0.0188, 0.0187, -1.565),),
    "cat": ((0.0000, 0.0174, 0.0225, 0.0223, 0.0189, 0.023),),
    "turtle": ((-0.0019, 0.0095, 0.0247, 0.0195, 0.0155, -0.019),),
}


def toy_collision_geoms(item: dict[str, Any]) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """The toy's collision ellipsoids in the part-body frame, exactly as
    ``_add_toy_slide`` emits them: (type, scaled size, position, rotation)."""
    Rz_ = toys.Rz(item["yaw"])
    sc = float(item["scale"])
    out = []
    for cx, cz, a, b, c, pitch in TOY_COLLISION_ELLIPSOIDS[item["toy"]]:
        out.append(("ellipsoid", np.array([a, b, c]) * sc, Rz_ @ (np.array([cx, 0.0, cz]) * sc),
                    Rz_ @ toys.Ry(pitch)))
    return out


# --- touch judgement on the spec / cursor path ------------------------------
#
# The robot execution backend registers a touch when a Panda fingertip collision geom
# (finger pads and finger bodies) meets one of a toy's collision primitives.
# The fingertip presses straight down from the travel plane, so a press at
# tool point xy reaches a toy iff the toy's xy shadow overlaps the fingers' xy
# footprint around xy.  The finger pair is held at one world orientation
# (robot.TOUCH_TOOL_YAW, fingers spread along world y), so that footprint is a
# world-aligned rectangle of half-extents TOUCH_TIP_HALF_X x TOUCH_TIP_HALF_Y:
# fitted to 3,840 robot presses scanned radially across the edge of 32 toys
# (the touch design notes).
TOUCH_TIP_HALF_X = 0.008
TOUCH_TIP_HALF_Y = 0.020


def _robot_camera_position(scene: Any) -> np.ndarray:
    """The camera position RobotTabletopEnv builds for ``scene`` (toy yaws face it)."""
    if "frame_pos" in scene.camera:
        return np.asarray(scene.camera["frame_pos"], float)
    from .robot import _camera_pose, _scene_frame_bounds

    position, _quat = _camera_pose(scene.camera, frame_bounds=_scene_frame_bounds(scene))
    return np.asarray(position, float)


def toy_touch_shapes(scene: Any, camera_pos: Any = None) -> dict[str, list[dict[str, Any]]]:
    """Part id -> the xy shadows of its toy's collision primitives (world
    frame): {"disk": centre, r} for spheres, {"ellipse": centre, M} for
    ellipsoids (inside iff (p-c)^T M (p-c) <= 1), {"capsule": a, b, r}."""
    cam = _robot_camera_position(scene) if camera_pos is None else np.asarray(camera_pos, float)
    xy = {str(spec["id"]): np.asarray(pose["xy"], float) for spec, pose in scene.parts}
    shapes: dict[str, list[dict[str, Any]]] = {}
    for item in toy_plan(scene, cam):
        pid = item["part_id"]
        out = []
        for gtype, size, pos, R in toy_collision_geoms(item):
            centre = xy[pid] + pos[:2]
            if gtype == "sphere":
                out.append({"kind": "disk", "c": centre, "r": float(size[0])})
            elif gtype == "ellipsoid":
                A = R @ np.diag(1.0 / np.asarray(size[:3], float) ** 2) @ R.T
                M = A[:2, :2] - np.outer(A[:2, 2], A[2, :2]) / A[2, 2]
                out.append({"kind": "ellipse", "c": centre, "M": M})
            elif gtype == "capsule":
                half = R[:, 2] * float(size[1])
                out.append({"kind": "capsule", "a": centre + half[:2], "b": centre - half[:2],
                            "r": float(size[0])})
            else:  # pragma: no cover - toys.build emits only these collision types
                raise ValueError(f"no touch shadow for toy collision type {gtype!r}")
        shapes[pid] = out
    return shapes


def _segment_hits_box(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
    """Liang-Barsky: does segment ab meet the axis-aligned box [lo, hi]?"""
    t0, t1 = 0.0, 1.0
    d = b - a
    for axis in (0, 1):
        if abs(float(d[axis])) < 1e-15:
            if not lo[axis] <= a[axis] <= hi[axis]:
                return False
            continue
        u0 = (lo[axis] - a[axis]) / d[axis]
        u1 = (hi[axis] - a[axis]) / d[axis]
        t0, t1 = max(t0, min(u0, u1)), min(t1, max(u0, u1))
        if t0 > t1:
            return False
    return True


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0.0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _shape_hits_box(shape: dict[str, Any], lo: np.ndarray, hi: np.ndarray) -> bool:
    """Does the shadow overlap the axis-aligned box [lo, hi]?"""
    if shape["kind"] == "disk":
        c = shape["c"]
        return float(np.linalg.norm(np.clip(c, lo, hi) - c)) <= shape["r"]
    corners = [np.array([x, y]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    edges = [(corners[0], corners[1]), (corners[1], corners[3]), (corners[3], corners[2]), (corners[2], corners[0])]
    if shape["kind"] == "capsule":
        a, b, r = shape["a"], shape["b"], shape["r"]
        if _segment_hits_box(a, b, lo, hi):
            return True
        nearest = min(
            [float(np.linalg.norm(np.clip(q, lo, hi) - q)) for q in (a, b)]
            + [_point_segment_distance(q, a, b) for q in corners]
        )
        return nearest <= r
    # ellipse (p - c)^T M (p - c) <= 1: convex, so its minimum over the box is
    # at the centre (inside) or on an edge (1-D quadratic, closed form)
    c, M = shape["c"], shape["M"]
    if bool(np.all(c >= lo) and np.all(c <= hi)):
        return True
    for e0, e1 in edges:
        d = e1 - e0
        w = e0 - c
        dMd = float(d @ M @ d)
        t = 0.0 if dMd <= 0.0 else float(np.clip(-(d @ M @ w) / dMd, 0.0, 1.0))
        q = w + t * d
        if float(q @ M @ q) <= 1.0:
            return True
    return False


def toy_touch_hits(
    shapes: list[dict[str, Any]],
    xy: Any,
    half_extents: tuple[float, float] = (TOUCH_TIP_HALF_X, TOUCH_TIP_HALF_Y),
) -> bool:
    """Does a fingertip press at ``xy`` reach the toy with these shadows?"""
    p = np.asarray(xy, float)
    h = np.asarray(half_extents, float)
    return any(_shape_hits_box(shape, p - h, p + h) for shape in shapes)


def toy_touch_part(
    scene: Any,
    xy: Any,
    shapes: dict[str, list[dict[str, Any]]] | None = None,
    half_extents: tuple[float, float] = (TOUCH_TIP_HALF_X, TOUCH_TIP_HALF_Y),
) -> str | None:
    """The toy a vertical fingertip press at ``xy`` touches, or None.  When
    the fingers would reach two toys the nearer part centre wins (then id),
    the spec env's tie rule."""
    shapes = toy_touch_shapes(scene) if shapes is None else shapes
    p = np.asarray(xy, float)
    candidates = []
    for spec, pose in scene.parts:
        pid = str(spec["id"])
        if toy_touch_hits(shapes[pid], p, half_extents):
            candidates.append((float(np.linalg.norm(p - np.asarray(pose["xy"], float))), pid))
    return min(candidates, default=(math.inf, None))[1]


def _add_toy_slide(pbody, index, item, contact, table_body, geom_to_part) -> None:
    """Physical toy: collision primitives on a spring-loaded vertical slide."""
    pid = item["part_id"]
    travel = toy_travel(item)
    name = f"vif_toyslide_{index}_{pid}"
    slide = ET.SubElement(pbody, "body", name=name, pos="0 0 0", gravcomp="1")
    m = TOY_SLIDE_MASS
    ET.SubElement(slide, "inertial", pos="0 0 0.01", mass=f"{m:.9g}", diaginertia=_f([m * 1e-3] * 3))
    ET.SubElement(slide, "joint", name=f"{name}_joint", type="slide", axis="0 0 1", limited="true",
                  range=f"-{travel:.9g} {TOY_REBOUND_FRAC * travel:.9g}", springref=f"{TOY_SLIDE_SPRINGREF:.9g}",
                  stiffness=f"{TOY_SLIDE_STIFFNESS:.9g}", damping=f"{TOY_SLIDE_DAMPING:.9g}",
                  armature="0.0002", solreflimit="0.002 1", solimplimit="0.99 0.9999 0.0001")
    # geoms live directly on the slide body so <exclude> applies
    for k, (gtype, size, pos, R) in enumerate(toy_collision_geoms(item)):
        gn = f"vif_toycol_{index}_{k}_{pid}"
        ET.SubElement(slide, "geom", name=gn, type=gtype, size=_f(size),
                      pos=_f(pos), quat=_f(toys._quat(R)), rgba="0 0 0 0", group="3",
                      contype="1", conaffinity="1", mass="0", friction="1 0.005 0.0001",
                      # The spring joint supplies the toy's compliance. Keep
                      # its collision surface at the declared 6 ms response,
                      # rather than averaging it with the finger's softer
                      # 20 ms default (13 ms mixed contact).
                      priority="1", solref="0.006 1", solimp="0.97 0.995 0.0005")
        if geom_to_part is not None:
            geom_to_part[gn] = pid
    for other in (pbody.get("name"), table_body):
        if other:
            ET.SubElement(contact, "exclude", body1=name, body2=other)


BOUNCE_TAU = 0.30      # s (render-only mode); slow enough to read at 8 fps
BOUNCE_PERIOD = 0.70   # s


def squash_amount(dt: float) -> float:
    """Render-only mode (a toy without a slide): 0 = rest, 1 = squished; a
    damped squash-and-rebound that returns to rest (no retained flattening)."""
    if dt <= 0.0:
        return 0.0
    # fast press (50 ms), then a decaying rebound oscillation back to 0
    return (1.0 - math.exp(-dt / 0.05)) * math.exp(-dt / BOUNCE_TAU) * math.cos(2.0 * math.pi * dt / BOUNCE_PERIOD)


class ToyPressSync:
    """Visual press response, independent of render frequency.

    The spring slide and contact/event semantics are unchanged. The slide
    displacement drives a transient squash (0.75 height at full travel) and
    rebound; once the slide is back at rest the toy has its full shape again.
    An accepted touch turns the toy's light on (``apply_press_cue``: frosted
    OFF -> saturated, emissive ON), which stays on until reset: the persistent
    progress cue (2026-10-23). Observe on control
    ticks, even without a camera.

    Deform the fresh MjvScene, never the simulation model: one affine map of
    every primitive AND mesh about the toy base preserves all surface details,
    colours and material coordinates. OpenGL applies this matrix to vertices
    and its inverse transpose to normals (MuJoCo enables GL_NORMALIZE).
    """

    def __init__(self, model: Any) -> None:
        import mujoco
        self.model = model
        self.toys: dict[str, dict[str, Any]] = {}
        self.geom_to_toy: dict[int, dict[str, Any]] = {}
        self.geom_object_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        for b in range(model.nbody):
            n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if not n.startswith("vif_toy_"):
                continue
            _, _, index, name, scale, pid = n.split("_", 5)
            geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == b]
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"vif_toyslide_{index}_{pid}_joint")
            item = {"name": name, "scale": float(scale), "geoms": geoms, "body": b,
                    "t0": None, "level": 0.0,
                    "glow_on": False,
                    "qadr": int(model.jnt_qposadr[jid]) if jid >= 0 else None,
                    "travel": float(-model.jnt_range[jid][0]) if jid >= 0 else None}
            self.toys[pid] = item
            self.geom_to_toy.update((gid, item) for gid in geoms)

    def accept_touch(self, part_id: str, time: float) -> None:
        """Latch at event acceptance, including shallow contacts, without a render."""
        item = self.toys.get(part_id)
        if item is not None:
            self._light(item)
            if item["t0"] is None:
                item["t0"] = float(time)

    def _light(self, item: dict[str, Any]) -> None:
        """Only accepted touches turn the glow on; slide displacement cannot."""
        item["glow_on"] = True

    def __call__(self, model: Any, touch_counts: Any, data: Any) -> None:
        del model  # this synchronizer must never write simulation geometry
        time = float(data.time)
        for pid, item in self.toys.items():
            if int(touch_counts.get(pid, 0)) > 0:
                self._light(item)
            if item["qadr"] is not None:
                frac = float(np.clip(-float(data.qpos[item["qadr"]]) / item["travel"], -TOY_REBOUND_FRAC, 1.0))
                if item["t0"] is None and (frac > 0.5 or int(touch_counts.get(pid, 0)) > 0):
                    item["t0"] = time
                # transient only: 1 = full travel (0.75 height), < 0 = rebound stretch
                item["level"] = frac
            else:
                if item["t0"] is None and int(touch_counts.get(pid, 0)) > 0:
                    item["t0"] = time
                item["level"] = 0.0 if item["t0"] is None else squash_amount(time - item["t0"])

    def deform_scene(self, scene: Any, data: Any) -> None:
        """Apply once, immediately after mjv_updateScene builds fresh geoms."""
        transforms = {}
        for item in self.toys.values():
            sz = 1.0 - (1.0 - toys.SQUISH_Z) * item["level"]
            # Volume-preserving widening, capped at the layout's SQUISH_XY.
            sxy = min(toys.SQUISH_XY, 1.0 / math.sqrt(sz))
            R = np.asarray(data.xmat[item["body"]]).reshape(3, 3)
            transforms[item["body"]] = (R @ np.diag([sxy, sxy, sz]) @ R.T,
                                         np.asarray(data.xpos[item["body"]]), max(sxy, sz))
        for geom in scene.geoms[:scene.ngeom]:
            if int(geom.objtype) != self.geom_object_type:
                continue
            item = self.geom_to_toy.get(int(geom.objid))
            if item is None:
                continue
            apply_press_cue(geom, item["glow_on"], item["name"])
            if abs(item["level"]) < 1e-12:
                continue
            S, origin, bound_scale = transforms[item["body"]]
            geom.pos[:] = origin + S @ (geom.pos - origin)
            geom.mat[:] = S @ geom.mat.reshape(3, 3)
            geom.modelrbound *= bound_scale


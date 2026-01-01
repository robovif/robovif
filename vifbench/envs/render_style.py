"""Cozy artwork shared by every tabletop renderer.

The cozy look of
:class:`vifbench.envs.robot.RobotTabletopEnv` scenes: warm walls, glazed
casement window with a sky and hills behind it, round rug, small picture
frame, very light birch table top, light-wood table legs, light-grey robot
pedestal, the seeded clutter props hidden, and a soft key/fill/headlight rig.

All tabletop test-scene images, required end states, cursor and robot renders use this look. Furniture
room renderers keep their independent artwork. There are no style selectors.

Rendering-only contract
-----------------------
* XML stage (:func:`apply_render_style_xml`, end of ``build_robot_arena``):
  only adds geoms/bodies that are ``contype=0 conaffinity=0`` and joint-free
  (static, never collide), swaps the table-top *texture file* and material
  colour, sets ``rgba`` on visual geoms, and edits ``<light>`` / headlight.
* Compiled stage (:func:`apply_render_style`, after ``execution_backend.reset``):
  writes only ``geom_rgba`` / ``geom_matid`` of non-colliding geoms (asserted),
  material colour/texture/emission of the backdrop wall material, light
  colours/shadow flags, headlight and skybox texels.
* Never edited: collision geoms' shape/pose, masses, joints, actuators, solver
  options, the family camera, scoring, or the scene spec / test-case UID.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from io import BytesIO
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# cozy preset parameters (single source of truth)
# --------------------------------------------------------------------------
COZY: dict[str, Any] = {
    # room (compiled stage)
    "floor_rgba": (0.65, 0.51, 0.37, 1.0),   # darker: compensates the brighter ambient
    "wall_rgba": (0.97, 0.84, 0.70, 1.0),
    "wall_emission": 0.08,
    "trim_rgba": (0.99, 0.95, 0.88, 1.0),
    "table_body_rgba": (0.88, 0.74, 0.56, 1.0),   # backdrop legs / aprons
    "pedestal_rgba": (0.70, 0.70, 0.73, 1.0),     # robosuite mount (black by default)
    "sky_rgb": (0.99, 0.95, 0.88),
    # table top (XML stage): light birch planks, mean colour = table_top_rgb
    "table_top_rgb": (0.95, 0.88, 0.76),
    "table_top_specular": 0.1,
    "table_top_shininess": 0.2,
    # lighting (XML stage); directions are given in a reference frame whose
    # camera azimuth is ``light_ref_azimuth_deg`` and are rotated into the
    # family camera's azimuth so the look is the same from every seeded camera
    "light_ref_azimuth_deg": 135.0,
    # soft, light cast shadows (arm shadow / lit table >= 0.85): weak shadowing key,
    # more shadow-less ambient + fill; table/wall pixel targets kept
    "headlight": {"ambient": 0.58, "diffuse": 0.32, "specular": 0.05},
    "key": {"dir": (0.3, -0.2, -1.0), "offset_xy": (-0.15, 0.10), "height": 0.5,
            "diffuse": (0.20, 0.191, 0.178), "specular": (0.15, 0.15, 0.15),
            "cutoff": 48.0, "castshadow": True},
    "fill": {"dir": (-0.5, -0.5, -0.6), "diffuse": (0.20, 0.20, 0.213), "castshadow": False},
    # props (XML stage)
    "rug": True,
    "picture_frame": True,
    "glazed_window": True,
}

# --------------------------------------------------------------------------
# XML stage
# --------------------------------------------------------------------------
def _vis(**kw: str) -> dict[str, str]:
    base = {"contype": "0", "conaffinity": "0", "group": "1"}
    base.update(kw)
    return base


def _f(v: Any) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


@lru_cache(maxsize=16)
def _birch_texture_png(mean_rgb: tuple[float, ...], size: int, seed: int) -> bytes:
    from PIL import Image
    rng = np.random.default_rng(seed)
    h = w = size
    y, x = np.mgrid[0:h, 0:w].astype(float)
    planks = 4
    plank = (y * planks // h).astype(int)
    tone = np.array([0.0, 0.018, -0.012, 0.010])[plank % 4]
    warp = 6 * np.sin(x / 61.0 + plank * 1.7) + 3 * np.sin(x / 23.0 + plank)
    grain = 0.5 + 0.5 * np.sin((y + warp) * 2 * math.pi / 9.0 + 2.0 * np.sin(x / 140.0 + plank))
    fine = rng.normal(0, 1, (h, w))
    fine = (fine + np.roll(fine, 1, 1) + np.roll(fine, 2, 1) + np.roll(fine, 3, 1)) / 4
    v = 1.0 + tone - 0.03 * grain ** 3 + 0.008 * fine
    v = np.where(np.mod(y, h / planks) < 1.2, v - 0.06, v)
    v = v / v.mean()
    rgb = np.clip(np.asarray(mean_rgb, float)[None, None, :] * v[..., None], 0, 1)
    encoded = BytesIO()
    Image.fromarray(np.round(rgb * 255).astype(np.uint8)).save(encoded, format="PNG")
    return encoded.getvalue()


def write_birch_texture(path: Path, mean_rgb: Any, size: int = 512, seed: int = 7) -> Path:
    """Write the canonical birch texture, repairing stale cached bytes."""
    expected = _birch_texture_png(tuple(map(float, mean_rgb)), size, seed)
    if path.exists() and path.read_bytes() == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.png")
    tmp.write_bytes(expected)
    os.replace(tmp, path)
    return path


def _room_props(world: ET.Element, asset: ET.Element, p: dict[str, Any]) -> None:
    def g(name: str, **kw: str) -> None:
        ET.SubElement(world, "geom", name=f"vif_style_{name}", **_vis(**kw))

    ET.SubElement(asset, "material", name="vif_style_soft", specular="0.05", shininess="0.1")
    ET.SubElement(asset, "material", name="vif_style_gloss", specular="0.3", shininess="0.5")
    if p["rug"]:
        g("rug", type="cylinder", size="0.62 0.003", pos="0.05 -0.80 0.003", rgba="0.90 0.66 0.56 1", material="vif_style_soft")
        g("rug_ring", type="cylinder", size="0.50 0.0035", pos="0.05 -0.80 0.0035", rgba="0.94 0.80 0.68 1", material="vif_style_soft")
        g("rug_core", type="cylinder", size="0.34 0.004", pos="0.05 -0.80 0.004", rgba="0.90 0.66 0.56 1", material="vif_style_soft")
    if p["picture_frame"]:
        fx, fy, fz = -0.34, -1.318, 0.50
        # The emitted sky encodes the descriptor's seeded wall and offset.
        # On the south wall, reserve the opening plus the glazed casing
        # (two 0.024 m half-widths on each side). Keep clear scenes unchanged.
        sky = world.find("geom[@name='vif_backdrop_window_sky']")
        if sky is not None:
            wx, wy, _ = map(float, sky.get("pos").split())
            sx, sy, _ = map(float, sky.get("size").split())
            if wy < 0 and sy < sx:
                if abs(fx - wx) < 0.15 + sx + 2 * 0.024:
                    fx = 0.70
                else:
                    # The sill extends 0.38 m along the wall, beyond the
                    # casing. A 10 mm world gap still overlaps in the fixed
                    # camera's projection. Reserve 50 mm, moving only the
                    # south/+0.20 layout from -0.34 to -0.38 m.
                    fx = min(fx, round(wx - 0.38 - 0.15 - 0.05, 6))
        g("frame", type="box", size="0.15 0.008 0.11", pos=f"{fx} {fy} {fz}", rgba="0.95 0.80 0.55 1", material="vif_style_gloss")
        g("frame_art", type="box", size="0.125 0.009 0.088", pos=f"{fx} {fy + 0.002} {fz}", rgba="0.70 0.88 0.98 1", material="vif_style_soft")
        g("frame_hill", type="ellipsoid", size="0.12 0.010 0.04", pos=f"{fx + 0.02} {fy + 0.004} {fz - 0.07}", rgba="0.55 0.82 0.45 1", material="vif_style_soft")
        g("frame_sun", type="cylinder", size="0.028 0.006", pos=f"{fx - 0.06} {fy + 0.009} {fz + 0.035}",
          quat="0.7071068 0.7071068 0 0", rgba="1.0 0.82 0.30 1", material="vif_style_soft")


def _glazed_window(world: ET.Element, asset: ET.Element) -> None:
    """Hide the backdrop's flat window block and add a glazed casement window."""

    sky = None
    for geom in world.findall("geom"):
        n = geom.get("name") or ""
        if n == "vif_backdrop_window_sky":
            sky = geom
        if n.startswith("vif_backdrop_window") and n != "vif_backdrop_window_sill":
            geom.set("rgba", "0 0 0 0")
            geom.attrib.pop("material", None)
    if sky is None:
        return
    c = np.array([float(v) for v in sky.get("pos").split()])
    s = np.array([float(v) for v in sky.get("size").split()])
    ax = int(np.argmin(s[:2]))                 # wall normal axis (0=x, 1=y)
    n = np.zeros(3)
    n[ax] = -math.copysign(1.0, c[ax])         # inward normal
    hw, hh = s[1 - ax], s[2]                   # opening half width / height
    wall = c - n * (s[ax] + 0.006)             # just in front of the wall face
    yaw_n = math.atan2(n[1], n[0])

    def q_yaw(a: float) -> str:
        return _f([math.cos(a / 2), 0, 0, math.sin(a / 2)])

    ET.SubElement(asset, "material", name="vif_style_view", specular="0", shininess="0", emission="0.55")
    ET.SubElement(asset, "material", name="vif_style_glass", specular="0.9", shininess="0.95", reflectance="0.15")
    ET.SubElement(asset, "material", name="vif_style_paint", specular="0.25", shininess="0.4")
    # joint-free static body: local x = along wall, local y = into room, z up
    view = ET.SubElement(world, "body", name="vif_style_window", pos=_f(wall), quat=q_yaw(yaw_n - math.pi / 2))

    def g(parent: ET.Element, name: str, **kw: str) -> None:
        ET.SubElement(parent, "geom", name=f"vif_style_window_{name}", **_vis(**kw))

    for k, (z0, col) in enumerate(((0.55, "0.62 0.82 0.98 1"), (0.15, "0.72 0.88 1.0 1"), (-0.25, "0.82 0.93 1.0 1"))):
        g(view, f"sky{k}", type="box", size=_f([hw, 0.001, hh * 0.45]), pos=_f([0, 0.001 + 0.0005 * k, hh * z0]),
          rgba=col, material="vif_style_view")
    g(view, "hill0", type="ellipsoid", size=_f([hw * 0.75, 0.002, hh * 0.32]), pos=_f([-hw * 0.35, 0.004, -hh * 0.92]),
      rgba="0.56 0.82 0.46 1", material="vif_style_view")
    g(view, "hill1", type="ellipsoid", size=_f([hw * 0.8, 0.002, hh * 0.25]), pos=_f([hw * 0.45, 0.005, -hh * 0.95]),
      rgba="0.47 0.76 0.40 1", material="vif_style_view")
    for k, (dx, dz, r) in enumerate(((-0.05, 0.0, 0.035), (0.0, 0.012, 0.045), (0.05, 0.0, 0.032))):
        g(view, f"cloud{k}", type="ellipsoid", size=_f([r, 0.002, r * 0.6]), pos=_f([-hw * 0.3 + dx, 0.006, hh * 0.45 + dz]),
          rgba="1 1 1 1", material="vif_style_view")
    fw, fd = 0.024, 0.030
    paint = "0.99 0.96 0.90 1"
    g(view, "case_l", type="box", size=_f([fw, fd, hh + fw]), pos=_f([-hw - fw, fd, 0]), rgba=paint, material="vif_style_paint")
    g(view, "case_r", type="box", size=_f([fw, fd, hh + fw]), pos=_f([hw + fw, fd, 0]), rgba=paint, material="vif_style_paint")
    g(view, "case_t", type="box", size=_f([hw + 2 * fw, fd, fw]), pos=_f([0, fd, hh + fw]), rgba=paint, material="vif_style_paint")
    g(view, "case_b", type="box", size=_f([hw + 2 * fw, fd, fw]), pos=_f([0, fd, -hh - fw]), rgba=paint, material="vif_style_paint")
    # two casement sashes hinged at the casing (static, no joints); left one ajar
    sw, sb = hw / 2.0, 0.014
    for side, ang in ((-1, math.radians(28)), (1, 0.0)):
        sash = ET.SubElement(view, "body", name=f"vif_style_window_sash{side + 1}",
                             pos=_f([side * hw, 0.020, 0.0]), quat=q_yaw(-side * ang))
        cx = -side * sw
        for nm, size, pos in (("l", [sb, 0.010, hh], [cx - sw + sb, 0, 0]), ("r", [sb, 0.010, hh], [cx + sw - sb, 0, 0]),
                              ("t", [sw, 0.010, sb], [cx, 0, hh - sb]), ("b", [sw, 0.010, sb], [cx, 0, -hh + sb]),
                              ("bar", [sw, 0.008, sb * 0.45], [cx, 0, 0.0])):
            g(sash, f"s{side + 1}_{nm}", type="box", size=_f(size), pos=_f(pos), rgba=paint, material="vif_style_paint")
        g(sash, f"s{side + 1}_glass", type="box", size=_f([sw - sb, 0.0015, hh - sb]), pos=_f([cx, 0, 0]),
          rgba="0.80 0.92 1.0 0.22", material="vif_style_glass")
        g(sash, f"s{side + 1}_handle", type="capsule", size="0.006 0.022", pos=_f([cx - side * (sw - 2.2 * sb), 0.018, 0]),
          rgba="0.85 0.70 0.40 1", material="vif_style_gloss")


def _lights(world: ET.Element, root: ET.Element, cam: np.ndarray, p: dict[str, Any], table_top_z: float) -> None:
    delta = math.atan2(cam[1], cam[0]) - math.radians(p["light_ref_azimuth_deg"])
    c, s = math.cos(delta), math.sin(delta)

    def rot(v: Any) -> np.ndarray:
        v = np.asarray(v, float)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2] if v.size > 2 else 0.0])

    key, fill = p["key"], p["fill"]
    lights = world.findall("light")
    if lights:
        off = rot(key["offset_xy"])
        lights[0].attrib.update({
            "dir": _f(rot(key["dir"])), "pos": _f([off[0], off[1], table_top_z + key["height"]]),
            "diffuse": _f(key["diffuse"]), "specular": _f(key["specular"]),
            "directional": "false", "castshadow": str(bool(key["castshadow"])).lower(),
            "cutoff": f"{key['cutoff']:g}", "exponent": "0", "attenuation": "1 0 0",
        })
    for extra in lights[1:]:
        world.remove(extra)
    d = rot(fill["dir"])
    ET.SubElement(world, "light", name="vif_style_fill", dir=_f(d),
                  pos=_f(-d / np.linalg.norm(d) + np.array([0, 0, 0.8])), diffuse=_f(fill["diffuse"]),
                  specular="0 0 0", directional="true", castshadow=str(bool(fill["castshadow"])).lower())
    head = root.find("visual/headlight")
    if head is not None:
        hl = p["headlight"]
        head.attrib.update({k: _f([hl[k]] * 3) for k in ("ambient", "diffuse", "specular")})


def apply_render_style_xml(arena: Any, *, camera_pos: Any, work_dir: Path | str, table_top_z: float) -> bool:
    """Apply the cozy XML artwork without changing physical geometry."""

    p = COZY
    root, world, asset = arena.root, arena.worldbody, arena.asset
    tex = asset.find("texture[@name='vif_laminate_tex']")
    if tex is None:
        tex = asset.find("texture[@name='table_wood']")
    if tex is not None:
        rgb = p["table_top_rgb"]
        name = "vif_style_birch_" + "_".join(f"{int(round(v * 1000)):04d}" for v in rgb) + ".png"
        tex.set("file", str(write_birch_texture(Path(work_dir) / name, rgb)))
    mat = asset.find("material[@name='vif_table_laminate']")
    if mat is None:
        mat = asset.find("material[@name='table_material']")
    if mat is not None:
        mat.attrib.update({"rgba": "1 1 1 1", "specular": f"{p['table_top_specular']:g}",
                           "shininess": f"{p['table_top_shininess']:g}"})
    table_visual = getattr(arena, "table_visual", None)
    if table_visual is not None:
        table_visual.set("rgba", "1 1 1 1")   # visual geom only; collision geom untouched
    _room_props(world, asset, p)
    if p["glazed_window"]:
        _glazed_window(world, asset)
    _lights(world, root, np.asarray([float(v) for v in camera_pos], float), p, float(table_top_z))
    return True


# --------------------------------------------------------------------------
# compiled-model stage
# --------------------------------------------------------------------------
def style_tabletop_xml(xml: str, *, camera_pos: Any, work_dir: Path | str) -> str:
    """Apply the same cozy preset to a case-authored cursor scene's XML."""
    from types import SimpleNamespace

    root = ET.fromstring(xml)
    world, asset = root.find("worldbody"), root.find("asset")
    arena = SimpleNamespace(root=root, worldbody=world, asset=asset, table_visual=None)
    apply_render_style_xml(arena, camera_pos=camera_pos, work_dir=work_dir,
                           table_top_z=0.0)
    p = COZY
    # The robot's tabletop is 0.8 m above its floor; cursor scenes put the
    # tabletop at z=0. Move only the preset's floor/wall decoration into that
    # coordinate frame. The glazing was already anchored to the scene window.
    from .backdrop import FLOOR_BELOW_TABLETOP

    for geom in world.findall("geom"):
        if (geom.get("name") or "").startswith(("vif_style_rug", "vif_style_frame")):
            position = [float(value) for value in geom.get("pos", "0 0 0").split()]
            position[2] -= FLOOR_BELOW_TABLETOP
            geom.set("pos", _f(position))
    material = asset.find("material[@name='tabletop_surface_material']")
    if material is not None:
        texture = asset.find("texture[@name='vif_backdrop_table_tex']")
        if texture is not None:
            texture.set("file", str(write_birch_texture(Path(work_dir) / "cozy_tabletop_birch.png", p["table_top_rgb"])))
            material.set("texture", texture.get("name"))
        material.attrib.update(rgba="1 1 1 1", specular=str(p["table_top_specular"]), shininess=str(p["table_top_shininess"]))
    # Room colours, wall emission and skybox pixels are applied by the same
    # compiled-model hook as robot renders. Do not repaint the original window
    # blocks here: _glazed_window has hidden them behind the new glazing.
    return ET.tostring(root, encoding="unicode")


def style_cloth_xml(root: ET.Element, *, work_dir: Path | str, seed: int = 0,
                    camera_pos: Any | None = None) -> None:
    """Dress a cloth physics template with the shared cozy tabletop artwork."""
    from types import SimpleNamespace
    from .backdrop import emit_backdrop_mjcf

    world, asset = root.find("worldbody"), root.find("asset")
    table = world.find("geom[@name='table']")
    camera = world.find("camera[@name='overhead']")
    if table is None or camera is None:
        raise ValueError("cloth artwork requires its table and overhead camera")
    size = np.fromstring(table.get("size", ""), sep=" ")
    position = np.fromstring(table.get("pos", "0 0 0"), sep=" ")
    top_z = float(position[2] + size[2])
    if camera_pos is None:
        camera_pos = np.fromstring(camera.get("pos", ""), sep=" ")
    # Rebuilding an already dressed XML uses fresh shared art, rather than
    # accumulating duplicate names when the generator and probe both dress it.
    for element in list(world):
        if (element.get("name") or "").startswith(("vif_backdrop_", "vif_style_")):
            world.remove(element)
    for element in list(asset):
        if (element.get("name") or "").startswith(("vif_backdrop_", "vif_style_")):
            asset.remove(element)
    texture = asset.find("texture[@name='table_wood']")
    if texture is None:
        texture = ET.SubElement(asset, "texture", name="table_wood", type="2d")
    asset.find("material[@name='table_material']").set("texture", "table_wood")
    if not world.findall("light"):
        ET.SubElement(world, "light")
    backdrop = emit_backdrop_mjcf(seed, Path(work_dir), prefix="vif_backdrop",
                                 tabletop_z=top_z, table_half_size=size,
                                 absolute_texture_paths=True)
    asset.extend(ET.fromstring("<asset>" + backdrop.assets_xml + "</asset>"))
    world.extend(ET.fromstring("<worldbody>" + backdrop.worldbody_xml + "</worldbody>"))
    apply_render_style_xml(
        SimpleNamespace(root=root, worldbody=world, asset=asset, table_visual=None),
        camera_pos=camera_pos, work_dir=work_dir, table_top_z=top_z,
    )
    # Raw generated XML can be rendered directly, so bake the compiled colour
    # stage into its visual-only room and skybox as well.
    for geom in world.findall(".//geom"):
        name = geom.get("name", "")
        if name.startswith("vif_backdrop_prop"):
            geom.attrib.pop("material", None)
            geom.set("rgba", "0 0 0 0")
        elif name == "vif_backdrop_room_floor":
            geom.attrib.pop("material", None)
            geom.set("rgba", _f(COZY["floor_rgba"]))
        elif name.startswith("vif_backdrop_room_") and name.endswith("_wall"):
            material = asset.find("material[@name='" + geom.get("material", "") + "']")
            material.attrib.pop("texture", None)
            material.set("rgba", _f(COZY["wall_rgba"]))
            material.set("emission", str(COZY["wall_emission"]))
            geom.set("rgba", "0.5 0.5 0.5 1")
        elif name.startswith(("vif_backdrop_baseboard", "vif_backdrop_wainscot", "vif_backdrop_trim")) or name == "vif_backdrop_window_sill":
            geom.attrib.pop("material", None)
            geom.set("rgba", _f(COZY["trim_rgba"]))
        elif name.startswith("vif_backdrop_table"):
            geom.attrib.pop("material", None)
            geom.set("rgba", _f(COZY["table_body_rgba"]))
    for texture in asset.findall("texture[@type='skybox']"):
        texture.set("rgb1", _f(COZY["sky_rgb"]))
        texture.set("rgb2", _f(COZY["sky_rgb"]))


def apply_render_style(model: Any) -> bool:
    """Apply the cozy compiled-model colours and skybox."""

    p = COZY
    import mujoco

    def gname(i: int) -> str:
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""

    def bname(i: int) -> str:
        return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) or ""

    def paint(i: int, rgba: Any) -> None:
        if model.geom_contype[i] != 0 or model.geom_conaffinity[i] != 0:
            raise AssertionError(f"render style refuses collidable geom {gname(i)!r}")
        model.geom_matid[i] = -1
        model.geom_rgba[i] = rgba

    glazed = bool(p["glazed_window"])
    for i in range(model.ngeom):
        n, b = gname(i), bname(i)
        if n.startswith("vif_backdrop_prop") or b.startswith("vif_backdrop_prop"):
            paint(i, (0.0, 0.0, 0.0, 0.0))          # hide clutter props (sofa, plant, ...)
        elif n == "vif_backdrop_room_floor":
            paint(i, p["floor_rgba"])
        elif n.startswith("vif_backdrop_room_") and n.endswith("_wall"):
            mid = int(model.geom_matid[i])
            if mid >= 0:                            # flat warm wall via its material
                model.mat_texid[mid] = -1
                model.mat_rgba[mid] = p["wall_rgba"]
                model.mat_emission[mid] = p["wall_emission"]
                model.geom_rgba[i] = (0.5, 0.5, 0.5, 1.0)
            else:
                paint(i, p["wall_rgba"])
        elif n.startswith(("vif_backdrop_baseboard", "vif_backdrop_wainscot", "vif_backdrop_trim")):
            paint(i, p["trim_rgba"])
        elif n.startswith("vif_backdrop_window"):
            if not glazed or n == "vif_backdrop_window_sill":
                paint(i, p["trim_rgba"])            # glazed window replaced the rest at XML stage
        elif n.startswith("vif_backdrop_table"):
            paint(i, p["table_body_rgba"])
        elif n.startswith("vif_backdrop_"):
            paint(i, p["wall_rgba"])
        elif b.startswith("fixed_mount") and model.geom_group[i] == 1:
            paint(i, p["pedestal_rgba"])            # black robosuite pedestal -> light grey
    for t in range(model.ntex):                     # flat warm skybox
        if int(model.tex_type[t]) == int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            adr, w, h, c = (int(model.tex_adr[t]), int(model.tex_width[t]),
                            int(model.tex_height[t]), int(model.tex_nchannel[t]))
            px = np.zeros((w * h, c), dtype=np.uint8)
            px[:, :3] = np.round(np.asarray(p["sky_rgb"]) * 255).astype(np.uint8)
            if c == 4:
                px[:, 3] = 255
            model.tex_data[adr: adr + w * h * c] = px.reshape(-1)
    return True

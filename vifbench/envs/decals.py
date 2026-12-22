"""Flat visual-only markings ("decals") shared by the cursor and robot renderers.

Two declarative sources, both optional and absent from every scene that
predates them, so existing scenes compile byte-identically:

* ``Scene.table["decals"]`` -- static markings painted on the table top, in
  world xy (a fixture outline, coloured side bars, a start pad).
* ``part_spec["decals"]`` -- markings on a part's top face, in the part's own
  frame (an orientation arrow, coloured contact dots). They are emitted as
  children of the part body, so they move and turn with the part.

Each decal is ``{"shape": "box" | "cylinder", "xy": [x, y], "size": [...],
"rgb": [r, g, b]}`` with optional ``"yaw"`` (radians, box only),
``"lift"`` (metres above the supporting surface, default 0.0004) and
``"half_height"`` (default 0.0004). ``size`` is ``[half_x, half_y]`` for a box
and ``[radius]`` for a cylinder. Decals never collide (contype 0).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

DEFAULT_LIFT = 0.0004
DEFAULT_HALF_HEIGHT = 0.0004


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _vector(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    return [_finite(item, label) for item in value]


def _text(values: list[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _normalized(decal: Any, label: str) -> dict[str, Any]:
    if not isinstance(decal, dict):
        raise TypeError(f"{label} must be a dictionary")
    shape = decal.get("shape")
    if shape not in ("box", "cylinder"):
        raise ValueError(f"{label}.shape must be 'box' or 'cylinder'")
    xy = _vector(decal.get("xy"), 2, f"{label}.xy")
    size = _vector(decal.get("size"), 2 if shape == "box" else 1, f"{label}.size")
    if any(value <= 0.0 for value in size):
        raise ValueError(f"{label}.size must be positive")
    rgb = _vector(decal.get("rgb"), 3, f"{label}.rgb")
    if not all(0.0 <= value <= 255.0 for value in rgb):
        raise ValueError(f"{label}.rgb channels must lie in [0,255]")
    half_height = _finite(decal.get("half_height", DEFAULT_HALF_HEIGHT), f"{label}.half_height")
    lift = _finite(decal.get("lift", DEFAULT_LIFT), f"{label}.lift")
    if half_height <= 0.0 or lift < 0.0:
        raise ValueError(f"{label} half_height must be positive and lift non-negative")
    return {
        "shape": shape,
        "xy": xy,
        "size": size,
        "rgb": rgb,
        "yaw": _finite(decal.get("yaw", 0.0), f"{label}.yaw"),
        "lift": lift,
        "half_height": half_height,
        "emission": _finite(decal.get("emission", 0.15), f"{label}.emission"),
    }


def _emit(
    decals: list[dict[str, Any]],
    *,
    prefix: str,
    base_z: float,
    frame_yaw: float,
    frame_xy: tuple[float, float],
    massless: bool,
) -> tuple[list[ET.Element], list[ET.Element]]:
    assets: list[ET.Element] = []
    geoms: list[ET.Element] = []
    cos_f, sin_f = math.cos(frame_yaw), math.sin(frame_yaw)
    for index, decal in enumerate(decals):
        material = f"{prefix}_material_{index}"
        rgba = [value / 255.0 for value in decal["rgb"]] + [1.0]
        assets.append(
            ET.Element(
                "material",
                name=material,
                rgba=_text(rgba),
                emission=f"{decal['emission']:.6g}",
                specular="0.1",
                shininess="0.1",
            )
        )
        local_x, local_y = decal["xy"]
        x = frame_xy[0] + cos_f * local_x - sin_f * local_y
        y = frame_xy[1] + sin_f * local_x + cos_f * local_y
        z = base_z + decal["lift"] + decal["half_height"]
        attributes = {
            "name": f"{prefix}_geom_{index}",
            "type": decal["shape"],
            "pos": _text([x, y, z]),
            "material": material,
            "contype": "0",
            "conaffinity": "0",
            "group": "1",
        }
        if decal["shape"] == "box":
            attributes["size"] = _text([*decal["size"], decal["half_height"]])
            attributes["euler"] = _text([0.0, 0.0, frame_yaw + decal["yaw"]])
        else:
            attributes["size"] = _text([decal["size"][0], decal["half_height"]])
        if massless:
            attributes["mass"] = "0"
        geoms.append(ET.Element("geom", **attributes))
    return assets, geoms


def table_decals(
    table: dict[str, Any],
    *,
    prefix: str,
    z_offset: float = 0.0,
) -> tuple[list[ET.Element], list[ET.Element]]:
    """Material assets and worldbody geoms for ``table["decals"]`` (world xy)."""

    raw = table.get("decals")
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        raise TypeError("table.decals must be a list")
    decals = [_normalized(value, f"table.decals[{index}]") for index, value in enumerate(raw)]
    return _emit(
        decals,
        prefix=prefix,
        base_z=float(z_offset),
        frame_yaw=0.0,
        frame_xy=(0.0, 0.0),
        massless=False,
    )


def part_decals(
    spec: dict[str, Any],
    *,
    yaw: float,
    top_z: float,
    prefix: str,
    massless: bool = False,
) -> tuple[list[ET.Element], list[ET.Element]]:
    """Material assets and body-frame geoms for ``spec["decals"]``.

    The part body itself carries no rotation in either renderer (its mesh geom
    is turned by the scene yaw), so part-frame decal positions are rotated by
    ``yaw`` here. ``top_z`` is the part's top face in the body frame.
    """

    raw = spec.get("decals")
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        raise TypeError("part decals must be a list")
    decals = [_normalized(value, f"part decals[{index}]") for index, value in enumerate(raw)]
    return _emit(
        decals,
        prefix=prefix,
        base_z=float(top_z),
        frame_yaw=float(yaw),
        frame_xy=(0.0, 0.0),
        massless=massless,
    )


def to_xml(elements: list[ET.Element]) -> str:
    return "".join(ET.tostring(element, encoding="unicode") for element in elements)


__all__ = ["part_decals", "table_decals", "to_xml"]

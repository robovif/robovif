"""Canonical seeded receptacle dressing and backend-neutral static geometry."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

RECEPTACLE_STYLE_KINDS = (
    "ceramic_plate",
    "shallow_bowl",
    "wooden_tray",
    "cork_coaster",
    "fabric_placemat",
    "wooden_cutting_board",
)
_RECEPTACLE_MATERIAL_FINISH = {
    # A restrained glaze: still visibly ceramic without a broad white hotspot
    # overwhelming the serialized body/border colors.
    "ceramic_plate": (0.22, 0.38, 0.0),
    # Woven placemats are diffuse.  In particular, do not inherit MuJoCo's
    # glossy material defaults (0.5 specular / 0.5 shininess).
    "fabric_placemat": (0.03, 0.04, 0.0),
    "shallow_bowl": (0.22, 0.38, 0.0),
    "wooden_tray": (0.08, 0.12, 0.0),
    "cork_coaster": (0.02, 0.03, 0.0),
    "wooden_cutting_board": (0.06, 0.10, 0.0),
}
_PLATE_BODY_TONES = (
    [238, 235, 224],
    [242, 238, 228],
    [232, 232, 225],
)
_FABRIC_TONES = (
    [118, 112, 101],
    [105, 116, 112],
    [122, 111, 116],
    [111, 116, 126],
)


def receptacle_style(kind: str) -> dict[str, Any]:
    """Opt-in everyday dressing; the production seeded style bank is unchanged.

    All styles use a receptacle's explicit ``usable_radius`` when present. Rectangles
    contain that same usable disc, so no pool object is paired to a target size.
    """
    colors = {
        "ceramic_plate": [244, 242, 233],
        "shallow_bowl": [218, 227, 220],
        "wooden_tray": [132, 84, 46],
        "cork_coaster": [173, 127, 78],
        "fabric_placemat": [91, 119, 111],
        "wooden_cutting_board": [207, 164, 105],
    }
    style = {
        "kind": kind,
        "body_rgb": colors[kind],
        "identity_border": False,
        "friction": [1.2, 0.005, 0.0001],
        "radius_margin": 0.0065,
        "minimum_radius": 0.040,
    }
    if kind in ("ceramic_plate", "shallow_bowl"):
        style.update(
            well_height=0.006 if kind == "ceramic_plate" else 0.004,
            rim_height=0.010 if kind == "ceramic_plate" else 0.028,
            rim_width=0.005 if kind == "ceramic_plate" else 0.012,
            release_clearance=0.004,
        )
    else:
        style.update(
            thickness={
                "wooden_tray": 0.004,
                "cork_coaster": 0.005,
                "fabric_placemat": 0.003,
                "wooden_cutting_board": 0.012,
            }[kind],
            border_width=0.004,
            shape="disc" if kind == "cork_coaster" else "rectangle",
        )
        if kind == "wooden_tray":
            style.update(wall_height=0.012, wall_width=0.006)
    return validate_receptacle_geometry_style(style)


def seeded_receptacle_geometry_style(rng: np.random.Generator) -> dict[str, Any]:
    """Draw one serialized style shared by every receptacle in a scene."""

    if int(rng.integers(0, 2)) == 0:
        rim_height = float(rng.choice([0.008, 0.009, 0.010, 0.011, 0.012]))
        return {
            "kind": "ceramic_plate",
            "body_rgb": list(
                _PLATE_BODY_TONES[int(rng.integers(0, len(_PLATE_BODY_TONES)))]
            ),
            "well_height": rim_height - 0.002,
            "rim_height": rim_height,
            "rim_width": 0.005,
            "radius_margin": 0.010,
            "minimum_radius": 0.045,
            "release_clearance": 0.004,
            "friction": [0.9, 0.005, 0.0001],
        }
    return {
        "kind": "fabric_placemat",
        "body_rgb": list(_FABRIC_TONES[int(rng.integers(0, len(_FABRIC_TONES)))]),
        "shape": ("disc", "rounded_square")[int(rng.integers(0, 2))],
        "thickness": 0.003,
        "border_width": 0.004,
        "radius_margin": 0.008,
        "minimum_radius": 0.040,
        "friction": [2.0, 0.01, 0.0001],
    }


def validate_receptacle_geometry_style(style: Any) -> dict[str, Any]:
    if not isinstance(style, dict):
        raise TypeError("table.receptacle_geometry_style must be a dictionary")
    kind = style.get("kind")
    if kind not in RECEPTACLE_STYLE_KINDS:
        raise ValueError(
            f"receptacle geometry kind must be one of {RECEPTACLE_STYLE_KINDS}"
        )
    rgb = style.get("body_rgb")
    if (
        not isinstance(rgb, list)
        or len(rgb) != 3
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 0.0 <= float(value) <= 255.0
            for value in rgb
        )
    ):
        raise ValueError(
            "receptacle style body_rgb must contain three channels in [0,255]"
        )
    friction = style.get("friction")
    if (
        not isinstance(friction, list)
        or len(friction) != 3
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) > 0.0
            for value in friction
        )
    ):
        raise ValueError("receptacle style friction must contain three positive values")
    if kind in ("ceramic_plate", "shallow_bowl"):
        numeric = (
            "well_height",
            "rim_height",
            "rim_width",
            "radius_margin",
            "minimum_radius",
            "release_clearance",
        )
        if any(
            not isinstance(style.get(key), (int, float))
            or isinstance(style.get(key), bool)
            or not math.isfinite(float(style[key]))
            or float(style[key]) <= 0.0
            for key in numeric
        ):
            raise ValueError("ceramic plate dimensions must be finite and positive")
        if kind == "ceramic_plate" and not 0.008 <= float(style["rim_height"]) <= 0.012:
            raise ValueError("ceramic plate rim_height must lie in [0.008,0.012]")
        if float(style["well_height"]) >= float(style["rim_height"]):
            raise ValueError("ceramic plate well must remain below the rim")
    else:
        if style.get("shape") not in ("disc", "rounded_square", "rectangle"):
            raise ValueError(
                "receptacle shape must be disc, rounded_square or rectangle"
            )
        numeric = ("thickness", "border_width", "radius_margin", "minimum_radius")
        if any(
            not isinstance(style.get(key), (int, float))
            or isinstance(style.get(key), bool)
            or not math.isfinite(float(style[key]))
            or float(style[key]) <= 0.0
            for key in numeric
        ):
            raise ValueError("placemat dimensions must be finite and positive")
        if (
            kind == "fabric_placemat"
            and not 0.0025 <= float(style["thickness"]) <= 0.0035
        ):
            raise ValueError("placemat thickness must stay approximately 3 mm")
        if kind == "wooden_tray":
            for key in ("wall_height", "wall_width"):
                value = style.get(key)
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"tray {key} must be finite and positive")
            if style["wall_height"] <= style["thickness"]:
                raise ValueError("tray walls must rise above its base")
    return style


def receptacle_material_finish(kind: str) -> tuple[float, float, float]:
    """Return specular, shininess, and reflectance for a rendered receptacle."""

    try:
        return _RECEPTACLE_MATERIAL_FINISH[str(kind)]
    except KeyError as exc:
        raise ValueError(f"unknown receptacle material kind {kind!r}") from exc


def receptacle_rest_height(style: dict[str, Any]) -> float:
    clean = validate_receptacle_geometry_style(style)
    return float(
        clean["well_height"]
        if clean["kind"] in ("ceramic_plate", "shallow_bowl")
        else clean["thickness"]
    )


def receptacle_release_height(style: dict[str, Any]) -> float:
    """Conservative approach height before an object is physically released."""

    clean = validate_receptacle_geometry_style(style)
    return float(
        clean["rim_height"] + clean["release_clearance"]
        if clean["kind"] in ("ceramic_plate", "shallow_bowl")
        else clean.get("wall_height", clean["thickness"])
    )


def receptacle_outer_radius(receptacle: dict[str, Any], style: dict[str, Any]) -> float:
    clean = validate_receptacle_geometry_style(style)
    if "usable_radius" in receptacle:
        radius = float(receptacle["usable_radius"])
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("receptacle usable_radius must be finite and positive")
        if clean["kind"] in ("ceramic_plate", "shallow_bowl"):
            return radius + float(clean["rim_width"]) + 0.0015
        if clean["kind"] == "cork_coaster":
            return radius
        wall = float(clean.get("wall_width", 0.0))
        handle = 0.020 if clean["kind"] == "wooden_cutting_board" else 0.0
        return math.hypot(radius + wall + handle, radius + wall)
    raw = receptacle.get("footprint_radius", receptacle.get("visual_radius", 0.032))
    if (
        not isinstance(raw, (int, float))
        or isinstance(raw, bool)
        or not math.isfinite(float(raw))
        or float(raw) <= 0.0
    ):
        raise ValueError("receptacle footprint_radius must be finite and positive")
    radius = max(
        float(raw) + float(clean["radius_margin"]),
        float(clean["minimum_radius"]),
    )
    if clean.get("shape") == "rectangle":
        wall = float(clean.get("wall_width", 0.0))
        handle = 0.020 if clean["kind"] == "wooden_cutting_board" else 0.0
        return math.hypot(radius + wall + handle, radius + wall)
    return radius


def receptacle_material_colors(
    receptacle: dict[str, Any], style: dict[str, Any]
) -> dict[str, list[float]]:
    clean = validate_receptacle_geometry_style(style)
    rgb = receptacle.get("rgb")
    if (
        not isinstance(rgb, list)
        or len(rgb) != 3
        or not all(0.0 <= float(value) <= 255.0 for value in rgb)
    ):
        raise ValueError("rendered receptacles require three-channel rgb in [0,255]")
    identity = np.asarray(rgb, dtype=float) / 255.0
    body = np.asarray(clean["body_rgb"], dtype=float) / 255.0
    if not clean.get("identity_border", True):
        surface = body
        border = body * (
            0.90 if clean["kind"] in ("ceramic_plate", "shallow_bowl") else 0.78
        )
    elif clean["kind"] == "ceramic_plate":
        surface = 0.86 * body + 0.14 * identity
        border = 0.94 * identity + 0.06 * body
    else:
        surface = body
        border = 0.90 * identity + 0.10 * body
    return {
        "surface": [float(value) for value in np.clip(surface, 0.0, 1.0)],
        "border": [float(value) for value in np.clip(border, 0.0, 1.0)],
    }


def receptacle_identity_contrast_report(
    receptacles: list[dict[str, Any]], style: dict[str, Any]
) -> dict[str, Any]:
    """Measure border-vs-body Delta-E76 against the tabletop-pass floor."""

    from vifbench.envs.backdrop import TABLETOP_CONTRAST_FLOOR_RATIO, _srgb_to_lab

    white_lab = _srgb_to_lab(np.asarray([240, 240, 240], dtype=float))
    rows: dict[str, dict[str, float | bool]] = {}
    for receptacle in receptacles:
        colors = receptacle_material_colors(receptacle, style)
        identity = np.asarray(receptacle["rgb"], dtype=float)
        border = np.asarray(colors["border"], dtype=float) * 255.0
        surface = np.asarray(colors["surface"], dtype=float) * 255.0
        identity_lab = _srgb_to_lab(identity)
        border_lab = _srgb_to_lab(border)
        surface_lab = _srgb_to_lab(surface)
        observed = float(np.linalg.norm(border_lab - surface_lab))
        reference = float(np.linalg.norm(identity_lab - white_lab))
        floor = TABLETOP_CONTRAST_FLOOR_RATIO * reference
        rows[str(receptacle.get("color_name", receptacle["id"]))] = {
            "border_body_delta_e76": observed,
            "legacy_white_delta_e76": reference,
            "required_delta_e76": floor,
            "ratio_to_legacy_white": observed / max(reference, 1e-12),
            "passes": observed >= floor,
        }
    return {
        "minimum_ratio_to_legacy_white": min(
            float(row["ratio_to_legacy_white"]) for row in rows.values()
        ),
        "passes": all(bool(row["passes"]) for row in rows.values()),
        "colors": rows,
    }


def _primitive(
    name: str,
    geom_type: str,
    *,
    role: str,
    collision: bool,
    visible: bool = True,
    size: list[float] | None = None,
    pos: list[float] | None = None,
    fromto: list[float] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "type": geom_type,
        "role": role,
        "collision": collision,
        "visible": visible,
    }
    if size is not None:
        result["size"] = size
    if pos is not None:
        result["pos"] = pos
    if fromto is not None:
        result["fromto"] = fromto
    return result


def _flat_circle_support(name,role,radius,height):
    """Finite circular support with analytic capsule/box centre contacts."""
    prefix,index=name.rsplit('_',1)
    step=min(.0002,height/4)
    half=radius/math.sqrt(2)-min(.0005,radius*.05)
    return [
        _primitive(name,'cylinder',role=role,collision=False,
                   size=[radius,height/2],pos=[0.,0.,height/2]),
        _primitive(prefix+'_support_'+index,'cylinder',role=role,collision=True,visible=False,
                   size=[radius,(height-step)/2],pos=[0.,0.,(height-step)/2]),
        _primitive(prefix+'_planar_'+index,'box',role=role,collision=True,visible=False,
                   size=[half,half,height/2],pos=[0.,0.,height/2]),
    ]


def receptacle_geometry_primitives(
    receptacle: dict[str, Any], style: dict[str, Any], receptacle_index: int
) -> list[dict[str, Any]]:
    """Return local-z primitives; callers translate XY and tabletop z."""

    clean = validate_receptacle_geometry_style(style)
    outer = receptacle_outer_radius(receptacle, clean)
    if clean["kind"] in ("ceramic_plate", "shallow_bowl"):
        well_height = float(clean["well_height"])
        rim_height = float(clean["rim_height"])
        rim_width = float(clean["rim_width"])
        well_radius = outer - rim_width - 0.0015
        if well_radius <= 0.010:
            raise ValueError("ceramic plate footprint is too small for its rim")
        values = [
            _primitive(
                f"receptacle_plate_base_{receptacle_index}",
                "cylinder",
                role="surface",
                collision=True,
                size=[outer, 0.00125],
                pos=[0.0, 0.0, 0.00125],
            ),
            _primitive(
                f"receptacle_plate_glaze_{receptacle_index}",
                "cylinder",
                role="surface",
                collision=False,
                size=[outer - 0.0012, 0.00035],
                pos=[0.0, 0.0, 0.00255],
            ),
            # A capsule on a cylinder uses perturbed MULTICCD contacts in
            # MuJoCo 3.3.2. Their copied distances can kick a resting tool.
            # Keep the finite circular support, 0.2 mm below a planar centre;
            # capsule/box uses independently computed analytic contacts.
            *_flat_circle_support(f'receptacle_plate_well_{receptacle_index}',
                                  'surface',well_radius,well_height),
        ]
        segments = 32
        center_radius = outer - 0.5 * rim_width
        tube_radius = 0.5 * rim_width
        z = rim_height - tube_radius
        for segment in range(segments):
            left = 2.0 * math.pi * segment / segments
            right = 2.0 * math.pi * (segment + 1) / segments
            values.append(
                _primitive(
                    f"receptacle_plate_rim_{receptacle_index}_{segment}",
                    "capsule",
                    role="border",
                    collision=True,
                    visible=False,
                    size=[tube_radius],
                    fromto=[
                        center_radius * math.cos(left),
                        center_radius * math.sin(left),
                        z,
                        center_radius * math.cos(right),
                        center_radius * math.sin(right),
                        z,
                    ],
                )
            )
        for segment in range(64):
            left = 2.0 * math.pi * segment / 64
            right = 2.0 * math.pi * (segment + 1) / 64
            values.append(
                _primitive(
                    f"receptacle_plate_rim_visual_{receptacle_index}_{segment}",
                    "capsule",
                    role="border",
                    collision=False,
                    size=[tube_radius],
                    fromto=[
                        center_radius * math.cos(left),
                        center_radius * math.sin(left),
                        z,
                        center_radius * math.cos(right),
                        center_radius * math.sin(right),
                        z,
                    ],
                )
            )
        # A dense radial capsule fan forms the shallow lathed shoulder from
        # the supported well to the raised rim. Unlike a concave mesh, this
        # remains an explicit collision decomposition instead of being convex-hulled
        # into a well-closing disc by MuJoCo.
        slope_segments = 64
        slope_radius = 0.0022
        for segment in range(slope_segments):
            angle = 2.0 * math.pi * (segment + 0.5) / slope_segments
            cosine = math.cos(angle)
            sine = math.sin(angle)
            values.append(
                _primitive(
                    f"receptacle_plate_slope_{receptacle_index}_{segment}",
                    "capsule",
                    role="surface",
                    collision=True,
                    visible=False,
                    size=[slope_radius],
                    fromto=[
                        (well_radius - slope_radius) * cosine,
                        (well_radius - slope_radius) * sine,
                        well_height,
                        center_radius * cosine,
                        center_radius * sine,
                        z,
                    ],
                )
            )
        return values

    if (
        "usable_radius" in receptacle
        or clean["kind"] in ("wooden_tray", "cork_coaster", "wooden_cutting_board")
        or clean.get("shape") == "rectangle"
    ):
        return _receptacle_flat_primitives(receptacle, clean, receptacle_index)

    thickness = float(clean["thickness"])
    border = float(clean["border_width"])
    half_height = thickness / 2.0
    if clean["shape"] == "disc":
        return [
            *_flat_circle_support(f'receptacle_mat_base_{receptacle_index}',
                                  'border',outer,thickness),
            _primitive(
                f"receptacle_mat_border_{receptacle_index}",
                "cylinder",
                role="surface",
                collision=False,
                size=[outer - border, 0.00015],
                pos=[0.0, 0.0, thickness + 0.00015],
            ),
        ]

    # ``outer`` is the true circumradius used by layout admission and camera
    # framing, not the half-width. Keep every rounded-square corner inside it.
    extent = outer / math.sqrt(2.0)
    corner = max(0.004, 0.22 * extent)
    straight = extent - corner
    values = [
        _primitive(
            f"receptacle_mat_base_{receptacle_index}_x",
            "box",
            role="border",
            collision=True,
            size=[extent, straight, half_height],
            pos=[0.0, 0.0, half_height],
        ),
        _primitive(
            f"receptacle_mat_base_{receptacle_index}_y",
            "box",
            role="border",
            collision=True,
            size=[straight, extent, half_height],
            pos=[0.0, 0.0, half_height],
        ),
    ]
    for corner_index, (x_sign, y_sign) in enumerate(
        ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    ):
        values.append(
            _primitive(
                f"receptacle_mat_base_{receptacle_index}_corner_{corner_index}",
                "cylinder",
                role="border",
                collision=True,
                size=[corner, half_height],
                pos=[x_sign * straight, y_sign * straight, half_height],
            )
        )
    inner_extent = max(extent - border, 0.006)
    inner_corner = min(corner, 0.22 * inner_extent)
    inscribed_half = inner_extent - inner_corner * (1.0 - 1.0 / math.sqrt(2.0))
    values.append(
        _primitive(
            f"receptacle_mat_border_{receptacle_index}",
            "box",
            role="surface",
            collision=False,
            size=[inscribed_half, inscribed_half, 0.00015],
            pos=[0.0, 0.0, thickness + 0.00015],
        )
    )
    return values


def _receptacle_flat_primitives(receptacle, style, index):
    radius = (
        float(receptacle["usable_radius"])
        if "usable_radius" in receptacle
        else max(
            float(
                receptacle.get(
                    "footprint_radius", receptacle.get("visual_radius", 0.032)
                )
            )
            + float(style["radius_margin"]),
            float(style["minimum_radius"]),
        )
    )
    thickness = float(style["thickness"])
    kind = style["kind"]
    disc = kind == "cork_coaster"
    wall = float(style.get("wall_width", 0.0))
    extent = radius + wall
    values = _flat_circle_support(f'receptacle_{kind}_base_{index}','surface',radius,thickness) if disc else [
        _primitive(
            f"receptacle_{kind}_base_{index}",
            "box",
            role="surface",
            collision=True,
            size=[extent, extent, thickness / 2],
            pos=[0, 0, thickness / 2],
        )
    ]
    if kind == "wooden_tray":
        height = float(style["wall_height"])
        for axis in (0, 1):
            for sign in (-1, 1):
                pos = [0, 0, height / 2]
                pos[axis] = sign * (radius + wall / 2)
                size = [extent, extent, height / 2]
                size[axis] = wall / 2
                values.append(
                    _primitive(
                        f"receptacle_tray_wall_{index}_{axis}_{sign}",
                        "box",
                        role="border",
                        collision=True,
                        size=size,
                        pos=pos,
                    )
                )
    if kind == "wooden_cutting_board":
        # A short tab is outside the common usable disc, visible at policy size.
        values.append(
            _primitive(
                f"receptacle_board_handle_{index}",
                "box",
                role="surface",
                collision=True,
                size=[0.012, 0.025, thickness / 2],
                pos=[-radius - 0.008, 0, thickness / 2],
            )
        )
    if kind == "fabric_placemat":
        # Sewn hem: tone-on-tone, never an identity-coloured border.
        for axis in (0, 1):
            for sign in (-1, 1):
                pos = [0, 0, thickness + 0.0002]
                pos[axis] = sign * (radius - 0.002)
                size = [radius, radius, 0.0002]
                size[axis] = 0.001
                values.append(
                    _primitive(
                        f"receptacle_mat_hem_{index}_{axis}_{sign}",
                        "box",
                        role="border",
                        collision=False,
                        size=size,
                        pos=pos,
                    )
                )
    return values


def write_receptacle_texture(kind: str, path) -> bool:
    """Deterministic material cues for the opt-in everyday receptacles."""
    if kind not in (
        "wooden_tray",
        "wooden_cutting_board",
        "cork_coaster",
        "fabric_placemat",
    ):
        return False
    from PIL import Image

    rng = np.random.default_rng(741)
    y, x = np.mgrid[:512, :512]
    if kind.startswith("wooden"):
        warp = 5 * np.sin(x / 71) + 2 * np.sin(x / 29)
        grain = np.sin((y + warp) * 0.8 + np.sin(x / 99))
        tone = 0.90 + 0.06 * grain + rng.normal(0, 0.015, x.shape)
        tone -= 0.07 * (y % 128 < 2)
    elif kind == "cork_coaster":
        coarse = rng.uniform(0.65, 1.0, (128, 128)).repeat(4, 0).repeat(4, 1)
        tone = coarse + rng.normal(0, 0.045, x.shape)
    else:
        tone = 0.82 + 0.09 * np.sin(x * math.pi / 3) + 0.09 * np.sin(y * math.pi / 3)
        tone += 0.025 * np.sin(x / 9) * np.sin(y / 9)
    rgb = np.repeat(np.clip(tone[..., None] * 255, 0, 255).astype(np.uint8), 3, axis=2)
    Image.fromarray(rgb).save(path)
    return True


def receptacle_plate_shoulder_mesh(
    receptacle: dict[str, Any], style: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return a smooth contactless annular surface over the collision fan."""

    clean = validate_receptacle_geometry_style(style)
    if clean["kind"] not in ("ceramic_plate", "shallow_bowl"):
        raise ValueError("plate shoulder mesh requires a plate or bowl style")
    outer = receptacle_outer_radius(receptacle, clean)
    well_radius = outer - float(clean["rim_width"]) - 0.0015
    rim_radius = outer - 0.5 * float(clean["rim_width"])
    heights = (
        float(clean["well_height"]) + 0.0001,
        float(clean["rim_height"]) - 0.0008,
    )
    segments = 128
    vertices = np.asarray(
        [
            [radius * math.cos(angle), radius * math.sin(angle), height]
            for radius, height in zip((well_radius, rim_radius), heights)
            for angle in (2.0 * math.pi * index / segments for index in range(segments))
        ],
        dtype=float,
    )
    faces: list[list[int]] = []
    for index in range(segments):
        following = (index + 1) % segments
        inner_left = index
        inner_right = following
        outer_left = segments + index
        outer_right = segments + following
        faces.extend(
            [
                [inner_left, outer_left, outer_right],
                [inner_left, outer_right, inner_right],
            ]
        )
    return vertices, np.asarray(faces, dtype=int)


__all__ = [
    "RECEPTACLE_STYLE_KINDS",
    "receptacle_style",
    "seeded_receptacle_geometry_style",
    "receptacle_geometry_primitives",
    "receptacle_identity_contrast_report",
    "receptacle_material_colors",
    "receptacle_outer_radius",
    "receptacle_plate_shoulder_mesh",
    "receptacle_release_height",
    "receptacle_rest_height",
    "validate_receptacle_geometry_style",
    "write_receptacle_texture",
]

# Maximum table-relative body-origin height for completed organize placements.
MAX_ORGANIZE_REST_HEIGHT_M = 0.030

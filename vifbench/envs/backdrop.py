"""Seeded household room dressing shared by every Scene MJCF execution backend.

Backdrop identity is deliberately outside :class:`vifbench.core.scene.Scene`.
Only ``(scene.seed, BACKDROP_STYLE_REVISION)`` is sampled; the table-height
offset, XML prefix, and texture path are renderer adapters rather than style
inputs.  Every emitted geom is visual-only (collision masks zero, group 1).
"""

from __future__ import annotations

import copy
import hashlib
import html
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from assetgen.atomic import atomic_write_if_missing


# Bump whenever sampling, geometry, materials, or procedural texture recipes
# change after release; cached filenames and provenance both carry this value.
BACKDROP_STYLE_REVISION = 4
FLOOR_BELOW_TABLETOP = 0.8
ROOM_HALF_EXTENT = 1.35
ROOM_WALL_HEIGHT = 2.30
_WALL_THICKNESS = 0.025
_FLOOR_THICKNESS = 0.015
# Small enough to concentrate directional shadows around the tabletop, but
# large enough that the room shell's shadows do not end in a visible clipped
# boundary in the wide west-wall audit camera.  The compiler's automatic room
# extent is 6.247 m; 1.75 m retains 3.57x finer world-space shadow sampling.
_ROOM_SAFE_SHADOW_EXTENT = ROOM_HALF_EXTENT + 0.40

_WALL_PALETTES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("warm_linen", (0.81, 0.76, 0.68)),
    ("soft_sage", (0.70, 0.74, 0.66)),
    ("warm_greige", (0.77, 0.73, 0.67)),
    ("clay_white", (0.83, 0.79, 0.73)),
    ("muted_rose", (0.78, 0.70, 0.67)),
)
_FLOOR_VARIANTS: dict[str, tuple[tuple[str, tuple[int, int, int]], ...]] = {
    "wood": (
        ("honey_oak", (181, 145, 105)),
        ("smoked_oak", (128, 103, 80)),
        ("pale_ash", (194, 177, 145)),
    ),
    "tile": (
        ("warm_stone", (166, 153, 137)),
        ("blue_slate", (119, 132, 137)),
    ),
}
# Repetition is the intentional sampling weight: 7/10 household wood, 2/10
# warm cream laminate, and 1/10 light-grey laminate.  The wood tints are fed
# through the same oak-grain generator as the floor (without board seams).
_TABLE_FINISHES: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("light_oak", "wood", (235, 210, 170)),
    ("light_oak", "wood", (235, 210, 170)),
    ("light_oak", "wood", (235, 210, 170)),
    ("walnut", "wood", (162, 126, 98)),
    ("walnut", "wood", (162, 126, 98)),
    ("warm_birch", "wood", (225, 200, 160)),
    ("warm_birch", "wood", (225, 200, 160)),
    ("warm_cream_laminate", "cream_laminate", (194, 188, 174)),
    ("warm_cream_laminate", "cream_laminate", (194, 188, 174)),
    ("light_grey_laminate", "grey_laminate", (181, 181, 178)),
)

# The six token-arrange slot-ring identities are the complete ring palette.
# Contrast is measured in CIE Lab (Delta-E 76), which catches hue separation
# that a luminance-only metric would incorrectly reject for cyan/leaf rings.
TABLETOP_RING_COLORS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("coral", (245, 35, 35)),
    ("gold", (235, 225, 30)),
    ("leaf", (35, 230, 45)),
    ("cyan", (25, 225, 225)),
    ("blue", (40, 55, 245)),
    ("magenta", (230, 30, 225)),
)
TABLETOP_CONTRAST_FLOOR_RATIO = 0.60
_LEGACY_WHITE_TOP_RGB = (240, 240, 240)
_TABLETOP_REFERENCE_WIDTH_M = 0.48
_TABLETOP_RING_RADIUS_M = 0.032
_PROP_KINDS = (
    "sofa",
    "armchair",
    "bookshelf",
    "potted_plant",
    "floor_lamp",
    "cabinet",
    "side_table",
    "wall_art",
    "rug",
    "tv_stand",
)
_MATTE_PROP_KINDS = frozenset({"sofa", "armchair", "rug"})
_MATTE_PROP_FINISH = {
    "specular": "0.04",
    "shininess": "0.04",
    "reflectance": "0",
}
_WALLS = ("north", "south", "east")
_VISUAL_ATTRS = 'contype="0" conaffinity="0" group="1"'
_BACKDROP_LIBRARY = Path(__file__).resolve().parents[2] / "assets" / "backdrop_props"
_FALLBACK_KIND = {
    "sofa": "sideboard",
    "armchair": "sideboard",
    "bookshelf": "shelf",
    "potted_plant": "plant",
    "floor_lamp": "floor_lamp",
    "cabinet": "sideboard",
    "side_table": "sideboard",
    "wall_art": "picture_frame",
    "rug": "rug",
    "tv_stand": "sideboard",
}


@dataclass(frozen=True)
class BackdropGeomBounds:
    """World-space conservative AABB for one emitted backdrop geom."""

    name: str
    component: str
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]


@dataclass(frozen=True)
class BackdropEmission:
    """MJCF fragments plus provenance and exact geometry bounds."""

    descriptor: dict[str, Any]
    assets_xml: str
    worldbody_xml: str
    geom_bounds: tuple[BackdropGeomBounds, ...]


@dataclass(frozen=True)
class _LibraryAsset:
    category: str
    asset_id: str
    directory: Path
    mjcf: Path
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]


def _library_assets(category: str) -> tuple[_LibraryAsset, ...]:
    assets: list[_LibraryAsset] = []
    category_dir = _BACKDROP_LIBRARY / category
    if not category_dir.is_dir():
        return ()
    for metadata_path in sorted(category_dir.glob("*/asset.json")):
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        asset_id = str(record["asset_id"])
        bbox = record["bbox_m"]
        mjcf = metadata_path.parent / str(record.get("mjcf", "model.xml"))
        if record.get("category") != category or not mjcf.is_file():
            continue
        assets.append(
            _LibraryAsset(
                category=category,
                asset_id=asset_id,
                directory=metadata_path.parent,
                mjcf=mjcf,
                bbox_min=tuple(float(value) for value in bbox["min"]),
                bbox_max=tuple(float(value) for value in bbox["max"]),
            )
        )
    return tuple(assets)


@dataclass(frozen=True)
class _Geom:
    name: str
    component: str
    kind: str
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    material: str | None = None
    rgba: tuple[float, float, float, float] | None = None

    def xml(self) -> str:
        attrs = [
            f'name="{html.escape(self.name, quote=True)}"',
            f'type="{self.kind}"',
            f'size="{_numbers(self.size)}"',
            f'pos="{_numbers(self.pos)}"',
        ]
        if self.material is not None:
            attrs.append(f'material="{html.escape(self.material, quote=True)}"')
        if self.rgba is not None:
            attrs.append(f'rgba="{_numbers(self.rgba)}"')
        return f"<geom {' '.join(attrs)} {_VISUAL_ATTRS}/>"

    def bounds(self) -> BackdropGeomBounds:
        if self.kind == "box":
            half = np.asarray(self.size, dtype=float)
        elif self.kind == "sphere":
            half = np.repeat(float(self.size[0]), 3)
        elif self.kind == "ellipsoid":
            half = np.asarray(self.size, dtype=float)
        elif self.kind == "cylinder":
            half = np.asarray([self.size[0], self.size[0], self.size[1]])
        else:  # pragma: no cover - all library primitives are covered above
            raise ValueError(f"unsupported backdrop geom kind {self.kind!r}")
        center = np.asarray(self.pos, dtype=float)
        return BackdropGeomBounds(
            name=self.name,
            component=self.component,
            lower=tuple(float(value) for value in center - half),
            upper=tuple(float(value) for value in center + half),
        )


def _numbers(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _rng(seed: int, revision: int, salt: str) -> np.random.Generator:
    payload = f"vifbench-backdrop:{revision}:{int(seed)}:{salt}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=16).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))


def _color(values: tuple[float, float, float], scale: float = 1.0) -> list[float]:
    return [round(float(np.clip(value * scale, 0.0, 1.0)), 6) for value in values]


def backdrop_descriptor(
    scene_seed: int,
    *,
    style_revision: int = BACKDROP_STYLE_REVISION,
) -> dict[str, Any]:
    """Return the canonical visual provenance for a scene seed.

    No Scene fields, camera values, process state, or file paths participate.
    """

    if not isinstance(scene_seed, int) or isinstance(scene_seed, bool):
        raise TypeError("scene_seed must be an integer")
    if not isinstance(style_revision, int) or isinstance(style_revision, bool):
        raise TypeError("style_revision must be an integer")
    rng = _rng(scene_seed, style_revision, "descriptor")
    wall_name, wall_rgb = _WALL_PALETTES[int(rng.integers(len(_WALL_PALETTES)))]
    wall_surface = str(rng.choice(["plaster", "plaster", "faint_stripe"]))
    floor_kind = str(rng.choice(["wood", "wood", "wood", "tile"]))
    floor_options = _FLOOR_VARIANTS[floor_kind]
    floor_name, floor_rgb = floor_options[int(rng.integers(len(floor_options)))]
    trim_kind = str(rng.choice(["baseboard", "baseboard", "wainscot"]))
    table_name, table_kind, table_rgb = _TABLE_FINISHES[
        int(rng.integers(len(_TABLE_FINISHES)))
    ]
    leg_profile = str(rng.choice(["square", "round"]))
    window_wall = str(rng.choice(_WALLS))
    window_offset = float(rng.choice([-0.20, 0.0, 0.20]))
    sky_index = int(rng.integers(3))
    skies = (
        ([0.48, 0.70, 0.91], [0.89, 0.94, 0.98]),
        ([0.59, 0.72, 0.84], [0.94, 0.86, 0.72]),
        ([0.42, 0.63, 0.82], [0.82, 0.91, 0.96]),
    )

    prop_count = int(rng.integers(2, 5))
    selected = [
        str(value)
        for value in rng.choice(_PROP_KINDS, prop_count, replace=False)
    ]
    available_wall_slots = [
        (wall, offset)
        for wall in _WALLS
        for offset in (-0.40, 0.40)
        if not (wall == window_wall and abs(offset - window_offset) < 0.32)
    ]
    # The dominant family view is from the north-west; front-facing fixtures use
    # a south camera. Seed order within these safe bands, while reserving one
    # readable furniture slot for each standard camera family when available.
    main_candidates = [
        slot
        for slot in (("south", 0.40), ("east", -0.40))
        if slot in available_wall_slots
    ]
    front_candidates = [
        slot
        for slot in (("north", -0.40), ("north", 0.40))
        if slot in available_wall_slots
    ]
    wall_slots: list[tuple[str, float]] = []
    if main_candidates:
        wall_slots.append(main_candidates[int(rng.integers(len(main_candidates)))])
    if front_candidates:
        wall_slots.append(front_candidates[int(rng.integers(len(front_candidates)))])
    remaining = [slot for slot in available_wall_slots if slot not in wall_slots]
    wall_slots.extend(
        remaining[int(index)] for index in rng.permutation(len(remaining))
    )
    props: list[dict[str, Any]] = []
    wall_index = 0
    for index, kind in enumerate(selected):
        library = _library_assets(kind)
        asset = library[int(rng.integers(len(library)))] if library else None
        sampled_scale = float(rng.uniform(0.92, 1.08))
        if asset is not None:
            dimensions = np.asarray(asset.bbox_max) - np.asarray(asset.bbox_min)
            if kind == "rug":
                sampled_scale = min(sampled_scale, 0.76 / min(dimensions[:2]))
            elif kind not in {"wall_art"}:
                sampled_scale = min(sampled_scale, 0.68 / dimensions[1])
        prop: dict[str, Any] = {
            "kind": kind,
            "scale": round(sampled_scale, 6),
            "color_index": int(rng.integers(4)),
            "asset_id": asset.asset_id if asset is not None else None,
        }
        wall, offset = wall_slots[wall_index]
        wall_index += 1
        prop["wall"] = wall
        prop["offset"] = float(offset if kind != "rug" else 0.0)
        prop["library_index"] = index
        props.append(prop)

    return {
        "style_revision": style_revision,
        "scene_seed": scene_seed,
        "wall": {
            "palette": wall_name,
            "rgb": _color(wall_rgb),
            "surface": wall_surface,
        },
        "floor": {
            "kind": floor_kind,
            "variant": floor_name,
            "rgb_255": list(floor_rgb),
            **(
                {"plank_width_m": 0.145}
                if floor_kind == "wood"
                else {"tile_size_m": 0.242}
            ),
        },
        "trim": trim_kind,
        "table": {
            "leg_profile": leg_profile,
            "body_finish": table_name,
            "body_kind": table_kind,
            "body_rgb_255": list(table_rgb),
            "top_finish": table_name,
            "top_kind": table_kind,
            "top_rgb_255": list(table_rgb),
            "top_recipe": "seeded_household_surface_v4",
            "contrast_metric": "minimum_mean_local_ring_delta_e76",
            "contrast_floor_ratio": TABLETOP_CONTRAST_FLOOR_RATIO,
        },
        "window": {
            "wall": window_wall,
            "offset": window_offset,
            "sky_rgb1": skies[sky_index][0],
            "sky_rgb2": skies[sky_index][1],
        },
        "props": props,
    }


def _wood_texture_pixels(
    *,
    seed: int,
    tint: tuple[int, int, int],
    size: int,
    boards: bool,
    style_revision: int,
    salt: str = "wood-texture",
) -> np.ndarray:
    rng = _rng(int(seed), int(style_revision), salt)
    yy, xx = np.mgrid[0:size, 0:size] / float(size)
    row_warp = np.cumsum(rng.normal(0.0, 0.015, size))
    row_warp -= float(np.mean(row_warp))
    phase = (
        9.0 * yy
        + 0.12 * np.sin(2.0 * np.pi * 1.5 * xx)
        + 0.035 * np.sin(2.0 * np.pi * 5.0 * xx)
        + row_warp[:, None]
    )
    grain = np.sin(2.0 * np.pi * phase)
    fine = rng.normal(0.0, 1.0, (size, size))
    fine = np.cumsum(fine, axis=1) / np.sqrt(np.arange(1, size + 1))
    fine /= max(float(np.std(fine)), 1e-9)
    value = 0.91 + 0.022 * grain + 0.006 * fine
    if boards:
        # Five boards per bitmap repeated four times across the 2.9 m floor
        # gives 14.5 cm planks. Staggered butt joints keep them from reading as
        # infinitely long laminate strips.
        board_phase = yy * 5.0
        seams = np.minimum(np.mod(board_phase, 1.0), 1.0 - np.mod(board_phase, 1.0))
        value -= 0.055 * np.exp(-((seams / 0.018) ** 2))
        board_index = np.floor(board_phase)
        butt_phase = xx * 2.0 + 0.5 * np.mod(board_index, 2.0)
        butt = np.minimum(np.mod(butt_phase, 1.0), 1.0 - np.mod(butt_phase, 1.0))
        value -= 0.035 * np.exp(-((butt / 0.012) ** 2))
    color = np.asarray(tint, dtype=float)[None, None, :]
    return np.clip(value[:, :, None] * color, 0, 255).astype(np.uint8)


def write_wood_texture(
    path: str | Path,
    *,
    seed: int,
    tint: tuple[int, int, int] = (181, 145, 105),
    size: int = 512,
    boards: bool = False,
    style_revision: int = BACKDROP_STYLE_REVISION,
) -> None:
    """Publish deterministic low-contrast wood grain (table or room floor)."""

    pixels = _wood_texture_pixels(
        seed=seed,
        tint=tint,
        size=size,
        boards=boards,
        style_revision=style_revision,
    )
    image = Image.fromarray(pixels, mode="RGB")
    atomic_write_if_missing(path, image.save)


def _write_floor_texture(path: Path, descriptor: dict[str, Any], size: int = 384) -> None:
    kind = str(descriptor["floor"]["kind"])
    tint = tuple(int(value) for value in descriptor["floor"]["rgb_255"])
    if kind == "wood":
        write_wood_texture(
            path,
            seed=int(descriptor["scene_seed"]),
            tint=tint,
            size=size,
            boards=True,
            style_revision=int(descriptor["style_revision"]),
        )
        return
    rng = _rng(
        int(descriptor["scene_seed"]),
        int(descriptor["style_revision"]),
        f"{kind}-texture",
    )
    base = np.asarray(tint, dtype=float)[None, None, :]
    if kind == "tile":
        noise = rng.normal(0.0, 5.0, (size, size, 1))
        pixels = np.broadcast_to(base, (size, size, 3)).copy() + noise
        yy, xx = np.mgrid[0:size, 0:size]
        grout = (np.mod(xx, size // 4) < 5) | (np.mod(yy, size // 4) < 5)
        pixels[grout] = 0.72 * pixels[grout] + 0.28 * 205.0
    else:  # pragma: no cover - descriptors only admit the variants above
        raise ValueError(f"unknown floor kind {kind!r}")
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
    atomic_write_if_missing(path, image.save)


def _write_wall_texture(path: Path, descriptor: dict[str, Any], size: int = 384) -> None:
    """Publish a subtle seeded plaster or wallpaper relief map."""

    rng = _rng(
        int(descriptor["scene_seed"]),
        int(descriptor["style_revision"]),
        "wall-texture",
    )
    surface = str(descriptor["wall"]["surface"])
    fine = rng.normal(0.0, 1.0, (size, size))
    coarse = sum(
        np.roll(np.roll(fine, dy, axis=0), dx, axis=1)
        for dy in (-3, 0, 3)
        for dx in (-3, 0, 3)
    ) / 9.0
    value = 247.0 + 1.6 * coarse + 0.45 * fine
    if surface == "faint_stripe":
        stripe_width = int(rng.choice([42, 48, 56]))
        phase = int(rng.integers(stripe_width))
        columns = np.arange(size)[None, :]
        stripe = np.cos(2.0 * np.pi * (columns + phase) / stripe_width)
        value += 1.7 * stripe
    elif surface != "plaster":  # pragma: no cover - descriptor library is closed
        raise ValueError(f"unknown wall surface {surface!r}")
    pixels = np.repeat(np.clip(value, 0, 255)[:, :, None], 3, axis=2).astype(
        np.uint8
    )
    image = Image.fromarray(pixels, mode="RGB")
    atomic_write_if_missing(path, image.save)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8-like sRGB values to CIE Lab under D65."""

    values = np.asarray(rgb, dtype=float) / 255.0
    linear = np.where(
        values <= 0.04045,
        values / 12.92,
        ((values + 0.055) / 1.055) ** 2.4,
    )
    xyz = linear @ np.asarray(
        [
            [0.4124564, 0.2126729, 0.0193339],
            [0.3575761, 0.7151522, 0.1191920],
            [0.1804375, 0.0721750, 0.9503041],
        ]
    )
    xyz /= np.asarray([0.95047, 1.0, 1.08883])
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f_xyz = np.where(
        xyz > epsilon,
        np.cbrt(xyz),
        (kappa * xyz + 16.0) / 116.0,
    )
    return np.stack(
        (
            116.0 * f_xyz[..., 1] - 16.0,
            500.0 * (f_xyz[..., 0] - f_xyz[..., 1]),
            200.0 * (f_xyz[..., 1] - f_xyz[..., 2]),
        ),
        axis=-1,
    )


def tabletop_contrast_report(
    texture: str | Path | np.ndarray,
    *,
    ring_colors: tuple[tuple[str, list[int]], ...] = TABLETOP_RING_COLORS,
) -> dict[str, Any]:
    """Measure conservative ring-vs-top contrast on a seeded texture.

    For each ring color, 24 evenly spaced points are sampled at the physical
    32 mm ring radius around each of a 5x5 grid of possible ring centers.  The
    reported value is the minimum center-local mean Delta-E 76.  Its floor is
    60% of the same measurement against the legacy near-white (240/255) top.
    """

    if isinstance(texture, (str, Path)):
        with Image.open(texture) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        pixels = np.asarray(texture, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("tabletop texture must be an HxWx3 RGB image")
    height, width = pixels.shape[:2]
    lab = _srgb_to_lab(pixels)
    radius_px = _TABLETOP_RING_RADIUS_M / _TABLETOP_REFERENCE_WIDTH_M * width
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    dx = np.rint(radius_px * np.cos(angles)).astype(int)
    dy = np.rint(radius_px * np.sin(angles)).astype(int)
    centers_x = np.rint(np.linspace(0, width - 1, 5)).astype(int)
    centers_y = np.rint(np.linspace(0, height - 1, 5)).astype(int)
    white_lab = _srgb_to_lab(np.asarray(_LEGACY_WHITE_TOP_RGB))[0:3]
    colors: dict[str, dict[str, float | bool]] = {}
    for name, rgb in ring_colors:
        ring_lab = _srgb_to_lab(np.asarray(rgb))[0:3]
        local_means = []
        for center_y in centers_y:
            for center_x in centers_x:
                samples = lab[(center_y + dy) % height, (center_x + dx) % width]
                local_means.append(
                    float(np.mean(np.linalg.norm(samples - ring_lab, axis=1)))
                )
        reference = float(np.linalg.norm(white_lab - ring_lab))
        floor = TABLETOP_CONTRAST_FLOOR_RATIO * reference
        observed = min(local_means)
        colors[name] = {
            "minimum_mean_local_delta_e76": observed,
            "legacy_white_delta_e76": reference,
            "required_delta_e76": floor,
            "ratio_to_legacy_white": observed / reference,
            "passes": observed >= floor,
        }
    luminance = (
        0.2126 * pixels[:, :, 0]
        + 0.7152 * pixels[:, :, 1]
        + 0.0722 * pixels[:, :, 2]
    )
    return {
        "mean_luminance_255": float(np.mean(luminance)),
        "minimum_ratio_to_legacy_white": min(
            float(value["ratio_to_legacy_white"]) for value in colors.values()
        ),
        "passes": all(bool(value["passes"]) for value in colors.values()),
        "colors": colors,
    }


def _apply_tabletop_contrast_guard(
    pixels: np.ndarray, *, laminate: bool
) -> np.ndarray:
    """Deterministically tone a failing finish while never changing rings."""

    base = np.asarray(pixels, dtype=float)
    # The zero-offset candidate preserves every pre-validated palette task.
    # Later candidates provide a deterministic escape hatch if a procedural
    # grain excursion ever pushes a local ring sample below the floor.
    offsets = (0, 6, -6, 12, -12, 18, -18, 24, -24, 30, -30, 42, -42)
    for offset in offsets:
        candidate = np.clip(base + offset, 0, 255).astype(np.uint8)
        report = tabletop_contrast_report(candidate)
        mean_luminance = float(report["mean_luminance_255"])
        if bool(report["passes"]) and (
            not laminate or 165.0 <= mean_luminance <= 200.0
        ):
            return candidate
    raise ValueError("tabletop finish cannot satisfy the seeded contrast guard")


def _write_table_texture(path: Path, descriptor: dict[str, Any], size: int = 384) -> None:
    """Publish the guarded seeded material shared by top, legs, and aprons."""

    table = descriptor["table"]
    tint = tuple(int(value) for value in table["top_rgb_255"])
    kind = str(table["top_kind"])
    rng = _rng(
        int(descriptor["scene_seed"]),
        int(descriptor["style_revision"]),
        f"table-{kind}-texture",
    )
    if kind == "wood":
        pixels = _wood_texture_pixels(
            seed=int(descriptor["scene_seed"]),
            tint=tint,
            size=size,
            boards=False,
            style_revision=int(descriptor["style_revision"]),
            salt="table-wood-texture",
        )
    elif kind in {"cream_laminate", "grey_laminate"}:
        yy, xx = np.mgrid[0:size, 0:size] / float(size)
        fine = rng.normal(0.0, 1.0, (size, size))
        streak = (
            1.5 * np.sin(2.0 * np.pi * (2.2 * xx + 0.10 * np.sin(yy * 7.0)))
            + 0.7 * np.sin(2.0 * np.pi * (7.0 * xx + 0.7 * yy))
            + 0.65 * fine
        )
        pixels = np.asarray(tint)[None, None, :] + streak[:, :, None]
    else:  # pragma: no cover - descriptor palette is closed
        raise ValueError(f"unknown tabletop material kind {kind!r}")
    guarded = _apply_tabletop_contrast_guard(
        np.clip(pixels, 0, 255).astype(np.uint8),
        laminate=kind != "wood",
    )
    image = Image.fromarray(guarded, mode="RGB")
    atomic_write_if_missing(path, image.save)


def _wall_center(wall: str, offset: float, inset: float) -> tuple[float, float]:
    if wall == "north":
        return offset, ROOM_HALF_EXTENT - inset
    if wall == "south":
        return offset, -ROOM_HALF_EXTENT + inset
    if wall == "east":
        return ROOM_HALF_EXTENT - inset, offset
    raise ValueError(f"unknown room wall {wall!r}")


def _wall_box_size(
    wall: str, along: float, depth: float, height: float
) -> tuple[float, float, float]:
    return (
        (along, depth, height) if wall in {"north", "south"} else (depth, along, height)
    )


def _add_box(
    geoms: list[_Geom],
    prefix: str,
    component: str,
    suffix: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    material: str,
) -> None:
    geoms.append(_Geom(f"{prefix}_{suffix}", component, "box", size, pos, material))


def _room_geoms(
    descriptor: dict[str, Any], prefix: str, tabletop_z: float
) -> list[_Geom]:
    floor_z = tabletop_z - FLOOR_BELOW_TABLETOP
    mats = {
        name: f"{prefix}_{name}_mat"
        for name in ("floor", "wall", "trim", "frame", "sky")
    }
    geoms: list[_Geom] = []
    _add_box(
        geoms,
        prefix,
        "shell",
        "room_floor",
        (1.45, 1.45, _FLOOR_THICKNESS),
        (0.0, 0.0, floor_z - _FLOOR_THICKNESS),
        mats["floor"],
    )
    wall_z = floor_z + ROOM_WALL_HEIGHT / 2.0
    wall_half_height = ROOM_WALL_HEIGHT / 2.0
    wall_specs = {
        "north": (
            (ROOM_HALF_EXTENT, _WALL_THICKNESS, wall_half_height),
            (0.0, ROOM_HALF_EXTENT, wall_z),
        ),
        "south": (
            (ROOM_HALF_EXTENT, _WALL_THICKNESS, wall_half_height),
            (0.0, -ROOM_HALF_EXTENT, wall_z),
        ),
        "east": (
            (_WALL_THICKNESS, ROOM_HALF_EXTENT, wall_half_height),
            (ROOM_HALF_EXTENT, 0.0, wall_z),
        ),
    }
    for wall, (size, pos) in wall_specs.items():
        _add_box(
            geoms,
            prefix,
            "shell",
            f"room_{wall}_wall",
            size,
            pos,
            mats["wall"],
        )

    # Every room gets an actual wall-floor junction. Wainscot is an optional
    # second layer above this baseboard rather than a replacement for it.
    trim = str(descriptor["trim"])
    for wall in _WALLS:
        x, y = _wall_center(wall, 0.0, _WALL_THICKNESS + 0.009)
        _add_box(
            geoms,
            prefix,
            "trim",
            f"baseboard_{wall}",
            _wall_box_size(wall, ROOM_HALF_EXTENT - 0.03, 0.009, 0.047),
            (x, y, floor_z + 0.047),
            mats["trim"],
        )
        if trim == "wainscot":
            wx, wy = _wall_center(wall, 0.0, _WALL_THICKNESS + 0.005)
            _add_box(
                geoms,
                prefix,
                "trim",
                f"wainscot_{wall}",
                _wall_box_size(wall, ROOM_HALF_EXTENT - 0.035, 0.004, 0.235),
                (wx, wy, floor_z + 0.315),
                mats["trim"],
            )

    window = descriptor["window"]
    window_wall = str(window["wall"])
    window_offset = float(window["offset"])
    wx, wy = _wall_center(window_wall, window_offset, _WALL_THICKNESS + 0.013)
    # Task cameras look down steeply; a domestic sill 0.45 m above the floor
    # keeps the window in the background band instead of above the crop.
    window_z = tabletop_z - 0.10
    _add_box(
        geoms,
        prefix,
        "window",
        "window_sky",
        _wall_box_size(window_wall, 0.31, 0.006, 0.235),
        (wx, wy, window_z),
        mats["sky"],
    )
    for side, along, vertical, center_z in (
        ("left", 0.018, 0.275, window_z),
        ("right", 0.018, 0.275, window_z),
        ("bottom", 0.35, 0.018, window_z - 0.255),
        ("top", 0.35, 0.018, window_z + 0.255),
        ("mullion", 0.012, 0.235, window_z),
    ):
        along_offset = 0.0
        if side == "left":
            along_offset = -0.33
        elif side == "right":
            along_offset = 0.33
        fx, fy = _wall_center(
            window_wall,
            window_offset + along_offset,
            _WALL_THICKNESS + 0.021,
        )
        _add_box(
            geoms,
            prefix,
            "window",
            f"window_frame_{side}",
            _wall_box_size(window_wall, along, 0.008, vertical),
            (fx, fy, center_z),
            mats["frame"],
        )
    sx, sy = _wall_center(
        window_wall,
        window_offset,
        _WALL_THICKNESS + 0.043,
    )
    _add_box(
        geoms,
        prefix,
        "window",
        "window_sill",
        _wall_box_size(window_wall, 0.38, 0.024, 0.018),
        (sx, sy, window_z - 0.273),
        mats["frame"],
    )
    return geoms


def _table_geoms(
    descriptor: dict[str, Any],
    prefix: str,
    tabletop_z: float,
    table_half_size: tuple[float, float, float],
) -> list[_Geom]:
    """Return a visual-only furniture body beneath the pinned tabletop geom."""

    half_x, half_y, half_z = table_half_size
    floor_z = tabletop_z - FLOOR_BELOW_TABLETOP
    underside_z = tabletop_z - 2.0 * half_z
    leg_bottom = floor_z
    leg_top = underside_z
    leg_half_height = (leg_top - leg_bottom) / 2.0
    leg_z = (leg_top + leg_bottom) / 2.0
    leg_half_width = min(0.026, 0.14 * half_x, 0.14 * half_y)
    leg_x = max(0.0, half_x - leg_half_width - 0.018)
    leg_y = max(0.0, half_y - leg_half_width - 0.018)
    material = f"{prefix}_table_mat"
    component = "table"
    profile = str(descriptor["table"]["leg_profile"])
    geoms: list[_Geom] = []
    for index, (x, y) in enumerate(
        ((leg_x, leg_y), (-leg_x, leg_y), (-leg_x, -leg_y), (leg_x, -leg_y)),
        start=1,
    ):
        if profile == "round":
            geoms.append(
                _Geom(
                    f"{prefix}_table_leg_{index}",
                    component,
                    "cylinder",
                    (leg_half_width, leg_half_height),
                    (x, y, leg_z),
                    material,
                )
            )
        elif profile == "square":
            geoms.append(
                _Geom(
                    f"{prefix}_table_leg_{index}",
                    component,
                    "box",
                    (leg_half_width, leg_half_width, leg_half_height),
                    (x, y, leg_z),
                    material,
                )
            )
        else:  # pragma: no cover - descriptor library is closed
            raise ValueError(f"unknown table leg profile {profile!r}")

    apron_half_height = 0.043
    apron_z = underside_z - apron_half_height
    apron_depth = min(0.014, leg_half_width * 0.72)
    apron_inset = 0.002
    for side, y in (
        ("north", half_y - apron_depth - apron_inset),
        ("south", -half_y + apron_depth + apron_inset),
    ):
        _add_box(
            geoms,
            prefix,
            component,
            f"table_apron_{side}",
            (max(0.02, half_x - 0.025), apron_depth, apron_half_height),
            (0.0, y, apron_z),
            material,
        )
    for side, x in (
        ("east", half_x - apron_depth - apron_inset),
        ("west", -half_x + apron_depth + apron_inset),
    ):
        _add_box(
            geoms,
            prefix,
            component,
            f"table_apron_{side}",
            (apron_depth, max(0.02, half_y - 0.025), apron_half_height),
            (x, 0.0, apron_z),
            material,
        )
    return geoms


def _prop_origin(wall: str, offset: float, depth: float) -> tuple[float, float]:
    return _wall_center(wall, offset, depth / 2.0 + 0.07)


def _prop_geoms(
    descriptor: dict[str, Any], prefix: str, tabletop_z: float
) -> list[_Geom]:
    floor_z = tabletop_z - FLOOR_BELOW_TABLETOP
    geoms: list[_Geom] = []
    wood = f"{prefix}_prop_wood_mat"
    dark = f"{prefix}_prop_dark_mat"
    leaf = f"{prefix}_prop_leaf_mat"
    for index, prop in enumerate(descriptor["props"]):
        category = str(prop["kind"])
        kind = _FALLBACK_KIND.get(category, category)
        scale = float(prop["scale"])
        accent = f"{prefix}_prop_accent_{int(prop['color_index'])}_mat"
        component = f"prop:{category}"
        stem = f"prop_{index}_{category}"
        if kind == "rug":
            wall = str(prop["wall"])
            x, y = _wall_center(wall, 0.0, 0.40)
            sx, sy = (0.38 * scale, 0.27 * scale)
            if wall == "east":
                sx, sy = sy, sx
            _add_box(
                geoms,
                prefix,
                component,
                stem,
                (sx, sy, 0.006),
                (x, y, floor_z + 0.006),
                accent,
            )
            continue

        wall = str(prop["wall"])
        offset = float(prop["offset"])
        if kind == "shelf":
            width, depth, height = 0.30 * scale, 0.16 * scale, 0.86 * scale
            x, y = _prop_origin(wall, offset, depth)
            along_axis = (
                np.asarray([1.0, 0.0])
                if wall != "east"
                else np.asarray([0.0, 1.0])
            )
            for side_index, sign in enumerate((-1.0, 1.0)):
                px, py = np.asarray([x, y]) + sign * (width - 0.025) * along_axis
                _add_box(
                    geoms,
                    prefix,
                    component,
                    f"{stem}_upright_{side_index}",
                    _wall_box_size(wall, 0.025, depth / 2.0, height / 2.0),
                    (float(px), float(py), floor_z + height / 2.0),
                    wood,
                )
            for level, fraction in enumerate((0.02, 0.34, 0.66, 0.98)):
                _add_box(
                    geoms,
                    prefix,
                    component,
                    f"{stem}_shelf_{level}",
                    _wall_box_size(wall, width, depth / 2.0, 0.018),
                    (x, y, floor_z + height * fraction),
                    wood,
                )
            for box_index, (fraction, sign) in enumerate(
                ((0.19, -0.42), (0.49, 0.38), (0.82, -0.12))
            ):
                bx, by = np.asarray([x, y]) + sign * width * along_axis
                _add_box(
                    geoms,
                    prefix,
                    component,
                    f"{stem}_box_{box_index}",
                    _wall_box_size(
                        wall, 0.105 * scale, depth * 0.43, 0.075 * scale
                    ),
                    (float(bx), float(by), floor_z + height * fraction),
                    accent,
                )
        elif kind == "sideboard":
            width, depth = 0.34 * scale, 0.26 * scale
            x, y = _prop_origin(wall, offset, depth)
            # One grounded plinth strip, a cabinet carcass, and a slightly
            # proud slab top are enough to read as low domestic storage.
            _add_box(
                geoms,
                prefix,
                component,
                f"{stem}_leg_strip",
                _wall_box_size(wall, 0.26 * scale, depth * 0.34, 0.045 * scale),
                (x, y, floor_z + 0.045 * scale),
                dark,
            )
            _add_box(
                geoms,
                prefix,
                component,
                f"{stem}_body",
                _wall_box_size(wall, width, depth / 2.0, 0.18 * scale),
                (x, y, floor_z + 0.28 * scale),
                accent,
            )
            _add_box(
                geoms,
                prefix,
                component,
                f"{stem}_top",
                _wall_box_size(
                    wall, width + 0.025 * scale, depth * 0.56, 0.018 * scale
                ),
                (x, y, floor_z + 0.478 * scale),
                wood,
            )
        elif kind == "plant":
            depth = 0.25 * scale
            x, y = _prop_origin(wall, offset, depth)
            geoms.extend(
                [
                    _Geom(
                        f"{prefix}_{stem}_pot",
                        component,
                        "cylinder",
                        (0.12 * scale, 0.13 * scale),
                        (x, y, floor_z + 0.13 * scale),
                        accent,
                    ),
                    _Geom(
                        f"{prefix}_{stem}_trunk",
                        component,
                        "cylinder",
                        (0.025 * scale, 0.30 * scale),
                        (x, y, floor_z + 0.48 * scale),
                        dark,
                    ),
                ]
            )
            for leaf_index, (dx, dy, dz, sx, sy, sz) in enumerate(
                (
                    (-0.10, 0.015, 0.66, 0.19, 0.085, 0.12),
                    (0.10, 0.005, 0.75, 0.20, 0.090, 0.13),
                    (-0.01, -0.025, 0.86, 0.21, 0.095, 0.14),
                )
            ):
                geoms.append(
                    _Geom(
                        f"{prefix}_{stem}_leaf_{leaf_index}",
                        component,
                        "ellipsoid",
                        (sx * scale, sy * scale, sz * scale),
                        (x + dx * scale, y + dy * scale, floor_z + dz * scale),
                        leaf,
                    )
                )
        elif kind == "floor_lamp":
            depth = 0.22 * scale
            x, y = _prop_origin(wall, offset, depth)
            geoms.extend(
                [
                    _Geom(
                        f"{prefix}_{stem}_base",
                        component,
                        "cylinder",
                        (0.13 * scale, 0.025 * scale),
                        (x, y, floor_z + 0.025 * scale),
                        dark,
                    ),
                    _Geom(
                        f"{prefix}_{stem}_stem",
                        component,
                        "cylinder",
                        (0.018 * scale, 0.38 * scale),
                        (x, y, floor_z + 0.41 * scale),
                        dark,
                    ),
                    _Geom(
                        f"{prefix}_{stem}_shade",
                        component,
                        "ellipsoid",
                        (0.20 * scale, 0.20 * scale, 0.17 * scale),
                        (x, y, floor_z + 0.84 * scale),
                        accent,
                    ),
                ]
            )
        elif kind == "picture_frame":
            x, y = _wall_center(wall, offset, _WALL_THICKNESS + 0.020)
            z = tabletop_z - 0.09
            _add_box(
                geoms,
                prefix,
                component,
                f"{stem}_art",
                _wall_box_size(wall, 0.22 * scale, 0.006, 0.16 * scale),
                (x, y, z),
                accent,
            )
            for side_index, (along, vertical, delta_along, delta_z) in enumerate(
                (
                    (0.025, 0.19, -0.235, 0.0),
                    (0.025, 0.19, 0.235, 0.0),
                    (0.26, 0.025, 0.0, -0.18),
                    (0.26, 0.025, 0.0, 0.18),
                )
            ):
                fx, fy = _wall_center(
                    wall,
                    offset + delta_along * scale,
                    _WALL_THICKNESS + 0.027,
                )
                _add_box(
                    geoms,
                    prefix,
                    component,
                    f"{stem}_frame_{side_index}",
                    _wall_box_size(wall, along * scale, 0.007, vertical * scale),
                    (fx, fy, z + delta_z * scale),
                    wood,
                )
        else:  # pragma: no cover - descriptor library is closed
            raise ValueError(f"unknown backdrop prop {kind!r}")
    return geoms


def _asset_for_prop(prop: dict[str, Any]) -> _LibraryAsset | None:
    asset_id = prop.get("asset_id")
    if not asset_id:
        return None
    return next(
        (
            asset
            for asset in _library_assets(str(prop["kind"]))
            if asset.asset_id == asset_id
        ),
        None,
    )


def _rotated_bbox(
    asset: _LibraryAsset, scale: float, yaw: float
) -> tuple[np.ndarray, np.ndarray]:
    low = np.asarray(asset.bbox_min, dtype=float) * scale
    high = np.asarray(asset.bbox_max, dtype=float) * scale
    corners = np.asarray(
        [
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    )
    rotation = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = corners @ rotation.T
    return rotated.min(axis=0), rotated.max(axis=0)


def _mesh_prop_transform(
    prop: dict[str, Any], asset: _LibraryAsset, floor_z: float
) -> tuple[float, tuple[float, float, float], np.ndarray, np.ndarray]:
    kind = str(prop["kind"])
    wall = str(prop["wall"])
    offset = float(prop["offset"])
    scale = float(prop["scale"])
    if kind == "rug":
        dimensions = np.asarray(asset.bbox_max) - np.asarray(asset.bbox_min)
        if wall in {"north", "south"}:
            yaw = 0.0 if dimensions[0] >= dimensions[1] else math.pi / 2.0
        else:
            yaw = 0.0 if dimensions[1] >= dimensions[0] else math.pi / 2.0
    else:
        yaw = {"north": math.pi, "south": 0.0, "east": -math.pi / 2.0}[wall]
    low, high = _rotated_bbox(asset, scale, yaw)
    center = (low + high) / 2.0
    translation = np.zeros(3, dtype=float)
    boundary = ROOM_HALF_EXTENT - 0.07
    if wall == "north":
        translation[:2] = [offset - center[0], boundary - high[1]]
    elif wall == "south":
        translation[:2] = [offset - center[0], -boundary - low[1]]
    else:
        translation[:2] = [boundary - high[0], offset - center[1]]
    if kind == "wall_art":
        translation[2] = floor_z + 1.25 - center[2]
    else:
        translation[2] = floor_z - low[2] + (0.002 if kind == "rug" else 0.0)
    return yaw, tuple(float(value) for value in translation), low, high


def _mesh_prop_fragments(
    descriptor: dict[str, Any], prefix: str, tabletop_z: float
) -> tuple[list[str], list[str], list[BackdropGeomBounds]]:
    floor_z = tabletop_z - FLOOR_BELOW_TABLETOP
    assets_xml: list[str] = []
    bodies_xml: list[str] = []
    bounds: list[BackdropGeomBounds] = []
    for index, prop in enumerate(descriptor["props"]):
        asset = _asset_for_prop(prop)
        if asset is None:
            continue
        scale = float(prop["scale"])
        yaw, translation, low, high = _mesh_prop_transform(prop, asset, floor_z)
        root = ET.parse(asset.mjcf).getroot()
        asset_root = root.find("asset")
        if asset_root is None:
            raise ValueError(f"vendored backdrop asset has no asset section: {asset.mjcf}")
        asset_prefix = f"{prefix}_prop_{index}_{asset.asset_id[:10]}"
        asset_names = {
            (element.tag, str(element.get("name"))): (
                f"{asset_prefix}_{element.tag}_{element_index}"
            )
            for element_index, element in enumerate(asset_root)
            if element.get("name")
        }
        for element in asset_root:
            copied = copy.deepcopy(element)
            filename = copied.get("file")
            if filename:
                copied.set("file", str((asset.directory / filename).resolve()))
            original_name = copied.get("name")
            if original_name:
                copied.set("name", asset_names[(copied.tag, original_name)])
            texture_name = copied.get("texture")
            if texture_name and ("texture", texture_name) in asset_names:
                copied.set("texture", asset_names[("texture", texture_name)])
            if copied.tag == "material" and asset.category in _MATTE_PROP_KINDS:
                # The vendored soft-furnishing materials specify only an albedo
                # texture, which otherwise inherits MuJoCo's glossy 0.5/0.5
                # specular/shininess defaults.  Keep source assets immutable and
                # apply the semantic finish only in this visual-only adapter.
                copied.attrib.update(_MATTE_PROP_FINISH)
            if copied.tag == "mesh":
                mesh_scale = [float(value) for value in copied.get("scale", "1 1 1").split()]
                copied.set("scale", _numbers([value * scale for value in mesh_scale]))
            assets_xml.append(ET.tostring(copied, encoding="unicode"))
        source_body = root.find("./worldbody/body")
        if source_body is None:
            raise ValueError(f"vendored backdrop asset has no root body: {asset.mjcf}")
        source_body = copy.deepcopy(source_body)
        for element_index, element in enumerate(source_body.iter()):
            if element.tag == "geom":
                element.attrib.pop("class", None)
                element.set("contype", "0")
                element.set("conaffinity", "0")
                element.set("group", "1")
                element.attrib.pop("mass", None)
                material_name = element.get("material")
                if material_name and ("material", material_name) in asset_names:
                    element.set("material", asset_names[("material", material_name)])
                mesh_name = element.get("mesh")
                if mesh_name and ("mesh", mesh_name) in asset_names:
                    element.set("mesh", asset_names[("mesh", mesh_name)])
            if element.tag in {"body", "geom", "site"}:
                element.set(
                    "name",
                    f"{prefix}_prop_{index}_{asset.asset_id[:10]}_{element.tag}_{element_index}",
                )
        wrapper = ET.Element(
            "body",
            {
                "name": f"{prefix}_prop_{index}_{asset.category}_{asset.asset_id[:10]}",
                "pos": _numbers(list(translation)),
                "quat": _numbers(
                    [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
                ),
            },
        )
        wrapper.append(source_body)
        bodies_xml.append(ET.tostring(wrapper, encoding="unicode"))
        shifted_low = low + np.asarray(translation)
        shifted_high = high + np.asarray(translation)
        bounds.append(
            BackdropGeomBounds(
                name=f"{prefix}_prop_{index}_{asset.category}_{asset.asset_id[:10]}",
                component=f"prop:{asset.category}",
                lower=tuple(float(value) for value in shifted_low),
                upper=tuple(float(value) for value in shifted_high),
            )
        )
    return assets_xml, bodies_xml, bounds


def _material_xml(name: str, rgba: list[float], **extra: str) -> str:
    attrs = {"name": name, "rgba": f"{_numbers(rgba)} 1", **extra}
    return "<material " + " ".join(
        f'{key}="{html.escape(str(value), quote=True)}"' for key, value in attrs.items()
    ) + "/>"


def tabletop_texture_path(
    asset_dir: str | Path,
    scene_seed: int,
    *,
    style_revision: int = BACKDROP_STYLE_REVISION,
) -> Path:
    """Return the canonical shared top/body texture path for both adapters."""

    return Path(asset_dir) / f"backdrop_table_r{style_revision}_{scene_seed}.png"


def tabletop_model_statistic(
    table_half_size: tuple[float, float, float] | list[float],
    *,
    tabletop_z: float = 0.0,
) -> tuple[tuple[float, float, float], float]:
    """Return the tabletop-centered MuJoCo model center and shadow extent.

    MuJoCo's automatic statistic uses conservative bounding spheres.  The
    room's thin, wide floor and wall boxes therefore expand the directional
    shadow projection far beyond the family workspace.  An isolated tabletop
    box compiles to twice its bounding-sphere radius.  The explicit extent
    uses that workspace value with a room-safe lower bound so the projection
    remains concentrated without clipping visible floor and wall shadows.
    """

    if len(table_half_size) != 3:
        raise ValueError("table_half_size must contain three half-extents")
    half_size = tuple(float(value) for value in table_half_size)
    if not all(math.isfinite(value) and value > 0.0 for value in half_size):
        raise ValueError("table half-extents must be finite and positive")
    top_z = float(tabletop_z)
    if not math.isfinite(top_z):
        raise ValueError("tabletop_z must be finite")
    center = (0.0, 0.0, top_z - half_size[2])
    tabletop_extent = 2.0 * math.sqrt(sum(value * value for value in half_size))
    extent = max(tabletop_extent, _ROOM_SAFE_SHADOW_EXTENT)
    return center, extent


def emit_backdrop_mjcf(
    scene_seed: int,
    asset_dir: str | Path,
    *,
    prefix: str = "backdrop",
    tabletop_z: float = 0.0,
    table_half_size: tuple[float, float, float] | list[float] | None = None,
    absolute_texture_paths: bool = False,
    style_revision: int = BACKDROP_STYLE_REVISION,
) -> BackdropEmission:
    """Build deterministic MJCF assets/world geoms for either render backend."""

    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix) is None:
        raise ValueError("backdrop prefix must be an MJCF-safe identifier")
    if not math.isfinite(float(tabletop_z)):
        raise ValueError("tabletop_z must be finite")
    normalized_table_size: tuple[float, float, float] | None = None
    if table_half_size is not None:
        if len(table_half_size) != 3:
            raise ValueError("table_half_size must contain three half-extents")
        normalized_table_size = tuple(float(value) for value in table_half_size)
        if not all(math.isfinite(value) and value > 0.0 for value in normalized_table_size):
            raise ValueError("table half-extents must be finite and positive")
    descriptor = backdrop_descriptor(scene_seed, style_revision=style_revision)
    directory = Path(asset_dir)
    floor_path = directory / f"backdrop_floor_r{style_revision}_{scene_seed}.png"
    wall_path = directory / f"backdrop_wall_r{style_revision}_{scene_seed}.png"
    table_path = tabletop_texture_path(
        directory, scene_seed, style_revision=style_revision
    )
    _write_floor_texture(floor_path, descriptor)
    _write_wall_texture(wall_path, descriptor)
    _write_table_texture(table_path, descriptor)
    floor_file = str(floor_path if absolute_texture_paths else floor_path.name)
    wall_file = str(wall_path if absolute_texture_paths else wall_path.name)
    table_file = str(table_path if absolute_texture_paths else table_path.name)
    wall_rgb = [float(value) for value in descriptor["wall"]["rgb"]]
    trim_rgb = _color(
        tuple(wall_rgb),
        0.78 if descriptor["trim"] == "wainscot" else 0.64,
    )
    sky1 = descriptor["window"]["sky_rgb1"]
    sky2 = descriptor["window"]["sky_rgb2"]
    floor_repeat = {"wood": "4 4", "tile": "3 3"}[
        str(descriptor["floor"]["kind"])
    ]
    assets = [
        (
            f'<texture name="{prefix}_skybox" type="skybox" '
            f'builtin="gradient" rgb1="{_numbers(sky2)}" '
            'rgb2="0.22 0.27 0.34" width="512" height="512"/>'
        ),
        (
            f'<texture name="{prefix}_floor_tex" type="2d" '
            f'file="{html.escape(floor_file, quote=True)}"/>'
        ),
        (
            f'<texture name="{prefix}_wall_tex" type="2d" '
            f'file="{html.escape(wall_file, quote=True)}"/>'
        ),
        (
            f'<texture name="{prefix}_table_tex" type="2d" '
            f'file="{html.escape(table_file, quote=True)}"/>'
        ),
        (
            f'<texture name="{prefix}_window_sky_tex" type="2d" '
            f'builtin="gradient" rgb1="{_numbers(sky1)}" '
            f'rgb2="{_numbers(sky2)}" width="128" height="128"/>'
        ),
        (
            f'<material name="{prefix}_floor_mat" '
            f'texture="{prefix}_floor_tex" texrepeat="{floor_repeat}" '
            'texuniform="false" rgba="0.68 0.67 0.65 1" specular="0.05" '
            'shininess="0.05" reflectance="0"/>'
        ),
        _material_xml(
            f"{prefix}_wall_mat",
            wall_rgb,
            texture=f"{prefix}_wall_tex",
            texrepeat="4 3",
            texuniform="false",
            specular="0.02",
            shininess="0.03",
            reflectance="0",
        ),
        _material_xml(
            f"{prefix}_trim_mat",
            trim_rgb,
            specular="0.04",
            shininess="0.06",
            reflectance="0",
        ),
        _material_xml(
            f"{prefix}_frame_mat",
            [0.91, 0.89, 0.84],
            specular="0.08",
            shininess="0.08",
        ),
        (
            f'<material name="{prefix}_table_mat" '
            f'texture="{prefix}_table_tex" texrepeat="1 1" '
            'texuniform="true" rgba="1 1 1 1" specular="0.08" '
            'shininess="0.08" reflectance="0"/>'
        ),
        (
            f'<material name="{prefix}_sky_mat" '
            f'texture="{prefix}_window_sky_tex" texrepeat="1 1" '
            'texuniform="false" emission="0.16" specular="0" '
            'shininess="0"/>'
        ),
        _material_xml(
            f"{prefix}_prop_wood_mat",
            [0.34, 0.22, 0.14],
            specular="0.12",
            shininess="0.10",
        ),
        _material_xml(
            f"{prefix}_prop_dark_mat",
            [0.13, 0.14, 0.15],
            specular="0.24",
            shininess="0.22",
        ),
        _material_xml(
            f"{prefix}_prop_leaf_mat",
            [0.24, 0.43, 0.22],
            specular="0.06",
            shininess="0.05",
        ),
        *(
            _material_xml(
                f"{prefix}_prop_accent_{index}_mat",
                color,
                specular="0.08" if index == 0 else "0.06",
                shininess="0.08" if index == 0 else "0.06",
            )
            for index, color in enumerate(
                (
                    [0.58, 0.35, 0.25],
                    [0.34, 0.46, 0.54],
                    [0.68, 0.56, 0.31],
                    [0.43, 0.55, 0.37],
                )
            )
        ),
    ]
    mesh_assets, mesh_bodies, mesh_bounds = _mesh_prop_fragments(
        descriptor, prefix, float(tabletop_z)
    )
    assets.extend(mesh_assets)
    geoms = _room_geoms(descriptor, prefix, float(tabletop_z))
    fallback_descriptor = copy.deepcopy(descriptor)
    fallback_descriptor["props"] = [
        prop for prop in descriptor["props"] if _asset_for_prop(prop) is None
    ]
    geoms.extend(_prop_geoms(fallback_descriptor, prefix, float(tabletop_z)))
    if normalized_table_size is not None:
        geoms.extend(
            _table_geoms(
                descriptor,
                prefix,
                float(tabletop_z),
                normalized_table_size,
            )
        )
    return BackdropEmission(
        descriptor=copy.deepcopy(descriptor),
        assets_xml="".join(assets),
        worldbody_xml="".join(geom.xml() for geom in geoms) + "".join(mesh_bodies),
        geom_bounds=tuple(geom.bounds() for geom in geoms) + tuple(mesh_bounds),
    )


def backdrop_geom_bounds(
    scene_seed: int,
    *,
    tabletop_z: float = 0.0,
    table_half_size: tuple[float, float, float] | list[float] | None = None,
    style_revision: int = BACKDROP_STYLE_REVISION,
) -> tuple[BackdropGeomBounds, ...]:
    """Return exact emitted AABBs without creating texture assets."""

    descriptor = backdrop_descriptor(scene_seed, style_revision=style_revision)
    geoms = _room_geoms(descriptor, "backdrop", float(tabletop_z))
    fallback_descriptor = copy.deepcopy(descriptor)
    fallback_descriptor["props"] = [
        prop for prop in descriptor["props"] if _asset_for_prop(prop) is None
    ]
    geoms.extend(_prop_geoms(fallback_descriptor, "backdrop", float(tabletop_z)))
    _assets, _bodies, mesh_bounds = _mesh_prop_fragments(
        descriptor, "backdrop", float(tabletop_z)
    )
    if table_half_size is not None:
        normalized = tuple(float(value) for value in table_half_size)
        if len(normalized) != 3 or not all(
            math.isfinite(value) and value > 0.0 for value in normalized
        ):
            raise ValueError("table_half_size must contain three positive half-extents")
        geoms.extend(
            _table_geoms(descriptor, "backdrop", float(tabletop_z), normalized)
        )
    return tuple(geom.bounds() for geom in geoms) + tuple(mesh_bounds)


__all__ = [
    "BACKDROP_STYLE_REVISION",
    "BackdropEmission",
    "BackdropGeomBounds",
    "backdrop_descriptor",
    "backdrop_geom_bounds",
    "emit_backdrop_mjcf",
    "tabletop_model_statistic",
    "write_wood_texture",
]

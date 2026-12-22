"""Vendored realistic-object adapter for tabletop MJCF scenes.

Accepted assets are data, not imports: this module never downloads anything.
It reads the curation manifest, resolves every referenced file inside that
asset's directory, and emits namespaced MJCF fragments with a bottom-origin
stable frame.  Shipped convex-decomposition meshes provide collision geometry;
a synthetic box is retained only as an explicit fallback for packages without
such meshes.  Making file paths absolute before composition is intentional;
relative texture paths are otherwise reinterpreted under the parent scene's
compiler directories after ``MjSpec.attach``.

Vendored packages remain byte-for-byte hash-preserved.  Pixel-only curation
uses ``assets/objects/OVERRIDES/<asset_id>/patch.json`` to map one original
MJCF texture file to a replacement stored beside the patch.  Its required
``original_file``, ``replacement``, and ``reason`` strings use the source MJCF
file name (or asset-relative path) and an override-relative replacement.  The
mapping is validated and substituted while asset paths are absolutized, so the
same tree always selects the same texture without changing package hashes or
scene UIDs.
"""

from __future__ import annotations

import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterable


ASSET_SCHEMA_VERSION = 1
DEFAULT_ASSET_ROOT = Path(__file__).resolve().parents[2] / "assets" / "objects"
GRASP_GATE_FILENAME = "GRASP_GATE.json"
CURATION_OVERRIDES_DIRNAME = "OVERRIDES"
CURATION_PATCH_FILENAME = "patch.json"
CATEGORY_SIZE_PRIORS: dict[str, dict[str, float]] = {
    "banana": {"principal_m": 0.190, "mass_kg": 0.120},
    "dice": {"principal_m": 0.016, "mass_kg": 0.004},
    "eraser": {"principal_m": 0.060, "mass_kg": 0.030},
    "pencil": {"principal_m": 0.190, "mass_kg": 0.006},
    "scissors": {"principal_m": 0.200, "mass_kg": 0.080},
    "screwdriver": {"principal_m": 0.220, "mass_kg": 0.100},
    "stapler": {"principal_m": 0.160, "mass_kg": 0.250},
    "mug": {"principal_m": 0.095, "mass_kg": 0.300},
    "notebook": {"principal_m": 0.210, "mass_kg": 0.180},
    "book": {"principal_m": 0.230, "mass_kg": 0.400},
    "tin_can": {"principal_m": 0.115, "mass_kg": 0.350},
    "wooden_block": {"principal_m": 0.090, "mass_kg": 0.250},
    "flashlight": {"principal_m": 0.150, "mass_kg": 0.200},
    "wrench": {"principal_m": 0.180, "mass_kg": 0.150},
}
CATEGORY_PRIOR_DEVIATION_FRACTION = 0.40
WORKSPACE_PRINCIPAL_CAP_M = 0.160
# The accepted banana/tool priors intentionally exceed 16 cm.  The workspace
# cap applies to broad planar stock, matching the approved book/notebook cases,
# while elongated objects retain their canonical real-world principal length.
_PLANAR_WORKSPACE_CAPPED_CATEGORIES = frozenset({"book", "notebook"})
# Dice are the measured small-object regression case: after removing the 45°
# AABB inflation their vendored cube is still 20 mm, while the approved prior
# and acceptance case require 16 mm.  Keep this one category exact rather than
# letting the general 40% natural-size tolerance retain the oversized mesh.
_EXACT_PRIOR_CATEGORIES = frozenset({"dice"})
_CLASS_REFERENCE_ATTRIBUTES = {"class", "childclass"}
_NAME_REFERENCE_ATTRIBUTES = {"hfield", "material", "mesh", "skin", "texture"}
_COLLISION_WORDS = ("coacd", "collider", "collision", "convex", "decomp")
_PERMITTED_LICENSES = {"CC0-1.0", "CC-BY-4.0"}


def _finite_vector(value: Any, *, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} must contain finite numbers")
    return result


def _safe_name(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    return cleaned or "asset"


def _vector_text(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def _tree_sha256(root: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class AcceptedAsset:
    directory: Path
    asset_id: str
    category: str
    mjcf_path: Path
    stable_quaternion_wxyz: tuple[float, float, float, float]
    bbox_min_m: tuple[float, float, float]
    bbox_max_m: tuple[float, float, float]
    mass_kg: float
    package_sha256: str
    display_name: str

    @property
    def dimensions_m(self) -> tuple[float, float, float]:
        return tuple(
            high - low for low, high in zip(self.bbox_min_m, self.bbox_max_m)
        )

    @property
    def relative_ref(self) -> str:
        try:
            return self.directory.relative_to(DEFAULT_ASSET_ROOT).as_posix()
        except ValueError:
            return f"{self.category}/{self.asset_id}"


@dataclass
class AssetObjectMJCF:
    """Namespaced fragments ready to splice into a parent MJCF model."""

    defaults: list[ET.Element]
    assets: list[ET.Element]
    body_children: list[ET.Element]
    body_childclass: str | None
    collision_names: tuple[str, ...]
    collision_fallback: str | None
    dimensions_m: tuple[float, float, float]
    mass_kg: float
    asset: AcceptedAsset

    @property
    def collision_name(self) -> str:
        """Backward-compatible primary collision-geom name."""

        return self.collision_names[0]

    @staticmethod
    def xml(elements: Iterable[ET.Element]) -> str:
        return "".join(
            ET.tostring(element, encoding="unicode", short_empty_elements=True)
            for element in elements
        )

    @property
    def defaults_xml(self) -> str:
        return self.xml(self.defaults)

    @property
    def assets_xml(self) -> str:
        return self.xml(self.assets)

    @property
    def body_children_xml(self) -> str:
        self._apply_body_childclass()
        return self.xml(self.body_children)

    def append_body_children_to(self, parent: ET.Element) -> None:
        """Append visual/collision fragments with source inheritance preserved."""

        self._apply_body_childclass()
        parent.extend(self.body_children)

    def _apply_body_childclass(self) -> None:
        if self.body_childclass is None:
            return
        for child in self.body_children:
            if child.tag != "body":
                continue
            existing = child.get("childclass")
            if existing is not None and existing != self.body_childclass:
                raise ValueError("emitted body already has a conflicting childclass")
            child.set("childclass", self.body_childclass)


@dataclass(frozen=True)
class _TextureCurationPatch:
    original_file: str
    replacement: Path
    reason: str


def _resolved_inside(root: Path, raw: str | Path, *, label: str) -> Path:
    root = root.resolve()
    path = Path(raw)
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes accepted asset directory: {raw!s}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


@lru_cache(maxsize=512)
def load_accepted_asset(asset_dir: str | Path) -> AcceptedAsset:
    directory = Path(asset_dir).resolve()
    manifest_path = directory / "asset.json"
    attribution_path = directory / "ASSETS.md"
    if not manifest_path.is_file() or not attribution_path.is_file():
        raise FileNotFoundError(
            f"accepted asset requires asset.json and ASSETS.md: {directory}"
        )
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid accepted-asset manifest: {manifest_path}") from exc
    if raw.get("schema_version") != ASSET_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported asset schema {raw.get('schema_version')!r} in {manifest_path}"
        )
    if raw.get("accepted") is not True:
        raise ValueError(f"asset manifest is not explicitly accepted: {manifest_path}")
    asset_id = str(raw.get("asset_id", "")).strip()
    category = str(raw.get("category", "")).strip()
    if not asset_id or not category:
        raise ValueError(f"asset manifest requires asset_id and category: {manifest_path}")
    if directory.name != asset_id or directory.parent.name != category:
        raise ValueError(
            "accepted asset directory must be assets/objects/<category>/<asset_id>"
        )

    source = raw.get("source")
    license_value = raw.get("license")
    physics = raw.get("physics")
    hashes = raw.get("hashes")
    if (
        not isinstance(source, dict)
        or not isinstance(license_value, dict)
        or not isinstance(physics, dict)
        or not isinstance(hashes, dict)
    ):
        raise ValueError(
            f"asset manifest lacks source/license/physics/hashes mappings: {manifest_path}"
        )
    if str(license_value.get("license")) not in _PERMITTED_LICENSES:
        raise ValueError("accepted assets must use CC0-1.0 or CC-BY-4.0")
    if not all(
        str(license_value.get(key, "")).strip()
        for key in ("creator", "source_url", "attribution")
    ):
        raise ValueError("accepted asset license lacks creator/source/attribution")
    mjcf_path = _resolved_inside(
        directory, str(source.get("mjcf", "")), label="source.mjcf"
    )
    quaternion = _finite_vector(
        physics.get("stable_quaternion_wxyz"),
        length=4,
        label="physics.stable_quaternion_wxyz",
    )
    quat_norm = math.sqrt(sum(value * value for value in quaternion))
    if abs(quat_norm - 1.0) > 1e-5:
        raise ValueError("physics.stable_quaternion_wxyz must be normalized")
    bbox = physics.get("stable_bbox_m")
    if not isinstance(bbox, dict):
        raise ValueError("physics.stable_bbox_m must be a mapping")
    bbox_min = _finite_vector(bbox.get("min"), length=3, label="stable bbox min")
    bbox_max = _finite_vector(bbox.get("max"), length=3, label="stable bbox max")
    if any(high <= low for low, high in zip(bbox_min, bbox_max)):
        raise ValueError("stable bbox must have three positive dimensions")
    mass = float(physics.get("mass_kg", math.nan))
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("physics.mass_kg must be finite and positive")
    package_sha256 = str(hashes.get("package_sha256", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", package_sha256):
        raise ValueError("hashes.package_sha256 must be a lowercase SHA-256")
    content_sha256 = str(hashes.get("content_sha256", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", content_sha256):
        raise ValueError("hashes.content_sha256 must be a lowercase SHA-256")
    source_root = (directory / "source").resolve()
    if not source_root.is_dir() or _tree_sha256(source_root) != content_sha256:
        raise ValueError("vendored source content does not match content_sha256")
    display_name = str(raw.get("display_name", category.replace("_", " "))).strip()
    return AcceptedAsset(
        directory=directory,
        asset_id=asset_id,
        category=category,
        mjcf_path=mjcf_path,
        stable_quaternion_wxyz=quaternion,
        bbox_min_m=bbox_min,
        bbox_max_m=bbox_max,
        mass_kg=mass,
        package_sha256=package_sha256,
        display_name=display_name or category.replace("_", " "),
    )


def resolve_asset_ref(
    asset_ref: str, *, asset_root: str | Path | None = None
) -> AcceptedAsset:
    if not isinstance(asset_ref, str) or not asset_ref.strip():
        raise ValueError("asset_ref must be a non-empty relative path")
    relative = PurePosixPath(asset_ref)
    if relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts:
        raise ValueError("asset_ref must be '<category>/<asset_id>'")
    root = Path(asset_root).resolve() if asset_root is not None else DEFAULT_ASSET_ROOT.resolve()
    candidate = (root / Path(*relative.parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("asset_ref escapes the accepted asset root") from exc
    return load_accepted_asset(candidate)


def accepted_assets(asset_root: str | Path | None = None) -> list[AcceptedAsset]:
    root = Path(asset_root).resolve() if asset_root is not None else DEFAULT_ASSET_ROOT.resolve()
    if not root.is_dir():
        return []
    result: list[AcceptedAsset] = []
    for manifest in sorted(root.glob("*/*/asset.json")):
        try:
            result.append(load_accepted_asset(manifest.parent))
        except (FileNotFoundError, ValueError):
            continue
    return result


@lru_cache(maxsize=32)
def _grasp_gated_asset_refs(resolved_asset_root: str) -> frozenset[str]:
    root = Path(resolved_asset_root)
    gate_path = root / GRASP_GATE_FILENAME
    if not gate_path.is_file():
        raise FileNotFoundError(f"gripper grasp gate is missing: {gate_path}")
    try:
        raw = json.loads(gate_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid gripper grasp gate: {gate_path}") from exc
    entries = raw.get("assets") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"gripper grasp gate lacks an assets mapping: {gate_path}")

    listed_refs: set[str] = set()
    passing_refs: set[str] = set()
    for asset_ref, result in entries.items():
        relative = PurePosixPath(asset_ref)
        if (
            relative.is_absolute()
            or len(relative.parts) != 2
            or ".." in relative.parts
        ):
            raise ValueError(
                f"invalid asset ref {asset_ref!r} in gripper grasp gate: {gate_path}"
            )
        if not isinstance(result, dict) or not isinstance(result.get("pass"), bool):
            raise ValueError(
                f"gripper grasp gate entry {asset_ref!r} requires boolean pass"
            )
        listed_refs.add(asset_ref)
        if result["pass"]:
            passing_refs.add(asset_ref)

    library_refs = {
        f"{asset.category}/{asset.asset_id}" for asset in accepted_assets(root)
    }
    missing = sorted(listed_refs - library_refs)
    if missing:
        raise ValueError(
            "gripper grasp gate lists assets absent from the accepted asset "
            f"library under {root}: {', '.join(missing)}"
        )
    return frozenset(passing_refs)


def grasp_gated_asset_refs(
    asset_root: str | Path | None = None,
) -> frozenset[str]:
    """Return measured gripper-pass asset refs for one accepted-asset root."""

    root = (
        Path(asset_root).resolve()
        if asset_root is not None
        else DEFAULT_ASSET_ROOT.resolve()
    )
    return _grasp_gated_asset_refs(str(root))


def _quaternion_product_wxyz(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def _rotate_point_wxyz(
    quaternion: tuple[float, float, float, float],
    point: tuple[float, float, float],
) -> tuple[float, float, float]:
    w, x, y, z = quaternion
    px, py, pz = point
    return (
        (1.0 - 2.0 * (y * y + z * z)) * px
        + 2.0 * (x * y - z * w) * py
        + 2.0 * (x * z + y * w) * pz,
        2.0 * (x * y + z * w) * px
        + (1.0 - 2.0 * (x * x + z * z)) * py
        + 2.0 * (y * z - x * w) * pz,
        2.0 * (x * z - y * w) * px
        + 2.0 * (y * z + x * w) * py
        + (1.0 - 2.0 * (x * x + y * y)) * pz,
    )


def _convex_hull_xy(
    points: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    unique = sorted(set(points))
    if len(unique) <= 1:
        return unique

    def cross(
        origin: tuple[float, float],
        left: tuple[float, float],
        right: tuple[float, float],
    ) -> float:
        return (left[0] - origin[0]) * (right[1] - origin[1]) - (
            left[1] - origin[1]
        ) * (right[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _quarter_turn_normalized(angle: float) -> float:
    result = (angle + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    return 0.0 if abs(result) < 1e-15 else result


def _minimum_area_yaw(points: list[tuple[float, float]]) -> float:
    hull = _convex_hull_xy(points)
    if len(hull) < 2:
        return 0.0
    candidates = {
        _quarter_turn_normalized(
            -math.atan2(
                hull[(index + 1) % len(hull)][1] - point[1],
                hull[(index + 1) % len(hull)][0] - point[0],
            )
        )
        for index, point in enumerate(hull)
    }

    def score(yaw: float) -> tuple[float, float, float]:
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        rotated = [
            (cosine * x - sine * y, sine * x + cosine * y) for x, y in hull
        ]
        width = max(x for x, _y in rotated) - min(x for x, _y in rotated)
        depth = max(y for _x, y in rotated) - min(y for _x, y in rotated)
        return width * depth, abs(yaw), yaw

    return min(candidates, key=score)


def _bbox_corners(asset: AcceptedAsset) -> list[tuple[float, float, float]]:
    return [
        (x, y, z)
        for x in (asset.bbox_min_m[0], asset.bbox_max_m[0])
        for y in (asset.bbox_min_m[1], asset.bbox_max_m[1])
        for z in (asset.bbox_min_m[2], asset.bbox_max_m[2])
    ]


def _stable_visual_mesh_vertices(
    asset: AcceptedAsset,
) -> list[tuple[float, float, float]]:
    """Read mesh vertices when the accepted MJCF exposes a direct visual mesh."""

    try:
        root = ET.parse(asset.mjcf_path).getroot()
    except (OSError, ET.ParseError):
        return []
    worldbody = root.find("worldbody")
    if worldbody is None:
        return []
    # All currently accepted packages use an untransformed root body and mesh
    # geom.  If a future package adds a local frame, use the conservative bbox
    # fallback until that transform is represented here explicitly.
    transform_attributes = {"pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"}
    if any(
        transform_attributes.intersection(element.attrib)
        for element in [*worldbody.findall(".//body"), *worldbody.findall(".//geom")]
    ):
        return []
    meshes = {
        str(element.get("name")): element for element in root.findall("./asset/mesh")
    }
    visual_mesh_names: set[str] = set()
    for geom in worldbody.findall(".//geom"):
        mesh_name = geom.get("mesh")
        descriptor = " ".join(
            str(geom.get(key, "")).lower() for key in ("name", "class")
        )
        collision_only = geom.get("group") == "3" or any(
            word in descriptor for word in _COLLISION_WORDS
        )
        if mesh_name and not collision_only:
            visual_mesh_names.add(mesh_name)
    if not visual_mesh_names:
        return []

    compiler = root.find("compiler")
    mesh_base = _compiler_base(asset.mjcf_path.parent, compiler, "mesh")
    result: list[tuple[float, float, float]] = []
    for mesh_name in sorted(visual_mesh_names):
        mesh = meshes.get(mesh_name)
        if mesh is None or not str(mesh.get("file", "")).lower().endswith(".obj"):
            return []
        raw_scale = _parse_numbers(mesh.get("scale", "1 1 1"), label="mesh scale")
        if len(raw_scale) == 1:
            raw_scale *= 3
        if len(raw_scale) != 3:
            return []
        raw_file = str(mesh.get("file", ""))
        mesh_path = Path(raw_file)
        if not mesh_path.is_absolute():
            mesh_path = mesh_base / mesh_path
        try:
            mesh_path = _resolved_inside(asset.directory, mesh_path, label="visual mesh")
            lines = mesh_path.read_text(encoding="utf-8", errors="strict").splitlines()
        except (OSError, UnicodeError, ValueError):
            return []
        for line in lines:
            if not line.startswith("v "):
                continue
            values = _parse_numbers(line[2:], label="OBJ vertex")
            if len(values) < 3:
                return []
            point = tuple(values[index] * raw_scale[index] for index in range(3))
            result.append(_rotate_point_wxyz(asset.stable_quaternion_wxyz, point))
    return result


@lru_cache(maxsize=512)
def _canonical_stable_bbox(
    asset: AcceptedAsset,
) -> tuple[
    float,
    tuple[float, float, float],
    tuple[float, float, float],
]:
    vertices = _stable_visual_mesh_vertices(asset)
    if vertices:
        yaw = _minimum_area_yaw([(point[0], point[1]) for point in vertices])
    else:
        vertices = _bbox_corners(asset)
        # The bbox fallback has no internal footprint detail.  A deterministic
        # one-degree sweep is sufficient and matches the documented fallback.
        yaw = min(
            (math.radians(degrees) for degrees in range(-89, 91)),
            key=lambda value: (
                (
                    max(math.cos(value) * x - math.sin(value) * y for x, y, _mission in vertices)
                    - min(math.cos(value) * x - math.sin(value) * y for x, y, _mission in vertices)
                )
                * (
                    max(math.sin(value) * x + math.cos(value) * y for x, y, _mission in vertices)
                    - min(math.sin(value) * x + math.cos(value) * y for x, y, _mission in vertices)
                ),
                abs(value),
                value,
            ),
        )
        yaw = _quarter_turn_normalized(yaw)
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    rotated = [
        (cosine * x - sine * y, sine * x + cosine * y, z)
        for x, y, z in vertices
    ]
    low = tuple(min(point[index] for point in rotated) for index in range(3))
    high = tuple(max(point[index] for point in rotated) for index in range(3))
    if any(right <= left for left, right in zip(low, high)):
        raise ValueError("accepted asset has no finite positive canonical extent")
    return yaw, low, high


def _category_prior(asset: AcceptedAsset) -> dict[str, float]:
    try:
        return CATEGORY_SIZE_PRIORS[asset.category]
    except KeyError as exc:
        raise ValueError(
            f"accepted asset category lacks a size prior: {asset.category!r}"
        ) from exc


def _default_sizing(asset: AcceptedAsset) -> tuple[float, str, float]:
    _yaw, low, high = _canonical_stable_bbox(asset)
    measured = max(high[index] - low[index] for index in range(2))
    prior = _category_prior(asset)
    principal = float(prior["principal_m"])
    if (
        asset.category in _EXACT_PRIOR_CATEGORIES
        or abs(measured - principal) / principal
        > CATEGORY_PRIOR_DEVIATION_FRACTION
    ):
        scale = principal / measured
        policy = "category_prior"
        post_prior = principal
    else:
        scale = 1.0
        policy = "natural"
        post_prior = measured
    mass = float(prior["mass_kg"])
    if (
        asset.category in _PLANAR_WORKSPACE_CAPPED_CATEGORIES
        and post_prior > WORKSPACE_PRINCIPAL_CAP_M
    ):
        scale *= WORKSPACE_PRINCIPAL_CAP_M / post_prior
        policy = "workspace_capped"
        # Priors describe mass at the canonical category size.  The additional
        # workspace resize follows volume, independent of source-mesh defects.
        mass *= (WORKSPACE_PRINCIPAL_CAP_M / principal) ** 3
    return scale, policy, mass


def natural_workspace_scale(asset: AcceptedAsset) -> float:
    """Backward-compatible name for the category-prior sizing-v2 scale."""

    return _default_sizing(asset)[0]


def asset_spec_fields(
    asset: AcceptedAsset,
    *,
    target_radius: float | None = None,
    asset_root: str | Path | None = None,
) -> dict[str, Any]:
    canonical_yaw, bbox_min, bbox_max = _canonical_stable_bbox(asset)
    horizontal = max(bbox_max[index] - bbox_min[index] for index in range(2))
    if target_radius is None:
        scale, scale_policy, mass = _default_sizing(asset)
    else:
        # Explicit sizing remains available for the direct adapter utility.
        # Task generators omit this override and therefore always use v2.
        radius = float(target_radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("target_radius must be finite and positive")
        scale = 2.0 * radius / horizontal
        scale_policy = "explicit_target_radius"
        prior = _category_prior(asset)
        mass = float(prior["mass_kg"]) * (
            (horizontal * scale) / float(prior["principal_m"])
        ) ** 3
    root = Path(asset_root).resolve() if asset_root is not None else DEFAULT_ASSET_ROOT.resolve()
    try:
        ref = asset.directory.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("accepted asset is outside the selected asset root") from exc
    fields = {
        "asset_ref": ref,
        "asset_id": asset.asset_id,
        "asset_category": asset.category,
        "asset_display_name": asset.display_name,
        "asset_scale": scale,
        "asset_scale_policy": scale_policy,
        "asset_bbox_m": {
            "min": list(bbox_min),
            "max": list(bbox_max),
        },
        "asset_stable_quaternion_wxyz": list(asset.stable_quaternion_wxyz),
        "asset_canonical_yaw": canonical_yaw,
        "asset_mass_kg": mass,
        "asset_package_sha256": asset.package_sha256,
    }
    if asset_root is not None:
        # Keep a custom root in the serialized object spec. ``asset_ref`` is
        # intentionally relative, so consumers must not later reinterpret it
        # against a process-global default containing a same-named asset.
        fields["asset_root"] = str(root)
    return fields


def _parse_numbers(raw: str, *, label: str) -> list[float]:
    try:
        values = [float(value) for value in raw.split()]
    except ValueError as exc:
        raise ValueError(f"{label} contains a non-number") from exc
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{label} must contain finite numbers")
    return values


def _scale_attribute(element: ET.Element, attribute: str, scale: float) -> None:
    raw = element.get(attribute)
    if raw is None:
        return
    element.set(
        attribute,
        _vector_text(value * scale for value in _parse_numbers(raw, label=attribute)),
    )


def _convert_degrees(root: ET.Element) -> None:
    factor = math.pi / 180.0
    for element in root.iter():
        if "euler" in element.attrib:
            values = _parse_numbers(element.attrib["euler"], label="euler")
            element.set("euler", _vector_text(value * factor for value in values))
        if "axisangle" in element.attrib:
            values = _parse_numbers(element.attrib["axisangle"], label="axisangle")
            if len(values) != 4:
                raise ValueError("axisangle must contain four numbers")
            values[-1] *= factor
            element.set("axisangle", _vector_text(values))


def _compiler_base(xml_dir: Path, compiler: ET.Element | None, kind: str) -> Path:
    asset_dir = xml_dir
    if compiler is not None and compiler.get("assetdir"):
        asset_dir = (xml_dir / str(compiler.get("assetdir"))).resolve()
    specific = None
    if compiler is not None:
        specific = compiler.get("meshdir" if kind == "mesh" else "texturedir")
    return (asset_dir / str(specific)).resolve() if specific else asset_dir.resolve()


def _load_texture_curation_patch(asset_dir: Path) -> _TextureCurationPatch | None:
    asset_root = asset_dir.parent.parent.resolve()
    overrides_root = (asset_root / CURATION_OVERRIDES_DIRNAME).resolve()
    try:
        overrides_root.relative_to(asset_root)
    except ValueError as exc:
        raise ValueError(
            f"asset curation root escapes accepted asset root: {overrides_root}"
        ) from exc
    override_dir = (overrides_root / asset_dir.name).resolve()
    try:
        override_dir.relative_to(overrides_root)
    except ValueError as exc:
        raise ValueError(
            f"asset curation override escapes {overrides_root}: {override_dir}"
        ) from exc
    if not override_dir.exists():
        return None
    if not override_dir.is_dir():
        raise NotADirectoryError(
            f"asset curation override is not a directory: {override_dir}"
        )
    raw_patch_path = override_dir / CURATION_PATCH_FILENAME
    if not raw_patch_path.is_file():
        raise FileNotFoundError(
            f"asset curation override requires {CURATION_PATCH_FILENAME}: "
            f"{override_dir}"
        )
    patch_path = _resolved_inside(
        override_dir,
        CURATION_PATCH_FILENAME,
        label="asset curation patch",
    )
    try:
        raw = json.loads(patch_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid asset curation patch: {patch_path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"asset curation patch must be a mapping: {patch_path}")
    values: dict[str, str] = {}
    for field in ("original_file", "replacement", "reason"):
        value = raw.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"asset curation patch requires non-empty string {field}: "
                f"{patch_path}"
            )
        values[field] = value.strip()
    original = PurePosixPath(values["original_file"])
    if (
        original.is_absolute()
        or ".." in original.parts
        or "\\" in values["original_file"]
    ):
        raise ValueError(
            "asset curation original_file must be a safe relative POSIX path"
        )
    replacement_relative = PurePosixPath(values["replacement"])
    if (
        replacement_relative.is_absolute()
        or ".." in replacement_relative.parts
        or "\\" in values["replacement"]
    ):
        raise ValueError(
            "asset curation replacement must be a safe relative POSIX path"
        )
    replacement = _resolved_inside(
        override_dir,
        replacement_relative.as_posix(),
        label="asset curation replacement",
    )
    return _TextureCurationPatch(
        original_file=original.as_posix(),
        replacement=replacement,
        reason=values["reason"],
    )


def _absolutize_asset_files(
    root: ET.Element, *, asset_dir: Path, xml_dir: Path
) -> None:
    compiler = root.find("compiler")
    asset_dir = asset_dir.resolve()
    curation_patch = _load_texture_curation_patch(asset_dir)
    curation_sources: set[Path] = set()
    for element in root.findall("./asset/*"):
        raw = element.get("file")
        if not raw:
            continue
        kind = "mesh" if element.tag == "mesh" else "texture"
        base = _compiler_base(xml_dir, compiler, kind)
        source = Path(raw)
        resolved = source.resolve() if source.is_absolute() else (base / source).resolve()
        try:
            asset_relative = resolved.relative_to(asset_dir)
        except ValueError as exc:
            raise ValueError(
                f"MJCF {element.tag} file escapes accepted directory: {raw}"
            ) from exc
        if not resolved.is_file():
            raise FileNotFoundError(f"MJCF {element.tag} file does not exist: {resolved}")
        if curation_patch is not None and element.tag == "texture":
            raw_posix = PurePosixPath(raw).as_posix()
            if curation_patch.original_file in {
                raw_posix,
                asset_relative.as_posix(),
            }:
                curation_sources.add(resolved)
                resolved = curation_patch.replacement
        element.set("file", str(resolved))
    if curation_patch is not None and not curation_sources:
        raise ValueError(
            "asset curation patch original_file does not reference an MJCF texture: "
            f"{curation_patch.original_file}"
        )
    if len(curation_sources) > 1:
        raise ValueError(
            "asset curation patch original_file ambiguously references multiple "
            f"MJCF textures: {curation_patch.original_file}"
        )


def _namespace_fragments(
    defaults: list[ET.Element], assets: list[ET.Element], body: ET.Element, prefix: str
) -> None:
    elements = [*defaults, *assets, body]
    names: dict[str, str] = {}
    classes: dict[str, str] = {}
    for fragment in elements:
        for element in fragment.iter():
            raw = element.get("name")
            if raw:
                names[raw] = f"{prefix}{_safe_name(raw)}"
            if element.tag == "default" and element.get("class"):
                raw_class = str(element.get("class"))
                classes[raw_class] = f"{prefix}{_safe_name(raw_class)}"
    for fragment in elements:
        for element in fragment.iter():
            raw_name = element.get("name")
            if raw_name:
                element.set("name", names[raw_name])
            for attribute in _CLASS_REFERENCE_ATTRIBUTES:
                raw_class = element.get(attribute)
                if raw_class in classes:
                    element.set(attribute, classes[raw_class])
            for attribute in _NAME_REFERENCE_ATTRIBUTES:
                raw_reference = element.get(attribute)
                if raw_reference in names:
                    element.set(attribute, names[raw_reference])


def _is_source_collision_geom(geom: ET.Element) -> bool:
    descriptor = " ".join(
        str(geom.get(key, "")).lower() for key in ("name", "class")
    )
    return geom.get("group") == "3" or any(
        word in descriptor for word in _COLLISION_WORDS
    )


def _remove_source_physics(
    body: ET.Element, *, collision_name: str
) -> tuple[int, list[ET.Element]]:
    """Strip source dynamics while retaining shipped convex mesh colliders."""

    visual_count = 0
    collision_geoms: list[ET.Element] = []
    for parent in list(body.iter()):
        for child in list(parent):
            if child.tag in {"camera", "freejoint", "inertial", "joint", "light"}:
                parent.remove(child)
                continue
            if child.tag != "geom":
                continue
            if _is_source_collision_geom(child):
                # Accepted packages ship their decomposition as one mesh geom
                # per convex OBJ.  Source collision primitives are discarded:
                # a package with no collision mesh takes the explicit box
                # fallback in emit_asset_object_mjcf.
                if child.get("type", "sphere") != "mesh" or not child.get("mesh"):
                    parent.remove(child)
                    continue
                for key in ("density", "fluidcoef", "fluidshape", "mass", "material"):
                    child.attrib.pop(key, None)
                if not child.get("name"):
                    child.set(
                        "name", f"{collision_name}_source_{len(collision_geoms)}"
                    )
                child.set("rgba", "0 0 0 0")
                child.set("friction", "1 0.005 0.0001")
                child.set("solref", "0.006 1")
                child.set("solimp", "0.97 0.995 0.0005")
                child.set("contype", "1")
                child.set("conaffinity", "1")
                child.set("group", "3")
                child.set("mass", "0")
                collision_geoms.append(child)
                continue
            for key in ("density", "fluidcoef", "fluidshape", "friction", "mass"):
                child.attrib.pop(key, None)
            child.set("contype", "0")
            child.set("conaffinity", "0")
            child.set("group", "1")
            child.set("mass", "0")
            visual_count += 1
    return visual_count, collision_geoms


def _scale_body_tree(body: ET.Element, scale: float) -> None:
    for element in body.iter():
        if element.tag in {"body", "geom", "site"}:
            _scale_attribute(element, "pos", scale)
        if element.tag in {"geom", "site"}:
            _scale_attribute(element, "fromto", scale)
            if element.tag != "geom" or element.get("type", "sphere") != "mesh":
                _scale_attribute(element, "size", scale)


def _record_matches_spec(record: AcceptedAsset, spec: dict[str, Any]) -> None:
    if str(spec.get("asset_id", record.asset_id)) != record.asset_id:
        raise ValueError("scene asset_id does not match accepted asset manifest")
    if str(spec.get("asset_category", record.category)) != record.category:
        raise ValueError("scene asset_category does not match accepted asset manifest")
    if str(spec.get("asset_package_sha256", "")) != record.package_sha256:
        raise ValueError("scene asset_package_sha256 does not match accepted manifest")
    raw_quaternion = _finite_vector(
        spec.get("asset_stable_quaternion_wxyz"),
        length=4,
        label="asset_stable_quaternion_wxyz",
    )
    if any(
        abs(left - right) > 1e-9
        for left, right in zip(raw_quaternion, record.stable_quaternion_wxyz)
    ):
        raise ValueError(
            "scene asset_stable_quaternion_wxyz does not match accepted manifest"
        )
    expected_yaw, expected_low, expected_high = _canonical_stable_bbox(record)
    raw_yaw = float(spec.get("asset_canonical_yaw", math.nan))
    if not math.isfinite(raw_yaw) or not math.isclose(
        raw_yaw, expected_yaw, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("scene asset_canonical_yaw does not match accepted mesh")
    raw_bbox = spec.get("asset_bbox_m")
    if raw_bbox is not None:
        if not isinstance(raw_bbox, dict):
            raise ValueError("asset_bbox_m must be a mapping")
        observed = (
            _finite_vector(raw_bbox.get("min"), length=3, label="asset_bbox_m.min"),
            _finite_vector(raw_bbox.get("max"), length=3, label="asset_bbox_m.max"),
        )
        expected = (expected_low, expected_high)
        if any(
            abs(left - right) > 1e-9
            for observed_side, expected_side in zip(observed, expected)
            for left, right in zip(observed_side, expected_side)
        ):
            raise ValueError("scene asset_bbox_m does not match canonical mesh bbox")

    scale = float(spec.get("asset_scale", math.nan))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("asset_scale must be finite and positive")
    policy = spec.get("asset_scale_policy")
    default_scale, default_policy, default_mass = _default_sizing(record)
    if policy in {"natural", "category_prior", "workspace_capped"}:
        if policy != default_policy or not math.isclose(
            scale, default_scale, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError("scene sizing-v2 policy/scale does not match accepted mesh")
        expected_mass = default_mass
    elif policy == "explicit_target_radius":
        principal = max(
            expected_high[index] - expected_low[index] for index in range(2)
        )
        prior = _category_prior(record)
        expected_mass = float(prior["mass_kg"]) * (
            (principal * scale) / float(prior["principal_m"])
        ) ** 3
    else:
        raise ValueError(f"unknown asset_scale_policy: {policy!r}")
    raw_mass = float(spec.get("asset_mass_kg", math.nan))
    if not math.isfinite(raw_mass) or not math.isclose(
        raw_mass, expected_mass, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("scene asset_mass_kg does not match sizing-v2 policy")


def emit_asset_object_mjcf(
    spec: dict[str, Any],
    *,
    instance_name: str,
    collision_name: str,
    asset_root: str | Path | None = None,
) -> AssetObjectMJCF:
    """Emit one accepted object with shipped convex collision meshes."""

    recorded_root = spec.get("asset_root")
    if recorded_root is not None:
        if not isinstance(recorded_root, str) or not recorded_root.strip():
            raise ValueError("scene asset_root must be a non-empty path string")
        if asset_root is None:
            asset_root = recorded_root
        elif Path(asset_root).resolve() != Path(recorded_root).resolve():
            raise ValueError(
                "asset_root does not match the root recorded in the scene"
            )
    record = resolve_asset_ref(str(spec.get("asset_ref", "")), asset_root=asset_root)
    _record_matches_spec(record, spec)
    scale = float(spec.get("asset_scale", 1.0))
    if not math.isfinite(scale) or scale <= 0.0 or scale > 100.0:
        raise ValueError("asset_scale must be finite and lie in (0, 100]")
    scale_policy = spec.get("asset_scale_policy")
    if scale_policy not in {
        "natural",
        "category_prior",
        "workspace_capped",
        "explicit_target_radius",
    }:
        raise ValueError(f"unknown asset_scale_policy: {scale_policy!r}")

    try:
        root = ET.parse(record.mjcf_path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"could not parse accepted MJCF {record.mjcf_path}") from exc
    if root.tag != "mujoco":
        raise ValueError("accepted MJCF root must be <mujoco>")
    if root.findall(".//include"):
        raise ValueError("accepted MJCF must not contain unresolved <include> elements")
    compiler = root.find("compiler")
    source_angle = "degree" if compiler is None else str(compiler.get("angle", "degree"))
    if source_angle.lower() != "radian":
        _convert_degrees(root)
    _absolutize_asset_files(
        root, asset_dir=record.directory, xml_dir=record.mjcf_path.parent
    )

    worldbody = root.find("worldbody")
    source_bodies = [] if worldbody is None else list(worldbody.findall("body"))
    if len(source_bodies) != 1:
        raise ValueError("accepted MJCF must contain exactly one root object body")
    if worldbody is not None and worldbody.findall("geom"):
        raise ValueError("accepted MJCF must not contain world-level geoms")
    source_body = copy.deepcopy(source_bodies[0])
    source_defaults = [copy.deepcopy(element) for element in root.findall("default")]
    if len(source_defaults) > 1:
        raise ValueError("accepted MJCF must contain at most one top-level <default>")
    defaults: list[ET.Element] = []
    assets = [copy.deepcopy(element) for element in root.findall("./asset/*")]

    prefix = f"vif_asset_{_safe_name(instance_name)}_"
    if source_defaults:
        source_default = source_defaults[0]
        if source_default.get("class") is not None:
            raise ValueError("top-level MJCF default must use the implicit main class")
        default_class = "source_default"
        named_default = ET.Element("default", {"class": default_class})
        for child in list(source_default):
            named_default.append(child)
        wrapper_default = ET.Element("default")
        wrapper_default.append(named_default)
        defaults.append(wrapper_default)
        if source_body.get("childclass") is None:
            source_body.set("childclass", default_class)
    _namespace_fragments(defaults, assets, source_body, prefix)
    body_childclass = source_body.attrib.pop("childclass", None)
    visual_count, collision_geoms = _remove_source_physics(
        source_body, collision_name=collision_name
    )
    if visual_count <= 0:
        raise ValueError("accepted MJCF exposes no visual geoms after collider filtering")
    _scale_body_tree(source_body, scale)
    for mesh in assets:
        if mesh.tag != "mesh":
            continue
        raw_scale = mesh.get("scale", "1 1 1")
        values = _parse_numbers(raw_scale, label="mesh scale")
        if len(values) == 1:
            values *= 3
        if len(values) != 3:
            raise ValueError("mesh scale must contain one or three numbers")
        mesh.set("scale", _vector_text(value * scale for value in values))

    raw_bbox = spec["asset_bbox_m"]
    low = tuple(float(value) * scale for value in raw_bbox["min"])
    high = tuple(float(value) * scale for value in raw_bbox["max"])
    dimensions = tuple(high_value - low_value for low_value, high_value in zip(low, high))
    canonical_yaw = float(spec["asset_canonical_yaw"])
    yaw_quaternion = (
        math.cos(canonical_yaw / 2.0),
        0.0,
        0.0,
        math.sin(canonical_yaw / 2.0),
    )
    visual_quaternion = _quaternion_product_wxyz(
        yaw_quaternion, record.stable_quaternion_wxyz
    )
    visual_frame = ET.Element(
        "body",
        {
            "name": f"{prefix}visual_frame",
            "pos": _vector_text((0.0, 0.0, -low[2])),
            "quat": _vector_text(visual_quaternion),
        },
    )
    # Every geom in this subtree is deliberately massless (the consumer's
    # parent body carries the exact prior mass), so give the frame an explicit
    # negligible inertial: MuJoCo cannot derive a center of mass from
    # zero-mass geoms and rejects the model otherwise (spec-execution backend compile).
    for massless_body in (visual_frame, source_body):
        inertial = ET.Element(
            "inertial",
            pos="0 0 0",
            mass="1e-6",
            diaginertia="1e-9 1e-9 1e-9",
        )
        massless_body.insert(0, inertial)
    visual_frame.append(source_body)
    body_children: list[ET.Element] = [visual_frame]
    collision_fallback: str | None = None
    if collision_geoms:
        collision_names = tuple(str(geom.get("name")) for geom in collision_geoms)
    else:
        collision_fallback = "box"
        collision_names = (collision_name,)
        body_children.append(ET.Comment("collision_fallback='box'"))
        body_children.append(
            ET.Element(
                "geom",
                {
                    "name": collision_name,
                    "type": "box",
                    "size": _vector_text(value / 2.0 for value in dimensions),
                    "pos": _vector_text(
                        (
                            (low[0] + high[0]) / 2.0,
                            (low[1] + high[1]) / 2.0,
                            dimensions[2] / 2.0,
                        )
                    ),
                    "rgba": "0 0 0 0",
                    "friction": "1 0.005 0.0001",
                    "solref": "0.006 1",
                    "solimp": "0.97 0.995 0.0005",
                    "contype": "1",
                    "conaffinity": "1",
                    "group": "3",
                    "mass": "0",
                },
            )
        )
    return AssetObjectMJCF(
        defaults=defaults,
        assets=assets,
        body_children=body_children,
        body_childclass=body_childclass,
        collision_names=collision_names,
        collision_fallback=collision_fallback,
        dimensions_m=dimensions,
        mass_kg=float(spec["asset_mass_kg"]),
        asset=record,
    )


def emit_accepted_asset_mjcf(
    asset_dir: str | Path,
    *,
    instance_name: str,
    collision_name: str,
    scale: float = 1.0,
) -> AssetObjectMJCF:
    """Convenience entry point that emits MJCF directly from an accepted dir."""

    record = load_accepted_asset(asset_dir)
    value = float(scale)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("scale must be finite and positive")
    asset_root = record.directory.parents[1]
    target_radius = max(record.dimensions_m[:2]) * value / 2.0
    spec = asset_spec_fields(
        record, target_radius=target_radius, asset_root=asset_root
    )
    return emit_asset_object_mjcf(
        spec,
        instance_name=instance_name,
        collision_name=collision_name,
        asset_root=asset_root,
    )


def asset_object_dimensions(spec: dict[str, Any]) -> tuple[float, float, float]:
    scale = float(spec.get("asset_scale", 1.0))
    bbox = spec.get("asset_bbox_m")
    if not isinstance(bbox, dict):
        raise ValueError("realistic object spec requires asset_bbox_m")
    low = _finite_vector(bbox.get("min"), length=3, label="asset_bbox_m.min")
    high = _finite_vector(bbox.get("max"), length=3, label="asset_bbox_m.max")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("asset_scale must be finite and positive")
    dimensions = tuple((right - left) * scale for left, right in zip(low, high))
    if any(value <= 0.0 for value in dimensions):
        raise ValueError("realistic asset bbox must have positive dimensions")
    return dimensions


def is_realistic_object(scene_table: dict[str, Any], spec: dict[str, Any]) -> bool:
    style = str(scene_table.get("object_style", "primitive"))
    if style not in {"primitive", "realistic"}:
        raise ValueError(f"unknown table.object_style: {style!r}")
    if style == "primitive":
        return False
    if not spec.get("asset_ref"):
        raise ValueError("realistic object_style requires asset_ref on every part")
    return True


__all__ = [
    "ASSET_SCHEMA_VERSION",
    "CATEGORY_PRIOR_DEVIATION_FRACTION",
    "CATEGORY_SIZE_PRIORS",
    "DEFAULT_ASSET_ROOT",
    "WORKSPACE_PRINCIPAL_CAP_M",
    "AcceptedAsset",
    "AssetObjectMJCF",
    "accepted_assets",
    "asset_object_dimensions",
    "asset_spec_fields",
    "emit_accepted_asset_mjcf",
    "emit_asset_object_mjcf",
    "is_realistic_object",
    "load_accepted_asset",
    "natural_workspace_scale",
    "resolve_asset_ref",
]

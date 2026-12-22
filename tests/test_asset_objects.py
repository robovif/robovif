from __future__ import annotations


from dataclasses import replace
import hashlib
import itertools
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
from PIL import Image
import pytest

from vifbench.core.scene import Scene
from vifbench.envs import asset_objects
from vifbench.envs.asset_objects import (
    CATEGORY_SIZE_PRIORS,
    WORKSPACE_PRINCIPAL_CAP_M,
    accepted_assets,
    asset_object_dimensions,
    asset_spec_fields,
    emit_accepted_asset_mjcf,
    emit_asset_object_mjcf,
    load_accepted_asset,
)
from vifbench.envs.receptacle_geometry import receptacle_outer_radius
from vifbench.envs.tabletop import build_mj_scene
from vifbench.envs.robot import (
    build_robot_arena,
    build_robot_model_xml,
    part_body_name,
    part_geom_name,
)
from vifbench.envs.robot_pick_place import grasp_pose_for_object
from vifbench.envs.robot_suction import append_suction_anchor


def _accepted_fixture(root: Path, category: str = "mug", asset_id: str = "a" * 32, *, half_y: float = 0.03) -> Path:
    directory = root / category / asset_id
    texture_dir = directory / "source" / "textures"
    texture_dir.mkdir(parents=True)
    Image.new("RGB", (4, 4), (108, 82, 58)).save(texture_dir / "surface.png")
    (directory / "source" / "model.xml").write_text(
        """
<mujoco model="accepted_fixture">
  <compiler angle="radian" texturedir="textures"/>
  <default><geom friction="0.8 0.004 0.0001"/></default>
  <asset>
    <texture name="surface" type="2d" file="surface.png"/>
    <material name="finish" texture="surface"/>
  </asset>
  <worldbody>
    <body name="object" pos="0.01 0 0">
      <geom name="visual" type="box" size="0.05 0.03 0.02" material="finish"/>
      <geom name="coacd_collision" type="box" size="0.05 0.03 0.02" group="3"/>
    </body>
  </worldbody>
</mujoco>
""".strip().replace("size=\"0.05 0.03 0.02\"", f"size=\"0.05 {half_y} 0.02\""),
        encoding="utf-8",
    )
    digest = hashlib.sha256(b"fixture package").hexdigest()
    content_digest = asset_objects._tree_sha256(directory / "source")
    manifest = {
        "schema_version": 1,
        "accepted": True,
        "asset_id": asset_id,
        "category": category,
        "display_name": "ceramic mug",
        "source": {"mjcf": "source/model.xml"},
        "license": {
            "license": "CC-BY-4.0",
            "creator": "Fixture Artist",
            "source_url": "https://example.invalid/fixture",
            "attribution": "Fixture model by Fixture Artist under CC-BY-4.0.",
        },
        "physics": {
            "stable_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "stable_bbox_m": {
                "min": [-0.04, -half_y, -0.02],
                "max": [0.06, half_y, 0.02],
            },
            "mass_kg": 0.25,
        },
        "hashes": {
            "package_sha256": digest,
            "content_sha256": content_digest,
        },
    }
    (directory / "asset.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (directory / "ASSETS.md").write_text("fixture attribution\n", encoding="utf-8")
    gate = {
        "assets": {
            manifest.parent.relative_to(root).as_posix(): {"pass": True}
            for manifest in sorted(root.glob("*/*/asset.json"))
        }
    }
    (root / "GRASP_GATE.json").write_text(json.dumps(gate), encoding="utf-8")
    return directory


def test_asset_loader_absolutizes_texture_and_emits_bottom_origin(tmp_path):
    root = tmp_path / "objects"
    directory = _accepted_fixture(root)
    record = load_accepted_asset(directory)
    fields = asset_spec_fields(record, target_radius=0.025, asset_root=root)
    spec = {"kind": "Token", "id": "token_0", **fields}
    bundle = emit_asset_object_mjcf(
        spec,
        instance_name="token_0",
        collision_name="geom_token_0",
        asset_root=root,
    )
    direct = emit_accepted_asset_mjcf(
        directory,
        instance_name="direct",
        collision_name="geom_direct",
        scale=0.5,
    )

    assert bundle.dimensions_m == (0.05, 0.03, 0.02)
    assert direct.dimensions_m == bundle.dimensions_m
    assert str((directory / "source" / "textures" / "surface.png").resolve()) in (
        bundle.assets_xml
    )
    assert "coacd_collision" not in bundle.body_children_xml
    assert 'pos="0 0 0.01"' in bundle.body_children_xml
    assert bundle.collision_fallback == "box"
    assert bundle.collision_names == ("geom_token_0",)
    assert "collision_fallback='box'" in bundle.body_children_xml
    assert asset_object_dimensions(spec) == bundle.dimensions_m

    xml = f"""
<mujoco>
  <compiler angle="radian"/>
  {bundle.defaults_xml}
  <asset>{bundle.assets_xml}</asset>
  <worldbody>
    <body name="body_token_0" mocap="true">
      {bundle.body_children_xml}
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.ntex == 1
    assert mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "geom_token_0"
    ) >= 0


def test_asset_loader_substitutes_texture_override_without_changing_source_hash(
    tmp_path,
):
    root = tmp_path / "objects"
    directory = _accepted_fixture(root)
    record = load_accepted_asset(directory)
    original_digest = asset_objects._tree_sha256(directory / "source")
    override_dir = root / "OVERRIDES" / record.asset_id
    override_dir.mkdir(parents=True)
    replacement = override_dir / "surface_curated.png"
    Image.new("RGB", (4, 4), (224, 218, 204)).save(replacement)
    (override_dir / "patch.json").write_text(
        json.dumps(
            {
                "original_file": "surface.png",
                "replacement": replacement.name,
                "reason": "fixture trademark pixels",
            }
        ),
        encoding="utf-8",
    )
    spec = {
        "kind": "Token",
        "id": "token_0",
        **asset_spec_fields(record, target_radius=0.025, asset_root=root),
    }

    bundle = emit_asset_object_mjcf(
        spec,
        instance_name="token_0",
        collision_name="geom_token_0",
        asset_root=root,
    )
    emitted_assets = ET.fromstring(f"<asset>{bundle.assets_xml}</asset>")
    emitted_texture = emitted_assets.find("texture").get("file")

    assert emitted_texture == str(replacement.resolve())
    assert str(directory / "source" / "textures" / "surface.png") not in (
        bundle.assets_xml
    )
    assert asset_objects._tree_sha256(directory / "source") == original_digest
    assert bundle.asset.package_sha256 == record.package_sha256
    assert bundle.asset.asset_id == record.asset_id
    model = mujoco.MjModel.from_xml_string(
        f"""
<mujoco>
  <compiler angle="radian"/>
  {bundle.defaults_xml}
  <asset>{bundle.assets_xml}</asset>
  <worldbody><body mocap="true">{bundle.body_children_xml}</body></worldbody>
</mujoco>
"""
    )
    assert model.ntex == 1


@pytest.mark.parametrize(
    ("original_file", "replacement", "error_type", "message"),
    [
        (
            "source/model.xml",
            "surface_curated.png",
            ValueError,
            "does not reference an MJCF texture",
        ),
        (
            "source/textures/surface.png",
            "../surface_curated.png",
            ValueError,
            "replacement must be a safe relative POSIX path",
        ),
        (
            "source/textures/surface.png",
            "missing.png",
            FileNotFoundError,
            "does not exist",
        ),
    ],
)
def test_asset_loader_rejects_invalid_texture_override(
    tmp_path,
    original_file,
    replacement,
    error_type,
    message,
):
    root = tmp_path / "objects"
    directory = _accepted_fixture(root)
    record = load_accepted_asset(directory)
    override_dir = root / "OVERRIDES" / record.asset_id
    override_dir.mkdir(parents=True)
    Image.new("RGB", (4, 4), (224, 218, 204)).save(
        override_dir / "surface_curated.png"
    )
    (override_dir / "patch.json").write_text(
        json.dumps(
            {
                "original_file": original_file,
                "replacement": replacement,
                "reason": "fixture invalid override",
            }
        ),
        encoding="utf-8",
    )
    spec = {
        "kind": "Token",
        "id": "token_0",
        **asset_spec_fields(record, target_radius=0.025, asset_root=root),
    }

    with pytest.raises(error_type, match=message):
        emit_asset_object_mjcf(
            spec,
            instance_name="token_0",
            collision_name="geom_token_0",
            asset_root=root,
        )


def test_asset_loader_rejects_ambiguous_dual_form_texture_override(tmp_path):
    root = tmp_path / "objects"
    directory = _accepted_fixture(root)
    nested_texture = (
        directory / "source" / "textures" / "source" / "textures" / "surface.png"
    )
    nested_texture.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), (20, 40, 180)).save(nested_texture)
    model_path = directory / "source" / "model.xml"
    model_root = ET.parse(model_path).getroot()
    ET.SubElement(
        model_root.find("asset"),
        "texture",
        name="ambiguous_surface",
        type="2d",
        file="source/textures/surface.png",
    )
    ET.ElementTree(model_root).write(model_path, encoding="unicode")
    manifest_path = directory / "asset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["hashes"]["content_sha256"] = asset_objects._tree_sha256(
        directory / "source"
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    record = load_accepted_asset(directory)
    override_dir = root / "OVERRIDES" / record.asset_id
    override_dir.mkdir(parents=True)
    Image.new("RGB", (4, 4), (224, 218, 204)).save(
        override_dir / "surface_curated.png"
    )
    (override_dir / "patch.json").write_text(
        json.dumps(
            {
                "original_file": "source/textures/surface.png",
                "replacement": "surface_curated.png",
                "reason": "ambiguous fixture",
            }
        ),
        encoding="utf-8",
    )
    spec = {
        "kind": "Token",
        "id": "token_0",
        **asset_spec_fields(record, target_radius=0.025, asset_root=root),
    }

    with pytest.raises(ValueError, match="ambiguously references multiple"):
        emit_asset_object_mjcf(
            spec,
            instance_name="token_0",
            collision_name="geom_token_0",
            asset_root=root,
        )


def test_asset_loader_normalizes_invalid_utf8_curation_patch(tmp_path):
    root = tmp_path / "objects"
    directory = _accepted_fixture(root)
    override_dir = root / "OVERRIDES" / directory.name
    override_dir.mkdir(parents=True)
    (override_dir / "patch.json").write_bytes(b"\xff")

    with pytest.raises(ValueError, match="invalid asset curation patch"):
        asset_objects._load_texture_curation_patch(directory)


def test_scissors_emits_convex_collision_meshes_without_synthetic_box():
    asset_ref = "scissors/c67efef1abeb41969eef84c06311fac6"
    record = next(
        asset for asset in accepted_assets() if asset.relative_ref == asset_ref
    )
    spec = {"kind": "Token", "id": "scissors", **asset_spec_fields(record)}
    bundle = emit_asset_object_mjcf(
        spec,
        instance_name="scissors",
        collision_name="geom_scissors",
    )
    emitted = ET.fromstring(f"<root>{bundle.body_children_xml}</root>")
    collision_geoms = [
        geom
        for geom in emitted.iter("geom")
        if geom.get("name") in bundle.collision_names
    ]

    assert bundle.collision_fallback is None
    assert len(bundle.collision_names) == 9
    assert len(collision_geoms) > 1
    assert "geom_scissors" not in bundle.collision_names
    assert all(geom.get("type") == "mesh" for geom in collision_geoms)
    assert all(geom.get("group") == "3" for geom in collision_geoms)
    assert all(geom.get("contype") == "1" for geom in collision_geoms)
    assert all(geom.get("conaffinity") == "1" for geom in collision_geoms)
    assert all(geom.get("mass") == "0" for geom in collision_geoms)
    assert all(geom.get("friction") == "1 0.005 0.0001" for geom in collision_geoms)
    assert all(geom.get("solref") == "0.006 1" for geom in collision_geoms)
    assert all(geom.get("solimp") == "0.97 0.995 0.0005" for geom in collision_geoms)
    assert not any(
        geom.get("type") == "box" and geom.get("group") == "3"
        for geom in emitted.iter("geom")
    )


def test_category_prior_scale_replaces_minimum_workspace_clamp(tmp_path):
    root = tmp_path / "objects"
    record = load_accepted_asset(_accepted_fixture(root))

    natural = asset_spec_fields(record, asset_root=root)
    small = asset_spec_fields(
        replace(
            record,
            bbox_min_m=(-0.005, -0.010, -0.005),
            bbox_max_m=(0.005, 0.010, 0.005),
        ),
        asset_root=root,
    )
    large = asset_spec_fields(
        replace(
            record,
            bbox_min_m=(-0.100, -0.050, -0.025),
            bbox_max_m=(0.100, 0.050, 0.025),
        ),
        asset_root=root,
    )

    assert natural["asset_scale"] == 1.0
    assert natural["asset_scale_policy"] == "natural"
    assert natural["asset_mass_kg"] == pytest.approx(0.300)
    assert math.isclose(small["asset_scale"], 0.095 / 0.020)
    assert small["asset_scale_policy"] == "category_prior"
    assert small["asset_mass_kg"] == pytest.approx(0.300)
    assert math.isclose(large["asset_scale"], 0.095 / 0.200)
    assert large["asset_scale_policy"] == "category_prior"
    assert math.isclose(
        max(asset_object_dimensions({**small, "kind": "Token"})[:2]),
        0.095,
    )
    assert math.isclose(
        max(asset_object_dimensions({**large, "kind": "Token"})[:2]),
        0.095,
    )
    tampered = {"kind": "Token", "id": "token_0", **natural}
    tampered["asset_scale"] = 0.5
    with pytest.raises(ValueError, match="does not match accepted mesh"):
        emit_asset_object_mjcf(
            tampered,
            instance_name="token_0",
            collision_name="geom_token_0",
            asset_root=root,
        )


def test_custom_asset_root_survives_scene_roundtrip_without_default_lookup(
    tmp_path, monkeypatch
):
    root = tmp_path / "custom" / "objects"
    directory = _accepted_fixture(root)
    record = load_accepted_asset(directory)
    spec = {
        "kind": "Token",
        "id": "token_0",
        **asset_spec_fields(record, target_radius=0.025, asset_root=root),
    }
    scene = Scene(
        parts=[(spec, {"xy": [0.0, 0.0], "yaw": 0.0})],
        camera={
            "name": "test",
            "pos": [0.3, -0.4, 0.4],
            "xyaxes": [0.8, 0.6, 0.0, -0.3, 0.4, 0.86],
            "resolution": [64, 48],
        },
    )
    restored = Scene.from_dict(scene.to_dict())
    restored_spec = restored.parts[0][0]
    assert restored_spec["asset_root"] == str(root.resolve())

    # A different process default must not reinterpret the relative asset_ref.
    monkeypatch.setattr(
        asset_objects, "DEFAULT_ASSET_ROOT", tmp_path / "wrong" / "objects"
    )
    bundle = emit_asset_object_mjcf(
        restored_spec,
        instance_name="token_0",
        collision_name="geom_token_0",
    )
    assert str(directory.resolve()) in bundle.assets_xml


def test_asset_discovery_requires_explicit_accepted_manifest(tmp_path):
    root = tmp_path / "objects"
    directory = _accepted_fixture(root)
    invalid = root / "eraser" / ("b" * 32)
    invalid.mkdir(parents=True)
    (invalid / "asset.json").write_text("{}", encoding="utf-8")

    found = accepted_assets(root)
    assert [asset.directory for asset in found] == [directory.resolve()]


def test_sizing_v2_real_asset_regressions():
    assets = {(asset.category, asset.asset_id): asset for asset in accepted_assets()}
    assert set(CATEGORY_SIZE_PRIORS) == {asset.category for asset in assets.values()}

    banana = next(asset for asset in assets.values() if asset.category == "banana")
    banana_spec = asset_spec_fields(banana)
    assert max(asset_object_dimensions(banana_spec)[:2]) == pytest.approx(0.190)
    assert banana_spec["asset_mass_kg"] == pytest.approx(0.120)
    assert banana_spec["asset_scale_policy"] == "category_prior"

    yawed_dice = assets[("dice", "41b59c9f0b11464398f6ae34e51c5f3d")]
    dice_spec = asset_spec_fields(yawed_dice)
    canonical_unscaled = max(
        float(right) - float(left)
        for left, right in zip(
            dice_spec["asset_bbox_m"]["min"][:2],
            dice_spec["asset_bbox_m"]["max"][:2],
        )
    )
    manifest_aabb = max(yawed_dice.dimensions_m[:2])
    assert manifest_aabb / canonical_unscaled == pytest.approx(math.sqrt(2.0), rel=2e-3)
    assert abs(float(dice_spec["asset_canonical_yaw"])) == pytest.approx(
        math.pi / 4.0, abs=2e-4
    )
    assert max(asset_object_dimensions(dice_spec)[:2]) == pytest.approx(0.016)
    assert dice_spec["asset_mass_kg"] == pytest.approx(0.004)
    assert dice_spec["asset_scale_policy"] == "category_prior"
    dice_grasp = grasp_pose_for_object(
        {"kind": "Token", **dice_spec}, {"xy": [0.0, 0.0], "yaw": 0.0}
    )
    assert dice_grasp["minor_extent"] == pytest.approx(0.016)

    book = next(asset for asset in assets.values() if asset.category == "book")
    book_spec = asset_spec_fields(book)
    assert max(asset_object_dimensions(book_spec)[:2]) == pytest.approx(
        WORKSPACE_PRINCIPAL_CAP_M
    )
    assert book_spec["asset_scale_policy"] == "workspace_capped"
    assert book_spec["asset_mass_kg"] == pytest.approx(
        0.400 * (WORKSPACE_PRINCIPAL_CAP_M / 0.230) ** 3
    )


def _realistic_xy_bounds(
    spec: dict[str, object], pose: dict[str, object]
) -> tuple[float, float, float, float]:
    bbox = spec["asset_bbox_m"]
    assert isinstance(bbox, dict)
    scale = float(spec["asset_scale"])
    low = [float(value) * scale for value in bbox["min"][:2]]
    high = [float(value) * scale for value in bbox["max"][:2]]
    xy = pose["xy"]
    yaw = float(pose["yaw"])
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    corners = [
        (
            cosine * x - sine * y + float(xy[0]),
            sine * x + cosine * y + float(xy[1]),
        )
        for x in (low[0], high[0])
        for y in (low[1], high[1])
    ]
    xs = [value[0] for value in corners]
    ys = [value[1] for value in corners]
    return min(xs), max(xs), min(ys), max(ys)

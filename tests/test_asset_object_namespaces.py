from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from vifbench.envs import asset_objects
from vifbench.envs.asset_objects import (
    asset_spec_fields,
    emit_asset_object_mjcf,
    load_accepted_asset,
)


def _accepted_asset_with_defaults(root: Path) -> Path:
    asset_id = "a" * 32
    directory = root / "mug" / asset_id
    source = directory / "source"
    source.mkdir(parents=True)
    (source / "model.xml").write_text(
        """
<mujoco model="namespace_fixture">
  <compiler angle="radian"/>
  <default>
    <geom friction="0.8 0.004 0.0001"/>
    <site rgba="1 0 0 1"/>
    <default class="detail">
      <geom solref="0.01 1"/>
      <site size="0.001"/>
    </default>
  </default>
  <worldbody>
    <body name="object">
      <!-- Deliberately collides with the future namespaced default class. -->
      <geom name="vif_asset_instance_source_default" class="detail" type="box"
            size="0.05 0.03 0.02"/>
      <site name="marker" class="detail" pos="0 0 0.02"/>
    </body>
  </worldbody>
</mujoco>
""".strip(),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "accepted": True,
        "asset_id": asset_id,
        "category": "mug",
        "display_name": "namespace fixture",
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
                "min": [-0.05, -0.03, -0.02],
                "max": [0.05, 0.03, 0.02],
            },
            "mass_kg": 0.25,
        },
        "hashes": {
            "package_sha256": hashlib.sha256(b"fixture package").hexdigest(),
            "content_sha256": asset_objects._tree_sha256(source),
        },
    }
    (directory / "asset.json").write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "ASSETS.md").write_text("fixture attribution\n", encoding="utf-8")
    return directory


def test_emitted_default_classes_match_every_body_reference(tmp_path: Path) -> None:
    root = tmp_path / "objects"
    directory = _accepted_asset_with_defaults(root)
    record = load_accepted_asset(directory)
    spec = {
        "kind": "Token",
        "id": "token_0",
        **asset_spec_fields(record, target_radius=0.05, asset_root=root),
    }
    bundle = emit_asset_object_mjcf(
        spec,
        instance_name="instance",
        collision_name="geom_token_0",
        asset_root=root,
    )

    emitted = ET.Element("mujoco")
    emitted.extend(bundle.defaults)
    asset = ET.SubElement(emitted, "asset")
    asset.extend(bundle.assets)
    worldbody = ET.SubElement(emitted, "worldbody")
    consumer_body = ET.SubElement(worldbody, "body", name="token_body")
    bundle.append_body_children_to(consumer_body)

    definitions = {
        element.attrib["class"]
        for element in emitted.iter("default")
        if "class" in element.attrib
    }
    references = {
        reference
        for element in emitted.iter()
        for attribute in ("class", "childclass")
        if element.tag != "default" or attribute != "class"
        if (reference := element.get(attribute)) is not None
    }

    assert references
    assert references <= definitions
    assert "source_default" not in references
    assert "source_default" not in definitions
    assert bundle.body_childclass == "vif_asset_instance_source_default"
    assert next(child for child in consumer_body if child.tag == "body").get(
        "childclass"
    ) == bundle.body_childclass

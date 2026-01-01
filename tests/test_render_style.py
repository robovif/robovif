"""Every tabletop path uses cozy, with visual-only dressing."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.envs import render_style


@pytest.mark.parametrize("wall", ["north", "south", "east"])
@pytest.mark.parametrize("offset", [-0.20, 0.0, 0.20])
@pytest.mark.parametrize("table_top_z", [0.0, 0.8])
def test_picture_clears_seeded_window_in_test_and_robot_coordinates(
    tmp_path, wall, offset, table_top_z,
):
    from vifbench.envs.backdrop import _room_geoms, backdrop_descriptor

    descriptor = backdrop_descriptor(0)
    descriptor["window"].update(wall=wall, offset=offset)
    root = ET.fromstring("<mujoco><asset/><worldbody/></mujoco>")
    world, asset = root.find("worldbody"), root.find("asset")
    for geom in _room_geoms(descriptor, "vif_backdrop", table_top_z):
        world.append(ET.fromstring(geom.xml()))
    if table_top_z == 0.0:
        root = ET.fromstring(render_style.style_tabletop_xml(
            ET.tostring(root, encoding="unicode"), camera_pos=[-1, -1, 1],
            work_dir=tmp_path,
        ))
        world = root.find("worldbody")
    else:
        arena = SimpleNamespace(root=root, worldbody=world, asset=asset)
        render_style.apply_render_style_xml(
            arena, camera_pos=[-1, -1, 1], work_dir=tmp_path,
            table_top_z=table_top_z,
        )

    frame = world.find("geom[@name='vif_style_frame']")
    position = np.fromstring(frame.get("pos"), sep=" ")
    x = (0.70 if offset in (-0.20, 0.0) else -0.38) if wall == "south" else -0.34
    assert position == pytest.approx([x, -1.318, table_top_z - 0.30])
    if wall == "south":
        # Include the full sill and the projection margin, not just the casing.
        assert abs(position[0] - offset) >= 0.15 + 0.38 + 0.05 - 1e-12
    for geom in world.findall("geom"):
        if (geom.get("name") or "").startswith("vif_style_frame"):
            assert geom.get("contype") == geom.get("conaffinity") == "0"
            assert geom.get("group") == "1"
    assert world.find(".//joint") is None


def test_picture_keeps_original_position_without_a_window():
    world, asset = ET.Element("worldbody"), ET.Element("asset")
    render_style._room_props(world, asset, render_style.COZY)
    assert world.find("geom[@name='vif_style_frame']").get("pos") == "-0.34 -1.318 0.5"


def _canon(value):
    return json.dumps(value, sort_keys=True, default=lambda o: np.asarray(o).tolist())


def _oracle_rollout(scene, script):
    from vifbench.envs.robot import RobotTabletopEnv

    env = RobotTabletopEnv(seed=0)
    try:
        env.reset(scene)
        frame = env.render()
        for action in script:
            env.step({"goto": action["goto"]} if "goto" in action else {"touch": True})
        model = env._backend.sim.model._model
        return {
            "frame": np.asarray(frame).copy(),
            "trajectory": _canon(env.trajectory.to_dict()),
            "state": _canon(env.state()),
            "qpos": np.asarray(env._backend.sim.data._data.qpos).copy(),
            "model": model,
        }
    finally:
        env.close()


def test_cozy_repeat_is_deterministic_and_added_artwork_is_visual_only():
    pytest.importorskip("robosuite")
    import mujoco

    from vifbench.families.touch_in_order import generate_test_case
    from vifbench.families.touch_in_order.generator import script_for_order

    task = generate_test_case(9, "a3.b1.c3.d2").tasks[0]
    scene = task.test_scene
    script = script_for_order(scene, list(task.mission["order"]))
    first = _oracle_rollout(scene, script)
    cozy = _oracle_rollout(scene, script)

    assert cozy["trajectory"] == first["trajectory"]
    assert cozy["state"] == first["state"]
    assert np.array_equal(cozy["qpos"], first["qpos"])
    assert np.array_equal(cozy["frame"], first["frame"])

    model = cozy["model"]
    for i in range(model.ngeom):  # everything the preset adds is non-colliding
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name.startswith("vif_style_"):
            assert model.geom_contype[i] == 0 and model.geom_conaffinity[i] == 0, name


def test_cozy_paints_the_robot_mount_without_matching_family_mounting_parts():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="fixed_mount0_pedestal"><geom name="pedestal_visual"
        type="box" size=".01 .01 .01" group="1" contype="0" conaffinity="0"/></body>
      <body name="vif_part_bolt_mounting_feet"><geom name="vif_part_bolt_mounting_feet_0"
        type="box" size=".01 .01 .01" group="1" rgba=".2 .3 .4 1"/></body>
    </worldbody></mujoco>""")
    before = model.geom_rgba[1].copy()
    render_style.apply_render_style(model)
    assert model.geom_rgba[0] == pytest.approx(render_style.COZY["pedestal_rgba"])
    assert np.array_equal(model.geom_rgba[1], before)

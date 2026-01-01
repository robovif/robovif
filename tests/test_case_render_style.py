"""All cursor scenes use the shared cozy artwork."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from assetgen.parts import Token
from vifbench.core.scene import Scene
from vifbench.envs import render_style, tabletop


def _scene():
    table = {"size": [0.24, 0.20, 0.008], "mode": "gripper", "receptacles": [],
             "start_marker": [-0.16, -0.12]}
    return Scene(parts=[(Token(sides=6, radius=0.02, material="alu").spec(),
                         {"xy": [0.0, 0.0], "yaw": 0.0})],
                 table=table,
                 camera={"pos": [0.0, -0.42, 0.45], "xyaxes": [1, 0, 0, 0, 0.731, 0.682],
                         "resolution": [96, 80], "fovy": 45.0},
                 seed=0)


def test_cozy_xml_keeps_original_window_hidden_and_binds_existing_texture():
    root = ET.fromstring(tabletop.build_mj_scene(_scene()))
    material = root.find("asset/material[@name='tabletop_surface_material']")
    assert material is not None
    assert root.find(f"asset/texture[@name='{material.get('texture')}']") is not None
    assert root.find("worldbody/body[@name='vif_style_window']") is not None
    windows = [geom for geom in root.findall("worldbody/geom")
               if (geom.get("name") or "").startswith("vif_backdrop_window")
               and geom.get("name") != "vif_backdrop_window_sill"]
    assert windows
    assert all(geom.get("rgba") == "0 0 0 0" for geom in windows)
    rug = root.find("worldbody/geom[@name='vif_style_rug']")
    assert rug is not None
    assert float(rug.get("pos").split()[2]) == pytest.approx(-0.8 + 0.003)


def test_test_and_demo_cozy_are_repeatable():
    scene = _scene()
    script = [{"goto": [-0.16, -0.12], "t": 0.0},
              {"goto": [0.0, 0.0], "t": 0.15}]
    test_cozy = tabletop.render_test_image(scene, supersample=1)
    demo_cozy = tabletop.render_demo_video(scene, script, demonstrator="a3", fps=2,
                                           supersample=1, goal_image_only=True)
    assert np.array_equal(test_cozy, tabletop.render_test_image(scene, supersample=1))
    assert np.array_equal(demo_cozy, tabletop.render_demo_video(
        scene, script, demonstrator="a3", fps=2, supersample=1, goal_image_only=True))


def test_compiled_hook_applies_wall_emission_and_flat_sky():
    mujoco = pytest.importorskip("mujoco")
    scene = _scene()
    model = mujoco.MjModel.from_xml_string(tabletop.build_mj_scene(scene))
    tabletop._apply_tabletop_render_style(model)
    walls = [i for i in range(model.ngeom)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("vif_backdrop_room_")
             and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").endswith("_wall")]
    assert walls
    for geom in walls:
        material = model.geom_matid[geom]
        assert material >= 0
        assert model.mat_emission[material] == pytest.approx(render_style.COZY["wall_emission"])
        assert np.all(model.mat_texid[material] == -1)
    expected = np.round(np.asarray(render_style.COZY["sky_rgb"]) * 255).astype(np.uint8)
    for texture in range(model.ntex):
        if int(model.tex_type[texture]) != int(mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            continue
        size = int(model.tex_width[texture] * model.tex_height[texture] * model.tex_nchannel[texture])
        address = int(model.tex_adr[texture])
        pixels = model.tex_data[address:address + size].reshape(-1, int(model.tex_nchannel[texture]))
        assert np.all(pixels[:, :3] == expected)

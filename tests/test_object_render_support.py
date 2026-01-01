"""A3 placed-object support semantics; run on a simulator machine with render checks."""

import copy
import math

import mujoco
import numpy as np
import pytest

from vifbench.core.scene import Scene
from vifbench.envs import tabletop
from vifbench.envs.receptacle_geometry import receptacle_rest_height


STYLES = [
    {"kind": "ceramic_plate", "body_rgb": [238, 235, 224], "well_height": 0.008,
     "rim_height": 0.010, "rim_width": 0.005, "radius_margin": 0.010,
     "minimum_radius": 0.045, "release_clearance": 0.004, "friction": [0.9, 0.005, 0.0001]},
    {"kind": "fabric_placemat", "body_rgb": [118, 112, 101], "shape": "disc",
     "thickness": 0.003, "border_width": 0.004, "radius_margin": 0.008,
     "minimum_radius": 0.040, "friction": [2.0, 0.01, 0.0001]},
]


def _scene_and_script(style):
    scene = Scene(parts=[
        ({"id": "object_0", "kind": "Token"}, {"xy": [-0.1, 0], "yaw": 0.7}),
        ({"id": "object_1", "kind": "Token"}, {"xy": [0.2, 0.1], "z": 0.017, "yaw": 0}),
    ], table={"start_marker": [-0.1, 0], "mode": "suction",
              "receptacle_geometry_style": copy.deepcopy(style),
              "receptacles": [{"id": "slot_0", "xy": [0.1, 0], "z": 0.02}]},
        mujoco_version="3.3.2")
    script = [
        {"goto": [-0.1, 0], "t": 0},
        {"pick": True, "obj_id": "object_0", "t": 1},
        {"goto": [0.1, 0], "t": 2},
        {"place": True, "receptacle_id": "slot_0", "t": 3},
        {"goto": [0.1, 0], "t": 4},
        {"pick": True, "obj_id": "object_0", "t": 5},
        {"goto": [0.2, 0], "t": 6},
        {"place": True, "t": 7},
    ]
    return scene, script


@pytest.mark.parametrize("style,rest", [(STYLES[0], 0.008), (STYLES[1], 0.003)])
def test_only_completed_slot_placements_receive_nominal_rest_height(style, rest):
    scene, script = _scene_and_script(style)
    for time in (0.0, 1.5, 2.0, 3.0, 5.001, 6.5, 7.001):
        poses = tabletop._script_obj_poses(scene, script, time)
        assert poses["object_0"]["z"] == 0.0
        assert poses["object_1"]["z"] == 0.017
        assert poses["object_0"]["yaw"] == 0.7
    for time in (3.001, 4.5, 5.0):
        assert tabletop._script_obj_poses(scene, script, time)["object_0"]["z"] == pytest.approx(0.02 + rest)
    assert tabletop._script_obj_positions(scene, script, 1.5)["object_0"] == pytest.approx([0, 0])
    assert tabletop._script_obj_positions(scene, script, 3.001)["object_0"] == pytest.approx([0.1, 0])
    assert tabletop._script_obj_positions(scene, script, 7.001)["object_0"] == pytest.approx([0.2, 0])


def test_missing_slot_or_style_keeps_authored_elevation():
    scene, script = _scene_and_script(STYLES[0])
    no_slot = copy.deepcopy(script)
    no_slot[3]["receptacle_id"] = "not_a_slot"
    assert tabletop._script_obj_poses(scene, no_slot, 3.001)["object_0"]["z"] == 0
    no_style = Scene.from_dict(scene.to_dict())
    no_style.table.pop("receptacle_geometry_style")
    assert tabletop._script_obj_poses(no_style, script, 3.001)["object_0"]["z"] == 0

"""Spec / cursor path: a touch counts by the toy's shape, as on the robot execution_backend."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vifbench.envs.tabletop import SpecTabletopEnv, footprint_radius
from vifbench.envs.touch_toys import (
    toy_touch_hits,
    toy_touch_part,
    toy_touch_shapes,
)
from vifbench.families.touch_in_order import generate_test_case


def _mainline_scene(monkeypatch, seed: int = 10000):
    monkeypatch.setenv("VIF_TOUCH_SPLIT", "train")
    return generate_test_case(seed, "a1.b1.c1.d2").test_scene


def _boundary(shapes, centre, theta):
    """Outermost press distance along theta that still reaches the toy."""
    u = np.array([math.cos(theta), math.sin(theta)])
    lo, hi = 0.0, 0.2
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if toy_touch_hits(shapes, centre + mid * u):
            lo = mid
        else:
            hi = mid
    return lo, u


def _spec_touch(scene, xy) -> str | None:
    env = SpecTabletopEnv()
    env.reset(scene)
    env.step({"goto": [float(v) for v in xy]})
    env.step({"touch": True})
    return env.trajectory.events[-1]["part_id"]


def test_part_centres_touch_their_own_toy(monkeypatch) -> None:
    scene = _mainline_scene(monkeypatch)
    shapes = toy_touch_shapes(scene)
    for spec, pose in scene.parts:
        assert toy_touch_part(scene, pose["xy"], shapes) == spec["id"]


def test_spec_env_judges_by_toy_shape_not_part_footprint(monkeypatch) -> None:
    scene = _mainline_scene(monkeypatch)
    shapes = toy_touch_shapes(scene)
    beyond_footprint = 0
    for spec, pose in scene.parts:
        pid = str(spec["id"])
        centre = np.asarray(pose["xy"], float)
        for k in range(8):
            edge, u = _boundary(shapes[pid], centre, 2.0 * math.pi * k / 8.0)
            inside = centre + (edge - 0.002) * u
            outside = centre + (edge + 0.002) * u
            assert _spec_touch(scene, inside) == pid
            beyond_footprint += edge - 0.002 > footprint_radius(spec)  # the old rule missed it
            if not any(toy_touch_hits(shapes[o], outside) for o in shapes if o != pid):
                assert _spec_touch(scene, outside) is None
    assert beyond_footprint > 0


def test_finger_footprint_is_wider_along_world_y(monkeypatch) -> None:
    # the finger pair spreads along world y (robot.TOUCH_TOOL_YAW): a press
    # reaches a toy from farther away along y than along x
    scene = _mainline_scene(monkeypatch)
    shapes = toy_touch_shapes(scene)
    spec, pose = scene.parts[0]
    centre = np.asarray(pose["xy"], float)
    disk = [{"kind": "disk", "c": centre, "r": 0.02}]
    along_x, _ = _boundary(disk, centre, 0.0)
    along_y, _ = _boundary(disk, centre, math.pi / 2.0)
    assert along_x == pytest.approx(0.028, abs=1e-6)
    assert along_y == pytest.approx(0.040, abs=1e-6)
    assert toy_touch_part(scene, centre, shapes) == spec["id"]


def test_toy_shapes_follow_the_robot_camera_yaw(monkeypatch) -> None:
    from vifbench.envs.touch_toys import _robot_camera_position

    scene = _mainline_scene(monkeypatch)
    default = toy_touch_shapes(scene)
    explicit = toy_touch_shapes(scene, _robot_camera_position(scene))
    assert default.keys() == explicit.keys()
    for pid in default:
        for a, b in zip(default[pid], explicit[pid]):
            assert a["kind"] == b["kind"]


def test_non_toy_scenes_keep_the_footprint_rule() -> None:
    from vifbench.core.scene import Scene

    env = SpecTabletopEnv()
    # a tv_remote / fastener / organize scene is not a toy scene: footprint rule
    scene = Scene(parts=[({"id":"token", "kind":"Token"}, {"xy":[0,0],"yaw":0})])
    env.reset(scene)
    assert env._toy_touch_shapes is None


@pytest.mark.remote_mujoco
def test_toy_shapes_match_the_robot_collision_geoms(monkeypatch) -> None:
    import mujoco

    from vifbench.envs.robot import RobotTabletopEnv

    scene = _mainline_scene(monkeypatch)
    shapes = toy_touch_shapes(scene)
    env = RobotTabletopEnv(seed=int(scene.seed))
    try:
        env.reset(scene)
        model = env._backend.sim.model._model
        data = env._backend.sim.data._data
        found = 0
        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if not name.startswith("vif_toycol_"):
                continue
            _, _, index, k, pid = name.split("_", 4)
            shape = shapes[pid][int(k)]
            centre = shape["c"] if "c" in shape else 0.5 * (shape["a"] + shape["b"])
            assert np.allclose(data.geom_xpos[gid][:2], centre, atol=1e-6), name
            found += 1
        assert found == sum(len(v) for v in shapes.values())
    finally:
        env.close()


@pytest.mark.remote_mujoco
def test_robot_presses_agree_with_the_spec_judgement(monkeypatch) -> None:
    """Legacy vertical edge probes agree with the calibrated spec footprint."""
    from vifbench.envs.robot import RobotTabletopEnv

    scene = _mainline_scene(monkeypatch)
    shapes = toy_touch_shapes(scene)
    spec, pose = scene.parts[0]
    pid = str(spec["id"])
    centre = np.asarray(pose["xy"], float)
    points = []
    for theta in (0.3, 2.4, 4.5):
        edge, u = _boundary(shapes[pid], centre, theta)
        points += [centre + (edge - 0.012) * u, centre + (edge + 0.020) * u]
    # Arbitrary edge probes exercise the retained semantic controller. Planned
    # presses choose a checked top support instead of sweeping into an edge.
    env = RobotTabletopEnv(seed=int(scene.seed), motion_solver=False)
    env.lazy_policy_frames = True
    try:
        env.reset(scene)
        for xy in points:
            count = len(env.trajectory.events)
            env.step({"goto": xy.tolist()})
            env.step({"touch": True})
            touches = [e for e in env.trajectory.events[count:] if e.get("kind") == "touch"]
            robot = touches[-1]["part_id"] if touches else None
            assert robot == toy_touch_part(scene, xy, shapes), (xy, robot)
    finally:
        env.close()

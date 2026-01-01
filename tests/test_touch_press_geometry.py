"""Native geometry regressions for top presses; run on a simulator machine."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.remote_mujoco


@pytest.fixture
def native_press(monkeypatch):
    from vifbench.envs.robot import RobotTabletopEnv, TABLE_TOP_Z
    from vifbench.envs.touch_toys import toy_tops
    from vifbench.families.touch_in_order import generate_test_case
    monkeypatch.setenv("VIF_TOUCH_SPLIT", "heldout_scene")
    case = generate_test_case(11029, "a1.b1.c2.d2")
    env = RobotTabletopEnv(seed=int(case.test_scene.seed), supersample=1, motion_solver=True)
    env.lazy_policy_frames = True
    env.reset(case.test_scene)
    xy = next(part["pose"]["xy"] for part in env.state()["parts"] if part["id"] == "p1")
    geoms = tuple(g for g, part in env._backend.vif_part_geom_ids.items()
                  if part == "p1" and (env.sim.model.geom_contype[g] or env.sim.model.geom_conaffinity[g]))
    try:
        yield env, xy, TABLE_TOP_Z + toy_tops(env.scene)["p1"], geoms
    finally:
        env.close()


def query(fixture, **kwargs):
    from vifbench.families.touch_in_order.oracle import TouchInOrderOracle
    env, xy, top, geoms = fixture
    diagnostics = {}
    point = TouchInOrderOracle._contact_pose(env, xy, top, env._tool_target_matrix,
        geoms, diagnostics=diagnostics, **kwargs)
    return point, diagnostics


def test_native_duck_top_contact_is_vertical_without_mutating_live_state(native_press):
    env, xy, _, _ = native_press
    before = np.asarray(env.sim.data.qpos).copy()
    time = float(env.sim.data.time)
    point, diagnostic = query(native_press)
    assert diagnostic["chosen"]["minimum_downward_normal_alignment"] >= .95
    assert 0. < diagnostic["chosen"]["positive_distance_m"] <= .00075
    # The native upper component is beside the drawing origin. The test
    # proves selection uses collision geometry rather than that origin.
    assert np.linalg.norm(point[:2] - xy) > .01
    np.testing.assert_array_equal(before, np.asarray(env.sim.data.qpos))
    assert time == float(env.sim.data.time)


def test_native_preloaded_press_keeps_absolute_rest_reference(native_press):
    import mujoco
    env, _, _, _ = native_press
    rest, _ = query(native_press)
    address, travel = env._toy_slides["p1"]
    env.sim.data.qpos[address] = -.4 * travel
    mujoco.mj_forward(env.sim.model._model, env.sim.data._data)
    loaded, diagnostics = query(native_press)
    np.testing.assert_allclose(diagnostics["spring_axis_world"], [0., 0., 1.], atol=1e-8)
    assert np.linalg.norm(loaded - rest) <= .0004
    assert diagnostics["spring_displacement_m"] == pytest.approx(-.4 * travel)


def test_contact_search_retries_rejected_plan_and_bounds_exhaustion(native_press):
    from vifbench.motion import MotionPlanningError
    attempted = []
    def reject_first(point, record):
        attempted.append(point.copy())
        if len(attempted) == 1:
            raise MotionPlanningError("deliberately blocked candidate")
    _, diagnostics = query(native_press, accept_candidate=reject_first)
    assert len(attempted) == 2
    assert diagnostics["candidates_checked"][0]["error"] == "deliberately blocked candidate"
    def reject_all(point, record):
        raise MotionPlanningError("deliberately blocked every candidate")
    with pytest.raises(MotionPlanningError, match="no reachable vertical top contact"):
        query(native_press, accept_candidate=reject_all)


def test_actual_shared_plan_retains_vertical_contact_witness(native_press):
    from vifbench.motion import MotionSolver, KeyPose
    from vifbench.families.touch_in_order.oracle import TouchInOrderOracle
    env, _, _, geoms = native_press
    plans = []
    def prepare(surface, record):
        press = surface.copy()
        press[2] -= .70 * env._toy_slides["p1"][1]
        rotation = env._tool_target_matrix
        plan = MotionSolver().plan(env, [KeyPose([*surface[:2], env.hover_z], rotation),
            KeyPose(press, rotation, stop=True, approach="line", exclude_geoms=geoms, contact=True)])
        TouchInOrderOracle._check_planned_contact(env, plan, surface, geoms)
        plans.append(plan)
    query(native_press, accept_candidate=prepare)
    assert len(plans) == 1
    assert plans[0].diagnostics["planned_press_witness"]["minimum_downward_normal_alignment"] >= .95

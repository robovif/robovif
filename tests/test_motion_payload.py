"""Physical payload snapshots and swept-clearance contracts (CI only)."""
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.motion.payload import capture_payload, grasped_free_bodies, planning_payloads


@pytest.fixture
def payload_env():
    import mujoco
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="tool_body" pos=".2 .1 .3"><site name="tool"/></body>
      <body name="payload" pos=".24 .1 .3"><freejoint/>
        <geom name="cargo" size=".02"/>
        <body name="cargo_child" pos=".01 0 0"><geom name="child" size=".01"/></body>
      </body>
      <body name="fixed" pos=".4 0 0"><geom name="fixed_col" size=".02"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    env = SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model, data=data)),
        _motion_setpoint=SimpleNamespace(_grip_closing=True),
        _obj_body_ids={"cargo": model.body("payload").id, "fixed": model.body("fixed").id},
        _contact_sides=lambda object_id: {"left", "right"},
        _arm_kinematics=lambda: (model, mujoco.MjData(model), [], [], [], model.site("tool").id))
    return env


def test_payload_capture_is_measured_rigid_transform_and_never_attaches(payload_env):
    env = payload_env
    before = env._backend.sim.data.qpos.copy()
    payload = capture_payload(env, "cargo")
    np.testing.assert_allclose(payload.tool_to_body_position, [.04, 0., 0.], atol=1e-15)
    np.testing.assert_array_equal(payload.tool_to_body_rotation, np.eye(3))
    assert set(payload.geom_ids) == {env._backend.sim.model.geom(name).id for name in ("cargo", "child")}
    assert not payload.tool_to_body_position.flags.writeable
    np.testing.assert_array_equal(env._backend.sim.data.qpos, before)


def test_payload_identity_requires_live_bilateral_free_body_and_closing_history(payload_env):
    env = payload_env
    assert grasped_free_bodies(env) == {"cargo": env._obj_body_ids["cargo"]}
    with pytest.raises(ValueError, match="bilateral free-body"):
        capture_payload(env, "fixed")
    env._held_obj = "cargo"  # A semantic label cannot replace physical support.
    env._contact_sides = lambda object_id: {"left"}
    with pytest.raises(ValueError, match="bilateral free-body"):
        capture_payload(env, "cargo")
    env._contact_sides = lambda object_id: {"left", "right"}
    env._motion_setpoint._grip_closing = False
    with pytest.raises(ValueError, match="bilateral free-body"):
        capture_payload(env, "cargo")


def test_explicit_payload_list_cannot_omit_cargo_or_reuse_a_stale_offset(payload_env):
    import mujoco
    env = payload_env
    snapshot = capture_payload(env, "cargo")
    assert planning_payloads(env, [snapshot]) == (snapshot,)
    with pytest.raises(ValueError, match="every actually supported"):
        planning_payloads(env, [])
    env._backend.sim.data.qpos[0] += .002
    mujoco.mj_forward(env._backend.sim.model, env._backend.sim.data)
    with pytest.raises(ValueError, match="stale"):
        planning_payloads(env, [snapshot])


def test_fresh_payload_alias_uses_physical_identity_instead_of_sorted_object_name(payload_env):
    env = payload_env
    env._obj_body_ids["a_alias"] = env._obj_body_ids["cargo"]
    explicit = capture_payload(env, "cargo")
    assert planning_payloads(env)[0].object_id == "a_alias"
    assert planning_payloads(env, [explicit])[0] is explicit


def test_bilateral_support_is_combined_across_aliases_of_same_free_body(payload_env):
    env = payload_env
    env._obj_body_ids["other_alias"] = env._obj_body_ids["cargo"]
    env._contact_sides = lambda name: {"left"} if name == "cargo" else {"right"}
    assert grasped_free_bodies(env) == {"cargo": env._obj_body_ids["cargo"],
                                       "other_alias": env._obj_body_ids["cargo"]}
    assert len(planning_payloads(env)) == 1


@pytest.fixture
def swept_env():
    import mujoco
    bodies = ''.join(f'<body name="robot0_link{i+1}" pos="0 0 .1">'
        f'<joint name="robot0_joint{i+1}" axis="0 0 1" range="-3 3"/>'
        f'<geom name="robot0_link{i+1}_collision" type="sphere" size=".004"/>' for i in range(7))
    model = mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody>' +
        bodies + '<site name="tool"/>' + '</body>' * 7 +
        '<body name="cargo" pos=".12 0 .7"><freejoint/><geom name="cargo_col" type="sphere" size=".02"/></body>'
        '<body name="pedestal" pos="0 .12 .7"><geom name="pedestal_col" type="sphere" size=".02"/></body>'
        '<body name="mover" mocap="true" pos="1 0 .7"><geom name="mover_col" type="sphere" size=".02"/></body>'
        '<body name="twin" pos="2 0 .7"><freejoint/><geom name="twin_col" type="sphere" size=".02"/></body>'
        '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = np.arange(7)
    env = SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model, data=data),
        vif_fingertip_geom_ids=()), _motion_setpoint=SimpleNamespace(_grip_closing=True),
        _obj_body_ids={"cargo": model.body("cargo").id}, _contact_sides=lambda object_id: {"left", "right"},
        _arm_kinematics=lambda: (model, mujoco.MjData(model), ids, ids, model.jnt_range[:7].copy(), model.site("tool").id))
    return env


def test_carried_payload_sweep_detects_world_parent_obstacle_without_live_attachment(swept_env):
    from vifbench.motion import IKSolver
    env = swept_env
    ik = IKSolver(env)
    q = np.zeros(7)
    turn = q.copy()
    turn[0] = np.pi / 2
    assert ik.clearance(turn)[0]  # The arm alone clears the pedestal.
    before = env._backend.sim.data.qpos.copy()
    ik.set_payloads(planning_payloads(env))
    assert ik.payload_motion(q, turn) > .16
    cargo, obstacle = (ik.model.geom(name).id for name in ("cargo_col", "pedestal_col"))
    pair = tuple(sorted((cargo, obstacle)))
    assert pair in ik.collision_pair_caps()
    assert ik.clearance(q)[0]
    valid, gap, witness = ik.clearance(turn)
    assert not valid and witness == pair and gap < 0.
    np.testing.assert_array_equal(env._backend.sim.data.qpos, before)
    # Removing the snapshot clears the cached sweep policy on the next plan.
    ik.set_payloads(())
    assert ik.clearance(turn)[0]


def test_payload_contact_exclusion_is_scoped_and_runtime_actual_cap_is_strict(swept_env):
    from vifbench.motion import IKSolver, MotionPlanningError, MotionSolver
    env = swept_env
    ik = IKSolver(env)
    ik.set_payloads(planning_payloads(env))
    obstacle = ik.model.geom("pedestal_col").id
    cargo = ik.model.geom("cargo_col").id
    pair = tuple(sorted((cargo, obstacle)))
    assert ik.collision_pair_caps()[pair] == .01
    assert ik.collision_pair_caps([obstacle])[pair] == -.001
    # An actual 1.2mm cargo/pedestal contact fails the same public-tick
    # validator even when the arm itself has no penetrating contact.
    solver = MotionSolver()
    solver._ik = lambda *args: SimpleNamespace(runtime_metrics=lambda before: {
        "tool_step_m": 0., "arm_scene_penetration_m": 0.,
        "payload_scene_penetration_m": .0012})
    diagnostics = {}
    with pytest.raises(MotionPlanningError, match="payload/scene"):
        solver.validate_tick(env, np.zeros(3), diagnostics)
    assert diagnostics["maximum_payload_scene_penetration_m"] == .0012


def test_runtime_payload_depth_uses_actual_native_contacts_and_ignores_semantic_label(swept_env):
    import mujoco
    from vifbench.motion import IKSolver, MotionPlanningError, MotionSolver
    env = swept_env
    ik = IKSolver(env)
    data = env._backend.sim.data
    payload = capture_payload(env, "cargo")
    env._eef_pos = lambda: data.site_xpos[ik.site_id].copy()
    ik.runtime_metrics()  # Observe bilateral acquisition without any plan.
    data.qpos[payload.qpos_address:payload.qpos_address + 3] = [0., .1588, .7]
    mujoco.mj_forward(ik.model, data)
    env._held_obj = None
    # Simulate impact having broken one jaw's support before validation.
    env._contact_sides = lambda object_id: {"left"}
    ik.set_payloads(())  # Even an intervening unexecuted plan cannot erase it.
    metrics = ik.runtime_metrics()
    assert metrics["arm_scene_penetration_m"] == 0.
    assert metrics["payload_scene_penetration_m"] == pytest.approx(.0012, abs=1e-12)
    solver = MotionSolver()
    solver._ik = lambda *args: ik
    with pytest.raises(MotionPlanningError, match="payload/scene"):
        solver.validate_tick(env, env._eef_pos(), {})


def test_execute_rejects_cargo_slip_before_any_public_step(swept_env):
    import mujoco
    from vifbench.motion import IKSolver, MotionPlan, MotionPlanningError, MotionSolver
    env = swept_env
    ik = IKSolver(env)
    payload = capture_payload(env, "cargo")
    plan = MotionPlan([], start_q=ik.current_q(), payloads=(payload,), model_identity=id(ik.model))
    env._backend.sim.data.qpos[payload.qpos_address] += .002
    mujoco.mj_forward(ik.model, env._backend.sim.data)
    solver = MotionSolver()
    solver._ik = lambda *args: ik
    env.step = lambda action: pytest.fail("stale cargo plan must not issue an action")
    with pytest.raises(MotionPlanningError, match="payload changed"):
        solver.execute(env, plan)


def test_payload_sweep_uses_current_mocap_obstacle_pose(swept_env):
    import mujoco
    from vifbench.motion import IKSolver
    env = swept_env
    ik = IKSolver(env)
    ik.set_payloads(planning_payloads(env))
    assert ik.clearance(np.zeros(7))[0]
    env._backend.sim.data.mocap_pos[0] = [.12, 0., .7]
    mujoco.mj_forward(ik.model, env._backend.sim.data)
    valid, gap, pair = ik.clearance(np.zeros(7))
    assert not valid and gap < 0.
    assert ik.model.geom("mover_col").id in pair


def test_execute_rejects_changed_collision_scene_before_any_public_step(swept_env):
    from vifbench.motion import IKSolver, MotionPlan, MotionPlanningError, MotionSolver
    env = swept_env
    ik = IKSolver(env)
    ik.set_payloads(planning_payloads(env))
    solver = MotionSolver()
    plan = MotionPlan([], start_q=ik.current_q(), payloads=ik.payloads,
                      model_identity=id(ik.model), scene_state=solver._scene_state(ik))
    env._backend.sim.data.mocap_pos[0] = [.12, 0., .7]
    solver._ik = lambda *args: ik
    env.step = lambda action: pytest.fail("changed collision scene must not issue an action")
    with pytest.raises(MotionPlanningError, match="collision scene changed"):
        solver.execute(env, plan)


def test_runtime_contacts_between_distinct_supported_payload_roots_are_not_internal(swept_env):
    import mujoco
    from vifbench.motion import IKSolver
    env = swept_env
    ik = IKSolver(env)
    ik.set_payloads(planning_payloads(env))
    twin = ik.model.body("twin").id
    env._obj_body_ids["twin"] = twin
    address = int(ik.model.jnt_qposadr[int(ik.model.body_jntadr[twin])])
    data = env._backend.sim.data
    data.qpos[address:address + 3] = [.1588, 0., .7]
    mujoco.mj_forward(ik.model, data)
    env._eef_pos = lambda: data.site_xpos[ik.site_id].copy()
    metrics = ik.runtime_metrics()
    assert metrics["payload_scene_penetration_m"] == pytest.approx(.0012, abs=1e-12)
    assert set(metrics["deepest_payload_contact_pair"]) == {
        ik.model.geom("cargo_col").id, ik.model.geom("twin_col").id}


def test_planning_margin_change_preserves_observed_physical_cargo_history(swept_env):
    import mujoco
    from vifbench.motion import MotionSolver
    env = swept_env
    first = MotionSolver._ik(env, .01)
    data = env._backend.sim.data
    env._eef_pos = lambda: data.site_xpos[first.site_id].copy()
    first.runtime_metrics()
    payload = capture_payload(env, "cargo")
    data.qpos[payload.qpos_address:payload.qpos_address + 3] = [0., .1588, .7]
    mujoco.mj_forward(first.model, data)
    env._contact_sides = lambda name: {"left"}
    replacement = MotionSolver._ik(env, .02)
    assert replacement is not first
    assert replacement.runtime_metrics()["payload_scene_penetration_m"] == pytest.approx(.0012, abs=1e-12)

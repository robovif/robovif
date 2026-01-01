"""Public-action regressions for the shared solver's setpoint dynamics."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vifbench.envs.planned_setpoint import PlannedSetpoint


@pytest.fixture
def controlled_env(monkeypatch):
    """Keep real setpoint/guard code, stub only physical actuation and IK."""
    controller = SimpleNamespace(kp=np.full(6, 300.), kd=np.full(6, 2. * np.sqrt(300.)),
                                 initial_joint=np.zeros(7))
    from types import MethodType
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    from robosuite.controllers.parts.controller import Controller
    controller.run_controller = MethodType(OperationalSpaceController.run_controller, controller)
    controller.set_goal = MethodType(OperationalSpaceController.set_goal, controller)
    controller.update = MethodType(Controller.update, controller)
    controller.interpolator_pos=None;controller.input_ref_frame='world'
    controller.input_type='delta';controller._goal_update_mode='achieved';controller.impedance_mode='fixed'
    controller.input_min=-np.ones(6);controller.input_max=np.ones(6)
    controller.output_max=np.r_[np.full(3,.05),np.full(3,.5)];controller.output_min=-controller.output_max
    data = SimpleNamespace(contact=[], ncon=0,
                           geom_xmat=np.tile(np.eye(3).reshape(1, 9), (16, 1)))
    env = SimpleNamespace(dt=.05, touch=True,
        _eef_pos=lambda: np.zeros(3), _eef_matrix=lambda: np.eye(3),
        _osc_translation_output_max=np.full(3, .05), _orientation_output_max=np.full(3, .5),
        _backend=SimpleNamespace(sim=SimpleNamespace(data=data,model=object()),
            robots=[SimpleNamespace(part_controllers={"right": controller})],
            vif_fingertip_geom_ids={1}))
    env._pose_hold_active = lambda: env.touch
    class IK:
        arm_geoms = {1, 2}
        def __init__(self, env):
            self.references = []
            self.options = []
        def current_q(self):
            return np.zeros(7)
        def solve(self, position, rotation, seed, **kwargs):
            self.references.append(np.asarray(position).copy())
            self.options.append(kwargs.copy())
            return SimpleNamespace(q=np.asarray(seed).copy())
    monkeypatch.setattr("vifbench.motion.IKSolver", IK)
    # These controller-only tests already stub physical sensing/actuation.
    # Native geometry and cached/fresh coherence are exercised separately.
    from vifbench.motion.contact_depth import ContactDepth
    monkeypatch.setattr('vifbench.motion.contact_depth.contact_depth',
        lambda model,data,contact:ContactDepth(max(0.,-contact.dist),max(0.,-contact.dist),max(0.,-contact.dist),True))
    return env


def test_public_posture_ik_preserves_self_collision_checks_during_scene_contact(controlled_env):
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command(np.r_[np.zeros(6), 1.], 7)
    assert setpoint.ik.options[-1]["collision"] is False
    assert setpoint.ik.options[-1]["self_collision"] is True


def _contact(normal, *, depth=.0006, robot_first=True):
    return SimpleNamespace(geom1=1 if robot_first else 10,
        geom2=10 if robot_first else 1, dist=-depth,
        frame=np.r_[normal, np.zeros(6)])


def _net_lead(setpoint,command):
    """World damping-equivalent lead; the position goal has its own cap."""
    env=setpoint.env;c=env._backend.robots[0].part_controllers['right']
    offset=command[:3]*env._osc_translation_output_max
    if c.input_ref_frame=='base':offset=c.origin_ori@offset
    return offset+c._vif_cartesian_velocity*c.kd[:3]/c.kp[:3]


def test_contact_lead_uses_deeper_geometric_observation(controlled_env,monkeypatch):
    from vifbench.motion.contact_depth import ContactDepth
    controlled_env._backend.sim.data.contact=[_contact([1.,0.,0.],depth=.0002)]
    controlled_env._backend.sim.data.ncon=1
    monkeypatch.setattr('vifbench.motion.contact_depth.contact_depth',
        lambda *args:ContactDepth(.0002,.0008,.0008,True))
    setpoint=PlannedSetpoint(controlled_env)
    command=setpoint.command([.004,0.,0.,0.,0.,0.,1.],7)
    assert _net_lead(setpoint,command)[0]==pytest.approx(0.,abs=1e-12)


@pytest.mark.parametrize("axis", np.eye(3))
def test_half_turn_target_produces_nonzero_bounded_rotation_action(controlled_env, axis):
    setpoint = PlannedSetpoint(controlled_env)
    target = Rotation.from_rotvec(np.pi * axis).as_matrix()
    action = setpoint.oracle_action(np.zeros(3), target)
    assert np.linalg.norm(action[3:6]) == pytest.approx(.25)
    assert abs(float(action[3:6] @ axis)) == pytest.approx(.25)
    command = setpoint.command(action, 7)
    assert np.linalg.norm(command[3:6]) > 0.


@pytest.mark.parametrize("aux", [-1., 0., .3, 1.])
def test_touch_unused_auxiliary_channel_keeps_fingers_closed(controlled_env, aux):
    setpoint = PlannedSetpoint(controlled_env)
    command = setpoint.command(np.r_[np.zeros(6), aux], 7)
    assert command[6] == 1.
    controlled_env.touch = False
    command = setpoint.command(np.r_[np.zeros(6), aux], 7)
    assert command[6] == pytest.approx(aux)


@pytest.mark.parametrize("robot_first", [True, False])
def test_contact_feedforward_projection_preserves_reference_within_cap(controlled_env, robot_first):
    normal = np.array([1., 0., 0.]) * (1. if robot_first else -1.)
    controlled_env._backend.sim.data.contact = [_contact(normal, robot_first=robot_first)]
    controlled_env._backend.sim.data.ncon = 1
    setpoint = PlannedSetpoint(controlled_env)
    command = setpoint.command([.004, .001, 0., 0., 0., 0., 1.], 7)
    # Projecting the actuator command must not drag the integrated reference
    # backward by its velocity feedforward term.
    np.testing.assert_allclose(setpoint.pos, [.004, .001, 0.], atol=1e-12)
    np.testing.assert_allclose(setpoint.ik.references[-1], setpoint.pos, atol=0.)
    assert _net_lead(setpoint,command)[0] == pytest.approx(.007)
    assert command[1] > 0.


@pytest.mark.parametrize("reverse", [False, True])
def test_multiple_contact_normals_satisfy_their_intersection(controlled_env, reverse):
    normals = [np.array([1., 0., 0.]), np.array([-.5, np.sqrt(.75), 0.])]
    contacts = [_contact(normal, depth=.0008) for normal in normals]
    controlled_env._backend.sim.data.contact = contacts[::-1] if reverse else contacts
    controlled_env._backend.sim.data.ncon = len(contacts)
    setpoint = PlannedSetpoint(controlled_env)
    command = setpoint.command([0., .01, .001, 0., 0., 0., 1.], 7)
    offset = _net_lead(setpoint,command)
    assert all(float(normal @ offset) <= 1e-7 for normal in normals)
    # Contact limits actuator lead, while the public reference keeps following
    # its recorded path. It must not acquire contact-dependent action pulses.
    np.testing.assert_allclose(setpoint.pos, [0., .01, .001], atol=1e-12)


def test_contact_actuator_limit_keeps_the_integrated_target_and_zero_hold_delta(controlled_env):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.], depth=.0001)], 1
    setpoint = PlannedSetpoint(controlled_env)
    target = np.array([.02, .001, 0.])
    first = setpoint.command(setpoint.oracle_action(target, np.eye(3)), 7)
    np.testing.assert_allclose(setpoint.pos, target, atol=1e-9)
    assert _net_lead(setpoint,first)[0] == pytest.approx(.007)
    hold = setpoint.oracle_action(target, np.eye(3))
    np.testing.assert_allclose(hold[:3], 0., atol=1e-9)
    setpoint.command(hold, 7)
    np.testing.assert_allclose(setpoint.pos, target, atol=1e-9)
    # Contact projection does not replace the shared 10 cm windup guard.
    for _ in range(4):
        setpoint.command([.05, 0., 0., 0., 0., 0., 1.], 7)
    assert np.linalg.norm(setpoint.pos) <= .1 + 1e-12


def test_touch_normal_survives_a_gap_and_clears_at_five_millimetres(controlled_env, monkeypatch):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.], depth=.0002)], 1
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([.02, 0., 0., 0., 0., 0., 1.], 7)
    data.contact, data.ncon = [], 0
    gap = {"distance": .004999}
    monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (gap["distance"], None))
    held = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    assert _net_lead(setpoint,held)[0] == pytest.approx(.007)
    assert setpoint.contact_guard_history_steps == 1
    np.testing.assert_allclose(setpoint.pos, [.02, 0., 0.], atol=1e-12)
    gap["distance"] = .005
    cleared = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    assert _net_lead(setpoint,cleared)[0] == pytest.approx(.02)
    assert not setpoint._recent_touch_contacts


def test_retained_geometric_penetration_does_not_restore_inward_lead(controlled_env, monkeypatch):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.], depth=.0008)], 1
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([.02, 0., 0., 0., 0., 0., 1.], 7)
    data.contact, data.ncon = [], 0
    monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (-.0008, None))
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    assert _net_lead(setpoint,command)[0] <= 1e-7
    np.testing.assert_allclose(setpoint.pos, [.02, 0., 0.], atol=1e-12)


@pytest.fixture
def payload_guard_env(controlled_env):
    import mujoco
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="scene_dummy" type="sphere" size=".01" pos="0 0 -1"/>
      <body name="arm"><joint name="arm_joint"/><geom name="finger" type="sphere" size=".01"/>
        <geom name="palm" type="sphere" size=".01" pos="0 .1 0"/></body>
      <body name="payload" pos="1 0 0"><freejoint/><geom name="payload_geom" type="sphere" size=".01"/>
        <body name="payload_child"><geom name="child_geom" type="sphere" size=".01" pos="0 .1 0"/></body></body>
      <body name="fixed" pos="2 0 0"><geom name="fixed_geom" type="sphere" size=".01"/></body>
      <body name="mocap" mocap="true" pos="3 0 0"><geom name="mocap_geom" type="sphere" size=".01"/></body>
      <body name="other_payload" pos="4 0 0"><freejoint/><geom name="other_geom" type="sphere" size=".01"/></body>
    </worldbody></mujoco>''')
    env = controlled_env
    env.touch = False
    env._backend.sim.model = model
    env._backend.vif_fingertip_geom_ids = {model.geom("finger").id}
    env._held_obj = "payload"
    env._obj_body_ids = {"payload": model.body("payload").id}
    env._contact_sides = lambda held: {"1", "2"}
    return env


@pytest.mark.parametrize("robot_geom,scene_geom,bilateral,held,exempt", [
    ("finger", "payload_geom", True, True, True),
    ("finger", "child_geom", True, True, True),
    ("palm", "payload_geom", True, True, False),
    ("finger", "fixed_geom", True, True, False),
    ("finger", "mocap_geom", True, True, False),
    ("finger", "other_geom", True, True, False),
    ("finger", "payload_geom", False, True, False),
    ("finger", "payload_geom", True, False, True),
])
def test_only_bilateral_physically_closing_free_payload_finger_contact_is_exempt(
        payload_guard_env, robot_geom, scene_geom, bilateral, held, exempt):
    env = payload_guard_env
    model = env._backend.sim.model
    if not bilateral:
        env._contact_sides = lambda name: {"1"}
    if not held:
        env._held_obj = None
    contact = _contact([1., 0., 0.], depth=.0008)
    contact.geom1, contact.geom2 = model.geom(robot_geom).id, model.geom(scene_geom).id
    env._backend.sim.data.contact, env._backend.sim.data.ncon = [contact], 1
    setpoint = PlannedSetpoint(env)
    command = setpoint.command([.005, 0., 0., 0., 0., 0., 1.], 7)
    if exempt:
        assert _net_lead(setpoint,command)[0] > .01
        assert setpoint.contact_guard_payload_exemptions == 1
    else:
        assert _net_lead(setpoint,command)[0] <= 1e-7
        assert setpoint.contact_guard_payload_exemptions == 0


def _bilateral_payload_contact(env):
    model = env._backend.sim.model
    contact = _contact([1., 0., 0.], depth=.0008)
    contact.geom1, contact.geom2 = model.geom("finger").id, model.geom("payload_geom").id
    env._backend.sim.data.contact, env._backend.sim.data.ncon = [contact], 1


def test_semantic_grasp_label_does_not_change_the_public_payload_command(payload_guard_env):
    env = payload_guard_env
    _bilateral_payload_contact(env)
    outputs = []
    for label in (None, "payload", "unrelated_semantic_label"):
        env._held_obj = label
        setpoint = PlannedSetpoint(env)
        outputs.append(setpoint.command([.005, 0., 0., 0., 0., 0., 1.], 7))
    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[0], outputs[2])
    assert _net_lead(setpoint,outputs[0])[0] > .01


def test_open_command_disables_payload_exemption_while_bilateral_contact_remains(payload_guard_env):
    env = payload_guard_env
    _bilateral_payload_contact(env)
    setpoint = PlannedSetpoint(env)
    setpoint.command(np.r_[np.zeros(6), 1.], 7)
    exemptions = setpoint.contact_guard_payload_exemptions
    command = setpoint.command([.005, 0., 0., 0., 0., 0., -1.], 7)
    assert _net_lead(setpoint,command)[0] <= 1e-7
    assert setpoint.contact_guard_payload_exemptions == exemptions


def test_desired_state_tool_channel_tracks_closing_and_hold_history(payload_guard_env):
    from robosuite.models.grippers.panda_gripper import PandaGripper

    env = payload_guard_env
    _bilateral_payload_contact(env)
    # 1. Binary desired-state plant (no _gripper_model): 0.0 is NOT a hold token; <= 0 opens.
    setpoint = PlannedSetpoint(env)
    initial_zero = setpoint.command([.001, 0., 0., 0., 0., 0., 0.], 7)
    assert _net_lead(setpoint, initial_zero)[0] <= 1e-7
    setpoint.command(np.r_[np.zeros(6), 1.], 7)
    zero_opens = setpoint.command([.005, 0., 0., 0., 0., 0., 0.], 7)
    assert _net_lead(setpoint, zero_opens)[0] <= 1e-7

    # 2. Slewing PandaGripper plant (organize): unchanged desired target retains closing/opening history.
    gripper = PandaGripper()
    gripper.current_action = np.array([1.0, -1.0], dtype=float)
    env._gripper_model = gripper
    slew_sp = PlannedSetpoint(env)
    # Close one step (-1.0 -> -0.8), then hold at -0.8 -> closing history preserved
    slew_sp.command(np.r_[np.zeros(6), -0.8], 7)
    closing_hold = slew_sp.command([.005, 0., 0., 0., 0., 0., -0.8], 7)
    assert _net_lead(slew_sp, closing_hold)[0] > .003
    # Open one step (-0.8 -> -1.0 -> -0.8 -> -0.9), wait: close to -0.4 then open to -0.6 then hold at -0.6
    slew_sp.command(np.r_[np.zeros(6), -0.6], 7)
    slew_sp.command(np.r_[np.zeros(6), -0.4], 7)
    slew_sp.command(np.r_[np.zeros(6), -0.6], 7)
    opening_hold = slew_sp.command([.001, 0., 0., 0., 0., 0., -0.6], 7)
    assert _net_lead(slew_sp, opening_hold)[0] <= 1e-7


@pytest.mark.parametrize("close_value", [1e-6, .3, 1.])
def test_payload_intent_uses_the_panda_actuator_sign_not_a_semantic_threshold(payload_guard_env, close_value):
    env = payload_guard_env
    _bilateral_payload_contact(env)
    setpoint=PlannedSetpoint(env)
    command = setpoint.command([.005, 0., 0., 0., 0., 0., close_value], 7)
    assert _net_lead(setpoint,command)[0] > .01


def test_identical_public_history_replays_contact_guard_memory(controlled_env, monkeypatch):
    import copy
    envs = [controlled_env, copy.deepcopy(controlled_env)]
    setpoints = [PlannedSetpoint(env) for env in envs]
    state = {"distance": 0.}
    for setpoint in setpoints:
        monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (state["distance"], None))
    for contact, gap in [(True, 0.), (False, .001), (False, .004), (False, .006), (True, 0.)]:
        state["distance"] = gap
        outputs = []
        for env, setpoint in zip(envs, setpoints):
            env._backend.sim.data.contact = [_contact([1., 0., 0.], depth=.0002)] if contact else []
            env._backend.sim.data.ncon = int(contact)
            outputs.append(setpoint.command([.002, .001, 0., 0., 0., 0., 1.], 7))
        np.testing.assert_array_equal(outputs[0], outputs[1])
        np.testing.assert_array_equal(setpoints[0].pos, setpoints[1].pos)
        assert setpoints[0].contact_guard_history_steps == setpoints[1].contact_guard_history_steps
        assert setpoints[0]._recent_touch_contacts.keys() == setpoints[1]._recent_touch_contacts.keys()


@pytest.mark.parametrize("reverse", [False, True])
def test_contact_gap_retains_every_normal_of_the_same_geometry_pair(controlled_env, monkeypatch, reverse):
    data = controlled_env._backend.sim.data
    normals = [[1., 0., 0.], [0., 1., 0.]]
    contacts = [_contact(n, depth=.0002) for n in normals]
    data.contact, data.ncon = contacts[::-1] if reverse else contacts, 2
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([.02, .02, 0., 0., 0., 0., 1.], 7)
    data.contact, data.ncon = [], 0
    monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (.001, None))
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    np.testing.assert_allclose(_net_lead(setpoint,command)[:2], [.007, .007], atol=1e-9)


def test_current_manifold_replaces_obsolete_normals_before_a_gap(controlled_env, monkeypatch):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.]), _contact([0., 1., 0.])], 2
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([.02, .02, 0., 0., 0., 0., 1.], 7)
    data.contact, data.ncon = [_contact([0., 1., 0.])], 1
    setpoint.command(np.r_[np.zeros(6), 1.], 7)
    data.contact, data.ncon = [], 0
    monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (.001, None))
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    np.testing.assert_allclose(_net_lead(setpoint,command)[:2], [.02, .007], atol=1e-9)


def test_retained_normal_tracks_the_scene_geometry_frame(controlled_env, monkeypatch):
    data = controlled_env._backend.sim.data
    data.geom_xmat[10] = Rotation.from_euler("z", 45., degrees=True).as_matrix().reshape(9)
    data.contact, data.ncon = [_contact([1., 0., 0.])], 1
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([.02, .02, 0., 0., 0., 0., 1.], 7)
    data.contact, data.ncon = [], 0
    data.geom_xmat[10] = Rotation.from_euler("z", 135., degrees=True).as_matrix().reshape(9)
    monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (.001, None))
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    np.testing.assert_allclose(_net_lead(setpoint,command)[:2], [.02, .007], atol=1e-9)


def test_gap_replaces_stale_manifold_with_current_closest_geometry_normal(controlled_env, monkeypatch):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.])], 1
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([.02, .02, 0., 0., 0., 0., 1.], 7)
    data.contact, data.ncon = [], 0
    monkeypatch.setattr(setpoint, "_contact_geometry", lambda pair: (.001, np.array([0., 1., 0.])))
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    np.testing.assert_allclose(_net_lead(setpoint,command)[:2], [.02, .007], atol=1e-9)


def test_blocked_normal_does_not_shrink_a_feasible_tangential_correction(controlled_env):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.], depth=.0008)], 1
    setpoint = PlannedSetpoint(controlled_env)
    for _ in range(2):
        setpoint.command([.04, .01, 0., 0., 0., 0., 1.], 7)
    # Position feedback is norm-bounded before adding VD/projecting contact.
    # Preserve the tangent of that lawful feedback request; the integrated
    # reference itself still keeps the full80/20mm target.
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    np.testing.assert_allclose(setpoint.pos, [.08, .02, 0.], atol=1e-12)
    tangent=.02*.05/np.linalg.norm([.08,.02])
    np.testing.assert_allclose(_net_lead(setpoint,command), [0., tangent, 0.], atol=5e-9)
    assert np.linalg.norm(command[:3]*.05)<=.05


@pytest.mark.parametrize("separation", [.002, -.0002])
def test_contact_geometry_normal_comes_from_current_mujoco_closest_points(controlled_env, monkeypatch, separation):
    import mujoco
    controlled_env._backend.sim.model = SimpleNamespace(geom_type=np.zeros(16, dtype=int))
    def distance(model, data, first, second, threshold, points):
        assert (first, second) == (1, 10)
        points[:] = [2., 3., 4., 2., 3.002, 4.]
        return separation
    monkeypatch.setattr(mujoco, "mj_geomDistance", distance)
    measured_distance, normal = PlannedSetpoint(controlled_env)._contact_geometry((1, 10))
    assert measured_distance == separation
    if separation > 0.:
        np.testing.assert_allclose(normal, [0., 1., 0.], atol=1e-10)
    else:
        assert normal is None


def test_positive_seven_tenths_millimetre_self_gap_keeps_geometries_separate(monkeypatch):
    import mujoco
    from vifbench.motion.ik import IKSolver
    bodies = ''.join(f'<body pos="0 0 .05"><joint name="j{i}" range="-3 3"/>'
                     f'<geom name="link{i}" type="sphere" size=".01"/>' for i in range(7))
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>' + bodies +
        '<site name="tool"/>' + '</body>' * 7 + '</worldbody></mujoco>')
    live = mujoco.MjData(model)
    ids = np.arange(7)
    env = SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model, data=live)),
        _arm_kinematics=lambda: (model, mujoco.MjData(model), ids, ids, model.jnt_range.copy(), model.site("tool").id))
    solver = IKSolver(env)
    pairs = solver.collision_pairs()[0]
    assert pairs
    # A positive physical gap is separation, not an allowance for penetration.
    monkeypatch.setattr(mujoco, "mj_geomDistance", lambda *args: .0007)
    assert solver.clearance(np.zeros(7))[0]


def test_public_touch_hold_counts_only_contact_ticks(monkeypatch):
    from vifbench.envs.robot import RobotTabletopEnv
    env = RobotTabletopEnv()
    env.scene = object()
    env._motion_setpoint = object()
    # A rebound interruption remains one latched physical press. Its four
    # contact-free ticks must not become an invented requested hold duration.
    env._toy_slides = {"a": (0, .015)}
    state = {"contact": True}
    monkeypatch.setattr(env, "_relevant_contacts", lambda:
        [{"part_id": "a", "xy": np.zeros(2)}] if state["contact"] else [])
    monkeypatch.setattr(env, "_eef_pos", lambda: np.array([0., 0., .86]))
    monkeypatch.setattr(env, "_release_toy_press", lambda contact: None)
    def record(contacts):
        env.trajectory.events.append({"kind": "touch", "part_id": contacts[0]["part_id"]})
    monkeypatch.setattr(env, "_record_touch", record)
    for contact in [True, True, False, False, False, False, True]:
        state["contact"] = contact
        env._sim_time += env.dt
        env._after_public_osc_step(np.zeros(7))
    assert len(env.trajectory.events) == 1
    assert env.trajectory.events[0]["hold"] == pytest.approx(3 * env.dt)


def test_contact_projection_preserves_withdrawal_with_nearly_opposing_faces(controlled_env):
    data = controlled_env._backend.sim.data
    data.contact, data.ncon = [_contact([1., 0., 0.], depth=.0008),
        _contact(np.array([-1., 1., 0.]) / np.sqrt(2.), depth=.0008)], 2
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.command([0., .01, .01, 0., 0., 0., 1.], 7)
    command = setpoint.command(np.r_[np.zeros(6), 1.], 7)
    np.testing.assert_allclose(_net_lead(setpoint,command), [0., 0., .01], atol=1e-8)


def test_proximity_guard_brakes_before_first_contact_and_keeps_tangent(controlled_env, monkeypatch):
    setpoint = PlannedSetpoint(controlled_env)
    monkeypatch.setattr(setpoint, '_nearby_touch_pairs',
        lambda: [(np.array([1., 0., 0.]), .004 + setpoint.touch_contact_lead)])
    command = setpoint.command([.02, .005, 0., 0., 0., 0., 1.], 7)
    assert _net_lead(setpoint,command)[0] == pytest.approx(.011)
    assert _net_lead(setpoint,command)[1] > .005
    assert setpoint.contact_guard_proximity_steps == 1
    assert controlled_env._backend.sim.data.ncon == 0


def test_native_proximity_geometry_detects_a_new_separated_pair(controlled_env):
    import mujoco
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="finger" type="sphere" size=".01" pos="0 0 0"/>
      <geom name="object" type="sphere" size=".01" pos=".03 0 0"/>
      <geom name="masked" type="sphere" size=".01" pos="-.03 0 0" contype="2" conaffinity="0"/>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    controlled_env._backend.sim.model = model
    controlled_env._backend.sim.data = data
    controlled_env._backend.vif_fingertip_geom_ids = {0}
    setpoint = PlannedSetpoint(controlled_env)
    setpoint.ik = SimpleNamespace(scene_geoms=[1, 2])
    constraints = setpoint._nearby_touch_pairs()
    assert len(constraints) == 1
    np.testing.assert_allclose(constraints[0][0], [1., 0., 0.], atol=1e-12)
    assert constraints[0][1] == pytest.approx(.017)


def test_bilateral_payload_contact_unions_aliases_of_the_same_free_body(payload_guard_env):
    env = payload_guard_env
    model = env._backend.sim.model
    env._obj_body_ids = {'left_alias': model.body('payload').id,
                         'right_alias': model.body('payload_child').id}
    env._contact_sides = lambda name: {'left'} if name == 'left_alias' else {'right'}
    setpoint = PlannedSetpoint(env)
    setpoint._grip_closing = True
    assert setpoint._held_payload_contact(model.geom('finger').id, model.geom('child_geom').id)


@pytest.mark.parametrize("robot_first", [True, False])
def test_mesh_ellipsoid_closest_normal_matches_signed_distance_gradient_in_both_orders(controlled_env, robot_first):
    import mujoco
    from vifbench.motion import IKSolver
    # MuJoCo 3.3.2 returns type-sorted closest-point endpoints for this pair,
    # even if the query arguments are reversed. Scalar distances are correct.
    model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="finger_mesh" vertex="-.01 -.01 -.01  -.01 -.01 .01
        -.01 .01 -.01  -.01 .01 .01  .01 -.01 -.01  .01 -.01 .01
        .01 .01 -.01  .01 .01 .01"/>
    </asset><worldbody>
      <geom name="scene" type="ellipsoid" size=".02 .015 .01"/>
      <body name="finger_body" mocap="true" pos="0 0 .024">
        <geom name="finger" type="mesh" mesh="finger_mesh"/>
      </body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    finger, scene = model.geom("finger").id, model.geom("scene").id
    initial = data.mocap_pos[0].copy()
    gradient = np.zeros(3)
    for axis in range(3):
        data.mocap_pos[0] = initial
        data.mocap_pos[0, axis] += 1e-6
        mujoco.mj_forward(model, data)
        plus = mujoco.mj_geomDistance(model, data, finger, scene, .1, None)
        data.mocap_pos[0, axis] -= 2e-6
        mujoco.mj_forward(model, data)
        minus = mujoco.mj_geomDistance(model, data, finger, scene, .1, None)
        gradient[axis] = (plus - minus) / 2e-6
    data.mocap_pos[0] = initial
    mujoco.mj_forward(model, data)
    controlled_env._backend.sim.model = model
    controlled_env._backend.sim.data = data
    controlled_env._backend.vif_fingertip_geom_ids = {finger}
    IKSolver.arm_geoms = {finger}
    IKSolver.scene_geoms = [scene]
    setpoint = PlannedSetpoint(controlled_env)
    pair = (finger, scene) if robot_first else (scene, finger)
    gap, normal = setpoint._contact_geometry(pair)
    expected = (-1. if robot_first else 1.) * gradient / np.linalg.norm(gradient)
    assert .0039 < gap < .0041
    np.testing.assert_allclose(normal, expected, atol=2e-4)
    # Upward withdrawal increases the measured separation. The public guard
    # must preserve that outward action instead of clipping it to a 7mm lead.
    command = setpoint.command([0., 0., .02, 0., 0., 0., 1.], 7)
    assert _net_lead(setpoint,command)[2] > .03

"""CI-only native damping reference and contact-net-force regressions."""
from types import MethodType
import numpy as np
import pytest
from tests.test_motion_solver import motion_env
from tests.test_planned_setpoint import controlled_env,_contact
from vifbench.envs.planned_setpoint import PlannedSetpoint
from vifbench.envs.cartesian_velocity import install_cartesian_velocity,remove_cartesian_velocity

@pytest.fixture
def cartesian_env(controlled_env):
    from robosuite.controllers.parts.controller import Controller
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    c=controlled_env._backend.robots[0].part_controllers['right']
    c.update=MethodType(Controller.update,c);c.interpolator_pos=None;c.input_ref_frame='world'
    c.set_goal=MethodType(OperationalSpaceController.set_goal,c)
    c.input_type='delta';c._goal_update_mode='achieved';c.impedance_mode='fixed'
    c.input_min=-np.ones(6);c.input_max=np.ones(6)
    c.output_max=np.r_[np.full(3,.05),np.full(3,.5)];c.output_min=-c.output_max
    return controlled_env

def net_lead(env,command):
    c=env._backend.robots[0].part_controllers['right']
    offset=command[:3]*env._osc_translation_output_max
    if c.input_ref_frame=='base':offset=c.origin_ori@offset
    return offset+c._vif_cartesian_velocity*c.kd[:3]/c.kp[:3]

def test_free_velocity_has_feedback_room_without_expanding_position_goal(cartesian_env):
    p=PlannedSetpoint(cartesian_env);command=p.command([0.,.02,0.,0.,0.,0.,1.],7)
    c=cartesian_env._backend.robots[0].part_controllers['right']
    assert np.linalg.norm(command[:3]*.05) == pytest.approx(.02)
    assert c._vif_cartesian_velocity[1] == pytest.approx(.4)
    assert net_lead(cartesian_env,command)[1] > .06
    assert np.linalg.norm(command[:3]*.05) <= .05

def test_contact_net_lead_cap_retains_tangent_velocity_and_reference(cartesian_env):
    env=cartesian_env;env._backend.sim.data.contact=[_contact([1.,0.,0.],depth=.0006)];env._backend.sim.data.ncon=1
    p=PlannedSetpoint(env);command=p.command([.004,.02,0.,0.,0.,0.,1.],7)
    np.testing.assert_allclose(p.pos,[.004,.02,0.],atol=1e-12)
    assert command[0]*.05 == pytest.approx(.004)
    assert net_lead(env,command)[0] == pytest.approx(.007)
    assert env._backend.robots[0].part_controllers['right']._vif_cartesian_velocity[1] == pytest.approx(.4)

def test_all_oblique_contacts_bound_total_lead_including_counter_damping(cartesian_env):
    env=cartesian_env;normals=[np.array([1.,0.,0.]),np.array([-.5,np.sqrt(.75),0.])]
    env._backend.sim.data.contact=[_contact(n,depth=.0008) for n in normals];env._backend.sim.data.ncon=2
    p=PlannedSetpoint(env);command=p.command([0.,.01,.001,0.,0.,0.,1.],7)
    total=net_lead(env,command)
    assert all(float(n@total) <= 1e-10 for n in normals)
    assert np.linalg.norm(command[:3]*.05)<=.05
    np.testing.assert_allclose(p.pos,[0.,.01,.001],atol=1e-12)

def test_hold_and_windup_adjusted_derivative_are_public_state_functions(cartesian_env):
    p=PlannedSetpoint(cartesian_env);p.command([0.,0.,0.,0.,0.,0.,1.],7)
    np.testing.assert_array_equal(p.cartesian_velocity,np.zeros(3))
    p.pos[:]=[.099,0.,0.]
    command=p.command([.05,0.,0.,0.,0.,0.,1.],7)
    assert p.pos[0] == pytest.approx(.1)
    assert p.cartesian_velocity[0] == pytest.approx(.02)
    assert np.linalg.norm(command[:3]*.05)<=.05
    p.command([0.,0.,0.,0.,0.,0.,1.],7)
    np.testing.assert_allclose(p.cartesian_velocity,np.zeros(3),atol=1e-15)

def set_world_goal(c,goal):
    c.goal_pos=(c.origin_ori.T@(goal-c.origin_pos) if c.input_ref_frame=='base' else goal.copy())
    c._vif_nominal_position_goal=None

@pytest.mark.parametrize('cached',[False,True])
def test_native_damping_torque_and_measured_velocity_restore_with_both_cache_states(motion_env,cached):
    from robosuite.utils.control_utils import opspace_matrices
    env=motion_env;c=env._backend.robots[0].part_controllers['right']
    c.update(force=True);set_world_goal(c,c.ref_pos.copy())
    original=c._vif_cartesian_velocity_installation[0]
    vd=np.array([.3,-.2,.1]);c._vif_cartesian_velocity=vd
    c.new_update=not cached;c.ref_pos_vel[:]=42.  # must refresh this stale cache
    torque=c.run_controller().copy();measured=c.ref_pos_vel.copy()
    native=np.asarray(c.sim.data.get_site_xvelp(c.ref_name))
    np.testing.assert_array_equal(measured,native)
    zero=original().copy()
    full,pos,ori,_=opspace_matrices(c.mass_matrix,c.J_full,c.J_pos,c.J_ori)
    force=c.kd[:3]*vd
    expected=c.J_pos.T@(pos@force) if c.uncoupling else c.J_full.T@(full@np.r_[force,np.zeros(3)])
    np.testing.assert_allclose(torque-zero,expected,rtol=1e-9,atol=1e-9)
    assert c._vif_maximum_position_goal_offset <= .05+1e-9
    c._vif_cartesian_velocity[:]=0.;c._vif_nominal_position_goal=None

def test_native_controller_exception_restores_measured_velocity(motion_env):
    c=motion_env._backend.robots[0].part_controllers['right'];c.update(force=True);set_world_goal(c,c.ref_pos.copy())
    kp=c.kp.copy();c.kp=np.ones(3);c._vif_cartesian_velocity=np.array([.2,.1,0.])
    measured=np.asarray(c.sim.data.get_site_xvelp(c.ref_name)).copy()
    try:
        with pytest.raises(ValueError):c.run_controller()
        np.testing.assert_array_equal(c.ref_pos_vel,measured)
    finally:
        c.kp=kp;c._vif_cartesian_velocity[:]=0.;c._vif_nominal_position_goal=None

def test_native_goal_clamp_preserves_wrench_and_rejects_unsupported_interpolator(motion_env):
    c=motion_env._backend.robots[0].part_controllers['right'];c.update(force=True)
    old_goal=c.goal_pos.copy();before=motion_env.sim.data.qpos.copy()
    try:
        set_world_goal(c,c.ref_pos+np.array([.0501,0.,0.]))
        original=c._vif_cartesian_velocity_installation[0]
        c._vif_cartesian_velocity[:]=0.
        expected=original().copy()
        actual=c.run_controller().copy()
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)
        world_goal=(c.origin_pos+c.origin_ori@c.goal_pos if c.input_ref_frame=='base' else c.goal_pos)
        assert np.linalg.norm(world_goal-c.ref_pos)<=.05+1e-12
        assert c._vif_position_goal_clamps>=1
        np.testing.assert_array_equal(motion_env.sim.data.qpos,before)
        c.interpolator_pos=object()
        with pytest.raises(RuntimeError,match='positional interpolation'):install_cartesian_velocity(c)
    finally:
        c.goal_pos=old_goal;c.interpolator_pos=None;c._vif_cartesian_velocity[:]=0.;c._vif_nominal_position_goal=None

def test_uninstall_restores_native_method_descriptor_status(motion_env):
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    c=motion_env._backend.robots[0].part_controllers['right']
    remove_cartesian_velocity(c)
    assert 'run_controller' not in c.__dict__
    assert 'set_goal' not in c.__dict__
    assert c.run_controller.__func__ is OperationalSpaceController.run_controller
    install_cartesian_velocity(c)

def test_oblique_quantized_feedback_goal_stays_inside_fifty_mm(cartesian_env):
    p=PlannedSetpoint(cartesian_env)
    command=p.command([.03,.04,0.,0.,0.,0.,1.],7)
    assert np.linalg.norm(command[:3]*cartesian_env._osc_translation_output_max) <= .05
    np.testing.assert_allclose(p.pos,[.03,.04,0.],atol=1e-12)

def test_native_oblique_fifty_mm_public_action_respects_goal_and_actual_caps(motion_env):
    from vifbench.motion import MotionSolver
    env=motion_env;c=env._backend.robots[0].part_controllers['right']
    c._vif_maximum_position_goal_offset=0.
    before=env._eef_pos().copy()
    env.step({'osc':[.03,.04,0.,0.,0.,0.,1.]})
    MotionSolver().validate_tick(env,before,{})
    assert c._vif_maximum_position_goal_offset <= .05+1e-9
    assert env._motion_substep_observed_steps == 25


def test_rotated_base_delta_preserves_world_contact_projection(cartesian_env):
    env=cartesian_env;c=env._backend.robots[0].part_controllers['right']
    c.input_ref_frame='base';c.origin_pos=np.zeros(3)
    c.origin_ori=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    env._backend.sim.data.contact=[_contact([1.,0.,0.],depth=.0006)];env._backend.sim.data.ncon=1
    p=PlannedSetpoint(env);command=p.command([.004,.02,0.,0.,0.,0.,1.],7)
    np.testing.assert_allclose(c.origin_ori@(command[:3]*.05),[.004,.02,0.],atol=1e-9)
    assert net_lead(env,command)[0] == pytest.approx(.007)
    assert c._vif_cartesian_velocity[1] == pytest.approx(.4)


@pytest.mark.parametrize('frame',['world','base'])
def test_native_repeated_reversal_keeps_original_nominal_and_new_control_replaces_it(motion_env,frame):
    from scipy.spatial.transform import Rotation
    env=motion_env;c=env._backend.robots[0].part_controllers['right']
    qpos=env.sim.data.qpos.copy();qvel=env.sim.data.qvel.copy()
    old={name:(getattr(c,name).copy() if isinstance(getattr(c,name),np.ndarray) else getattr(c,name)) for name in
        ('input_ref_frame','origin_pos','origin_ori','goal_pos','goal_ori','_vif_cartesian_velocity',
         '_vif_nominal_position_goal','_vif_nominal_cartesian_velocity','kp')}
    original=c._vif_cartesian_velocity_installation[0]
    try:
        c.input_ref_frame=frame
        if frame=='base':
            c.origin_ori=Rotation.from_euler('z',90,degrees=True).as_matrix();c.origin_pos=np.array([.1,-.2,.03])
        c.update(force=True)
        nominal=c.ref_pos+np.array([.05,0.,0.]);vd=np.array([.12,-.04,.03])
        c.goal_ori=c.origin_ori.T@c.ref_ori_mat if frame=='base' else c.ref_ori_mat.copy()
        set_world_goal(c,nominal);c._vif_cartesian_velocity=vd.copy()
        for tick in range(6):
            if tick:
                c.update(force=True)
                delta=np.linalg.pinv(c.J_pos)@np.array([-.002,0.,0.])
                env.sim.data.qpos[c.qpos_index]+=delta
                env.sim.forward()
            c.update(force=True)
            # Independent native reference: the unclamped original goal plus
            # equivalent velocity lead. This torque is never applied.
            bounded_before=c.goal_pos.copy()
            ideal=nominal+c.kd[:3]/c.kp[:3]*vd
            c.goal_pos=c.origin_ori.T@(ideal-c.origin_pos) if frame=='base' else ideal.copy()
            expected=original().copy();c.goal_pos=bounded_before
            actual=c.run_controller().copy()
            np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(c._vif_nominal_position_goal,nominal,atol=1e-14)
            np.testing.assert_array_equal(c._vif_nominal_cartesian_velocity,vd)
            world_goal=c.origin_pos+c.origin_ori@c.goal_pos if frame=='base' else c.goal_pos
            assert np.linalg.norm(world_goal-c.ref_pos)<=.05+1e-12
        assert c._vif_maximum_requested_position_goal_offset>.055
        # A new public control replaces both nominal values; old clamp
        # compensation must not survive it.
        new_vd=np.array([-.05,.1,0.]);c._vif_cartesian_velocity=new_vd.copy()
        delta=np.array([-.01,.005,0.]);native=c.origin_ori.T@delta if frame=='base' else delta
        expected_goal=c.ref_pos+delta
        c.set_goal(np.r_[native/c.output_max[:3],np.zeros(3)])
        c.run_controller()
        np.testing.assert_allclose(c._vif_nominal_position_goal,expected_goal,atol=1e-14)
        np.testing.assert_array_equal(c._vif_nominal_cartesian_velocity,new_vd)
        np.testing.assert_allclose(c._vif_effective_cartesian_velocity,new_vd,atol=1e-14)
        # Failure after injection preserves measured sensors and immutable
        # nominal inputs, so the following native call can recover.
        kp=c.kp.copy();nominal_after=c._vif_nominal_position_goal.copy()
        measured=np.asarray(c.sim.data.get_site_xvelp(c.ref_name)).copy();c.kp=np.ones(3)
        with pytest.raises(ValueError):c.run_controller()
        np.testing.assert_array_equal(c.ref_pos_vel,measured)
        np.testing.assert_array_equal(c._vif_nominal_position_goal,nominal_after)
        c.kp=kp;c.run_controller()
        np.testing.assert_allclose(c._vif_effective_cartesian_velocity,new_vd,atol=1e-14)
    finally:
        env.sim.data.qpos[:]=qpos;env.sim.data.qvel[:]=qvel;env.sim.forward()
        for name,value in old.items():setattr(c,name,value)
        c.update(force=True)


def test_environment_close_restores_controller_before_backend_disposal():
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    from vifbench.envs.robot import RobotTabletopEnv
    from vifbench.families.touch_in_order import generate_test_case
    env=RobotTabletopEnv(seed=0, motion_solver=True)
    try:
        env.lazy_policy_frames=True
        env.reset(generate_test_case(3, "a1.b1.c3.d2").test_scene)
        controller=env._backend.robots[0].part_controllers['right']
        env.close()
        assert 'run_controller' not in controller.__dict__
        assert 'set_goal' not in controller.__dict__
        assert controller.run_controller.__func__ is OperationalSpaceController.run_controller
        assert not hasattr(controller,'_vif_cartesian_velocity_installation')
    finally:
        env.close()

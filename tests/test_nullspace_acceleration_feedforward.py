"""Acceleration torque from public shared-IK history, never private plan q."""
import numpy as np
import inspect
import pytest
from tests.test_cartesian_velocity_feedforward import cartesian_env, controlled_env
from tests.test_nullspace_velocity_feedforward import _set_results,_tick
from vifbench.envs.planned_setpoint import PlannedSetpoint,_nullspace_velocity_gain
from vifbench.motion import IKError
from vifbench.motion.ik import PANDA_ACCELERATION

def test_verified_installed_helper_encodes_exact_acceleration_with_mass_and_null_projection(cartesian_env):
    c=cartesian_env._backend.robots[0].part_controllers['right']
    helper=c.run_controller.__func__.__globals__['nullspace_torques']
    vg=_nullspace_velocity_gain(c);ag=_nullspace_velocity_gain(c,acceleration=True)
    mass=np.diag(np.linspace(.5,2.,7))+.03*np.ones((7,7));null=np.eye(7)-np.ones((7,7))/7.
    q=np.linspace(-.3,.3,7);measured=np.linspace(.2,-.1,7);v=np.linspace(-.4,.3,7);dv=np.linspace(.5,-.3,7);dq=np.linspace(.4,-.2,7)
    np.testing.assert_allclose(helper(mass,null,q+vg*v+ag*dv,measured,dq),
        helper(mass,null,q,measured,dq-v)+null.T@mass@dv,rtol=1e-12,atol=1e-12)

def test_acceleration_feedforward_is_bounded_removed_on_failure_and_stops(cartesian_env):
    p=PlannedSetpoint(cartesian_env);_tick(p)
    values=[np.full(7,.1),IKError('blocked'),np.full(7,.2)]+[np.full(7,.2) for _ in range(10)]
    _set_results(p,values)
    _tick(p)
    np.testing.assert_allclose(p.posture_acceleration,PANDA_ACCELERATION*.45)
    controller=cartesian_env._backend.robots[0].part_controllers['right']
    helper=inspect.unwrap(controller.run_controller.__func__).__globals__['nullspace_torques']
    mass=np.diag(np.linspace(.5,2.,7))+.03*np.ones((7,7));null=np.eye(7)-np.ones((7,7))/7.
    np.testing.assert_allclose(helper(mass,null,controller.initial_joint,np.zeros(7),np.zeros(7)),
        helper(mass,null,p.posture_q,np.zeros(7),-p.posture_velocity)+null.T@mass@p.posture_acceleration,
        rtol=1e-12,atol=1e-12)
    assert np.all(np.abs(p.posture_acceleration)<=PANDA_ACCELERATION*.45+1e-12)
    _tick(p)
    np.testing.assert_array_equal(p.posture_acceleration,np.zeros(7))
    np.testing.assert_array_equal(p.posture_velocity,np.zeros(7))
    np.testing.assert_array_equal(cartesian_env._backend.robots[0].part_controllers['right'].initial_joint,p.posture_q)
    for _ in range(11):_tick(p)
    np.testing.assert_array_equal(p.posture_velocity,np.zeros(7))
    np.testing.assert_array_equal(p.posture_acceleration,np.zeros(7))

def test_repeated_public_ik_history_replays_acceleration_memory_exactly(cartesian_env):
    a=PlannedSetpoint(cartesian_env);b=PlannedSetpoint(cartesian_env);_tick(a);_tick(b)
    values=[np.full(7,.01),np.full(7,.03),IKError('blocked'),np.full(7,.04),np.full(7,.04)]
    _set_results(a,values);_set_results(b,values)
    controller=cartesian_env._backend.robots[0].part_controllers['right']
    for _ in values:
        first=_tick(a);lead=controller.initial_joint.copy();second=_tick(b)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_array_equal(lead,controller.initial_joint)
        np.testing.assert_array_equal(a.posture_acceleration,b.posture_acceleration)
        np.testing.assert_array_equal(a.posture_velocity,b.posture_velocity)
        np.testing.assert_array_equal(a._posture_previous_valid_q,b._posture_previous_valid_q)
        assert a._posture_elapsed == b._posture_elapsed

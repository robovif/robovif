"""Public shared-IK posture derivative and actual nullspace-torque regressions."""
from types import SimpleNamespace
import numpy as np
import pytest
from tests.test_planned_setpoint import controlled_env
from vifbench.envs.planned_setpoint import PlannedSetpoint, _nullspace_velocity_gain
from vifbench.motion import IKError
from vifbench.motion.ik import PANDA_VELOCITY, PANDA_ACCELERATION


def _set_results(setpoint, values):
    iterator = iter(values)
    def solve(*args, **kwargs):
        value = next(iterator)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(q=np.asarray(value, float).copy())
    setpoint.ik.solve = solve


def _tick(setpoint):
    return setpoint.command(np.r_[np.zeros(6), 1.], 7)


def test_installed_nullspace_lead_exactly_encodes_desired_velocity_torque(controlled_env):
    controller = controlled_env._backend.robots[0].part_controllers['right']
    helper = controller.run_controller.__func__.__globals__['nullspace_torques']
    gain = _nullspace_velocity_gain(controller)
    m = np.diag(np.linspace(.5, 2., 7))+.03*np.ones((7,7))
    n = np.eye(7)-np.ones((7,7))/7.
    target = np.linspace(-.3,.3,7); q = np.linspace(.4,-.1,7)
    dq = np.linspace(-.2,.2,7); desired = np.linspace(-.4,.3,7)
    np.testing.assert_allclose(helper(m,n,target+gain*desired,q,dq),
                               helper(m,n,target,q,dq-desired),rtol=1e-12,atol=1e-12)


def test_incompatible_controller_rejected_before_public_state_changes(controlled_env):
    setpoint = PlannedSetpoint(controlled_env)
    del controlled_env._backend.robots[0].part_controllers['right'].run_controller
    with pytest.raises(RuntimeError, match='unsupported OSC nullspace'):
        setpoint.command([.02,0.,0.,0.,0.,0.,1.],7)
    np.testing.assert_array_equal(setpoint.pos, np.zeros(3))
    assert setpoint.ik is None


def test_first_valid_solve_has_no_invented_velocity_then_limits_velocity_and_acceleration(controlled_env):
    setpoint = PlannedSetpoint(controlled_env)
    _tick(setpoint)
    setpoint._posture_previous_valid_q = None
    _set_results(setpoint, [np.ones(7), np.full(7, 2.)])
    _tick(setpoint)
    np.testing.assert_array_equal(setpoint.posture_velocity, np.zeros(7))
    _tick(setpoint)
    np.testing.assert_allclose(setpoint.posture_velocity, PANDA_ACCELERATION*.45*.05)
    assert np.all(np.abs(setpoint.posture_velocity) <= PANDA_VELOCITY*.65)
    np.testing.assert_array_equal(setpoint.posture_q,np.full(7,2.))


def test_ik_failure_removes_velocity_lead_and_recovery_uses_all_elapsed_time(controlled_env):
    setpoint = PlannedSetpoint(controlled_env);_tick(setpoint)
    q1=np.zeros(7);q1[0]=.02
    q2=np.zeros(7);q2[0]=.05
    _set_results(setpoint,[q1, IKError('blocked'),IKError('blocked'),q2])
    _tick(setpoint);assert setpoint.posture_velocity[0] > 0.
    _tick(setpoint)
    np.testing.assert_array_equal(setpoint.posture_velocity,np.zeros(7))
    controller=controlled_env._backend.robots[0].part_controllers['right']
    np.testing.assert_array_equal(controller.initial_joint,q1)
    _tick(setpoint);_tick(setpoint)
    assert setpoint.posture_velocity[0] == pytest.approx((.05-.02)/.15)
    assert setpoint.posture_failures == 2


def test_stationary_target_decelerates_feedforward_to_zero_under_joint_acceleration_limit(controlled_env):
    setpoint=PlannedSetpoint(controlled_env);_tick(setpoint)
    values=[]
    for i in range(1,9):
        q=np.zeros(7);q[1]=i*.025;values.append(q)
    final=values[-1].copy();values.extend([final.copy() for _ in range(8)])
    _set_results(setpoint,values)
    for _ in range(8):_tick(setpoint)
    previous=setpoint.posture_velocity.copy()
    assert previous[1] == pytest.approx(.5)
    for _ in range(8):
        _tick(setpoint)
        assert np.all(np.abs(setpoint.posture_velocity-previous) <= PANDA_ACCELERATION*.45*.05+1e-12)
        previous=setpoint.posture_velocity.copy()
    np.testing.assert_array_equal(setpoint.posture_velocity,np.zeros(7))


def test_same_public_action_and_shared_ik_results_reproduce_feedforward_memory(controlled_env):
    first=PlannedSetpoint(controlled_env);second=PlannedSetpoint(controlled_env)
    _tick(first);_tick(second)
    values=[np.full(7,.01),IKError('blocked'),np.full(7,.03),np.full(7,.03)]
    _set_results(first,values);_set_results(second,values)
    controller=controlled_env._backend.robots[0].part_controllers['right']
    for _ in values:
        a=_tick(first);lead=controller.initial_joint.copy()
        b=_tick(second)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(lead,controller.initial_joint)
        np.testing.assert_array_equal(first.posture_velocity,second.posture_velocity)
        assert first._posture_elapsed == second._posture_elapsed


from robosuite.utils.control_utils import nullspace_torques


def _subtracting_caller(self):
    self.torques -= nullspace_torques(self.mass_matrix, self.nullspace_matrix,
                                     self.initial_joint, self.joint_pos, self.joint_vel)
    return self.torques


def _discarding_caller(self):
    nullspace_torques(self.mass_matrix, self.nullspace_matrix,
                     self.initial_joint, self.joint_pos, self.joint_vel)
    return self.torques


@pytest.mark.parametrize("caller", [_subtracting_caller, _discarding_caller])
def test_helper_presence_does_not_authorize_wrong_torque_use(caller):
    from types import MethodType
    controller=SimpleNamespace()
    controller.run_controller=MethodType(caller,controller)
    with pytest.raises(RuntimeError,match="must add the nullspace helper result"):
        _nullspace_velocity_gain(controller)



def test_cached_native_function_does_not_authorize_an_unbound_controller(controlled_env):
    controller=controlled_env._backend.robots[0].part_controllers['right']
    _nullspace_velocity_gain(controller)
    controller.run_controller=controller.run_controller.__func__
    setpoint=PlannedSetpoint(controlled_env)
    with pytest.raises(RuntimeError,match="feedforward callable"):
        setpoint.command([.02,0.,0.,0.,0.,0.,1.],7)
    np.testing.assert_array_equal(setpoint.pos,np.zeros(3))
    assert setpoint.ik is None

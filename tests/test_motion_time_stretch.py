import numpy as np
import pytest
from tests.test_motion_solver import motion_env
from vifbench.motion import MotionSolver,KeyPose,IKSolver

@pytest.mark.parametrize('scale',[.9,float('nan'),float('inf')])
def test_time_stretch_cannot_speed_up_or_remove_constraints(scale):
    with pytest.raises(ValueError,match='at least1'):MotionSolver(time_stretch=scale)

def test_time_stretch_keeps_geometry_endpoint_and_lowers_verified_target_rates(motion_env):
    ik=IKSolver(motion_env);p,R=ik.forward(motion_env._motion_setpoint.posture_q)
    keys=[KeyPose(p+[.06,.02,.04],R),KeyPose(p+[.12,.08,.03],R,stop=True)]
    a=MotionSolver(time_stretch=1.).plan(motion_env,keys);b=MotionSolver(time_stretch=1.2).plan(motion_env,keys)
    assert b.duration >= a.duration*1.2-.05
    np.testing.assert_allclose(a.samples[-1].q,b.samples[-1].q,atol=1e-12,rtol=0.)
    assert b.diagnostics['collision_checks']==a.diagnostics['collision_checks']
    assert b.diagnostics['public_projection_knots']==a.diagnostics['public_projection_knots']
    assert b.diagnostics['public_target_joint_velocity_limit_ratio']<a.diagnostics['public_target_joint_velocity_limit_ratio']
    assert b.diagnostics['public_target_joint_acceleration_limit_ratio']<a.diagnostics['public_target_joint_acceleration_limit_ratio']

"""Construction angular timing may only tighten the shared timing bounds."""
from types import SimpleNamespace
import numpy as np
from vifbench.families.block_build.construction_oracle import ConstructionMotionSolver


def ik(linear=0.,angular=1.):
    jac=np.zeros((6,7));jac[3,0]=angular
    return SimpleNamespace(tool_velocity=lambda q,dq:np.array([linear,0.,0.]),
                           tool_jacobian=lambda q:jac,
                           forward=lambda q:(np.zeros(3),np.eye(3)))


def test_angular_bound_preserves_tighter_linear_limit():
    path=lambda s,*args:np.ones(7)
    cap=ConstructionMotionSolver(approach_speed=.08)._approach_velocity_constraint(ik(1.,2.),path,np.array([0.,1.]),[True])
    np.testing.assert_allclose(cap.compute_constraint_params(path,np.array([0.,.5,1.]))[-1][:,1],.08**2)


def test_angular_bound_preserves_short_correction_parameter_limit():
    path=lambda s,*args:np.ones(7)*.001
    cap=ConstructionMotionSolver(parameter_speed_limit=2.)._approach_velocity_constraint(ik(0.,1.),path,np.array([0.,1.]),[False])
    np.testing.assert_array_equal(cap.compute_constraint_params(path,np.array([0.,.5,1.]))[-1][:,1],np.full(3,4.))


def test_real_toppra_retains_joint_limits_and_tightens_rotation_rate():
    import toppra
    import toppra.algorithm as algorithm
    import toppra.constraint as constraint
    from vifbench.motion.ik import PANDA_VELOCITY,PANDA_ACCELERATION
    ss=np.linspace(0.,1.,5);points=np.zeros((5,7));points[:,0]=ss*1.5
    path=toppra.SplineInterpolator(ss,points,bc_type='clamped')
    angular=ConstructionMotionSolver()._approach_velocity_constraint(ik(),path,ss,[False]*4)
    trajectory=algorithm.TOPPRA([constraint.JointVelocityConstraint(PANDA_VELOCITY*.65),constraint.JointAccelerationConstraint(PANDA_ACCELERATION*.45),angular],path,gridpoints=np.linspace(0.,1.,401),parametrizer='ParametrizeConstAccel').compute_trajectory(0.,0.)
    assert trajectory is not None and trajectory.duration>=1.5
    t=np.linspace(0.,trajectory.duration,1000)
    # Match the solver's mandatory slow-only runtime stretch after TOPPRA.
    stretch=ConstructionMotionSolver().time_stretch
    assert np.max(np.abs(trajectory(t,1)[:,0]))/stretch<=1.
    assert np.max(np.abs(trajectory(t,1)/stretch)/(PANDA_VELOCITY*.65))<=1.0001
    assert np.max(np.abs(trajectory(t,2)/stretch**2)/(PANDA_ACCELERATION*.45))<=1.0001

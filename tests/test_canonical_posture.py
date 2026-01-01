"""Native CI-only regressions for public posture objective stationarity."""
import numpy as np
import pytest
from vifbench.motion import IKSolver, IKError
from vifbench.motion.ik import NATURAL_READY
from tests.test_motion_solver import motion_env

WITNESS = np.array([-.7389435955570669,.5262508535237367,.818936332288355,-2.74471934657265,-1.530378962302547,2.7674863931137117,2.319400505696496])
OTHER = np.array([-1.1642412006035485,.9544275170978999,1.1295758695486713,-2.7528615923037556,-1.7139913034321863,2.3031189263774543,2.28789571629277])

@pytest.mark.remote_mujoco
def test_pose_valid_redundant_seeds_converge_and_repeat_without_live_mutation(motion_env):
    ik = IKSolver(motion_env)
    before = motion_env._backend.sim.data.qpos.copy()
    p, R = ik.forward(WITNESS)
    # Pose-only early return preserves a genuinely different redundant branch.
    original = ik.solve(p, R, seed=WITNESS, collision=False, self_collision=True)
    assert original.iterations == 0
    solutions = [ik.solve(p, R, seed=seed, collision=False, converged_posture=True)
                 for seed in (WITNESS, OTHER, NATURAL_READY)]
    for result in solutions:
        assert result.position_error <= .00015
        assert result.rotation_error <= .003
        assert result.iterations >= 2
        assert result.posture_step_norm <= 2e-5
        assert ik.self_clearance(result.q)[0]
        np.testing.assert_allclose(result.q, solutions[0].q, atol=5e-5, rtol=0.)
        again = ik.solve(p, R, seed=result.q, collision=False, converged_posture=True,
                         position_tolerance=.00015, rotation_tolerance=.003)
        np.testing.assert_allclose(again.q, result.q, atol=5e-5, rtol=0.)
        # The natural prior is soft: a feasible pose need not equal all ready joints.
        assert np.linalg.norm(result.q-NATURAL_READY) > .05
    assert np.max(np.abs(solutions[0].q-original.q)) > .4
    np.testing.assert_array_equal(motion_env._backend.sim.data.qpos, before)

@pytest.mark.remote_mujoco
def test_pose_only_success_is_not_a_converged_posture_success(motion_env):
    ik = IKSolver(motion_env)
    p, R = ik.forward(WITNESS)
    with pytest.raises(IKError, match='posture step'):
        ik.solve(p, R, seed=WITNESS, collision=False, converged_posture=True, iterations=2)
    for budget, tolerance in [(1,2e-5), (2.5,2e-5), (100,0.), (100,float('nan'))]:
        with pytest.raises(ValueError):
            ik.solve(p, R, seed=WITNESS, collision=False, converged_posture=True,
                     iterations=budget, joint_tolerance=tolerance)
    # A caller cannot weaken the fixed public stationarity ceiling.
    result = ik.solve(p, R, seed=WITNESS, collision=False, converged_posture=True,
                      joint_tolerance=1.)
    assert result.posture_step_norm <= 2e-5

@pytest.mark.remote_mujoco
def test_projected_c2_path_matches_public_inverse_and_checks_reference_freshness(motion_env):
    from vifbench.motion import MotionSolver, KeyPose, MotionPlanningError
    solver = MotionSolver()
    ik = IKSolver(motion_env)
    public = motion_env._motion_setpoint
    p, R = ik.forward(public.posture_q)
    before = ik.current_q().copy()
    plan = solver.plan(motion_env, [KeyPose(p+[.06,.02,.04], R),
                                   KeyPose(p+[.12,.08,.03], R, stop=True)])
    np.testing.assert_array_equal(plan.start_q, before)
    np.testing.assert_array_equal(ik.current_q(), before)
    assert plan.diagnostics['public_reference_q_error_rad'] < .0001
    assert plan.diagnostics['public_target_joint_velocity_limit_ratio'] <= 1.+1e-6
    assert plan.diagnostics['public_target_joint_acceleration_limit_ratio'] <= 1.+1e-6
    assert plan.diagnostics['public_projection_midpoint_error_rad'] <= 2e-5
    assert plan.diagnostics.get('configuration_clearance_vias',0) == 0
    # Changes to the command integrator are separate from live q freshness.
    original = public.pos.copy()
    try:
        public.pos[0] += .001
        with pytest.raises(MotionPlanningError, match='public reference changed'):
            solver.execute(motion_env, plan)
    finally:
        public.pos[:] = original
    np.testing.assert_array_equal(ik.current_q(), before)

@pytest.mark.remote_mujoco
def test_stationary_and_multiple_stop_boundaries_use_the_same_public_inverse(motion_env):
    from vifbench.motion import MotionSolver, KeyPose, MotionPlanningError
    solver = MotionSolver()
    ik = IKSolver(motion_env)
    public = motion_env._motion_setpoint
    p, R = ik.forward(public.posture_q)
    hold = solver.plan(motion_env, [KeyPose(p, R, stop=True)])
    assert len(hold.samples) == 1
    assert hold.diagnostics['public_reference_q_error_rad'] <= .0001
    plan = solver.plan(motion_env, [KeyPose(p+[.05,.02,.03], R, stop=True),
                                   KeyPose(p+[.09,.05,.04], R, stop=True)])
    q = public.posture_q.copy()
    incoming = public.posture_target_velocity.copy()
    targets = [q.copy()]
    for sample in plan.samples:
        q = ik.solve(sample.position, sample.rotation, seed=q, collision=False,
                     converged_posture=True).q
        np.testing.assert_allclose(q, sample.q, atol=.0001, rtol=0.)
        targets.append(q.copy())
    from vifbench.motion.ik import PANDA_VELOCITY, PANDA_ACCELERATION
    velocity = np.diff(targets,axis=0)/.05
    acceleration = np.diff(np.vstack((incoming,velocity)),axis=0)/.05
    assert np.max(np.abs(velocity)/(PANDA_VELOCITY*.65)) <= 1.+1e-6
    assert np.max(np.abs(acceleration)/(PANDA_ACCELERATION*.45)) <= 1.+1e-6
    before = public.posture_q
    try:
        public.posture_q = None
        with pytest.raises(MotionPlanningError, match='physically initialized'):
            solver.plan(motion_env, [KeyPose(p,R)])
    finally:
        public.posture_q = before

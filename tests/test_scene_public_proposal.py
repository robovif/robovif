"""Endpoint proposals must retain scene QPs and post-projection acceptance."""
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.motion import IKSolver, IKError, MotionSolver, KeyPose
from tests.test_motion_solver import motion_env


def test_scene_barrier_seed_is_projected_and_rechecked_with_scoped_contact():
    calls = []
    seed, proposal, canonical = (np.full(7, x) for x in (0., .1, .2))

    class Inverse:
        model = SimpleNamespace(geom=lambda gid: SimpleNamespace(name=f'geom_{gid}'))

        def solve(self, p, r, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(q=proposal if kwargs['collision'] else canonical)

        def clearance(self, q, exclude_geoms, *, contact):
            np.testing.assert_array_equal(q, canonical)
            assert exclude_geoms == ('target',) and contact
            # Scene-aware seed was safe; canonical posture hits an obstacle.
            return False, -.002, (1, 2)

    diagnostics = {}
    with pytest.raises(IKError, match='scene clearance'):
        MotionSolver._scene_public_proposal(Inverse(), np.zeros(3), np.eye(3), seed,
            diagnostics, exclude_geoms=('target',), contact=True)
    assert diagnostics['public_endpoint_failure']['pair'] == ['geom_1', 'geom_2']
    assert calls[0]['collision'] is True
    assert calls[0]['exclude_geoms'] == ('target',) and calls[0]['contact']
    np.testing.assert_array_equal(calls[0]['seed'], seed)
    assert calls[1]['collision'] is False and calls[1]['converged_posture']
    np.testing.assert_array_equal(calls[1]['seed'], proposal)


@pytest.mark.remote_mujoco
def test_native_scene_endpoint_proposal_preserves_public_projection_and_limits(motion_env):
    ik = IKSolver(motion_env)
    before = ik.current_q().copy()
    p, r = ik.forward(motion_env._motion_setpoint.posture_q)
    plan = MotionSolver(time_stretch=1.3).plan(motion_env,
        [KeyPose(p + [.07, .025, .025], r),
         KeyPose(p + [.12, .06, .03], r, stop=True)])
    assert plan.diagnostics['scene_barrier_ik_successes'] >= 2
    assert plan.diagnostics['public_reference_q_error_rad'] <= .0001
    assert plan.diagnostics['public_target_joint_velocity_limit_ratio'] <= 1. + 1e-6
    assert plan.diagnostics['public_target_joint_acceleration_limit_ratio'] <= 1. + 1e-6
    assert plan.diagnostics['approach_spline_deviation_m'] <= .001
    np.testing.assert_array_equal(ik.current_q(), before)


@pytest.mark.remote_mujoco
def test_numerical_seed_recovery_still_requires_successful_scene_inverse(motion_env, monkeypatch):
    original = IKSolver.solve
    calls = []

    def once_trapped(self, *args, **kwargs):
        calls.append(kwargs.get('collision', True))
        if len(calls) == 1:
            raise IKError('numerical collision barrier trap')
        return original(self, *args, **kwargs)

    ik = IKSolver(motion_env)
    p, r = ik.forward(motion_env._motion_setpoint.posture_q)
    monkeypatch.setattr(IKSolver, 'solve', once_trapped)
    plan = MotionSolver(time_stretch=1.3).plan(motion_env,
        [KeyPose(p + [.06, .02, .03], r, stop=True)])
    assert calls[:4] == [True, False, True, False]
    assert plan.diagnostics['ik_endpoint_proposal_recoveries'] == 1
    assert plan.diagnostics['scene_barrier_ik_successes'] >= 1


@pytest.mark.remote_mujoco
def test_constraint_construction_error_is_not_swallowed_by_endpoint_fallback(motion_env, monkeypatch):
    import mink
    calls = []
    ik = IKSolver(motion_env)
    p, r = ik.forward(motion_env._motion_setpoint.posture_q)

    def broken_constraints(*args, **kwargs):
        calls.append(1)
        raise ValueError('malformed collision constraint matrix')

    monkeypatch.setattr(mink, 'build_ik', broken_constraints)
    with pytest.raises(ValueError, match='malformed collision constraint matrix'):
        MotionSolver().plan(motion_env, [KeyPose(p + [.05, .02, .03], r)])
    assert len(calls) == 1
    assert motion_env._motion_failed_plans[-1]['failure_type'] == 'ValueError'

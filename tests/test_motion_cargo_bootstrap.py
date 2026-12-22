"""A lagging public reference cannot weaken a physical cargo departure."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.motion import KeyPose, MotionPlanningError
from vifbench.motion.bootstrap import polynomial_rate_ratio, validated_initial_cargo_gaps
from tests.test_motion_initial_escape import _translation_env
from vifbench.motion.payload import planning_payloads


@pytest.mark.parametrize('reference_dx', [.0001, -.0001, 0.])
def test_actual_origin_bridge_is_executed_by_first_target_and_joins_without_stop(reference_dx):
    import mujoco
    env, solver, ik = _translation_env()
    # This geometric fixture has no arm actuators/gravity compensation. Give
    # its static scratch reference zero acceleration; real Panda probes retain
    # 9.81 m/s² gravity and the measured controller-produced acceleration.
    ik.model.opt.gravity[:] = 0.
    mujoco.mj_forward(ik.model, env._backend.sim.data)
    actual = env._backend.sim.data.qpos.copy()
    public = env._motion_setpoint
    public.posture_q[0] = reference_dx  # Test worse, improved, and identical initial gaps.
    public.pos, public.rot = ik.forward(public.posture_q)
    original_public = public.posture_q.copy()
    seen = []
    original_check = solver._check_path

    def check_path(ik, path, ss, *args, **kwargs):
        seen.append(np.asarray(path(ss[0])).copy())
        return original_check(ik, path, ss, *args, **kwargs)

    solver._check_path = check_path
    plan = solver.plan_with_initial_escape(env,
        [KeyPose([-.03, 0., .75], np.eye(3), stop=True)])
    detail = plan.diagnostics['cargo_reference_bridge']
    assert detail['status'] == 'reference_curve_verified'
    assert detail['first_public_sample_time_seconds'] == env.dt
    np.testing.assert_array_equal(plan.samples[0].q, detail['first_public_sample_q'])
    assert plan.samples[0].position[0] < 0. and plan.samples[0].position[2] > .7
    assert np.linalg.norm(detail['joined_velocity_rad_s']) > 1e-5
    assert detail['bridge_position_join_error_rad'] < 1e-10
    assert detail['bridge_velocity_join_error_rad_s'] < 1e-9
    assert detail['bridge_acceleration_join_error_rad_s2'] < 1e-8
    assert detail['joint_velocity_limit_ratio'] <= 1. + 1e-6
    assert detail['joint_acceleration_limit_ratio'] <= 1. + 1e-6
    assert plan.diagnostics['public_target_joint_velocity_limit_ratio'] <= 1. + 1e-6
    assert plan.diagnostics['public_target_joint_acceleration_limit_ratio'] <= 1. + 1e-6
    assert plan.diagnostics['initial_buffer_escape_verified']
    # The last collision certificate starts at actual physical q, not the
    # nominally safer virtual origin used to construct the continuation.
    np.testing.assert_array_equal(seen[-1], actual[:7])
    np.testing.assert_array_equal(env._backend.sim.data.qpos, actual)
    np.testing.assert_array_equal(public.posture_q, original_public)


def test_exact_quintic_acceleration_extrema_are_not_hidden_by_zero_endpoints():
    from scipy.interpolate import BPoly, PPoly
    q = np.zeros(7)
    end = q.copy()
    end[0] = .005
    spline = PPoly.from_bernstein_basis(BPoly.from_derivatives([0., 1.],
        [[q, q, q], [end, q, q]]))
    np.testing.assert_allclose(spline([0., 1.], nu=2), 0., atol=1e-12)
    actual = polynomial_rate_ratio(SimpleNamespace(cspl=spline), 2, np.ones(7)*.05**2)
    assert actual == pytest.approx(10/np.sqrt(3)*.005/.05**2, rel=1e-12)
    assert actual > 1.


@pytest.mark.parametrize('loss,expected', [(19.35145860915144e-9, True), (1.2e-6, False), (80e-6, False)])
def test_positive_padding_floor_uses_existing_one_micrometre_policy(loss, expected):
    env, solver, ik = _translation_env()
    ik.set_payloads(planning_payloads(env))
    q = ik.current_q()
    floors = {pair: gap for pair, (gap, nominal) in ik.initial_buffer_gaps(q, ()).items()}
    moved = q.copy()
    moved[0] += loss  # Cargo approaches the positive-gap obstacle by this amount.
    valid, distance, pair = ik.clearance(moved, minimum_distances=floors)
    assert valid is expected
    assert distance > 0.  # This policy concerns padding, never penetration.


@pytest.mark.parametrize('extra_depth,expected', [(5e-10, True), (2e-9, False)])
def test_negative_intentional_contact_cap_keeps_one_nanometre_tolerance(extra_depth, expected):
    env, solver, ik = _translation_env()
    ik.set_payloads(planning_payloads(env))
    q = ik.current_q()
    q[0] = .007 + extra_depth  # Initial6mm gap becomes1mm+extra penetration.
    valid, distance, pair = ik.clearance(q, ('obstacle',), contact=True)
    assert valid is expected
    assert distance == pytest.approx(-.001-extra_depth, abs=1e-13)


def test_cargo_bridge_cannot_open_a_new_actual_arm_or_self_margin_exception():
    cargo_pair, arm_pair = (10, 20), (1, 2)
    ik = SimpleNamespace(initial_buffer_gaps=lambda *args, **kwargs:
        {cargo_pair: (.006, .01), arm_pair: (.0003, .0005)})
    diagnostics = {'ik_initial_clearance_floors': [{'pair': list(cargo_pair), 'floor_m': .006}],
                   'cargo_reference_bridge': {}}
    with pytest.raises(MotionPlanningError, match='unapproved arm/self'):
        validated_initial_cargo_gaps(ik, np.zeros(7), (), True, diagnostics)
    assert diagnostics['cargo_reference_bridge']['unallowed_initial_padding_pairs'] == [[1, 2]]


def test_submicrometre_positive_floor_never_permits_nonpositive_geometry():
    env, solver, ik = _translation_env()
    ik.set_payloads(planning_payloads(env))
    q = ik.current_q()
    pair = next(iter(ik.initial_buffer_gaps(q, ())))
    floor = .5e-6
    q[0] = .006-floor
    assert ik.clearance(q, minimum_distances={pair: floor})[0]
    q[0] += .75e-6  #25%of1µm padding tolerance, but nowpenetrating.
    valid, distance, witness = ik.clearance(q, minimum_distances={pair: floor})
    assert not valid and distance < 0. and witness == pair


def test_scalar_bridge_search_handles_fixed_origin_offset_without_relaxing_limits():
    from vifbench.motion import MotionSolver
    from vifbench.motion.bootstrap import retime_first_bridge, build_first_bridge
    class OffsetTrajectory:
        duration=1.
        def __call__(self,t,order=0):
            q=np.zeros(7)
            q[2]=.002+.04*t if order==0 else .04 if order==1 else 0.
            return q
    solver=MotionSolver(acceleration_scale=.2)
    d={'actual_start_q':np.zeros(7).tolist(),'physical_start_qvel':np.zeros(7).tolist(),
       'physical_start_qacc':np.zeros(7).tolist(),'cargo_reference_bridge':{}}
    path=OffsetTrajectory()
    first=build_first_bridge(solver,path,2*path.duration/20,20*solver.dt/path.duration,d)
    assert first[-1]>1.
    count=retime_first_bridge(solver,path,20,d)
    assert 20<count<=80
    exact=build_first_bridge(solver,path,2*path.duration/count,count*solver.dt/path.duration,d)
    assert max(exact[-2:])<=1.+1e-6
    search=d['bridge_scalar_time_searches'][-1]
    assert search['selected_steps']==count and len(search['evaluations'])<=32
    assert all(row['steps']>=20 for row in search['evaluations'])


def test_bridge_refuses_a_transit_ceiling_incompatible_with_its_fixed_origin_offset():
    from types import SimpleNamespace
    from vifbench.motion import MotionSolver, MotionPlanningError
    from vifbench.motion.bootstrap import retime_first_bridge
    class OffsetTrajectory:
        duration = 1.
        def __call__(self, t, order=0):
            q = np.zeros(7)
            q[2] = .0001 + .04*t if order == 0 else .04 if order == 1 else 0.
            return q
    solver = MotionSolver(transit_speed_ceiling=.0001)
    diagnostics = {'actual_start_q': np.zeros(7).tolist(), 'physical_start_qvel': np.zeros(7).tolist(),
                   'physical_start_qacc': np.zeros(7).tolist(), 'cargo_reference_bridge': {}}
    ik = SimpleNamespace(tool_velocity=lambda q, dq: dq[:3])
    # Even the fixed100um offset exceeds10um of travel at this ceiling over
    # the100ms bridge. Slowing the continuation cannot erase the offset.
    with pytest.raises(MotionPlanningError, match='no feasible physical first-bridge timing'):
        retime_first_bridge(solver, OffsetTrajectory(), 20, diagnostics, ik=ik)
    assert all(row['transit_speed_ratio'] > 1. for row in diagnostics['bridge_scalar_time_searches'][0]['evaluations'])


def test_hundred_ms_initial_transition_has_explicit_local_public_budget():
    import mujoco
    env,solver,ik=_translation_env()
    data=env._backend.sim.data
    data.qpos[5]=.0008;data.qpos[6]=-.0008
    mujoco.mj_forward(ik.model,data)
    actual=data.qpos[:7].copy()
    plan=solver.plan_with_initial_escape(env,[KeyPose([-.03,0.,.75],np.eye(3),stop=True)])
    detail=plan.diagnostics['cargo_reference_bridge']
    assert detail['transition_duration_seconds']==.1
    assert detail['public_target_geometry_checked']
    assert .0001<plan.diagnostics['initial_transition_public_reference_q_error_rad']<=.001
    assert plan.diagnostics['post_transition_public_reference_q_error_rad']<=.0001
    assert detail['joint_acceleration_limit_ratio']<=1.+1e-6
    np.testing.assert_array_equal(data.qpos[:7],actual)

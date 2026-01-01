"""The public dynamics reject native transient penetration, not just oracles."""
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.envs.robot import RobotTabletopEnv
from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.motion import MotionSolver, MotionPlan, MotionSample, MotionPlanningError
from tests.test_motion_solver import motion_env


def public_tick(depth, *, observed=25):
    env = RobotTabletopEnv.__new__(RobotTabletopEnv)
    events = []
    env._motion_setpoint = SimpleNamespace(command=lambda command, size: command)
    env._motion_sim_step_originals = {}
    env._touch_setpoint = None
    env._tv_remote_state = None
    env.max_ee_step = .05
    env._require_backend = lambda: None
    env._eef_pos = lambda: np.zeros(3)
    env._pose_hold_active = lambda: False
    env._after_osc_step = lambda: events.append('after')
    env._control_sample_callback = None
    env._record_control_sample = lambda: events.append('record')

    def native_step(command):
        # End-of-control contact is clear; a transient native contact exceeded it.
        env._motion_substep_observed_steps = observed
        env._motion_substep_max_contact_depth_m = depth
        # This fake is an explicit completed sensor observation, not the old
        # accumulator's initialized zero. Native and conservative happen to
        # agree here; geometric-only faults have separate regressions below.
        env._motion_depth_observations = int(observed>0)
        env._motion_substep_native_max_contact_depth_m = depth
        env._motion_substep_native_union_max_contact_depth_m = depth
        env._motion_substep_geometric_max_contact_depth_m = depth
        events.append('physics')

    env._backend = SimpleNamespace(action_dim=7, step=native_step)
    return env, events


@pytest.mark.parametrize('depth', [.001 + 2e-9, .0012, float('nan')])
def test_public_action_rejects_observed_native_peak_without_oracle_validator(depth):
    env, events = public_tick(depth)
    with pytest.raises(PhysicalActionIncompletableError, match='conservative contact depth'):
        env._apply_osc_action(np.zeros(7), record_samples=True)
    assert events == ['physics']


@pytest.mark.parametrize('depth', [0., .001, .001 + 5e-10])
def test_public_cap_keeps_one_nanometre_numeric_tolerance(depth):
    env, events = public_tick(depth)
    env._apply_osc_action(np.zeros(7), record_samples=True)
    assert events == ['physics', 'record', 'after']


def test_missing_native_observation_is_not_a_claim_of_zero_penetration():
    env, events = public_tick(.0012, observed=0)
    env._apply_osc_action(np.zeros(7), record_samples=True)
    assert events == ['physics', 'record', 'after']
    assert env._motion_substep_observed_steps == 0


def test_preflight_rejection_is_logged_without_issuing_a_public_action():
    solver = MotionSolver()
    env = SimpleNamespace(_motion_setpoint=object(), lazy_policy_frames=False,
        step=lambda action: pytest.fail('stale plan must not step'))
    ik = SimpleNamespace(model=object())
    solver._ik = lambda *args: ik
    plan = MotionPlan([], model_identity=id(ik.model) + 1)
    with pytest.raises(MotionPlanningError, match='model changed') as caught:
        solver.execute(env, plan)
    assert len(env._motion_failed_executions) == 1
    assert env._motion_failed_executions[0]['execution_failure_stage'] == 'preflight'
    assert caught.value.diagnostics['execution_failed']
    assert env.lazy_policy_frames is False


def test_runtime_validator_failure_is_logged_once_by_public_execute():
    solver = MotionSolver()
    env = SimpleNamespace(_motion_setpoint=object())
    solver._ik = lambda *args: SimpleNamespace(runtime_metrics=lambda before: {
        'tool_step_m': 0., 'arm_scene_penetration_m': .0012})
    plan = MotionPlan([])

    def failing_tick(env, plan, **kwargs):
        plan.diagnostics['_execution_phase'] = 'control'
        solver.validate_tick(env, np.zeros(3), plan.diagnostics)

    solver._execute_checked = failing_tick
    with pytest.raises(MotionPlanningError, match='arm/scene'):
        solver.execute(env, plan)
    assert len(env._motion_failed_executions) == 1
    assert env._motion_failed_executions[0]['execution_failure_stage'] == 'control'
    assert '_execution_phase' not in env._motion_failed_executions[0]


def test_nonfinite_native_distance_remains_latched_until_public_rejection():
    env, events = public_tick(0.)
    data = SimpleNamespace(time=.002, ncon=1, contact=[SimpleNamespace(dist=float('nan'))])
    env._backend.sim = SimpleNamespace(model=object(),data=data)
    class Observations:
        def observe_pair(self,data):
            invalid=any(not np.isfinite(c.dist) for c in data.contact[:data.ncon])
            value=None if invalid else 0.
            return dict(native_depth_m=value,geometric_depth_m=value,depth_m=value,
                geometry_complete=not invalid,checked_contacts=0,unchecked_contacts=int(invalid),
                evaluations=[dict(native_depth_m=value),dict(native_depth_m=value)])
    env._motion_depth_observer=Observations()
    env._motion_substep_last_time = 0.
    env._motion_substep_max_contact_depth_m = 0.
    env._motion_substep_observed_steps = 0
    env._motion_substep_diagnostics = {'physics_steps': 0, 'maximum_all_contact_depth_m': 0.}
    env._observe_motion_touch_substep()
    data.time = .004
    data.ncon = 0  # A later clear sample cannot erase invalid observation.
    env._observe_motion_touch_substep()
    assert np.isnan(env._motion_substep_max_contact_depth_m)
    assert env._motion_substep_diagnostics['nonfinite_contact_observations'] == 1
    env._backend.step = lambda command: events.append('physics')
    with pytest.raises(PhysicalActionIncompletableError, match='conservative contact depth'):
        env._apply_osc_action(np.zeros(7), record_samples=True)


def test_failed_public_tick_retains_exact_native_numbers_and_sample_index():
    solver = MotionSolver()
    peak = .001234567893
    error = PhysicalActionIncompletableError('native transient')
    error.native_contact_depth_m = peak
    error.native_observed_steps = 25
    env = SimpleNamespace(_motion_setpoint=SimpleNamespace(posture_failures=0,
        oracle_action=lambda *args: np.zeros(7)), _eef_pos=lambda: np.zeros(3),
        dt=.05, lazy_policy_frames=False)
    env.step = lambda action: (_ for _ in ()).throw(error)
    solver._ik = lambda *args: SimpleNamespace(current_q=lambda: np.zeros(7))
    plan = MotionPlan([MotionSample(np.zeros(7), np.zeros(3), np.eye(3), .05, 1.)])
    with pytest.raises(PhysicalActionIncompletableError):
        solver.execute(env, plan)
    record = env._motion_failed_executions[0]
    assert record['failed_sample_index'] == 0 and record['failed_native_observed_steps'] == 25
    assert record['failed_native_contact_depth_m'] == peak
    assert record['maximum_substep_all_contact_penetration_m'] == peak
    assert record['execution_failure_stage'] == 'control'
    assert env.lazy_policy_frames is False


def test_displacement_rejection_also_preserves_simultaneous_native_contact_peak():
    env, events = public_tick(.001234567893)
    position = np.zeros(3)
    env._eef_pos = lambda: position.copy()
    original = env._backend.step

    def impact(command):
        original(command)
        position[2] = .06

    env._backend.step = impact
    with pytest.raises(PhysicalActionIncompletableError, match='moved EE') as caught:
        env._apply_osc_action(np.zeros(7), record_samples=True)
    assert caught.value.native_contact_depth_m == .001234567893
    assert caught.value.native_observed_steps == 25
    assert events == ['physics']


def test_recording_callback_suppression_restores_on_preflight_failure():
    solver = MotionSolver()
    first, second = object(), object()
    env = SimpleNamespace(_motion_setpoint=object(), _control_sample_callback=first,
        _capture_callback=second)
    solver._ik = lambda *args: SimpleNamespace(model=object())
    with pytest.raises(MotionPlanningError):
        solver.execute(env, MotionPlan([], model_identity=-1), record_samples=False)
    assert env._control_sample_callback is first and env._capture_callback is second


@pytest.mark.remote_mujoco
def test_record_samples_false_mutes_external_hooks_but_keeps_native_state_and_clock(motion_env):
    from vifbench.motion import KeyPose, IKSolver
    env = motion_env
    scene = env.scene
    solver = MotionSolver()

    def run(record, callback, capture=None):
        env._control_sample_callback, env._capture_callback = callback, capture
        ik = IKSolver(env)
        p, r = ik.forward(env._motion_setpoint.posture_q)
        plan = solver.plan(env, [KeyPose(p+[.02, .005, .01], r, stop=True)])
        solver.execute(env, plan, record_samples=record)
        return (env._backend.sim.data.qpos.copy(), env._backend.sim.data.qvel.copy(),
            env._motion_setpoint.posture_q.copy(), env._motion_setpoint.pos.copy(),
            float(env._backend.sim.data.time), env._sim_time, len(env._qpos_track), plan)

    actions = []
    baseline = run(True, lambda sample: actions.append(sample['action'].copy()))
    assert len(actions) == len(baseline[-1].samples)
    env.reset(scene)

    def forbidden(*args):
        pytest.fail('record_samples=False called an external training/frame hook')

    quiet = run(False, forbidden, forbidden)
    assert env._control_sample_callback is forbidden and env._capture_callback is forbidden
    for old, new in zip(baseline[:-1], quiet[:-1]):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(np.array([s.q for s in baseline[-1].samples]),
                                  np.array([s.q for s in quiet[-1].samples]))
    env._control_sample_callback = env._capture_callback = None


@pytest.mark.parametrize('conservative',[.0012,None])
def test_geometric_failure_keeps_native_literal_and_does_not_publish_unknown_geometry_as_zero(conservative):
    solver=MotionSolver()
    env=SimpleNamespace()
    error=PhysicalActionIncompletableError('geometric cap or unavailable geometry')
    error.native_contact_depth_m=.0002
    error.native_observed_steps=25
    error.conservative_contact_depth_m=conservative
    error.geometric_contact_depth_m=conservative
    error.geometry_complete=conservative is not None
    def fail(*args,**kwargs):raise error
    solver._execute_checked=fail
    plan=MotionPlan([])
    with pytest.raises(PhysicalActionIncompletableError):solver.execute(env,plan)
    row=env._motion_failed_executions[0]
    assert row['failed_native_contact_depth_m']==.0002
    assert row['failed_conservative_contact_depth_m']==conservative
    assert row['failed_geometric_contact_depth_m']==conservative
    assert row['failed_geometry_complete']==(conservative is not None)
    if conservative is None:
        assert row['failed_substep_geometry_unavailable']
        assert 'maximum_substep_all_contact_penetration_m' not in row
    else:assert row['maximum_substep_all_contact_penetration_m']==conservative


def test_unavailable_native_failure_preserves_none_and_zero_current_observations():
    solver=MotionSolver();env=SimpleNamespace()
    error=PhysicalActionIncompletableError('no current geometry observation')
    error.native_contact_depth_m=None;error.native_contact_depth_complete=False
    error.native_observed_steps=0;error.conservative_contact_depth_m=None
    error.geometric_contact_depth_m=None;error.geometry_complete=False
    def fail(*args,**kwargs):raise error
    solver._execute_checked=fail
    with pytest.raises(PhysicalActionIncompletableError):solver.execute(env,MotionPlan([]))
    row=env._motion_failed_executions[0]
    assert row['failed_native_contact_depth_m'] is None
    assert not row['failed_native_contact_depth_complete']
    assert row['failed_native_observed_steps']==0 and row['failed_sample_index'] is None
    assert row['failed_conservative_contact_depth_m'] is None
    assert 'maximum_substep_all_contact_penetration_m' not in row


@pytest.mark.parametrize('observed,phase,source,native',[
    (0,'preflight','preflight_cached_and_fresh',.00075),
    (1,'control','raw_step_cached',.0002),
])
def test_execute_retains_native_sampling_envelope_from_real_error_producer(observed,phase,source,native):
    env,_=public_tick(0.)
    env._motion_substep_observed_steps=observed;env._motion_depth_observations=1
    env._motion_substep_native_max_contact_depth_m=.0002
    env._motion_substep_native_union_max_contact_depth_m=.00075
    env._motion_substep_geometric_max_contact_depth_m=.0015
    env._motion_substep_max_contact_depth_m=.0015
    error=env._osc_physical_error('controlled geometry rejection')
    solver=MotionSolver()
    def fail(*args,**kwargs):raise error
    solver._execute_checked=fail
    with pytest.raises(PhysicalActionIncompletableError):solver.execute(env,MotionPlan([]))
    row=env._motion_failed_executions[0]
    assert row['failed_native_contact_depth_m']==native
    assert row['failed_native_contact_depth_source']==source
    assert row['failed_contact_depth_phase']==phase
    assert row['failed_native_union_contact_depth_m']==.00075
    assert row['failed_conservative_contact_depth_m']==.0015
    assert row['failed_geometry_complete']


def test_typed_native_error_diagnostics_survive_cumulative_solver_ledger():
    from vifbench.envs.native_panda import NativePhysicalActionError
    error=NativePhysicalActionError('native physical failure',diagnostics={'phase':'after_forward','pair':['a','b']})
    error.native_contact_depth_m=.0002;error.native_observed_steps=1
    error.conservative_contact_depth_m=.0012;error.geometric_contact_depth_m=.0012;error.geometry_complete=True
    error.native_contact_depth_phases=['before_control','raw_step','after_forward']
    error.contact_depth_observation_phase_counts={'before_control':1,'raw_step':1,'after_forward':1}
    solver=MotionSolver();env=SimpleNamespace()
    def fail(*args,**kwargs):raise error
    solver._execute_checked=fail
    with pytest.raises(NativePhysicalActionError):solver.execute(env,MotionPlan([]))
    row=env._motion_failed_executions[0]
    assert row['failed_native_contact_depth_phases']==['before_control','raw_step','after_forward']
    assert row['failed_contact_depth_observation_phase_counts']=={'before_control':1,'raw_step':1,'after_forward':1}
    assert row['physical_error_diagnostics']=={'phase':'after_forward','pair':['a','b']}
    assert error.diagnostics['physical_error_diagnostics']==row['physical_error_diagnostics']
    error.native_contact_depth_phases.append('later_external_mutation')
    assert row['failed_native_contact_depth_phases']==['before_control','raw_step','after_forward']

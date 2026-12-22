"""A native-physics peak cannot be hidden by a clear 20 Hz snapshot."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.motion import MotionPlanningError, MotionSolver


def _validator_env(**fields):
    env = SimpleNamespace(**fields)
    solver = MotionSolver()
    solver._ik = lambda *args: SimpleNamespace(runtime_metrics=lambda before: {
        "tool_step_m": 0., "arm_scene_penetration_m": 0.,
        "arm_self_penetration_m": 0., "payload_scene_penetration_m": 0.})
    return env, solver


@pytest.mark.parametrize('depth, rejects', [(.0009, False), (.001, False),
    (.001 + 1e-9, False), (np.nextafter(.001 + 1e-9, np.inf), True), (.0012, True)])
def test_substep_peak_enforces_one_millimetre_when_control_snapshot_is_clear(depth, rejects):
    env, solver = _validator_env(_motion_substep_max_contact_depth_m=depth,
                                 _motion_substep_observed_steps=25)
    diagnostics = {}
    if rejects:
        with pytest.raises(MotionPlanningError, match='substep contact'):
            solver.validate_tick(env, np.zeros(3), diagnostics)
        assert len(env._motion_failed_executions) == 1
    else:
        metrics = solver.validate_tick(env, np.zeros(3), diagnostics)
        assert metrics['substep_all_contact_penetration_m'] == depth
    assert diagnostics['maximum_substep_all_contact_penetration_m'] == depth
    assert diagnostics['maximum_arm_scene_penetration_m'] == 0.
    assert diagnostics['substep_contact_depth_observed_ticks'] == 1


@pytest.mark.parametrize('fields', [{}, {'_motion_substep_max_contact_depth_m': 0.},
    {'_motion_substep_max_contact_depth_m': 0., '_motion_substep_observed_steps': 0},
    {'_motion_substep_observed_steps': 25}])
def test_missing_or_unobserved_sensor_does_not_report_a_zero_substep_peak(fields):
    env, solver = _validator_env(**fields)
    diagnostics = {}
    metrics = solver.validate_tick(env, np.zeros(3), diagnostics)
    assert 'substep_all_contact_penetration_m' not in metrics
    assert 'maximum_substep_all_contact_penetration_m' not in diagnostics
    assert diagnostics['substep_contact_depth_unavailable_ticks'] == 1


@pytest.mark.parametrize('depth', [float('nan'), float('inf'), -.0001])
def test_invalid_observed_peak_is_not_silently_accepted(depth):
    env, solver = _validator_env(_motion_substep_max_contact_depth_m=depth,
                                 _motion_substep_observed_steps=25)
    with pytest.raises(ValueError, match='invalid penetration'):
        solver.validate_tick(env, np.zeros(3), {})


def test_unavailable_tick_does_not_erase_peak_or_failed_execution_prefix():
    env, solver = _validator_env(_motion_substep_max_contact_depth_m=.0008,
                                 _motion_substep_observed_steps=25)
    diagnostics = {}
    solver.validate_tick(env, np.zeros(3), diagnostics)
    env._motion_substep_observed_steps = 0
    solver.validate_tick(env, np.zeros(3), diagnostics)
    assert diagnostics['maximum_substep_all_contact_penetration_m'] == .0008
    env._motion_substep_observed_steps = 25
    env._motion_substep_max_contact_depth_m = .0012
    with pytest.raises(MotionPlanningError) as error:
        solver.validate_tick(env, np.zeros(3), diagnostics)
    assert error.value.diagnostics['executed_steps'] == 3
    assert error.value.diagnostics['substep_contact_depth_observed_ticks'] == 2
    assert error.value.diagnostics['substep_contact_depth_unavailable_ticks'] == 1
    assert env._motion_failed_executions[0] == error.value.diagnostics

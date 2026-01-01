from copy import deepcopy
import random

import numpy as np
import pytest

from vifbench.eval import runner
from vifbench.eval.reference import GoalImageMatcher, OracleAdapter
from vifbench.families.touch_in_order import generate_test_case


class NoOp:
    requires_pixels = False

    def plan(self, policy_input, env):
        pass


def test_rollout_evidence_is_complete_and_cannot_modify_scores():
    test_case = generate_test_case(133, 'a3.b1.c1.d2')
    baseline = runner.run_test_case(test_case, policy=NoOp())
    captured = []

    def observer(task, trajectory, state, row, info):
        captured.append((task, deepcopy(trajectory), deepcopy(state), row, deepcopy(info)))
        state.clear()
        info['status'] = 'corrupted by consumer'

    result = runner.run_test_case(test_case, policy=NoOp(), rollout_observer=observer)
    assert result == baseline
    assert [entry[0] for entry in captured] == list(range(test_case.k))
    assert all(entry[1] is not None and entry[2] is not None and len(entry[3]) == test_case.k for entry in captured)


def test_render_failure_has_explicit_missing_evidence(monkeypatch):
    test_case = generate_test_case(133, 'a3.b1.c1.d2')

    def fail(*args, **kwargs):
        raise runner._RenderFailure('unavailable frames')

    monkeypatch.setattr(runner, '_materialize_one_instruction_timed', fail)
    captured = []
    report = runner.run_test_case(test_case, policy=NoOp(), rollout_observer=lambda *values: captured.append(values))
    assert len(captured) == test_case.k
    assert report['failure_counts'] == {runner.STATUS_RENDER_ERROR: test_case.k}
    assert all(row[1] is None and row[2] is None and row[4]['status'] == runner.STATUS_RENDER_ERROR for row in captured)


def test_evidence_storage_failure_does_not_become_success():
    def fail(*args):
        raise OSError('evidence disk full')

    with pytest.raises(OSError, match='evidence disk full'):
        runner.run_test_case(generate_test_case(133, 'a3.b1.c1.d2'), policy=NoOp(), rollout_observer=fail)


@pytest.mark.parametrize('fail', [False, True])
def test_callback_rng_changes_are_restored_even_on_failure(fail):
    python_before, numpy_before = random.getstate(), np.random.get_state()

    def callback(*values):
        random.seed(78)
        np.random.seed(91)
        if fail:
            raise OSError('storage failure')

    if fail:
        with pytest.raises(OSError):
            runner._observe_rollout(callback)
    else:
        runner._observe_rollout(callback)
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]


def test_run_cells_binds_test_case_identity_and_preserves_report(monkeypatch):
    monkeypatch.setattr(runner, '_utc_now', lambda: '2026-10-15T00:00:00+00:00')
    kwargs = dict(family='touch_in_order', cells=['a3.b1.c1.d2'], n_test_cases=2, seed=133,
                  policy=NoOp(), execution_backend='spec', completability_filter=False)
    baseline = runner.run_cells(**kwargs)
    captured = []
    result = runner.run_cells(**kwargs, rollout_observer=lambda *values: captured.append(values))
    assert result == baseline
    expected = [(test_case.uid, i) for seed in (133, 134)
                for test_case in [generate_test_case(seed, 'a3.b1.c1.d2')] for i in range(test_case.k)]
    assert [(row[0], row[1]) for row in captured] == expected


@pytest.mark.parametrize('policy,workers,pattern', [(NoOp(), 2, 'serial'), (OracleAdapter(), 1, 'oracle')])
def test_unsupported_evidence_paths_fail_before_any_rollout(policy, workers, pattern, monkeypatch):
    monkeypatch.setattr(runner, 'run_test_case', lambda *a, **k: pytest.fail('unexpected rollout'))
    with pytest.raises(ValueError, match=pattern):
        runner.run_cells('touch_in_order', ['a3.b1.c1.d2'], 1, 133, policy,
                         workers=workers, rollout_observer=lambda *a: None)


@pytest.mark.parametrize('kwargs,pattern', [({'rollout_dir': '/missing/evidence'}, 'sidecars'),
                                          ({'policy': GoalImageMatcher()}, 'specialized')])
def test_observer_cannot_silently_replace_other_evidence_paths(kwargs, pattern):
    policy = kwargs.pop('policy', NoOp())
    with pytest.raises(ValueError, match=pattern):
        runner.run_cells('touch_in_order', ['a3.b1.c1.d2'], 1, 133, policy,
                         rollout_observer=lambda *a: None, **kwargs)


@pytest.mark.parametrize('budget,capacity,rejected', [(6135, 4096, True), (6135, 25600, False),
                                                   (25600, 25600, False), (25601, 25600, True)])
def test_transport_cannot_shorten_the_existing_evaluator_budget(monkeypatch, budget, capacity, rejected):
    class ControlPolicy(NoOp):
        control_rate_budget = True
        control_action_capacity = capacity
    monkeypatch.setattr(runner, 'require_osc_event_synthesis', lambda *a: None)
    monkeypatch.setattr(runner, '_oracle_budget', lambda *a, **k: (budget, 'unchanged test budget'))
    def env_reached(*args):
        raise RuntimeError('policy environment reached')
    monkeypatch.setattr(runner, '_env', env_reached)
    expected, message = (ValueError, 'shortens evaluator budget') if rejected else (RuntimeError, 'policy environment reached')
    with pytest.raises(expected, match=message):
        runner._execute_rollout(generate_test_case(133, 'a3.b1.c1.d2'), 0, {}, ControlPolicy(), 'robot')


@pytest.mark.parametrize('capacity', [True, 0, '25600'])
def test_invalid_control_capacity_is_rejected_before_environment(monkeypatch, capacity):
    class ControlPolicy(NoOp):
        control_rate_budget = True
        control_action_capacity = capacity
    monkeypatch.setattr(runner, 'require_osc_event_synthesis', lambda *a: None)
    monkeypatch.setattr(runner, '_oracle_budget', lambda *a, **k: (3, 'test budget'))
    monkeypatch.setattr(runner, '_env', lambda *a: pytest.fail('invalid capacity reached environment'))
    with pytest.raises(ValueError, match='positive integer'):
        runner._execute_rollout(generate_test_case(133, 'a3.b1.c1.d2'), 0, {}, ControlPolicy(), 'robot')

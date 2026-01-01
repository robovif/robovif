from __future__ import annotations

import copy

import pytest

from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.families.touch_in_order import TouchInOrderEvaluator, TouchInOrderOracle, generate_test_case


def _roll(test_case, order):
    env = SpecTabletopEnv()
    env.reset(test_case.test_scene)
    positions = {part["id"]: part["pose"]["xy"] for part in env.state()["parts"]}
    for part_id in order:
        env.step({"goto": positions[part_id]})
        env.step({"touch": True})
    return env.trajectory, env.state()


def test_wrong_order_trajectory_fails():
    test_case = generate_test_case(2, "a3.b1.c3.d2")
    task = test_case.tasks[0]
    trajectory, state = _roll(test_case, list(reversed(task.mission["order"])))
    result = TouchInOrderEvaluator().score(trajectory, state, task)
    assert not result.success and result.factor_metrics["order_lcs"] < 1.0


def test_extra_part_touch_fails():
    test_case = generate_test_case(3, "a3.b1.c3.d2")
    task = test_case.tasks[0]
    extra = next(part_id for part_id in test_case.test_scene.part_ids() if part_id not in task.mission["selection"])
    trajectory, state = _roll(test_case, [*task.mission["order"], extra])
    result = TouchInOrderEvaluator().score(trajectory, state, task)
    assert not result.success and result.violations["extra_touches"] == 1


def test_surplus_duplicate_of_selected_part_counts_as_extra():
    test_case = generate_test_case(4, "a3.b1.c3.d2")
    task = test_case.tasks[0]
    trajectory, state = _roll(test_case, [*task.mission["order"], task.mission["order"][0]])
    result = TouchInOrderEvaluator().score(trajectory, state, task)
    assert not result.success and result.violations["extra_touches"] == 1


def test_c4c_uncorrected_default_fails_and_is_reported():
    test_case = generate_test_case(5, "a3.b1.c4c.d2")
    task = test_case.tasks[0]
    trajectory, state = _roll(test_case, task.mission["default_order"])
    result = TouchInOrderEvaluator().score(trajectory, state, task)
    assert not result.success
    assert result.factor_metrics["followed_uncorrected_default"] == 1.0
    assert result.violations["followed_uncorrected_default"] == 1


def test_oracle_still_passes_strict_evaluator():
    test_case = generate_test_case(7, "a3.b1.c4c.d2")
    task = test_case.tasks[0]
    env = SpecTabletopEnv()
    env.reset(test_case.test_scene)
    trajectory = TouchInOrderOracle().run(env, task)
    assert TouchInOrderEvaluator().score(trajectory, env.state(), task).success


def test_malformed_order_outside_selection_raises():
    test_case = generate_test_case(9, "a3.b1.c3.d2")
    task = copy.deepcopy(test_case.tasks[0])
    extra = next(
        part_id
        for part_id in test_case.test_scene.part_ids()
        if part_id not in task.mission["selection"]
    )
    task.mission["order"].append(extra)
    trajectory, state = _roll(test_case, test_case.tasks[0].mission["order"])
    with pytest.raises(ValueError, match="order must be a subset of selection"):
        TouchInOrderEvaluator().score(trajectory, state, task)

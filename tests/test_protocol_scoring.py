"""End-of-budget outcomes are independent of a policy's done signal."""
from types import SimpleNamespace
from copy import deepcopy

import pytest

import vifbench.eval.runner as runner
from vifbench.eval.metrics import summarize_result_json
from vifbench.envs.tabletop import Trajectory
from vifbench.families.touch_in_order import generate_test_case


@pytest.mark.parametrize("fulfilled,outcome", [(0, "success"), (1, "confusion"), (None, "fail")])
def test_budget_end_preserves_family_judgement(monkeypatch, fulfilled, outcome):
    case = generate_test_case(130, "a3.b1.c1.d2")
    trajectory = object()
    final = {"fulfilled": fulfilled, "settled": True}
    calls = []

    class Evaluator:
        def score(self, observed_trajectory, observed_final, task):
            assert observed_trajectory is trajectory
            assert observed_final is final
            index = next(index for index, candidate in enumerate(case.tasks) if task is candidate)
            calls.append(index)
            success = fulfilled is not None and index == fulfilled
            return runner.Evaluation(success=success, score=float(success))

    monkeypatch.setattr(runner, "_family_components", lambda _: (None, Evaluator, None))
    info = {"status": runner.STATUS_BUDGET_EXHAUSTED, "stop_reason": "step_budget_exhausted"}
    row = runner._score_rollout_row(case, trajectory, final, info)
    assert calls == [0, 1, 2]
    assert [value.success for value in row] == [fulfilled == index for index in range(3)]
    # Use three copies of the same trajectory: its first instructed mission
    # yields the requested outcome, while the other rows test cross-scoring.
    report = runner._assemble_test_case_report(
        case, [row] * 3, [info] * 3, execution_backend="spec",
        policy_name="BudgetPolicy", cheating=False, delta=None,
    )
    assert report["run_info"][0]["status"] == runner.STATUS_BUDGET_EXHAUSTED
    assert report["status_counts"][runner.STATUS_BUDGET_EXHAUSTED] == 3
    assert report["failure_counts"] == {}
    assert report["scored_task_indices"] == [0, 1, 2]
    observed = ("success" if report["confusion_matrix"][0][0]
                else "confusion" if any(report["confusion_matrix"][0][1:]) else "fail")
    assert observed == outcome
    payload = {
        "schema": runner.RESULTS_SCHEMA, "family": "touch_in_order",
        "execution_backend": "spec", "policy": "BudgetPolicy", "cheating": False,
        "n_test_cases_per_cell": 1,
        "per_cell": {case.tasks[0].cell.format(): {"test_cases": [report],
            "completability": {"admitted": 1, "excluded": 0, "excluded_infra": 0}}},
    }
    # Public JSON aggregation must retain the scored row as well as the runner.
    summary = summarize_result_json(payload, bootstrap_reps=8)
    summarized = summary["cells"][case.tasks[0].cell.format()]["test_cases"][0]
    assert summarized["scored_task_indices"] == [0, 1, 2]
    assert summarized["confusion_matrix"] == report["confusion_matrix"]


@pytest.mark.parametrize("status", ["action_invalid", "physics_invalid"])
def test_invalid_execution_still_overrides_a_fulfilled_mission(monkeypatch, status):
    case = generate_test_case(130, "a3.b1.c1.d2")
    evaluator = lambda: SimpleNamespace(score=lambda *_: runner.Evaluation(True, 1.0))
    monkeypatch.setattr(runner, "_family_components", lambda _: (None, evaluator, None))
    row = runner._score_rollout_row(case, object(), {}, {"status": status})
    assert not any(value.success for value in row)


@pytest.mark.parametrize("invalid_status", ["action_invalid", "physics_invalid"])
def test_budget_end_can_fulfill_sibling_whose_own_rollout_failed(invalid_status):
    case = generate_test_case(130, "a3.b1.c1.d2")
    rows = [
        [runner.Evaluation(index == 1, float(index == 1)) for index in range(3)],
        [runner.Evaluation(False, 0.0) for _ in range(3)],
        [runner.Evaluation(index == 2, float(index == 2)) for index in range(3)],
    ]
    infos = [
        {"status": "budget_exhausted", "stop_reason": "step_budget_exhausted"},
        {"status": invalid_status, "stop_reason": "invalid_action(test)"},
        {"status": "ok", "stop_reason": "policy_done"},
    ]
    report = runner._assemble_test_case_report(
        case, rows, infos, execution_backend="spec", policy_name="MixedPolicy",
        cheating=False, delta=None,
    )
    assert report["confusion_matrix"] == [[False, True, False], [None] * 3, [False, False, True]]
    assert report["status_matrix"][0] == ["ok"] * 3
    assert report["run_info"][0]["status"] == "budget_exhausted"
    assert report["success_rate"] == pytest.approx(1 / 3)
    assert report["confusion_rate"] == pytest.approx(1 / 3)
    assert report["fail_rate"] == pytest.approx(1 / 3)
    payload = {
        "schema": runner.RESULTS_SCHEMA, "family": "touch_in_order",
        "execution_backend": "spec", "policy": "MixedPolicy", "cheating": False,
        "n_test_cases_per_cell": 1,
        "per_cell": {case.tasks[0].cell.format(): {"test_cases": [report],
            "completability": {"admitted": 1, "excluded": 0, "excluded_infra": 0}}},
    }
    summary = summarize_result_json(payload, bootstrap_reps=8)
    summarized = summary["cells"][case.tasks[0].cell.format()]["test_cases"][0]
    assert summarized["confusion_matrix"] == report["confusion_matrix"]
    for name in ("success_rate", "confusion_rate", "fail_rate"):
        assert summarized[name] == pytest.approx(report[name])


@pytest.mark.parametrize("family", [
    "wandwork", "touch_in_order", "bookcase_shelves", "box_modules",
    "desk_lamp", "paper_cut", "coloring", "pour_manner", "switchboard", "organize",
    "block_build", "train_cargo",
])
@pytest.mark.parametrize("ending", ["budget", "done", "env_done", "plan"])
def test_control_policies_are_judged_at_the_fixed_horizon(monkeypatch, family, ending):
    case = generate_test_case(130, "a3.b1.c1.d2")
    idle = [0.] * 6 + [-1. if family in ("organize", "block_build", "train_cargo") else 0.]

    class Native:
        def __init__(self):
            self.trajectory = Trajectory()
            self._sim_time = 0.0
            self.guard = None
            if family == "organize":
                self._gripper_command = -1.
            elif family in ("block_build", "train_cargo"):
                self.grip = -1.
        def configure_contact_mode(self, mode):
            self.contact_mode = mode
        def reset(self, scene):
            return self.policy_observation()
        def policy_observation(self):
            return {"controls": len(self.trajectory.actions)}
        def state(self):
            return {"controls": len(self.trajectory.actions), "settled": True}
        def set_control_step_guard(self, callback):
            self.guard = callback
        def step(self, action):
            assert action == {"osc": idle}
            if self.guard is not None:
                self.guard()
            self._sim_time += .05
            self.trajectory.actions.append(deepcopy(action))
            return self.policy_observation(), ending == "env_done", {}
        def close(self):
            pass

    class Policy:
        control_rate_budget = True
        requires_pixels = False
        def reset(self, policy_input):
            pass
        def act(self, obs):
            return {"done": True} if ending == "done" else {"osc": idle}

    class PlanPolicy:
        control_rate_budget = True
        requires_pixels = False
        def plan(self, policy_input, env):
            env.step({"osc": idle})

    class Evaluator:
        def score(self, trajectory, final, task):
            assert len(trajectory.actions) == final["controls"] == 3
            assert final["settled"]
            success = task is case.tasks[0]
            return runner.Evaluation(success, float(success))

    native = Native()
    monkeypatch.setattr(runner, "_family_name", lambda _: family)
    monkeypatch.setattr(runner, "_env", lambda *_: native)
    monkeypatch.setattr(runner, "_oracle_budget", lambda *_, **__: (3, "fixture published controls"))
    monkeypatch.setattr(runner, "require_osc_event_synthesis", lambda *_: None)
    monkeypatch.setattr(runner, "_family_components", lambda _: (None, Evaluator, None))
    trajectory, final, info = runner._execute_rollout(
        case, 0, {"text": "follow the shown motion"},
        PlanPolicy() if ending == "plan" else Policy(), "robot")
    assert info["control_steps"] == 3
    assert info["control_steps_source"] == "native_20Hz_clock"
    assert info["policy_decisions"] == (None if ending == "plan" else 3 if ending == "budget" else 1)
    assert info["status"] == (runner.STATUS_BUDGET_EXHAUSTED if ending == "budget" else runner.STATUS_OK)
    assert info["stop_reason"] == ("step_budget_exhausted" if ending == "budget" else "fixed_horizon")
    assert info["policy_stop_reason"] == {
        "done": "policy_done", "plan": "plan_returned", "env_done": "env_done",
        "budget": "step_budget_exhausted",
    }[ending]
    assert runner._score_rollout_row(case, trajectory, final, info)[0].success


@pytest.mark.parametrize("later_event", ["undo", "physics_invalid"])
def test_early_done_does_not_hide_later_changes_or_physical_invalidity(monkeypatch, later_event):
    case = generate_test_case(130, "a3.b1.c1.d2")

    class Native:
        def __init__(self):
            self.trajectory = Trajectory()
            self.fulfilled = True
        def configure_contact_mode(self, mode):
            pass
        def reset(self, scene):
            return {}
        def policy_observation(self):
            return {}
        def state(self):
            return {"fulfilled": self.fulfilled}
        def step(self, action):
            if len(self.trajectory.actions) == 1:
                if later_event == "physics_invalid":
                    raise runner.PolicyPhysicsError("invalid state during fixed-horizon settling")
                self.fulfilled = False
            self.trajectory.actions.append(deepcopy(action))
            return {}, False, {}
        def close(self):
            pass

    class Policy:
        control_rate_budget = True
        requires_pixels = False
        def reset(self, policy_input):
            pass
        def act(self, obs):
            return {"done": True}

    class Evaluator:
        def score(self, trajectory, final, task):
            return runner.Evaluation(bool(final.get("fulfilled")), float(bool(final.get("fulfilled"))))

    monkeypatch.setattr(runner, "_env", lambda *_: Native())
    monkeypatch.setattr(runner, "_oracle_budget", lambda *_, **__: (3, "fixture published controls"))
    monkeypatch.setattr(runner, "require_osc_event_synthesis", lambda *_: None)
    monkeypatch.setattr(runner, "_family_components", lambda _: (None, Evaluator, None))
    trajectory, final, info = runner._execute_rollout(
        case, 0, {"text": "finish the mission"}, Policy(), "robot")
    assert info["policy_stop_reason"] == "policy_done"
    assert info["status"] == ("physics_invalid" if later_event == "physics_invalid" else "ok")
    assert info["control_steps"] == (2 if later_event == "physics_invalid" else 3)
    assert not any(result.success for result in runner._score_rollout_row(case, trajectory, final, info))


@pytest.mark.parametrize("legacy", [False, True])
def test_invalid_model_identity_stays_unscored_in_summary(legacy):
    case = generate_test_case(130, "a3.b1.c1.d2")
    rows = [[runner.Evaluation(False, 0.0) for _ in range(3)] for _ in range(3)]
    report = runner._assemble_test_case_report(
        case, rows, [{"status": runner.STATUS_FAILED_INVALID}] + [{"status": runner.STATUS_OK}] * 2,
        execution_backend="spec", policy_name="InvalidIdentityPolicy", cheating=False, delta=None,
    )
    if legacy:
        report.pop("scoring_protocol")
        for name in ("matrix", "score_matrix", "confusion_matrix"):
            for row in report[name]:
                row[0] = None
        report["status_matrix"] = [
            [runner.STATUS_FAILED_INVALID] * 3,
            [runner.STATUS_FAILED_INVALID, runner.STATUS_OK, runner.STATUS_OK],
            [runner.STATUS_FAILED_INVALID, runner.STATUS_OK, runner.STATUS_OK],
        ]
    payload = {
        "schema": runner.RESULTS_SCHEMA, "family": "touch_in_order",
        "execution_backend": "spec", "policy": "InvalidIdentityPolicy", "cheating": False,
        "n_test_cases_per_cell": 1,
        "per_cell": {case.tasks[0].cell.format(): {"test_cases": [report],
            "completability": {"admitted": 1, "excluded": 0, "excluded_infra": 0}}},
    }
    summary = summarize_result_json(payload, bootstrap_reps=8)
    cell = summary["cells"][case.tasks[0].cell.format()]
    assert cell["test_cases"][0]["scoring_status"] == "unscored"
    assert cell["n_scored"] == 0
    assert cell["n_unscored"] == 1
    assert cell["infra_failure_counts"] == {runner.STATUS_FAILED_INVALID: 1}
    assert all(metric["estimate"] is None for metric in cell["metrics"].values())

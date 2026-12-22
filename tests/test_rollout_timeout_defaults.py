"""Task-aware per-rollout wall clock defaults (runner)."""
from __future__ import annotations

import pytest

from vifbench.eval import runner


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(runner.ROLLOUT_TIMEOUT_ENV, raising=False)
    monkeypatch.delenv(runner.RENDER_TIMEOUT_ENV, raising=False)


@pytest.mark.parametrize("family", [None, "touch_in_order", "organize", "block_build", "train_cargo", "cloth_fold", "rope_shape"])
def test_tabletop_and_unknown_families_keep_the_flat_default(family):
    if family == "block_build":
        # Real-contact construction already declares its longer planning timeout.
        assert runner._rollout_timeout_seconds(family) == 10800.0
        assert runner.DEFAULT_ROLLOUT_TIMEOUT_SECONDS == 1800.0
        return
    assert runner._rollout_timeout_seconds(family) == runner.DEFAULT_ROLLOUT_TIMEOUT_SECONDS == 1800.0


@pytest.mark.parametrize("family", ["block_build", "bookcase_shelves", "box_modules", "paper_cut", "desk_lamp",
                                  "box_modules_easy", "paper_cut_easy", "desk_lamp_easy"])
def test_furniture_families_and_their_difficulty_rows_get_the_declared_default(family):
    package, _ = runner.split_family_id(family)
    assert runner._rollout_timeout_seconds(family) == runner.FAMILY_ROLLOUT_TIMEOUT_SECONDS[package]
    assert runner._rollout_timeout_seconds(family) > runner.DEFAULT_ROLLOUT_TIMEOUT_SECONDS


def test_every_difficulty_row_resolves_to_a_declared_furniture_package():
    for row, (package, _profile) in runner.FAMILY_DIFFICULTY_ROWS.items():
        if package == "coloring":
            # coloring easy (tabletop, not furniture) keeps the ordinary default.
            assert runner._rollout_timeout_seconds(row) == runner.DEFAULT_ROLLOUT_TIMEOUT_SECONDS, row
            continue
        assert package in runner.FAMILY_ROLLOUT_TIMEOUT_SECONDS, row


@pytest.mark.parametrize("family", [None, "touch_in_order", "desk_lamp", "box_modules_easy"])
def test_env_var_overrides_every_family(monkeypatch, family):
    monkeypatch.setenv(runner.ROLLOUT_TIMEOUT_ENV, "42")
    assert runner._rollout_timeout_seconds(family) == 42.0


def test_parallel_outer_deadline_uses_the_longest_family_in_the_wave(monkeypatch):
    monkeypatch.setenv(runner.RENDER_TIMEOUT_ENV, "9")
    slack = runner.PARALLEL_STARTUP_SLACK_SECONDS
    assert runner._parallel_outer_timeout_seconds(3, 2) == pytest.approx((9 + 1800) * 2 + slack)
    assert runner._parallel_outer_timeout_seconds(3, 2, families=["touch_in_order"]) == pytest.approx((9 + 1800) * 2 + slack)
    assert runner._parallel_outer_timeout_seconds(
        3, 2, families=["touch_in_order", "desk_lamp"]
    ) == pytest.approx((9 + runner.FAMILY_ROLLOUT_TIMEOUT_SECONDS["desk_lamp"]) * 2 + slack)


def test_timeout_provenance_records_the_family_default():
    assert runner._timeout_env_values("bookcase_shelves")["seconds"]["rollout"] ==\
        runner.FAMILY_ROLLOUT_TIMEOUT_SECONDS["bookcase_shelves"]
    assert runner._timeout_env_values()["seconds"]["rollout"] == 1800.0


def test_timed_rollout_arms_the_family_default(monkeypatch):
    seen = {}

    def fake_run_with_timeout(seconds, error_factory, callback):
        seen["seconds"] = seconds
        return "ran"

    class G:
        tasks = [type("M", (), {"mission": {"family": "box_modules"}})()]

    monkeypatch.setattr(runner, "_run_with_timeout", fake_run_with_timeout)
    monkeypatch.setattr(runner, "_set_policy_rollout_seed", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_rollout_task_id", lambda *a, **k: "m")
    assert runner._execute_rollout_timed(G(), 0, {}, object(), "robot", rollout_seed=1,
                                         classify_policy_errors=False) == "ran"
    assert seen["seconds"] == runner.FAMILY_ROLLOUT_TIMEOUT_SECONDS["box_modules"]

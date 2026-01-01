"""Native furniture frames, including grip and seat macros, pay the deadline."""
from copy import deepcopy

import numpy as np
import pytest

from vifbench.envs.tabletop import Trajectory
from vifbench.eval import runner


class MacroClockEnv:
    """A public command expands into native frames guarded before mutation."""
    def __init__(self, frames=5):
        self._sim_time = 5.
        self.guard = None
        self.frames = frames
        self.changes = []
        self.calls = 0
        self.trajectory = Trajectory()
    def set_control_step_guard(self, guard):
        self.guard = guard
    def step(self, action):
        self.calls += 1
        for index in range(self.frames):
            if self.guard is not None:
                self.guard()
            self.changes.append(index)
            self._sim_time += .05
        self.trajectory.actions.append(deepcopy(action))
        return {}, False, {}
    def reset(self, scene):
        return {}
    def policy_observation(self):
        return {}
    def state(self):
        return {"frames": len(self.changes)}
    def close(self):
        pass


def test_public_macro_charges_every_native_frame_and_cannot_mutate_past_the_deadline():
    native = MacroClockEnv()
    supplied = runner._PolicyEnv(native, 3, control_rate=True)
    with pytest.raises(runner._StepBudgetExceeded):
        supplied.step({"osc": [0.] * 7})
    assert supplied.steps == len(native.changes) == 3
    assert supplied.writes == native.calls == 1
    assert supplied.control_steps_source == "native_20Hz_clock"
    assert native._sim_time == pytest.approx(5.15)
    frozen = list(native.changes)
    with pytest.raises(runner._StepBudgetExceeded):
        supplied.step({"osc": [.01, 0., 0., 0., 0., 0., 1.]})
    assert native.changes == frozen
    assert supplied.writes == native.calls == 1


def test_raw_act_stops_at_native_budget_without_an_extra_policy_decision(monkeypatch):
    from vifbench.families.touch_in_order import generate_test_case
    monkeypatch.setenv("VIF_TOUCH_LEVEL", "easy")
    monkeypatch.delenv("VIF_TOUCH_SPLIT", raising=False)
    case = generate_test_case(2, "a3.b1.c1.d2")
    native = MacroClockEnv(frames=2)
    class Policy:
        control_rate_budget = True
        def reset(self, policy_input):
            pass
        def act(self, obs):
            return {"osc": [0.] * 7}
    monkeypatch.setattr(runner, "_env", lambda *a: native)
    monkeypatch.setattr(runner, "_oracle_budget", lambda *a, **k: (4, "test native frames"))
    monkeypatch.setattr(runner, "require_osc_event_synthesis", lambda *a: None)
    _, state, info = runner._execute_rollout(case, 0, {"text": "press"}, Policy(), "robot")
    assert state["frames"] == info["control_steps"] == 4
    assert info["environment_write_attempts"] == native.calls == 2
    assert info["policy_decisions"] == 2
    assert info["status"] == runner.STATUS_BUDGET_EXHAUSTED
    assert info["control_steps_source"] == "native_20Hz_clock"


@pytest.fixture
def native_furniture(request):
    from vifbench.eval.splits import generate_test_case
    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv
    from vifbench.envs.box_arm import BoxModulesArmEnv
    family, level = request.param
    seed = 14000 if family == "box_modules" else 11000
    case = generate_test_case(family, seed, "a1.b1.c2.d7", split="heldout_scene", profile=level)
    env = BoxModulesArmEnv() if family == "box_modules" else BookcaseShelvesArmEnv()
    env.lazy_policy_frames = True
    try:
        env.reset(case.test_scene)
        yield family, env
    finally:
        env.close()


def snapshots(env):
    values = []
    env.set_control_sample_callback(lambda row: values.append(dict(
        time=row["timestamp"], qpos=env.rig.d.qpos.copy(),
        mocap=env.rig.d.mocap_pos.copy(), action=row["action"].copy())))
    return values


@pytest.mark.parametrize("native_furniture", [("box_modules", "easy"), ("box_modules", "hard")],
                         indirect=True)
def test_box_raw_close_stops_before_the_next_finger_qpos_write(native_furniture):
    _, env = native_furniture
    initial_time = env._sim_time
    samples = snapshots(env)
    supplied = runner._PolicyEnv(env, 2, control_rate=True)
    with pytest.raises(runner._StepBudgetExceeded):
        supplied.step({"osc": [0., 0., 0., 0., 0., 0., 1.]})
    assert supplied.steps == len(samples) == 2
    assert supplied.writes == 1
    assert env._sim_time - initial_time == pytest.approx(.1)
    np.testing.assert_array_equal(env.rig.d.qpos, samples[-1]["qpos"])
    np.testing.assert_array_equal(env.rig.d.mocap_pos, samples[-1]["mocap"])
    qpos, mocap = env.rig.d.qpos.copy(), env.rig.d.mocap_pos.copy()
    with pytest.raises(runner._StepBudgetExceeded):
        supplied.step({"osc": [.01, 0., 0., 0., 0., 0., -1.]})
    np.testing.assert_array_equal(env.rig.d.qpos, qpos)
    np.testing.assert_array_equal(env.rig.d.mocap_pos, mocap)
    assert len(samples) == 2


@pytest.mark.parametrize("native_furniture", [
    ("box_modules", "easy"), ("box_modules", "hard"),
    ("bookcase_shelves", "easy"), ("bookcase_shelves", "hard"),
], indirect=True)
def test_native_seat_stops_before_the_next_mocap_write(native_furniture):
    family, env = native_furniture
    initial_time = env._sim_time
    name = next(iter(env._at_cell.values())) if family == "box_modules" else env._pile[0]
    start = env.rig.get_mocap(name)
    samples = snapshots(env)
    supplied = runner._PolicyEnv(env, 2, control_rate=True)
    with pytest.raises(runner._StepBudgetExceeded):
        env.rig.seat(name, start + np.asarray([.001, .001, .001]))
    assert supplied.steps == len(samples) == 2
    assert env._sim_time - initial_time == pytest.approx(.1)
    np.testing.assert_array_equal(env.rig.d.qpos, samples[-1]["qpos"])
    np.testing.assert_array_equal(env.rig.d.mocap_pos, samples[-1]["mocap"])
    expected_fraction = (2 / 7) ** 2 * (3 - 2 * (2 / 7))
    np.testing.assert_allclose(env.rig.get_mocap(name), start + .001 * expected_fraction, atol=1e-14)
    with pytest.raises(runner._StepBudgetExceeded):
        env.rig.snap()
    assert len(samples) == 2
    np.testing.assert_array_equal(env.rig.d.mocap_pos, samples[-1]["mocap"])


@pytest.mark.parametrize("native_furniture", [("box_modules", "easy")], indirect=True)
def test_disabled_guard_preserves_the_native_grip_macro(native_furniture):
    _, env = native_furniture
    assert env._control_step_guard is None
    samples = snapshots(env)
    initial_time = env._sim_time
    env.step({"osc": [0., 0., 0., 0., 0., 0., 1.]})
    assert len(samples) == 4
    assert env._sim_time - initial_time == pytest.approx(.2)
    assert env._control_step_guard is None


@pytest.mark.parametrize("native_furniture", [
    ("box_modules", "easy"), ("box_modules", "hard"),
    ("bookcase_shelves", "easy"), ("bookcase_shelves", "hard"),
], indirect=True)
def test_interrupted_raw_release_keeps_the_object_loose_at_its_actual_deadline_pose(
        native_furniture, monkeypatch):
    family, env = native_furniture
    if family == "box_modules":
        from vifbench.families.box_modules import render as box_render
        inventory = set(env._at_cell.values())
        cell = max(env._at_cell, key=lambda value: value[1])
        name = env._at_cell.pop(cell)
        destination = box_render._cell_world(*cell, env._grid.cols, env._geom)
        env._grip_closed = True
        env._grip_command = 1.
        budget = 5  # three opening frames followed by two seating frames
    else:
        inventory = set(env._pile)
        name = env._pile.pop()
        destination = env._G._slot_world(env._slot_ids()[0])
        env._suction_on = True
        env._suction_command = 1.
        budget = 2  # the suction release itself does not animate fingers
    env._held = name
    env._held_off = np.zeros(3)
    start = np.asarray(destination, float) + np.asarray([.002, .002, .002])
    if family == "bookcase_shelves":
        start[1] = max(start[1], env._G.FRONT_Y + .06)
    env.rig.set_mocap(name, pos=start)
    # Place the held object at the release pose; isolate the real raw-release
    # macro from a preceding IK approach while retaining its native frames.
    monkeypatch.setattr(type(env), "_apply_osc_action", lambda *a, **k: True)
    samples = snapshots(env)
    initial_time = env._sim_time
    supplied = runner._PolicyEnv(env, budget, control_rate=True)
    with pytest.raises(runner._StepBudgetExceeded):
        supplied.step({"osc": [0., 0., 0., 0., 0., 0., -1.]})
    assert supplied.steps == len(samples) == budget
    assert supplied.writes == 1
    assert env._sim_time - initial_time == pytest.approx(budget * .05)
    assert env._held is None
    assert name in env._loose
    np.testing.assert_array_equal(env._loose[name], env.rig.get_mocap(name))
    np.testing.assert_array_equal(env.rig.d.mocap_pos, samples[-1]["mocap"])
    if family == "box_modules":
        assert set(env._at_cell.values()) | set(env._loose) == inventory
        assert name not in env._at_cell.values()
    else:
        assert set(env._pile) | set(env._seated.values()) | set(env._loose) == inventory
        assert name not in env._seated.values()
    event = env.trajectory.events[-1]
    assert event["kind"] == "place"
    assert event["success"] is False
    assert event.get("cell", event.get("slot")) is None
    assert event["reason"] == "deadline during seating"
    assert event["t"] == pytest.approx(env._sim_time)


@pytest.mark.parametrize("family", ["box_modules", "bookcase_shelves"])
def test_seating_wrapper_does_not_turn_unrelated_errors_into_deadline_events(family):
    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv
    from vifbench.envs.box_arm import BoxModulesArmEnv
    env = BoxModulesArmEnv() if family == "box_modules" else BookcaseShelvesArmEnv()
    class Rig:
        def seat(self, *args, **kwargs):
            raise ValueError("unrelated native error")
        def get_mocap(self, name):
            pytest.fail("non-budget exception attempted deadline inventory repair")
    with pytest.raises(ValueError, match="unrelated native error"):
        env._seat_released(Rig(), "object", np.zeros(3), {})
    assert env._loose == {}
    assert env.trajectory.events == []

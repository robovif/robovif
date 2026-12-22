"""Physics-rate touch sensing must survive control-rate contact aliasing."""
from collections import Counter
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from vifbench.envs.robot import RobotTabletopEnv, PhysicalActionIncompletableError


def _sensor_fields(env):
    env._motion_episode_native_epoch = 0.
    env._motion_contact_ticks = Counter()
    env._motion_contact_seconds = Counter()
    env._motion_substep_samples = []
    env._motion_substep_consumed = False
    env._motion_substep_max_contact_depth_m = 0.
    env._motion_substep_observed_steps = 0
    env._motion_substep_diagnostics = {"physics_steps": 0, "contact_steps": 0,
                                       "maximum_all_contact_depth_m": 0.}


def test_native_contact_lost_before_control_tick_is_counted_once_and_restored(monkeypatch):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep=".002" gravity="0 0 0"/>
      <worldbody><geom name="target_a" type="plane" size="1 1 .01"/>
      <body pos="0 0 .0097"><freejoint/>
        <geom name="finger1_collision" type="sphere" size=".01" pos="-.002 0 0" mass=".005"/>
        <geom name="finger2_collision" type="sphere" size=".01" pos=".002 0 0" mass=".005"/>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.time = 1.65
    data.qvel[2] = .4
    mujoco.mj_forward(model, data)

    class Model:
        _model = model
        geom_id2name = staticmethod(lambda gid: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid))

    class Data:
        _data = data
        def __getattr__(self, name):
            return getattr(data, name)

    class Sim:
        def __init__(self):
            self.model, self.data = Model(), Data()
        def step2(self):
            mujoco.mj_step(model, data)
        def step(self):
            self.step2()  # Both wrappers run; this must not double duration.

    sim = Sim()
    originals = {name: getattr(sim, name) for name in ("step", "step2")}
    env = RobotTabletopEnv()
    env.scene = object()
    env._motion_setpoint = object()
    env._backend = SimpleNamespace(sim=sim, close=lambda: None,
        vif_fingertip_geom_ids={model.geom("finger1_collision").id, model.geom("finger2_collision").id},
        vif_part_geom_ids={model.geom("target_a").id: "a"}, vif_table_geom_id=model.geom("target_a").id)
    monkeypatch.setattr(env, "_pose_hold_active", lambda: True)
    monkeypatch.setattr(env, "_eef_pos", lambda: data.geom_xpos[model.geom("finger1_collision").id].copy())
    _sensor_fields(env)
    env._motion_episode_native_epoch = float(data.time)
    env._sim_time = 999.  # The event must not borrow the control-rate clock.
    env._install_motion_substep_observer()
    with pytest.raises(RuntimeError, match="already installed"):
        env._install_motion_substep_observer()
    env._motion_substep_last_time = float(data.time)
    env._motion_substep_active = True
    try:
        for _ in range(25):
            sim.step()
        env._motion_substep_active = False
        assert env._relevant_contacts() == []  # The old 20 Hz sensor misses it.
        env._fold_motion_touch_substeps()
        env._fold_motion_touch_substeps()  # Public after-hook must not add twice.
        assert len(env.trajectory.events) == 1
        event = env.trajectory.events[0]
        assert event["part_id"] == "a"
        assert event['t']==pytest.approx(.002)
        assert event['native_time']==pytest.approx(1.652)
        assert event['native_time_epoch']==1.65 and event['event_index']==0
        assert len(event['tool_position'])==3
        assert event["hold"] == pytest.approx(.002)
        assert env._motion_contact_seconds["a"] == pytest.approx(.002)
        assert env._motion_contact_ticks["a"] == 1
        assert env._motion_substep_diagnostics["physics_steps"] == 25
        assert env._motion_substep_observed_steps == 25
        assert env._motion_substep_diagnostics["contact_steps"] == 1
        assert env._motion_substep_diagnostics["maximum_all_contact_depth_m"] == pytest.approx(.0003)
    finally:
        env.close()
    assert all(getattr(sim, name) == original for name, original in originals.items())
    assert "step" not in vars(sim) and "step2" not in vars(sim)
    assert env._motion_sim_step_originals == {}


def test_public_planned_touch_keeps_maximum_actual_ee_step(monkeypatch):
    env = RobotTabletopEnv()
    env.scene = object()
    position = np.zeros(3)
    env._backend = SimpleNamespace(action_dim=7, step=lambda command: position.__setitem__(2, .06), close=lambda: None)
    env._motion_setpoint = SimpleNamespace(command=lambda action, dim: action)
    env._touch_setpoint = object()  # The retained legacy helper must not bypass the new guard.
    env.max_ee_step = .05
    env._motion_contact_ticks = Counter()
    monkeypatch.setattr(env, "_pose_hold_active", lambda: True)
    monkeypatch.setattr(env, "_eef_pos", lambda: position.copy())
    monkeypatch.setattr(env, "_relevant_contacts", lambda: [])
    try:
        with pytest.raises(PhysicalActionIncompletableError, match="above"):
            env.step({"osc": np.zeros(7).tolist()})
    finally:
        env.close()


def _folding_env(monkeypatch):
    env = RobotTabletopEnv()
    env.scene = object()
    env._motion_setpoint = object()
    env._motion_sim_step_originals = {"step": lambda: None}
    _sensor_fields(env)
    monkeypatch.setattr(env, "_pose_hold_active", lambda: True)
    monkeypatch.setattr(env, "_eef_pos", lambda: np.array([0., 0., .7]))
    monkeypatch.setattr(env, "_relevant_contacts", lambda: [])
    monkeypatch.setattr(env, "_resolve_touch_contacts", lambda contacts:
                        (contacts[0]["part_id"], np.zeros(2)))
    monkeypatch.setattr(env, "_release_toy_press", lambda key: None)
    return env


def _sample(pid, *, present=True):
    return {"part_id": pid, "contacts": [{"part_id": pid, "xy": np.zeros(2)}] if present else [],
            "seconds": .002, "physics_time": 0., "observed_native_time":.002,
            "tool_position": np.array([0., 0., .9])}


@pytest.mark.parametrize("toy", [True, False])
def test_gap_preserves_toy_latch_but_separates_table_impacts(monkeypatch, toy):
    env = _folding_env(monkeypatch)
    pid = "a" if toy else None
    env._toy_slides = {"a": (0, .015)} if toy else {}
    env._motion_substep_samples = [_sample(pid), _sample(None, present=False), _sample(pid)]
    env._fold_motion_touch_substeps()
    if toy:
        assert len(env.trajectory.events) == 1
        assert env.trajectory.events[0]["hold"] == pytest.approx(.004)
        assert env._osc_toy_press == ("a", .9)  # Actual first-contact Z, not tick-end .7.
    else:
        assert len(env.trajectory.events) == 2
        assert [e["hold"] for e in env.trajectory.events] == pytest.approx([.002, .002])
    env.close()


@pytest.mark.parametrize("parts, expected_holds", [(["a"], [.012]),
                                                   (["a", "b", "a"], [.012, .002, .002])])
def test_scripted_touch_extends_existing_osc_press_without_duration_rewrite(monkeypatch, parts, expected_holds):
    env = _folding_env(monkeypatch)
    env._toy_slides = {"a": (0, .015), "b": (1, .015)}
    env.trajectory.events.append({"kind": "touch", "part_id": "a", "hold": .01})
    env._osc_toy_press = ("a", .9)
    env._osc_touch_contact_key = ("contact", "a")
    env._osc_touch_event_index = 0
    order = iter(parts)
    def servo(*args, **kwargs):
        pid = next(order)
        env._motion_substep_samples = [_sample(pid)]
        env._motion_substep_consumed = False
        env._motion_contact_seconds[pid] += .002
        env._fold_motion_touch_substeps()
    monkeypatch.setattr(env, "_servo_once", servo)
    monkeypatch.setattr(env, "_move_segment", lambda *args, **kwargs: None)
    assert env._touch(control_steps=(len(parts), 0, 1), hold_seconds=.05) == "a"
    assert [e["hold"] for e in env.trajectory.events] == pytest.approx(expected_holds)
    env.close()


def test_scripted_descent_stops_on_real_between_tick_contact(monkeypatch):
    from vifbench.envs.robot import BUTTON_PRESS_HOLD_STEPS, BUTTON_RETURN_SETTLE_STEPS
    env = _folding_env(monkeypatch)
    env._toy_slides = {"a": (0, .015)}
    calls = []
    def servo(*args, **kwargs):
        calls.append(1)
        env._motion_substep_samples = [_sample("a")]
        env._motion_substep_consumed = False
        env._motion_contact_seconds["a"] += .002
        env._fold_motion_touch_substeps()
    monkeypatch.setattr(env, "_servo_once", servo)
    monkeypatch.setattr(env, "_move_segment", lambda *args, **kwargs: None)
    assert env._touch() == "a"
    assert len(calls) == 1 + BUTTON_PRESS_HOLD_STEPS + BUTTON_RETURN_SETTLE_STEPS
    env.close()

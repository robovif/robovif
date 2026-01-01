"""Measured rest uses actual pose changes at distinct control timestamps."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.envs.robot import TABLE_TOP_Z
from vifbench.envs.robot_gripper import RobotGripperEnv
from vifbench.envs.robot_pick_place import (
    DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S,
    DEFAULT_SETTLE_LINEAR_SPEED_M_S,
    DEFAULT_SETTLE_ORIENTATION_DELTA_RAD,
    DEFAULT_SETTLE_POSITION_DELTA_M,
    DEFAULT_SETTLE_STABLE_STEPS,
    GripperOscEventDetector,
    PoseRestTracker,
)

DT = .05


def sample(tracker, timestamp, **overrides):
    values = dict(timestamp=timestamp, position=[.02, .03, .91],
                  orientation_wxyz=[1., 0., 0., 0.],
                  linear_speed_m_s=0., angular_speed_rad_s=0.)
    values.update(overrides)
    return tracker.update(**values)


def test_shared_bounds_preserve_existing_osc_detector_defaults():
    detector = GripperOscEventDetector()
    assert detector.settle_stable_steps == DEFAULT_SETTLE_STABLE_STEPS == 4
    assert detector.settle_position_delta_m == DEFAULT_SETTLE_POSITION_DELTA_M == .001
    assert detector.settle_orientation_delta_rad == DEFAULT_SETTLE_ORIENTATION_DELTA_RAD == .02
    assert detector.settle_linear_speed_m_s == DEFAULT_SETTLE_LINEAR_SPEED_M_S == .02
    assert detector.settle_angular_speed_rad_s == DEFAULT_SETTLE_ANGULAR_SPEED_RAD_S == 3.


def test_four_real_stable_intervals_allow_solver_velocity_without_pose_drift():
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        diagnostic = sample(tracker, tick * DT, angular_speed_rad_s=.577,
                            position=[.02 + tick * .0001, .03, .91],
                            orientation_wxyz=[math.cos(tick * .001), math.sin(tick * .001), 0., 0.])
        assert diagnostic["rest_stable_ticks"] == tick
    assert diagnostic["rest_stable_ticks"] >= DEFAULT_SETTLE_STABLE_STEPS
    assert diagnostic["rest_position_delta_m"] == pytest.approx(.0001)
    assert diagnostic["rest_orientation_delta_rad"] == pytest.approx(.002)
    json.dumps(diagnostic, allow_nan=False)


def test_actual_rotation_below_speed_cap_never_counts_as_rest():
    tracker = PoseRestTracker(DT)
    for tick in range(12):
        angle = 2.0 * tick * DT
        diagnostic = sample(tracker, tick * DT, angular_speed_rad_s=2.0,
                            orientation_wxyz=[math.cos(angle / 2), 0., math.sin(angle / 2), 0.])
        assert diagnostic["rest_stable_ticks"] == 0
    assert diagnostic["rest_orientation_delta_rad"] == pytest.approx(.1)
    assert diagnostic["rest_sample_status"] == "pose_drift"


def test_measured_translation_drift_rejects_an_instantaneously_small_velocity():
    tracker = PoseRestTracker(DT)
    for tick in range(8):
        diagnostic = sample(tracker, tick * DT, linear_speed_m_s=.01,
                            position=[.02 + .002 * tick, .03, .91])
        assert diagnostic["rest_stable_ticks"] == 0
    assert diagnostic["rest_position_delta_m"] == pytest.approx(.002)


def test_quaternion_sign_flip_does_not_reset_stability():
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        sign = 1 if tick % 2 else -1
        diagnostic = sample(tracker, tick * DT, orientation_wxyz=[sign, 0., 0., 0.])
        assert diagnostic["rest_stable_ticks"] == tick
    assert diagnostic["rest_orientation_delta_rad"] == 0.


def test_repeated_reads_and_subtick_samples_do_not_advance_or_shift_baseline():
    tracker = PoseRestTracker(DT)
    initial = sample(tracker, 0.)
    for _ in range(10):
        assert sample(tracker, 0.) == initial
    assert sample(tracker, DT / 2) == initial
    first = sample(tracker, DT)
    assert first["rest_stable_ticks"] == 1
    for _ in range(10):
        assert sample(tracker, DT) == first
    assert sample(tracker, 2 * DT)["rest_stable_ticks"] == 2


def test_held_and_releasing_reset_the_stable_window():
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        sample(tracker, tick * DT)
    held = sample(tracker, 5 * DT, blocked=True)
    assert held["rest_stable_ticks"] == 0
    assert held["rest_sample_status"] == "held_or_releasing"
    assert sample(tracker, 5 * DT)["rest_stable_ticks"] == 0
    assert sample(tracker, 6 * DT)["rest_stable_ticks"] == 1
    tracker.reset()
    assert sample(tracker, 7 * DT)["rest_stable_ticks"] == 0


@pytest.mark.parametrize("timestamp,status", [(1., "sample_gap"), (.1, "time_reset")])
def test_gaps_and_backwards_time_start_a_new_baseline(timestamp, status):
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        sample(tracker, tick * DT)
    diagnostic = sample(tracker, timestamp)
    assert diagnostic["rest_stable_ticks"] == 0
    assert diagnostic["rest_sample_status"] == status
    assert diagnostic["rest_position_delta_m"] is None
    assert sample(tracker, timestamp)["rest_stable_ticks"] == 0
    assert sample(tracker, timestamp + DT)["rest_stable_ticks"] == 1


@pytest.mark.parametrize("changes", [
    {"position": [math.nan, 0., 0.]},
    {"orientation_wxyz": [0., 0., 0., 0.]},
    {"orientation_wxyz": [math.nan, 0., 0., 0.]},
    {"linear_speed_m_s": math.nan}, {"angular_speed_rad_s": -1.},
    {"timestamp": math.inf},
])
def test_invalid_pose_or_motion_resets_with_json_safe_diagnostics(changes):
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        sample(tracker, tick * DT)
    values = dict(timestamp=5 * DT, **{key: value for key, value in changes.items() if key != "timestamp"})
    if "timestamp" in changes:
        values["timestamp"] = changes["timestamp"]
    diagnostic = sample(tracker, **values)
    assert diagnostic["rest_stable_ticks"] == 0
    assert diagnostic["rest_sample_status"] == "invalid_measurement"
    json.dumps(diagnostic, allow_nan=False)
    assert sample(tracker, 6 * DT)["rest_stable_ticks"] == 0


@pytest.mark.parametrize("field,value", [("linear_speed_m_s", .0201), ("angular_speed_rad_s", 3.001)])
def test_speed_bound_violation_resets_even_at_the_same_timestamp(field, value):
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        sample(tracker, tick * DT)
    assert sample(tracker, 4 * DT, **{field: value})["rest_stable_ticks"] == 0


def fake_env(family="organize"):
    env = RobotGripperEnv.__new__(RobotGripperEnv)
    env.dt = DT
    env.scene = SimpleNamespace(table={"family": family, "mission_type": "d0" if family == "organize" else "other"})
    env._objects = [{"id": "token", "spec": {"kind": "Token"}, "pose": {"xy": [.02, .03], "yaw": 0.}}]
    data = SimpleNamespace(time=0., qvel=np.zeros(6), xquat=np.array([[1., 0., 0., 0.]]))
    env._backend = SimpleNamespace(sim=SimpleNamespace(data=data))
    env._obj_body_ids = {"token": 0}
    env._obj_joint_dof = {"token": (0, 6)}
    env._obj_body_position = lambda obj_id: np.array([.02, .03, TABLE_TOP_Z + .01])
    env._organize_rest_trackers = {}
    env._held_obj = None
    env._releasing = False
    env._osc_public_step = False
    env.held_pad_torsion = False
    return env, data


def test_gripper_warmup_hook_and_recorded_state_reads_share_one_time_gated_observer():
    env, data = fake_env()
    env._sync_physics_state()  # The first observed native pose is a baseline.
    for tick in range(1, 5):
        data.time = tick * DT
        env._after_osc_step()  # Also runs for record_samples=False warmup.
        assert env._objects[0]["rest_stable_ticks"] == tick
        expected = dict(env._objects[0])
        for _ in range(3):
            env._sync_physics_state()  # Callback/state reads cannot add ticks.
            assert env._objects[0] == expected
    assert env._objects[0]["rest_stable_ticks"] == 4
    data.time = 5 * DT
    env._held_obj = "token"
    env._sync_physics_state()
    assert env._objects[0]["rest_stable_ticks"] == 0
    env._held_obj = None
    env._releasing = True
    data.time = 6 * DT
    env._sync_physics_state()
    assert env._objects[0]["rest_stable_ticks"] == 0


def test_nonorganize_gripper_state_receives_no_rest_observer_changes():
    env, data = fake_env("block_build")
    env._sync_physics_state()
    data.time = DT
    env._after_osc_step()
    assert not env._organize_rest_trackers
    assert "rest_stable_ticks" not in env._objects[0]
    assert "linear_speed_m_s" not in env._objects[0]


@pytest.mark.parametrize("changed_pose", [
    {"position": [.022, .03, .91]},
    {"orientation_wxyz": [math.cos(.05), math.sin(.05), 0., 0.]},
])
def test_same_timestamp_material_pose_edit_invalidates_the_old_stable_window(changed_pose):
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        before = sample(tracker, tick * DT)
    assert before["rest_stable_ticks"] == 4
    changed = sample(tracker, 4 * DT, **changed_pose)
    assert changed["rest_stable_ticks"] == 0
    assert changed["rest_sample_status"] == "pose_change_before_control_tick"
    assert changed["rest_sample_elapsed_s"] == 0.
    assert sample(tracker, 4 * DT, **changed_pose) == changed
    for tick in range(5, 9):
        after = sample(tracker, tick * DT, **changed_pose)
        assert after["rest_stable_ticks"] == tick - 4


def test_same_timestamp_equivalent_quaternion_is_idempotent_and_hold_resets():
    tracker = PoseRestTracker(DT)
    for tick in range(5):
        before = sample(tracker, tick * DT)
    assert sample(tracker, 4 * DT, orientation_wxyz=[-1., 0., 0., 0.]) == before
    held = sample(tracker, 4 * DT, blocked=True)
    assert held["rest_stable_ticks"] == 0
    assert held["rest_sample_status"] == "held_or_releasing"


def place_rest_env(stable_ticks=3):
    env, data = fake_env()
    env._sim_time = 10.
    env._sync_physics_state()
    for tick in range(1, stable_ticks + 1):
        data.time = tick * DT
        env._sim_time += DT
        env._after_osc_step()
    calls = []
    def servo(target, *, record_samples):
        calls.append((np.asarray(target).copy(), record_samples))
        data.time += DT
        env._sim_time += DT
        env._after_osc_step()
    env._servo_once = servo
    return env, data, calls


def test_scripted_organize_release_completes_three_stable_ticks_with_one_recorded_tick():
    env, data, calls = place_rest_env(stable_ticks=3)
    target = np.array([.02, .03, 1.0])
    before = env._sim_time
    receipt = env._settle_organize_rest(target)
    assert receipt["rested"] and receipt["control_steps"] == 1
    assert receipt["elapsed_s"] == pytest.approx(DT)
    assert env._sim_time - before == pytest.approx(DT)
    assert env._objects[0]["rest_stable_ticks"] == 4
    assert len(calls) == 1 and calls[0][1] is True
    np.testing.assert_array_equal(calls[0][0], target)


def test_scripted_organize_release_already_at_rest_adds_no_motion():
    env, data, calls = place_rest_env(stable_ticks=4)
    receipt = env._settle_organize_rest(np.array([.02, .03, 1.0]))
    assert receipt["rested"] and receipt["control_steps"] == 0
    assert receipt["elapsed_s"] == 0.
    assert not calls


@pytest.mark.parametrize("unrested", ["elevated", "held", "moving"])
def test_scripted_organize_release_preserves_failure_at_bounded_wait(unrested):
    env, data, calls = place_rest_env(stable_ticks=4)
    if unrested == "elevated":
        env._obj_body_position = lambda obj_id: np.array([.02, .03, TABLE_TOP_Z + .10])
    elif unrested == "held":
        env._held_obj = "token"
        env._osc_public_step = True  # Skip unrelated contact machinery in this fake.
    else:
        data.qvel[3] = 3.1
    receipt = env._settle_organize_rest(np.array([.02, .03, 1.0]))
    assert not receipt["rested"] and receipt["unrested_tokens"] == ["token"]
    assert receipt["control_steps"] == receipt["max_control_steps"] == 40
    assert receipt["elapsed_s"] == pytest.approx(2.)
    assert len(calls) == 40 and all(recorded for target, recorded in calls)
    from vifbench.envs.robot_pick_place import legacy_token_resting_on_table as resting_on_table
    assert not resting_on_table(env._objects[0], env._held_obj)


def test_scripted_organize_release_checks_the_last_permitted_tick():
    env, data, calls = place_rest_env(stable_ticks=0)
    data.qvel[3] = 3.1
    original_servo = env._servo_once
    def servo(target, *, record_samples):
        if len(calls) == 36:
            data.qvel[3] = 0.  # Four actual stable intervals remain: 37..40.
        original_servo(target, record_samples=record_samples)
    env._servo_once = servo
    receipt = env._settle_organize_rest(np.array([.02, .03, 1.0]))
    assert receipt["rested"] and receipt["control_steps"] == 40
    assert receipt["elapsed_s"] == pytest.approx(2.)
    assert env._objects[0]["rest_stable_ticks"] == 4


def test_scripted_rest_wait_does_not_advance_unrelated_families():
    env, data = fake_env("block_build")
    calls = []
    env._servo_once = lambda *args, **kwargs: calls.append((args, kwargs))
    assert env._settle_organize_rest(np.array([.02, .03, 1.0])) is None
    assert not calls and data.time == 0.


def test_scripted_release_waits_for_an_earlier_object_not_only_the_last_placement():
    env, data = fake_env()
    env._objects.append({"id": "last", "spec": {"kind": "Token"},
                        "pose": {"xy": [.04, .03], "yaw": 0.}})
    env._obj_body_ids["last"] = 1
    env._obj_joint_dof["last"] = (6, 12)
    data.qvel = np.zeros(12)
    data.xquat = np.array([[1., 0., 0., 0.], [1., 0., 0., 0.]])
    env._sim_time = 0.
    env._sync_physics_state()
    for tick in range(1, 5):
        data.qvel[3] = 3.1 if tick == 1 else 0.
        data.time = env._sim_time = tick * DT
        env._after_osc_step()
    assert [t["rest_stable_ticks"] for t in env._objects] == [3, 4]
    calls = []
    def servo(target, *, record_samples):
        calls.append(record_samples)
        data.time += DT
        env._sim_time += DT
        env._after_osc_step()
    env._servo_once = servo
    receipt = env._settle_organize_rest(np.array([.02, .03, 1.0]))
    assert receipt["rested"] and receipt["control_steps"] == 1
    assert calls == [True]
    assert [t["rest_stable_ticks"] for t in env._objects] == [4, 5]

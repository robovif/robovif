from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robosuite")
pytestmark = pytest.mark.remote_mujoco

from vifbench.envs.robot import RobotTabletopEnv
from vifbench.families.touch_in_order import generate_test_case


def test_public_osc_step_uses_control_callbacks_and_returns_model_observation() -> None:
    test_case = generate_test_case(41, "a1.b1.c1.d2")
    env = RobotTabletopEnv(seed=41, camera_width=16, camera_height=12)
    samples: list[dict] = []
    frames: list[np.ndarray] = []
    try:
        env.reset(test_case.test_scene)
        env.set_frame_callback(
            lambda _timestamp, frame: frames.append(np.asarray(frame).copy())
        )
        env.set_control_sample_callback(samples.append)
        command = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        obs, done, info = env.step({"osc": command})
    finally:
        env.close()

    assert not done
    assert info == {}
    assert len(samples) == len(frames) == 1
    np.testing.assert_allclose(samples[0]["action"], command, rtol=0.0, atol=0.0)
    assert samples[0]["state"].shape == (9,)
    assert samples[0]["frame_index"] == 0
    assert obs["image"].shape == (12, 16, 3)
    assert obs["image"].dtype == np.uint8
    assert obs["state"].shape == (9,)
    assert obs["state"].dtype == np.float32
    assert env.trajectory.actions[-1]["osc"] == command


def test_public_osc_records_one_event_for_a_sustained_physical_touch() -> None:
    test_case = generate_test_case(43, "a1.b1.c1.d2")
    env = RobotTabletopEnv(seed=43, camera_width=16, camera_height=12)
    try:
        initial = env.reset(test_case.test_scene)
        target = initial["parts"][0]
        xy = np.asarray(target["pose"]["xy"], dtype=float)
        env.step({"goto": xy.tolist()})
        env._move_segment(
            np.asarray([xy[0], xy[1], env.press_z], dtype=float),
            record_samples=False,
        )
        env.step({"osc": [0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 1.0]})
        env.step({"osc": [0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 1.0]})
        touches = [
            event for event in env.trajectory.events if event["kind"] == "touch"
        ]
    finally:
        env.close()

    assert len(touches) == 1
    assert touches[0]["part_id"] == target["id"]

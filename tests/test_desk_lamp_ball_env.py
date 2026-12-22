"""MuJoCo-dependent tests for the pointer-ball OSC environment (pi0.5
adaptation surface). One full oracle rollout is shared across tests via a
module fixture to keep the suite's wall-clock reasonable."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vifbench.envs.lamp_ball import (CONTACT_EPS_M, OSC_STEP_CLAMP_M,
                                     DeskLampBallEnv)
from vifbench.envs.robot_observation import CONTROL_STATE_DIM, OSC_ACTION_DIM
from vifbench.families.desk_lamp import (DeskLampEvaluator, DeskLampOracle,
                                      INIT_DEG, TOL_DEG, generate_test_case)
from vifbench.families.desk_lamp import render as R
from vifbench.families.desk_lamp import shape as lamp_shape

# desk_lamp d7_head generates ONLY at the seeds its recorded goal bank holds
# (10000+); draw them from the installed bank instead of pinning literals.
_BANK_SEEDS = lamp_shape.goalbank_seeds()
SCENE_SEED = _BANK_SEEDS[0]
ROLLOUT_SEED = _BANK_SEEDS[1]


@pytest.fixture(scope="module")
def oracle_rollout():
    """Full reference rollout on the robot execution_backend, with control samples.

    The fixture seed is a physically COMPLETABLE test_case (the pattern:
    oracle completability on the physical execution_backend is an admission filter,
    and only admitted test_cases are evaluated there)."""
    test_case = generate_test_case(ROLLOUT_SEED, "a1.b1.c1.d7")
    env = DeskLampBallEnv(seed=int(test_case.test_scene.seed))
    samples: list[dict] = []
    env.reset(test_case.test_scene)
    env.set_control_sample_callback(samples.append)
    trajectory = DeskLampOracle().run(env, test_case.tasks[0])
    final_state = env.state()
    verdict = DeskLampEvaluator().score(
        trajectory, final_state, test_case.tasks[0]
    )
    yield {
        "test_case": test_case,
        "samples": samples,
        "trajectory": trajectory,
        "final_state": final_state,
        "verdict": verdict,
        "pen_min": float(env.rig.pen_min),
    }
    env.close()


def test_reset_state_matches_spec_env_contract():
    test_case = generate_test_case(SCENE_SEED, "a1.b1.c1.d7")
    env = DeskLampBallEnv(seed=0)
    try:
        state = env.reset(test_case.test_scene)
        assert state["family"] == "desk_lamp"
        assert state["scheme"] == test_case.test_scene.table["lamp"]["scheme"]
        # the hard row starts each test case from its own sampled pose
        assert np.allclose(state["joints_deg"], test_case.test_scene.table["lamp"]["init_deg"], atol=1e-6)
        obs = env.policy_observation()
        assert obs["image"].shape == (R.FRAME_H, R.FRAME_W, 3)
        assert obs["image"].dtype == np.uint8
        assert obs["state"].shape == (CONTROL_STATE_DIM,)
        assert np.allclose(obs["state"][3:7], [1.0, 0.0, 0.0, 0.0])
        assert np.allclose(obs["state"][7:9], [0.0, 0.0])
    finally:
        env.close()


def test_oracle_rollout_succeeds_on_the_physical_backend(oracle_rollout):
    verdict = oracle_rollout["verdict"]
    assert verdict.success is True
    assert verdict.score > 0.9
    assert oracle_rollout["pen_min"] >= -.001-1e-9


def test_oracle_rollout_emits_replayable_control_samples(oracle_rollout):
    samples = oracle_rollout["samples"]
    assert len(samples) > 50
    for sample in samples:
        action = np.asarray(sample["action"])
        assert action.shape == (OSC_ACTION_DIM,)
        assert np.isfinite(action).all()
        assert float(np.linalg.norm(action[:3])) <= OSC_STEP_CLAMP_M + 1e-6
        assert np.allclose(action[3:], 0.0)
        assert np.asarray(sample["state"]).shape == (CONTROL_STATE_DIM,)
    times = [sample["timestamp"] for sample in samples]
    assert all(b > a for a, b in zip(times, times[1:]))


def test_nudge_events_record_measured_angles(oracle_rollout):
    events = [
        event
        for event in oracle_rollout["trajectory"].events
        if event.get("kind") == "nudge"
    ]
    assert events
    last_per_joint = {}
    for event in events:
        assert "measured_deg" in event and "target_deg" in event
        last_per_joint[event["joint"]] = event
    # pass-1 events may end off-target (a firm press can disturb an
    # earlier joint; pass 2 repairs it) -- the contract is that the LAST
    # nudge of every joint lands within the family tolerance of the task's
    # GOAL. The default solver pursues the achieved goal directly; only
    # explicit legacy mode uses the old calibrated commanded angle.
    goal_deg = oracle_rollout["test_case"].tasks[0].mission["goal_deg"]
    for joint, event in last_per_joint.items():
        assert abs(event["measured_deg"] - goal_deg[joint]) <= TOL_DEG


def test_osc_action_contract():
    test_case = generate_test_case(SCENE_SEED, "a1.b1.c1.d7")
    env = DeskLampBallEnv(seed=0)
    try:
        env.reset(test_case.test_scene)
        with pytest.raises(ValueError):
            env.step({"osc": [0.0] * 6})
        with pytest.raises(ValueError):
            env.step({"osc": [float("nan")] * OSC_ACTION_DIM})
        with pytest.raises(ValueError):
            env.step({"grip": True})
        before = env.rig.ball().copy()
        obs, done, info = env.step(
            {"osc": [1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0]}
        )
        assert done is False
        moved = float(np.linalg.norm(env.rig.ball() - before))
        assert moved <= OSC_STEP_CLAMP_M + 1e-6
        assert info["rotation_ignored"] is True
        assert info["gripper_ignored"] is True
        assert obs["image"].shape == (R.FRAME_H, R.FRAME_W, 3)
    finally:
        env.close()


def _canonical_start(scene):
    """The press geometry below is laid out for the canonical INIT_DEG pose;
    the hard row now samples a start pose per test case (initvar.py)."""
    from vifbench.core.scene import Scene

    value = scene.to_dict()
    value["table"]["lamp"]["init_deg"] = [float(v) for v in INIT_DEG]
    return Scene.from_dict(value)


def test_raw_press_moves_the_elbow_and_synthesizes_the_event():
    test_case = generate_test_case(SCENE_SEED, "a1.b1.c1.d7")
    env = DeskLampBallEnv(seed=0)
    try:
        env.reset(_canonical_start(test_case.test_scene))
        rig = env.rig
        kk = R.fk(rig.lamp_th())
        pos, rot = kk["lp_arm2"]
        target = pos + rot @ np.array([R.SPEC["arm_w"], 0.0, 0.88 * R.SPEC["L2"]])
        approach = target + np.array([0.06, 0.0, 0.0])
        for _ in range(60):
            step = approach - rig.ball()
            if float(np.linalg.norm(step)) < 0.004:
                break
            env.step({"osc": list(step) + [0.0, 0.0, 0.0, 0.0]})
        before = np.degrees(rig.lamp_th())
        for _ in range(90):
            env.step({"osc": [-0.004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
        after = np.degrees(rig.lamp_th())
        # a press on the upper arm2 bar torques the shoulder AND the elbow
        # (physical contact selects the yielding detent); together they must move
        moved = abs(after[1] - before[1]) + abs(after[2] - before[2])
        assert moved > 5.0, (before.tolist(), after.tolist())
        assert env.rig.pen_min >= -.001-1e-9
        env.finalize_osc_events()
        synthesized = [
            event
            for event in env.trajectory.events
            if event.get("synthesized") is True
        ]
        assert synthesized
        assert any(event["joint"] in (1, 2) for event in synthesized)
        assert all(
            event["contract"] == DeskLampBallEnv.osc_event_synthesis_contract
            for event in synthesized
        )
    finally:
        env.close()


def test_semantic_samples_replay_through_raw_osc(oracle_rollout):
    """The honesty roundtrip: the recorded per-frame ball displacements,
    replayed as raw OSC on a fresh env, must land every joint within the
    family tolerance of the semantic rollout's final pose."""
    test_case = oracle_rollout["test_case"]
    reference = np.asarray(oracle_rollout["final_state"]["joints_deg"])
    env = DeskLampBallEnv(seed=int(test_case.test_scene.seed))
    try:
        env.reset(test_case.test_scene)
        for sample in oracle_rollout["samples"]:
            action = [float(v) for v in np.asarray(sample["action"])]
            env.step({"osc": action})
        replayed = np.asarray(env.state()["joints_deg"])
        gap = np.abs(replayed - reference)
        np.testing.assert_array_equal(replayed, reference)
        assert env.rig.pen_min >= -.001-1e-9
    finally:
        env.close()


def test_osc_synthesis_gate_admits_desk_lamp():
    from vifbench.eval.runner import (require_osc_event_synthesis,
                                      robot_env_class_for_family)

    assert robot_env_class_for_family("desk_lamp") is DeskLampBallEnv
    require_osc_event_synthesis("desk_lamp")


def test_contact_eps_is_tighter_than_the_barrier():
    assert CONTACT_EPS_M < R.DEPTH_HARD

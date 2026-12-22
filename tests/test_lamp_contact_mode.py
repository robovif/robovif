"""ContactGuard and ContactMode contract for DeskLampBallEnv."""
from __future__ import annotations

import importlib.util

import mujoco
import numpy as np
import pytest

from vifbench.core.instruction import Instruction
from vifbench.envs.contact_mode import (
    ContactGuard,
    ContactMode,
    PolicyPhysicsError,
    require_strict_contact,
)
from vifbench.envs.lamp_ball import OSC_STEP_CLAMP_M, DeskLampBallEnv
from vifbench.eval import runner
from vifbench.families.desk_lamp import DeskLampEvaluator, DeskLampOracle, render as R
from vifbench.families.desk_lamp.generator import generate_test_case


def _lamp_case(monkeypatch, *, seed: int = 12001, profile: str = "base", split: str = "heldout_mission"):
    monkeypatch.setenv("VIF_LAMP_SPLIT", split)
    monkeypatch.setenv("VIF_LAMP_DEMO_TRANSFORM", "")
    return generate_test_case(seed, "a1.b1.c1.d7", profile=profile)


def _clamped_step(delta: np.ndarray, cap_m: float = 0.025) -> list[float]:
    v = np.asarray(delta, dtype=float)
    n = float(np.linalg.norm(v))
    if n > cap_m:
        v = v * (cap_m / n)
    return v.tolist() + [0.0, 0.0, 0.0, 0.0]


def _arm2_approach_and_frame(env: DeskLampBallEnv):
    rig = env._require_reset()
    kk = R.fk(rig.lamp_th())
    pos, rot = kk["lp_arm2"]
    target = pos + rot @ np.array([R.SPEC["arm_w"], 0.0, 0.85 * R.SPEC["L2"]])
    normal = rot @ np.array([1.0, 0.0, 0.0])
    tangent = rot @ np.array([0.0, 1.0, 0.0])
    approach = target + normal * 0.05
    return approach, normal, tangent


def _integration_snapshot(rig):
    spec = rig._mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(rig._mj.mj_stateSize(rig.m, spec))
    rig._mj.mj_getState(rig.m, rig.d, state, spec)
    return state, rig.hold_q.copy(), rig.m.dof_damping.copy(), rig._released


def test_contact_mode_lifecycle_and_validation(monkeypatch):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    assert isinstance(env, ContactGuard)
    assert env.contact_mode is ContactMode.STRICT
    assert env.contact_limit_m == pytest.approx(0.001)

    with pytest.raises(TypeError, match="ContactMode"):
        env.configure_contact_mode("policy_evaluation")

    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    assert env.contact_mode is ContactMode.POLICY_EVALUATION
    assert env.contact_limit_m == pytest.approx(0.020)

    try:
        env.reset(case.test_scene)
        # Keep rig.depth_hard at 0.001 so render.py strict checks never regress to 4 mm legacy.
        assert env.rig.depth_hard == pytest.approx(0.001)
        assert env._policy_max_penetration_m == 0.0
        assert env._policy_penetration_complete is True
        for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"):
            assert env.rig.d.warning[getattr(mujoco.mjtWarning, name)].number == 0

        with pytest.raises(RuntimeError, match="before resetting"):
            env.configure_contact_mode(ContactMode.STRICT)
        with pytest.raises(TypeError, match="ContactMode"):
            env.configure_contact_mode("strict")
    finally:
        env.close()

    # Reconfiguring after close() is permitted (matches BlockBuildEnv).
    env.configure_contact_mode(ContactMode.STRICT)
    assert env.contact_mode is ContactMode.STRICT

    # Legacy motion_solver=False refuses policy evaluation.
    legacy = DeskLampBallEnv(motion_solver=False)
    legacy.configure_contact_mode(ContactMode.STRICT)
    with pytest.raises(ValueError, match="motion-solver"):
        legacy.configure_contact_mode(ContactMode.POLICY_EVALUATION)


def test_oracle_and_nudge_require_strict_contact(monkeypatch):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    with pytest.raises(ValueError, match="STRICT"):
        require_strict_contact(env)
    with pytest.raises(ValueError, match="STRICT"):
        require_strict_contact(runner._PolicyEnv(env, 1))
    try:
        env.reset(case.test_scene)
        before = env.state()
        with pytest.raises(ValueError, match="STRICT"):
            DeskLampOracle().run(env, case.tasks[0])
        with pytest.raises(ValueError, match="STRICT"):
            DeskLampOracle().run(runner._PolicyEnv(env, 10), case.tasks[0])
        with pytest.raises(ValueError, match="STRICT"):
            env.step({"nudge": [2, -25.0]})
        with pytest.raises(runner._InvalidAction, match="STRICT"):
            runner._PolicyEnv(env, 10).step({"nudge": [2, -25.0]})
        assert env.state() == before
    finally:
        env.close()


@pytest.mark.parametrize(
    "mode,depth,refuses",
    [
        (ContactMode.STRICT, 0.00101, True),
        (ContactMode.POLICY_EVALUATION, 0.005, False),
        (ContactMode.POLICY_EVALUATION, 0.020, False),
        (ContactMode.POLICY_EVALUATION, 0.02001, True),
    ],
)
def test_contact_depth_bounds_and_penetration_tracking(monkeypatch, mode, depth, refuses):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(mode)
    try:
        env.reset(case.test_scene)
        # Desk top is at z=0.72, ball radius is 0.012.
        env.rig.set_ball([0.20, 0.0, R.DESK_TOP + R.BALL_R - depth])
        env.rig._mj.mj_forward(env.rig.m, env.rig.d)
        clock_before = float(env.rig.d.time)
        if refuses:
            with pytest.raises(runner.PhysicalActionIncompletableError) as caught:
                env.step({"osc": [0.0] * 7})
            if mode is ContactMode.POLICY_EVALUATION:
                assert isinstance(caught.value, PolicyPhysicsError)
                assert getattr(caught.value, "vif_status", None) == "physics_invalid"
            else:
                assert isinstance(caught.value, R.ContactSafetyRefusal)
                assert getattr(caught.value, "vif_status", None) is None
        else:
            env.step({"osc": [0.0] * 7})
            assert float(env.rig.d.time) - clock_before == pytest.approx(0.05, abs=1e-12)
        assert env._policy_max_penetration_m == pytest.approx(depth, abs=1e-6)
        assert env._policy_penetration_complete is True
    finally:
        env.close()


@pytest.mark.parametrize("depth", [0.005, 0.020])
def test_policy_evaluation_escapes_cleanly_from_deep_contact(monkeypatch, depth):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    try:
        env.reset(case.test_scene)
        env.rig.set_ball([0.20, 0.0, R.DESK_TOP + R.BALL_R - depth])
        env.rig._mj.mj_forward(env.rig.m, env.rig.d)
        env.step({"osc": [0.0, 0.0, 0.025, 0.0, 0.0, 0.0, 0.0]})
        assert env.rig.measure() > 0.004
        assert env._policy_max_penetration_m == pytest.approx(depth, abs=1e-6)
    finally:
        env.close()


def test_saturated_50mm_actions_never_false_trigger_step_guard(monkeypatch):
    """Saturated 50 mm commands under the uniform Furniture contract pass without false step-guard faults."""
    assert OSC_STEP_CLAMP_M == pytest.approx(0.050)
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    try:
        env.reset(case.test_scene)
        # Keep the pointer ball high in free space away from the desk and lamp.
        anchor = np.array([0.55, -0.35, 1.35], dtype=float)
        saturated_cmds = [
            [0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.1, 0.1, -0.1, 0.2, -0.3, 0.4, 1.0],
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.03, 0.03, 0.03, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        ]
        rng = np.random.default_rng(20261217)
        for _ in range(20):
            v = rng.uniform(-10.0, 10.0, 3)
            saturated_cmds.append(v.tolist() + [0.0, 0.0, 0.0, 0.0])

        for cmd in saturated_cmds:
            env.rig.set_ball(anchor)
            env.rig._mj.mj_forward(env.rig.m, env.rig.d)
            before = env.rig.ball()
            env.step({"osc": cmd})
            moved = float(np.linalg.norm(env.rig.ball() - before))
            assert moved == pytest.approx(OSC_STEP_CLAMP_M, abs=1e-9)
            assert moved <= OSC_STEP_CLAMP_M + 1e-9
    finally:
        env.close()


def test_saturated_50mm_contact_push_and_escape(monkeypatch):
    """Saturated 50 mm pushes and deep-contact escapes obey both the 50 mm step guard and 20 mm depth cap."""
    case = _lamp_case(monkeypatch, seed=12001, profile="base")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    try:
        env.reset(case.test_scene)
        # 50 mm saturated upward escape from 20 mm desk penetration.
        env.rig.set_ball([0.20, 0.0, R.DESK_TOP + R.BALL_R - 0.020])
        env.rig._mj.mj_forward(env.rig.m, env.rig.d)
        before = env.rig.ball()
        env.step({"osc": [0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0]})
        moved = float(np.linalg.norm(env.rig.ball() - before))
        assert moved == pytest.approx(OSC_STEP_CLAMP_M, abs=1e-9)
        assert env.rig.measure() > 0.029
        assert env._policy_max_penetration_m == pytest.approx(0.020, abs=1e-6)

        # Reset and drive repeated saturated 50 mm inward pushes into arm2.
        env.reset(case.test_scene)
        approach, normal, _ = _arm2_approach_and_frame(env)
        for _ in range(30):
            step = approach - env.rig.ball()
            if float(np.linalg.norm(step)) < 0.004:
                break
            env.step({"osc": step.tolist() + [0.0, 0.0, 0.0, 0.0]})
        for _ in range(40):
            before = env.rig.ball()
            env.step({"osc": (-normal * 0.15).tolist() + [0.0, 0.0, 0.0, 0.0]})
            assert float(np.linalg.norm(env.rig.ball() - before)) <= OSC_STEP_CLAMP_M + 1e-9
        assert env._policy_max_penetration_m < 0.005
        assert env._policy_penetration_complete is True
    finally:
        env.close()


@pytest.mark.parametrize(
    "fault",
    [
        "qvel_nan",
        "qvel_inf",
        "qvel_neg_inf",
        "qvel_explode",
        "qpos_nan",
        "mocap_nan",
        "badqacc",
        "nonfinite_measure",
        "nonfinite_torque",
        "post_step_explode",
        "trial_and_live_explode",
        "teleport_51mm",
        "teleport_80mm",
    ],
)
def test_policy_numerical_blowups_raise_physics_invalid(monkeypatch, fault):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    try:
        env.reset(case.test_scene)
        rig = env.rig
        if fault == "qvel_nan":
            rig.d.qvel[0] = np.nan
        elif fault == "qvel_inf":
            rig.d.qvel[0] = np.inf
        elif fault == "qvel_neg_inf":
            rig.d.qvel[0] = -np.inf
        elif fault == "qvel_explode":
            rig.d.qvel[0] = 1001.0
        elif fault == "qpos_nan":
            rig.d.qpos[0] = np.nan
        elif fault == "mocap_nan":
            rig.d.mocap_pos[rig.mc, 0] = np.nan
        elif fault == "badqacc":
            rig.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 1
        elif fault == "nonfinite_measure":
            monkeypatch.setattr(rig, "measure", lambda: float("nan"))
        elif fault == "nonfinite_torque":
            monkeypatch.setattr(rig, "_contact_torques", lambda: np.full(5, np.nan))
        elif fault == "post_step_explode":
            live = rig.d
            orig_step = rig._mj.mj_step

            def exploding_step(m, d):
                orig_step(m, d)
                if d is live:
                    d.qvel[rig.lj_d[2]] = 1500.0

            monkeypatch.setattr(rig._mj, "mj_step", exploding_step)
        elif fault == "trial_and_live_explode":
            orig_step = rig._mj.mj_step

            def exploding_all_step(m, d):
                orig_step(m, d)
                d.qvel[rig.lj_d[2]] = 1500.0

            monkeypatch.setattr(rig._mj, "mj_step", exploding_all_step)
        elif fault in ("teleport_51mm", "teleport_80mm"):
            # Models mj_resetData resetting mocap_pos away from the commanded step.
            jump = 0.051 if fault == "teleport_51mm" else 0.08
            live = rig.d
            orig_frame = rig._continuous_frame

            def teleporting_frame(start, target):
                ok = orig_frame(start, target)
                if rig.d is live:
                    rig.set_ball(start + np.array([jump, 0.0, 0.0]))
                return ok

            monkeypatch.setattr(rig, "_continuous_frame", teleporting_frame)

        with pytest.raises(PolicyPhysicsError) as caught:
            env.step({"osc": [0.0] * 7})
        assert getattr(caught.value, "vif_status", None) == "physics_invalid"
        if fault == "trial_and_live_explode":
            assert "20 mm cap" not in str(caught.value)
            assert "unstable" in str(caught.value)
    finally:
        env.close()


def test_nan_action_remains_invalid_action_not_physics_invalid(monkeypatch):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    env.lazy_policy_frames = True
    env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    try:
        env.reset(case.test_scene)
        with pytest.raises(runner._InvalidAction):
            runner._PolicyEnv(env, 2).step({"osc": [float("nan")] * 7})
    finally:
        env.close()


def test_strict_and_policy_public_replay_parity(monkeypatch):
    """Clean compliant pushes produce byte-identical states in STRICT and POLICY_EVALUATION."""
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    # Build a realistic approach + truncated compliant push + zero-action sequence.
    probe = DeskLampBallEnv(seed=int(case.test_scene.seed))
    probe.lazy_policy_frames = True
    try:
        probe.reset(case.test_scene)
        approach, normal, _ = _arm2_approach_and_frame(probe)
        commands = []
        for _ in range(50):
            step = approach - probe.rig.ball()
            if float(np.linalg.norm(step)) < 0.004:
                break
            cmd = _clamped_step(step, cap_m=0.025)
            commands.append(cmd)
            probe.step({"osc": cmd})
        for _ in range(20):
            cmd = (-normal * 0.008).tolist() + [0.0, 0.0, 0.0, 0.0]
            commands.append(cmd)
            probe.step({"osc": cmd})
        for _ in range(5):
            cmd = [0.0] * 7
            commands.append(cmd)
            probe.step({"osc": cmd})
    finally:
        probe.close()

    snapshots = {}
    for mode in (ContactMode.STRICT, ContactMode.POLICY_EVALUATION):
        env = DeskLampBallEnv(seed=int(case.test_scene.seed))
        env.lazy_policy_frames = True
        env.configure_contact_mode(mode)
        try:
            env.reset(case.test_scene)
            for cmd in commands:
                env.step({"osc": cmd})
            snapshots[mode] = (_integration_snapshot(env.rig), env.state(), env.rig.pen_min)
        finally:
            env.close()

    (s_state, s_hold, s_damp, s_rel), s_obs, s_pen = snapshots[ContactMode.STRICT]
    (p_state, p_hold, p_damp, p_rel), p_obs, p_pen = snapshots[ContactMode.POLICY_EVALUATION]
    np.testing.assert_array_equal(s_state, p_state)
    np.testing.assert_array_equal(s_hold, p_hold)
    np.testing.assert_array_equal(s_damp, p_damp)
    assert s_rel == p_rel
    assert s_obs == p_obs
    assert s_pen == p_pen and s_pen >= -0.001 - 1e-9


@pytest.mark.skipif(importlib.util.find_spec("toppra") is None, reason="toppra required for oracle rollout")
def test_strict_oracle_demo_replays_byte_identically_in_policy_mode(monkeypatch):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    samples = []
    oracle_env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    oracle_env.lazy_policy_frames = True
    try:
        oracle_env.reset(case.test_scene)
        oracle_env.set_control_sample_callback(lambda s: samples.append(np.asarray(s["action"]).copy()))
        traj = DeskLampOracle().run(oracle_env, case.tasks[0])
        oracle_state = oracle_env.state()
        assert DeskLampEvaluator().score(traj, oracle_state, case.tasks[0]).success
        oracle_snap = _integration_snapshot(oracle_env.rig)
    finally:
        oracle_env.close()

    assert samples
    assert all(float(np.linalg.norm(action[:3])) <= 0.025 + 1e-6 for action in samples)

    for mode in (ContactMode.STRICT, ContactMode.POLICY_EVALUATION):
        env = DeskLampBallEnv(seed=int(case.test_scene.seed))
        env.lazy_policy_frames = True
        env.configure_contact_mode(mode)
        try:
            env.reset(case.test_scene)
            for action in samples:
                env.step({"osc": action.tolist()})
            snap = _integration_snapshot(env.rig)
            np.testing.assert_array_equal(snap[0], oracle_snap[0])
            np.testing.assert_array_equal(snap[1], oracle_snap[1])
            np.testing.assert_array_equal(snap[2], oracle_snap[2])
            assert snap[3] == oracle_snap[3]
            assert env.state() == oracle_state
        finally:
            env.close()


def test_heldout_mission_12001_step34_inertia_and_zero_padding(monkeypatch):
    """Reproduces the base seed 12001 step-34 ContactSafetyRefusal in STRICT and verifies POLICY_EVALUATION."""
    case = _lamp_case(monkeypatch, seed=12001, profile="base")
    assert case.k >= 2

    # Compute approach target from initial scene pose.
    tmp = DeskLampBallEnv(seed=int(case.test_scene.seed))
    tmp.lazy_policy_frames = True
    try:
        tmp.reset(case.test_scene)
        approach, _, _ = _arm2_approach_and_frame(tmp)
    finally:
        tmp.close()

    # Pre-fix failure mode still strictly refused in ContactMode.STRICT.
    strict_env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    strict_env.lazy_policy_frames = True
    try:
        strict_env.reset(case.test_scene)
        with pytest.raises(R.ContactSafetyRefusal, match="no safe 1mm"):
            for _ in range(50):
                step = approach - strict_env.rig.ball()
                strict_env.step({"osc": _clamped_step(step, cap_m=0.025)})
    finally:
        strict_env.close()

    # In ContactMode.POLICY_EVALUATION, approach + fixed-horizon zero-action padding succeed cleanly.
    policy_env = DeskLampBallEnv(seed=int(case.test_scene.seed))
    policy_env.lazy_policy_frames = True
    policy_env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    try:
        policy_env.reset(case.test_scene)
        for _ in range(50):
            step = approach - policy_env.rig.ball()
            policy_env.step({"osc": _clamped_step(step, cap_m=0.025)})
        for _ in range(40):
            policy_env.step({"osc": [0.0] * 7})
        assert 0.001 < policy_env._policy_max_penetration_m < 0.005
        assert policy_env._policy_penetration_complete is True
    finally:
        policy_env.close()


def test_nonworsening_compliance_prevents_tunneling_across_seeds(monkeypatch):
    """Constant inward pushing + tangential slide + zero padding cannot ratchet penetration to 20 mm."""
    for profile, seed in (("easy", 12000), ("easy", 12001), ("base", 12000), ("base", 12001)):
        case = _lamp_case(monkeypatch, seed=seed, profile=profile)
        env = DeskLampBallEnv(seed=int(case.test_scene.seed))
        env.lazy_policy_frames = True
        env.configure_contact_mode(ContactMode.POLICY_EVALUATION)
        try:
            env.reset(case.test_scene)
            approach, normal, tangent = _arm2_approach_and_frame(env)
            for _ in range(50):
                step = approach - env.rig.ball()
                if float(np.linalg.norm(step)) < 0.004:
                    break
                env.step({"osc": _clamped_step(step, cap_m=0.025)})
            for _ in range(60):
                env.step({"osc": (-normal * 0.010).tolist() + [0.0, 0.0, 0.0, 0.0]})
            for _ in range(20):
                env.step({"osc": (tangent * 0.008).tolist() + [0.0, 0.0, 0.0, 0.0]})
            for _ in range(20):
                env.step({"osc": [0.0] * 7})
            assert env._policy_max_penetration_m < 0.005, (profile, seed, env._policy_max_penetration_m)
            for _ in range(10):
                env.step({"osc": (normal * 0.020).tolist() + [0.0, 0.0, 0.0, 0.0]})
            assert env.rig.measure() > 0.005
        finally:
            env.close()


@pytest.mark.parametrize("profile", ["easy", "base"])
def test_runner_end_to_end_desk_lamp_basic_and_advanced(monkeypatch, profile):
    """Verify both desk_lamp/basic (easy) and desk_lamp/advanced (base) families on heldout_mission 12001 tasks 0/1."""
    case = _lamp_case(monkeypatch, seed=12001, profile=profile)
    assert case.k >= 2
    tmp = DeskLampBallEnv(seed=int(case.test_scene.seed))
    tmp.lazy_policy_frames = True
    try:
        tmp.reset(case.test_scene)
        approach, _, _ = _arm2_approach_and_frame(tmp)
    finally:
        tmp.close()

    class ApproachAndStopPolicy:
        control_rate_budget = True
        requires_pixels = False

        def reset(self, policy_input):
            self.n = 0

        def act(self, obs):
            if self.n >= 40:
                return {"done": True}
            self.n += 1
            ball = np.asarray(obs["state"][:3], dtype=float)
            return {"osc": _clamped_step(approach - ball, cap_m=0.025)}

    monkeypatch.setattr(runner, "_oracle_budget", lambda *a, **k: (55, "test_short_horizon"))
    report = runner.run_test_case(
        case,
        [Instruction(text="move lamp head")] * case.k,
        ApproachAndStopPolicy(),
        execution_backend="robot",
    )
    assert report["scoring_status"] == "scored"
    assert report["infra_failure_counts"] == {}
    assert report["failure_counts"] == {}
    assert len(report["run_info"]) == case.k
    for info in report["run_info"]:
        assert info["status"] == runner.STATUS_OK
        assert info["stop_reason"] == "fixed_horizon"
        assert info["policy_stop_reason"] == "policy_done"
        assert info["control_steps"] == 55
        assert info["contact_mode"] == ContactMode.POLICY_EVALUATION.value
        assert isinstance(info["max_penetration_m"], float)
        assert 0.0 <= info["max_penetration_m"] <= 0.020
        assert info["penetration_observation_complete"] is True


@pytest.mark.parametrize("fault_kind", ["deep_21mm", "blowup_qvel"])
def test_runner_classifies_lamp_physics_faults_as_physics_invalid(monkeypatch, fault_kind):
    case = _lamp_case(monkeypatch, seed=12001, profile="easy")
    orig_reset = DeskLampBallEnv.reset

    def faulty_reset(self, scene):
        out = orig_reset(self, scene)
        if fault_kind == "deep_21mm":
            self.rig.set_ball([0.20, 0.0, R.DESK_TOP + R.BALL_R - 0.021])
            self.rig._mj.mj_forward(self.rig.m, self.rig.d)
        else:
            self.rig.d.qvel[0] = 1500.0
        return out

    class StillPolicy:
        control_rate_budget = True
        requires_pixels = False

        def reset(self, policy_input):
            pass

        def act(self, obs):
            return {"osc": [0.0] * 7}

    monkeypatch.setattr(DeskLampBallEnv, "reset", faulty_reset)
    monkeypatch.setattr(runner, "_oracle_budget", lambda *a, **k: (5, "test_fault"))
    report = runner.run_test_case(
        case,
        [Instruction(text="move lamp head")] * case.k,
        StillPolicy(),
        execution_backend="robot",
    )
    assert report["scoring_status"] == "scored"
    assert report["infra_failure_counts"] == {}
    assert report["failure_counts"] == {"physics_invalid": case.k}
    assert report["success_rate"] == 0.0
    for info in report["run_info"]:
        assert info["status"] == runner.STATUS_PHYSICS_INVALID
        assert info["failure_type"] == "PolicyPhysicsError"
        assert info["contact_mode"] == ContactMode.POLICY_EVALUATION.value
        if fault_kind == "deep_21mm":
            assert info["max_penetration_m"] == pytest.approx(0.021, abs=1e-6)

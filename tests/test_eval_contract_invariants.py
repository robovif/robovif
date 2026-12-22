"""Regression tests for evaluation, contact-mode, action-contract, and runtime invariants."""
from __future__ import annotations

import importlib.metadata
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench import action_contract as ac
from vifbench.core import outcome, progress
from vifbench.core.instruction import Instruction
from vifbench.envs.contact_mode import ContactMode, PolicyPhysicsError
from vifbench.envs.robot import LazyFrame
from vifbench.envs.tabletop import Trajectory
from vifbench.eval import runner, splits
from vifbench.eval.instruction_cache import (
    instruction_cache_key,
    load_cached_instruction,
    save_cached_instruction,
)
from vifbench.interface import Instruction as PublicInstruction, Observation, camera, cases, suite
from vifbench.proprioception import replay_command_targets


# ---------------------------------------------------------------------------
# ContactMode.POLICY_EVALUATION (20 mm) parity & STRICT zero-regression
# ---------------------------------------------------------------------------


def _jump_start_rows(flat=0, donor=1, *, depth=0.0, geometry_complete=True, count=4):
    from vifbench.families.jump_start.layout import clamp_order, targets

    expected = targets(flat, donor)
    clamps = clamp_order(flat, donor)
    rows = []
    touch, seats = [], {}
    for tick in range(1, 701):
        if tick in (100, 200, 300, 400):
            idx = tick // 100 - 1
            if idx < count:
                car, kind = expected[idx]
                clamp = clamps[idx]
                touch.append((f"clamp{clamp}_-1_jaw", f"car{car}_{kind}_post"))
                seats[clamp] = (car, kind)
        rows.append(
            {
                "t": tick * 0.002,
                "contacts": list(touch),
                "seats": {str(k): list(v) for k, v in seats.items()},
                "held": [],
                "at_rest": True,
                "geometry_complete": geometry_complete,
                "depth": depth,
            }
        )
    return rows


def test_jump_start_evaluator_contact_mode_and_outcome():
    from vifbench.families.jump_start.evaluator import JumpStartEvaluator

    task = SimpleNamespace(mission={"family": "jump_start", "flat": 0, "donor": 1})

    # POLICY_EVALUATION accepts 5 mm depth and incomplete_geometry=False.
    traj_5mm = Trajectory(tool_extra={"jump_start_physics": _jump_start_rows(depth=0.005, geometry_complete=False)})
    res_pol = JumpStartEvaluator(contact_mode=ContactMode.POLICY_EVALUATION).score(traj_5mm, task)
    assert res_pol.success is True
    assert res_pol.violations == {}
    assert res_pol.progress == 1.0

    # STRICT still rejects 5 mm depth and incomplete_geometry=False, and outcome classifies both as INVALID.
    res_strict = JumpStartEvaluator(contact_mode=ContactMode.STRICT).score(traj_5mm, task)
    assert res_strict.success is False
    assert "contact_depth_over_1mm" in res_strict.violations
    assert "incomplete_geometry" in res_strict.violations
    ok_strict, prog_strict, ev_strict = outcome.protocol_outcome("jump_start", task, res_strict)
    assert ok_strict is False
    assert prog_strict < 1.0
    assert ev_strict["invalid"] == 1
    assert "contact_depth_over_1mm" in ev_strict["invalid_reasons"]

    # POLICY_EVALUATION rejects >20 mm depth and outcome classifies it as INVALID (never END).
    traj_25mm = Trajectory(tool_extra={"jump_start_physics": _jump_start_rows(depth=0.025, geometry_complete=True)})
    res_over = JumpStartEvaluator(contact_mode=ContactMode.POLICY_EVALUATION).score(traj_25mm, task)
    assert res_over.success is False
    assert any("penetration above 20 mm" in k for k in res_over.violations)
    ok_over, prog_over, ev_over = outcome.protocol_outcome("jump_start", task, res_over)
    assert ok_over is False
    assert prog_over < 1.0
    assert ev_over["invalid"] == 1


def test_pour_manner_gates_geometry_coverage_on_strict():
    from vifbench.families.pour_manner import evaluator as pm_ev

    # Minimal valid-shape sensor trace with geometry_complete=False.
    t_steps = 15
    frames = []
    for k in range(t_steps):
        frames.append(
            {
                "time": k * 0.05,
                "penetration": 0.005,
                "geometry_complete": False,
                "pot": [0.0, 0.0, 0.1],
                "rot": np.eye(3).tolist(),
                "beads": [[0.0, 0.0, 0.1]] * 12,
                "grip": [0.0, 0.0, 0.1],
                "grip_rot": np.eye(3).tolist(),
                "q": [0.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0],
                "closed": False,
                "grip_sides": [],
                "finger_free_seconds": 1.0,
            }
        )
    trace = {
        "evaluation_contract": "pour_tea.native_state.v1",
        "native_fault": None,
        "pot_cup_hits": [],
        "frames": frames,
        "inventory": ["red"],
        "xy": [[0.1, 0.0]],
        "rim": 0.08,
        "floor": 0.0,
        "home": [0.0, 0.0, 0.1],
        "support_contacts": [],
    }
    mission = {"family": "pour_manner", "order": ["red"], "sides": ["far"], "selection": ["red"]}
    res_strict = pm_ev.evaluate(trace, mission, contact_mode=ContactMode.STRICT)
    res_policy = pm_ev.evaluate(trace, mission, contact_mode=ContactMode.POLICY_EVALUATION)
    assert "geometry coverage" in res_strict.details["reasons"]
    assert "penetration" in res_strict.details["reasons"]
    assert "geometry coverage" not in res_policy.details["reasons"]
    assert "penetration" not in res_policy.details["reasons"]


def test_train_cargo_and_block_build_supported_and_progress_contact_modes():
    from vifbench.families.train_cargo import design as tc_d, evaluator as tc_ev, generate_test_case as tc_gen
    from vifbench.families.block_build import design as bb_d, evaluator as bb_ev, generate_test_case as bb_gen

    # Exact STRICT 1.0 mm boundary vs POLICY_EVALUATION 20 mm boundary.
    frame_5mm = {
        "interval_contacts": [
            {"a": "red", "b": "table", "force": 1.0, "normal": [0.0, 0.0, 1.0], "xyz": [0.0, 0.0, 0.0], "distance": -0.005}
        ]
    }
    frame_1mm_plus_eps = {
        "interval_contacts": [
            {"a": "red", "b": "table", "force": 1.0, "normal": [0.0, 0.0, 1.0], "xyz": [0.0, 0.0, 0.0], "distance": -0.0010000005}
        ]
    }
    assert tc_ev.supported(frame_5mm, "red", "table", 0.0) is False
    assert tc_ev.supported(frame_1mm_plus_eps, "red", "table", 0.0) is False
    assert tc_ev.supported(frame_5mm, "red", "table", 0.0, max_penetration=0.020, penetration_tol=1e-9) is True
    assert bb_ev._supported(frame_5mm, "red", "table", 0.0) is False
    assert bb_ev._supported(frame_1mm_plus_eps, "red", "table", 0.0) is False
    assert bb_ev._supported(frame_5mm, "red", "table", 0.0, max_penetration=0.020, penetration_tol=1e-9) is True

    # Train Cargo progress > 0 at 5 mm support depth in POLICY_EVALUATION, 0.0 in STRICT.
    tc_case = tc_gen(10600, split="validation")
    tc_task = tc_case.tasks[0]
    tc_rows = tc_d.placements(tc_task.mission["parameters"], tc_case.test_scene.table["build_frame"]["origin"])
    row0 = tc_rows[0]
    poses = {s["id"]: {"xyz": [p["xy"][0], p["xy"][1], p.get("z", 0.0)], "quat": [1.0, 0.0, 0.0, 0.0]} for s, p in tc_case.test_scene.parts}
    poses[row0["id"]] = {"xyz": list(row0["xyz"]), "quat": [1.0, 0.0, 0.0, 0.0]}
    tc_final = {
        "scene": tc_case.test_scene.to_dict(),
        "frame": {
            "poses": poses,
            "interval_contacts": [
                {
                    "a": row0["id"],
                    "b": row0["supports"][0],
                    "force": 1.0,
                    "normal": [0.0, 0.0, 1.0],
                    "xyz": [row0["xyz"][0], row0["xyz"][1], row0["xyz"][2]],
                    "distance": -0.005,
                }
            ],
        },
    }
    p_tc_strict = progress.mission_progress("train_cargo", Trajectory(), tc_final, tc_task, contact_mode=ContactMode.STRICT)
    p_tc_policy = progress.mission_progress("train_cargo", Trajectory(), tc_final, tc_task, contact_mode=ContactMode.POLICY_EVALUATION)
    assert p_tc_strict == 0.0
    assert p_tc_policy > 0.0

    # Block Build progress > 0 at 5 mm support depth in POLICY_EVALUATION, 0.0 in STRICT.
    bb_case = bb_gen(10600, mission_type="bridge", split="validation")
    bb_task = bb_case.tasks[0]
    bb_rows = bb_d.placements("bridge", bb_task.mission["parameters"], bb_case.test_scene.table["build_frame"]["origin"])
    brow0 = bb_rows[0]
    bposes = {s["id"]: {"xyz": [p["xy"][0], p["xy"][1], p.get("z", 0.0)], "quat": [1.0, 0.0, 0.0, 0.0]} for s, p in bb_case.test_scene.parts}
    bposes[brow0["id"]] = {"xyz": list(brow0["xyz"]), "quat": [1.0, 0.0, 0.0, 0.0]}
    bb_final = {
        "scene": bb_case.test_scene.to_dict(),
        "frame": {
            "poses": bposes,
            "interval_contacts": [
                {
                    "a": brow0["id"],
                    "b": brow0["supports"][0],
                    "force": 1.0,
                    "normal": [0.0, 0.0, 1.0],
                    "xyz": [brow0["xyz"][0], brow0["xyz"][1], brow0["xyz"][2]],
                    "distance": -0.005,
                }
            ],
        },
    }
    p_bb_strict = progress.mission_progress("block_build", Trajectory(), bb_final, bb_task, contact_mode=ContactMode.STRICT)
    p_bb_policy = progress.mission_progress("block_build", Trajectory(), bb_final, bb_task, contact_mode=ContactMode.POLICY_EVALUATION)
    assert p_bb_strict == 0.0
    assert p_bb_policy > 0.0


def test_wandwork_env_update_crystal_passes_contact_mode(monkeypatch):
    from vifbench.families.wandwork import env as ww_env, evaluator as ww_ev

    seen_modes = []

    class SpyEval:
        def __init__(self, *, contact_mode=ContactMode.STRICT):
            seen_modes.append(contact_mode)

        def score(self, trajectory, state, task):
            return SimpleNamespace(success=True)

    monkeypatch.setattr(ww_ev, "WandworkEvaluator", SpyEval)
    inst = object.__new__(ww_env.WandworkEnv)
    inst._contact_mode = ContactMode.POLICY_EVALUATION
    inst._task = SimpleNamespace()
    inst._crystal_lit = False
    inst._trail = [(0.0, np.zeros(2))]
    inst.trajectory = Trajectory()
    inst.state = lambda: {"released": True, "docked": True, "settled_seconds": 0.6}
    inst._update_crystal()
    assert seen_modes == [ContactMode.POLICY_EVALUATION]
    assert inst._crystal_lit is True
    assert inst._trail == []


# ---------------------------------------------------------------------------
# Every advertised spare seed across all 22 families generates cleanly
# ---------------------------------------------------------------------------


def test_jump_start_hard_validation_spare_resolves_with_and_without_split():
    from vifbench.families.jump_start import split as js_split

    for seed in range(10930, 10935):
        assert js_split.resolve(seed, split=None, level="hard") == "validation"
        assert js_split.resolve(seed, split="validation", level="hard") == "validation"


@pytest.mark.parametrize("key", tuple(suite.FAMILIES))
def test_all_advertised_spare_seeds_generate_cleanly(key):
    entry = suite.FAMILIES[key]
    for sp in splits.EVAL_SPLITS:
        try:
            with suite.environment(key):
                spares = splits.backup_seeds(
                    entry["family"], sp, mission_type=entry["mission_type"], profile=entry["profile"]
                )
        except ValueError:
            continue
        assert spares, f"expected spares for {key}/{sp}"
        for seed in spares[:5]:
            try:
                tc = suite.generate_case(key, sp, seed)
                tc.validate()
            except splits.CaseRefused:
                pass


@pytest.mark.parametrize(
    "key,sp,refused_seed",
    [
        ("organize/copy_placement", "heldout_mission", 40031),
        ("coloring/advanced", "heldout_scene", 11026),
        ("coloring/advanced", "heldout_mission", 12024),
        ("block_build/castle", "heldout_mission", 30011),
        ("touch_in_order/spatial", "heldout_scene", 11046),
    ],
)
def test_known_refused_seeds_replace_cleanly_from_spares(tmp_path, key, sp, refused_seed):
    cases.write_refusal(tmp_path, key, sp, refused_seed, {"type": "CaseRefused", "message": "test"}, "generation")
    selected, _skipped, _sources = cases.select_cases(tmp_path, key, sp, 50, allow_generated=True)
    assert len(selected) == 50
    assert refused_seed not in selected
    # Replacement seed came from the advertised spare range and generates cleanly.
    published = suite.published_seeds(key, sp)
    assert selected[-1] in published[50:]


# ---------------------------------------------------------------------------
# Wandwork dropped is a process failure (WRONG), never forgiven as END
# ---------------------------------------------------------------------------


def test_wandwork_dropped_is_wrong_not_end():
    task = SimpleNamespace(mission={"family": "wandwork", "route": [["r0", "U"], ["r1", "D"], ["r2", "U"]]})
    rec = SimpleNamespace(
        success=False,
        progress=outcome.ALMOST_ONE,
        violations={"dropped": 1, "unsettled": 0, "wrong_route": 0, "moved_stone": 0},
        notes="",
        details={},
    )
    ok, prog, ev = outcome.protocol_outcome("wandwork", task, rec)
    assert ok is False
    assert ev["wrong"] == 1
    assert "dropped" in ev["wrong_reasons"]
    assert "dropped" not in ev["end_state"]
    assert prog == pytest.approx(3.0 / 4.0)


# ---------------------------------------------------------------------------
# Action contract parity across all 12 groups + desk_lamp measured_delta
# ---------------------------------------------------------------------------


def test_all_12_family_groups_match_family_action_contract():
    from robosuite.models.grippers.panda_gripper import PandaGripper
    from vifbench.envs.native_panda import FingerTool, NativePandaPlant
    from vifbench.envs.robot import RobotTabletopEnv

    groups = sorted({entry["family"] for entry in suite.FAMILIES.values()})
    assert len(groups) == 12
    envs = {}
    for group in groups:
        ee = "gripper" if group in ("organize", "block_build", "train_cargo") else None
        cls = runner.robot_env_class_for_family(group, ee)
        assert cls is not None, group
        env = cls()
        if isinstance(env, NativePandaPlant):
            env._backend = object()
            env._native_ready = True
            env._native_tool = FingerTool()
            env._motion_setpoint = SimpleNamespace(translation_step=0.05, rotation_step=0.25)
        elif isinstance(env, RobotTabletopEnv):
            env._motion_setpoint = SimpleNamespace(translation_step=0.05, rotation_step=0.25)
            env._backend = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002))))
            if group == "organize":
                env._pose_hold_active = lambda: False
                env._gripper_model = PandaGripper()
            else:
                env._pose_hold_active = lambda: True
        envs[group] = env
    for group, env in envs.items():
        expected = ac.family_action_contract(group)
        actual = env.action_contract()
        assert ac.require_same_contract(expected, actual) == expected

    # PourMannerEnv preserves plant gains on controller_metadata().
    meta = envs["pour_manner"].controller_metadata()
    assert meta["orientation_kp"] == [900.0, 900.0, 900.0]


def test_desk_lamp_measured_delta_integration_and_replay():
    c = ac.family_action_contract("desk_lamp")
    assert c["translation"]["integration"] == "measured_delta"
    measured = np.array([0.1, 0.2, 0.3])
    # Even if previous setpoint drifted, measured_delta steps from measured.
    next_p = ac.integrate_position(np.array([9.9, 9.9, 9.9]), np.array([0.1, 0.0, 0.0]), measured, c)
    np.testing.assert_allclose(next_p, [0.15, 0.2, 0.3], atol=1e-12)

    states = np.array(
        [
            [0.10, 0.20, 0.30, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.11, 0.20, 0.30, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.11, 0.20, 0.30, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    actions = np.array([[0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float64)
    cmd_pos = ac.commanded_positions(states, actions, c, initial_memory=None)
    assert cmd_pos.shape == (4, 3)
    np.testing.assert_allclose(cmd_pos[0], [0.10, 0.20, 0.30])
    np.testing.assert_allclose(cmd_pos[3], [0.16, 0.20, 0.30])

    pos, quat, grip = replay_command_targets(states, actions, c, initial_memory=None)
    np.testing.assert_allclose(pos, states[:, :3])
    np.testing.assert_allclose(quat, states[:, 3:7])
    np.testing.assert_allclose(grip, np.zeros(3))


# ---------------------------------------------------------------------------
# jump_start in PROGRESS_FAMILIES & finite progress on physics_invalid
# ---------------------------------------------------------------------------


def test_jump_start_progress_and_physics_invalid():
    from vifbench.families.jump_start import generate_test_case as js_gen

    assert "jump_start" in progress.PROGRESS_FAMILIES
    assert "switchboard" not in progress.PROGRESS_FAMILIES

    case = js_gen(10900, level="easy", split="validation")
    task = case.tasks[0]
    flat, donor = task.mission["flat"], task.mission["donor"]
    traj_half = Trajectory(tool_extra={"jump_start_physics": _jump_start_rows(flat, donor, depth=0.005, count=2)})
    val = progress.mission_progress("jump_start", traj_half, {"physics_valid": False}, task, contact_mode=ContactMode.POLICY_EVALUATION)
    assert val == pytest.approx(0.5)

    # Empty/corrupted trajectory still returns finite 0.0 (never None).
    empty = progress.mission_progress("jump_start", Trajectory(), {"physics_valid": False}, task)
    assert empty == 0.0

    # Runner _score_executed_rollout records finite progress (never None) for physics_invalid jump_start.
    scored = runner._score_executed_rollout(
        case,
        traj_half,
        {"physics_valid": False},
        {"status": runner.STATUS_PHYSICS_INVALID, "contact_mode": ContactMode.POLICY_EVALUATION.value},
    )
    assert scored.row[0].success is False
    assert scored.row[0].progress is not None
    assert np.isfinite(scored.row[0].progress)
    assert scored.row[0].progress > 0.0


# ---------------------------------------------------------------------------
# Instruction cache binds render_profile, render_size, render_contract, mujoco_gl
# ---------------------------------------------------------------------------


def test_instruction_cache_key_isolates_profile_size_contract_and_gl(tmp_path, monkeypatch):
    from vifbench import render_contract
    from vifbench.eval.instruction_cache import _render_sources, instruction_render_profile
    from vifbench.families.touch_in_order import generate_test_case as touch_gen

    case = touch_gen(10000, "a1.b1.c2.d2")
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    k_native = instruction_cache_key(case, 0)
    assert len(k_native) == 3

    # Changing MUJOCO_GL changes the key.
    monkeypatch.setenv("MUJOCO_GL", "egl")
    k_egl = instruction_cache_key(case, 0)
    assert k_egl != k_native
    monkeypatch.setenv("MUJOCO_GL", "osmesa")

    # Changing explicit profile (mode, crop, video_hw) changes the key.
    p_crop = {"mode": "public_policy", "subfamily": "touch_in_order/object", "crop": "center_crop", "video_hw": [224, 224]}
    p_box = {"mode": "public_policy", "subfamily": "touch_in_order/object", "crop": "full_frame_box", "video_hw": [224, 224]}
    p_size = {"mode": "public_policy", "subfamily": "touch_in_order/object", "crop": "center_crop", "video_hw": [112, 112]}
    assert instruction_cache_key(case, 0, profile=p_crop) != k_native
    assert instruction_cache_key(case, 0, profile=p_box) != instruction_cache_key(case, 0, profile=p_crop)
    assert instruction_cache_key(case, 0, profile=p_size) != instruction_cache_key(case, 0, profile=p_crop)

    # Changing render_contract version changes the key.
    try:
        with monkeypatch.context() as patch:
            patch.setitem(render_contract.RENDER_CONTRACT_VERSION, "shared", 9999)
            _render_sources.cache_clear()
            assert instruction_cache_key(case, 0) != k_native
    finally:
        _render_sources.cache_clear()

    # ContextVar isolation: policy_camera separates BOTH center_crop (224x224) and full_frame_box (native) from raw native runner!
    with camera.policy_camera("touch_in_order/object"):
        k_pol_crop = instruction_cache_key(case, 0)
    assert k_pol_crop != k_native

    with camera.policy_camera("wandwork/route"):
        k_pol_full = instruction_cache_key(case, 0)
    assert k_pol_full != k_native and k_pol_full != k_pol_crop

    with instruction_render_profile("policy:custom", (224, 224)):
        assert instruction_cache_key(case, 0) != k_native

    # Save under native 640x512 -> must NOT hit inside policy_camera("touch_in_order/object").
    vid_native = np.zeros((2, 64, 80, 3), dtype=np.uint8)
    save_cached_instruction(tmp_path, case, 0, Instruction(videos=[vid_native], c="c2_video"))
    assert load_cached_instruction(tmp_path, case, 0) is not None
    with camera.policy_camera("touch_in_order/object"):
        assert load_cached_instruction(tmp_path, case, 0) is None


# ---------------------------------------------------------------------------
# Missing oracle-only packages handled gracefully under --uncertified-runtime
# ---------------------------------------------------------------------------


def test_missing_oracle_packages_do_not_crash_runtime_probe(monkeypatch):
    from vifbench.envs import measurement
    from vifbench.families.block_build import construction_budget
    from vifbench import runtime_certification

    real_version = importlib.metadata.version

    def missing_oracle_pkgs(name):
        if name in ("mink", "toppra"):
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", missing_oracle_pkgs)
    monkeypatch.setattr(construction_budget, "measurement_runtime", lambda: {"python": [3, 10], "versions": {"mujoco": "3.3.2"}})

    cb_rt = construction_budget.runtime()
    assert cb_rt["versions"]["mink"] is None
    assert cb_rt["versions"]["toppra"] is None

    panda_rt = measurement.panda_runtime()
    assert panda_rt["versions"]["mink"] is None
    assert panda_rt["versions"]["toppra"] is None

    # Under VIF_UNCERTIFIED_RUNTIME=1, runtime_mismatch warns instead of raising.
    monkeypatch.setenv("VIF_UNCERTIFIED_RUNTIME", "1")
    runtime_certification.runtime_mismatch("missing optional oracle package")


# ---------------------------------------------------------------------------
# lazy_policy_frames on Box/Coloring/Wandwork & kinematic contact_mode in run_info
# ---------------------------------------------------------------------------


def test_box_coloring_wandwork_lazy_policy_frames():
    from vifbench.envs.box_arm import BoxModulesArmEnv
    from vifbench.families.coloring.env import ColoringEnv
    from vifbench.families.wandwork.env import WandworkEnv

    # BoxModulesArmEnv defaults to False and returns LazyFrame when True.
    box = BoxModulesArmEnv()
    assert box.lazy_policy_frames is False
    calls = []
    box._control_state = lambda: np.zeros(9, dtype=np.float32)
    box.render = lambda: (calls.append(1) or np.zeros((4, 4, 3), dtype=np.uint8))
    eager_obs = box.policy_observation()
    assert isinstance(eager_obs["image"], np.ndarray) and len(calls) == 1
    box.lazy_policy_frames = True
    lazy_obs = box.policy_observation()
    assert isinstance(lazy_obs["image"], LazyFrame) and len(calls) == 1
    _ = np.asarray(lazy_obs["image"])
    assert len(calls) == 2

    # ColoringEnv respects lazy_policy_frames=False.
    col = object.__new__(ColoringEnv)
    col._require_native = lambda: None
    col.model = object()
    col.integration_state = lambda: np.zeros(1)
    col.coloring = SimpleNamespace(picture="p", visual_snapshot=lambda: {})
    col._texture_flipped = False
    col.data = SimpleNamespace(time=0.0)
    col._control_state_vector = lambda: np.zeros(9, dtype=np.float32)
    col.action_contract = lambda: {}
    col.command_memory = lambda: {}
    c_calls = []
    col._render_coloring = lambda *a: (c_calls.append(1) or np.zeros((4, 4, 3), dtype=np.uint8))
    col.lazy_policy_frames = True
    assert isinstance(col.policy_observation()["image"], LazyFrame) and len(c_calls) == 0
    col.lazy_policy_frames = False
    assert isinstance(col.policy_observation()["image"], np.ndarray) and len(c_calls) == 1

    # WandworkEnv respects lazy_policy_frames=False.
    ww = object.__new__(WandworkEnv)
    ww.model = object()
    ww.integration_state = lambda: np.zeros(1)
    ww.completed = {}
    ww._trail = []
    ww.data = SimpleNamespace(time=0.0)
    ww._contact_sides = lambda _name: set()
    ww.end_dock = np.zeros(3)
    ww._crystal_lit = False
    ww._control_state_vector = lambda: np.zeros(9, dtype=np.float32)
    ww.action_contract = lambda: {}
    ww.command_memory = lambda: {}
    w_calls = []
    ww._render_wandwork = lambda *a: (w_calls.append(1) or np.zeros((4, 4, 3), dtype=np.uint8))
    ww.lazy_policy_frames = True
    assert isinstance(ww.policy_observation()["image"], LazyFrame) and len(w_calls) == 0
    ww.lazy_policy_frames = False
    assert isinstance(ww.policy_observation()["image"], np.ndarray) and len(w_calls) == 1


def test_kinematic_env_logs_non_misleading_contact_mode(monkeypatch):
    from vifbench.families.touch_in_order import generate_test_case

    case = generate_test_case(130, "a3.b1.c1.d2")

    class KinematicEnv:
        def __init__(self):
            self.trajectory = Trajectory()
        def reset(self, scene):
            return {"image": np.zeros((4, 4, 3), dtype=np.uint8), "state": np.zeros(9, dtype=np.float32)}
        def policy_observation(self):
            return {"image": np.zeros((4, 4, 3), dtype=np.uint8), "state": np.zeros(9, dtype=np.float32)}
        def step(self, action):
            self.trajectory.actions.append(action)
            return self.policy_observation(), False, {}
        def state(self):
            return {"ok": True}
        def close(self):
            pass

    class DonePolicy:
        control_rate_budget = True
        requires_pixels = False
        def reset(self, policy_input): pass
        def act(self, obs): return {"done": True}

    class Eval:
        def score(self, trajectory, final_state, task):
            return runner.Evaluation(True, 1.0, progress=1.0)

    monkeypatch.setattr(runner, "_env", lambda *a: KinematicEnv())
    monkeypatch.setattr(runner, "_oracle_budget", lambda *a, **k: (2, "test"))
    monkeypatch.setattr(runner, "require_osc_event_synthesis", lambda *a: None)
    monkeypatch.setattr(runner, "_family_components", lambda *a: (None, Eval, None))

    traj, final, info = runner._execute_rollout(case, 0, Instruction(text="x"), DonePolicy(), "robot")
    assert info["contact_mode"] == "kinematic_no_contact_physics"
    row = runner._score_rollout_row(case, traj, final, info)
    assert all(r.success for r in row)


# ---------------------------------------------------------------------------
# Examples, pi0.5 policy client, runner stop_reason & padding guard
# ---------------------------------------------------------------------------


def test_example_adapters_and_pi05_client(monkeypatch):
    import sys
    from examples.adapters.custom_policy_adapter import CustomAdapterPolicy
    from examples.policy_server import TemplatePolicy

    # CustomAdapterPolicy checks aux.get("inert")
    pol = CustomAdapterPolicy(num_frames=4, chunk=4, execute=2)
    instr_text = PublicInstruction(
        frames=None,
        fps=20.0,
        timestamps_s=np.zeros(0),
        step_budget=10,
        control_dt=0.05,
        action_contract=ac.family_action_contract("touch_in_order"),
        state_schema="vif_full_proprio_v1",
        text="touch red",
    )
    pol.reset(instr_text, seed=0)
    obs = Observation(
        image=np.zeros((224, 224, 3), dtype=np.uint8),
        state=np.zeros(24, dtype=np.float32),
        control_index=0,
        remaining=10,
    )
    chunk = pol.act(obs)
    assert np.all(chunk.actions[:, 6] == 0.0)

    # TemplatePolicy handles instruction.frames is None (--condition text).
    tmpl = TemplatePolicy(num_frames=4, chunk=4, execute=2)
    tmpl.reset(instr_text, seed=0)
    assert tmpl.context is None and tmpl.text == "touch red"

    # Pi05Policy does not pre-clip out-of-range actions and closes websocket on close().
    closed = []

    class FakeWS:
        def close(self):
            closed.append(True)

    class FakeClient:
        def __init__(self, host, port):
            self._ws = FakeWS()
        def get_server_metadata(self):
            return {"cond": "text", "frames": 1, "horizon": 5}
        def infer(self, req):
            return {"actions": np.full((5, 7), 1.8, dtype=np.float32)}

    fake_mod = SimpleNamespace(websocket_client_policy=SimpleNamespace(WebsocketClientPolicy=FakeClient))
    monkeypatch.setitem(sys.modules, "openpi_client", fake_mod)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", fake_mod.websocket_client_policy)
    from baselines.pi05_openpi.policy import Pi05Policy

    p = Pi05Policy(server="ws://127.0.0.1:8000", execute=5)
    p.reset(instr_text, seed=0)
    out = p.act(obs)
    assert float(out.actions[0, 0]) == pytest.approx(1.8)
    p.close()
    assert closed == [True]


def test_runner_physics_invalid_stop_reason_and_padding_step_guard(monkeypatch):
    from vifbench.families.touch_in_order import generate_test_case

    case = generate_test_case(130, "a3.b1.c1.d2")

    class PhysicsFailEnv:
        def __init__(self):
            self.trajectory = Trajectory()
        def configure_contact_mode(self, mode): pass
        def reset(self, scene): return {}
        def policy_observation(self): return {}
        def step(self, action):
            raise PolicyPhysicsError("penetration limit exceeded")
        def state(self): return {}
        def close(self): pass

    class ActPolicy:
        control_rate_budget = True
        requires_pixels = False
        def reset(self, policy_input): pass
        def act(self, obs): return {"osc": [0.0] * 7}

    monkeypatch.setattr(runner, "_env", lambda *a: PhysicsFailEnv())
    monkeypatch.setattr(runner, "_oracle_budget", lambda *a, **k: (3, "test"))
    monkeypatch.setattr(runner, "require_osc_event_synthesis", lambda *a: None)
    _, _, info = runner._execute_rollout(case, 0, Instruction(text="x"), ActPolicy(), "robot")
    assert info["status"] == runner.STATUS_PHYSICS_INVALID
    assert info["stop_reason"].startswith("physics_invalid(")

    # _StepBudgetExceeded during fixed-horizon padding is caught cleanly.
    class MultiTickPaddingEnv:
        def __init__(self):
            self.trajectory = Trajectory()
            self.guard = None
            self._sim_time = 0.0
        def configure_contact_mode(self, mode): pass
        def set_control_step_guard(self, guard): self.guard = guard
        def reset(self, scene): return {}
        def policy_observation(self): return {}
        def step(self, action):
            for _ in range(2):
                if self.guard is not None:
                    self.guard()
                self._sim_time += 0.05
                self.trajectory.actions.append(action)
            return {}, False, {}
        def state(self): return {"ok": True}
        def close(self): pass

    class DonePolicy:
        control_rate_budget = True
        requires_pixels = False
        def reset(self, policy_input): pass
        def act(self, obs): return {"done": True}

    monkeypatch.setattr(runner, "_env", lambda *a: MultiTickPaddingEnv())
    monkeypatch.setattr(runner, "_oracle_budget", lambda *a, **k: (3, "test"))
    _, _, info2 = runner._execute_rollout(case, 0, Instruction(text="x"), DonePolicy(), "robot")
    assert info2["status"] == runner.STATUS_BUDGET_EXHAUSTED
    assert info2["stop_reason"] == "step_budget_exhausted"

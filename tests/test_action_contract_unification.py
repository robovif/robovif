"""CPU-only unit tests for uniform Furniture and Tabletop action contracts."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vifbench import action_contract as ac
from vifbench.envs import bookcase_arm, box_arm, lamp_ball, paper_cut_arm
from vifbench.envs.native_panda import FingerTool, NativePandaPlant
from vifbench.envs.planned_setpoint import PlannedSetpoint
from tests.test_planned_setpoint import controlled_env  # noqa: F401


def test_furniture_families_share_one_uniform_action_contract():
    envs = {
        "paper_cut": paper_cut_arm.PaperCutArmEnv(),
        "bookcase_shelves": bookcase_arm.BookcaseShelvesArmEnv(),
        "box_modules": box_arm.BoxModulesArmEnv(),
        "desk_lamp": lamp_ball.DeskLampBallEnv(),
    }
    contracts = {name: env.action_contract() for name, env in envs.items()}
    for name, c in contracts.items():
        assert c == ac.family_action_contract(name)
        assert ac.validate_contract(c) == c
        assert c["id"] == ac.FURNITURE_ID
        assert c["contract_group"] == "furniture"
        assert c["translation"] == {
            "frame": "world",
            "integration": "measured_delta" if name == "desk_lamp" else "setpoint_delta",
            "norm_cap": 0.05,
        }
        assert c["rotation"]["frame"] == "world"
        assert c["rotation"]["composition"] == "left"
        assert c["rotation"]["representation"] == "rotvec"
        assert c["rotation"]["norm_cap"] == 0.25
        assert c["control_dt"] == 0.05

    assert contracts["paper_cut"]["rotation"]["inert"] is False
    for name in ("bookcase_shelves", "box_modules", "desk_lamp"):
        assert contracts[name]["rotation"]["inert"] is True

    assert contracts["desk_lamp"]["auxiliary"]["inert"] is True
    assert contracts["desk_lamp"]["auxiliary"]["semantics"] == "inert"
    for name in ("paper_cut", "bookcase_shelves", "box_modules"):
        assert contracts[name]["auxiliary"]["inert"] is False
        assert contracts[name]["auxiliary"]["semantics"] == "latch"


def test_furniture_caps_and_no_legacy_paper_cut_schedule_baggage():
    assert paper_cut_arm.OSC_STEP_CLAMP_M == 0.050
    assert paper_cut_arm.OSC_ROT_CLAMP_RAD == 0.25
    assert lamp_ball.OSC_STEP_CLAMP_M == 0.050
    assert bookcase_arm.OSC_STEP_CLAMP_M == 0.050
    assert box_arm.OSC_STEP_CLAMP_M == 0.050

    for removed in ("_sched_frame", "_sched_axis", "_axis_offset", "OSC_ROT_MODE"):
        assert not hasattr(paper_cut_arm, removed), f"legacy symbol {removed} must be removed"
    env = paper_cut_arm.PaperCutArmEnv()
    assert not hasattr(env, "_axis_off")
    assert hasattr(env, "_cmd_rot")


def test_tabletop_families_share_one_uniform_desired_tool_state_contract():
    active = ("organize", "train_cargo", "block_build", "pour_manner", "coloring", "wandwork", "jump_start")
    for family in (*active, "touch_in_order"):
        c = ac.family_action_contract(family)
        assert ac.validate_contract(c) == c
        assert c["contract_group"] == "tabletop"
        assert c["translation"] == {
            "frame": "world",
            "integration": "setpoint_delta",
            "norm_cap": 0.05,
            "measured_windup": 0.10,
        }
        assert c["rotation"] == {
            "frame": "world",
            "composition": "left",
            "representation": "rotvec",
            "norm_cap": 0.25,
            "measured_windup": 0.50,
        }
    for family in active:
        aux = ac.family_action_contract(family)["auxiliary"]
        assert aux["semantics"] == "desired_state"
        assert aux["inert"] is False
        assert aux["range"] == [-1.0, 1.0]
    touch_aux = ac.family_action_contract("touch_in_order")["auxiliary"]
    assert touch_aux["semantics"] == "inert"
    assert touch_aux["inert"] is True


def test_planned_setpoint_slews_organize_gripper_toward_desired_state(controlled_env):  # noqa: F811
    from robosuite.models.grippers.panda_gripper import PandaGripper

    gripper = PandaGripper()
    gripper.current_action = np.array([1.0, -1.0], dtype=float)  # fully open (u = -1.0)
    controlled_env._gripper_model = gripper
    controlled_env._pose_hold_active = lambda: False
    sp = PlannedSetpoint(controlled_env)

    # Request desired = -0.35 -> slews by +0.2 per step (-0.8, -0.6, -0.4, -0.35, -0.35)
    trace = []
    closing_flags = []
    for _ in range(5):
        cmd = sp.command([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.35], 7)
        assert cmd[6] == 0.0  # format_action(0) preserves the slewed target
        trace.append(float(gripper.current_action[-1]))
        closing_flags.append(sp._grip_closing)
    np.testing.assert_allclose(trace, [-0.8, -0.6, -0.4, -0.35, -0.35], atol=1e-7)
    assert closing_flags == [True, True, True, True, True]

    # Request desired = -0.65 -> slews back open (-0.55, -0.65, -0.65)
    open_trace = []
    open_flags = []
    for _ in range(3):
        sp.command([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.65], 7)
        open_trace.append(float(gripper.current_action[-1]))
        open_flags.append(sp._grip_closing)
    np.testing.assert_allclose(open_trace, [-0.55, -0.65, -0.65], atol=1e-7)
    assert open_flags == [False, False, False]


def test_native_panda_aux_uses_desired_binary_state_without_hold_token():
    plant = object.__new__(NativePandaPlant)
    plant._native_tool = FingerTool(
        actuator_names=("a1", "a2"),
        joint_names=("j1", "j2"),
        open_positions=(0.04, 0.04),
        closed_positions=(0.0, 0.0),
        speed_m_s=0.05,
    )
    plant._native_finger_qids = np.array([0, 1])
    plant.data = SimpleNamespace(qpos=np.array([0.02, 0.02]), ctrl=np.zeros(2))
    plant._native_aux_on = False
    plant._native_last_aux = -1.0
    plant._native_finger_goal = np.array([0.04, 0.04])

    plant._update_aux_command(0.3)
    assert plant._native_aux_on is True
    # Zero is NOT a hold token under <= 0 commands open.
    plant._update_aux_command(0.0)
    assert plant._native_aux_on is False
    plant._update_aux_command(1.0)
    assert plant._native_aux_on is True
    plant._update_aux_command(-1.0)
    assert plant._native_aux_on is False


def test_idle_tool_command_retains_current_state_across_all_plant_types():
    assert ac.idle_tool_command(SimpleNamespace(_native_aux_on=True)) == 1.0
    assert ac.idle_tool_command(SimpleNamespace(_native_aux_on=False)) == -1.0
    assert ac.idle_tool_command(
        SimpleNamespace(_gripper_model=SimpleNamespace(current_action=np.array([-0.4, 0.4])), _pose_hold_active=lambda: False)
    ) == pytest.approx(0.4)
    assert ac.idle_tool_command(
        SimpleNamespace(_gripper_model=SimpleNamespace(current_action=np.array([-1.0, 1.0])), _pose_hold_active=lambda: True)
    ) == 0.0
    assert ac.idle_tool_command(SimpleNamespace(grip=-0.25)) == pytest.approx(-0.25)
    assert ac.idle_tool_command(SimpleNamespace(_suction_command=1.0)) == 1.0
    assert ac.idle_tool_command(SimpleNamespace(_grip_command=-1.0)) == -1.0
    assert ac.idle_tool_command(SimpleNamespace()) == 0.0


def test_organize_receptacles_contrast_report_imports_backdrop_cleanly():
    from vifbench.families.organize.receptacles import (
        receptacle_identity_contrast_report,
        seeded_receptacle_geometry_style,
    )

    receptacles = [{"id": "r0", "color_name": "navy", "rgb": [30, 50, 110]}]
    style = seeded_receptacle_geometry_style(np.random.default_rng(0))
    report = receptacle_identity_contrast_report(receptacles, style)
    assert "colors" in report and "navy" in report["colors"]
    assert np.isfinite(report["minimum_ratio_to_legacy_white"])

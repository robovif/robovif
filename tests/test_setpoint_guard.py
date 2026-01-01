"""The shared EE-setpoint windup guard (vifbench/envs/setpoint_guard.py)."""

from __future__ import annotations

import numpy as np
import pytest

from vifbench.envs import setpoint_guard as sg


def test_project_is_identity_inside_and_projects_outside():
    ee = np.array([0.1, -0.2, 0.9])
    inside = ee + np.array([0.03, -0.05, 0.07])            # 9.1 cm
    out = sg.project(inside, ee)
    assert out.tobytes() == inside.tobytes()               # bit for bit: recorded data replays exactly
    far = ee + np.array([0.0, 0.3, -0.4])                  # 50 cm
    p = sg.project(far, ee)
    np.testing.assert_allclose(np.linalg.norm(p - ee), sg.SETPOINT_WINDUP_M, atol=1e-12)
    np.testing.assert_allclose((p - ee) / sg.SETPOINT_WINDUP_M, [0.0, 0.6, -0.8], atol=1e-12)
    assert sg.SETPOINT_WINDUP_M == 0.10


def test_touch_pushing_into_the_table_does_not_wind_up_or_snap():
    """A policy that keeps pushing down into the table: the setpoint stays
    within the guard radius of the hand, and once the policy commands up the
    hand leaves the table within a few steps (pure integration would leave the
    setpoint ~3 m below the table and the hand stuck for ~60 steps)."""
    from vifbench.envs.robot import RobotTabletopEnv
    from vifbench.families.touch_in_order import generate_test_case

    test_case = generate_test_case(10000, "a1.b1.c1.d2")
    # Preserve the legacy controller regression while that path remains
    # supported. The solver controller's public contact-cap refusal is covered
    # separately; repeated 5cm downward commands need not remain executable.
    env = RobotTabletopEnv(seed=0, motion_solver=False)
    env.lazy_policy_frames = True
    try:
        env.reset(test_case.test_scene)
        gap = 0.0
        for _ in range(60):
            before=env._eef_pos().copy()
            env.step({"osc": [0.0, 0.0, -0.05, 0.0, 0.0, 0.0, 1.0]})
            movement=float(np.linalg.norm(env._eef_pos()-before))
            guarded_gap=float(np.linalg.norm(env._touch_setpoint.pos-before))
            assert guarded_gap<=sg.SETPOINT_WINDUP_M+1e-9
            assert movement<=env.max_ee_step+1e-9
            actual_gap=float(np.linalg.norm(env._touch_setpoint.pos-env._eef_pos()))
            assert actual_gap<=sg.SETPOINT_WINDUP_M+movement+1e-9
            gap=max(gap,actual_gap)
        z_blocked = float(env._eef_pos()[2])
        worst = 0.0
        for k in range(6):
            before = env._eef_pos().copy()
            env.step({"osc": [0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0]})
            worst = max(worst, float(np.linalg.norm(env._eef_pos() - before)))
        assert float(env._eef_pos()[2]) > z_blocked + 0.01
        assert worst<=env.max_ee_step+1e-9,worst
    finally:
        env.close()


def test_guard_is_on_for_touch_and_off_for_furniture():
    assert sg.enabled("touch_in_order")
    for family in ("bookcase_shelves", "box_modules", "paper_cut", "desk_lamp"):
        assert not sg.enabled(family)


@pytest.mark.parametrize("module", ["bookcase_arm", "box_arm", "paper_cut_arm"])
def test_furniture_arm_envs_do_not_use_the_guard(module):
    """Furniture keeps pure integration (owner decision 2026-10-18): its arm
    envs never import the guard."""
    import importlib
    import inspect

    src = inspect.getsource(importlib.import_module(f"vifbench.envs.{module}"))
    assert "setpoint_guard" not in src

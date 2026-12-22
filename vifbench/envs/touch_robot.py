"""Touch-toy motion settings of RobotTabletopEnv (touch_in_order, Panda).

Everything here applies only while ``RobotTabletopEnv._pose_hold_active``
(a touch_in_order toy scene on the Panda); every other tabletop family and
every tool / gripper subclass keeps robosuite's OSC defaults and the
historical translation-only servo.  Kept out of ``robot.py`` so a touch
change moves the ``touch_in_order`` render/physics contract only
(vifbench/render_contract.py).
"""

from __future__ import annotations

import math

from . import setpoint_guard as _setpoint_guard
from typing import Any

# Touch-toy oracle motion (plain RobotTabletopEnv touch scenes only; every
# tool/gripper subclass keeps the historical translation-only servo).
# The fingertip pair is held at one fixed world orientation (tool axis
# straight down, grip-site x axis at TOUCH_TOOL_YAW) through an absolute
# orientation error in the OSC rotation channel, and the OSC null-space
# posture target follows an IK posture of the commanded reference so the
# redundant wrist does not drift / counter-rotate (q5 vs q7 near q6 ~ pi) and
# the elbow keeps its distance from the joint limits.  The posture family is
# seeded once (TOUCH_POSTURE_SEED, elbow-out branch found by a margin-maximising
# continuation over the table) and continued by warm-started IK.
TOUCH_TOOL_YAW = math.radians(90.0)
TOUCH_POSTURE_SEED = (-1.36, 0.94, 1.08, -2.52, -1.53, 2.35, 1.77)
TOUCH_ORIENTATION_GAIN = 1.0
# After first contact the press goal sits this far below the fingertip
# (instead of the full 3 cm step cap): the weak toy slide (20 N/m, <= ~2 cm
# travel) still bottoms, but the fingertips no longer lean ~13 N on the stop,
# which tilted the held tool and made it slide off a curved toy top.
TOUCH_PRESS_LEAD = 0.010
# A press starts only once the fingertip hovers within this xy distance of
# the commanded part (bounded settle; a goto that cannot converge still
# presses, exactly as before, after TOUCH_GOTO_SETTLE_MAX steps).
TOUCH_PRESS_XY_TOLERANCE = 0.003
TOUCH_GOTO_SETTLE_MAX = 40
# hold steps after a late first contact of a timed (demo) press
PRESS_CONTACT_HOLD_STEPS = 4
# Touch-toy end-effector speed (unified with the furniture families,
# 2026-10-17, measured: transit speed p90 ~0.4 m/s;
# touch had 0.16 m/s).  The tabletop OSC (kp 150, 3 cm goal offset) saturates
# at ~0.165 m/s whatever the reference speed (steady state v = kp/kd * offset
# = sqrt(kp)/2 * offset), so touch doubles the translation stiffness (kp 300)
# and lets the oracle's horizontal goal offset reach 5 cm (robosuite's
# output_max, unchanged: a normalised action of 1.0 is still 5 cm); the
# vertical offset stays capped at 3 cm (a fingertip sliding off a toy's flank
# must not drop fast).  The OSC goal offset derived from the setpoint (see
# TouchSetpoint) is clamped to TOUCH_OSC_OFFSET_MAX (norm), so even a policy
# saturating its action settles at ~0.43 m/s (~22 mm per control step;
# measured max in tests/test_touch_toys.py); touch has no 30 mm kill.  Rotation kp 300 (robosuite 150): the
# held tool's orientation error at the new speed stays within a few degrees;
# kp_rot 600 went unstable on off-centre presses that catch a toy's flank
# (17 of 960 calibration presses tripped the cliff; 300: 0 of 960).
# Horizontal transit and the retract use TOUCH_MOTION_SPEED (min-jerk mean
# speed), the vertical approach TOUCH_PRESS_SPEED.
TOUCH_MOTION_SPEED = 0.25
TOUCH_PRESS_SPEED = 0.15
TOUCH_OSC_KP = 300.0
TOUCH_OSC_KP_ROT = 300.0
TOUCH_OSC_OFFSET_MAX = 0.050
TOUCH_MAX_COMMAND_STEP = 0.050
TOUCH_MAX_COMMAND_STEP_Z = 0.030
# Action semantics (design decision of 2026-10-17; the furniture
# convention): a 7-D action whose a[:3] (m) and a[3:6] (axis-angle, rad,
# world frame) are DELTAS of an end-effector setpoint -- integrated onto the
# previous setpoint, not onto the measured end effector -- clamped per step;
# a[6] is unused (the fingers stay closed).  There is no episode kill: the
# OSC goal offset derived from the setpoint is clamped (above), which bounds
# the end-effector speed.  The setpoint is kept within TOUCH_SETPOINT_WINDUP_M
# / _RAD of the measured pose (a blocked arm does not wind it up).
TOUCH_SETPOINT_STEP_MAX = 0.050
TOUCH_SETPOINT_ROT_STEP_MAX = 0.25
TOUCH_SETPOINT_WINDUP_M = _setpoint_guard.SETPOINT_WINDUP_M     # the shared guard (setpoint_guard.py)
TOUCH_SETPOINT_WINDUP_RAD = _setpoint_guard.SETPOINT_WINDUP_RAD


def configure_touch_controller(arm: dict[str, Any], env: Any) -> None:
    """Touch-scene OSC_POSE settings (the env's instance-overridable
    ``touch_osc_*`` values, defaults above) on robosuite's arm config."""
    kp, kr = float(env.touch_osc_kp), float(env.touch_osc_kp_rot)
    arm["kp"] = [kp, kp, kp, kr, kr, kr]


def _rotvec_to_matrix(v: Any) -> Any:
    import numpy as np

    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _clamp_norm(v: Any, cap: float) -> Any:
    import numpy as np

    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v * (cap / n) if n > cap else v


class TouchSetpoint:
    """The end-effector setpoint of a touch episode (action semantics above).

    ``command`` integrates one 7-D setpoint action and returns the normalised
    OSC_POSE command that drives the arm towards the setpoint; ``oracle_action``
    is the setpoint action that moves the setpoint onto a reference pose."""

    def __init__(self, env: Any) -> None:
        import numpy as np

        self.env = env
        self.pos = np.asarray(env._eef_pos(), dtype=float).copy()
        self.rot = np.asarray(env._tool_target_matrix, dtype=float).copy()

    @staticmethod
    def clamp_action(action: Any) -> Any:
        import numpy as np

        a = np.asarray(action, dtype=np.float64).reshape(-1)[:7].copy()
        a[:3] = _clamp_norm(a[:3], TOUCH_SETPOINT_STEP_MAX)
        a[3:6] = _clamp_norm(a[3:6], TOUCH_SETPOINT_ROT_STEP_MAX)
        a[6] = 1.0
        return a.astype(np.float32)

    def oracle_action(self, target_pos: Any, target_rot: Any) -> Any:
        import numpy as np
        from .robot import _rotation_error_vector

        a = np.zeros(7, dtype=float)
        a[:3] = np.asarray(target_pos, dtype=float) - self.pos
        a[3:6] = _rotation_error_vector(np.asarray(target_rot, dtype=float), self.rot)
        return self.clamp_action(a)

    def command(self, action: Any, action_dim: int) -> Any:
        import numpy as np
        from .robot import _rotation_error_vector

        env = self.env
        a = self.clamp_action(action).astype(float)
        eef = np.asarray(env._eef_pos(), dtype=float)
        eef_rot = np.asarray(env._eef_matrix(), dtype=float)
        self.pos = _setpoint_guard.project(self.pos + a[:3], eef, rebase=True)
        self.rot = _rotvec_to_matrix(a[3:6]) @ self.rot
        err = _rotation_error_vector(self.rot, eef_rot)
        if float(np.linalg.norm(err)) > TOUCH_SETPOINT_WINDUP_RAD:
            excess = _clamp_norm(err, TOUCH_SETPOINT_WINDUP_RAD)
            self.rot = _rotvec_to_matrix(excess) @ eef_rot
            err = excess
        offset = self.pos - eef
        xy = _clamp_norm(offset[:2], float(env.touch_max_command_step))
        z = float(np.clip(offset[2], -float(env.touch_max_command_step_z), float(env.touch_max_command_step_z)))
        offset = _clamp_norm(np.array([xy[0], xy[1], z]), TOUCH_OSC_OFFSET_MAX)
        osc = np.zeros(int(action_dim), dtype=np.float32)
        osc[:3] = np.clip(offset / env._osc_translation_output_max, -1.0, 1.0)
        osc[3:6] = np.clip(TOUCH_ORIENTATION_GAIN * err / env._orientation_output_max, -1.0, 1.0)
        if osc.size > 6:
            osc[6:] = 1.0
        return osc

"""Policy state: full proprioception including the controller's command target.

The policy observation's ``state`` is 24 float32 values in this fixed order
(``proprio_schema`` is the machine-readable form):

====  ========================  =====  ==============================================
idx   name                      units  meaning
====  ========================  =====  ==============================================
0:3   eef_pos_xyz               m      measured end-effector (tool) position, world
3:7   eef_quat_wxyz             -      measured tool-to-world orientation, wxyz
7:9   gripper_qpos              m      the two gripper or tool joints (old 9-D state)
9:16  arm_qpos                  rad    Panda joint1..joint7 positions
16:19 command_eef_pos_xyz       m      controller command target position, world
19:23 command_eef_quat_wxyz     -      command target orientation, tool-to-world wxyz,
                                       sign in the measured quaternion's hemisphere
23    gripper_command           -      controller gripper/tool command (see below)
====  ========================  =====  ==============================================

The first nine values are exactly the recorder's 9-D state, so readers
of the old state can keep reading ``state[:9]``. The command target is the
end-effector setpoint the 7-D delta actions are added to, read before the next
action (it already includes clipping and the windup projection).

``gripper_command`` follows the plant's action contract: Tabletop active
plants report the accepted desired tool target in [-1, 1] (+1 closed/on, -1
open/off; slewed motor target for organize, latched binary target for native
fingers, continuous target for block_build); touch (inert tool) reports 0.
Furniture arm plants report the latched suction/finger state (+1/-1), while
desk_lamp's pointer ball has no arm and no tool (joints and gripper_command are
zero; command pose is the measured ball pose).

The video instruction carries none of this (pixels only).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from vifbench.envs.robot_observation import CONTROL_STATE_DIM, control_state_schema

PROPRIO_STATE_DIM = 24
PROPRIO_SCHEMA_ID = "vif_full_proprio_v1"
PROPRIO_NAMES = (
    ["x", "y", "z", "qw", "qx", "qy", "qz", "finger_left", "finger_right"]
    + [f"joint{i}" for i in range(1, 8)]
    + ["cmd_x", "cmd_y", "cmd_z", "cmd_qw", "cmd_qx", "cmd_qy", "cmd_qz", "gripper_command"]
)


def quaternion(matrix: Any) -> np.ndarray:
    """Rotation matrix -> wxyz quaternion with non-negative w (canonical sign)."""
    q = Rotation.from_matrix(np.asarray(matrix, float)).as_quat()
    q = np.r_[q[3], q[:3]]
    return -q if q[0] < 0 else q


def align_quaternions(q, reference) -> np.ndarray:
    """Flip q (or rows of q) into the hemisphere of the reference quaternion(s).

    q and -q are the same rotation; w >= 0 alone flips sign from frame to frame
    when w is near zero (a tool pointing down), so the command quaternion
    follows the measured one instead."""
    q = np.array(q, dtype=np.float64)
    dot = np.sum(q * np.asarray(reference, np.float64), axis=-1, keepdims=True)
    return np.where(dot < 0, -q, q)


def proprio_state(measured, arm_qpos, command_position, command_quaternion, gripper_command) -> np.ndarray:
    measured = np.asarray(measured, dtype=np.float32).reshape(-1)
    if measured.shape == (CONTROL_STATE_DIM,):
        command_quaternion = align_quaternions(command_quaternion, measured[3:7])
    parts = [np.asarray(v, dtype=np.float32).reshape(-1) for v in
             (measured, arm_qpos, command_position, command_quaternion, [gripper_command])]
    expected = [(9,), (7,), (3,), (4,), (1,)]
    if any(v.shape != shape or not np.isfinite(v).all() for v, shape in zip(parts, expected)):
        raise ValueError("full proprioception requires finite state9, arm7, target xyz/wxyz and gripper1")
    return np.concatenate(parts)


def proprio_schema() -> list[dict[str, Any]]:
    return control_state_schema(CONTROL_STATE_DIM) + [
        dict(name="arm_qpos", slice=[9, 16], shape=[7], dtype="float32", units="rad", order="Panda joint1..joint7"),
        dict(name="command_eef_pos_xyz", slice=[16, 19], shape=[3], dtype="float32", units="m", frame="world"),
        dict(name="command_eef_quat_wxyz", slice=[19, 23], shape=[4], dtype="float32", units="unit quaternion",
             frame="world", convention="tool-to-world, wxyz, sign in the measured quaternion's hemisphere"),
        dict(name="gripper_command", slice=[23, 24], shape=[1], dtype="float32",
             units="normalized: +1 closed/on, -1 open/off; continuous for incremental or continuous grippers; 0 if unused"),
    ]


def full_state(env: Any, measured: Any) -> np.ndarray | None:
    """The 24-D state of a robot plant, or None for a plant without a robot arm
    model here (spec/kinematic stand-ins). Reads controller memory only; never
    steps physics or touches instruction data. The plants themselves are not
    edited: their source files are bound by frozen step-budget receipts."""
    measured = np.asarray(measured, np.float32)
    if measured.shape != (CONTROL_STATE_DIM,):
        return None
    if hasattr(env, "_native_qids") and getattr(env, "_motion_setpoint", None) is not None:  # NativePandaPlant
        sp = env._motion_setpoint
        return proprio_state(measured, env.data.qpos[env._native_qids], sp.pos, quaternion(sp.rot),
                             1. if env._native_aux_on else -1.)
    if hasattr(env, "arm_q") and hasattr(env, "grip"):  # block_build: pos/rot mirror the setpoint in both modes
        return proprio_state(measured, env.data.qpos[env.arm_q], env.pos, quaternion(env.rot), float(env.grip))
    if getattr(env, "_backend", None) is not None and hasattr(env, "_pose_hold_active"):  # robosuite Panda
        robot = env._backend.robots[0]
        joints = env._backend.sim.data.qpos[robot._ref_joint_pos_indexes]
        sp = getattr(env, "_motion_setpoint", None) or getattr(env, "_touch_setpoint", None)
        fingers = getattr(env, "_gripper_model", None)
        grip = (float(np.asarray(fingers.current_action)[-1])
                if fingers is not None and not env._pose_hold_active() else 0.)
        if sp is None:
            return proprio_state(measured, joints, measured[:3], measured[3:7], grip)
        return proprio_state(measured, joints, sp.pos, quaternion(sp.rot), grip)
    rig = getattr(env, "rig", None)
    if rig is None:
        return None
    # Furniture kinematic rigs: pure integration, no windup guard.
    if not hasattr(rig, "qadr"):  # pointer ball; no robot arm.
        return proprio_state(measured, np.zeros(7), measured[:3], measured[3:7], 0.)
    joints = rig.d.qpos[rig.qadr]
    grip = 1. if getattr(env, "_suction_on", getattr(env, "_grip_closed", False)) else -1.
    pos = getattr(env, "_osc_setpoint", getattr(env, "_osc_sp", None))
    pos = measured[:3] if pos is None else pos
    if hasattr(env, "_commanded_frame"):
        rot = env._commanded_frame()
    elif hasattr(env, "_R_pinch"):
        rot = env._R_pinch
    else:
        rot = rig.R() if hasattr(rig, "R") else Rotation.from_quat(measured[[4, 5, 6, 3]]).as_matrix()
    return proprio_state(measured, joints, pos, quaternion(rot), grip)


def with_full_state(env: Any, obs: Any) -> Any:
    """Return ``obs`` with its 9-D ``state`` replaced by the 24-D state."""
    if not isinstance(obs, dict) or "state" not in obs:
        return obs
    state = full_state(env, obs["state"])
    if state is None:
        return obs
    return {**obs, "state": state}


def replay_command_targets(states, actions, contract, initial_memory) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Command target seen before each recorded action, from the reset memory.

    Replays the recorded 7-D actions through the published integrator
    (``vifbench.action_contract``: norm caps and the measured windup), using
    the recorded pre-action measured states. Returns ``(pos[N,3],
    quat_wxyz[N,4], gripper_command[N])``; row t is the memory the policy saw
    with frame t, i.e. after actions 0..t-1.
    """
    from vifbench import action_contract as ac

    s = np.asarray(states, np.float64)
    a = np.asarray(actions, np.float64)
    n = len(a)
    if s.ndim != 2 or s.shape[1] < 7 or a.shape != (n, 7) or len(s) != n or not n:
        raise ValueError("expected N pre-action states and N seven-dimensional actions")
    if isinstance(contract, dict) and (
        str(contract.get("id", "")).startswith("block_build.")
        or contract.get("id") == ac.BLOCK_BUILD_ID
    ):
        return _replay_block_build(s, a, initial_memory)
    c = ac.validate_contract(contract)
    if c is not None and c["id"] == ac.FURNITURE_ID and c["translation"]["integration"] == "measured_delta":
        return s[:, :3].copy(), s[:, 3:7].copy(), np.zeros(n)
    pos = ac.commanded_positions(s, a, c, initial_memory)[:n]
    rot = ac.commanded_rotations(s, a, c, initial_memory)
    quat = np.stack([quaternion(r) for r in rot])
    if c["id"] == ac.PANDA_TOUCH_ID:
        grip = np.zeros(n)
    elif c["id"] == ac.PANDA_GRIPPER_ID:
        grip = ac.commanded_finger_targets(a, c, initial_memory)[:n, 1]
    else:
        on = ac.validate_command_memory(initial_memory, c)["auxiliary_on"]
        grip = np.r_[1. if on else -1., ac.auxiliary_intent(a, c, initial_memory)[:-1]]
    return pos, quat, grip


def _replay_block_build(s, a, initial_memory):
    """block_build's own law (environment._apply_osc_action): same caps and windup,
    the action is rounded to float32 first, and the gripper command is the
    clipped seventh channel (no latching)."""
    from vifbench import action_contract as ac
    from vifbench.envs.setpoint_guard import SETPOINT_WINDUP_M, SETPOINT_WINDUP_RAD

    law = {"translation": {"norm_cap": .05, "measured_windup": SETPOINT_WINDUP_M},
           "rotation": {"norm_cap": .25, "measured_windup": SETPOINT_WINDUP_RAD}}
    n = len(a)
    pos = np.empty((n, 3)); rot = np.empty((n, 3, 3)); grip = np.empty(n)
    p = np.asarray(initial_memory["position"], float); r = np.asarray(initial_memory["rotation"], float)
    g = float(initial_memory["gripper"])
    measured_rot = Rotation.from_quat(s[:, [4, 5, 6, 3]]).as_matrix()
    for t in range(n):
        pos[t], rot[t], grip[t] = p, r, g
        x = a[t].copy()
        x[:3] = ac.clamp_norm(x[:3], law["translation"]["norm_cap"])
        x[3:6] = ac.clamp_norm(x[3:6], law["rotation"]["norm_cap"])
        x[6] = np.clip(x[6], -1, 1)
        x = x.astype(np.float32).astype(np.float64)
        p = s[t, :3] + ac.clamp_norm(p + x[:3] - s[t, :3], law["translation"]["measured_windup"])
        r = Rotation.from_rotvec(x[3:6]).as_matrix() @ r
        err = Rotation.from_matrix(r @ measured_rot[t].T).as_rotvec()
        if np.linalg.norm(err) > law["rotation"]["measured_windup"]:
            r = Rotation.from_rotvec(ac.clamp_norm(err, law["rotation"]["measured_windup"])).as_matrix() @ measured_rot[t]
        g = float(x[6])
    return pos, np.stack([quaternion(m) for m in rot]), grip

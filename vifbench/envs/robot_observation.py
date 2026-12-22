"""Shared robot policy-observation contracts."""

from __future__ import annotations

from typing import Any

import numpy as np


CONTROL_STATE_DIM = 9
OSC_ACTION_DIM = 7
OSC_ACTION_LOW = np.full((OSC_ACTION_DIM,), -1.0, dtype=np.float32)
OSC_ACTION_HIGH = np.full((OSC_ACTION_DIM,), 1.0, dtype=np.float32)
OSC_ACTION_BOUNDS_SOURCE = (
    "vifbench.envs.robot_observation normalized OSC action contract "
    "([-1, 1] per action dimension)"
)


def control_state_vector(
    eef_pos_xyz: Any,
    eef_quat_wxyz: Any,
    gripper_qpos: Any,
) -> np.ndarray:
    """Compose the recorder's ``observation.state`` vector."""

    eef_pos = np.asarray(eef_pos_xyz, dtype=float).reshape(-1)
    eef_quat = np.asarray(eef_quat_wxyz, dtype=float).reshape(-1)
    gripper = np.asarray(gripper_qpos, dtype=float).reshape(-1)
    if eef_pos.shape != (3,):
        raise ValueError(f"eef_pos_xyz must have shape (3,), got {eef_pos.shape}")
    if eef_quat.shape != (4,):
        raise ValueError(f"eef_quat_wxyz must have shape (4,), got {eef_quat.shape}")
    if gripper.shape != (CONTROL_STATE_DIM - 7,):
        raise ValueError(
            "gripper_qpos must have shape "
            f"({CONTROL_STATE_DIM - 7},), got {gripper.shape}"
        )
    vector = np.concatenate((eef_pos, eef_quat, gripper)).astype(float, copy=False)
    if vector.shape != (CONTROL_STATE_DIM,):
        raise RuntimeError(f"control state has shape {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("control state contains non-finite values")
    return vector


def control_state_schema(state_dim: int = CONTROL_STATE_DIM) -> list[dict[str, Any]]:
    """Return the sidecar schema for ``observation.state``."""

    if state_dim < 7:
        raise ValueError("state_dim must include eef position and orientation")
    return [
        {
            "name": "eef_pos_xyz",
            "slice": [0, 3],
            "shape": [3],
            "dtype": "float32",
            "units": "m",
            "frame": "world",
        },
        {
            "name": "eef_quat_wxyz",
            "slice": [3, 7],
            "shape": [4],
            "dtype": "float32",
            "convention": "MuJoCo wxyz",
        },
        {
            "name": "gripper_qpos",
            "slice": [7, state_dim],
            "shape": [state_dim - 7],
            "dtype": "float32",
            "source": "robosuite gripper joint qpos",
        },
    ]


__all__ = [
    "CONTROL_STATE_DIM",
    "OSC_ACTION_DIM",
    "OSC_ACTION_BOUNDS_SOURCE",
    "OSC_ACTION_HIGH",
    "OSC_ACTION_LOW",
    "control_state_schema",
    "control_state_vector",
]

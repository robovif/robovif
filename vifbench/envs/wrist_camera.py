"""Frozen extra Panda camera for the pick-sanity A/B experiment.

Version ``panda_wrist_v1`` reproduces robosuite's existing eye-in-hand camera,
already used by the pick-sanity paired recordings. Coordinates below are local
to ``robot0_right_hand``. MuJoCo cameras look along local -Z with +Y up;
quaternions are wxyz. This module never changes tabletop_fixed_v1 or physics.

For replay, restore the recorded state / replay public controls first, then call
``render_wrist(model, data, renderer=renderer)``. Alternatively,
``render_recorded_wrist`` renders a full recorded qpos in a fresh MjData. Public
state24 is an observation, not a full simulation qpos snapshot.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

CAMERA_VERSION = "panda_wrist_v1"
CAMERA_NAME = "robot0_eye_in_hand"
MOUNT_BODY = "robot0_right_hand"
CAMERA_POSITION = (0.05, 0.0, 0.0)
CAMERA_QUATERNION_WXYZ = (0.0, 0.707108, 0.707108, 0.0)
CAMERA_FOVY_DEG = 75.0
CAMERA_RESOLUTION = (224, 224)  # width, height; no crop or image flip


def wrist_camera_definition() -> dict:
    """Return a fresh, JSON-serializable definition for export manifests."""
    return dict(version=CAMERA_VERSION, name=CAMERA_NAME, mount_body=MOUNT_BODY,
                pos=list(CAMERA_POSITION), quat_wxyz=list(CAMERA_QUATERNION_WXYZ),
                fovy=CAMERA_FOVY_DEG, resolution=list(CAMERA_RESOLUTION),
                geomgroup_0=False, sites=False, image_origin="top_left")


def mount_wrist_camera(root: ET.Element) -> ET.Element:
    """Add to Panda MJCF, or verify an existing definition without altering it."""
    body = root.find(f".//body[@name='{MOUNT_BODY}']")
    if body is None:
        raise ValueError(f"missing Panda hand body {MOUNT_BODY}")
    existing = root.find(f".//camera[@name='{CAMERA_NAME}']")
    if existing is not None:
        expected = (CAMERA_POSITION, CAMERA_QUATERNION_WXYZ)
        for key, value in zip(("pos", "quat"), expected):
            if not np.allclose(np.fromstring(existing.get(key, ""), sep=" "), value,
                               atol=1e-9, rtol=0):
                raise ValueError(f"{CAMERA_NAME} has a different {key}")
        if existing not in list(body) or float(existing.get("fovy", "nan")) != CAMERA_FOVY_DEG:
            raise ValueError(f"{CAMERA_NAME} has a different mount or field of view")
        return existing
    return ET.SubElement(body, "camera", name=CAMERA_NAME, mode="fixed",
                         pos="0.05 0 0", quat="0 0.707108 0.707108 0", fovy="75")


def render_wrist(model, data, *, renderer=None) -> np.ndarray:
    """Render current state as uint8 HWC RGB; a supplied renderer stays open.

    Use a dedicated 224x224 mujoco.Renderer to reuse a context across frames.
    Rendering does not step physics. The visibility flags match the production
    block view and paired recorder (hide collision geoms and debug sites).
    """
    import mujoco

    owned = renderer is None
    if owned:
        width, height = CAMERA_RESOLUTION
        renderer = mujoco.Renderer(model, width=width, height=height)
    try:
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        option.sitegroup[:] = 0
        renderer.update_scene(data, camera=CAMERA_NAME, scene_option=option)
        pixels = renderer.render().copy()
        if pixels.shape != (CAMERA_RESOLUTION[1], CAMERA_RESOLUTION[0], 3):
            raise ValueError(f"wrist renderer must output 224x224 RGB, got {pixels.shape}")
        return pixels
    finally:
        if owned:
            renderer.close()


def render_recorded_wrist(model, qpos, *, qvel=None, renderer=None) -> np.ndarray:
    """Render full recorded qpos without changing the caller's simulation data."""
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(qpos, dtype=float)
    if qvel is not None:
        data.qvel[:] = np.asarray(qvel, dtype=float)
    mujoco.mj_forward(model, data)
    return render_wrist(model, data, renderer=renderer)

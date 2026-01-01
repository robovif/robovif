"""The standard fixed third-person camera of the robot-tabletop families.

Design decisions (2026-10-17):
unless a family deliberately runs multi-view, every tabletop family's test
scenes are rendered from this ONE camera -- the default view, from which every
family must be unoccluded.  Instruction scenes with other views, or test-scene-view
diversity, are a separate axis decided later.  The furniture families keep
their own fixed per-family cameras.  touch_in_order uses it since 2026-10-17
(its generator stores it in every scene); the other tabletop families adopt it
as they move to it.

Pose: looking across the table from the Panda's left (+y), a little toward the
side away from the base (azimuth from +x), framed on the tabletop work region
(|x| <= 0.18, |y| <= 0.14 m: the touch reach region's box) plus a 35 mm object
margin and a pad, up to 7 cm above the table.  Chosen by measured arm occlusion
over full touch oracle rollouts:
lower elevations hide fewer objects behind the arm; 40 deg keeps far objects
from foreshortening.
"""

from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache
from typing import Any

import numpy as np

CAMERA_NAME = "tabletop_fixed_v1"
CAMERA_ELEVATION_DEG = 40.0
CAMERA_AZIMUTH_DEG = 75.5
CAMERA_FOVY_DEG = 45.0
CAMERA_RESOLUTION = (640, 512)
WORK_X_HALF = 0.18
WORK_Y_HALF = 0.14
_OBJECT_MARGIN = 0.035
_PAD = (0.012, 0.012, 0.010)
_TOP = 0.07


@lru_cache(maxsize=None)
def _camera_json() -> str:
    from vifbench.core.scene import canonical_json
    from .robot import TABLE_TOP_Z, _quat_from_matrix

    lower = np.array([-WORK_X_HALF - _OBJECT_MARGIN, -WORK_Y_HALF - _OBJECT_MARGIN, TABLE_TOP_Z]) - _PAD
    upper = np.array([WORK_X_HALF + _OBJECT_MARGIN, WORK_Y_HALF + _OBJECT_MARGIN, TABLE_TOP_Z + _TOP]) + _PAD
    az, el = math.radians(CAMERA_AZIMUTH_DEG), math.radians(CAMERA_ELEVATION_DEG)
    zaxis = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    forward = -zaxis
    xaxis = np.cross(forward, [0.0, 0.0, 1.0])
    xaxis /= np.linalg.norm(xaxis)
    yaxis = np.cross(xaxis, forward)
    target = 0.5 * (lower + upper)
    vt = math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0)
    ht = vt * CAMERA_RESOLUTION[0] / CAMERA_RESOLUTION[1]
    distance = 0.0
    for corner in itertools.product(*zip(lower, upper)):
        delta = np.asarray(corner) - target
        ahead = float(delta @ forward)
        distance = max(distance, abs(float(delta @ xaxis)) / ht - ahead, abs(float(delta @ yaxis)) / vt - ahead)
    position = target + 1.03 * distance * zaxis
    quat = _quat_from_matrix(np.column_stack((xaxis, yaxis, zaxis)))
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    return canonical_json({
        "name": "test",
        "fixed": CAMERA_NAME,
        "pos": r(position - [0.0, 0.0, TABLE_TOP_Z]),
        "xyaxes": r(np.concatenate([xaxis, yaxis])),
        "resolution": list(CAMERA_RESOLUTION),
        "fovy": CAMERA_FOVY_DEG,
        "frame_pos": r(position),
        "frame_quat": r(quat),
        "elevation_deg": CAMERA_ELEVATION_DEG,
        "azimuth_deg": CAMERA_AZIMUTH_DEG,
    })


def fixed_tabletop_camera() -> dict[str, Any]:
    """The standard tabletop scene camera dict (a fresh copy): RobotTabletopEnv
    renders exactly ``frame_pos`` / ``frame_quat``."""
    return json.loads(_camera_json())

"""Pen-down path of a stylus trajectory.

Moved out of ``vifbench.families.route_trace.oracle`` (2026-10-12) so stylus
families do not depend on route_trace, which was archived.
"""
from __future__ import annotations

import numpy as np

from vifbench.envs.tabletop import Trajectory


def traced_path(trajectory: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    pen = trajectory.tool_extra.get("pen", [])
    if len(pen) != len(trajectory.times):
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=float)
    mask = np.asarray([value == "down" or value is True for value in pen], dtype=bool)
    return (
        np.asarray(trajectory.tool_xy, dtype=float)[mask],
        np.asarray(trajectory.times, dtype=float)[mask],
    )


__all__ = ["traced_path"]

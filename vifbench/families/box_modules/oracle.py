from __future__ import annotations

from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory

from .common import script_for_rearrange


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class BoxModulesOracle:
    """Execute the deterministic restack reference trajectory.

    The plan is derived from the environment's CURRENT occupancy (not from
    the mission), so the same oracle runs on the test and instruction scenes even
    with their shared starting profile. Boxes are interchangeable:
    the pick assertion checks that SOME box was picked at each step -- the
    evaluator only cares which cells end up occupied."""

    def run(
        self,
        env: SpecTabletopEnv | Any,
        task: Task | dict[str, Any],
    ) -> Trajectory:
        mission = _mission(task)
        if str(mission.get("mission_type")) != "d7_shape":
            raise ValueError(f"unknown box_modules family: {mission.get('mission_type')!r}")
        script = script_for_rearrange(env.state(), mission["occupied_cells"])
        for row in script:
            if "goto" in row:
                env.step({"goto": list(row["goto"])})
            elif row.get("pick") is True:
                _state, _done, info = env.step({"pick": True})
                if info["picked"] is None:
                    raise RuntimeError("box_modules oracle failed to pick a box")
            elif row.get("place") is True:
                env.step({"place": True})
            else:
                raise ValueError(f"unsupported box_modules script row: {row!r}")
        native_env = getattr(env, "_PolicyEnv__env", env)
        finish = getattr(native_env, "finish_oracle", None)
        if callable(finish):
            finish()
        return env.trajectory


def oracle_rollout(
    env: SpecTabletopEnv | Any,
    task: Task | dict[str, Any],
) -> Trajectory:
    return BoxModulesOracle().run(env, task)


__all__ = ["BoxModulesOracle", "oracle_rollout"]

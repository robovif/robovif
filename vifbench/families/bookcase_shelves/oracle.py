from __future__ import annotations

from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory

from .common import script_for_slots


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class BookcaseShelvesOracle:
    """Execute the deterministic pick-and-seat reference trajectory.

    Shelves are interchangeable, so the pick assertion checks that SOME
    shelf was picked at each step (not a specific id) -- the evaluator only
    cares which slots end up occupied, never by which physical shelf."""

    def run(
        self,
        env: SpecTabletopEnv | Any,
        task: Task | dict[str, Any],
    ) -> Trajectory:
        mission = _mission(task)
        if str(mission.get("mission_type")) not in ("d7_slots", "d7_pins"):
            raise ValueError(f"unknown bookcase_shelves family: {mission.get('mission_type')!r}")
        if str(mission.get("mission_type")) == "d7_pins":
            from .hard_layout import install_order

            script = script_for_slots(
                env.state(), install_order(mission["occupied_slots"]), ordered=True
            )
        else:
            script = script_for_slots(env.state(), mission["occupied_slots"])
        for row in script:
            if "goto" in row:
                env.step({"goto": list(row["goto"])})
            elif row.get("pick") is True:
                _state, _done, info = env.step({"pick": True})
                if info["picked"] is None:
                    raise RuntimeError("bookcase_shelves oracle failed to pick a shelf")
            elif row.get("place") is True:
                env.step({"place": True})
            else:
                raise ValueError(f"unsupported bookcase_shelves script row: {row!r}")
        native = getattr(env, "_PolicyEnv__env", env)
        finish = getattr(native, "finish_oracle", None)
        if callable(finish):
            finish()
        return env.trajectory


def oracle_rollout(
    env: SpecTabletopEnv | Any,
    task: Task | dict[str, Any],
) -> Trajectory:
    return BookcaseShelvesOracle().run(env, task)


__all__ = ["BookcaseShelvesOracle", "oracle_rollout"]

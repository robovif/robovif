from __future__ import annotations

from typing import Any

from vifbench.core.test_case import Task
from vifbench.core.oracle import OracleIncompletableError
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory

from .common import script_for_placements


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class PaperCutOracle:
    """Execute the deterministic pick-and-stick reference trajectory.

    Free placement releases at the tool pose, which the environment reports
    as an unslotted place (event success False by design); the pick events
    are the ones asserted here."""

    def run(
        self,
        env: SpecTabletopEnv | Any,
        task: Task | dict[str, Any],
    ) -> Trajectory:
        mission = _mission(task)
        if str(mission.get("mission_type")) != "d3_placement":
            raise ValueError(f"unknown paper_cut family: {mission.get('mission_type')!r}")
        script = script_for_placements(env.state(), mission["placements"])
        for row in script:
            if "goto" in row:
                env.step({"goto": list(row["goto"])})
            elif row.get("pick") is True:
                _state, _done, info = env.step({"pick": True})
                expected = str(row["obj_id"])
                if str(info["picked"].get("obj_id")) != expected:
                    raise OracleIncompletableError(
                        f"paper_cut oracle failed to pick {expected}"
                    )
            elif row.get("place") is True:
                env.step({"place": True})
            else:
                raise ValueError(f"unsupported paper_cut script row: {row!r}")
        # The privileged oracle may receive the runner's policy proxy.
        # Its narrow public interface intentionally hides backend helpers.
        finish_owner = getattr(env, "_PolicyEnv__env", env)
        finish = getattr(finish_owner, "finish_oracle", None)
        if callable(finish):
            finish()
        return env.trajectory


def oracle_rollout(
    env: SpecTabletopEnv | Any,
    task: Task | dict[str, Any],
) -> Trajectory:
    return PaperCutOracle().run(env, task)


__all__ = ["PaperCutOracle", "oracle_rollout"]

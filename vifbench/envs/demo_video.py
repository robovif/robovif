"""Physical A1/A2 robot video instructions and the reused A3 renderer."""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from vifbench.envs.receptacle_geometry import MAX_ORGANIZE_REST_HEIGHT_M as OBJECT_DEMO_MAX_REST_HEIGHT_M
from vifbench.core.axes import a1_co, a2_cross, a3_disembodied
from vifbench.core.scene import Scene

from .robot import (
    DEMO_GOTO_SETTLE_MAX, DEMO_MAX_EE_SPEED, TABLE_TOP_Z, RobotTabletopEnv, _part_height,
)
from .robot_suction import (
    BLOCK_SETTLED_POSITION_TOLERANCE,
    BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD,
    DEFAULT_CARRY_OFFSET,
    DEFAULT_DROP_HEIGHT,
    RobotSuctionEnv,
    SUCTION_DEMO_DOWN_STEPS,
    SUCTION_DEMO_RETRACT_STEPS,
    SUCTION_DEMO_TERMINAL_SLACK_STEPS,
)
from .robot_stylus import (
    STYLUS_PEN_TARGET_Z,
    RobotStylusEnv,
    stylus_demo_minimum_steps,
    stylus_hover_z,
)
from .rendering import DEFAULT_SUPERSAMPLE
from .tv_remote_state import script_state_at as tv_script_state_at
from .tabletop import (
    A3_OBJECT_RENDER_CONTRACT,
    VIDEO_FPS,
    demo_duration,
    render_demo_video as render_cursor_demo,
    timed_demo_script,
)


# Steps held at the press target so the OSC end effector physically reaches
# the part (tracking lag), and the minimum retract allocation that hold time
# may be borrowed from.  Both fit inside the existing per-touch budget, so
# demo timing/dilation/frame parity are unchanged.
PRESS_HOLD_STEPS = 8
PRESS_MIN_RETRACT_STEPS = 4
_ALIASES = {
    "a1": a1_co,
    a1_co: a1_co,
    "a2": a2_cross,
    a2_cross: a2_cross,
    "a3": a3_disembodied,
    a3_disembodied: a3_disembodied,
}


@dataclass(frozen=True)
class DemoVideoResult:
    frames: np.ndarray
    effective_duration: float
    dilation: float
    executed_touch_count: int
    robot: str | None
    render_contract: str | None = None
    # part ids of the physically registered touches, in order (robot touch
    # clips only; empty where the renderer does not track them)
    touched_part_ids: tuple[str, ...] = ()
    # Index into the ordered recorder variants a object demo used, and that
    # variant's options (WP3c-D13), e.g. the Sawyer base offset.
    recorder_variant: int | None = None
    recorder_options: dict[str, Any] | None = None
    tv_remote_final_state: dict[str, Any] | None = None
    actual_execution_settings: dict[str, Any] | None = None


@dataclass(frozen=True)
class _TimedAction:
    kind: str
    value: Any
    minimum_steps: int


@dataclass(frozen=True)
class _TimedInterval:
    duration: float
    actions: tuple[_TimedAction, ...]


def _minimum_steps(distance: float, dt: float) -> int:
    if distance <= 1e-12:
        return 0
    return max(
        1,
        int(math.ceil(distance / (DEMO_MAX_EE_SPEED * dt) - 1e-12)),
    )


def _allocate_interval_steps(
    intervals: list[_TimedInterval],
    *,
    script_duration: float,
    dt: float,
) -> tuple[list[int], float, float]:
    """Allocate one uniformly dilated schedule without dropping an action."""

    if script_duration <= 0.0:
        return [0 for _ in intervals], 0.0, 1.0
    required_dilation = 1.0
    minimums: list[int] = []
    for interval in intervals:
        minimum = sum(action.minimum_steps for action in interval.actions)
        minimums.append(minimum)
        if minimum and interval.duration <= 0.0:
            raise ValueError(
                "a nonzero robot action cannot have a zero-length script interval"
            )
        if interval.duration > 0.0:
            required_dilation = max(
                required_dilation,
                minimum * dt / interval.duration,
            )

    raw = [interval.duration * required_dilation / dt for interval in intervals]
    steps = [
        max(minimum, int(math.floor(value)))
        for minimum, value in zip(minimums, raw)
    ]
    target_total = max(
        sum(minimums),
        int(round(script_duration * required_dilation / dt)),
    )
    while sum(steps) < target_total:
        index = max(range(len(steps)), key=lambda item: raw[item] - steps[item])
        steps[index] += 1
    while sum(steps) > target_total:
        candidates = [
            index for index, value in enumerate(steps) if value > minimums[index]
        ]
        if not candidates:
            break
        index = max(candidates, key=lambda item: steps[item] - raw[item])
        steps[index] -= 1

    effective_duration = float(sum(steps) * dt)
    return steps, effective_duration, effective_duration / script_duration


def _split_action_steps(total: int, actions: tuple[_TimedAction, ...]) -> list[int]:
    if not actions:
        return []
    minimums = [action.minimum_steps for action in actions]
    if total < sum(minimums):
        raise RuntimeError("timestamp schedule under-allocated a physical action")
    result = minimums.copy()
    for offset in range(total - sum(result)):
        result[offset % len(result)] += 1
    return result


def _stylus_intervals(
    scene: Scene,
    timed: list[dict[str, Any]],
    *,
    dt: float,
) -> tuple[np.ndarray, str, list[_TimedInterval]]:
    """Build the demonstrator-independent physical schedule for a route clip."""

    if float(timed[0]["t"]) != 0.0:
        raise ValueError("stylus demo scripts must begin at t=0")
    first = np.asarray(timed[0].get("xy", timed[0].get("goto")), dtype=float)
    if first.shape != (2,) or not np.isfinite(first).all():
        raise ValueError("stylus demo rows require finite xy pairs")
    initial_pen = str(timed[0].get("pen", "down"))
    if initial_pen not in ("up", "down"):
        raise ValueError("stylus script pen values must be 'up' or 'down'")

    pen_steps = _minimum_steps(
        abs(stylus_hover_z(scene) - STYLUS_PEN_TARGET_Z), dt
    )
    current = first.copy()
    current_pen = initial_pen
    previous_time = 0.0
    intervals: list[_TimedInterval] = []
    for row in timed[1:]:
        row_time = float(row["t"])
        point = np.asarray(row.get("xy", row.get("goto")), dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("stylus demo rows require finite xy pairs")
        actions: list[_TimedAction] = []
        distance = float(np.linalg.norm(point - current))
        if distance > 1e-12:
            actions.append(
                _TimedAction(
                    "goto",
                    point,
                    stylus_demo_minimum_steps(
                        scene, current, point, pen=current_pen, dt=dt
                    ),
                )
            )
        else:
            actions.append(_TimedAction("hold", None, 0))
        next_pen = str(row.get("pen", current_pen))
        if next_pen not in ("up", "down"):
            raise ValueError("stylus script pen values must be 'up' or 'down'")
        if next_pen != current_pen:
            actions.append(_TimedAction("pen", next_pen, pen_steps))
        intervals.append(_TimedInterval(row_time - previous_time, tuple(actions)))
        current = point
        current_pen = next_pen
        previous_time = row_time
    return first, initial_pen, intervals


def _suction_intervals(
    scene: Scene,
    timed: list[dict[str, Any]],
    *,
    dt: float,
) -> list[_TimedInterval]:
    """Build one timing plan shared by cursor, Panda, and Sawyer clips."""

    current = np.asarray(
        scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
    )
    previous_time = 0.0
    hover_z = TABLE_TOP_Z + max(
        _part_height(spec) for spec, _ in scene.parts
    ) + 0.060
    pick_place_z = TABLE_TOP_Z + DEFAULT_CARRY_OFFSET + DEFAULT_DROP_HEIGHT
    vertical_steps = _minimum_steps(abs(hover_z - pick_place_z), dt)
    down_steps = max(vertical_steps, SUCTION_DEMO_DOWN_STEPS)
    retract_steps = max(vertical_steps, SUCTION_DEMO_RETRACT_STEPS)
    intervals: list[_TimedInterval] = []
    for row in timed:
        row_time = float(row["t"])
        actions: list[_TimedAction] = []
        if "goto" in row or "xy" in row:
            point = np.asarray(row.get("goto", row.get("xy")), dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("suction demo goto rows require finite xy pairs")
            distance = float(np.linalg.norm(point - current))
            if distance > 1e-12:
                actions.append(
                    _TimedAction("goto", point, _minimum_steps(distance, dt))
                )
            current = point
        elif row.get("pick") is True:
            actions.append(
                _TimedAction(
                    "pick",
                    (down_steps, retract_steps),
                    down_steps + retract_steps,
                )
            )
        elif row.get("place") is True:
            value: tuple[Any, ...] = (down_steps, retract_steps)
            if scene.table.get("block_build_large") is True and "place_on" in row:
                from vifbench.families.block_build.common import place_action_for_script_row

                value = (*value, place_action_for_script_row(row)["place"])
            actions.append(
                _TimedAction(
                    "place",
                    value,
                    down_steps + retract_steps,
                )
            )
        else:
            raise ValueError(f"unsupported suction demo script step: {row!r}")
        if not actions:
            actions.append(_TimedAction("hold", None, 0))
        intervals.append(_TimedInterval(row_time - previous_time, tuple(actions)))
        previous_time = row_time
    return intervals


def _suction_motion_actions(
    interval: _TimedInterval,
    *,
    nominal_steps: int,
    env: Any,
    dt: float,
) -> tuple[_TimedAction, ...]:
    """Preserve physical work while pooling unused motion time globally.

    Action phases may occur earlier than nominal row timestamps. Order,
    targets, declared minima and the shared final duration remain unchanged.
    Gotos retain actual 3-D travel and their original settling allowance;
    stationary rows retain their full nominal hold, even for a no-op goto.
    An infeasible calendar still fails the final full-motion duration check.
    """
    bounded_actions: list[_TimedAction] = []
    for action in interval.actions:
        minimum = action.minimum_steps
        if action.kind == "goto":
            point = np.asarray(action.value, dtype=float)
            target = np.asarray([point[0], point[1], env._goto_travel_z()])
            distance = float(np.linalg.norm(target - env._eef_pos()))
            # Match _demo_goto's runtime travel minimum and preserve the
            # settling allowance already present in this nominal interval.
            # Borrowing those holds can create more subsequent recovery work
            # than it saves. No new settling or shared-duration slack is added.
            travel_minimum = max(1, int(math.ceil(distance / (DEMO_MAX_EE_SPEED * dt))))
            nominal_settle = min(DEMO_GOTO_SETTLE_MAX, max(0, nominal_steps - travel_minimum))
            minimum = max(minimum, travel_minimum + nominal_settle)
        elif action.kind == "hold":
            # Keep positive-duration stationary rows. Do not turn every hold
            # into spare motion credit merely because its distance is zero.
            minimum = max(minimum, nominal_steps)
        bounded_actions.append(_TimedAction(action.kind, action.value, minimum))
    return tuple(bounded_actions)


def _subsample(
    times: list[float],
    frames: list[np.ndarray],
    fps: float,
    duration: float,
) -> np.ndarray:
    if not frames:
        raise RuntimeError("simulator renderer produced no frames")
    count = max(1, int(round(duration * fps)))
    if count == 1:
        return np.asarray([frames[0]], dtype=np.uint8)
    output_times = np.linspace(0.0, duration, count, endpoint=True)
    source_times = np.asarray(times, dtype=float)
    indices = np.searchsorted(source_times, output_times, side="left")
    indices = np.clip(indices, 0, len(frames) - 1)
    for index, output_time in enumerate(output_times):
        candidate = int(indices[index])
        if candidate > 0 and abs(source_times[candidate - 1] - output_time) < abs(
            source_times[candidate] - output_time
        ):
            indices[index] = candidate - 1
    return np.ascontiguousarray(
        np.asarray([frames[int(index)] for index in indices], dtype=np.uint8)
    )


def _driver_robot_demo(
    scene: Scene,
    script: list[dict[str, Any]],
    *,
    robot: str,
    fps: float,
    seed: int,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> DemoVideoResult:
    """Render the high-level drive dialect, including real arm ratchets."""

    from vifbench.envs.robot_driver import RobotDriverEnv

    width, height = map(int, scene.camera["resolution"])
    env = RobotDriverEnv(
        seed=seed,
        robot=robot,
        camera_width=width,
        camera_height=height,
        supersample=supersample,
    )
    try:
        env.reset(scene)
        nominal_duration = demo_duration(scene, script, fps)
        baseline = float(env._sim_time)
        times = [0.0]
        frames = [np.asarray(env.render(), dtype=np.uint8)]

        def capture(time: float, frame: np.ndarray) -> None:
            times.append(float(time - baseline))
            frames.append(np.asarray(frame, dtype=np.uint8))

        env.set_frame_callback(capture, interval=1.0 / fps)
        for row in script:
            if "engage" in row:
                env.step({"engage": str(row["engage"])})
            elif "turn" in row:
                env.step(
                    {"turn": float(row["turn"]), "speed": float(row["speed"])}
                )
            elif row.get("disengage") is True:
                env.step({"disengage": True})
            else:
                raise ValueError(f"unsupported driver demo script step: {row!r}")
        realized_duration = max(float(env._sim_time) - baseline, 1.0 / fps)
        effective_duration = max(realized_duration, nominal_duration)
        completed = sum(
            event.get("kind") == "turn"
            and float(event.get("seat_depth_after", 0.0))
            >= float(event.get("seat_depth_before", 0.0))
            for event in env.trajectory.events
        )
        return DemoVideoResult(
            frames=_subsample(times, frames, fps, effective_duration),
            effective_duration=effective_duration,
            dilation=max(1.0, effective_duration / nominal_duration),
            executed_touch_count=int(completed),
            robot=robot,
        )
    finally:
        env.close()


def _validate_fastener_press_demo(scene: Scene, script: list[dict[str, Any]], trajectory: Any) -> None:
    """Judge the realized presses against this clip's authored video instruction script."""
    if (scene.table.get("mode") != "touch"
            or not any(spec["kind"] == "WorkpieceBolt" for spec, _ in scene.parts)):
        return
    from vifbench.core.oracle import OracleIncompletableError
    from vifbench.families.fastener_pattern.press.evaluator import FastenerPressEvaluator

    order = [str(row["part_id"]) for row in script if row.get("touch") is True]
    result = FastenerPressEvaluator().score(trajectory, {"order": order})
    if not result.success:
        raise OracleIncompletableError(f"fastener press video instruction failed: {result.notes}")


def _validate_winding_demo(scene: Scene, script: list[dict[str, Any]],
                           trajectory: Any, final_state: dict[str, Any]) -> None:
    """Use the public winding criterion on the actual single pen-down stroke."""
    if scene.table.get("mode") != "stylus" or "maneuver_vocabulary" not in scene.table:
        return
    from vifbench.core.oracle import OracleIncompletableError
    from vifbench.families.winding_trace.evaluator import WindingTraceEvaluator
    from vifbench.families.winding_trace.words import crossing_word

    pillars = sorted(((str(spec["id"]), pose["xy"]) for spec, pose in scene.parts
                      if str(spec["id"]).startswith("pillar_")), key=lambda value: value[1][0])
    # C4C shows the default program; B2 demonstrates the rule on each video instruction
    # layout. Its mission type comes from the authored clip, never the test task.mission.
    authored_path = np.asarray([row["xy"] for row in script if row.get("pen") == "down"], dtype=float)
    target = {"start_id": "start", "goal_id": "goal", "pillar_ids": [name for name, _ in pillars],
              "word": crossing_word(authored_path, [xy for _, xy in pillars])}
    result = WindingTraceEvaluator().score(trajectory, final_state, target)
    if not result.success:
        raise OracleIncompletableError(f"winding video instruction failed: {result.notes}")


def _robot_demo(
    scene: Scene,
    script: list[dict[str, Any]],
    *,
    robot: str,
    fps: float,
    seed: int,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> DemoVideoResult:
    if any(
        "engage" in row or "turn" in row or row.get("disengage") is True
        for row in script
    ):
        return _driver_robot_demo(
            scene,
            script,
            robot=robot,
            fps=fps,
            seed=seed,
            supersample=supersample,
        )
    width, height = map(int, scene.camera["resolution"])
    if scene.table.get("tv_remote") is not None:
        env_cls: Any = RobotTabletopEnv
    elif any(spec["kind"] == "Workpiece" for spec, _ in scene.parts):
        # fastener_pattern presses need the welded driver tool (spec 5b /), not
        # bare fingertips: reaching a low stud beside tall structure would
        # drive the gripper body into the casting.
        from vifbench.envs.robot_driver import RobotDriverEnv

        env_cls: Any = RobotDriverEnv
    else:
        env_cls = RobotTabletopEnv
    env = env_cls(
        seed=seed,
        robot=robot,
        camera_width=width,
        camera_height=height,
        supersample=supersample,
    )
    try:
        env.reset(scene)
        if env._motion_setpoint is not None:
            from vifbench.families.touch_in_order.oracle import TouchInOrderOracle

            rows = [row for row in script if row.get("touch") is True or row.get("event") == "touch"]
            positions = {str(spec["id"]): np.asarray(pose["xy"], float)
                         for spec, pose in scene.parts}
            order = []
            point = None
            for row in script:
                if "goto" in row or "xy" in row:
                    point = np.asarray(row.get("goto", row.get("xy")), float)
                if row.get("touch") is True or row.get("event") == "touch":
                    pid = row.get("part_id")
                    if pid is None and point is not None:
                        pid = min(positions, key=lambda p: float(np.linalg.norm(positions[p] - point)))
                    if pid is None:
                        raise ValueError("touch instruction needs a target")
                    order.append(str(pid))
            times = [0.0]
            frames = [np.asarray(env.render(), dtype=np.uint8)]
            env.set_frame_callback(lambda t, f: (times.append(float(t)), frames.append(np.asarray(f, dtype=np.uint8))),
                                   interval=1.0 / fps)
            TouchInOrderOracle().run(env, {"order": order,
                "hold_durations": [float(row.get("hold", 0.0)) for row in rows]})
            duration = float(env._sim_time)
            return DemoVideoResult(
                frames=_subsample(times, frames, fps, duration),
                effective_duration=duration,
                dilation=duration / max(demo_duration(scene, script, fps), env.dt),
                executed_touch_count=len(env.trajectory.events),
                robot=robot,
                render_contract="shared_motion_solver_v1",
                touched_part_ids=tuple(str(e["part_id"]) for e in env.trajectory.events
                                        if e.get("kind") == "touch"),
                actual_execution_settings={"motion_solver": "mink_toppra_v1", "fps": fps},
            )
        timed = timed_demo_script(scene, script)
        current = np.asarray(
            scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
        )
        previous_time = 0.0
        intervals: list[_TimedInterval] = []
        vertical_distance = abs(float(env.hover_z - env.press_z))
        touch_leg_steps = _minimum_steps(vertical_distance, env.dt)

        for row in timed:
            row_time = float(row["t"])
            actions: list[_TimedAction] = []
            if "goto" in row or "xy" in row:
                point = np.asarray(row.get("goto", row.get("xy")), dtype=float)
                distance = float(np.linalg.norm(point - current))
                if row_time == 0.0 and previous_time == 0.0:
                    if distance > 1e-12:
                        env._move_segment(
                            np.asarray([point[0], point[1], env.hover_z]),
                            record_samples=False,
                        )
                        env._commanded_tool_xy = point.copy()
                    current = point
                    continue
                if distance > 1e-12:
                    actions.append(
                        _TimedAction(
                            "goto",
                            point,
                            _minimum_steps(distance, env.dt),
                        )
                    )
                current = point
                if row.get("event") == "touch":
                    actions.append(
                        _TimedAction(
                            "touch",
                            (touch_leg_steps, touch_leg_steps),
                            2 * touch_leg_steps,
                        )
                    )
            elif row.get("touch") is True:
                actions.append(
                    _TimedAction(
                        "touch",
                        (touch_leg_steps, touch_leg_steps),
                        2 * touch_leg_steps,
                    )
                )
            else:
                raise ValueError(f"unsupported demo script step: {row!r}")
            if not actions:
                actions.append(_TimedAction("hold", None, 0))
            intervals.append(
                _TimedInterval(row_time - previous_time, tuple(actions))
            )
            previous_time = row_time

        script_duration = demo_duration(scene, timed, fps)
        interval_steps, effective_duration, dilation = _allocate_interval_steps(
            intervals,
            script_duration=script_duration,
            dt=env.dt,
        )
        baseline = float(env._sim_time)
        times = [0.0]
        frames = [np.asarray(env.render(), dtype=np.uint8)]

        def capture(time: float, frame: np.ndarray) -> None:
            times.append(float(time - baseline))
            frames.append(np.asarray(frame, dtype=np.uint8))

        env.set_frame_callback(capture, interval=1.0 / fps)
        for interval, budget in zip(intervals, interval_steps):
            action_steps = _split_action_steps(budget, interval.actions)
            for action, steps in zip(interval.actions, action_steps):
                if action.kind == "goto":
                    env._demo_goto(np.asarray(action.value, dtype=float), steps)
                elif action.kind == "touch":
                    down_min, retract_min = action.value
                    # Same total step budget as before (video timing, dilation
                    # and cross-demonstrator frame parity are untouched), but the
                    # surplus becomes a hold at the press target instead of a
                    # slower descent: the OSC end effector needs settle time at
                    # the bottom to make physical contact.
                    extra = steps - down_min - retract_min
                    hold = extra
                    retract = retract_min
                    if hold < PRESS_HOLD_STEPS:
                        shift = min(
                            max(retract - PRESS_MIN_RETRACT_STEPS, 0),
                            PRESS_HOLD_STEPS - hold,
                        )
                        hold += shift
                        retract -= shift
                    env._demo_touch(down_min, hold, retract)
                else:
                    env._demo_hold(steps)
        touches = sum(
            event.get("kind") == "touch" for event in env.trajectory.events
        )
        _validate_fastener_press_demo(scene, script, env.trajectory)
        elapsed = float(env._sim_time - baseline)
        if elapsed > effective_duration + 1e-9:
            # touch-toy demos settle each goto until the fingertip is over the
            # toy (RobotTabletopEnv._demo_goto), which can run past the timed
            # budget: keep every captured frame, record the real dilation
            effective_duration = elapsed
            dilation = max(dilation, effective_duration / script_duration)
        return DemoVideoResult(
            frames=_subsample(times, frames, fps, effective_duration),
            effective_duration=effective_duration,
            dilation=dilation,
            executed_touch_count=int(touches),
            robot=robot,
            touched_part_ids=tuple(
                str(event.get("part_id"))
                for event in env.trajectory.events
                if event.get("kind") == "touch"
            ),
            tv_remote_final_state=env.state().get("tv_remote"),
        )
    finally:
        env.close()


def _stylus_robot_demo(
    scene: Scene,
    script: list[dict[str, Any]],
    *,
    robot: str,
    fps: float,
    seed: int,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> DemoVideoResult:
    """Replay a route script with one timestamp budget and an in-scene trail."""

    timed = timed_demo_script(scene, script)
    dt = 1.0 / 20.0
    first, initial_pen, intervals = _stylus_intervals(scene, timed, dt=dt)
    script_duration = demo_duration(scene, timed, fps)
    trail_capacity = int(math.ceil(script_duration / dt * 4.0)) + 128
    width, height = map(int, scene.camera["resolution"])
    env = RobotStylusEnv(
        seed=seed,
        robot=robot,
        camera_width=width,
        camera_height=height,
        trail_capacity=trail_capacity,
        supersample=supersample,
    )
    try:
        env.reset(scene)
        marker = np.asarray(scene.table.get("start_marker", [-0.20, -0.15]))
        if float(np.linalg.norm(first - marker)) > 1e-12:
            env.step({"goto": first.tolist(), "speed": 0.24})
        if initial_pen != "up":
            env.step({"pen": initial_pen})

        interval_steps, effective_duration, dilation = _allocate_interval_steps(
            intervals,
            script_duration=script_duration,
            dt=dt,
        )
        baseline = float(env._sim_time)
        times = [0.0]
        frames = [np.asarray(env.render(), dtype=np.uint8)]

        def capture(time: float, frame: np.ndarray) -> None:
            times.append(float(time - baseline))
            frames.append(np.asarray(frame, dtype=np.uint8))

        env.set_frame_callback(capture, interval=1.0 / fps)
        for interval, budget in zip(intervals, interval_steps):
            action_steps = _split_action_steps(budget, interval.actions)
            for action, steps in zip(interval.actions, action_steps):
                if action.kind == "goto":
                    env._demo_goto(np.asarray(action.value, dtype=float), steps)
                elif action.kind == "pen":
                    env._demo_set_pen(str(action.value), steps)
                else:
                    env._demo_hold(steps)
        _validate_winding_demo(scene, script, env.trajectory, env.state())
        return DemoVideoResult(
            frames=_subsample(times, frames, fps, effective_duration),
            effective_duration=effective_duration,
            # Nearest-control-step quantization can make the effective clip a
            # fraction shorter than its real-valued timestamp. That is not a
            # speed-up request; dilation records only uniform slowdowns.
            dilation=max(1.0, dilation),
            executed_touch_count=0,
            robot=robot,
        )
    finally:
        env.close()


def _suction_robot_demo(
    scene: Scene,
    script: list[dict[str, Any]],
    *,
    robot: str,
    fps: float,
    seed: int,
    supersample: int = DEFAULT_SUPERSAMPLE,
    env_options: Mapping[str, Any] | None = None,
    check_obj_end_state: bool = False,
    dry_run: bool = False,
) -> DemoVideoResult:
    """Replay a pick-carry-place clip with physical free objects and welds."""

    timed = timed_demo_script(scene, script)
    dt = 1.0 / 20.0
    width, height = map(int, scene.camera["resolution"])
    env = RobotSuctionEnv(
        seed=seed,
        robot=robot,
        camera_width=width,
        camera_height=height,
        supersample=supersample,
        # Token demos (WP3c-D11/D13) pass recorder options, e.g. counting
        # support contact a long part makes on alternate ticks at a receptacle rim.
        **dict(env_options or {}),
    )
    validate_large_blocks = scene.table.get("block_build_large") is True
    release_snapshots = []
    try:
        env.reset(scene)
        if getattr(env, "pick_surface_points", False):
            timed = _with_suction_pick_points(env, timed)
        intervals = _suction_intervals(scene, timed, dt=dt)
        script_duration = demo_duration(scene, timed, fps)
        interval_steps, effective_duration, dilation = _allocate_interval_steps(
            intervals,
            script_duration=script_duration,
            dt=dt,
        )
        effective_duration += SUCTION_DEMO_TERMINAL_SLACK_STEPS * dt
        baseline = float(env._sim_time)
        times = [0.0]
        frames = [] if dry_run else [np.asarray(env.render(), dtype=np.uint8)]

        def capture(time: float, frame: np.ndarray) -> None:
            times.append(float(time - baseline))
            frames.append(np.asarray(frame, dtype=np.uint8))

        if not dry_run:
            env.set_frame_callback(capture, interval=1.0 / fps)
        for interval, budget in zip(intervals, interval_steps):
            bounded_actions = _suction_motion_actions(interval, nominal_steps=budget, env=env, dt=dt)
            for action in bounded_actions:
                if action.kind == "goto":
                    env._demo_goto(np.asarray(action.value, dtype=float), action.minimum_steps)
                elif action.kind in ("pick", "place"):
                    down, retract = action.value[:2]
                    if action.kind == "pick":
                        env._demo_pick(down, retract)
                    elif len(action.value) == 3:
                        env._place(action.value[2], control_steps=(down, retract))
                    else:
                        env._demo_place(down, retract)
                    if action.kind == "place" and validate_large_blocks:
                        release_snapshots.append(_suction_block_validation_state(env))
                else:
                    env._demo_hold(action.minimum_steps)
        elapsed_steps = int(round((float(env._sim_time) - baseline) / dt))
        planned_steps = int(round(effective_duration / dt))
        if elapsed_steps < planned_steps:
            env._demo_hold(planned_steps - elapsed_steps)
        places = sum(
            event.get("kind") == "place" and bool(event.get("success"))
            for event in env.trajectory.events
        )
        if check_obj_end_state:
            from vifbench.core.oracle import OracleIncompletableError

            # Token demos (WP3c-D11): every scripted place must succeed and the
            # video instruction must end in the arrangement it shows.
            scripted = sum(row.get("place") is True for row in timed)
            if places != scripted:
                raise OracleIncompletableError(
                    f"suction demo realized {places} of {scripted} placements"
                )
            _check_obj_demo_end_state(
                env,
                [
                    event
                    for event in env.trajectory.events
                    if event.get("kind") == "place" and bool(event.get("success"))
                ],
                "suction",
            )
        held = env.trajectory.tool_extra.get("held_obj", [])
        release_times = [
            float(env.trajectory.times[index])
            for index in range(1, min(len(held), len(env.trajectory.times)))
            if held[index - 1] is not None and held[index] is None
        ]
        if places and len(release_times) < places:
            raise RuntimeError(
                "suction demo trajectory is missing a recorded release edge"
            )
        from vifbench.core.oracle import OracleIncompletableError

        # A clip that cannot fit its shared duration is an incompletable demo
        # (still a RuntimeError for existing callers).
        if release_times and release_times[-1] > baseline + effective_duration + 1e-12:
            raise OracleIncompletableError(
                "suction demo release exceeded its shared render duration: "
                f"release={release_times[-1] - baseline:.3f}s, "
                f"duration={effective_duration:.3f}s"
            )
        elapsed_steps = int(round((float(env._sim_time) - baseline) / dt))
        if elapsed_steps > planned_steps:
            raise OracleIncompletableError(
                "suction demo motion exceeded its shared render duration: "
                f"motion={elapsed_steps * dt:.3f}s, duration={effective_duration:.3f}s"
            )
        if validate_large_blocks:
            _validate_suction_block_demo(
                scene, script, env.trajectory, _suction_block_validation_state(env),
                release_snapshots,
            )
        # Capture the actual terminal state even when the video cadence falls
        # between control ticks. Never substitute a pre-retract frame for it.
        if times[-1] < effective_duration - 1e-12:
            times.append(effective_duration)
            frames.append(_DRY_RUN_FRAMES[0] if dry_run else np.asarray(env.render(), dtype=np.uint8))
        return DemoVideoResult(
            frames=(
                _DRY_RUN_FRAMES if dry_run else _subsample(times, frames, fps, effective_duration)
            ),
            effective_duration=effective_duration,
            dilation=max(1.0, dilation),
            executed_touch_count=int(places),
            robot=robot,
        )
    finally:
        env.close()


# A released object rests on the table or a receptacle plate (body origin at its
# bottom, plates a few mm high); one still hanging from a finger is far higher.
# Asset-specific grasp heights for object demos (WP3c-D12), metres above the
# part's mid-height. The mug is 74.8 mm across and the jaws open to 79.6 mm at
# the pads, but the finger bodies above the pads still wedge it: grasped at
# mid-height (50 mm) it stayed on the fingers after release. Grasped at 80 mm
# the finger bodies clear its 100 mm top. Measured: +30 mm fixed 12 of 14
# failing mug clips and broke none of 16 passing ones; +40 mm let the pads
# stall above the rim (4 failed picks).
OBJECT_DEMO_GRASP_HEIGHT_BIAS_M = {
    "mug/f2f04190fabd42a399c2981f371093da": 0.030,
}
# Ordered recorder variants for object demos (WP3c-D13). Contact physics here is
# chaotic: a video instruction that drops or knocks a part under one execution
# usually completes under a slightly different one. The recorder tries these
# in order and keeps the first clip that realizes every placement and passes
# the end-state check. Same inputs, same order, so the clip is deterministic.
OBJECT_GRIPPER_DEMO_VARIANTS: tuple[dict[str, Any], ...] = (
    {},
    {"obj_place_xy_compensation": True},
    {"obj_place_xy_compensation": True, "open_steps": 40},
)
# Parts at least this tall are moved last under "tall_last" (the mug, 100 mm).
OBJECT_DEMO_TALL_PART_M = 0.06


# Placeholder frames of a physics-only (dry) replay; never returned to callers.
_DRY_RUN_FRAMES = np.zeros((1, 1, 1, 3), dtype=np.uint8)


def _first_completing_variant(
    record: Callable[..., DemoVideoResult],
    variants: tuple[dict[str, Any], ...],
) -> DemoVideoResult:
    """Pick the variant by physics-only replays, then render only that one.

    Rendering is most of a clip's cost and does not change the physics, so
    failed variants are tried without frames. The rendered replay of the
    chosen variant must complete as its dry run did (a determinism check).
    """

    from vifbench.core.oracle import OracleIncompletableError

    failures: list[str] = []
    for index, options in enumerate(variants):
        try:
            record(options, dry_run=True)
        except OracleIncompletableError as error:
            failures.append(f"variant {index}: {error}")
            continue
        try:
            result = record(options, dry_run=False)
        except OracleIncompletableError as error:
            raise RuntimeError(
                f"object demo variant {index} completed without frames but failed "
                f"when rendered (non-deterministic replay): {error}"
            ) from error
        return dataclasses.replace(
            result, recorder_variant=index, recorder_options=dict(options)
        )
    raise OracleIncompletableError(
        "object demo failed under every recorder variant: " + " | ".join(failures)
    )


# Token demos keep straight travel at least this far from the arm's base. The
# realistic table puts a column 0.25 m in front of the base; a straight move
# along it folds the Panda's elbow until link 2 meets link 5 (WP3c-D8).
OBJECT_DEMO_BASE_CLEARANCE_M = 0.30


def _check_obj_demo_end_state(
    env: Any,
    realized_places: list[dict[str, Any]],
    dialect: str,
) -> None:
    """An object video instruction must end in the arrangement it shows (WP3c-D7).

    Each place is scored once, after its own release; a part that stays hooked
    on a finger, or that a later pick knocks out of its receptacle, would otherwise
    pass unnoticed.
    """

    from vifbench.core.oracle import OracleIncompletableError

    if env.scene.table.get("family") == "organize":
        from vifbench.families.organize.evaluator import occupancy_from_final_poses
        final_state = env.state()
        occupancy = occupancy_from_final_poses(env.scene, final_state)
        last_receptacle = {str(event["obj_id"]): str(event["receptacle_id"])
                     for event in realized_places if event.get("receptacle_id") is not None}
        for part_id, receptacle_id in last_receptacle.items():
            if occupancy.get(receptacle_id) != part_id:
                raise OracleIncompletableError(
                    f"{dialect} demo ended with {part_id} outside {receptacle_id} or not resting on the table: "
                    f"{next(obj for obj in final_state['objects'] if obj['id'] == part_id)}"
                )
        return

    receptacles_by_id = {str(receptacle["id"]): receptacle for receptacle in env._receptacles}
    last_receptacle: dict[str, str] = {}
    for event in realized_places:
        if event.get("receptacle_id") is not None:
            last_receptacle[str(event.get("obj_id"))] = str(event["receptacle_id"])
    for part_id, receptacle_id in last_receptacle.items():
        body = np.asarray(env._obj_body_position(part_id), dtype=float)
        receptacle = receptacles_by_id[receptacle_id]
        if float(np.linalg.norm(body[:2] - np.asarray(receptacle["xy"], dtype=float))) > float(receptacle["radius"]):
            raise OracleIncompletableError(
                f"{dialect} demo ended with {part_id} outside {receptacle_id}"
            )
        if float(body[2]) - TABLE_TOP_Z > OBJECT_DEMO_MAX_REST_HEIGHT_M:
            raise OracleIncompletableError(
                f"{dialect} demo ended with {part_id} lifted off the table"
            )


def _with_suction_pick_points(env: Any, timed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move each pick's approach goto onto a graspable surface point."""

    adjusted = [dict(row) for row in timed]
    for index, row in enumerate(adjusted):
        if row.get("pick") is not True or index == 0:
            continue
        previous = adjusted[index - 1]
        if "goto" not in previous and "xy" not in previous:
            continue
        key = "goto" if "goto" in previous else "xy"
        obj_id = str(row.get("obj_id", previous.get("obj_id")))
        previous[key] = [float(value) for value in env.suction_pick_point(obj_id)]
    return adjusted


def reorder_obj_script(
    scene: Scene,
    script: list[dict[str, Any]],
    order: str | None,
    *,
    base_xy: Any = (-0.47, 0.0),
) -> list[dict[str, Any]]:
    """The same object moves in another order, with the script's own timing rule.

    Only for object scripts (``script_for_assignment``): a start goto followed
    by goto/pick/goto/place blocks, one per part.
    """

    if order is None:
        return script
    if order not in ("tall_last", "far_receptacles_first"):
        raise ValueError(f"unknown object demo order {order!r}")
    blocks = [script[index : index + 4] for index in range(1, len(script), 4)]
    if (len(script) - 1) % 4 or "goto" not in script[0] or any(
        not ("goto" in block[0] and block[1].get("pick") is True
             and "goto" in block[2] and block[3].get("place") is True)
        for block in blocks
    ):
        return script  # not a plain object script: keep its order
    heights = {str(spec["id"]): _part_height(spec) for spec, _ in scene.parts}
    base = np.asarray(base_xy, dtype=float)
    if order == "tall_last":
        key = lambda item: (heights[str(item[1][1]["obj_id"])] >= OBJECT_DEMO_TALL_PART_M, item[0])
    else:
        key = lambda item: (-float(np.linalg.norm(np.asarray(item[1][2]["goto"]) - base)), item[0])
    ordered = [block for _, block in sorted(enumerate(blocks), key=key)]
    current = np.asarray(script[0]["goto"], dtype=float)
    time = float(script[0].get("t", 0.0))
    result: list[dict[str, Any]] = [dict(script[0])]
    for goto_part, pick, goto_receptacle, place in ordered:
        part_xy = np.asarray(goto_part["goto"], dtype=float)
        time += max(0.12, float(np.linalg.norm(part_xy - current)) / 1.20)
        result.append({**goto_part, "t": round(time, 9)})
        time += 0.14
        result.append({**pick, "t": round(time, 9)})
        receptacle_xy = np.asarray(goto_receptacle["goto"], dtype=float)
        time += max(0.12, float(np.linalg.norm(receptacle_xy - part_xy)) / 1.20)
        result.append({**goto_receptacle, "t": round(time, 9)})
        time += 0.14
        result.append({**place, "t": round(time, 9)})
        current = receptacle_xy
    return result


def _base_clear_via(
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    base_xy: np.ndarray,
    clearance: float = OBJECT_DEMO_BASE_CLEARANCE_M,
) -> list[float] | None:
    """A via point that keeps a straight move's interior clear of the base."""

    start, end, base = (np.asarray(v, dtype=float) for v in (start_xy, end_xy, base_xy))
    segment = end - start
    length_sq = float(segment @ segment)
    if length_sq <= 1e-12:
        return None
    fraction = float((base - start) @ segment / length_sq)
    if not 0.0 < fraction < 1.0:
        return None  # the closest point is an endpoint, which cannot move
    closest = start + fraction * segment
    offset = closest - base
    distance = float(np.linalg.norm(offset))
    if distance >= clearance or distance <= 1e-9:
        return None
    via = base + offset * (clearance / distance)
    return [float(via[0]), float(via[1])]


def _robot_base_xy(env: Any) -> np.ndarray:
    robot = env._backend.robots[0]
    sim = env._backend.sim
    body_id = sim.model.body_name2id(robot.robot_model.root_body)
    return np.asarray(sim.data.body_xpos[body_id][:2], dtype=float)


def _suction_block_validation_state(env: RobotSuctionEnv) -> dict[str, Any]:
    """Read actual contacts for clip admission without changing runtime state."""
    from .observed_block_state import apply_observed_supports
    state = env.state()
    observation = env._native_block_observation()
    blocks, graph = apply_observed_supports(state["block_states"], observation.support_context())
    result = copy.deepcopy(state)
    result["block_states"], result["support_graph"] = blocks, graph
    return result


def _validate_suction_block_demo(scene, script, trajectory, final_state, release_snapshots):
    """Validate the demonstrated script, never a text-corrected test scene target.

    Only native A1/A2 suction Block clips call this gate. A3 cursor synthesis
    and Token demos keep their existing paths. No control or render calls.
    """
    from vifbench.core.oracle import OracleIncompletableError
    from vifbench.families.block_build.common import (
        replay_script, PRODUCT_XY_TOLERANCE_M, PRODUCT_Z_TOLERANCE_M, PRODUCT_YAW_TOLERANCE_RAD,
    )

    def fail(message):
        raise OracleIncompletableError("suction Block demo " + message)

    def identity(row):
        value = row.get("block_id", row.get("obj_id", row.get("id")))
        if not isinstance(value, str) or not value:
            fail("lacks an authored or measured Block identity")
        return value

    def finite(value, field):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(float(value))):
            fail("lacks finite " + field)
        return float(value)

    def state_blocks(state):
        rows = state.get("block_states")
        if not isinstance(rows, list):
            fail("lacks measured terminal Block states")
        result = {identity(row): row for row in rows}
        if len(result) != len(rows):
            fail("contains duplicate measured Block identities")
        return result

    def pose_values(value):
        pose = value.get("pose")
        if not isinstance(pose, dict) or not isinstance(pose.get("xy"), (list, tuple, np.ndarray)) or len(pose["xy"]) != 2:
            fail("lacks measured pose")
        xyz = np.array([finite(pose["xy"][0], "x"), finite(pose["xy"][1], "y"), finite(pose.get("z"), "z")])
        return xyz, finite(pose.get("yaw"), "yaw")

    def check_pose(actual, expected, name):
        xyz, yaw = pose_values(actual)
        target, target_yaw = pose_values(expected)
        if (float(np.linalg.norm(xyz[:2]-target[:2])) > PRODUCT_XY_TOLERANCE_M
                or abs(float(xyz[2]-target[2])) > PRODUCT_Z_TOLERANCE_M):
            fail(f"placed {name} outside original XY/Z pose bounds")
        error = abs((yaw-target_yaw+math.pi) % (2*math.pi)-math.pi)
        if error > PRODUCT_YAW_TOLERANCE_RAD:
            fail(f"placed {name} outside original 0.05 rad yaw bound")

    authored = {kind: [row for row in script if row.get(kind) is True] for kind in ("pick", "place")}
    realized = {kind: [event for event in trajectory.events if event.get("kind") == kind] for kind in authored}
    for kind in authored:
        if (len(authored[kind]) != len(realized[kind])
                or any(event.get("success") is not True for event in realized[kind])
                or [identity(row) for row in authored[kind]] != [identity(row) for row in realized[kind]]):
            fail(f"did not realize every authored {kind} with the correct identity/order")
    if any(event.get("kind") in ("topple", "slip") for event in trajectory.events):
        fail("contains a topple or slip")
    if len(release_snapshots) != len(authored["place"]):
        fail("lacks one actual state per authored release")
    reference_trajectory, reference_state = replay_script(scene, script)
    expected_releases = [event for event in reference_trajectory.events if event.get("kind") == "place"]
    if len(expected_releases) != len(authored["place"]):
        fail("reference script did not realize its authored releases")
    for row, event, expected, snapshot in zip(authored["place"], realized["place"], expected_releases, release_snapshots):
        name = identity(row)
        if identity(expected) != name or expected.get("success") is not True:
            fail("authored script reference is invalid")
        if finite(event.get("physical_position_error"), "physical_position_error") > BLOCK_SETTLED_POSITION_TOLERANCE:
            fail(f"release error for {name} exceeds original physical settle bound")
        if finite(event.get("physical_upright_error_rad"), "physical_upright_error_rad") > BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD:
            fail(f"release of {name} exceeds original upright bound")
        blocks = state_blocks(snapshot)
        if name not in blocks:
            fail(f"release state is missing {name}")
        block = blocks[name]
        if block.get("held") or block.get("toppled") or block.get("stable") is not True:
            fail(f"release of {name} is not physically stable")
        expected_support = set(row.get("expected_support", []))
        if set(expected.get("support_set", [])) != expected_support or set(block.get("support_set", [])) != expected_support:
            fail(f"release of {name} has the wrong actual support")
        check_pose(block, {"pose": expected["release_pose"]}, name)
    observed = state_blocks(final_state)
    reference = state_blocks(reference_state)
    if set(observed) != set(reference) or final_state.get("held_obj") is not None:
        fail("terminal inventory or held state differs from demonstrated script")
    placed_ids = {identity(row) for row in authored["place"]}
    for name, block in observed.items():
        if block.get("held") or block.get("toppled") or block.get("stable") is not True:
            fail(f"terminal Block {name} is unstable")
        if set(block.get("support_set", [])) != set(reference[name].get("support_set", [])):
            fail(f"terminal support changed for {name}")
        if name in placed_ids:
            check_pose(block, reference[name], name)
    tolerance = float(scene.table.get("distractor_displacement_tolerance_m", .005))
    for spec, initial in scene.parts:
        if spec.get("role") != "distractor":
            continue
        xyz, _ = pose_values(observed[str(spec["id"])])
        start, _ = pose_values({"pose": initial})
        if float(np.linalg.norm(xyz-start)) > tolerance:
            fail("disturbed a clutter Block beyond original tolerance")


def _validate_organize_demo_geometry(scene: Scene, final_state: dict[str, Any]) -> None:
    """A recorder variant must satisfy the same clear-zone geometry as scoring."""
    if scene.table.get("family") != "organize":
        return
    from vifbench.core.oracle import OracleIncompletableError
    from vifbench.families.organize.evaluator import convention_zone_violations, occupancy_from_final_poses
    occupancy = occupancy_from_final_poses(scene, final_state)
    if sum(value is not None for value in occupancy.values()) != len(scene.parts):
        raise OracleIncompletableError("gripper demo objects are not placed and resting on the table")
    violations = convention_zone_violations(scene, final_state)
    if violations:
        raise OracleIncompletableError(f"gripper demo violates convention clear zone: {violations} rendered objects")


def _actual_gripper_execution_settings(env: Any) -> dict[str, Any]:
    """Capture settings after the case has resolved the native environment."""
    metadata = copy.deepcopy(getattr(env, "metadata", {}))
    settings = {"environment_metadata": metadata}
    for key in ("robot", "control_freq", "open_steps", "close_steps", "carry_clearance",
                "held_pad_torsion", "obj_place_xy_compensation", "obj_grasp_height_bias_m"):
        if hasattr(env, key):
            settings[key] = copy.deepcopy(getattr(env, key))
    return settings


def _gripper_robot_demo(
    scene: Scene,
    script: list[dict[str, Any]],
    *,
    robot: str,
    fps: float,
    seed: int,
    supersample: int = DEFAULT_SUPERSAMPLE,
    env_options: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> DemoVideoResult:
    """Replay a bounded physical pick/place clip with parallel jaws."""

    from vifbench.core.oracle import OracleIncompletableError

    from .robot_gripper import RobotGripperEnv

    width, height = map(int, scene.camera["resolution"])
    block_scene = any(spec.get("kind") == "Block" for spec, _ in scene.parts)
    env = RobotGripperEnv(
        seed=seed,
        robot=robot,
        camera_width=width,
        camera_height=height,
        supersample=supersample,
        # Panda object demos only (WP3c-D3): held assets do not swing round the
        # jaw axis. Measured at seed 0 it fixed 17 of 17 Panda wrench failures
        # but lowered the Sawyer's pass count (22/31 -> 17/31 clips), so the
        # Sawyer keeps stock pads. Block demos keep the physics their R5/R6
        # recovery was tuned on.
        held_pad_torsion=(not block_scene and robot == "Panda"),
        obj_grasp_height_bias_m=(
            {} if block_scene else OBJECT_DEMO_GRASP_HEIGHT_BIAS_M
        ),
        **dict(env_options or {}),
    )
    try:
        env.reset(scene)
        actual_execution_settings = {**_actual_gripper_execution_settings(env),
                                     "renderer": "native_robot", "fps": float(fps),
                                     "physics_seed": int(seed), "supersample": int(supersample),
                                     "resolution": [width, height], "scene_mode": scene.table["mode"],
                                     "render_style": "cozy"}
        timed = timed_demo_script(scene, script)
        nominal_duration = demo_duration(scene, timed, fps)
        baseline = float(env._sim_time)
        times = [0.0]
        frames = [] if dry_run else [np.asarray(env.render(), dtype=np.uint8)]

        def capture(time: float, frame: np.ndarray) -> None:
            times.append(float(time - baseline))
            frames.append(np.asarray(frame, dtype=np.uint8))

        def event_id(event: dict[str, Any]) -> str:
            return str(event.get("block_id", event.get("obj_id")))

        def pick_expected(part_id: str) -> None:
            info: dict[str, Any] = {}
            for _attempt in range(5):
                state = env.state()
                part = next(
                    value
                    for value in state["parts"]
                    if str(value["id"]) == part_id
                )
                env.step({"goto": list(part["pose"]["xy"])})
                _state, _done, info = env.step({"pick": True})
                if bool(info["picked"].get("success", False)):
                    if event_id(info["picked"]) != part_id:
                        raise OracleIncompletableError(
                            "gripper demo picked a sibling object"
                        )
                    return
            raise OracleIncompletableError(
                f"gripper demo exhausted five picks for {part_id}"
            )

        if not dry_run:
            env.set_frame_callback(capture, interval=1.0 / fps)
        base_xy = None if block_scene else _robot_base_xy(env)
        last_goto: list[float] | None = None
        for row in timed:
            if "goto" in row or "xy" in row:
                last_goto = list(row.get("goto", row.get("xy")))
                if base_xy is not None:
                    via = _base_clear_via(env._eef_pos()[:2], np.asarray(last_goto), base_xy)
                    if via is not None:
                        env.step({"goto": via})
                env.step({"goto": last_goto})
            elif row.get("pick") is True:
                expected = str(row.get("block_id", row.get("obj_id")))
                pick_expected(expected)
            elif row.get("place") is True:
                expected = str(row.get("block_id", row.get("obj_id")))
                if last_goto is None:
                    raise ValueError("gripper demo place has no target goto")
                recovery_rounds = 0
                while True:
                    _state, _done, info = env.step({"place": True})
                    placed = info["placed"]
                    if bool(placed.get("success", False)):
                        if event_id(placed) != expected:
                            raise OracleIncompletableError(
                                "gripper demo placed a sibling object"
                            )
                        break
                    if (
                        placed.get("failure_channel") == "empty_gripper"
                        and recovery_rounds < 2
                    ):
                        recovery_rounds += 1
                        pick_expected(expected)
                        env.step({"goto": list(last_goto)})
                        continue
                    raise OracleIncompletableError(
                        f"gripper demo failed to place {expected}: {placed}"
                    )
            else:
                raise ValueError(f"unsupported gripper demo script step: {row!r}")

        realized_duration = float(env._sim_time) - baseline
        if realized_duration < nominal_duration:
            remaining = int(
                math.ceil((nominal_duration - realized_duration) / env.dt)
            )
            env._demo_hold(remaining)

        if scene.table.get("family") == "organize":
            from vifbench.envs.robot_pick_place import legacy_token_resting_on_table as resting_on_table
            # Allow two seconds of real physics for the final release to stop.
            # This changes the clip duration, never the admission predicate.
            for _ in range(int(math.ceil(2.0 / env.dt))):
                terminal = env.state()
                if all(resting_on_table(obj, terminal.get("held_obj"))
                       for obj in terminal["objects"]):
                    break
                env._demo_hold(1)

        expected_places = [row for row in timed if row.get("place") is True]
        realized_places = [
            event
            for event in env.trajectory.events
            if event.get("kind") == "place" and bool(event.get("success"))
        ]
        if len(realized_places) != len(expected_places):
            raise OracleIncompletableError(
                "gripper demo did not realize every authored placement"
            )
        for expected_row, realized in zip(expected_places, realized_places):
            expected_id = str(
                expected_row.get("block_id", expected_row.get("obj_id"))
            )
            if event_id(realized) != expected_id:
                raise OracleIncompletableError(
                    "gripper demo placement order diverged from its script"
                )
            expected_support = {
                str(value) for value in expected_row.get("expected_support", [])
            }
            if realized.get("block_id") is not None and {
                str(value) for value in realized.get("support_set", [])
            } != expected_support:
                raise OracleIncompletableError(
                    f"gripper demo placed {expected_id} on the wrong support"
                )
            if realized.get("block_id") is not None:
                for field in (
                    "physical_position_error",
                    "physical_yaw_error_rad",
                ):
                    value = realized.get(field)
                    if (
                        not isinstance(value, (int, float, np.integer, np.floating))
                        or isinstance(value, (bool, np.bool_))
                        or not math.isfinite(float(value))
                    ):
                        raise OracleIncompletableError(
                            f"gripper demo Block event lacks measured {field}"
                        )
            if float(realized.get("physical_position_error", 0.0)) > 0.006:
                raise OracleIncompletableError(
                    f"gripper demo placed {expected_id} outside 6 mm"
                )
            if float(realized.get("physical_yaw_error_rad", 0.0)) > 0.05:
                raise OracleIncompletableError(
                    f"gripper demo placed {expected_id} outside 0.05 rad"
                )
        if any(
            event.get("kind") == "topple" for event in env.trajectory.events
        ):
            raise OracleIncompletableError("gripper demo contains a topple")

        final_state = env.state()
        final_parts = {str(value["id"]): value for value in final_state["parts"]}
        if any(
            bool(value.get("toppled", False))
            or not bool(value.get("stable", False))
            for value in final_state.get("block_states", [])
        ):
            raise OracleIncompletableError(
                "gripper demo terminal Block state is unstable"
            )
        last_place_by_id = {
            event_id(event): event
            for event in realized_places
            if event.get("block_id") is not None
        }
        for part_id, event in last_place_by_id.items():
            released = event["release_pose"]
            observed = final_parts[part_id]["pose"]
            drift = float(
                np.linalg.norm(
                    np.asarray(
                        [*observed["xy"], float(observed.get("z", 0.0))]
                    )
                    - np.asarray(
                        [*released["xy"], float(released.get("z", 0.0))]
                    )
                )
            )
            yaw_drift = abs(
                (
                    float(observed.get("yaw", 0.0))
                    - float(released.get("yaw", 0.0))
                    + math.pi
                )
                % (2.0 * math.pi)
                - math.pi
            )
            if drift > 0.006 or yaw_drift > 0.05:
                raise OracleIncompletableError(
                    f"gripper demo terminal drift invalidated {part_id}"
                )
        distractor_tolerance = float(
            scene.table.get("distractor_displacement_tolerance_m", 0.005)
        )
        for spec, initial_pose in scene.parts:
            if str(spec.get("role")) != "distractor":
                continue
            observed = final_parts[str(spec["id"])]["pose"]
            displacement = float(
                np.linalg.norm(
                    np.asarray(
                        [*observed["xy"], float(observed.get("z", 0.0))]
                    )
                    - np.asarray(
                        [
                            *initial_pose["xy"],
                            float(initial_pose.get("z", 0.0)),
                        ]
                    )
                )
            )
            if displacement > distractor_tolerance:
                raise OracleIncompletableError(
                    "gripper demo disturbed a clutter Block beyond tolerance"
                )
        if not block_scene:
            _check_obj_demo_end_state(env, realized_places, "gripper")
            _validate_organize_demo_geometry(scene, final_state)
        effective_duration = max(
            float(env._sim_time) - baseline,
            1.0 / fps,
        )
        places = sum(
            event.get("kind") == "place" and bool(event.get("success"))
            for event in env.trajectory.events
        )
        return DemoVideoResult(
            frames=(
                _DRY_RUN_FRAMES if dry_run else _subsample(times, frames, fps, effective_duration)
            ),
            effective_duration=effective_duration,
            dilation=max(
                1.0,
                effective_duration / max(nominal_duration, 1.0 / fps),
            ),
            executed_touch_count=int(places),
            robot=robot,
            actual_execution_settings=actual_execution_settings,
        )
    finally:
        env.close()


def render_demo_result(
    instruction_scene: Scene,
    script: list[dict[str, Any]],
    demonstrator: str,
    *,
    fps: float = VIDEO_FPS,
    seed: int = 0,
    goal_image_only: bool = False,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> DemoVideoResult:
    """Render one clip; A2 is robosuite's stock Sawyer arm."""

    if not isinstance(instruction_scene, Scene):
        raise TypeError("instruction_scene must be a Scene")
    frame_rate = float(fps)
    if not math.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("fps must be finite and positive")
    try:
        normalized = _ALIASES[demonstrator]
    except KeyError as error:
        raise ValueError(f"unknown demonstrator {demonstrator!r}") from error
    mode = str(instruction_scene.table.get("mode", "touch"))
    suction = mode == "suction"
    gripper = mode == "gripper"
    if suction and normalized == a3_disembodied:
        timed = timed_demo_script(instruction_scene, script)
        intervals = _suction_intervals(
            instruction_scene, timed, dt=1.0 / 20.0
        )
        nominal_duration = demo_duration(instruction_scene, timed, frame_rate)
        _, effective_duration, raw_dilation = _allocate_interval_steps(
            intervals,
            script_duration=nominal_duration,
            dt=1.0 / 20.0,
        )
        effective_duration += SUCTION_DEMO_TERMINAL_SLACK_STEPS / 20.0
        dilation = max(1.0, raw_dilation)
        cursor_script = [
            {**step, "t": float(step["t"]) * dilation} for step in timed
        ]
        frames = render_cursor_demo(
            instruction_scene,
            cursor_script,
            demonstrator=a3_disembodied,
            fps=frame_rate,
            stylus=False,
            goal_image_only=goal_image_only,
            supersample=supersample,
        )
        target_frames = max(1, int(round(effective_duration * frame_rate)))
        if not goal_image_only and len(frames) < target_frames:
            tail = np.repeat(frames[-1:, :, :, :], target_frames - len(frames), axis=0)
            frames = np.ascontiguousarray(np.concatenate([frames, tail], axis=0))
        return DemoVideoResult(
            frames=frames,
            effective_duration=effective_duration,
            dilation=dilation,
            executed_touch_count=sum(
                step.get("place") is True for step in script
            ),
            robot=None,
            render_contract=(A3_OBJECT_RENDER_CONTRACT
                if not any(spec["kind"] == "Block" for spec, _ in instruction_scene.parts) else None),
        )
    if normalized == a3_disembodied:
        stylus = str(instruction_scene.table.get("mode", "touch")) == "stylus"
        cursor_script = script
        effective_duration = demo_duration(instruction_scene, script, frame_rate)
        dilation = 1.0
        if stylus:
            timed = timed_demo_script(instruction_scene, script)
            _, _, intervals = _stylus_intervals(
                instruction_scene, timed, dt=1.0 / 20.0
            )
            _, effective_duration, raw_dilation = _allocate_interval_steps(
                intervals,
                script_duration=effective_duration,
                dt=1.0 / 20.0,
            )
            dilation = max(1.0, raw_dilation)
            cursor_script = [
                {**step, "t": float(step["t"]) * dilation} for step in timed
            ]
        frames = render_cursor_demo(
            instruction_scene,
            cursor_script,
            demonstrator=a3_disembodied,
            fps=frame_rate,
            stylus=stylus,
            goal_image_only=goal_image_only,
            supersample=supersample,
        )
        return DemoVideoResult(
            frames=frames,
            effective_duration=effective_duration,
            dilation=dilation,
            executed_touch_count=(
                sum(step.get("place") is True for step in script)
                if gripper
                else sum(
                    step.get("touch") is True or step.get("event") == "touch"
                    for step in script
                )
            ),
            robot=None,
            actual_execution_settings={"renderer": "cursor", "fps": frame_rate,
                                       "physics_seed": int(seed), "supersample": int(supersample),
                                       "resolution": list(instruction_scene.camera["resolution"]),
                                       "scene_mode": mode, "render_style": "cozy"},
            render_contract=(A3_OBJECT_RENDER_CONTRACT
                if gripper and not any(spec["kind"] == "Block" for spec, _ in instruction_scene.parts) else None),
            tv_remote_final_state=tv_script_state_at(
                instruction_scene, timed_demo_script(instruction_scene, cursor_script), math.inf
            ),
        )
    robot = "Panda" if normalized == a1_co else "Sawyer"
    obj_scene = not any(spec["kind"] == "Block" for spec, _ in instruction_scene.parts)
    if suction:
        result = _suction_robot_demo(
            instruction_scene,
            script,
            robot=robot,
            fps=frame_rate,
            seed=seed,
            supersample=supersample,
        )
    elif gripper:
        if obj_scene:
            result = _first_completing_variant(
                lambda options, dry_run: _gripper_robot_demo(
                    instruction_scene,
                    script,
                    robot=robot,
                    fps=frame_rate,
                    seed=seed,
                    supersample=supersample,
                    env_options=options,
                    dry_run=dry_run,
                ),
                OBJECT_GRIPPER_DEMO_VARIANTS,
            )
        else:
            result = _gripper_robot_demo(
                instruction_scene,
                script,
                robot=robot,
                fps=frame_rate,
                seed=seed,
                supersample=supersample,
            )
    elif str(instruction_scene.table.get("mode", "touch")) == "stylus":
        result = _stylus_robot_demo(
            instruction_scene,
            script,
            robot=robot,
            fps=frame_rate,
            seed=seed,
            supersample=supersample,
        )
    else:
        result = _robot_demo(
            instruction_scene,
            script,
            robot=robot,
            fps=frame_rate,
            seed=seed,
            supersample=supersample,
        )
    if goal_image_only:
        result = DemoVideoResult(
            frames=np.ascontiguousarray(result.frames[-1:]),
            effective_duration=result.effective_duration,
            dilation=result.dilation,
            executed_touch_count=result.executed_touch_count,
            robot=result.robot,
            render_contract=result.render_contract,
            touched_part_ids=result.touched_part_ids,
            recorder_variant=result.recorder_variant,
            recorder_options=result.recorder_options,
            tv_remote_final_state=result.tv_remote_final_state,
            actual_execution_settings=result.actual_execution_settings,
        )
    if (
        result.frames.dtype != np.uint8
        or result.frames.ndim != 4
        or result.frames.shape[-1] != 3
    ):
        raise RuntimeError("demo renderer violated the uint8 THW3 contract")
    return result


def render_demo_video(
    instruction_scene: Scene,
    script: list[dict[str, Any]],
    demonstrator: str,
    *,
    fps: float = VIDEO_FPS,
    seed: int = 0,
    goal_image_only: bool = False,
    supersample: int = DEFAULT_SUPERSAMPLE,
) -> np.ndarray:
    return render_demo_result(
        instruction_scene,
        script,
        demonstrator,
        fps=fps,
        seed=seed,
        goal_image_only=goal_image_only,
        supersample=supersample,
    ).frames


__all__ = [
    "DEMO_MAX_EE_SPEED",
    "DemoVideoResult",
    "render_demo_result",
    "render_demo_video",
]

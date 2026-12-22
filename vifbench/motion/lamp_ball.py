"""Native pointer-ball transit adapter: identity XYZ configuration, no Panda IK."""
from __future__ import annotations

import time
import numpy as np
from vifbench.core.oracle import PhysicalActionIncompletableError
from .configuration import configuration_trajectory, collision_samples


class TransitTrackingError(PhysicalActionIncompletableError):
    """An executed action displaced the ball from the checked transit."""


class TransitPlanningError(PhysicalActionIncompletableError):
    """No checked free-space route exists, before any public action executes."""


def transit(env, destination, *, seconds=None):
    """Plan against a frozen native scene, then execute public seven-D OSC.

    Intentional lamp pushing remains in the native contact stage. No lamp,
    desk or room geometry is exempted from this free-space planner.
    """
    rig = env._require_reset()
    mj = rig._mj
    scratch = mj.MjData(rig.m)
    specification = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(rig.m, specification))
    mj.mj_getState(rig.m, rig.d, state, specification)
    mj.mj_setState(rig.m, scratch, state, specification)
    start = rig.ball()
    destination = np.asarray(destination, dtype=float)
    if seconds is not None:
        raise ValueError("native planned transit timing is solved; seconds is unsupported")
    if np.linalg.norm(destination-start) < 1e-9:
        return
    mj.mj_forward(rig.m, scratch)
    initial_gap = min(float(mj.mj_geomDistance(rig.m, scratch, rig.ball_g, g, .02, None)) for g in rig.guard_geoms)
    if initial_gap < .01:
        raise TransitPlanningError(f"native free-space transit starts inside its 1cm buffer: {initial_gap:.6f}m")
    begun = time.perf_counter()
    outward = np.r_[start[:2] - np.asarray([0., .10]), 0.]
    outward /= max(float(np.linalg.norm(outward)), 1e-9)
    middle = (start + destination) / 2
    side = np.cross(destination-start, [0., 0., 1.])
    if np.linalg.norm(side) < 1e-8:
        side = np.array([1., 0., 0.])
    side /= np.linalg.norm(side)
    routes = [[start, middle + [0., 0., .025] + side*.015, destination]]
    # Folded lamp links can block every route in their common plane.
    # Explore both sides at the same clearance before larger lifted routes.
    for amplitude in (.04, -.04, .06, -.06, .10, -.10):
        routes.append([start, middle + [0., 0., .025] + side*amplitude, destination])
    for lift in (.05, .10, .15):
        for offset in (0., .06, .12):
            via = middle + [0., 0., lift] + outward * offset + side*.015
            routes.append([start, via, destination])
    # A shade can obstruct every raised midpoint even with clear endpoints.
    # Try short lower arcs under it, with the same all-geometry clearance.
    for lower in (.025, .05):
        for offset in (.015, -.015):
            routes.append([start, middle - [0., 0., lower] + side*offset,
                           destination])
    checks = 0
    best = float("inf")
    for attempt, keys in enumerate(routes):
        keys = [key for index, key in enumerate(keys) if index == 0 or np.linalg.norm(np.asarray(key)-np.asarray(keys[index-1])) > 1e-9]
        if len(keys) < 2:
            return
        candidate = configuration_trajectory(keys, velocity=np.full(3, .45),
            acceleration=np.full(3, 1.5), metric_speed_limit=.42)
        clear = True
        for configuration in collision_samples(candidate):
            scratch.mocap_pos[rig.mc] = configuration
            mj.mj_forward(rig.m, scratch)
            for geom in rig.guard_geoms:
                gap = float(mj.mj_geomDistance(rig.m, scratch, rig.ball_g, geom, .02, None))
                checks += 1
                best = min(best, gap)
                if gap < .01:
                    clear = False
                    break
            if not clear:
                break
        if clear:
            break
    else:
        raise TransitPlanningError(f"native ball transit has no collision-free route after {len(routes)} candidates (minimum gap {best:.6f}m)")
    if not np.array_equal(start, rig.ball()):
        raise RuntimeError("native ball state changed during planning")
    env.motion_diagnostics.append(dict(planning_seconds=time.perf_counter()-begun,
        attempts=attempt+1, collision_checks=checks, duration=candidate.duration))
    previous = start
    # DART recording: the recorder may
    # add a bounded disturbance to an executed step. The planned transit is
    # time indexed and its action is recomputed from the actual ball, so the
    # oracle recovers; a recovery step is capped at the public 25 mm and the
    # ball catches up to the destination before the contact stage starts.
    dart = bool(getattr(env, "_dart_enabled", False))
    samples = list(candidate.samples())
    for index, (timestamp, configuration) in enumerate(samples):
        action = np.zeros(7, dtype=np.float32)
        action[:3] = configuration - rig.ball()
        if dart:
            norm = float(np.linalg.norm(action[:3]))
            if norm > .025:
                action[:3] *= .025 / norm
            env.dart_phase = "transport" if 2 <= index < len(samples) - 5 else "task_event"
        elif np.linalg.norm(action[:3]) > .025 + 1e-9:
            raise RuntimeError("planned native ball step exceeds public 25mm cap")
        env.step({"osc": action.tolist()})
        if np.linalg.norm(rig.ball() - previous) > .025 + 1e-9:
            raise RuntimeError("actual native ball step exceeds public 25mm cap")
        if not dart and np.linalg.norm(rig.ball() - configuration) > 1e-5:
            raise TransitTrackingError("native transit guard rejected or clamped the planned sample")
        if rig.measure() < -.001 - 1e-9:
            raise RuntimeError("actual native ball penetration exceeds 1mm")
        previous = rig.ball()
    if dart:
        env.dart_phase = "task_event"
        for _ in range(40):
            error = destination - rig.ball()
            if np.linalg.norm(error) <= 1e-5:
                break
            action = np.zeros(7, dtype=np.float32)
            action[:3] = error * min(1., .025 / max(float(np.linalg.norm(error)), 1e-12))
            env.step({"osc": action.tolist()})
            if rig.measure() < -.001 - 1e-9:
                raise RuntimeError("actual native ball penetration exceeds 1mm")
        if np.linalg.norm(destination - rig.ball()) > 1e-5:
            raise TransitTrackingError("DART transit did not recover to its destination")

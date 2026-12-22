from __future__ import annotations

from vifbench.envs.contact_mode import strict_contact
from typing import Any

from vifbench.core.test_case import Task
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory


def _mission(value: Task | dict[str, Any]) -> dict[str, Any]:
    return value.mission if isinstance(value, Task) else value


class TouchInOrderOracle:
    @strict_contact
    def run(self, env: SpecTabletopEnv, task: Task | dict[str, Any]) -> Trajectory:
        mission = _mission(task)
        if getattr(env, "_motion_setpoint", None) is not None:
            return self._run_planned(env, mission)
        positions = {
            str(part["id"]): part["pose"]["xy"]
            for part in env.state()["parts"]
        }
        if mission.get("mission_type") == "p04_timed_press":
            for part_id, hold in zip(mission["order"], mission["hold_durations"]):
                env.step({"goto": list(positions[str(part_id)])})
                env.step({"touch": True, "hold": float(hold)})
            return env.trajectory
        order = mission.get("order", sorted(str(value) for value in mission["selection"]))
        for part_id in order:
            env.step({"goto": list(positions[str(part_id)])})
            env.step({"touch": True})
        return env.trajectory

    def _run_planned(self, env: Any, mission: dict[str, Any]) -> Trajectory:
        """Joint-space transits, with IK lines only for the final press."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        from vifbench.core.oracle import OracleIncompletableError
        from vifbench.envs.robot import TABLE_TOP_Z
        from vifbench.envs.touch_toys import toy_tops
        from vifbench.motion import KeyPose, MotionSolver

        positions = {str(p["id"]): p["pose"]["xy"] for p in env.state()["parts"]}
        order = mission["order"] if "order" in mission else sorted(str(v) for v in mission["selection"])
        holds = mission.get("hold_durations", [0.0] * len(order))
        tops = toy_tops(env.scene)
        rotation = env._tool_target_matrix
        hold_solver = MotionSolver()
        previous_above = None
        previous_excluded = ()
        for part_id, hold in zip(order, holds):
            part_id = str(part_id)
            event_count_before = len(env.trajectory.events)
            xy = positions[part_id]
            model = env._backend.sim.model
            excluded = tuple(g for g, pid in env._backend.vif_part_geom_ids.items()
                             if pid == part_id and (model.geom_contype[g] or model.geom_conaffinity[g]))
            # Clear the tallest toy while travelling. The last 4 cm is the
            # only Cartesian line; the shoulder/elbow transit is a joint spline.
            above = np.array([*xy, env.hover_z], dtype=float)
            top = TABLE_TOP_Z + float(tops[part_id])
            qadr, travel = env._toy_slides[part_id]
            contact_diagnostics: dict[str, Any] = {}
            selected_plan = None
            press_solver = MotionSolver()

            def prepare_candidate(surface: Any, record: Any) -> None:
                nonlocal selected_plan
                candidate_above = np.array([*surface[:2], env.hover_z])
                candidate_press = np.asarray(surface).copy()
                candidate_press[2] -= .70 * float(travel)
                keys = []
                if previous_above is not None:
                    # Lift while departing toward the next toy. Passing this
                    # clearance pose without stopping exposes the last press
                    # during transit instead of hovering over its silhouette.
                    departure = previous_above.copy()
                    delta = candidate_above[:2] - departure[:2]
                    distance = float(np.linalg.norm(delta))
                    if distance > 1e-9:
                        departure[:2] += delta * min(.035 / distance, .35)
                    keys.append(KeyPose(departure, rotation=rotation,
                                        exclude_geoms=previous_excluded, contact=True))
                keys.extend([
                    KeyPose(candidate_above, rotation=rotation),
                    KeyPose(candidate_press, rotation=rotation, stop=True, approach="line",
                            exclude_geoms=excluded, contact=True),
                ])
                from vifbench.motion import MotionPlanningError
                failed_before = len(getattr(env, "_motion_failed_plans", []))
                try:
                    candidate_plan = press_solver.plan(env, keys)
                except Exception:
                    # The shared planner records dependency/programming errors
                    # too. Account for them, then preserve their original type.
                    record["shared_planning_seconds"] = sum(float(item.get("planning_seconds", 0.))
                        for item in env._motion_failed_plans[failed_before:])
                    raise
                record["shared_planning_seconds"] = float(candidate_plan.diagnostics.get("planning_seconds", 0.))
                try:
                    self._check_planned_contact(env, candidate_plan, surface, excluded)
                except MotionPlanningError as error:
                    failed = dict(candidate_plan.diagnostics)
                    failed["press_witness_error"] = str(error)
                    env._motion_failed_plans.append(failed)
                    raise
                selected_plan = candidate_plan

            surface = self._contact_pose(env, xy, top, rotation, excluded,
                diagnostics=contact_diagnostics, accept_candidate=prepare_candidate)
            above[:2] = surface[:2]
            press = np.asarray(surface).copy()
            press[2] -= .70 * float(travel)
            assert selected_plan is not None
            selected_plan.diagnostics["press_contact_geometry"] = contact_diagnostics
            env._motion_plans.append(selected_plan)
            press_solver.execute(env, selected_plan, record_samples=True)
            hold_diagnostics = {"phase": "press_loading_and_hold", "part_id": part_id}
            env._motion_hold_diagnostics.append(hold_diagnostics)

            def hold_tick() -> None:
                self._tracking_tick(env, press, rotation, hold_solver, hold_diagnostics)
            # Contact is judged by MuJoCo, never by the requested pose. A short
            # event hold loads the spring; no hover or waypoint settle is added.
            event_start = next((event for event in reversed(env.trajectory.events[event_count_before:])
                                if event.get("part_id") == part_id), None)

            def target_loaded() -> bool:
                contacted_target = any(event.get("kind") == "touch" and event.get("part_id") == part_id
                    for event in env.trajectory.events[event_count_before:])
                # A light spring can briefly separate from the finger after
                # loading. Require its achieved compression and its measured
                # target contact event, rather than contact on this exact tick.
                return bool(contacted_target
                    and float(env._backend.sim.data.qpos[qadr]) <= -.55 * float(travel))

            for _ in range(12):
                if target_loaded():
                    break
                hold_tick()
            if not target_loaded():
                raise OracleIncompletableError(f"planned press did not load target {part_id}")
            if event_start is None:
                event_start = next((event for event in reversed(env.trajectory.events[event_count_before:])
                                    if event.get("part_id") == part_id), None)
            if event_start is None:
                raise OracleIncompletableError(f"planned press made no contact with {part_id}")
            # Count achieved target contact, including the approach/loading
            # ticks already measured by public dynamics. A requested duration
            # is not evidence that the hand actually held the spring.
            for _ in range(2 * int(np.ceil(float(hold) / env.dt)) + 12):
                if float(event_start.get("hold", 0.)) + 1e-9 >= float(hold):
                    break
                hold_tick()
            if float(event_start.get("hold", 0.)) + 1e-9 < float(hold):
                raise OracleIncompletableError(f"planned press did not hold target {part_id} for {hold} s")
            previous_above, previous_excluded = above, excluded
        if previous_above is not None:
            # Park beyond the far edge of the toy region. The reset marker
            # is close to the base and can put a return spline near a joint
            # singularity; these rest candidates keep a larger radial reach.
            from vifbench.motion import MotionPlanningError
            retreat_solver = MotionSolver()
            for attempt in range(3):
                rest = np.array([-.12 + .04 * attempt, -.22, env.hover_z])
                keys = [
                    KeyPose(previous_above, rotation=rotation,
                            exclude_geoms=previous_excluded, contact=True),
                    KeyPose(rest, rotation=rotation, stop=True),
                ]
                try:
                    final_plan = retreat_solver.plan(env, keys)
                    break
                except MotionPlanningError:
                    if attempt == 2:
                        raise
            env._motion_plans.append(final_plan)
            retreat_solver.execute(env, final_plan, record_samples=True)
            diagnostics = {"phase": "final_retreat_completion", "target": rest.tolist()}
            env._motion_hold_diagnostics.append(diagnostics)
            stops = final_plan.diagnostics.get("stop_measurements", [])
            speed = float(stops[-1]["tool_speed_m_s"]) if stops else float("inf")
            robot = env._backend.robots[0]
            velocity_ids = np.asarray(robot._ref_joint_vel_indexes, dtype=int)
            for _ in range(20):
                error = float(np.linalg.norm(env._eef_pos() - rest))
                joint_speed = float(np.max(np.abs(np.asarray(env._backend.sim.data.qvel)[velocity_ids])))
                rotation_error = float(Rotation.from_matrix(rotation @ env._eef_matrix().T).magnitude())
                if error <= .003 and speed <= .03 and joint_speed <= .1 and rotation_error <= .01:
                    break
                metrics = self._tracking_tick(env, rest, rotation, hold_solver, diagnostics)
                speed = float(metrics["tool_step_m"]) / float(env.dt)
            # Six recorded final frames (0.3 s) let a viewer read the exposed
            # toys; validate the actual endpoint after these public actions.
            for _ in range(6):
                metrics = self._tracking_tick(env, rest, rotation, hold_solver, diagnostics)
                speed = float(metrics["tool_step_m"]) / float(env.dt)
            diagnostics.update(final_position_error_m=float(np.linalg.norm(env._eef_pos() - rest)),
                               final_tool_speed_m_s=speed,
                               final_orientation_error_rad=float(Rotation.from_matrix(rotation @ env._eef_matrix().T).magnitude()),
                               final_joint_speed_rad_s=float(np.max(np.abs(np.asarray(env._backend.sim.data.qvel)[velocity_ids]))))
            if (diagnostics["final_position_error_m"] > .003 or speed > .03
                    or diagnostics["final_joint_speed_rad_s"] > .1
                    or diagnostics["final_orientation_error_rad"] > .01):
                raise OracleIncompletableError(f"planned final retreat did not finish: {diagnostics}")
        return env.trajectory

    @staticmethod
    def _tracking_tick(env: Any, position: Any, rotation: Any, solver: Any,
                       diagnostics: dict[str, Any]) -> Any:
        before = env._eef_pos()
        had_lazy = hasattr(env, "lazy_policy_frames")
        previous_lazy = getattr(env, "lazy_policy_frames", False)
        env.lazy_policy_frames = True
        try:
            action = env._motion_setpoint.oracle_action(position, rotation)
            env.step({"osc": action.tolist()})
            return solver.validate_tick(env, before, diagnostics)
        finally:
            if had_lazy:
                env.lazy_policy_frames = previous_lazy
            else:
                del env.lazy_policy_frames

    @staticmethod
    def _check_planned_contact(env: Any, plan: Any, surface: Any, geoms: Any) -> None:
        """Recheck actual planned joints at the last positive approach sample."""
        import numpy as np
        from vifbench.envs.planned_setpoint import _geometry_separation
        from vifbench.motion import IKSolver, MotionPlanningError
        ik = IKSolver(env)
        for sample in reversed(plan.samples):
            if (np.linalg.norm(np.asarray(sample.position)[:2] - surface[:2]) > .003
                    or not surface[2] - .003 <= sample.position[2] <= surface[2] + .02):
                continue
            ik.forward(sample.q)
            pairs = [_geometry_separation(ik.model, ik.data, a, b, .1)
                     for a in env._backend.vif_fingertip_geom_ids for b in geoms]
            distance = min(item[0] for item in pairs)
            if not 0. < distance <= .015:
                continue
            near = [normal for gap, normal in pairs if gap <= distance + .00075]
            alignment = min(-float(normal[2]) if normal is not None else -1. for normal in near)
            witness = {"positive_gap_m": distance, "minimum_downward_normal_alignment": alignment,
                       "planned_tool_position": np.asarray(sample.position).tolist()}
            if alignment < .95:
                raise MotionPlanningError(f"planned approach loses its vertical contact: {witness}")
            plan.diagnostics["planned_press_witness"] = witness
            return
        raise MotionPlanningError("planned approach has no positive-gap contact witness")

    @staticmethod
    def _contact_pose(env: Any, xy: Any, top: float, rotation: Any, geoms: Any, *,
                      diagnostics: Any = None, accept_candidate: Any = None) -> Any:
        """Choose a reachable top contact from the native collision geometry.

        A part's drawing origin can lie beside its highest collision surface.
        Align an actual fingertip with each native ellipsoid's +Z support, then
        verify the first contact has a mostly vertical normal in scratch IK.
        Live contact and spring compression still decide whether a press works.
        """
        import time
        import mujoco
        import numpy as np
        from vifbench.envs.planned_setpoint import _geometry_separation
        from vifbench.envs.robot import TABLE_TOP_Z
        from vifbench.motion import IKSolver, IKError, MotionPlanningError

        begin = time.perf_counter()
        diagnostics = {} if diagnostics is None else diagnostics
        callback_seconds = 0.
        try:
            ik = IKSolver(env)
            initial = ik.current_q()
            ik.forward(initial)
            model, data = ik.model, ik.data
            fingers = sorted(int(g) for g in env._backend.vif_fingertip_geom_ids)
            targets = sorted(int(g) for g in geoms)
            part_ids = {env._backend.vif_part_geom_ids[g] for g in targets}
            if len(part_ids) != 1:
                raise ValueError("press geometry must belong to exactly one spring target")
            part_id = next(iter(part_ids))
            qadr, _ = env._toy_slides[part_id]
            joint = int(np.flatnonzero(model.jnt_qposadr == qadr)[0])
            axis = np.asarray(data.xaxis[joint]).copy()
            if not np.allclose(axis, [0., 0., 1.], atol=1e-8, rtol=0.):
                raise ValueError(f"touch spring must translate along world +Z, got {axis}")
            spring_displacement = float(data.qpos[qadr] - model.qpos0[qadr])
            diagnostics.update(part_id=part_id, spring_displacement_m=spring_displacement,
                               spring_axis_world=axis.tolist())
            supports = []
            for geom in targets:
                if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                    continue
                orientation = np.asarray(data.geom_xmat[geom]).reshape(3, 3)
                covariance = orientation @ np.diag(np.asarray(model.geom_size[geom]) ** 2) @ orientation.T
                support = np.asarray(data.geom_xpos[geom]) + covariance[:, 2] / np.sqrt(covariance[2, 2])
                supports.append((float(support[2]), geom, support))
            tool_position = np.asarray(data.site_xpos[ik.site_id])
            current_rotation = np.asarray(data.site_xmat[ik.site_id]).reshape(3, 3)
            offsets = {geom: (np.asarray(rotation) @ current_rotation.T
                             @ (np.asarray(data.geom_xpos[geom]) - tool_position))[:2]
                       for geom in fingers}
            candidates = []
            for height, geom, support in sorted(supports, key=lambda item: (-item[0], item[1])):
                for finger in fingers:
                    candidate = support[:2] - offsets[finger]
                    if not any(np.linalg.norm(candidate - prior[0]) < 1e-6 for prior in candidates):
                        candidates.append((candidate.copy(), geom, finger, height))
            # Unknown future collision primitives still get a checked origin
            # candidate, rather than an unverified pose or a species-specific rule.
            if not candidates:
                candidates.append((np.asarray(xy, float), None, None, float(top)))
            diagnostics.update(candidates_checked=[], positive_gap_m=.0002, ik_solves=0)

            def solve(point: Any, seed: Any) -> Any:
                diagnostics["ik_solves"] += 1
                return ik.solve(point, rotation, seed=seed, collision=False,
                                position_tolerance=.00015, rotation_tolerance=.003).q
            for candidate, support_geom, finger, height in candidates:
                seed = initial.copy()
                record = {"xy": candidate.tolist(), "support_geom": support_geom, "finger_geom": finger}
                diagnostics["candidates_checked"].append(record)
                try:
                    # Scan down for the first detected crossing; a low point can be
                    # below a short toy and have positive distance again.
                    high = max(float(top + .04), height + .04)
                    lower = float(TABLE_TOP_Z + .003)
                    previous = high
                    bracket = None
                    for z in np.linspace(high, lower, max(2, int(np.ceil((high - lower) / .002)) + 1)):
                        seed = solve(np.array([*candidate, z]), seed)
                        ik.forward(seed)
                        distance = min(_geometry_separation(model, data, a, b, .2)[0]
                                       for a in fingers for b in targets)
                        if distance <= .0002:
                            if z == high:
                                raise IKError("top support search starts inside a collision surface")
                            bracket = [float(z), float(previous)]
                            break
                        previous = float(z)
                    if bracket is None:
                        raise IKError("top support search found no collision surface above the table")
                    low, high = bracket
                    for _ in range(11):
                        middle = (low + high) / 2.
                        seed = solve(np.array([*candidate, middle]), seed)
                        ik.forward(seed)
                        distance = min(_geometry_separation(model, data, a, b, .2)[0]
                                       for a in fingers for b in targets)
                        if distance > .0002:
                            high = middle
                        else:
                            low = middle
                    point = np.array([*candidate, high])
                    seed = solve(point, seed)
                    ik.forward(seed)
                    pairs = [(_geometry_separation(model, data, a, b, .2), a, b)
                             for a in fingers for b in targets]
                    nearest = min(item[0][0] for item in pairs)
                    near = [(distance, normal, a, b) for ((distance, normal), a, b) in pairs
                            if distance <= nearest + .00075]
                    alignment = min(-float(normal[2]) if normal is not None else -1.
                                    for distance, normal, a, b in near)
                    record.update(positive_distance_m=nearest, minimum_downward_normal_alignment=alignment,
                                  point=point.tolist(), near_pairs=[[a, b] for _, _, a, b in near])
                    if 0. < nearest <= .00075 and alignment >= .95:
                        if accept_candidate is not None:
                            try:
                                accept_candidate(point - axis * spring_displacement, record)
                            finally:
                                callback_seconds += float(record.get("shared_planning_seconds", 0.))
                        diagnostics["chosen"] = record
                        record["rest_surface_point"] = (point - axis * spring_displacement).tolist()
                        return point - axis * spring_displacement
                    record["error"] = "first-contact normal is not vertical enough"
                except (IKError, MotionPlanningError) as error:
                    record["error"] = str(error)
            raise IKError(f"no reachable vertical top contact: {diagnostics}")
        except IKError as error:
            diagnostics["error"] = str(error)
            if not hasattr(env, "_motion_failed_plans"):
                env._motion_failed_plans = []
            env._motion_failed_plans.append({"press_contact_geometry": diagnostics, "planning_seconds": 0.})
            raise MotionPlanningError(str(error), diagnostics=diagnostics) from error
        finally:
            elapsed = time.perf_counter() - begin - callback_seconds
            diagnostics["geometry_planning_seconds"] = elapsed
            env._motion_contact_planning_seconds = getattr(env, "_motion_contact_planning_seconds", 0.) + elapsed


def oracle_rollout(env: SpecTabletopEnv, task: Task | dict[str, Any]) -> Trajectory:
    return TouchInOrderOracle().run(env, task)

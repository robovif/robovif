"""Solver-planned bridge and castle assembly with physical finger grasps."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

from vifbench.core.oracle import OracleIncompletableError
from vifbench.core.test_case import Task
from vifbench.envs.robot import TABLE_TOP_Z
from vifbench.motion import KeyPose, MotionSolver, MotionPlanningError, IKError

from . import design as d
from .environment import PARK, down, CONSTRUCTION_OPEN as OPEN
from .oracle import BlockBuildOracle


class GraspPlanningError(OracleIncompletableError):
    """No candidate was accepted for closing the gripper."""


class ConstructionMotionSolver(MotionSolver):
    """Tighten angular timing so the public rotational guard need not clip."""

    @staticmethod
    def _timing_grid(ss: np.ndarray) -> np.ndarray:
        # Restore the reviewed an earlier revision build-grid policy locally. Other
        # families keep their qualified shared-solver source and timing.
        intervals = [np.linspace(a, b, 15) for a, b in zip(ss[:-1], ss[1:])]
        if np.any(np.diff(ss) <= 1e-10):
            raise MotionPlanningError("joint spline timing knots are numerically ill-conditioned")
        proposals = np.concatenate([np.linspace(0., 1., max(101, 20 * len(ss))), *intervals])
        tolerance = min(1e-5, float(np.min(np.diff(ss))) / 100.)
        extra = []
        for value in np.sort(proposals):
            if np.min(np.abs(ss-value)) > tolerance and (not extra or value-extra[-1] > tolerance):
                extra.append(value)
        return np.sort(np.r_[ss, extra])

    def __init__(self, *, near_event_speed=None, **kwargs):
        super().__init__(**kwargs)
        self.near_event_speed = near_event_speed
        self._approach_goal = None

    def plan(self, env, key_poses, **kwargs):
        self._approach_goal = key_poses[-1].position if key_poses[-1].approach == "line" else None
        return super().plan(env, key_poses, **kwargs)

    def approach_speed_limit(self, position):
        if self.near_event_speed is None or self._approach_goal is None:
            return self.approach_speed
        distance = float(np.linalg.norm(position-self._approach_goal))
        return min(self.approach_speed, self.near_event_speed+3.*max(0., distance-.012))

    def _approach_velocity_constraint(self, ik, path, ss, locked, **kwargs):
        import toppra.constraint as constraint
        linear = super()._approach_velocity_constraint(ik, path, ss, locked, **kwargs)
        class ToolVelocityConstraint(constraint.LinearConstraint):
            def __init__(self):
                super().__init__()
                self.dof = 7
            def compute_constraint_params(self, candidate_path, gridpoints):
                values = list(linear.compute_constraint_params(candidate_path, gridpoints))
                bounds = values[-1].copy()
                for row, parameter in enumerate(gridpoints):
                    q, dq = candidate_path(parameter), candidate_path(parameter, 1)
                    angular = float(np.linalg.norm(ik.tool_jacobian(q)[3:] @ dq))
                    if angular > 1e-10:
                        bounds[row, 1] = min(bounds[row, 1], (1.0 / angular)**2)
                values[-1] = bounds
                return tuple(values)
        return ToolVelocityConstraint()


class ConstructionOracle(BlockBuildOracle):
    def __init__(self):
        self.solver = ConstructionMotionSolver(transit_speed=.60, approach_speed=.12, near_event_speed=.045,
            velocity_scale=.80, acceleration_scale=.55, time_stretch=1.,
            transit_speed_ceiling=.65, projection_refinements=12)
        self.precise_solver = ConstructionMotionSolver(transit_speed=.40, approach_speed=.08,
            parameter_speed_limit=5., time_stretch=1., projection_refinements=12)

    @staticmethod
    def _geoms(env, *pids, table=False):
        bodies = {env.objects[p] for p in pids}
        return tuple(g for g in range(env.model.ngeom)
            if (env.model.geom_contype[g] or env.model.geom_conaffinity[g])
            and (env.model.geom_bodyid[g] in bodies or
                 (table and (env.model.geom(g).name or "").startswith("table"))))

    def _execute(self, env, keys, *, escape=False, abort_if=None, precise=False):
        solver = self.precise_solver if precise else self.solver
        if escape:
            plan = solver.plan_with_initial_escape(env, keys,
                exclude_geoms=keys[0].exclude_geoms)
        else:
            plan = solver.plan(env, keys)
        return self._run_plan(env, plan, abort_if=abort_if, solver=solver)

    def _run_plan(self, env, plan, *, abort_if=None, solver=None):
        solver = self.solver if solver is None else solver
        env.phase = "placement correction" if solver is self.precise_solver else "transit"
        plan.diagnostics["phase"] = env.phase
        plan.diagnostics["requested_keys"] = [dict(position=k.position.tolist(),
            rotation=None if k.rotation is None else np.asarray(k.rotation).tolist(),
            stop=k.stop, approach=k.approach, aux=k.aux,
            exclude_geoms=list(k.exclude_geoms), contact=k.contact) for k in plan.key_poses]
        env.motion_plans.append(plan.diagnostics)
        plan.diagnostics["control_step_start"] = env.step_count
        def event_guard():
            pending = getattr(env, "pending_release", None)
            if pending is not None and env.eef_pos[2] >= pending["eef"][2]+.04:
                if pending["id"] in env._frame()["held"]:
                    raise OracleIncompletableError(f"{pending['id']}: remained held after clearance retreat")
                env.pending_release = None
            return bool(abort_if()) if abort_if is not None else False
        try:
            solver.execute(env, plan, abort_if=event_guard)
        finally:
            plan.diagnostics["control_step_end"] = env.step_count
        return plan

    def _event(self, env, grip, count, phase):
        # These controls actuate the fingers at an actual task event.
        # They are not waypoint convergence or arbitrary settling waits.
        env.phase = phase
        pos, rot = env.pos.copy(), env.rot.copy()
        diagnostics = {"executed_steps": 0, "maximum_tool_step_m": 0.,
            "maximum_arm_scene_penetration_m": 0., "maximum_arm_self_penetration_m": 0.,
            "maximum_joint_tracking_error_rad": 0., "maximum_actual_joint_velocity_rad_s": 0.,
            "maximum_actual_joint_acceleration_rad_s2": 0., "actual_joint_velocity_limit_ratio": 0.,
            "actual_joint_acceleration_limit_ratio": 0.}
        start = env.step_count
        for _ in range(count):
            before = env.eef_pos.copy()
            failures = env._motion_setpoint.posture_failures
            self._control(env, pos, rot, grip)
            self.solver.validate_tick(env, before, diagnostics)
            if env._motion_setpoint.posture_failures != failures:
                raise OracleIncompletableError(f"{phase}: public inverse failed")
        env.motion_events.append(dict(phase=phase, start=start, end=env.step_count,
            grip=grip, tool_speed=self._speed(env)[0], joint_speed=self._speed(env)[1]))

    def _release(self, env):
        # Start from the measured finger opening, rather than commanding a
        # step from the fully closed force target to the open target. Small
        # outward increments avoid kicking a light battlement off its support.
        opening = float(np.max(np.abs(env.data.qpos[env.finger_q])))
        start = 1. - 2.*min(opening, .024)/.0305
        for fraction in np.linspace(1./4., 1., 4):
            self._event(env, start + fraction*(OPEN-start), 1, "release")

    def _pick(self, env, pid):
        spec = env.specs[pid]
        base = env.data.xpos[env.objects[pid]].copy()
        yaw = Rotation.from_matrix(env.data.xmat[env.objects[pid]].reshape(3, 3)).as_euler("xyz")[2]
        cap = pid in d.COLORS and env.scene.table["mission_type"] == "castle"
        offsets = ((-.012, .012) if cap else
                   (0., .024, -.024, .040, -.040) if spec["size"][0] > .1 else (0.,))
        heights = ((.012, .014, .016) if spec["size"][0] > .1 else
                   (.026, .025, .024) if cap else (.018, .022, .025))
        axes = (np.pi/2, -np.pi/2) if cap or spec["size"][0] > .1 else (np.pi/2, 0., -np.pi/2, np.pi)
        # Prefer a nearby wrist attitude. Equivalent cube faces do not need a
        # large turn between successive pickups, which can reach the public
        # rotational windup guard even when the kinematic path is clear.
        axes = sorted(axes, key=lambda axis: Rotation.from_matrix(
            down(yaw + axis) @ env.eef_rot.T).magnitude())
        failures = []
        rejected_stop = False
        scene_ik = self.solver._ik(env, self.solver.collision_margin)
        from vifbench.motion.payload import planning_payloads
        scene_ik.set_payloads(planning_payloads(env))
        # Tilting around the closing direction keeps pad normals parallel to
        # the piece faces while allowing another wrist/elbow configuration.
        for tilt in (0., 3., -3., 6., -6., 9., -9.):
            for axis in axes:
                for offset, height in ((o, h) for o in offsets for h in heights):
                    if rejected_stop:
                        base = env.data.xpos[env.objects[pid]].copy()
                        yaw = Rotation.from_matrix(env.data.xmat[env.objects[pid]].reshape(3,3)).as_euler('xyz')[2]
                    # Fingers may still be opening from the release ramp.
                    # A finger translates by its remaining joint travel, so
                    # reserve that distance plus0.1mm numerical headroom in
                    # prediction; the actual stopped check remains12mm.
                    opening_growth=max(0., .024-float(np.min(np.abs(env.data.qpos[env.finger_q]))))
                    planning_margin=self.solver.collision_margin+.002+opening_growth+.0001
                    src = base + [offset, 0, height]
                    nominal = down(yaw + axis)
                    rot = Rotation.from_rotvec(nominal[:, 0]*np.deg2rad(tilt)).as_matrix() @ nominal
                    allowed = self._geoms(env, pid, table=True)
                    try:
                        public = env._motion_setpoint.ik.solve(src, rot, seed=env._motion_setpoint.posture_q,
                            collision=False, self_collision=True, converged_posture=True)
                    except IKError as exc:
                        failures.append(str(exc))
                        continue
                    # Reserve 2 mm for the physical grasp's tracking and load
                    # shift before planning departure from the contact stop.
                    if not scene_ik.clearance(public.q, allowed, contact=True,
                            margin=planning_margin)[0]:
                        failures.append("canonical grasp endpoint lacks scene clearance")
                        continue
                    keys = [KeyPose(src + [0, 0, .045], rotation=rot, aux=OPEN,
                                    exclude_geoms=allowed),
                            KeyPose(src, rotation=rot, stop=True, approach="line", aux=OPEN,
                                    exclude_geoms=allowed, contact=True)]
                    if not rejected_stop and getattr(env, "previous_piece", None) is not None:
                        origin, attitude = scene_ik.forward(env._motion_setpoint.posture_q)
                        keys.insert(0, KeyPose(origin + [0, 0, .045], rotation=attitude,
                            aux=OPEN, exclude_geoms=self._geoms(env, env.previous_piece, table=True)))
                    proposals = [keys]
                    if len(keys) == 3:
                        # The higher original clearance can avoid a public
                        # inverse branch that the short route cannot project.
                        # A vertical departure can also avoid curving toward
                        # a nearby tower. Neither changes collision policy.
                        proposals.extend([
                            [replace(keys[0], position=origin+[0, 0, .065]),
                             replace(keys[1], position=src+[0, 0, .070]), keys[2]],
                            [replace(keys[0], approach="line"), *keys[1:]],
                        ])
                    for proposal in proposals:
                        try:
                            plan = self.solver.plan(env, proposal)
                            # Each route must meet the same complete endpoint
                            # reserve before it can displace another proposal.
                            final_public = np.asarray(plan.diagnostics["_last_public_target_q"])
                            if not all(scene_ik.clearance(q, allowed, contact=True,
                                    margin=planning_margin)[0]
                                    for q in (plan.samples[-1].q, final_public)):
                                failures.append("resolved grasp endpoint lacks scene clearance reserve")
                                continue
                            break
                        except MotionPlanningError as exc:
                            failures.append(str(exc))
                    else:
                        continue
                    self._run_plan(env, plan)
                    # Adaptive execution may replace the original plan after
                    # a recorder intervention. Recheck the final public stop
                    # before closing the fingers, including that path.
                    if not scene_ik.clearance(env._motion_setpoint.posture_q,
                            allowed, contact=True,
                            margin=self.solver.collision_margin + .002)[0]:
                        failures.append("actual open-gripper stop lacks scene clearance reserve")
                        if np.linalg.norm(env.eef_pos-src) > .003:raise OracleIncompletableError(f'{pid}: rejected grasp stop did not reach source')
                        previous=getattr(env,'previous_piece',None)
                        if previous is not None and previous in env._frame()['held']:raise OracleIncompletableError(f'{previous}: still held before open retry')
                        origin, attitude = scene_ik.forward(env._motion_setpoint.posture_q)
                        self._execute(env,[KeyPose(origin+[0,0,.040],rotation=attitude,stop=True,approach='line',aux=OPEN,exclude_geoms=allowed,contact=True)],escape=True)
                        rejected_stop = True
                        continue
                    previous = getattr(env, "previous_piece", None)
                    if previous is not None and previous in env._frame()["held"]:
                        raise OracleIncompletableError(f"{previous}: remained held after clearance retreat")
                    if np.linalg.norm(env.eef_pos - src) > .003:
                        raise OracleIncompletableError(f"{pid}: grasp stop did not reach the source")
                    before = self._point(env, pid)
                    self._event(env, 1., 4, "grasp")
                    for _ in range(10):
                        if len(env._contact_sides(pid)) == 2:
                            break
                        self._event(env, 1., 1, "grasp")
                    if len(env._contact_sides(pid)) != 2:
                        raise OracleIncompletableError(f"{pid}: grasp lacks bilateral contact")
                    env.grasp_receipts.append(dict(id=pid, bilateral_contact=True,
                        grasp_stop_scene_margin_m=self.solver.collision_margin + .002,
                        grasp_planning_scene_margin_m=planning_margin,opening_growth_reserved_m=opening_growth,
                        nominal_width_m=spec["size"][1], source_tilt_deg=tilt,
                        source_axis_rad=axis, source_offset_m=offset, source_height_m=height))
                    return before
        raise GraspPlanningError(f"{pid}: no clearance-checked solver grasp: {failures}")

    @staticmethod
    def _top(env, pid):
        body = env.objects[pid]
        rz = env.data.xmat[body].reshape(3, 3)[2]
        return max(float(env.data.xpos[body][2] + rz @ np.asarray(g["xyz"])
            + np.abs(rz) @ (np.asarray(g["size"]) / 2))
            for g in env.specs[pid]["geoms"] if not g.get("visual"))

    def _support_height(self, env, row, pid=None):
        heights = []
        frame = env._frame() if pid is not None else None
        for name in row["supports"]:
            if name == "table":
                heights.append(TABLE_TOP_Z)
                continue
            actual = env.actual_build_ids[name]
            heights.append(self._top(env, actual))
            if pid is not None:
                from .evaluator import _support_patch
                if not _support_patch(frame["poses"][pid], frame["poses"][actual],
                        env.specs[pid]["size"], env.specs[actual]["size"], 0.):
                    raise OracleIncompletableError(f"{pid}: required support {actual} moved out of the footprint")
        if max(heights) - min(heights) > .001:
            raise OracleIncompletableError("required support surfaces differ by more than 1 mm")
        return max(heights)

    @staticmethod
    def _retention(env, pid, relative):
        import mujoco
        rot = env.eef_rot
        current = rot.T @ (env.data.xpos[env.objects[pid]] - env.eef_pos)
        angle = Rotation.from_matrix(relative[1].T @ rot.T @
            env.data.xmat[env.objects[pid]].reshape(3, 3)).magnitude()
        displacement = np.linalg.norm(current - relative[0])
        env.max_grasp_shift = max(getattr(env, "max_grasp_shift", 0.), float(displacement))
        target = [g for g in range(env.model.ngeom) if env.model.geom_bodyid[g] == env.objects[pid]
                  and (env.model.geom_contype[g] or env.model.geom_conaffinity[g])]
        gaps = []
        for side in (1, 2):
            fingers = [g for g in env._backend.vif_fingertip_geom_ids
                       if (env.model.geom(g).name or "").startswith(f"gripper0_right_finger{side}_")]
            gaps.append(min(mujoco.mj_geomDistance(env.model, env.data, a, b, .01, None)
                            for a in fingers for b in target))
        # Unloading one pad briefly under acceleration is not by itself a
        # dropped object. Both physical surfaces must remain at contact range,
        # with real load and a bounded measured transform at every carry tick.
        if len(env._contact_sides(pid)) != 2 or max(gaps) > .0003 or displacement > .005 or angle > .05:
            raise OracleIncompletableError(
                f"{pid}: grasp retention failed: gaps={gaps}, shift={displacement}, angle={angle}")

    @staticmethod
    def _speed(env):
        import mujoco
        jp, jr = np.zeros((3, env.model.nv)), np.zeros((3, env.model.nv))
        mujoco.mj_jacSite(env.model, env.data, jp, jr, env.site)
        return (float(np.linalg.norm(jp @ env.data.qvel)),
                float(np.max(np.abs(env.data.qvel[env.arm_v]))))

    @staticmethod
    def _carry_routes(pid):
        turns = range(4) if pid.startswith("cube") else (0, 2)
        rotations = [Rotation.from_euler("z", turn * np.pi / 2).as_matrix() for turn in turns]
        for departure in ((0., 0., .055), (0., -.025, .075),
                          (.025, 0., .075), (-.025, 0., .075)):
            for rotation in rotations:
                yield rotation, departure, .16
        # These extra scratch plans spend no controls until accepted. Lower
        # and higher arrival keys can avoid a wrist branch near the base.
        for height in (.14, .19, .22):
            for rotation in rotations:
                yield rotation, (0., 0., .055), height
        for rotation in rotations:
            yield rotation, (0., .025, .075), .16
        if pid.startswith("cube"):
            from .evaluator import CUBE_ROTATIONS
            for rotation in CUBE_ROTATIONS:
                if any(np.allclose(rotation, old, rtol=0, atol=1e-12) for old in rotations):
                    continue
                # Every proper cube symmetry preserves its occupied shape.
                # Payload collision checks and measured retention still apply.
                yield rotation, (0., 0., .055), .16

    def _correct_placement(self, env, target, allowed, retention_guard, *, attitude_guard):
        rotations = [env.rot.copy(), env.eef_rot.copy()]
        for axis in np.eye(3):
            for angle in (.002, -.002):
                rotations.append(Rotation.from_rotvec(axis * angle).as_matrix() @ env.rot)
        # Broader verified correction attitudes avoid nearby unselected
        # geometry while keeping all goal and collision bounds unchanged.
        for axis in (np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.])):
            for angle in (.004, -.004, .008, -.008, .016, -.016):
                rotations.append(Rotation.from_rotvec(axis * angle).as_matrix() @ env.rot)
        # Keep the entire reviewed fallback prefix before the new attitudes.
        for axis in (np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.])):
            for angle in (.024, -.024, .032, -.032):
                rotations.append(Rotation.from_rotvec(axis * angle).as_matrix() @ env.rot)
        failures = []
        seen = []
        for rotation in rotations:
            if any(np.allclose(rotation, old, rtol=0, atol=1e-10) for old in seen):
                continue
            seen.append(rotation)
            if not attitude_guard(rotation):
                failures.append("predicted placement attitude exceeds construction 8-degree bound")
                continue
            try:
                plan = self.precise_solver.plan(env, [KeyPose(target, rotation=rotation,
                    stop=True, approach="line", aux=1, exclude_geoms=allowed)])
            except MotionPlanningError as error:
                failures.append(str(error))
                continue
            plan.diagnostics["placement_attitude_candidate"] = len(seen) - 1
            plan.diagnostics["prior_placement_planning_rejections"] = failures
            # Only a planning refusal tries another attitude. Execution errors
            # propagate with their original physical observations unchanged.
            return self._run_plan(env, plan, abort_if=retention_guard, solver=self.precise_solver)
        raise MotionPlanningError(f"no verified placement correction attitude: {failures}")

    def _place_piece(self, env, row, pid):
        self._pick(env, pid)
        # Derive the carry attitude and offset from actual physical contact.
        objrot = env.data.xmat[env.objects[pid]].reshape(3, 3)
        if pid.startswith("cube"):
            from .evaluator import _cube_nearest_rotation
            desired = _cube_nearest_rotation(objrot)
        else:
            from .evaluator import _flat_nearest_rotation
            desired = _flat_nearest_rotation(objrot) if env.specs[pid]["size"][0] > .1 else np.eye(3)
        correction = desired @ objrot.T
        rot = correction @ env.eef_rot
        offset = correction @ (self._point(env, pid) - env.eef_pos)
        target = np.array(row["xyz"]) + [0, 0, TABLE_TOP_Z]
        target[2] = self._support_height(env, row)
        if pid.startswith("cube") or env.specs[pid]["size"][0] > .1:
            target[2] += env.specs[pid]["size"][2] / 2
        dest = target - offset
        support = tuple(env.actual_build_ids[p] for p in row["supports"] if p != "table")
        nearby_decks = ()
        if env.scene.table["mission_type"] == "bridge" and pid in d.COLORS:
            nearby_decks = tuple(actual for name, actual in env.actual_build_ids.items()
                if name in d.COLORS and abs(abs(env.build_rows[name]["xyz"][0]-row["xyz"][0])-d.BRIDGE_PITCH)<1e-6)
        # Adjacent bridge decks intentionally finish with a 4 mm joint. Only
        # their ordinary planning buffer is removed; real contact and the
        # static/runtime 1 mm penetration checks remain in force.
        allowed = self._geoms(env, pid, *support, *nearby_decks, table=True)
        # Final millimetres are vertical line IK. A small positive release gap
        # avoids driving a grasped piece into its support before opening.
        release = dest + [0, 0, .002]
        z = max(TABLE_TOP_Z + .16, release[2] + .065)
        relative = (env.eef_rot.T @ (env.data.xpos[env.objects[pid]] - env.eef_pos),
                    env.eef_rot.T @ env.data.xmat[env.objects[pid]].reshape(3, 3))
        def retention_guard():
            self._retention(env, pid, relative)
            return False
        failures = []
        attempted_routes = set()
        heading = dest - env.eef_pos
        heading[2] = 0.
        heading *= min(1., .025/max(float(np.linalg.norm(heading)), 1e-9))
        # Try a low, diagonal departure first. The unchanged payload and arm
        # collision checks reject it wherever the stack needs more clearance.
        brisk_routes = [(rz, tuple(heading + [0, 0, .040]), .12)
                        for rz in (np.eye(3),)]
        routes = ((rz, departure, height, maximum)
                  for rz, departure, height in (*brisk_routes, *self._carry_routes(pid))
                  for maximum in (.035, .015, .020))
        for rz, departure, clearance_height, escape_maximum in routes:
            candidate_rot = rz @ rot
            release = target - rz @ offset + [0, 0, .002]
            z = max(TABLE_TOP_Z + clearance_height, release[2] + .045)
            identity = (tuple(np.round(rz.ravel(), 12)), departure, z, escape_maximum)
            if identity in attempted_routes:
                continue
            attempted_routes.add(identity)
            keys = [
                KeyPose(env.eef_pos + departure, rotation=env.eef_rot, aux=1,
                    exclude_geoms=self._geoms(env, pid, table=True)),
                KeyPose([*release[:2], z], rotation=candidate_rot, aux=1),
                KeyPose(release, rotation=candidate_rot, stop=True, approach="line", aux=1,
                    exclude_geoms=allowed),
            ]
            try:
                plan = self.solver.plan_with_initial_escape(env, keys,
                    exclude_geoms=keys[0].exclude_geoms, maximum_distance=escape_maximum)
            except MotionPlanningError as exc:
                failures.append(str(exc))
                continue
            plan.diagnostics["carry_route"] = dict(rotation=rz.tolist(),
                departure=list(departure), clearance_height_m=clearance_height,
                maximum_escape_candidate_distance_m=escape_maximum)
            plan.diagnostics["prior_carry_planning_rejections"] = list(failures)
            break
        else:
            raise MotionPlanningError(f"{pid}: no safe carry/place attitude: {failures}")
        self._run_plan(env, plan, abort_if=retention_guard)
        # Anchor to the chosen canonical payload attitude, never to the last
        # correction command. This prevents small fallbacks from accumulating.
        expected_payload_rotation = rz @ desired
        def placement_attitude_allowed(tool_rotation):
            actual_payload_rotation = env.data.xmat[env.objects[pid]].reshape(3, 3)
            predicted = tool_rotation @ env.eef_rot.T @ actual_payload_rotation
            error = Rotation.from_matrix(predicted @ expected_payload_rotation.T).as_euler("xyz")
            return bool(np.max(np.abs(error)) <= np.deg2rad(8.))
        # Physical compliance can change the grasp offset during the carry.
        # Correct the measured pose at the release event with short line IK
        # plans. These are task motions, never convergence/stillness waits.
        for correction in range(3):
            self._retention(env, pid, relative)
            gap = self._bottom(env, pid) - self._support_height(env, row, pid)
            xy_error = target[:2] - self._point(env, pid)[:2]
            speed, joint_speed = self._speed(env)
            if (.0004 <= gap <= .0025 and np.linalg.norm(xy_error) <= .0008
                    and speed <= .03 and joint_speed <= .1):
                break
            if len(env._contact_sides(pid)) != 2:
                raise OracleIncompletableError(f"{pid}: release correction needs bilateral force support")
            dz = .0015 if speed > .03 or joint_speed > .1 else .0012-gap
            # Increment the command reference by the measured object error.
            # This preserves the existing servo tracking offset instead of
            # adding that offset again on every correction.
            correction_target = env.pos + [*xy_error, dz]
            self._correct_placement(env, correction_target, allowed, retention_guard,
                attitude_guard=placement_attitude_allowed)
        self._retention(env, pid, relative)
        point_error = self._point(env, pid) - target
        gap = self._bottom(env, pid) - self._support_height(env, row, pid)
        speed, joint_speed = self._speed(env)
        if (np.linalg.norm(point_error[:2]) > .003 or not -.0005 <= gap <= .003
                or speed > .03 or joint_speed > .1):
            raise OracleIncompletableError(
                f"{pid}: unsafe release offset {point_error}, gap {gap}, speed {speed}/{joint_speed}")
        if not placement_attitude_allowed(env.eef_rot):
            raise OracleIncompletableError(f"{pid}: unsafe release attitude exceeds construction 8-degree bound")
        self._release(env)
        if np.min(np.abs(env.data.qpos[env.finger_q])) < .023:
            raise OracleIncompletableError(f"{pid}: fingers did not open at release")
        env.piece_steps.append(dict(id=pid, step=env.step_count))
        env.previous_piece = pid
        env.pending_release = dict(id=pid, eef=env.eef_pos.copy())

    def run(self, env, task):
        mission = task.mission if isinstance(task, Task) else task
        mt = mission["mission_type"]
        rows = d.placements(mt, mission["parameters"], env.scene.table["build_frame"]["origin"])
        cubes = sorted((r for r in rows if r["id"].startswith("cube")),
                       key=lambda r: (r["xyz"][2], r["xyz"][0]))
        rest = [r for r in rows if not r["id"].startswith("cube")]
        if mt == "castle":
            rest.sort(key=lambda r: (r["id"] != "lintel", r["xyz"][2]))
        env.motion_plans, env.piece_steps, env.recoveries = [], [], 0
        env.actual_build_ids = {}
        env.build_rows = {r["id"]: r for r in rows}
        env.motion_events = []
        env.max_grasp_shift = 0.
        env.previous_piece = None
        env.pending_release = None
        used = set()
        for row in cubes + rest:
            if row["id"].startswith("cube"):
                choices = sorted((p for p in env.objects if p.startswith("cube") and p not in used),
                    key=lambda p: -env.data.xpos[env.objects[p]][1])
            else:
                choices = [row["id"]]
            rejected = []
            for pid in choices:
                try:
                    self._place_piece(env, row, pid)
                except GraspPlanningError as exc:
                    rejected.append(str(exc))
                    continue
                used.add(pid)
                env.actual_build_ids[row["id"]] = pid
                break
            else:
                raise GraspPlanningError(f"{row['id']}: all interchangeable supplies rejected: {rejected}")
        self._execute(env, [KeyPose(env.eef_pos + [0, 0, .045], rotation=env.eef_rot, aux=OPEN,
                                   exclude_geoms=self._geoms(env, pid, table=True)),
                            KeyPose(PARK, rotation=env.eef_rot, stop=True, aux=OPEN)])
        self._event(env, OPEN, 10, "final settle")
        if env._frame()["held"] or env.pending_release is not None:
            raise OracleIncompletableError("final clearance retreat did not establish release")
        if isinstance(task, Task) and task.instruction_spec.get("split") == "train":
            from .split import assert_training_rollout
            assert_training_rollout(mt, env.frames)
        env.execution_steps = env.step_count
        if env.step_budget is not None:
            if env.step_count > env.step_budget:
                raise OracleIncompletableError("oracle exceeded mission-type step budget")
            self._event(env, OPEN, env.step_budget - env.step_count, "deadline")
        return env.trajectory

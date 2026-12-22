"""Public setpoint dynamics for a solver-driven Panda (20 Hz).

Only simulator state, the preceding setpoint and the public action enter this
controller. A trajectory, its joint samples and oracle identity never enter it.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .setpoint_guard import project, SETPOINT_WINDUP_RAD


def _clamp_norm(vector: Any, cap: float) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector * (cap / norm) if norm > cap else vector


def _geometry_separation(model: Any, data: Any, robot_geom: int, scene_geom: int,
                         maximum: float) -> tuple[float, np.ndarray | None]:
    """Query a canonical pair and return its robot-to-scene inward normal.

    MuJoCo 3.3.2 can leave ``fromto`` in collision-type order even when the
    caller requested the reverse order. Calling in canonical order works
    with both that behavior and a caller-order return convention.
    """
    import mujoco

    pair = sorted((int(robot_geom), int(scene_geom)),
                  key=lambda geom: (int(model.geom_type[geom]), geom))
    points = np.zeros(6)
    distance = float(mujoco.mj_geomDistance(model, data, *pair, maximum, points))
    direction = (points[3:] - points[:3]) * (1. if pair[0] == robot_geom else -1.)
    length = float(np.linalg.norm(direction))
    normal = direction / length if distance > 1e-8 and length > 1e-10 else None
    return distance, normal


_NULLSPACE_VELOCITY_GAINS = {}


def _nullspace_velocity_gain(controller: Any, *, acceleration: bool = False) -> np.ndarray:
    """Verify OSC's installed nullspace PD law and derive its kd/kp ratio.

    A shifted positional target is algebraically a desired-velocity torque
    only for this verified linear PD helper and its default call signature.
    Incompatible controllers fail explicitly instead of assuming gains of10.
    """
    import ast
    import inspect
    import textwrap

    method = getattr(controller, "run_controller", None)
    try:
        # Check the actual bound callable before unwrapping or cache lookup;
        # an unbound native method otherwise shares the accepted cache key.
        inspect.signature(method).bind()
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"unsupported OSC nullspace velocity feedforward callable: {error}") from error
    function = inspect.unwrap(getattr(method, "__func__", method))
    helper = getattr(function, "__globals__", {}).get("nullspace_torques")
    key = (function, helper)
    if key in _NULLSPACE_VELOCITY_GAINS:
        return _NULLSPACE_VELOCITY_GAINS[key][int(acceleration)].copy()
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "nullspace_torques"]
        if len(calls) != 1 or len(calls[0].args) != 5 or calls[0].keywords or not callable(helper):
            raise ValueError("OSC must call nullspace_torques with its five default-gain arguments")
        definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        additions = [node for node in definition.body if isinstance(node, ast.AugAssign)
                     and isinstance(node.op, ast.Add) and node.value is calls[0]
                     and isinstance(node.target, ast.Attribute) and node.target.attr == "torques"
                     and isinstance(node.target.value, ast.Name) and node.target.value.id == "self"]
        if len(additions) != 1:
            raise ValueError("OSC must add the nullspace helper result directly to self.torques")
        for index, attribute in ((0, "mass_matrix"), (2, "initial_joint"),
                                 (3, "joint_pos"), (4, "joint_vel")):
            arg = calls[0].args[index]
            if not (isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name)
                    and arg.value.id == "self" and arg.attr == attribute):
                raise ValueError("unsupported nullspace helper argument mapping")
        eye, zero, one = np.eye(7), np.zeros(7), np.ones(7)
        if not np.allclose(helper(eye, eye, zero, zero, zero), zero, rtol=0., atol=1e-12):
            raise ValueError("installed nullspace helper has an unmodelled torque bias")
        kp = np.asarray(helper(eye, eye, one, zero, zero), dtype=float)
        kd = np.asarray(helper(eye, eye, zero, zero, -one), dtype=float)
        if kp.shape != (7,) or kd.shape != (7,) or not np.isfinite([kp, kd]).all() or np.any(kp <= 0.) or np.any(kd < 0.):
            raise ValueError("invalid installed nullspace PD gains")
        mass = np.diag(np.linspace(1., 2., 7)) + .02*np.ones((7, 7))
        null = eye - np.ones((7, 7))/7.
        target, position, velocity = np.linspace(-.3, .4, 7), np.linspace(.1, -.2, 7), np.linspace(-.5, .7, 7)
        actual = np.asarray(helper(mass, null, target, position, velocity), dtype=float)
        expected = null.T @ mass @ (kp*(target-position)-kd*velocity)
        if not np.allclose(actual, expected, rtol=1e-10, atol=1e-10):
            raise ValueError("installed nullspace helper is not the expected linear PD law")
    except (OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"unsupported OSC nullspace velocity feedforward: {error}") from error
    gain = kd/kp
    _NULLSPACE_VELOCITY_GAINS[key] = (gain.copy(), 1./kp)
    return _NULLSPACE_VELOCITY_GAINS[key][int(acceleration)].copy()


class PlannedSetpoint:
    translation_step = 0.05
    rotation_step = 0.25
    goal_offset = 0.05
    touch_contact_lead = 0.007
    touch_proximity = 0.015

    def __init__(self, env: Any) -> None:
        self.env = env
        self.pos = np.asarray(env._eef_pos(), float).copy()
        self.rot = np.asarray(env._eef_matrix(), float).copy()
        self.ik = None
        self.posture_q = None
        self.posture_failures = 0
        self._recent_touch_contacts: dict[tuple[int, int], list[np.ndarray]] = {}
        self.posture_velocity = np.zeros(7)
        self.posture_acceleration = np.zeros(7)
        self.posture_target_velocity = np.zeros(7)
        self._posture_previous_valid_q = None
        self._posture_elapsed = 0.
        self.contact_guard_history_steps = 0
        self.contact_guard_payload_exemptions = 0
        self._grip_closing = False
        self._proximity_pairs = None
        self.contact_guard_proximity_steps = 0

    def close(self) -> None:
        from .cartesian_velocity import remove_cartesian_velocity
        backend=getattr(self.env,"_backend",None)
        if backend is not None:
            remove_cartesian_velocity(backend.robots[0].part_controllers["right"])

    def _nearby_touch_pairs(self) -> list[tuple[np.ndarray, float]]:
        """Fresh fingertip/scene separation constraints before first contact.

        The gap permits motion toward the surface. Near the surface the
        smaller goal lead lets OSC damping brake incoming motion, while its
        tangential component stays free. This is a sampled contact response,
        not a proof that arbitrary incoming joint motion cannot penetrate.
        """
        if self._proximity_pairs is None:
            fingers = set(self.env._backend.vif_fingertip_geom_ids)
            scene = set(getattr(self.ik, "scene_geoms", ()))
            self._proximity_pairs = [(a, b) for a in fingers for b in scene]
            if self._proximity_pairs:
                sim = self.env._backend.sim
                model = getattr(sim.model, "_model", sim.model)
                self._proximity_pairs = [(a, b) for a, b in self._proximity_pairs
                    if ((model.geom_contype[a] & model.geom_conaffinity[b])
                        or (model.geom_contype[b] & model.geom_conaffinity[a]))]
        if not self._proximity_pairs:
            return []
        sim = self.env._backend.sim
        model = getattr(sim.model, "_model", sim.model)
        data = getattr(sim.data, "_data", sim.data)
        constraints = []
        for pair in self._proximity_pairs:
            gap, normal = _geometry_separation(model, data, *pair, self.touch_proximity)
            if normal is not None and gap < self.touch_proximity:
                constraints.append((normal, gap + self.touch_contact_lead))
        return constraints

    def _contact_distance(self, pair: tuple[int, int]) -> float:
        return self._contact_geometry(pair)[0]

    def _contact_geometry(self, pair: tuple[int, int]) -> tuple[float, np.ndarray | None]:
        sim = self.env._backend.sim
        model = getattr(sim.model, "_model", sim.model)
        data = getattr(sim.data, "_data", sim.data)
        return _geometry_separation(model, data, *pair, .006)

    def _held_payload_contact(self, robot_geom: int, scene_geom: int) -> bool:
        """A real bilateral free-body grasp moves with the hand.

        Its internal finger contact must not brake the whole arm. This never
        exempts a hand link, a fixed object, a mocap body, or the runtime cap.
        """
        import mujoco

        env = self.env
        if getattr(env, "_native_adhesion_tool", None) is not None:
            from vifbench.motion.support import suction_supports_contact
            return suction_supports_contact(env, robot_geom, scene_geom)
        if (not self._grip_closing
                or robot_geom not in env._backend.vif_fingertip_geom_ids):
            return False
        model = getattr(env._backend.sim.model, "_model", env._backend.sim.model)
        root = int(model.body_weldid[int(model.geom_bodyid[scene_geom])])
        if int(model.body_jntnum[root]) < 1:
            return False
        if int(model.jnt_type[int(model.body_jntadr[root])]) != int(mujoco.mjtJoint.mjJNT_FREE):
            return False
        # Semantic pick helpers and public OSC promote their event labels at
        # different times. Use only live contact identity and the actual
        # closing/holding command history, which is identical during replay.
        sides = set()
        for obj_id, body in getattr(env, "_obj_body_ids", {}).items():
            if int(model.body_weldid[int(body)]) == root:
                sides.update(env._contact_sides(obj_id))
        return len(sides) == 2

    def oracle_action(self, position: Any, rotation: Any, aux: float = 1.0) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        action = np.zeros(7, dtype=np.float32)
        action[:3] = _clamp_norm(np.asarray(position) - self.pos, self.translation_step)
        action[3:6] = _clamp_norm(Rotation.from_matrix(np.asarray(rotation) @ self.rot.T).as_rotvec(), self.rotation_step)
        action[6] = float(aux)
        return action

    def command(self, action: Any, action_dim: int) -> np.ndarray:
        from scipy.spatial.transform import Rotation
        from vifbench.motion import IKSolver, IKError

        env = self.env
        controller = env._backend.robots[0].part_controllers["right"]
        nullspace_gain = _nullspace_velocity_gain(controller)
        acceleration_gain = _nullspace_velocity_gain(controller, acceleration=True)
        from .cartesian_velocity import install_cartesian_velocity
        install_cartesian_velocity(controller,self.goal_offset)
        if not np.array_equal(env._osc_translation_output_max,controller.output_max[:3]):
            raise RuntimeError("environment and OSC positional scales disagree")
        if not np.isfinite(env.dt) or float(env.dt) <= 0.:
            raise ValueError("public posture feedforward needs a positive finite control interval")
        if self.ik is None:
            self.ik = IKSolver(env)
            self.posture_q = self.ik.current_q()
        a = np.asarray(action, float)
        desired_aux = float(np.clip(a[6], -1.0, 1.0))
        fingers = getattr(env, "_gripper_model", None)
        if fingers is not None and not env._pose_hold_active():
            # uniform Tabletop tool channel: slew robosuite PandaGripper's
            # motor target toward desired a[6] by at most fingers.speed (0.2) per
            # control, then emit 0.0 so format_action preserves the slewed target.
            u = float(np.asarray(fingers.current_action, dtype=float)[-1])
            step = float(fingers.speed)
            delta = float(np.clip(desired_aux - u, -step, step))
            u_next = float(np.clip(u + delta, -1.0, 1.0))
            if delta > 1e-6:
                self._grip_closing = True
            elif delta < -1e-6:
                self._grip_closing = False
            elif desired_aux >= 1.0 - 1e-6:
                self._grip_closing = True
            elif desired_aux <= -1.0 + 1e-6:
                self._grip_closing = False
            fingers.current_action = np.array([-u_next, u_next], dtype=float)
            aux_out = 0.0
        else:
            if env._pose_hold_active():
                aux_out = 1.0
            else:
                self._grip_closing = bool(desired_aux > 0.0)
                aux_out = desired_aux
        measured = np.asarray(env._eef_pos(), float)
        measured_rot = np.asarray(env._eef_matrix(), float)
        previous_position = self.pos.copy()
        self.pos = project(self.pos + _clamp_norm(a[:3], self.translation_step), measured)
        self.rot = Rotation.from_rotvec(_clamp_norm(a[3:6], self.rotation_step)).as_matrix() @ self.rot
        error = Rotation.from_matrix(self.rot @ measured_rot.T).as_rotvec()
        if np.linalg.norm(error) > SETPOINT_WINDUP_RAD:
            error = _clamp_norm(error, SETPOINT_WINDUP_RAD)
            self.rot = Rotation.from_rotvec(error).as_matrix() @ measured_rot
        # The OSC is the actuator tracker. The reference comes from the joint
        # trajectory; its offset has one norm cap, with no per-axis servo path.
        controller = env._backend.robots[0].part_controllers["right"]
        desired_velocity = _clamp_norm((self.pos - previous_position) / float(env.dt), .50)
        feedforward = desired_velocity * np.asarray(controller.kd[:3]) / np.asarray(controller.kp[:3])
        offset = _clamp_norm(self.pos-measured,self.goal_offset*(1.-1e-7))
        origin_rotation=np.asarray(controller.origin_ori) if controller.input_ref_frame=='base' else np.eye(3)
        native_offset=origin_rotation.T@offset
        # Match the native float32 action's positional delta before deriving
        # counter-damping, including at zero-depth oblique contact planes.
        native_offset = np.asarray(native_offset/env._osc_translation_output_max,dtype=np.float32).astype(float)*env._osc_translation_output_max
        offset=origin_rotation@native_offset
        net_lead = offset+feedforward
        # A spring or grasp contact can block an otherwise feasible reference.
        # Bound the inward goal lead in the contact normal while keeping its
        # tangential motion. This is public dynamics, so replay uses the same
        # contact response. It never moves bodies or attaches a grasped object.
        data = env._backend.sim.data
        robot_geoms = set(self.ik.arm_geoms)
        constraints = []
        touch = env._pose_hold_active()
        seen = set()
        current_normals: dict[tuple[int, int], list[np.ndarray]] = {}
        from vifbench.motion.contact_depth import contact_depth
        sim=env._backend.sim
        native_model=getattr(sim.model,'_model',sim.model)
        native_data=getattr(data,'_data',data)
        for contact in data.contact[:data.ncon]:
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 in robot_geoms) == (g2 in robot_geoms):
                continue
            pair = (g1, g2) if g1 in robot_geoms else (g2, g1)
            if not touch and self._held_payload_contact(*pair):
                self.contact_guard_payload_exemptions += 1
                continue
            inward = np.asarray(contact.frame[:3], float) * (1.0 if g1 in robot_geoms else -1.0)
            depth=contact_depth(native_model,native_data,contact)
            if not depth.geometry_checked or not np.isfinite(depth.depth_m):
                raise env._osc_physical_error('OSC contact geometry is unavailable')
            penetration = depth.depth_m
            cap = (self.touch_contact_lead if penetration < .00075 else 0.0) if touch else (
                self.goal_offset if penetration < .0004 else (0.003 if penetration < .00075 else 0.0))
            constraints.append((inward, cap))
            if touch:
                rotation = np.asarray(data.geom_xmat[pair[1]]).reshape(3, 3)
                current_normals.setdefault(pair, []).append(rotation.T @ inward)
                seen.add(pair)
        self._recent_touch_contacts.update(current_normals)
        retained = False
        if touch:
            for pair in list(self._recent_touch_contacts):
                if pair not in seen:
                    separation, current_normal = self._contact_geometry(pair)
                    if separation < .005:
                        cap = 0.0 if separation <= -.00075 else self.touch_contact_lead
                        if current_normal is not None:
                            constraints.append((current_normal, cap))
                        else:
                            # Once separated, the closest surface can change
                            # on a curved collider. Its fresh normal replaces
                            # the old manifold; stale face normals can block
                            # an otherwise outward withdrawal.
                            rotation = np.asarray(data.geom_xmat[pair[1]]).reshape(3, 3)
                            constraints.extend((rotation @ normal, cap)
                                               for normal in self._recent_touch_contacts[pair])
                        retained = True
                    else:
                        del self._recent_touch_contacts[pair]
        self.contact_guard_history_steps += int(retained)
        if touch:
            nearby = self._nearby_touch_pairs()
            constraints.extend(nearby)
            self.contact_guard_proximity_steps += int(bool(nearby))
        def project_contact_lead(vector: np.ndarray) -> np.ndarray:
            if not constraints:
                return vector.copy()
            import quadprog

            normals = np.asarray([normal for normal, _ in constraints], dtype=float)
            caps = np.asarray([cap for _, cap in constraints], dtype=float)
            # Exact Euclidean projection onto all half spaces. A fixed number
            # of alternating projections can leave a residual and then erase
            # valid tangential withdrawal with a zero-vector fallback.
            return quadprog.solve_qp(np.eye(3), np.asarray(vector, dtype=float),
                                     -normals.T, -caps)[0]
        projected_net=project_contact_lead(net_lead)
        effective_velocity=(projected_net-offset)*np.asarray(controller.kp[:3])/np.asarray(controller.kd[:3])
        controller._vif_cartesian_velocity=effective_velocity.copy()
        self.cartesian_velocity=effective_velocity.copy()
        self.cartesian_net_lead=projected_net.copy()
        # Keep the public reference on its planned path inside the 10 cm
        # windup sphere. Contact limits act on the actuator lead. Projecting
        # the reference as well would make the next absolute oracle target
        # generate another velocity-feedforward pulse during contact flicker.
        command = np.zeros(action_dim, dtype=np.float32)
        command[:3] = native_offset / env._osc_translation_output_max
        command[3:6] = np.clip(origin_rotation.T@error / env._orientation_output_max, -1.0, 1.0)
        command[6:] = aux_out
        # Follow the guarded reference even during transit lag. Using the
        # measured pose here would return the current joints without planning
        # any redundant motion. An unreachable goal retains the valid posture.
        reference = self.pos
        self._posture_elapsed += float(env.dt)
        try:
            result = self.ik.solve(reference, self.rot, seed=self.posture_q,
                                   collision=False, self_collision=True, iterations=100, converged_posture=True)
        except IKError:
            self.posture_failures += 1
            # A blocked or unreachable public action must still advance physics.
            # Retaining the last valid posture is deterministic on replay.
            # A failed reference must not keep an old velocity lead alive.
            self.posture_velocity[:] = 0.
            self.posture_acceleration[:] = 0.
            self.posture_target_velocity[:] = 0.
        else:
            from vifbench.motion.ik import PANDA_VELOCITY, PANDA_ACCELERATION
            self.posture_target_velocity = (result.q-self.posture_q)/float(env.dt)
            if self._posture_previous_valid_q is None:
                desired = np.zeros(7)
            else:
                desired = (result.q-self._posture_previous_valid_q)/self._posture_elapsed
            desired = np.clip(desired, -PANDA_VELOCITY*.65, PANDA_VELOCITY*.65)
            change = PANDA_ACCELERATION*.45*float(env.dt)
            previous_velocity=self.posture_velocity.copy()
            self.posture_velocity = np.clip(desired, self.posture_velocity-change, self.posture_velocity+change)
            self.posture_acceleration=(self.posture_velocity-previous_velocity)/float(env.dt)
            self.posture_q = result.q.copy()
            self._posture_previous_valid_q = result.q.copy()
            self._posture_elapsed = 0.
        # This actuator target encodes kd*v_desired; it is not a planned or
        # kinematic configuration. The valid IK posture stays in posture_q.
        controller.initial_joint = self.posture_q + nullspace_gain*self.posture_velocity + acceleration_gain*self.posture_acceleration
        return command

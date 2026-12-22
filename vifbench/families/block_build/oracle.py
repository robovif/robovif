"""Contact-only Panda solver. All movements are 20 Hz EE setpoint actions."""

from __future__ import annotations
from vifbench.envs.contact_mode import strict_contact
import math
import numpy as np
from vifbench.core.oracle import OracleIncompletableError
from vifbench.core.test_case import Task
from vifbench.envs.robot import TABLE_TOP_Z
from . import design as d
from .environment import PARK, down


class BlockBuildOracle:
    @staticmethod
    def _control(env, pos, rot, grip):
        env.step(env.action_to(pos, rot, grip))
        if env.max_penetration > 0.001:
            raise OracleIncompletableError(
                f"oracle penetration {env.max_penetration:.6f} m exceeds 1 mm: {env.worst_contact}"
            )

    def _move(self, env, target, rot, grip, *, speed=0.21, phase="transit", settle=8):
        env.phase = phase
        source = env.eef_pos.copy()
        oldrot = env.eef_rot.copy()
        from scipy.spatial.transform import Rotation

        delta = Rotation.from_matrix(rot @ oldrot.T).as_rotvec()
        duration = max(
            np.linalg.norm(np.asarray(target) - source) / speed,
            np.linalg.norm(delta) / 1.5,
            0.20,
        )
        count = max(4, int(math.ceil(duration * 20)))
        for j in range(1, count + 1):
            t = j / count
            s = t * t * t * (10 + t * (-15 + 6 * t))
            pos = source + (np.asarray(target) - source) * s
            R = Rotation.from_rotvec(delta * s).as_matrix() @ oldrot
            self._control(env, pos, R, grip)
        env.phase = "settle"
        for _ in range(settle):
            self._control(env, target, rot, grip)
        for _ in range(40):
            angle = np.linalg.norm(
                Rotation.from_matrix(rot @ env.eef_rot.T).as_rotvec()
            )
            if np.linalg.norm(env.eef_pos - target) < 0.0015 and angle < 0.015:
                break
            self._control(env, target, rot, grip)
        error = np.linalg.norm(env.eef_pos - target)
        angle = np.linalg.norm(Rotation.from_matrix(rot @ env.eef_rot.T).as_rotvec())
        if error > 0.005 or angle > 0.04:
            raise OracleIncompletableError(
                f"{phase} EE did not converge: {error:.4f} m, {math.degrees(angle):.2f} deg target={target}"
            )

    @staticmethod
    def _hover(env, xy, rot, minimum=0.14):
        # Near the base, a high vertical-down hand hits joint 4's limit even
        # though the grasp is reachable. Pick a verified clearance height.
        radius = math.hypot(float(xy[0]) + 0.40, float(xy[1]))
        heights = (
            (0.14, 0.16, 0.18, 0.20, 0.23)
            if radius < 0.32
            else (0.23, 0.20, 0.18, 0.16, 0.14)
        )
        for height in heights:
            if height < minimum:
                continue
            target = np.array([*xy, TABLE_TOP_Z + height])
            env._ik(target, rot, env.qref, iterations=100)
            import mujoco

            mujoco.mj_forward(env.model, env.ikdata)
            from scipy.spatial.transform import Rotation

            error = np.linalg.norm(env.ikdata.site_xpos[env.site] - target)
            angle = np.linalg.norm(
                Rotation.from_matrix(
                    rot @ env.ikdata.site_xmat[env.site].reshape(3, 3).T
                ).as_rotvec()
            )
            clear = True
            held = env._held_obj
            for c in env.ikdata.contact:
                if c.dist > 0.0001:
                    continue
                names = [env.model.geom(int(g)).name or "" for g in (c.geom1, c.geom2)]
                robot = [n.startswith(("robot0_", "gripper0_")) for n in names]
                if any(robot) and not any(
                    held and n.startswith("object_" + held + "_") for n in names
                ):
                    clear = False
                    break
            if error < 0.001 and angle < 0.015 and clear:
                return float(target[2])
        raise OracleIncompletableError(f"no reachable clearance height at {xy}")

    def _hold(self, env, steps, grip):
        pos = env.eef_pos.copy()
        rot = env.eef_rot.copy()
        env.phase = "hold"
        for _ in range(steps):
            self._control(env, pos, rot, grip)

    def _wait_still(self, env, maximum=360):
        from .evaluator import MAX_LINEAR, MAX_ANGULAR

        for tick in range(maximum + 1):
            tail = env.frames[-10:]
            if len(tail) == 10 and all(
                not f["held"]
                and all(
                    m["translation"] < MAX_LINEAR * 0.05
                    and m["rotation"] < MAX_ANGULAR * 0.05
                    for m in f["interval_motion"].values()
                )
                for f in tail
            ):
                return True
            if tick == maximum:
                return False
            self._hold(env, 1, -1)

    @staticmethod
    def _bottom(env, pid):
        body = env.objects[pid]
        rz = env.data.xmat[body].reshape(3, 3)[2]
        return min(
            float(
                env.data.xpos[body][2]
                + rz @ np.asarray(g["xyz"])
                - np.abs(rz) @ (np.asarray(g["size"]) / 2)
            )
            for g in env.specs[pid]["geoms"]
            if not g.get("visual")
        )

    @staticmethod
    def _point(env, pid):
        body = env.objects[pid]
        point = env.data.xpos[body].copy()
        if pid.startswith("cube") or env.specs[pid]["size"][0] > 0.1:
            point += env.data.xmat[body].reshape(3, 3) @ np.array(
                [0, 0, env.specs[pid]["size"][2] / 2]
            )
        return point

    @staticmethod
    def _bilateral(env, pid):
        fingers = set()
        for frame in env.frames[-3:]:
            for contact in frame["contacts"]:
                if pid not in (contact["a"], contact["b"]) or contact["force"] < 0.005:
                    continue
                for name in contact["geoms"]:
                    for i in (1, 2):
                        if f"gripper0_right_finger{i}_" in name:
                            fingers.add(i)
        return fingers == {1, 2}

    @staticmethod
    def _ingress_clear(env, pid, src, rot):
        """Recheck the real, settled finger opening before descending."""
        import mujoco
        from scipy.spatial.transform import Rotation

        scratch = mujoco.MjData(env.model)
        opening = env.data.qpos[env.finger_q].copy()
        qref = env.qref.copy()
        for dz in np.r_[0.08, 0.06, 0.04, np.linspace(0.03, 0.0, 31)]:
            target = src + [0, 0, dz]
            qref = env._ik(target, rot, qref, iterations=100)
            scratch.qpos[:] = env.data.qpos
            scratch.qvel[:] = 0.0
            scratch.qpos[env.arm_q] = qref
            scratch.qpos[env.finger_q] = opening
            mujoco.mj_forward(env.model, scratch)
            angle = np.linalg.norm(
                Rotation.from_matrix(
                    rot @ scratch.site_xmat[env.site].reshape(3, 3).T
                ).as_rotvec()
            )
            if (
                np.linalg.norm(scratch.site_xpos[env.site] - target) > 0.0015
                or angle > 0.015
            ):
                return False
            for c in scratch.contact:
                if c.dist > 0.001:
                    continue
                if any(
                    (env.model.geom(int(g)).name or "").startswith(
                        ("robot0_", "gripper0_")
                    )
                    for g in (c.geom1, c.geom2)
                ):
                    return False
        return True

    def _cube_destination_rotation(
        self, env, pid, target, preferred, *, allow_fallback=True, minimum=0.14
    ):
        """Choose a square cube attitude with a reachable, clear descent."""
        import mujoco
        from scipy.spatial.transform import Rotation

        offset = self._point(env, pid) - env.eef_pos
        scratch = mujoco.MjData(env.model)
        candidates = (
            tuple(
                Rotation.from_euler("z", k * math.pi / 2).as_matrix() @ preferred
                for k in range(4)
            )
            if allow_fallback
            else (preferred,)
        )
        for rot in candidates:
            predicted = rot @ env.eef_rot.T @ offset
            dest = target - predicted
            qref = env.qref.copy()
            clear = True
            try:
                hover = self._hover(env, dest[:2], rot, minimum=minimum)
            except OracleIncompletableError:
                continue
            zs = np.linspace(
                hover,
                dest[2] + 0.0008,
                max(2, int(math.ceil(abs(hover - dest[2] - 0.0008) / 0.004)) + 1),
            )
            targets = [env.eef_pos] + [np.array([*dest[:2], z]) for z in zs]
            for point in targets:
                qref = env._ik(point, rot, qref, iterations=140)
                scratch.qpos[:] = env.data.qpos
                scratch.qvel[:] = 0.0
                scratch.qpos[env.arm_q] = qref
                mujoco.mj_forward(env.model, scratch)
                error = np.linalg.norm(
                    Rotation.from_matrix(
                        rot @ scratch.site_xmat[env.site].reshape(3, 3).T
                    ).as_rotvec()
                )
                if (
                    np.linalg.norm(scratch.site_xpos[env.site] - point) > 0.0015
                    or error > 0.015
                ):
                    clear = False
                    break
                for c in scratch.contact:
                    if c.dist > 0.0001:
                        continue
                    names = [
                        env.model.geom(int(g)).name or "" for g in (c.geom1, c.geom2)
                    ]
                    if any(
                        n.startswith(("robot0_", "gripper0_")) for n in names
                    ) and not any(n.startswith("object_" + pid + "_") for n in names):
                        clear = False
                        break
                if not clear:
                    break
            if clear:
                return rot
        raise OracleIncompletableError(
            f"{pid}: no clear reachable cube destination descent"
        )

    def _grasp(self, env, pid, mt, goal=None):
        """Check vertical ingress against the real Panda collision geometry.

        Only scratch MuJoCo data is posed for planning. The executing arm and
        every payload still move through public torque-driven actions.
        """
        import mujoco
        from scipy.spatial.transform import Rotation

        env.grasp_failures = []
        spec = env.specs[pid]
        pose = env._frame()["poses"][pid]
        q = pose["quat"]
        R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        if pid.startswith("cube"):
            from .evaluator import _cube_nearest_rotation

            centre = np.asarray(pose["xyz"]) + R @ np.array([0, 0, d.CUBE / 2])
            pose = {
                **pose,
                "xyz": [centre[0], centre[1], self._bottom(env, pid) - TABLE_TOP_Z],
            }
            R = R @ _cube_nearest_rotation(R).T
        elif spec["size"][0] > 0.1:
            centre = np.asarray(pose["xyz"]) + R @ np.array([0, 0, spec["size"][2] / 2])
            pose = {
                **pose,
                "xyz": [centre[0], centre[1], self._bottom(env, pid) - TABLE_TOP_Z],
            }
        yaw = math.atan2(R[1, 0], R[0, 0])
        iscap = mt == "castle" and pid in d.COLORS
        height = spec["geoms"][0]["size"][2]
        axes = (
            (math.pi / 2, 0.0)
            if pid.startswith("cube") or iscap
            else (math.pi / 2, -math.pi / 2)
        )
        heights = (
            (0.012, 0.014, 0.015)
                if spec["size"][0] > 0.1
                else (0.018, 0.022, 0.025, 0.028)
        )
        missed = getattr(env, "missed_grasps", {}).get(pid, 0)
        if missed:
            heights = (
                heights[missed % len(heights) :] + heights[: missed % len(heights)]
            )
        offsets = (
            (
                0.0,
                -0.024,
                0.024,
                -0.040,
                0.040,
                -0.015,
                0.015,
                -0.046,
                0.046,
                -0.008,
                0.008,
                -0.032,
                0.032,
            )
            if spec["size"][0] > 0.1
            else (0.0,)
        )
        scratch = mujoco.MjData(env.model)
        tilts = (
            [("x", 0.0)]
        )
        if pid.startswith("cube"):
            tilts += [("y", math.radians(15)), ("y", math.radians(25))]
        for axis, tilt_axis, tilt in (
            (a, t_axis, t) for t_axis, t in tilts for a in axes
        ):
            if iscap:
                heights = (
                    (0.022, 0.024) if axis == math.pi / 2 else (0.024, 0.027, 0.021)
                )
                if missed:
                    heights = (
                        heights[missed % len(heights) :]
                        + heights[: missed % len(heights)]
                    )
            width = spec["geoms"][0]["size"][0 if axis == 0 else 1]
            if width > 0.050:
                continue
            opening = (
                0.027 if pid == "lintel" else 0.024
            )
            preopen = 1.0 - 2.0 * opening / 0.0305
            active_offsets = (
                (0.012, -0.012)
                if iscap and axis == math.pi / 2
                else ((0.0,) if iscap else offsets)
            )
            for offset in active_offsets:
                for grip_z in heights:
                    key = (axis, tilt_axis, tilt, offset, grip_z)
                    if key in env.failed_grasp_candidates.get(pid, set()):
                        continue
                    src = np.array(pose["xyz"]) + [
                        offset * math.cos(yaw),
                        offset * math.sin(yaw),
                        TABLE_TOP_Z + grip_z,
                    ]
                    rot = Rotation.from_euler(tilt_axis, tilt).as_matrix() @ down(
                        yaw + axis
                    )
                    qref = env.qref.copy()
                    ok = True
                    for dz in np.r_[0.08, 0.06, 0.04, np.linspace(0.03, 0.0, 31)]:
                        target = src + [0, 0, dz]
                        qref = env._ik(target, rot, qref, iterations=70)
                        scratch.qpos[:] = env.data.qpos
                        scratch.qvel[:] = 0.0
                        scratch.qpos[env.arm_q] = qref
                        scratch.qpos[env.finger_q] = [opening, -opening]
                        mujoco.mj_forward(env.model, scratch)
                        if (
                            np.linalg.norm(scratch.site_xpos[env.site] - target)
                            > 0.0015
                        ):
                            env.grasp_failures.append(
                                dict(
                                    id=pid,
                                    axis=axis,
                                    offset=offset,
                                    height=grip_z,
                                    dz=dz,
                                    reason="IK",
                                    error=float(
                                        np.linalg.norm(
                                            scratch.site_xpos[env.site] - target
                                        )
                                    ),
                                )
                            )
                            ok = False
                            break
                        for c in scratch.contact:
                            if c.dist > 0.001:
                                continue
                            names = [
                                env.model.geom(int(g)).name or ""
                                for g in (c.geom1, c.geom2)
                            ]
                            robot = [
                                n.startswith(("robot0_", "gripper0_")) for n in names
                            ]
                            if any(robot):
                                env.grasp_failures.append(
                                    dict(
                                        id=pid,
                                        axis=axis,
                                        offset=offset,
                                        height=grip_z,
                                        dz=dz,
                                        reason=names,
                                        distance=float(c.dist),
                                    )
                                )
                                ok = False
                                break
                        if not ok:
                            break
                    if ok:
                        destination = rot if pid.startswith("cube") else down(axis)
                        if goal is not None:
                            # Select source attitude with the future cube
                            # placement in mind before closing the fingers.
                            grip_offset = src - (
                                np.array(pose["xyz"]) + [0, 0, TABLE_TOP_Z]
                            )
                            destination = None
                            for turn in range(4):
                                rz = Rotation.from_euler(
                                    "z", turn * math.pi / 2
                                ).as_matrix()
                                rd = rz @ rot
                                end = (
                                    np.array(goal)
                                    + [0, 0, TABLE_TOP_Z]
                                    + rz @ grip_offset
                                    + [0, 0, 0.0008]
                                )
                                future_q = env._ik(end, rd, qref, iterations=140)
                                mujoco.mj_forward(env.model, env.ikdata)
                                angle = np.linalg.norm(
                                    Rotation.from_matrix(
                                        rd
                                        @ env.ikdata.site_xmat[env.site].reshape(3, 3).T
                                    ).as_rotvec()
                                )
                                if (
                                    np.linalg.norm(env.ikdata.site_xpos[env.site] - end)
                                    > 0.0015
                                    or angle > 0.015
                                ):
                                    continue
                                scratch.qpos[:] = env.data.qpos
                                scratch.qpos[env.arm_q] = future_q
                                contact_opening = width / 2 + 0.0005
                                scratch.qpos[env.finger_q] = [
                                    contact_opening,
                                    -contact_opening,
                                ]
                                mujoco.mj_forward(env.model, scratch)
                                blocked = False
                                for contact in scratch.contact:
                                    if contact.dist > 0.0001:
                                        continue
                                    names = [
                                        env.model.geom(int(g)).name or ""
                                        for g in (contact.geom1, contact.geom2)
                                    ]
                                    if any(
                                        n.startswith(("robot0_", "gripper0_"))
                                        for n in names
                                    ) and not any(
                                        n.startswith("object_" + pid + "_")
                                        for n in names
                                    ):
                                        blocked = True
                                        break
                                if blocked:
                                    continue
                                try:
                                    self._hover(
                                        env,
                                        end[:2],
                                        rd,
                                        minimum=0.16 if mt == "castle" else 0.14,
                                    )
                                except OracleIncompletableError:
                                    continue
                                destination = rd
                                break
                            if destination is None:
                                env.grasp_failures.append(
                                    dict(
                                        id=pid,
                                        axis=axis,
                                        tilt_axis=tilt_axis,
                                        tilt=tilt,
                                        height=grip_z,
                                        reason="cube destination reach",
                                    )
                                )
                                continue
                        env.last_grasp_candidate[pid] = key
                        return (
                            src,
                            rot,
                            destination,
                            preopen,
                        )
        return None

    def _place(self, env, row, mt, used_cubes, repair_pid=None, _grasp_attempt=0):
        pid = repair_pid or row["id"]
        if repair_pid is not None:
            choices = [repair_pid]
        elif pid.startswith("cube"):
            choices = sorted(
                (
                    c
                    for c in env.objects
                    if c.startswith("cube") and c not in used_cubes
                ),
                key=lambda c: (
                    -getattr(env, "cube_priority", {}).get(c, 0),
                    (
                        2
                        if mt == "bridge"
                        and env.data.xpos[env.objects[c]][1]
                        > env.scene.table["build_frame"]["origin"][1] + 0.04
                        else 0 if env.data.xpos[env.objects[c]][1] > -0.045 else 1
                    ),
                    -env.data.xpos[env.objects[c]][1],
                ),
            )
        else:
            choices = [pid]
        plan = None
        for candidate in choices:
            plan = self._grasp(
                env, candidate, mt, row["xyz"] if candidate.startswith("cube") else None
            )
            if plan is not None:
                pid = candidate
                break
        if plan is None:
            raise OracleIncompletableError(
                f"{pid}: no collision-free vertical grasp: {env.grasp_failures}"
            )
        if pid.startswith("cube"):
            used_cubes.add(pid)
        src, rot, destrot, preopen = plan
        source_bottom = self._bottom(env, pid)
        safe = np.array([0.02, -0.10, TABLE_TOP_Z + 0.22])
        self._move(env, safe, env.eef_rot, -1)
        self._move(env, safe, rot, -1, phase="rotate")
        self._move(env, src + [0, 0, 0.08], rot, -1)
        self._hold(env, 10, preopen)
        opening = 0.0305 * (1.0 - preopen) / 2.0
        for _opening_settle in range(20):
            if (
                np.max(np.abs(np.abs(env.data.qpos[env.finger_q]) - opening)) < 0.0003
                and np.linalg.norm(env.data.qvel[env.finger_v]) < 0.002
            ):
                break
            self._hold(env, 1, preopen)
        for attempt in range(4):
            if np.linalg.norm(
                env.data.qvel[env.finger_v]
            ) < 0.002 and self._ingress_clear(env, pid, src, rot):
                break
            if attempt == 3:
                raise OracleIncompletableError(
                    f"{pid}: no safe ingress at the measured finger opening"
                )
            opening = max(env.specs[pid]["size"][1] / 2 + 0.001, opening - 0.001)
            preopen = 1.0 - 2 * opening / 0.0305
            self._hold(env, 10, preopen)
        self._move(
            env, src, rot, preopen, speed=0.06, phase="grasp approach", settle=10
        )
        # Centre under a modest preload before increasing grip force. The
        # slide friction is internal to the hand, not normal payload force.
        kp = float(np.min(env.model.actuator_gainprm[env.finger_act, 0]))
        slide_friction = float(np.max(env.model.dof_frictionloss[env.finger_v]))
        width = env.specs[pid]["size"][1]
        qclose = max(0.0, width / 2 + 0.0005 - (slide_friction + 1.5) / kp)
        preload = 1.0 - 2 * qclose / 0.0305
        for tick in range(1, 13):
            self._hold(env, 1, preopen + (preload - preopen) * tick / 12)
        self._hold(env, 8, preload)
        for tick in range(1, 9):
            self._hold(env, 1, preload + (1.0 - preload) * tick / 8)
        holding = 1.0
        self._hold(env, 8, holding)
        before = self._point(env, pid)
        lift = src + [0, 0, 0.065]
        self._move(env, lift, rot, holding, speed=0.13, phase="lift", settle=6)
        after = self._point(env, pid)
        jaw_body = env.data.xmat[env.objects[pid]].reshape(3, 3).T @ env.eef_rot[:, 0]
        across_short_side = True
        if (
            after[2] - before[2] < 0.040
            or not self._bilateral(env, pid)
            or not across_short_side
        ):
            if _grasp_attempt >= 2:
                raise OracleIncompletableError(
                    f"{pid}: physical grasp did not lift object after three attempts"
                )
            env.missed_grasps = getattr(env, "missed_grasps", {})
            env.missed_grasps[pid] = env.missed_grasps.get(pid, 0) + 1
            env.failed_grasp_candidates.setdefault(pid, set()).add(
                env.last_grasp_candidate[pid]
            )
            env.recoveries += 1
            rise = self._bottom(env, pid) - source_bottom
            if rise > 0.003:
                self._move(
                    env,
                    env.eef_pos - [0, 0, rise - 0.0015],
                    rot,
                    holding,
                    speed=0.035,
                    phase="grasp recovery descent",
                )
            self._hold(env, 10, -1)
            self._move(env, safe, rot, -1)
            self._hold(env, 10, -1)
            return self._place(
                env,
                row,
                mt,
                used_cubes,
                repair_pid=pid,
                _grasp_attempt=_grasp_attempt + 1,
            )
        env.grasp_receipts.append(
            dict(
                id=pid,
                nominal_width_m=width,
                jaw_axis_in_body=jaw_body.tolist(),
                bilateral_contact=True,
                lift_m=float(after[2] - before[2]),
            )
        )
        # Measure the real object-to-grasp-site offset; compensate at the
        # destination without changing the payload's simulator pose.
        offset = after - env.eef_pos
        target = np.array(row["xyz"]) + [0, 0, TABLE_TOP_Z]
        if pid.startswith("cube") or env.specs[pid]["size"][0] > 0.1:
            target += [0, 0, env.specs[pid]["size"][2] / 2]
        dest = target - offset
        self._move(env, src + [0, 0, 0.08], rot, holding)
        self._move(env, safe, rot, holding)
        if pid.startswith("cube"):
            destrot = self._cube_destination_rotation(
                env, pid, target, destrot, minimum=0.16 if mt == "castle" else 0.14
            )
        self._move(env, safe, destrot, holding, phase="rotate")
        if pid not in env._frame()["held"]:
            raise OracleIncompletableError(
                f"{pid}: lost finger contact during transport"
            )
        # A real grasp can leave the payload slightly tilted in the fingers.
        # Align the measured payload, rather than assuming a rigid nominal
        # grasp transform. Every correction remains a public EE action.
        from scipy.spatial.transform import Rotation

        for _alignment in range(3):
            object_rot = env.data.xmat[env.objects[pid]].reshape(3, 3)
            period = math.pi / 2 if pid.startswith("cube") else math.pi
            yaw = math.atan2(object_rot[1, 0], object_rot[0, 0])
            if pid.startswith("cube"):
                from .evaluator import _cube_nearest_rotation

                desired = _cube_nearest_rotation(object_rot)
            elif env.specs[pid]["size"][0] > 0.1:
                from .evaluator import _flat_nearest_rotation

                desired = _flat_nearest_rotation(object_rot)
            else:
                desired = Rotation.from_euler(
                    "z", round(yaw / period) * period
                ).as_matrix()
            error = Rotation.from_matrix(desired @ object_rot.T).as_rotvec()
            if np.linalg.norm(error) < 0.005:
                break
            destrot = Rotation.from_rotvec(error).as_matrix() @ env.eef_rot
            self._move(
                env,
                safe,
                destrot,
                holding,
                speed=0.15,
                phase="payload alignment",
                settle=12,
            )
        offset = self._point(env, pid) - env.eef_pos
        dest = target - offset
        dest_hover = self._hover(
            env, dest[:2], destrot, minimum=0.16 if mt == "castle" else 0.14
        )
        self._move(env, [*dest[:2], dest_hover], destrot, holding)
        if pid not in env._frame()["held"]:
            raise OracleIncompletableError(
                f"{pid}: lost finger contact above destination"
            )
        # The source yaw is within 4 degrees. Recompute grasp offset in
        # the aligned hand frame after transit before the final descent.
        offset = self._point(env, pid) - env.eef_pos
        dest = target - offset
        if pid.startswith("cube"):
            destrot = self._cube_destination_rotation(
                env,
                pid,
                target,
                env.eef_rot,
                allow_fallback=False,
                minimum=0.16 if mt == "castle" else 0.14,
            )
        self._move(
            env,
            dest + [0, 0, 0.015],
            destrot,
            holding,
            speed=0.04,
            phase="placement approach",
            settle=6,
        )
        dest = env.eef_pos + (target - self._point(env, pid))
        release_height = (
            0.0008
            if (pid.startswith("cube"))
            else 0.002 if env.specs[pid]["size"][0] > 0.1 else 0.001
        )
        self._move(
            env,
            dest + [0, 0, release_height],
            destrot,
            holding,
            speed=0.035,
            phase="release clearance",
            settle=8,
        )
        for tick in range(1, 13):
            self._hold(env, 1, holding + (-1.0 - holding) * tick / 12)
        self._hold(env, 10, -1)
        self._move(
            env,
            [*env.eef_pos[:2], dest_hover],
            destrot,
            -1,
            speed=0.15,
            phase="retract",
        )
        return pid

    @strict_contact
    def run(self, env, task):
        if not hasattr(env, "objects"):
            raise ValueError("settled block_build oracle requires BlockBuildEnv")
        mission = task.mission if isinstance(task, Task) else task
        mt = mission["mission_type"]
        if mt in ("bridge", "castle"):
            from .construction_oracle import ConstructionOracle
            return ConstructionOracle().run(env, task)
        p = mission["parameters"]
        rows = d.placements(mt, p, env.scene.table["build_frame"]["origin"])
        if mt == "bridge":
            from collections import Counter
            import re

            blockers = Counter()
            for colour in p["decks"]:
                if self._grasp(env, colour, mt) is None:
                    for failure in env.grasp_failures:
                        for name in (
                            failure.get("reason", [])
                            if isinstance(failure.get("reason"), list)
                            else []
                        ):
                            match = re.match(r"object_(cube[0-9]+)_", name)
                            if match:
                                blockers[match[1]] += 1
            env.cube_priority = dict(blockers)
            rows = sorted(
                (r for r in rows if r["id"].startswith("cube")),
                key=lambda r: (r["xyz"][2], r["xyz"][0]),
            ) + [r for r in rows if not r["id"].startswith("cube")]
        elif mt == "castle":
            # Complete low cube approaches before the fragile lintel and caps.
            # Building a second tower beside a finished gate can sweep the
            # hand through its overhang during a low-layer approach.
            cubes = sorted(
                (r for r in rows if r["id"].startswith("cube")),
                key=lambda r: (r["xyz"][2], r["xyz"][0]),
            )
            rows = (
                cubes
                + [r for r in rows if r["id"] == "lintel"]
                + sorted(
                    (r for r in rows if r["id"] in d.COLORS), key=lambda r: r["xyz"][2]
                )
            )
        from .evaluator import _pose_close

        used_cubes = set()
        env.recoveries = 0
        for row in rows:
            pid = self._place(env, row, mt, used_cubes)
            for attempt in range(2):
                pose = env._frame()["poses"][pid]
                if _pose_close(
                    pose,
                    row["xyz"],
                    cube=pid.startswith("cube"),
                    flat_height=(
                        env.specs[pid]["size"][2]
                        if env.specs[pid]["size"][0] > 0.1
                        else None
                    ),
                ):
                    break
                env.recoveries += 1
                self._place(env, row, mt, used_cubes, repair_pid=pid)
        top_goals = {r["id"]: r for r in rows if r["id"] in d.COLORS}
        for final_round in range(3):
            park_rot = env.eef_rot.copy()
            park_z = self._hover(env, PARK[:2], park_rot, minimum=0.20)
            self._move(env, [*PARK[:2], park_z], park_rot, -1)
            self._hold(env, 120, -1)
            settled = self._wait_still(env)
            frame = env._frame()
            drifted = [
                r
                for pid, r in top_goals.items()
                if not _pose_close(
                    frame["poses"][pid],
                    r["xyz"],
                    flat_height=d.BEAM[2] if mt == "bridge" else None,
                )
            ]
            if not drifted or final_round == 2:
                break
            for row in drifted:
                pid = row["id"]
                loaded = any(
                    pid in (c["a"], c["b"])
                    and (c["b"] if c["a"] == pid else c["a"]) in env.objects
                    and frame["poses"][c["b"] if c["a"] == pid else c["a"]]["xyz"][2]
                    > frame["poses"][pid]["xyz"][2] + 0.005
                    for c in frame.get("interval_contacts", frame["contacts"])
                )
                if loaded:
                    continue  # never pull a lower container from under a stack
                env.recoveries += 1
                self._place(env, row, mt, used_cubes, repair_pid=pid)
        if not settled and env.step_budget is None:
            raise OracleIncompletableError(
                "released objects did not settle within the oracle wait"
            )
        if isinstance(task, Task) and task.instruction_spec.get("split") == "train":
            from .split import assert_training_rollout

            assert_training_rollout(mt, env.frames)
        env.execution_steps = env.step_count
        if env.step_budget is not None:
            if env.step_count > env.step_budget:
                raise OracleIncompletableError(
                    "oracle exceeded the fixed family step budget"
                )
            self._hold(env, env.step_budget - env.step_count, -1)
        if env.max_penetration > 0.001:
            raise OracleIncompletableError(
                f"oracle penetration {env.max_penetration:.6f} m exceeds 1 mm: {env.worst_contact}"
            )
        return env.trajectory


def oracle_rollout(env, task):
    return BlockBuildOracle().run(env, task)

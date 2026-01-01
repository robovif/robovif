"""Native torque-driven Panda plant shared by physical furniture frontends.

The frontend builds geometry and interprets contacts. This module owns no
mission targets, symbolic held state, object attachment or object pose writes.
MuJoCo and robosuite are imported only when a native model is initialized.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from .robot_observation import control_state_vector
from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.motion import MotionPlanningError

ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
ARM_TORQUE_LIMITS = (87., 87., 87., 87., 12., 12., 12.)


class NativePhysicalActionError(MotionPlanningError, PhysicalActionIncompletableError):
    """A native physical bound, also recognized by the public policy runner."""


@dataclass(frozen=True)
class FingerTool:
    joint_names: tuple[str, str] = ("finger_joint1", "finger_joint2")
    actuator_names: tuple[str, str] = ("finger_motor1", "finger_motor2")
    contact_prefixes: tuple[str, str] = ("finger1_", "finger2_")
    open_positions: tuple[float, float] = (.04, -.04)
    closed_positions: tuple[float, float] = (0., 0.)
    speed_m_s: float = .05
    force_limit_N: float = 35.
    position_gain: float = 8000.
    damping: float = 190.

    def __post_init__(self) -> None:
        if any(len(values) != 2 for values in (self.joint_names, self.actuator_names,
                self.contact_prefixes, self.open_positions, self.closed_positions)):
            raise ValueError("finger tool needs exactly two physical sides")
        if len(set(self.joint_names)) != 2 or len(set(self.actuator_names)) != 2 or not all(self.contact_prefixes):
            raise ValueError("finger joints/actuators must be distinct and prefixes nonempty")
        values = (*self.open_positions, *self.closed_positions, self.speed_m_s,
                  self.force_limit_N, self.position_gain, self.damping)
        if not np.isfinite(values).all() or not (0 < self.speed_m_s <= .05 and
                0 < self.force_limit_N <= 35 and self.position_gain > 0 and self.damping >= 0):
            raise ValueError("finger actuation must be finite and within 50 mm/s and 35 N")


@dataclass(frozen=True)
class AdhesionTool:
    body_name: str
    geom_names: tuple[str, ...]
    gain_N: float
    actuator_name: str = "suction"

    def __post_init__(self) -> None:
        if not self.body_name or not self.geom_names or not math.isfinite(self.gain_N) or self.gain_N <= 0:
            raise ValueError("adhesion needs a declared body, contact geoms and finite positive force")


@dataclass(frozen=True)
class NativeAdhesionToolIds:
    """Declared hardware identity, not a claim that any object is supported."""
    model_identity: int
    actuator_id: int
    body_id: int
    geom_ids: frozenset[int]


@dataclass(frozen=True)
class NativeContact:
    geom1: int
    geom2: int
    distance_m: float
    position: tuple[float, float, float]
    normal_geom1_to_geom2: tuple[float, float, float]
    force_torque_contact_frame: tuple[float, ...]
    active: bool
    geometric_depth_m: float | None = None
    conservative_depth_m: float | None = None
    geometry_checked: bool = False
    geometry_method: str = "support_axes_v4"


@dataclass(frozen=True)
class NativeContactSample:
    time: float
    dt: float
    contacts: tuple[NativeContact, ...]
    maximum_penetration_m: float
    maximum_geometric_penetration_m: float | None = None
    maximum_conservative_penetration_m: float | None = None
    geometry_checked_contacts: int = 0
    geometry_unavailable_contacts: int = 0
    geometry_complete: bool = False
    observation_phase: str = ""


def add_native_panda_actuators(root: ET.Element, tool: FingerTool | AdhesionTool,
                               *, joint_names: Sequence[str] = ARM_JOINT_NAMES) -> None:
    """Add bounded native motors to a frontend's XML; never add attachments."""
    if len(joint_names) != 7 or len(set(joint_names)) != 7:
        raise ValueError("a Panda needs seven distinct arm joints")
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    controlled = set(joint_names) | (set(tool.joint_names) if isinstance(tool, FingerTool) else set())
    if any(child.get("joint") in controlled for child in actuator):
        raise ValueError("arm/tool joints already have actuators")
    names = {child.get("name") for child in actuator}
    desired_names = [f"arm_motor{i}" for i in range(1, 8)] + list(
        tool.actuator_names if isinstance(tool, FingerTool) else (tool.actuator_name,))
    if names.intersection(desired_names):
        raise ValueError("native actuator names already exist")
    for index, (joint, force) in enumerate(zip(joint_names, ARM_TORQUE_LIMITS), 1):
        ET.SubElement(actuator, "motor", name=f"arm_motor{index}", joint=joint, gear="1",
            ctrllimited="true", ctrlrange=f"{-force} {force}",
            forcelimited="true", forcerange=f"{-force} {force}")
    if isinstance(tool, FingerTool):
        joints = {j.get("name"): j for j in root.iter("joint")}
        for name, motor, opened, closed in zip(tool.joint_names, tool.actuator_names,
                                              tool.open_positions, tool.closed_positions):
            if name not in joints:
                raise ValueError(f"missing finger joint {name}")
            joints[name].set("damping", str(tool.damping))
            low, high = sorted((opened, closed))
            ET.SubElement(actuator, "position", name=motor, joint=name, kp=str(tool.position_gain),
                ctrllimited="true", ctrlrange=f"{low} {high}", forcelimited="true",
                forcerange=f"{-tool.force_limit_N} {tool.force_limit_N}")
    else:
        ET.SubElement(actuator, "adhesion", name=tool.actuator_name, body=tool.body_name,
                      gain=str(tool.gain_N), ctrlrange="0 1")


_ORIG_MJ_CONTACT_FORCE = None


def _orig_mj_contact_force(mj):
    global _ORIG_MJ_CONTACT_FORCE
    if _ORIG_MJ_CONTACT_FORCE is None:
        _ORIG_MJ_CONTACT_FORCE = mj.mj_contactForce
    return _ORIG_MJ_CONTACT_FORCE


from .contact_mode import ContactGuard, ContactMode
from vifbench.motion.contact_depth import (
    ContactDepth as _ContactDepth,
    ContactRecord as _ContactRecord,
    GeometryMemo as _GeometryMemo,
    contact_depth as _contact_depth,
    contact_fields as _contact_fields,
    memo_safe as _memo_safe,
    prepare_contact_normal_bounds as _prepare_contact_normal_bounds,
)


class NativePandaPlant(ContactGuard):
    """Own-model public OSC dynamics; subclass hooks interpret actual contacts.

    ``initialize_native`` is reset-only. Each public action advances exactly
    25 native 2 ms steps, followed by one 20 Hz recording callback. No renderer
    exists until an image is actually requested. A failed physical tick requires
    reset; its advanced state remains available for diagnosis.
    """
    # Release evidence; reset fills these in.
    _native_movable_geoms: frozenset = frozenset()
    _native_last_finger_contact: float = 0.
    dt = .05
    max_ee_step = .05
    lazy_policy_frames = True

    def __init__(self, *, camera_name: str = "maincam", width: int = 640, height: int = 512):
        if width <= 0 or height <= 0:
            raise ValueError("camera dimensions must be positive")
        self.camera_name, self.camera_width, self.camera_height = camera_name, int(width), int(height)
        self._backend = None
        self._renderer = None
        self._control_sample_callback = None
        self._capture_callback = None
        self._capture_interval = self.dt
        self._next_capture_time = 0.
        self._capture_frame_index = -1
        self._native_fault = None
        self._native_ready = False
        self._native_initializing = False
        self._native_initial_depth_observation = None

    def _configure_motion_ik(self, ik: Any) -> Any:
        """Apply one frontend IK configuration before reset and public checks."""
        return ik

    def initialize_native(self, xml: str, *, tool: FingerTool | AdhesionTool,
                          initial_arm_q: Sequence[float], object_bodies: Mapping[str, str],
                          joint_names: Sequence[str] = ARM_JOINT_NAMES, site_name: str = "grip_site",
                          ready_pose: tuple[Any, Any] | None = None) -> None:
        """Transactional reset; keep recorder subscriptions across episodes."""
        # A rejected reset must never expose the prior episode's receipt.
        self._policy_max_penetration_m = 0.
        self._policy_penetration_complete = True
        self._native_initial_depth_observation = None
        self._native_last_depth_observation = None
        subscriptions = (self._control_sample_callback, self._capture_callback, self._capture_interval)
        try:
            self.close()
            self._native_initializing = True
            self._initialize_native_impl(xml, tool=tool, initial_arm_q=initial_arm_q,
                object_bodies=object_bodies, joint_names=joint_names, site_name=site_name,
                ready_pose=ready_pose)
            self._native_ready = True
        except Exception:
            try:
                self.close()
            except Exception:
                pass  # Preserve the reset error; close invalidates state even on cleanup failure.
            raise
        finally:
            self._native_initializing = False
            self._control_sample_callback, self._capture_callback, self._capture_interval = subscriptions

    def _native_ik_solver(self):
        """Family specialization for scratch reset/public IK; dynamics stay native."""
        from vifbench.motion import IKSolver
        return IKSolver(self)

    def _native_additional_arm_torque(self):
        """Optional physical load feedforward, within the same motor limits."""
        return None

    def _initialize_native_impl(self, xml: str, *, tool: FingerTool | AdhesionTool,
                          initial_arm_q: Sequence[float], object_bodies: Mapping[str, str],
                          joint_names: Sequence[str], site_name: str,
                          ready_pose: tuple[Any, Any] | None) -> None:
        """Compile/reset a physical model; direct qpos writes end at reset.

        ``ready_pose`` optionally solves scratch IK before choosing the reset
        configuration. It is not an executed motion or a mission target.
        """
        import mujoco
        from robosuite.utils.binding_utils import MjSim
        from robosuite.controllers.parts.arm.osc import OperationalSpaceController
        from .planned_setpoint import PlannedSetpoint

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(xml)
        # This binds XML text only. Collectors also bind external assets,
        # installed backend bytes and dependency versions for a reported run.
        self.model_xml_sha256 = hashlib.sha256(xml.encode()).hexdigest()
        m = self.model
        if not math.isclose(float(m.opt.timestep), .002, abs_tol=1e-12, rel_tol=0.):
            raise ValueError("native Panda physics fixes timestep at 2 ms")
        disabled = int(m.opt.disableflags)
        required = (mujoco.mjtDisableBit.mjDSBL_GRAVITY, mujoco.mjtDisableBit.mjDSBL_CONTACT,
                    mujoco.mjtDisableBit.mjDSBL_CONSTRAINT, mujoco.mjtDisableBit.mjDSBL_ACTUATION,
                    mujoco.mjtDisableBit.mjDSBL_LIMIT)
        if (not np.array_equal(m.opt.gravity, [0., 0., -9.81]) or m.nmocap
                or any(disabled & int(flag) for flag in required) or np.any(m.body_gravcomp != 0)):
            raise ValueError("native furniture needs real gravity and no mocap bodies")
        self._validate_native_equalities(m)
        self.sim = MjSim(m)
        self.data = self.sim.data._data
        self._native_tool = tool
        self._native_joints = np.array([m.joint(name).id for name in joint_names], dtype=int)
        if (len(self._native_joints) != 7 or len(set(self._native_joints)) != 7
                or any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or not m.jnt_limited[j]
                       for j in self._native_joints)):
            raise ValueError("native arm must have seven hinge joints")
        self._native_qids = m.jnt_qposadr[self._native_joints].copy()
        self._native_vids = m.jnt_dofadr[self._native_joints].copy()
        self._native_ranges = m.jnt_range[self._native_joints].copy()
        self._native_site = m.site(site_name).id
        self._native_arm_actuators = np.array([m.actuator(f"arm_motor{i}").id for i in range(1, 8)])
        for joint, actuator, force in zip(self._native_joints, self._native_arm_actuators, ARM_TORQUE_LIMITS):
            if (int(m.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                    or int(m.actuator_trnid[actuator, 0]) != joint
                    or not np.array_equal(m.actuator_gear[actuator], [1., 0., 0., 0., 0., 0.])
                    or not m.actuator_ctrllimited[actuator]
                    or not m.actuator_forcelimited[actuator]
                    or int(m.actuator_gaintype[actuator]) != int(mujoco.mjtGain.mjGAIN_FIXED)
                    or int(m.actuator_biastype[actuator]) != int(mujoco.mjtBias.mjBIAS_NONE)
                    or m.actuator_gainprm[actuator, 0] != 1.
                    or not (m.actuator_ctrlrange[actuator, 0] <= 0 <= m.actuator_ctrlrange[actuator, 1])
                    or not (m.actuator_forcerange[actuator, 0] <= 0 <= m.actuator_forcerange[actuator, 1])
                    or np.max(np.abs(m.actuator_ctrlrange[actuator])) > force
                    or np.max(np.abs(m.actuator_forcerange[actuator])) > force):
                raise ValueError("invalid native Panda torque actuator")
        for actuator in range(m.nu):
            if (int(m.actuator_trntype[actuator]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                    and int(m.actuator_trnid[actuator, 0]) in self._native_joints
                    and actuator not in self._native_arm_actuators):
                raise ValueError("extra arm actuator would bypass the Panda torque limits")
        q = np.asarray(initial_arm_q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all() or np.any(q < self._native_ranges[:, 0]) or np.any(q > self._native_ranges[:, 1]):
            raise ValueError("invalid native reset posture")
        # Fixed hardware/scene initialization configuration, never a changing
        # current-q or task-target posture. Shared online and offline IK copy
        # the same immutable authored reference for this model instance.
        self._motion_ready_arm_q = tuple(float(value) for value in q)
        self.data.qpos[self._native_qids] = q
        self._obj_body_ids = {str(key): m.body(name).id for key, name in object_bodies.items()}
        self._native_object_geoms = {}
        for name, body in self._obj_body_ids.items():
            if body == 0:
                raise ValueError("registered objects need named non-world bodies")
            welded = int(m.body_weldid[body])
            # Registered aliases of a free rigid object share its physical
            # root. Fixed fixtures must remain separate from the world weld.
            if (welded and m.body_jntnum[welded] == 1
                    and int(m.jnt_type[int(m.body_jntadr[welded])]) == int(mujoco.mjtJoint.mjJNT_FREE)):
                body = welded
            descendants = {body}
            for candidate in range(body + 1, m.nbody):
                if int(m.body_parentid[candidate]) in descendants:
                    descendants.add(candidate)
            self._native_object_geoms[name] = frozenset(g for g in range(m.ngeom)
                if int(m.geom_bodyid[g]) in descendants)
        self._native_adhesion_tool = None
        self._native_aux_on = False
        self._native_last_aux = -1.
        if isinstance(tool, FingerTool):
            self._native_finger_joints = np.array([m.joint(name).id for name in tool.joint_names])
            self._native_finger_qids = m.jnt_qposadr[self._native_finger_joints].copy()
            self._native_aux_actuators = np.array([m.actuator(name).id for name in tool.actuator_names])
            self._native_finger_goal = np.asarray(tool.open_positions, dtype=float).copy()
            for joint, opened, closed in zip(self._native_finger_joints, tool.open_positions, tool.closed_positions):
                ancestor = int(m.jnt_bodyid[joint])
                arm_bodies = set(int(m.jnt_bodyid[j]) for j in self._native_joints)
                while ancestor and ancestor not in arm_bodies:
                    ancestor = int(m.body_parentid[ancestor])
                if ancestor not in arm_bodies:
                    raise ValueError("finger hardware must descend from the controlled Panda arm")
                if (int(m.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_SLIDE) or not m.jnt_limited[joint]
                        or not (m.jnt_range[joint, 0] <= min(opened, closed) < max(opened, closed) <= m.jnt_range[joint, 1])):
                    raise ValueError("finger stroke must lie within its model joint range")
            self.data.qpos[self._native_finger_qids] = self._native_finger_goal
            self.data.ctrl[self._native_aux_actuators] = self._native_finger_goal
            sides = []
            for joint, actuator, prefix in zip(self._native_finger_joints, self._native_aux_actuators, tool.contact_prefixes):
                if (int(m.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT)
                        or int(m.actuator_trnid[actuator, 0]) != joint
                        or not m.actuator_forcelimited[actuator] or not m.actuator_ctrllimited[actuator]
                        or not np.array_equal(m.actuator_gear[actuator], [1., 0., 0., 0., 0., 0.])
                        or int(m.actuator_gaintype[actuator]) != int(mujoco.mjtGain.mjGAIN_FIXED)
                        or int(m.actuator_biastype[actuator]) != int(mujoco.mjtBias.mjBIAS_AFFINE)
                        or m.actuator_gainprm[actuator, 0] != tool.position_gain
                        or m.actuator_biasprm[actuator, 0] != 0.
                        or m.actuator_biasprm[actuator, 1] != -tool.position_gain
                        or m.actuator_biasprm[actuator, 2] != 0.
                        or not (m.actuator_forcerange[actuator, 0] < 0 < m.actuator_forcerange[actuator, 1])
                        or not np.array_equal(m.actuator_ctrlrange[actuator], sorted((
                            tool.open_positions[len(sides)], tool.closed_positions[len(sides)])))
                        or np.max(np.abs(m.actuator_forcerange[actuator])) > tool.force_limit_N):
                    raise ValueError("invalid force-limited native finger actuator")
                found = frozenset(g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(prefix)
                    and (m.geom_contype[g] or m.geom_conaffinity[g]))
                if not found:
                    raise ValueError(f"no physical contact geoms for finger prefix {prefix}")
                for geom in found:
                    body = int(m.geom_bodyid[geom])
                    while body and body != int(m.jnt_bodyid[joint]):
                        body = int(m.body_parentid[body])
                    if body != int(m.jnt_bodyid[joint]):
                        raise ValueError("finger contact prefix includes non-finger geometry")
                sides.append(found)
            self._native_contact_sides = tuple(sides)
        else:
            actuator = m.actuator(tool.actuator_name).id
            body = m.body(tool.body_name).id
            ancestor = body
            arm_bodies = set(int(m.jnt_bodyid[j]) for j in self._native_joints)
            while ancestor and ancestor not in arm_bodies:
                ancestor = int(m.body_parentid[ancestor])
            if ancestor not in arm_bodies:
                raise ValueError("adhesion hardware must descend from the controlled Panda arm")
            geoms = frozenset(m.geom(name).id for name in tool.geom_names)
            actual_geoms = frozenset(g for g in range(m.ngeom) if m.geom_bodyid[g] == body
                                     and (m.geom_contype[g] or m.geom_conaffinity[g]))
            if (int(m.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_BODY)
                    or int(m.actuator_trnid[actuator, 0]) != body
                    or not np.array_equal(m.actuator_ctrlrange[actuator], [0., 1.])
                    or not m.actuator_ctrllimited[actuator]
                    or int(m.actuator_gaintype[actuator]) != int(mujoco.mjtGain.mjGAIN_FIXED)
                    or int(m.actuator_biastype[actuator]) != int(mujoco.mjtBias.mjBIAS_NONE)
                    or not np.array_equal(m.actuator_gear[actuator], [1., 0., 0., 0., 0., 0.])
                    or (m.actuator_forcelimited[actuator] and not (
                        m.actuator_forcerange[actuator, 0] <= 0 and m.actuator_forcerange[actuator, 1] >= tool.gain_N))
                    or m.actuator_gainprm[actuator, 0] != tool.gain_N
                    or geoms != actual_geoms
                    or any(m.geom_bodyid[g] != body or m.geom_gap[g] != 0 or m.geom_margin[g] != 0
                           or not (m.geom_contype[g] or m.geom_conaffinity[g]) for g in geoms)):
                raise ValueError("adhesion must target declared contacting tool body with zero gap/margin")
            self._native_aux_actuators = np.array([actuator])
            self._native_contact_sides = (geoms,)
            self._native_adhesion_tool = NativeAdhesionToolIds(id(m), actuator, body, geoms)
            self.data.ctrl[actuator] = 0.
        if set(range(m.nu)) != set(map(int, self._native_arm_actuators)) | set(map(int, self._native_aux_actuators)):
            raise ValueError("native plant owns all actuators; extra machinery needs a dedicated plant")
        if any(int(value) != int(mujoco.mjtDyn.mjDYN_NONE) for value in m.actuator_dyntype):
            raise ValueError("native direct actuators must have stateless activation dynamics")
        disabled_groups = int(getattr(m.opt, "disableactuator", 0))
        if any(disabled_groups & (1 << int(group)) for group in m.actuator_group):
            raise ValueError("native arm/tool actuator groups must be enabled")
        self.sim.forward()
        # Classify all native descendants by actual joints; include the fixed
        # Panda base among owned geoms without declaring scene geoms as robot.
        robot_bodies = set()
        moving_roots = set(int(m.jnt_bodyid[j]) for j in self._native_joints)
        for body in range(1, m.nbody):
            ancestor = body
            while ancestor:
                if ancestor in moving_roots:
                    robot_bodies.add(body); break
                ancestor = int(m.body_parentid[ancestor])
        fixed_ancestor = int(m.body_parentid[int(m.jnt_bodyid[self._native_joints[0]])])
        while fixed_ancestor:
            robot_bodies.add(fixed_ancestor)
            fixed_ancestor = int(m.body_parentid[fixed_ancestor])
        owned = []
        for geom in range(m.ngeom):
            if int(m.geom_bodyid[geom]) in robot_bodies and (m.geom_contype[geom] or m.geom_conaffinity[geom]):
                name = m.geom(geom).name
                if not name:
                    raise ValueError("physical robot geoms need names for fixed-base collision ownership")
                owned.append(name)
        robot = SimpleNamespace(robot_model=SimpleNamespace(contact_geoms=owned))
        self._backend = SimpleNamespace(sim=self.sim, robots=[robot], action_dim=7,
            vif_fingertip_geom_ids=set().union(*self._native_contact_sides))
        reset_rotation = None
        if ready_pose is not None:
            ik = self._configure_motion_ik(self._native_ik_solver())
            reset_rotation = (ik.forward(q)[1] if ready_pose[1] is None
                              else np.asarray(ready_pose[1],float).copy())
            solved = ik.solve(ready_pose[0], reset_rotation, seed=q, collision=False,
                self_collision=True, converged_posture=True).q
            if not ik.clearance(solved)[0]:
                raise ValueError("reset ready IK does not have nominal collision clearance")
            self.data.qpos[self._native_qids] = solved
            self.sim.forward()
        limits = np.asarray(ARM_TORQUE_LIMITS)
        self.controller = OperationalSpaceController(self.sim, ref_name=site_name,
            joint_indexes={"joints": self._native_joints, "qpos": self._native_qids, "qvel": self._native_vids},
            actuator_range=(-limits, limits), kp=300, input_ref_frame="world", lite_physics=False,
            uncouple_pos_ori=False,
            naming_prefix="", part_name="right")
        self.controller.reset_goal(goal_update_mode="achieved")
        robot.part_controllers = {"right": self.controller}
        self._osc_translation_output_max = self.controller.output_max[:3].copy()
        self._orientation_output_max = self.controller.output_max[3:6].copy()
        self._motion_setpoint = PlannedSetpoint(self)
        public = self._motion_setpoint
        # Native reset publishes a usable canonical reference before the first
        # observation/action. No physics step or post-reset q write is needed.
        # An explicit reset pose remains the command reference; its tiny soft
        # IK residual is not silently reinterpreted as a different target.
        if ready_pose is not None:
            public.pos=np.asarray(ready_pose[0],float).copy()
            public.rot=reset_rotation.copy()
        public.ik=self._configure_motion_ik(self._native_ik_solver())
        initial_q=public.ik.current_q()
        initial=public.ik.solve(public.pos,public.rot,seed=initial_q,collision=False,
            self_collision=True,converged_posture=True)
        correspondence=float(np.max(np.abs(initial.q-initial_q)))
        if correspondence>.0001:
            raise MotionPlanningError("native reset posture is not a fixed point of its declared ready inverse")
        public.posture_q=initial.q.copy()
        public._posture_previous_valid_q=initial.q.copy()
        public._posture_elapsed=0.
        public.posture_velocity=np.zeros(7)
        public.posture_target_velocity=np.zeros(7)
        public.posture_acceleration=np.zeros(7)
        self._native_initial_posture = {"declared_ready_q":list(self._motion_ready_arm_q),
            "public_actual_correspondence_rad":correspondence,
            "position_error_m":initial.position_error,"rotation_error_rad":initial.rotation_error}
        self._native_clock_origin = float(self.data.time)
        self._sim_time = 0.
        self._native_fault = None
        m = self.model
        self._native_movable_geoms = frozenset(g for g in range(m.ngeom)
            if int(m.body_weldid[int(m.geom_bodyid[g])])
            and not (m.body(int(m.geom_bodyid[g])).name or '').startswith(('robot0_', 'gripper0_', 'mount0_')))
        self._native_last_finger_contact = float(self.data.time)
        self._native_contacts = ()
        self._native_last_tick = None
        self._native_peak_penetration_m = 0.
        self._native_peak_geometric_penetration_m = 0.
        self._native_peak_conservative_penetration_m = 0.
        self._native_geometry_checked_contact_observations = 0
        self._native_geometry_unavailable_contact_observations = 0
        self._native_depth_observations = 0
        self._native_depth_phase_counts = {}
        self._native_geometry_complete = True
        self._native_last_depth_observation = None
        self._motion_substep_max_contact_depth_m = 0.
        self._motion_substep_observed_steps = 0
        self._reset_tick_contact_depths()
        self._motion_plans = []
        self._motion_failed_plans = []
        self._motion_failed_executions = []
        self._motion_disturbance_serial = 0
        self._native_last_arm_torque = np.zeros(7)
        self._native_scene_option = mujoco.MjvOption()
        self._native_scene_option.geomgroup[0] = 0
        self._native_scene_option.sitegroup[:] = 0
        self._next_capture_time = 0.
        self._capture_frame_index = -1
        try:
            self._observe_contacts("initial", notify=False)
        finally:
            if self._native_last_depth_observation is not None:
                self._native_initial_depth_observation = self._native_last_depth_observation.copy()

    def _validate_native_equalities(self, model) -> None:
        """Default forbids attachments; a frontend may validate static detents.

        Overrides must reject robot/object attachments. This permits passive
        switched object-to-static-fixture latches, never carried cargo.
        """
        if model.neq:
            raise ValueError("this native plant requires joint-based fixtures without equality attachments")

    def _require_native(self, *, allow_initializing: bool = False) -> None:
        if self._backend is None or not (self._native_ready or (allow_initializing and self._native_initializing)):
            raise RuntimeError("native Panda needs reset before use")

    def _arm_kinematics(self):
        self._require_native(allow_initializing=True)
        return (self.model, self._mj.MjData(self.model), self._native_qids, self._native_vids,
                self._native_ranges.copy(), self._native_site)

    def _eef_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._native_site].copy()

    def _eef_matrix(self) -> np.ndarray:
        return self.data.site_xmat[self._native_site].reshape(3, 3).copy()

    def _pose_hold_active(self) -> bool:
        return False

    def _contact_sides(self, object_id: str) -> set[str]:
        owned = self._native_object_geoms[object_id]
        result = set()
        labels = ("1", "2") if isinstance(self._native_tool, FingerTool) else ("cup",)
        for contact in self._native_contacts:
            if not contact.active or contact.distance_m > 1e-9:
                continue
            if isinstance(self._native_tool, FingerTool) and contact.force_torque_contact_frame[0] <= 1e-9:
                continue
            for a, b in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                if b not in owned:
                    continue
                for label, geoms in zip(labels, self._native_contact_sides):
                    if a in geoms:
                        result.add(label)
        return result

    def _note_finger_contacts(self, sample: NativeContactSample) -> None:
        """Release evidence: the last physics tick a finger touched any movable object."""
        movable = self._native_movable_geoms
        for contact in sample.contacts:
            if not contact.active or contact.distance_m > 1e-9 or contact.force_torque_contact_frame[0] <= 1e-9:
                continue
            for a, b in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                if b in movable and any(a in geoms for geoms in self._native_contact_sides):
                    self._native_last_finger_contact = float(sample.time)
                    return

    def finger_free_seconds(self) -> float:
        return float(self.data.time) - self._native_last_finger_contact

    def _on_native_contacts(self, sample: NativeContactSample) -> None:
        """Frontend hook: derive events from actual contacts, never command targets."""

    def _on_control_complete(self, action: np.ndarray) -> None:
        """Frontend hook for actual final state and semantic trajectory storage."""

    def _reset_tick_contact_depths(self) -> None:
        self._native_tick_native_peak_m = 0.
        self._native_tick_geometric_peak_m = 0.
        self._native_tick_conservative_peak_m = 0.
        self._native_tick_geometry_checked_contacts = 0
        self._native_tick_geometry_unavailable_contacts = 0
        self._native_tick_geometry_complete = True
        self._native_tick_depth_phase_counts = {}

    def _native_physical_error(self, message, *, diagnostics=None, native_depth_available=True):
        """Attach only this attempt's observations to a typed physical fault."""
        error = NativePhysicalActionError(message, diagnostics={} if diagnostics is None else diagnostics)
        observed = bool(self._native_tick_depth_phase_counts)
        native_complete = observed and native_depth_available
        complete = native_complete and self._native_tick_geometry_complete
        error.native_contact_depth_m = self._native_tick_native_peak_m if native_complete else None
        error.native_contact_depth_complete = bool(native_complete)
        error.geometric_contact_depth_m = self._native_tick_geometric_peak_m if complete else None
        error.conservative_contact_depth_m = self._native_tick_conservative_peak_m if complete else None
        error.geometry_complete = bool(complete)
        error.native_union_contact_depth_m = error.native_contact_depth_m
        error.native_contact_depth_source = "native_plant_observed_phase_union" if native_complete else "unavailable"
        error.native_contact_depth_phases = list(self._native_tick_depth_phase_counts)
        error.contact_depth_phase = (self._native_last_depth_observation["phase"]
            if self._native_last_depth_observation is not None else "unobserved")
        error.native_observed_steps = self._motion_substep_observed_steps
        error.contact_depth_observed_substeps = self._motion_substep_observed_steps
        error.contact_depth_observation_phase_counts = self._native_tick_depth_phase_counts.copy()
        return self._contact_failure(error)

    def _publish_contact_depths(self, phase, native, geometric, conservative, checked, unavailable, complete):
        """Keep native history literal; the corrected public cap is separate."""
        conservative = max(conservative, native)
        self._track_policy_penetration(conservative, complete=complete)
        self._native_peak_penetration_m = max(self._native_peak_penetration_m, native)
        self._native_peak_geometric_penetration_m = max(self._native_peak_geometric_penetration_m, geometric)
        self._native_peak_conservative_penetration_m = max(self._native_peak_conservative_penetration_m, conservative)
        self._native_tick_native_peak_m = max(self._native_tick_native_peak_m, native)
        self._native_tick_geometric_peak_m = max(self._native_tick_geometric_peak_m, geometric)
        self._native_tick_conservative_peak_m = max(self._native_tick_conservative_peak_m, conservative)
        self._native_geometry_checked_contact_observations += checked
        self._native_geometry_unavailable_contact_observations += unavailable
        self._native_tick_geometry_checked_contacts += checked
        self._native_tick_geometry_unavailable_contacts += unavailable
        self._native_geometry_complete = self._native_geometry_complete and complete
        self._native_tick_geometry_complete = self._native_tick_geometry_complete and complete
        # None is the existing shared-validator unavailable-coverage dialect.
        # Keep finite known lower bounds separately, without advertising them
        # as a complete cap observation after any geometry failure.
        self._motion_substep_max_contact_depth_m = (self._native_tick_conservative_peak_m
            if self._native_tick_geometry_complete else None)
        self._native_depth_observations += 1
        self._native_depth_phase_counts[phase] = self._native_depth_phase_counts.get(phase, 0) + 1
        self._native_tick_depth_phase_counts[phase] = self._native_tick_depth_phase_counts.get(phase, 0) + 1
        self._native_last_depth_observation = dict(phase=phase, native_time=float(self.data.time),
            native_peak_m=native, geometric_peak_m=geometric, conservative_peak_m=conservative,
            geometry_checked_contacts=checked, geometry_unavailable_contacts=unavailable, geometry_complete=complete,
            contact_cap_within_limit=complete and conservative <= self.contact_limit_m + 1e-9)

    def _tick_contact_depth_info(self):
        return dict(peak_m=self._native_tick_native_peak_m,
            geometric_peak_m=self._native_tick_geometric_peak_m,
            conservative_peak_m=self._native_tick_conservative_peak_m,
            geometry_checked_contacts=self._native_tick_geometry_checked_contacts,
            geometry_unavailable_contacts=self._native_tick_geometry_unavailable_contacts,
            geometry_complete=self._native_tick_geometry_complete,
            depth_observation_phase_counts=self._native_tick_depth_phase_counts.copy())

    def _observe_contacts(self, phase: str, *, notify: bool) -> NativeContactSample:
        self._check_policy_physics(self.data)
        contacts = []
        # Geometry/poses stay fixed throughout this synchronous observation:
        # contactForce only reads them and no frontend hook runs in this loop.
        # Keep ordered pairs (SAT rounding can depend on operand order). V4's
        # non-box certification additionally selects a method from the native
        # distance, so it is evaluated separately for every contact. Never
        # retain this cache across raw/fresh calls.
        geometric_cache = {}
        peak, geometric_peak, conservative_peak, deepest = 0., 0., 0., None
        checked = unavailable = 0
        if (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                or not math.isfinite(float(self.data.time))):
            self._publish_contact_depths(phase, peak, geometric_peak, conservative_peak, checked, 1, False)
            raise self._native_physical_error("native physics produced nonfinite state",
                diagnostics={"phase": phase}, native_depth_available=False)
        ncon = int(self.data.ncon)
        if ncon == 0:
            self._publish_contact_depths(phase, 0., 0., 0., 0, 0, True)
            sample = NativeContactSample(float(self.data.time), .002 if notify else 0., (), 0., 0., 0., 0, 0, True, phase)
            if phase != "raw_step":
                self._native_contacts = ()
                self._note_finger_contacts(sample)
            if notify:
                self._on_native_contacts(sample)
            return sample
        # Preparation is read-only and never runs a fallback query. Invalid
        # rows are deferred to the original query below, after that contact's
        # force/position/frame validation and with the same prefix counters.
        # Both geometry queries are pure functions of the contact list, geom
        # poses and model geometry. A byte-identical repeat of those inputs
        # (raw_step after the previous after_forward) reuses their results.
        memo = getattr(self, "_native_geometry_memo", None)
        if memo is None or memo.model is not getattr(self.model, "_model", self.model):
            memo = self._native_geometry_memo = _GeometryMemo(self.model)
        fields = _contact_fields(self.data)
        pure = _memo_safe(
            contact_depth=_contact_depth,
            prepare_contact_normal_bounds=_prepare_contact_normal_bounds,
            ContactDepth=_ContactDepth,
        )
        extra = np.float64(self.contact_limit_m).tobytes() if pure else b""
        cached = memo.lookup(self.data, fields, extra) if pure else None
        if cached is None:
            if pure:
                normal_bounds = _prepare_contact_normal_bounds(self.model, self.data,
                    None, limit=self.contact_limit_m, fields=fields)
            else:
                from vifbench.motion.contact_depth import prepare_contact_normal_bounds
                normal_bounds = prepare_contact_normal_bounds(self.model, self.data,
                    self.data.contact[:ncon], limit=self.contact_limit_m)
            full_depths = {}
            if pure:
                memo.store(self.data, fields, (normal_bounds, full_depths), extra)
        else:
            normal_bounds, full_depths = cached
        rotation_checks = {}
        # Read every contact's fields once, in bulk: the same stored words the
        # per-contact MjContact wrappers would return, without building one
        # wrapper object per contact (that, and NumPy calls on 3-vectors, were
        # most of this loop's cost).
        geom1_ids, geom2_ids, dists, frames = fields
        bulk = self.data.contact[:ncon]
        positions = np.array(bulk.pos, dtype=np.float64).reshape(ncon, 3)
        active_rows = (np.array(bulk.efc_address, dtype=np.int64).reshape(ncon) >= 0).tolist()
        finite_rows = (np.isfinite(dists) & np.isfinite(positions).all(axis=1) & np.isfinite(frames).all(axis=1)).tolist()
        geom1_list, geom2_list, dist_list = geom1_ids.tolist(), geom2_ids.tolist(), dists.tolist()
        position_rows, normal_rows = positions.tolist(), frames[:, :3].tolist()
        geom_type = self.model.geom_type
        box_type = getattr(self, "_native_box_type", None)
        if box_type is None:
            box_type = self._native_box_type = int(self._mj.mjtGeom.mjGEOM_BOX)
        ngeom = self.model.ngeom
        force = getattr(self, "_native_force_buf", None)
        if force is None:
            force = self._native_force_buf = np.empty(6, dtype=np.float64)
        contact_force_fn = self._mj.mj_contactForce
        native_force_unpatched = contact_force_fn is _orig_mj_contact_force(self._mj)
        isfinite = math.isfinite
        zero_force = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        contact_depth_fn = _contact_depth if pure else None
        if not pure:
            from vifbench.motion.contact_depth import contact_depth as contact_depth_fn

        def finite(depth):
            if pure:
                return isfinite(depth[0]) and isfinite(depth[1]) and isfinite(depth[2])
            return np.isfinite(depth).all()

        for index in range(ncon):
            is_active = active_rows[index]
            if is_active or not native_force_unpatched:
                force[:] = 0.0
                contact_force_fn(self.model, self.data, index, force)
                f0, f1, f2, f3, f4, f5 = (
                    float(force[0]), float(force[1]), float(force[2]),
                    float(force[3]), float(force[4]), float(force[5]),
                )
                force_ok = (isfinite(f0) and isfinite(f1) and isfinite(f2)
                            and isfinite(f3) and isfinite(f4) and isfinite(f5))
                force_tuple = (f0, f1, f2, f3, f4, f5)
            else:
                force_ok = True
                force_tuple = zero_force
            if not finite_rows[index] or not force_ok:
                self._publish_contact_depths(phase, peak, geometric_peak, conservative_peak, checked, 1, False)
                raise self._native_physical_error("native physics produced nonfinite contact",
                    diagnostics={"phase": phase}, native_depth_available=False)
            distance = dist_list[index]
            a, b = geom1_list[index], geom2_list[index]
            valid_pair = 0 <= a < ngeom and 0 <= b < ngeom
            box_pair = valid_pair and int(geom_type[a]) == box_type and int(geom_type[b]) == box_type
            pair_key = (a, b)
            bound = geometric_cache.get(pair_key) if box_pair else None
            if bound is None:
                depth = normal_bounds[index]
                if depth is None:
                    depth = full_depths.get(index)
                    if depth is None:
                        depth = full_depths[index] = (contact_depth_fn(self.model, self.data,
                            _ContactRecord(a, b, dists[index], frames[index]), rotation_checks=rotation_checks)
                            if pure else contact_depth_fn(self.model, self.data, self.data.contact[index]))
                    method = "support_axes_v4"
                else:
                    method = "contact_normal_support_bound"
                if box_pair and depth.geometry_checked and finite(depth):
                    geometric_cache[pair_key] = (depth.geometric_depth_m, method)
            else:
                # Preserve every contact's own native depth/force/position,
                # active flag and observation count. Only pure geometry repeats.
                native = max(0., -distance)
                bound, method = bound
                depth = _ContactDepth(native, bound, max(native, bound), True)
            peak = max(peak, max(0., -distance))
            if self.contact_mode is ContactMode.POLICY_EVALUATION and not finite(depth):
                self._publish_contact_depths(phase, peak, geometric_peak, conservative_peak, checked, 1, False)
                raise self._native_physical_error('native physics produced nonfinite contact geometry',
                    diagnostics={'phase': phase}, native_depth_available=False)
            if self.contact_mode is ContactMode.POLICY_EVALUATION and not depth.geometry_checked:
                unavailable += 1
                if depth.depth_m > conservative_peak:
                    conservative_peak, deepest = depth.depth_m, (a, b)
                contacts.append(NativeContact(a, b, distance,
                    tuple(position_rows[index]), tuple(normal_rows[index]), force_tuple, is_active,
                    depth.geometric_depth_m, depth.depth_m, False, 'uncertified_contact_depth'))
                continue
            if not depth.geometry_checked or not finite(depth):
                unavailable += 1
                continue
            checked += 1
            geometric_peak = max(geometric_peak, depth.geometric_depth_m)
            if depth.depth_m > conservative_peak:
                conservative_peak, deepest = depth.depth_m, (a, b)
            contacts.append(NativeContact(a, b, distance,
                tuple(position_rows[index]), tuple(normal_rows[index]), force_tuple, is_active,
                depth.geometric_depth_m, depth.depth_m, depth.geometry_checked, method))
        self._publish_contact_depths(phase, peak, geometric_peak, conservative_peak, checked, unavailable, unavailable == 0)
        if unavailable and self.contact_mode is ContactMode.STRICT:
            raise self._native_physical_error("native geometric contact cap could not be certified",
                diagnostics={"phase": phase, "native_peak_m": peak,
                    "known_conservative_peak_m": max(peak, conservative_peak),
                    "geometry_checked": False, "geometry_checked_contacts": checked,
                    "geometry_unavailable_contacts": unavailable, "native_time": float(self.data.time)})
        sample = NativeContactSample(float(self.data.time), .002 if notify else 0., tuple(contacts), peak,
            geometric_peak, conservative_peak, checked, unavailable,
            unavailable == 0 if self.contact_mode is ContactMode.POLICY_EVALUATION else True, phase)
        if conservative_peak > self.contact_limit_m + 1e-9:
            names = [self.model.geom(g).name or f"geom{g}" for g in deepest] if deepest else []
            raise self._native_physical_error(f"native geometric {self.contact_limit_m * 1000:g} mm cap exceeded at {sample.time:.6f}s: {conservative_peak:.9f} m {names}",
                diagnostics={"phase": phase, "native_peak_m": peak, "geometric_peak_m": geometric_peak,
                    "conservative_peak_m": conservative_peak,
                    "geometry_checked": unavailable == 0 if self.contact_mode is ContactMode.POLICY_EVALUATION else True,
                    "pair": names, "native_time": sample.time})
        if phase != "raw_step":
            self._native_contacts = sample.contacts
            self._note_finger_contacts(sample)
        if notify:
            self._on_native_contacts(sample)
        return sample

    def _update_aux_command(self, value: float) -> None:
        self._native_last_aux = value
        previous = self._native_aux_on
        # uniform Tabletop tool channel: a[6] is the desired tool state
        # in [-1, 1] (> 0 closed/on, <= 0 open/off; no hold token).
        self._native_aux_on = bool(value > 0.0)
        if isinstance(self._native_tool, FingerTool):
            if self._native_aux_on != previous:
                self._native_finger_goal = self.data.qpos[self._native_finger_qids].copy()
        else:
            self.data.ctrl[self._native_aux_actuators[0]] = float(self._native_aux_on)

    def _apply_osc_action(self, action: Any, record_samples: bool = True) -> dict[str, Any]:
        self._require_native()
        if self._native_fault is not None:
            raise RuntimeError("native physical tick previously failed; reset is required")
        vector = np.asarray(action, dtype=np.float32)
        if vector.shape != (7,) or not np.isfinite(vector).all() or abs(float(vector[6])) > 1:
            raise ValueError("public OSC action needs seven finite values and auxiliary in [-1,1]")
        before = self._eef_pos()
        self._motion_substep_max_contact_depth_m = 0.
        self._motion_substep_observed_steps = 0
        self._reset_tick_contact_depths()
        self._native_last_tick = {"action": vector.tolist(), "native_time_before": float(self.data.time), "completed": False}
        try:
            # Admission reads the same cached contact witnesses used by the
            # shared setpoint guard. Reject unavailable physical geometry
            # before command memory or controller references can change.
            self._observe_contacts("before_control", notify=False)
            self._update_aux_command(float(vector[6]))
            command = self._motion_setpoint.command(vector, 7)
            self.controller.set_goal(command[:6])
            for _ in range(25):
                if isinstance(self._native_tool, FingerTool):
                    tool = self._native_tool
                    desired = np.asarray(tool.closed_positions if self._native_aux_on else tool.open_positions)
                    self._native_finger_goal += np.clip(desired - self._native_finger_goal,
                        -tool.speed_m_s * .002, tool.speed_m_s * .002)
                    self.data.ctrl[self._native_aux_actuators] = self._native_finger_goal
                self.controller.update(force=True)
                torque = np.asarray(self.controller.run_controller(), dtype=float)
                if torque.shape != (7,):
                    raise RuntimeError("native OSC returned an invalid torque shape")
                additional=self._native_additional_arm_torque()
                if additional is not None:
                    additional=np.asarray(additional,dtype=float)
                    if additional.shape!=(7,) or not np.isfinite(additional).all():
                        raise self._native_physical_error('invalid additional arm torque')
                    torque=torque+additional
                if not np.isfinite(torque).all():
                    raise self._native_physical_error("native OSC returned nonfinite torque")
                self._native_last_arm_torque = torque.copy()
                self.data.ctrl[self._native_arm_actuators] = np.clip(torque, -np.asarray(ARM_TORQUE_LIMITS), ARM_TORQUE_LIMITS)
                self._mj.mj_step(self.model, self.data)
                self._sim_time = float(self.data.time) - self._native_clock_origin
                self._motion_substep_observed_steps += 1
                # Raw contacts belong to the preceding dynamics evaluation;
                # refresh geometry before emitting timestamped frontend events.
                self._observe_contacts("raw_step", notify=False)
                self._mj.mj_forward(self.model, self.data)
                self._observe_contacts("after_forward", notify=True)
            self._sim_time = float(self.data.time) - self._native_clock_origin
            tool_step = float(np.linalg.norm(self._eef_pos() - before))
            if tool_step > self.max_ee_step + 1e-9:
                raise self._native_physical_error("public native Panda exceeded 50 mm tool step",
                    diagnostics={"tool_step_m": tool_step, "max_ee_step_m": self.max_ee_step})
            self._native_last_tick.update(completed=True, native_time_after=float(self.data.time),
                substeps=self._motion_substep_observed_steps, **self._tick_contact_depth_info())
            self._on_control_complete(vector.copy())
        except Exception as error:
            self._sim_time = float(self.data.time) - self._native_clock_origin
            self._native_fault = str(error)
            self._native_last_tick.update(error=str(error), native_time_after=float(self.data.time),
                substeps=self._motion_substep_observed_steps, **self._tick_contact_depth_info())
            raise
        frame_index = None
        capture_error = None
        try:
            frame_index = self._maybe_capture()
        except Exception as error:
            capture_error = error
        try:
            if record_samples and self._control_sample_callback is not None:
                self._control_sample_callback({"timestamp": self._sim_time, "action": vector.copy(),
                    "state": self._control_state_vector(), "frame_index": frame_index,
                    "frame_error": None if capture_error is None else str(capture_error)})
            if capture_error is not None:
                raise capture_error
        except Exception as error:
            self._native_fault = str(error)
            self._native_last_tick["recording_error"] = str(error)
            raise
        return {"native_substeps": 25, "native_peak_m": self._native_tick_native_peak_m,
            **{key:value for key,value in self._tick_contact_depth_info().items() if key != "peak_m"}}

    def step(self, action: Mapping[str, Any]):
        if set(action) != {"osc"}:
            raise ValueError("native plant accepts public {'osc': seven values}; frontend owns semantic actions")
        info = self._apply_osc_action(action["osc"], record_samples=True)
        try:
            observation = self.policy_observation()
        except Exception as error:
            # Eager observation can fail after a complete physical tick and
            # recording callback. Preserve that completed tick and require a
            # reset, exactly as for a capture failure inside the choke point.
            self._native_fault = str(error)
            self._native_last_tick["recording_error"] = str(error)
            raise
        return observation, False, info

    def _control_state_vector(self) -> np.ndarray:
        self._require_native()
        quat = np.empty(4)
        self._mj.mju_mat2Quat(quat, self._eef_matrix().ravel())
        if isinstance(self._native_tool, FingerTool):
            aux = self.data.qpos[self._native_finger_qids].copy()
        else:
            aux = np.array([self.data.ctrl[self._native_aux_actuators[0]], float(self._native_aux_on)])
        return control_state_vector(self._eef_pos(), quat, aux).astype(np.float32)

    def policy_observation(self) -> dict[str, Any]:
        from .robot import LazyFrame
        self._require_native()
        model, physics = self.model, self.integration_state()
        render = lambda: self._render_state(model, physics)
        return {"image": LazyFrame(render) if self.lazy_policy_frames else render(),
                "state": self._control_state_vector().copy(),
                "action_contract": self.action_contract(),
                "command_memory": self.command_memory()}

    def action_contract(self) -> dict[str, Any]:
        """Public, target-free semantics for recording and policy compatibility."""
        from vifbench.action_contract import native_contract
        from .setpoint_guard import SETPOINT_WINDUP_M, SETPOINT_WINDUP_RAD
        self._require_native()
        return native_contract(translation_step=self._motion_setpoint.translation_step,
            rotation_step=self._motion_setpoint.rotation_step,
            translation_windup=SETPOINT_WINDUP_M, rotation_windup=SETPOINT_WINDUP_RAD,
            auxiliary="fingers" if isinstance(self._native_tool, FingerTool) else "adhesion")

    def command_memory(self) -> dict[str, Any]:
        """Causal public-command memory, including unrecorded reset warm ticks."""
        from vifbench.action_contract import MEMORY_ID,validate_command_memory
        self._require_native()
        return validate_command_memory({'schema':MEMORY_ID,
            'position':self._motion_setpoint.pos.tolist(),
            'rotation':self._motion_setpoint.rot.tolist(),
            'auxiliary_on':bool(self._native_aux_on)},self.action_contract())

    def replay_admission_state(self):
        return {'state':self._control_state_vector().tolist(),'command_memory':self.command_memory(),
            'native_time':float(self.data.time),'episode_time':float(self._sim_time)}

    def integration_state(self) -> np.ndarray:
        """MuJoCo's full integration state, including controls and warm start."""
        self._require_native()
        spec = self._mj.mjtState.mjSTATE_INTEGRATION
        result = np.empty(self._mj.mj_stateSize(self.model, spec))
        self._mj.mj_getState(self.model, self.data, result, spec)
        return result

    def public_memory_state(self) -> dict[str, Any]:
        """Observable replay memory; not an arbitrary restore/checkpoint API."""
        self._require_native()
        sp = self._motion_setpoint
        return {"aux_on": self._native_aux_on, "last_aux": self._native_last_aux,
            "finger_goal": self._native_finger_goal.copy() if isinstance(self._native_tool, FingerTool) else None,
            "position": sp.pos.copy(), "rotation": sp.rot.copy(),
            "posture_q": None if sp.posture_q is None else sp.posture_q.copy(),
            "posture_velocity": sp.posture_velocity.copy(),
            "previous_valid_posture": None if sp._posture_previous_valid_q is None else sp._posture_previous_valid_q.copy(),
            "posture_elapsed": float(sp._posture_elapsed), "grip_closing": bool(sp._grip_closing),
            "controller_goal_position": self.controller.goal_pos.copy(),
            "controller_goal_rotation": self.controller.goal_ori.copy(),
            "controller_posture_target": np.asarray(self.controller.initial_joint).copy(),
            "posture_acceleration": np.asarray(getattr(sp, "posture_acceleration", np.zeros(7))).copy(),
            "posture_target_velocity": np.asarray(getattr(sp, "posture_target_velocity", np.zeros(7))).copy(),
            "cartesian_velocity_memory": {name: None if getattr(self.controller, name) is None else np.asarray(getattr(self.controller, name)).copy()
                for name in ("_vif_cartesian_velocity", "_vif_effective_cartesian_velocity",
                             "_vif_nominal_position_goal", "_vif_nominal_cartesian_velocity")
                if hasattr(self.controller, name)}}

    def native_state(self) -> dict[str, Any]:
        """Actual physics state; family-specific occupancy/events belong elsewhere."""
        self._require_native()
        return {"native_time": float(self.data.time), "timestamp": self._sim_time,
            "qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(),
            "control_state": self._control_state_vector(), "integration_state": self.integration_state(),
            "public_memory": self.public_memory_state(),
            "objects": {name: {"body_id": body, "position": self.data.xpos[body].copy(),
                                 "quaternion_wxyz": self.data.xquat[body].copy()}
                        for name, body in sorted(self._obj_body_ids.items())},
            "native_contact_peak_m": self._native_peak_penetration_m,
            "last_control_native_peak_m": self._native_tick_native_peak_m,
            "geometric_contact_peak_m": self._native_peak_geometric_penetration_m,
            "geometric_depth_methods_available": ["contact_normal_support_bound", "support_axes_v4"],
            "conservative_contact_peak_m": self._native_peak_conservative_penetration_m,
            "last_control_geometric_peak_m": self._native_tick_geometric_peak_m,
            "last_control_conservative_peak_m": self._motion_substep_max_contact_depth_m,
            "geometry_complete": self._native_geometry_complete,
            "geometry_checked_contact_observations": self._native_geometry_checked_contact_observations,
            "geometry_unavailable_contact_observations": self._native_geometry_unavailable_contact_observations,
            "depth_observation_phase_counts": self._native_depth_phase_counts.copy(),
            "initial_depth_observation": self._native_initial_depth_observation.copy(),
            "last_control_observed_substeps": self._motion_substep_observed_steps}

    def set_control_sample_callback(self, callback: Callable | None) -> None:
        self._control_sample_callback = callback

    def set_frame_callback(self, callback: Callable | None, interval: float | None = None) -> None:
        if interval is not None and (not math.isfinite(interval) or interval < 0 or 0 < interval < self.dt):
            raise ValueError("capture interval must be zero or at least one 20 Hz control period")
        self._capture_callback = callback
        self._capture_interval = self.dt if interval is None else float(interval)
        self._next_capture_time = getattr(self, "_sim_time", 0.)
        self._capture_frame_index = -1

    def _maybe_capture(self) -> int | None:
        if self._capture_callback is None or self._sim_time + 1e-9 < self._next_capture_time:
            return None
        self._capture_callback(self._sim_time, self.render())
        self._capture_frame_index += 1
        if self._capture_interval == 0:
            self._next_capture_time = self._sim_time
        else:
            missed = max(1, math.floor((self._sim_time + 1e-9 - self._next_capture_time) / self._capture_interval) + 1)
            self._next_capture_time += missed * self._capture_interval
            if self._next_capture_time <= self._sim_time:
                self._next_capture_time = math.nextafter(self._sim_time, math.inf)
        return self._capture_frame_index

    def _render_state(self, model: Any, physics: np.ndarray) -> np.ndarray:
        scratch = self._mj.MjData(model)
        self._mj.mj_setState(model, scratch, physics, self._mj.mjtState.mjSTATE_INTEGRATION)
        self._mj.mj_forward(model, scratch)
        temporary = model is not getattr(self, "model", None) or self._backend is None
        renderer = (self._mj.Renderer(model, height=self.camera_height, width=self.camera_width) if temporary
                    else self._renderer)
        if renderer is None:
            renderer = self._mj.Renderer(model, height=self.camera_height, width=self.camera_width)
            self._renderer = renderer
        try:
            renderer.update_scene(scratch, camera=self.camera_name, scene_option=self._native_scene_option)
            return renderer.render().copy()
        finally:
            if temporary:
                renderer.close()

    def render(self) -> np.ndarray:
        self._require_native()
        return self._render_state(self.model, self.integration_state())

    def close(self) -> None:
        errors = []
        try:
            closer = getattr(getattr(self, "_motion_setpoint", None), "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as error:
                    errors.append(error)
            if getattr(self, "_renderer", None) is not None:
                try:
                    self._renderer.close()
                except Exception as error:
                    errors.append(error)
        finally:
            self._renderer = None
            self._backend = None
            self._motion_setpoint = None
            self._motion_planner_ik = None
            self._control_sample_callback = None
            self._capture_callback = None
            self._native_fault = None
            self._native_ready = False
            self._native_initializing = False
            for name in ("controller", "sim", "data", "model"):
                if hasattr(self, name):
                    setattr(self, name, None)
        if errors:
            raise errors[0]

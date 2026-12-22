"""Family-owned physical Panda execution. Objects have ordinary free joints.

The shared Panda/table/cozy-room builder is used with no old block assets.
Only arm joint torques and finger motor forces are commanded after reset.
There are no welds, mocap objects, pose writes, or collision masks for grasps.
"""

from __future__ import annotations
import copy
import hashlib
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.scene import Scene
from vifbench.envs.robot import TABLE_TOP_Z, build_robot_model_xml
from vifbench.envs.robot_observation import control_state_vector
from vifbench.envs.setpoint_guard import project, SETPOINT_WINDUP_RAD
from vifbench.envs.tabletop import Trajectory
from vifbench.envs.contact_mode import ContactGuard, ContactMode, PolicyPhysicsError
from . import design as d

DT = 0.05
PHYSICS_DT = 0.002
PARK = np.array([-0.05, -0.16, TABLE_TOP_Z + 0.24])
CONSTRUCTION_OPEN = 1.0 - 2.0 * 0.024 / 0.0305
POSTURE = np.array([-1.36, 0.94, 1.08, -2.52, -1.53, 2.35, 1.77])


def down(yaw=math.pi / 2):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])


def _str(values):
    return " ".join(format(float(v), ".12g") for v in values)


def _geom(parent, g, name, *, mass=None):
    size = np.array(g["size"], float)
    if g["type"] == "box":
        size /= 2
    attrs = dict(
        name=name,
        type=g["type"],
        size=_str(size),
        pos=_str(g["xyz"]),
        rgba=_str(g["rgba"]),
        friction="1.0 .005 .0001",
        solref=".010 1",
        solimp=".95 .99 .001",
        margin=".0001",
        gap="0",
        condim="6",
    )
    if g.get("visual"):
        attrs.update(contype="0", conaffinity="0", mass="0", group="1")
    else:
        attrs.update(contype="1", conaffinity="1", group="0")
    if mass is not None and not g.get("visual"):
        attrs["mass"] = str(mass)
    if "euler" in g:
        attrs["euler"] = _str(g["euler"])
    element = ET.SubElement(parent, "geom", **attrs)
    if not g.get("visual"):
        visual = dict(
            attrs,
            name=name + "_visual",
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )
        ET.SubElement(parent, "geom", **visual)
    return element


def model_xml(scene):
    empty = Scene(
        parts=[],
        table={
            k: copy.deepcopy(v)
            for k, v in scene.table.items()
            if k not in ("fixtures",)
        },
        camera=scene.camera,
        seed=scene.seed,
    )
    root = ET.fromstring(build_robot_model_xml(empty))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(
        timestep=str(PHYSICS_DT),
        integrator="implicitfast",
        solver="Newton",
        iterations="80",
        tolerance="1e-6",
        cone="elliptic",
    )
    world = root.find("worldbody")
    if scene.table["mission_type"] in ("bridge", "castle"):
        frame = world.find("geom[@name='vif_style_frame']")
        window = world.find("body[@name='vif_style_window']")
        if frame is not None and window is not None:
            # Reserve room for the glazed casing's perspective projection.
            # Move the complete authored picture, keeping its parts together.
            side = 1. if float(frame.get("pos").split()[0]) > float(window.get("pos").split()[0]) else -1.
            for geom in world.iter("geom"):
                if geom.get("name", "").startswith("vif_style_frame"):
                    position = list(map(float, geom.get("pos").split()))
                    position[0] += side * .04
                    geom.set("pos", _str(position))
    for i, g in enumerate(scene.table["fixtures"]):
        f = copy.deepcopy(g)
        f["xyz"][2] += TABLE_TOP_Z
        _geom(world, f, "fixture_" + (g.get("name") or str(i)))
    for spec, pose in scene.parts:
        body = ET.SubElement(
            world,
            "body",
            name="object_" + spec["id"],
            pos=_str([*pose["xy"], TABLE_TOP_Z + pose.get("z", 0)]),
            euler=_str([0, 0, pose["yaw"]]),
        )
        ET.SubElement(body, "freejoint", name="free_" + spec["id"])
        for i, g in enumerate(spec["geoms"]):
            _geom(body, g, f'object_{spec["id"]}_{i}', mass=0.035 if i == 0 else 0.001)
    # Tight contacts apply to fingers too; retain the shared Panda geometry.
    for g in root.iter("geom"):
        if g.get("name", "").startswith(
            ("robot0_", "gripper0_")
        ) and "collision" in g.get("name", ""):
            g.attrib.update(solref=".004 1", solimp=".98 .995 .0001")
        if g.get("name") == "table_collision":
            g.attrib.update(
                solref=".010 1", solimp=".95 .99 .001", condim="6", margin=".0001"
            )
        if "finger" in g.get("name", ""):
            g.attrib.update(
                friction="1.4 .005 .0001",
                solref=".004 1",
                solimp=".98 .995 .0001",
                condim="4",
                priority="2",
            )
        if scene.table["mission_type"] in ("bridge", "castle") and (
            g.get("name", "").startswith("object_") or g.get("name") == "table_collision"
        ):
            # Preserve the normal reference stiffness of (.010, 1) while
            # doubling its damping: timeconst*dampratio remains .010.
            # Finger priority keeps the existing grasp law. The softer
            # (.020, 1) diagnostic failed the unchanged penetration guard.
            g.set("solref", ".005 2")
    for a in root.find("actuator"):
        if "gripper" in a.get("name", ""):
            a.attrib.update(forcelimited="true", forcerange="-8 8")
            if scene.table["mission_type"] in ("bridge", "castle"):
                a.attrib.update(forcerange="-20 20")
                if a.tag == "position":
                    a.set("kp", "4000")
                else:
                    a.set("gainprm", "4000")
                    a.set("biasprm", "0 -4000 0")
    # The Panda hand has one coupled opening. These imported slide coordinates
    # have opposite signs, so the gear relation is q1 + q2 = 0. Payloads keep
    # ordinary free joints and are supported exclusively through contact.
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "joint",
        name="panda_finger_gear",
        joint1="gripper0_right_finger_joint1",
        joint2="gripper0_right_finger_joint2",
        polycoef="0 -1 0 0 0",
        solref=".005 1",
        solimp=".95 .99 .001",
    )
    return ET.tostring(root, encoding="unicode")


class BlockBuildEnv(ContactGuard):
    dt = DT
    control_freq = 20
    supports_osc = True
    public_observation_only = True
    _osc_translation_output_max = 1.0
    translation_gain = 1.0
    max_ee_step = 0.05
    open_steps = 16
    close_steps = 16
    lazy_policy_frames = True
    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("block_build",)
    osc_event_synthesis_contract = "block_build.physical_state.v1"

    def __init__(
        self, seed=0, camera_width=640, camera_height=512, *, enforce_budget=True
    ):
        self._enforce_budget = bool(enforce_budget)
        self.step_budget = None
        self.seed = int(seed)
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.model = None
        self.data = None
        self._renderer = None
        self._frame_callback = None
        self._control_callback = None
        self._box_collision_lease = None

    def configure_contact_mode(self, mode):
        if self._box_collision_lease is not None:
            raise RuntimeError("select contact mode before resetting the plant")
        super().configure_contact_mode(mode)

    def reset(self, scene):
        self.close()
        if scene.table.get("family") != "block_build":
            raise ValueError("BlockBuildEnv requires a settled block_build scene")
        self.solver_enabled = scene.table["mission_type"] in ("bridge", "castle")
        if self._enforce_budget:
            if self.solver_enabled:
                from .construction_budget import step_budget
                self.step_budget = step_budget(scene.table["mission_type"])
            else:
                from .budget import step_budget
                self.step_budget = step_budget(required=False)
        self._motion_setpoint = None
        self.scene = copy.deepcopy(scene)
        self.xml = model_xml(scene)
        self.model_assets = {}
        for asset in ET.fromstring(self.xml).find("asset"):
            if asset.get("file"):
                path = Path(asset.get("file"))
                self.model_assets[str(path)] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        from .collision import register_model, artifact_hashes
        self._box_collision_lease = register_model(self.model)
        self.model_assets.update(artifact_hashes())
        from vifbench.envs.render_style import apply_render_style

        apply_render_style(self.model)
        self.data = mujoco.MjData(self.model)
        if self.solver_enabled:
            from robosuite.utils.binding_utils import MjSim
            self._motion_sim = MjSim(self.model)
            self.data = self._motion_sim.data._data
        self.ikdata = mujoco.MjData(self.model)
        self._motion_depth_observer = None
        if self.solver_enabled:
            from .depth_observer import ConstructionDepthObserver
            self._motion_depth_observer = ConstructionDepthObserver(self.model)
        m = self.model
        self.arm_jids = np.array([m.joint(f"robot0_joint{i}").id for i in range(1, 8)])
        self.arm_q = m.jnt_qposadr[self.arm_jids]
        self.arm_v = m.jnt_dofadr[self.arm_jids]
        self.arm_act = np.array(
            [m.actuator(f"robot0_torq_j{i}").id for i in range(1, 8)]
        )
        self.finger_jids = np.array(
            [m.joint(f"gripper0_right_finger_joint{i}").id for i in (1, 2)]
        )
        self.finger_q = m.jnt_qposadr[self.finger_jids]
        self.finger_v = m.jnt_dofadr[self.finger_jids]
        self.finger_act = np.array(
            [i for i in range(m.nu) if "gripper" in m.actuator(i).name]
        )
        self.site = m.site("gripper0_right_grip_site").id
        self.objects = {
            spec["id"]: m.body("object_" + spec["id"]).id for spec, _ in scene.parts
        }
        self.specs = {p["id"]: p for p, _ in scene.parts}
        self._prepare_contact_labels()
        self._collecting_interval = False
        self.data.qpos[self.arm_q] = POSTURE
        self.data.qpos[self.finger_q] = [0.0305, -0.0305]
        mujoco.mj_forward(m, self.data)
        q = self._ik(PARK, down(), POSTURE, iterations=180)
        self.data.qpos[self.arm_q] = q
        self.data.qvel[:] = 0
        mujoco.mj_forward(m, self.data)
        self.pos = self.eef_pos.copy()
        self.rot = self.eef_rot.copy()
        self.grip = CONSTRUCTION_OPEN if self.solver_enabled else -1.0
        self.qref = q.copy()
        self._trajectory = Trajectory()
        self.frames = []
        self.step_count = 0
        self.missed_grasps = {}
        self._last_finger_impulses = None
        self.grasp_receipts = []
        self.failed_grasp_candidates = {}
        self.last_grasp_candidate = {}
        self.max_penetration = 0.0
        self.interval_penetration = 0.0
        self._policy_max_penetration_m = 0.0
        self._policy_penetration_complete = True
        self.worst_contact = None
        self.transit_speeds = []
        self.phase = "reset"
        # Passive gravity settling is part of reset; all initial object poses
        # are read back from physics before time zero is recorded.
        for _ in range(100):
            self._physics_step()
        mujoco.mj_forward(m, self.data)
        self._track_penetration()
        if self.solver_enabled:
            from .motion import initialize
            initialize(self)
        self.data.time = 0.0
        self.initial = self._frame()
        self.frames.append(copy.deepcopy(self.initial))
        return self.policy_observation()

    @property
    def eef_pos(self):
        return self.data.site_xpos[self.site].copy()

    @property
    def eef_rot(self):
        return self.data.site_xmat[self.site].reshape(3, 3).copy()

    def _ik(self, pos, rot, start, iterations=10):
        m = self.model
        v = self.arm_v
        q = self.arm_q
        data = self.ikdata
        data.qpos[:] = self.data.qpos
        data.qpos[q] = start
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for _ in range(iterations):
            mujoco.mj_kinematics(m, data)
            mujoco.mj_comPos(m, data)
            er = Rotation.from_matrix(
                rot @ data.site_xmat[self.site].reshape(3, 3).T
            ).as_rotvec()
            ep = np.asarray(pos) - data.site_xpos[self.site]
            err = np.r_[ep, er * 0.20]
            if np.linalg.norm(ep) < 0.00003 and np.linalg.norm(er) < 0.0002:
                break
            mujoco.mj_jacSite(m, data, jp, jr, self.site)
            J = np.vstack([jp[:, v], jr[:, v] * 0.20])
            delta = J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-6, err)
            delta *= min(1.0, 0.12 / max(np.linalg.norm(delta), 1e-12))
            data.qpos[q] = np.clip(
                data.qpos[q] + delta,
                m.jnt_range[self.arm_jids, 0] + 0.015,
                m.jnt_range[self.arm_jids, 1] - 0.015,
            )
        return data.qpos[q].copy()

    def _physics_step(self):
        m, data = self.model, self.data
        # Motor torques: joint-space PD plus gravity/Coriolis compensation.
        error = self.qref - data.qpos[self.arm_q]
        kp = np.array([800, 800, 650, 650, 220, 180, 100.0])
        kd = np.array([55, 55, 45, 45, 18, 15, 10.0])
        tau = kp * error - kd * data.qvel[self.arm_v] + data.qfrc_bias[self.arm_v]
        if getattr(self, "_motion_setpoint", None) is not None:
            from .motion import torque
            tau = torque(self)
        data.ctrl[self.arm_act] = np.clip(
            tau,
            m.actuator_ctrlrange[self.arm_act, 0],
            m.actuator_ctrlrange[self.arm_act, 1],
        )
        # Finger travel is symmetric, +q1 and -q2 open. Grip >0 closes.
        opening = 0.0305 * (1.0 - self.grip) / 2.0
        data.ctrl[self.finger_act] = [opening, -opening]
        mujoco.mj_step(m, data)
        self._check_policy_physics(data)
        self._track_penetration()
        if self._collecting_interval:
            self._capture_interval()

    def _track_penetration(self):
        m, data = self.model, self.data
        if data.ncon:
            depths = -data.contact.dist
            if not np.isfinite(depths).all():
                if self.contact_mode is ContactMode.POLICY_EVALUATION:
                    raise PolicyPhysicsError("non-finite raw contact distance")
                raise FloatingPointError("non-finite raw contact distance")
            peak = float(np.max(depths, initial=0.0))
            self.interval_penetration = max(self.interval_penetration, peak)
            if peak > self.max_penetration:
                self.max_penetration = peak
                ci = int(np.argmax(depths))
                c = data.contact[ci]
                self.worst_contact = (
                    m.geom(int(c.geom1)).name,
                    m.geom(int(c.geom2)).name,
                    data.time,
                )
        observer = getattr(self, "_motion_depth_observer", None)
        complete = True
        if observer is not None:
            observation = observer.observe_pair(data)
            complete = observation["geometry_complete"]
            if not complete and self.contact_mode is ContactMode.STRICT:
                raise self._osc_physical_error("block contact geometry is unavailable")
            peak = (self._known_policy_depth(observation, data=data, observer=observer)
                    if not complete else observation["depth_m"])
            self.interval_penetration = max(self.interval_penetration, peak)
            if peak > self.max_penetration:
                self.max_penetration = peak
                self.worst_contact = ("conservative_geometry", "cached_and_fresh", data.time)
        self._track_policy_penetration(self.interval_penetration, complete=complete)
        if (self.contact_mode is ContactMode.POLICY_EVALUATION
                and self.interval_penetration > self.contact_limit_m + 1e-9):
            raise PolicyPhysicsError("block contact depth exceeds 20 mm")


    def _prepare_contact_labels(self):
        m = self.model
        by_body = {bid: pid for pid, bid in self.objects.items()}
        self._object_ids = np.array(list(self.objects.values()))
        labels = list(self.objects) + [
            "table",
            "car1",
            "car2",
            "car3",
            "gripper",
            "other",
        ]
        self._labels = labels
        self._label_count = len(labels)
        self._num_objects = len(self.objects)
        self._gripper_label_idx = labels.index("gripper")
        self._contact_force_buf = np.empty(6, dtype=np.float64)
        self._cone_elliptic = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
        codes = []
        for g in range(m.ngeom):
            name = m.geom(g).name or ""
            body = int(m.geom_bodyid[g])
            if body in by_body:
                label = by_body[body]
            elif name in ("fixture_car1", "fixture_car2", "fixture_car3"):
                label = name.removeprefix("fixture_")
            elif name in ("table_collision", "table_visual"):
                label = "table"
            elif name.startswith(("robot0_", "gripper0_")):
                label = "gripper"
            else:
                label = "other"
            codes.append(labels.index(label))
        self._geom_codes = np.array(codes)
        self._finger_geom_sides = np.array([next((i for i in (1, 2)
            if (m.geom(g).name or "").startswith(f"gripper0_right_finger{i}_")), 0)
            for g in range(m.ngeom)])
        self._collecting_interval = False

    def _begin_interval(self):
        n = self._label_count**2
        self._impulse = np.zeros(n)
        self._finger_impulses = np.zeros((len(self.objects), 2))
        self._weighted_pos = np.zeros((n, 3))
        self._weighted_normal = np.zeros((n, 3))
        self._min_distance = np.full(n, np.inf)
        self._interval_robot_contact = set()
        self._start_pos = self.data.xpos[self._object_ids].copy()
        self._start_quat = self.data.xquat[self._object_ids].copy()
        self._max_translation = np.zeros(len(self.objects))
        self._max_rotation = np.zeros(len(self.objects))
        self._collecting_interval = True

    def _capture_motion(self):
        positions = self.data.xpos[self._object_ids]
        quats = self.data.xquat[self._object_ids]
        self._max_translation = np.maximum(
            self._max_translation, np.linalg.norm(positions - self._start_pos, axis=1)
        )
        dot = np.abs(np.sum(quats * self._start_quat, axis=1))
        self._max_rotation = np.maximum(
            self._max_rotation, 2 * np.arccos(np.clip(dot, 0, 1))
        )

    def _capture_interval(self):
        """Real contact impulses, sampled at every physics tick (N s).

        Judgement uses 20 Hz force averages and within-interval motion bounds,
        so sub-pixel solver chatter cannot alias into missing support.
        """
        self._capture_motion()
        data = self.data
        if not data.ncon:
            return
        c = data.contact
        adr = c.efc_address
        a = self._geom_codes[c.geom1]
        b = self._geom_codes[c.geom2]
        n_obj = self._num_objects
        valid = (adr >= 0) & ((a < n_obj) | (b < n_obj))
        if not np.any(valid):
            return
        if self.model.opt.cone == self._cone_elliptic:
            force = np.maximum(data.efc_force[np.maximum(adr, 0)], 0.0)
        else:
            force = np.zeros(data.ncon)
            f = self._contact_force_buf
            for i in np.flatnonzero(valid):
                f[:] = 0.0
                mujoco.mj_contactForce(self.model, data, int(i), f)
                force[i] = abs(float(f[0]))
        if self.solver_enabled:
            for side in (1, 2):
                mask = valid & (a < n_obj) & (self._finger_geom_sides[c.geom2] == side)
                if np.any(mask):
                    np.add.at(self._finger_impulses[:, side-1], a[mask], force[mask]*PHYSICS_DT)
                mask = valid & (b < n_obj) & (self._finger_geom_sides[c.geom1] == side)
                if np.any(mask):
                    np.add.at(self._finger_impulses[:, side-1], b[mask], force[mask]*PHYSICS_DT)
        gripper = self._gripper_label_idx
        for obj in np.r_[b[valid & (a == gripper)], a[valid & (b == gripper)]]:
            if obj < n_obj:
                self._interval_robot_contact.add(self._labels[int(obj)])
        keys = np.minimum(a, b) * self._label_count + np.maximum(a, b)
        keys = keys[valid]
        weights = force[valid] * PHYSICS_DT
        np.add.at(self._impulse, keys, weights)
        np.add.at(self._weighted_pos, keys, c.pos[valid] * weights[:, None])
        np.add.at(
            self._weighted_normal, keys, np.abs(c.frame[valid, :3]) * weights[:, None]
        )
        np.minimum.at(self._min_distance, keys, c.dist[valid])

    def _interval_state(self):
        if not self._collecting_interval:
            return [], {}, []
        contacts = []
        for key in np.flatnonzero(self._impulse > 1e-12):
            impulse = self._impulse[key]
            a, b = divmod(int(key), self._label_count)
            contacts.append(
                dict(
                    a=self._labels[a],
                    b=self._labels[b],
                    xyz=(
                        self._weighted_pos[key] / impulse - [0, 0, TABLE_TOP_Z]
                    ).tolist(),
                    normal=(self._weighted_normal[key] / impulse).tolist(),
                    force=float(impulse / DT),
                    distance=float(self._min_distance[key]),
                )
            )
        motion = {
            pid: dict(
                translation=float(self._max_translation[i]),
                rotation=float(self._max_rotation[i]),
            )
            for i, pid in enumerate(self.objects)
        }
        return contacts, motion, sorted(self._interval_robot_contact)

    def step(self, action):
        raw = action.get("osc") if isinstance(action, dict) else action
        return self._apply_osc_action(raw, record_samples=True)

    def _apply_osc_action(self, action, *, record_samples=True):
        if self._box_collision_lease is None:
            raise RuntimeError("Construction model is not active")
        self._box_collision_lease.check()
        a = np.asarray(action, dtype=float)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError("action must contain seven finite EE setpoint deltas")
        a = a.copy()
        n = np.linalg.norm(a[:3])
        a[:3] *= min(1.0, 0.05 / max(n, 1e-12))
        n = np.linalg.norm(a[3:6])
        a[3:6] *= min(1.0, 0.25 / max(n, 1e-12))
        a[6] = np.clip(a[6], -1, 1)
        # Execute the exact float32 action saved in the training NPZ.
        a = a.astype(np.float32).astype(np.float64)
        before = self.eef_pos
        self.interval_penetration = 0.0
        self._motion_substep_observed_steps = 0
        self._motion_substep_max_contact_depth_m = 0.0
        self._begin_interval()
        if self.solver_enabled:
            command = self._motion_setpoint.command(a, 7)
            self.controller.set_goal(command[:6])
            self.pos = self._motion_setpoint.pos.copy()
            self.rot = self._motion_setpoint.rot.copy()
            self.qref = self._motion_setpoint.posture_q.copy()
            self.grip = float(a[6])
        else:
            self.pos = project(self.pos + a[:3], before)
            self.rot = Rotation.from_rotvec(a[3:6]).as_matrix() @ self.rot
            er = Rotation.from_matrix(self.rot @ self.eef_rot.T).as_rotvec()
            if np.linalg.norm(er) > SETPOINT_WINDUP_RAD:
                self.rot = (
                    Rotation.from_rotvec(
                        er * SETPOINT_WINDUP_RAD / np.linalg.norm(er)
                    ).as_matrix()
                    @ self.eef_rot
                )
            self.grip = float(a[6])
            self.qref = self._ik(self.pos, self.rot, self.qref)
        for _ in range(round(DT / PHYSICS_DT)):
            self._physics_step()
            self._motion_substep_observed_steps += 1
            self._motion_substep_max_contact_depth_m = self.interval_penetration
        # mj_step integrates qpos after its kinematic pass. Synchronize the
        # state used for observations, contacts and judgement to the endpoint.
        mujoco.mj_forward(self.model, self.data)
        self._track_penetration()
        self._motion_substep_max_contact_depth_m = self.interval_penetration
        self._capture_motion()
        if self.solver_enabled:
            self._last_finger_impulses = self._finger_impulses.copy()
        self.step_count += 1
        frame = self._frame()
        self.frames.append(frame)
        self._trajectory.actions.append(dict(osc=a.tolist()))
        self._trajectory.times.append(self.step_count * DT)
        self._trajectory.tool_xy.append(self.eef_pos[:2].tolist())
        self._trajectory.tool_extra.setdefault("block_frames", []).append(frame)
        speed = float(np.linalg.norm(self.eef_pos - before) / DT)
        if self.phase == "transit":
            self.transit_speeds.append(speed)
        if self._frame_callback:
            self._frame_callback(self.step_count * DT, self.render())
        if self._control_callback:
            self._control_callback(
                dict(
                    action=a.astype(np.float32),
                    state=self.control_state(),
                    timestamp=self.step_count * DT,
                    frame_index=self.step_count - 1 if self._frame_callback else None,
                )
            )
        return self.policy_observation(), False, {}

    def action_to(self, pos, rot, grip):
        return dict(
            osc=np.r_[
                np.asarray(pos) - self.pos,
                Rotation.from_matrix(rot @ self.rot.T).as_rotvec(),
                grip,
            ].tolist()
        )

    def _frame(self):
        m, data = self.model, self.data
        poses = {}
        velocities = {}
        for pid, b in self.objects.items():
            poses[pid] = dict(
                xyz=(data.xpos[b] - [0, 0, TABLE_TOP_Z]).tolist(),
                quat=data.xquat[b].tolist(),
            )
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, data, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
            velocities[pid] = dict(linear=vel[3:].tolist(), angular=vel[:3].tolist())
        names = {b: p for p, b in self.objects.items()}
        contacts = []
        held = set()
        for ci, c in enumerate(data.contact):
            if c.efc_address < 0:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(m, data, ci, force)
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            n1 = m.geom(g1).name or ""
            n2 = m.geom(g2).name or ""

            def label(b, n):
                if b in names:
                    return names[b]
                if n.startswith("fixture_car"):
                    return n.removeprefix("fixture_")
                if n in ("table_collision", "table_visual"):
                    return "table"
                if n.startswith(("robot0_", "gripper0_")):
                    return "gripper"
                return n

            p1, p2 = label(b1, n1), label(b2, n2)
            if p1 in self.objects or p2 in self.objects:
                contacts.append(
                    dict(
                        a=p1,
                        b=p2,
                        geoms=[n1, n2],
                        xyz=(c.pos - [0, 0, TABLE_TOP_Z]).tolist(),
                        normal=c.frame[:3].tolist(),
                        force=float(abs(force[0])),
                        distance=float(c.dist),
                    )
                )
            if p1 == "gripper" and p2 in self.objects:
                held.add(p2)
            if p2 == "gripper" and p1 in self.objects:
                held.add(p1)
        interval_contacts, motion, interval_held = self._interval_state()
        held.update(interval_held)
        return dict(
            t=self.step_count * DT,
            poses=poses,
            velocities=velocities,
            contacts=contacts,
            interval_contacts=interval_contacts,
            interval_motion=motion,
            held=sorted(held),
            gripper_open=bool(np.min(np.abs(data.qpos[self.finger_q])) > 0.029),
            eef=self.eef_pos.tolist(),
            penetration=self.interval_penetration,
            max_penetration=self.max_penetration,
            **({"finger_impulses": {pid: self._last_finger_impulses[i].tolist()
                for i, pid in enumerate(self.objects)}}
               if self.solver_enabled and self._last_finger_impulses is not None else {}),
        )

    @property
    def trajectory(self):
        return self._trajectory

    @property
    def sim(self):
        return self

    def state(self):
        frame = self._frame()
        return dict(
            family="block_build",
            scene=self.scene.to_dict(),
            initial=copy.deepcopy(self.initial) if hasattr(self, "initial") else frame,
            frame=frame,
            step_count=self.step_count,
            judgement_step=self.step_budget,
            parts=[
                dict(id=p, pose=frame["poses"][p], spec=self.specs[p])
                for p in self.objects
            ],
        )

    def metadata(self):
        import hashlib

        return dict(
            family="block_build",
            control_freq=20,
            model_sha256=hashlib.sha256(self.xml.encode()).hexdigest(),
            asset_sha256=self.model_assets,
            action_semantics="EE setpoint deltas, m/rad; continuous gripper [-1 open, +1 close]",
        )

    def _eef_pos(self):
        return self.eef_pos

    def _eef_matrix(self):
        return self.eef_rot

    def _arm_kinematics(self):
        return (self.model, self.ikdata, self.arm_q, self.arm_v,
                self.model.jnt_range[self.arm_jids].copy(), self.site)

    def _pose_hold_active(self):
        return False

    def _osc_physical_error(self, message):
        from vifbench.envs.native_panda import NativePhysicalActionError
        return self._contact_failure(NativePhysicalActionError(message))

    def _contact_sides(self, pid):
        sides = set()
        for ci, contact in enumerate(self.data.contact):
            pair = (int(contact.geom1), int(contact.geom2))
            for a, b in (pair, pair[::-1]):
                if self.model.geom_bodyid[b] != self.objects[pid]:
                    continue
                name = self.model.geom(a).name or ""
                for side in (1, 2):
                    if name.startswith(f"gripper0_right_finger{side}_"):
                        force = np.zeros(6)
                        mujoco.mj_contactForce(self.model, self.data, ci, force)
                        if force[0] > 0.005:
                            sides.add(side)
        impulses = getattr(self, "_last_finger_impulses", None)
        if impulses is not None and self.grip > 0:
            index = list(self.objects).index(pid)
            targets = [g for g in range(self.model.ngeom)
                if self.model.geom_bodyid[g] == self.objects[pid]
                and (self.model.geom_contype[g] or self.model.geom_conaffinity[g])]
            for side in (1, 2):
                if impulses[index, side-1] <= .005*DT:
                    continue
                fingers = np.flatnonzero(self._finger_geom_sides == side)
                gap = min(mujoco.mj_geomDistance(self.model, self.data, int(a), b, .01, None)
                          for a in fingers for b in targets)
                if gap <= .0003:
                    sides.add(side)
        return sides

    @property
    def _held_obj(self):
        held = self._frame()["held"]
        return held[0] if held else None

    def motion_audit(self):
        return dict(
            max_penetration_m=self.max_penetration,
            transit_speed_p90=(
                float(np.percentile(self.transit_speeds, 90))
                if self.transit_speeds
                else None
            ),
            **self.metadata(),
        )

    def control_state(self):
        r = Rotation.from_matrix(self.eef_rot).as_quat()
        return control_state_vector(
            self.eef_pos, [r[3], *r[:3]], self.data.qpos[self.finger_q]
        )

    def action_contract(self):
        from vifbench.action_contract import block_build_contract
        return block_build_contract()

    def command_memory(self):
        from vifbench.action_contract import BLOCK_BUILD_MEMORY_ID, validate_command_memory
        return validate_command_memory(
            {
                "schema": BLOCK_BUILD_MEMORY_ID,
                "position": np.asarray(self.pos, dtype=float).tolist(),
                "rotation": np.asarray(self.rot, dtype=float).tolist(),
                "gripper": float(self.grip),
            },
            self.action_contract(),
        )

    def policy_observation(self):
        from vifbench.envs.robot import LazyFrame

        return dict(
            image=LazyFrame(self.render) if self.lazy_policy_frames else self.render(),
            state=self.control_state(),
        )

    def render(self, *, segmentation=False):
        # One rendering entry point. MUJOCO_GL selects osmesa vs EGL.
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.camera_height, width=self.camera_width
            )
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        option.sitegroup[:] = 0
        if segmentation:
            self._renderer.enable_segmentation_rendering()
        try:
            self._renderer.update_scene(
                self.data, camera="scene_camera", scene_option=option
            )
            return self._renderer.render().copy()
        finally:
            if segmentation:
                self._renderer.disable_segmentation_rendering()

    def set_frame_callback(self, callback, *, fps=20):
        if fps != 20:
            raise ValueError("block_build records at 20 fps")
        self._frame_callback = callback

    def set_control_sample_callback(self, callback):
        self._control_callback = callback

    def close(self):
        try:
            public = getattr(self, "_motion_setpoint", None)
            if public is not None:
                public.close()
                self._motion_setpoint = None
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
        finally:
            lease = getattr(self, "_box_collision_lease", None)
            if lease is not None:
                lease.close()
                self._box_collision_lease = None

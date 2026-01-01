"""Executing Panda, real friction grasps .

Seven action channels: metre setpoint deltas, rotation-vector setpoint deltas,
and gripper command (+1 close, -1 open). 20 Hz, shared windup guard, no kill.
All state writes occur at reset; rollout objects move only in MuJoCo.
"""

import copy
import math
import numpy as np
from vifbench.core.scene import Scene
from vifbench.envs.robot import (
    RobotTabletopEnv,
    TABLE_TOP_Z,
    _tool_down_matrix,
)
from vifbench.envs.touch_robot import _rotvec_to_matrix, _clamp_norm
from vifbench.envs import setpoint_guard
from vifbench.envs.tabletop import Trajectory
from .geometry import local_bounds
from .rotation import rotation_error_vector as _rotation_error_vector


def _configure_gripper(model):
    # Family-local contact settings and tip-aligned rubber pads. The force
    # limit and actuators are unchanged.
    import xml.etree.ElementTree as ET

    for parent in model.root.iter("body"):
        for g in parent.findall("geom"):
            if "collision" in g.get("name", ""):
                g.set("solref", ".003 1")
                g.set("solimp", ".97 .995 .0005")
            if "pad_collision" in g.get("name", ""):
                g.set("friction", "2 .02 .002")
                g.set("condim", "6")
                pos = np.fromstring(g.get("pos"), sep=" ")
                pos[2] = -0.010
                size = np.fromstring(g.get("size"), sep=" ")
                size[2] = 0.010
                g.set("pos", " ".join(map(str, pos)))
                g.set("size", " ".join(map(str, size)))
                attrs = dict(g.attrib)
                attrs.update(
                    name=g.get("name").replace("collision", "visual"),
                    size=" ".join(map(str, size - 0.0001)),
                    rgba=".10 .10 .10 1",
                    group="1",
                    contype="0",
                    conaffinity="0",
                    mass="0",
                )
                for key in ("solref", "solimp", "friction", "condim"):
                    attrs.pop(key, None)
                ET.SubElement(parent, "geom", **attrs)


class OrganizeEnv(RobotTabletopEnv):
    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("organize",)
    osc_event_synthesis_contract = "organize_simulator_state_v1"
    lazy_policy_frames = True

    def __init__(self, *, motion_solver=None, **kwargs):
        available = hasattr(RobotTabletopEnv, '_move_planned')
        self.organize_motion_solver = available if motion_solver is None else bool(motion_solver)
        if self.organize_motion_solver and not available:
            raise RuntimeError('organize shared motion requires the pending motion-solver runtime')
        if available:
            kwargs['motion_solver'] = self.organize_motion_solver
        super().__init__(**kwargs)

    def configure_contact_mode(self, mode):
        from vifbench.envs.contact_mode import ContactMode
        if mode is ContactMode.POLICY_EVALUATION and not self.organize_motion_solver:
            raise ValueError('policy evaluation requires the shared Panda motion controller')
        return super().configure_contact_mode(mode)

    @property
    def _tool_target_matrix(self):
        return getattr(self, "_desired_rotation", _tool_down_matrix(math.pi / 2))

    def _pose_hold_active(self):
        return not self.organize_motion_solver

    def _reset_simulator(self):
        super()._reset_simulator()
        import mujoco

        # Box/cylinder and other convex surface contacts need a contact
        # manifold to remain at rest; keep the published geometry unchanged.
        self.sim.model._model.opt.enableflags |= int(
            mujoco.mjtEnableBit.mjENBL_MULTICCD
        )

    def reset(self, scene):
        if scene.table.get("family") != "organize":
            raise ValueError("OrganizeEnv requires an organize scene")
        self.close()
        self._policy_max_penetration_m = 0.
        self._policy_penetration_complete = True
        self.scene = Scene.from_dict(scene.to_dict())
        self._touch_toys = False
        self._touch_setpoint = None
        if hasattr(self, '_motion_setpoint'):
            self._motion_setpoint = None
        self._toy_sync = None
        self._tv_remote_state = None
        self._desired_rotation = _tool_down_matrix(math.pi / 2)
        self._organize_last_release = None
        self._sim_time = 0.0
        self._qpos_track = []
        self._trajectory = Trajectory()
        self._robot_model_hook = _configure_gripper
        self._reset_simulator()
        m = self.sim.model
        d = self.sim.data
        # One shared room across all mission types and scene seeds. The hook
        # builds its dressing from room_seed=101 rather than scene.seed.
        self._place_arm_at(np.array([-0.20, -0.17, TABLE_TOP_Z + 0.22]))
        palm = m.geom_name2id("gripper0_right_hand_collision")
        aabb = np.asarray(m.geom_aabb[palm])
        import itertools

        points = (
            aabb[:3] + np.array(list(itertools.product((-1, 1), repeat=3))) * aabb[3:]
        )
        world = (
            points @ np.asarray(d.geom_xmat[palm]).reshape(3, 3).T + d.geom_xpos[palm]
        )
        self._palm_clearance = float(world[:, 2].min() - self._eef_pos()[2])
        self._gripper_command = -1.0
        self._setpoint_pos = self._eef_pos().copy()
        self._setpoint_rot = self._eef_matrix().copy()
        self._object_bodies = {
            n: m.body_name2id("organize_" + n) for n in scene.part_ids()
        }
        self._object_body_set = set(self._object_bodies.values())
        self._obj_body_ids = self._object_bodies.copy()
        self._contact_geom_names = [m.geom_id2name(i) or "" for i in range(m.ngeom)]
        self._robot_geom_ids = {i for i,n in enumerate(self._contact_geom_names)
                                if n.startswith(("robot", "gripper"))}
        self._receptacle_collision_bounds=[]
        self._fixed_collision_bounds=[]
        for gid,name in enumerate(self._contact_geom_names):
            if not name.startswith(("organize_receptacle_","fixed_mount")) or not m.geom_contype[gid]:
                continue
            box=np.asarray(m.geom_aabb[gid]);rotation=np.asarray(d.geom_xmat[gid]).reshape(3,3)
            center=np.asarray(d.geom_xpos[gid])+rotation@box[:3]-[0,0,TABLE_TOP_Z]
            half=abs(rotation)@box[3:]
            bounds=dict(id=name,bounds=[(center-half).tolist(),(center+half).tolist()])
            (self._fixed_collision_bounds if name.startswith("fixed_mount") else self._receptacle_collision_bounds).append(bounds)
        self._max_penetration = 0.0
        self._max_contact = None
        self._speeds = []
        self._transit_speeds = []
        self._physics_ticks = 0
        self._physics_native_epoch = float(self.sim.data.time)
        # lite_physics uses step1/step2; other robosuite modes use step.
        for method_name in ("step", "step2"):
            original = getattr(self.sim, method_name)

            def monitored_step(original=original):
                original()
                self._physics_ticks += 1
                self._measure_penetration()

            setattr(self.sim, method_name, monitored_step)
        self._capture_callback = None
        self._capture_interval = None
        self._next_capture_time = 0.
        self._capture_frame_index = -1
        self._control_sample_callback = None
        robot = self._backend.robots[0]
        self._gripper_actuator_ids = robot._ref_joint_gripper_actuator_indexes["right"]
        gripper = robot.gripper["right"]
        self._gripper_model = gripper
        self._gripper_target_step = float(np.max(np.diff(
            np.asarray(m.actuator_ctrlrange)[self._gripper_actuator_ids],axis=1
        )) * .5 * gripper.speed)
        self._gripper_bounds_rotation = self._eef_matrix().copy()
        self._gripper_bounds_spans = abs(self._gripper_qpos()).copy()
        self._recording = False
        if self.organize_motion_solver:
            from .shared_motion import initialize
            initialize(self, observe=False)
        for _ in range(30):
            self.step({"osc": np.array([0, 0, 0, 0, 0, 0, -1.0])})
        self._gripper_contact_bounds = []
        self._gripper_bounds_fingers = []
        self._gripper_bounds_is_pad = []
        self._gripper_bounds_rotation = self._eef_matrix().copy()
        self._gripper_bounds_spans = abs(self._gripper_qpos()).copy()
        for gid in sorted(self._backend.vif_fingertip_geom_ids | {palm}):
            name = self._contact_geom_names[gid]
            self._gripper_bounds_is_pad.append("pad_collision" in name)
            self._gripper_bounds_fingers.append(0 if "finger1" in name else 1 if "finger2" in name else -1)
            box = np.asarray(m.geom_aabb[gid])
            points = (
                box[:3] + np.array(list(itertools.product((-1, 1), repeat=3))) * box[3:]
            )
            points = (
                points @ np.asarray(d.geom_xmat[gid]).reshape(3, 3).T
                + d.geom_xpos[gid]
                - self._eef_pos()
            )
            self._gripper_contact_bounds.append(
                [points.min(0).tolist(), points.max(0).tolist()]
            )
        self._recording = True
        self._physics_ticks = 0
        self._physics_native_epoch = float(self.sim.data.time)
        self._sim_time = 0.0
        self._max_penetration = 0.0
        self._max_contact = None
        self._speeds = []
        self._transit_speeds = []
        self._trajectory = Trajectory(tool_extra={"simulator_states": []})
        self._qpos_track = [self._qpos()]
        self._trajectory.tool_extra["simulator_states"].append(self.state())
        if self.organize_motion_solver:
            self._motion_episode_native_epoch = float(self.sim.data.time)
            self._install_motion_substep_observer()
        return self.policy_observation()

    def step(self, action):
        if not isinstance(action, dict) or set(action) != {"osc"}:
            raise ValueError("organize accepts only 7-D setpoint actions under osc")
        self._apply_osc_action(
            np.asarray(action["osc"], dtype=float), record_samples=True
        )
        return self.policy_observation(), False, {}

    def _apply_osc_action(self, action, *, record_samples):
        submitted = np.asarray(action, dtype=np.float32)
        if self.organize_motion_solver and self._motion_setpoint is not None:
            from .shared_motion import apply_action
            return apply_action(self, submitted, record_samples=record_samples)
        a = submitted.astype(np.float64)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError("osc must be seven finite numbers")
        a = a.copy()
        a[:3] = _clamp_norm(a[:3], 0.050)
        a[3:6] = _clamp_norm(a[3:6], 0.25)
        a[6] = np.clip(a[6], -1, 1)
        before = self._eef_pos()
        rot = self._eef_matrix()
        self._setpoint_pos = setpoint_guard.project(self._setpoint_pos + a[:3], before)
        self._setpoint_rot = _rotvec_to_matrix(a[3:6]) @ self._setpoint_rot
        err = _rotation_error_vector(self._setpoint_rot, rot)
        if np.linalg.norm(err) > 0.5:
            err = _clamp_norm(err, 0.5)
            self._setpoint_rot = _rotvec_to_matrix(err) @ rot
        offset = _clamp_norm(self._setpoint_pos - before, 0.050)
        offset[2] = np.clip(offset[2], -0.030, 0.030)
        osc = np.zeros(self._backend.action_dim, dtype=np.float32)
        osc[:3] = np.clip(offset / self._osc_translation_output_max, -1, 1)
        osc[3:6] = np.clip(err / self._orientation_output_max, -1, 1)
        # uniform Tabletop tool channel: slew motor target toward desired a[6].
        u = float(np.asarray(self._gripper_model.current_action, dtype=float)[-1])
        step = float(self._gripper_model.speed)
        u_next = float(np.clip(u + np.clip(float(a[6]) - u, -step, step), -1.0, 1.0))
        self._gripper_model.current_action = np.array([-u_next, u_next], dtype=float)
        osc[6:] = 0.0
        self._gripper_command = float(a[6])
        self._desired_rotation = self._setpoint_rot.copy()
        self._update_posture_target(before)
        self._backend.step(osc)
        self.sim.forward()
        self._measure_penetration()
        self._record_physical_tick(submitted, a, before, record_samples=record_samples)

    def _record_physical_tick(self, submitted, a, before, *, record_samples):
        self._sim_time += 0.05
        self._speeds.append(float(np.linalg.norm(self._eef_pos() - before) / 0.05))
        if np.linalg.norm(a[:3]) > 0.002:
            self._transit_speeds.append(self._speeds[-1])
        state = self.state()
        if self._recording and record_samples:
            self._trajectory.actions.append({"osc": submitted.tolist()})
            self._trajectory.times.append(self._sim_time)
            self._trajectory.tool_xy.append(self._eef_pos()[:2].tolist())
            self._trajectory.tool_extra["simulator_states"].append(state)
            self._qpos_track.append(self._qpos())
            captured_frame_index=None
            if self._capture_callback is not None and (
                    self._capture_interval is None or self._sim_time+1e-12>=self._next_capture_time):
                captured_frame_index=self._capture_frame_index+1
                self._capture_callback(self._sim_time, self.render())
                self._capture_frame_index=captured_frame_index
                if self._capture_interval is not None:
                    while self._next_capture_time<=self._sim_time+1e-12:
                        self._next_capture_time+=self._capture_interval
            if self._control_sample_callback is not None:
                self._control_sample_callback(
                    dict(
                        timestamp=self._sim_time,
                        action=a.astype(np.float32),
                        state=self._control_state_vector(),
                        frame_index=captured_frame_index,
                    )
                )

    def _contact_sides(self, object_id):
        """Physical parallel-jaw support for shared carried-payload checks."""
        import mujoco
        model = getattr(self.sim.model, '_model', self.sim.model)
        data = getattr(self.sim.data, '_data', self.sim.data)
        body = self._object_bodies[object_id]
        sides = set()
        fingers = self._backend.vif_fingertip_geom_ids
        for index, contact in enumerate(data.contact[:data.ncon]):
            for finger, other in ((int(contact.geom1), int(contact.geom2)),
                                  (int(contact.geom2), int(contact.geom1))):
                if finger not in fingers or int(model.geom_bodyid[other]) != body:
                    continue
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, force)
                if force[0] < .01:
                    continue
                name = self._contact_geom_names[finger]
                if 'finger1' in name:sides.add(1)
                elif 'finger2' in name:sides.add(2)
        return sides

    def _measure_penetration(self):
        contacts = self.sim.data.contact[:self.sim.data.ncon]
        # Check every compiled contact, including robot/table contacts. Most
        # substeps cannot set a new maximum; filter before resolving names.
        for index in np.flatnonzero(contacts.dist < -self._max_penetration):
            c = contacts[int(index)]
            names = [self._contact_geom_names[int(g)] for g in (c.geom1, c.geom2)]
            depth = float(-c.dist)
            if depth > self._max_penetration:
                self._max_penetration = depth
                self._max_contact = dict(
                    geoms=names,
                    depth_m=depth,
                    time=float(self.sim.data.time),
                    control_step=len(self._trajectory.actions),
                )

    def _state_data(self):
        live=getattr(self.sim.data,'_data',self.sim.data)
        fresh=getattr(getattr(self,'_motion_depth_observer',None),'scratch',None)
        if (self.organize_motion_solver and fresh is not None
                and fresh.model is live.model and float(fresh.time)==float(live.time)
                and np.array_equal(fresh.qpos,live.qpos)
                and np.array_equal(fresh.qvel,live.qvel)):
            # Native step2 leaves live derived poses/cvel one substep behind.
            # The observer already owns a forward of this integration state;
            # using it preserves COM velocity semantics without live writes.
            return fresh
        return live

    def state(self):
        if self._backend is None:
            raise RuntimeError("reset first")
        m=self.sim.model
        d=self._state_data()
        tip_site_id=getattr(self._backend,'vif_tip_site_id',None)
        if tip_site_id is None:
            tip_site_id=self._backend.vif_eef_site_id
        objects = []
        native = getattr(self,'_motion_substep_diagnostics',{}) if self.organize_motion_solver else {}
        conservative=float(native.get('maximum_conservative_contact_depth_m',0.))
        elapsed=float(d.time)-getattr(self,'_physics_native_epoch',float(d.time))
        expected=round(elapsed/float(m.opt.timestep))
        for name, bid in self._object_bodies.items():
            velocity = np.asarray(d.cvel[bid], float)
            objects.append(
                dict(
                    id=name,
                    pos=(np.asarray(d.xpos[bid]) - [0, 0, TABLE_TOP_Z]).tolist(),
                    rotation=np.asarray(d.xmat[bid]).reshape(3, 3).tolist(),
                    linear_speed=float(np.linalg.norm(velocity[3:])),
                    angular_speed=float(np.linalg.norm(velocity[:3])),
                )
            )
        contact = False
        robot_contact = False
        robot_contact_objects = set()
        supported_objects = set()
        contact_objects = set()
        contact_bodies = self._object_bodies
        grasp_contacts = {n: set() for n in contact_bodies}
        body_to_name = {bid: n for n, bid in contact_bodies.items()}
        fingers = self._backend.vif_fingertip_geom_ids
        for c in d.contact[: d.ncon]:
            gs = [int(c.geom1), int(c.geom2)]
            for finger, other in (gs, gs[::-1]):
                name = body_to_name.get(int(m.geom_bodyid[other]))
                finger_name = self._contact_geom_names[finger]
                normal_z=float(c.frame[2])*(1 if other==int(c.geom2) else -1)
                if name is not None and finger not in self._robot_geom_ids and normal_z>.5:
                    supported_objects.add(name)
                if finger in self._robot_geom_ids:
                    if name is not None:
                        robot_contact_objects.add(name)
                    if name is not None or self._contact_geom_names[other].startswith(("organize_",)):
                        robot_contact = True
                if name is not None and finger in fingers:
                    contact_objects.add(name)
                    if "finger1" in finger_name:
                        grasp_contacts[name].add(1)
                    if "finger2" in finger_name:
                        grasp_contacts[name].add(2)
            if any(g in fingers for g in gs) and any(
                int(m.geom_bodyid[g]) in self._object_body_set
                for g in gs
            ):
                contact = True
        origin = self.scene.table["fixture_origin"]
        fixture_rotation = np.eye(3)
        if self.scene.table["mission_type"] == "desk_zones":
            mat = m.body_name2id("organize_mat")
            origin = np.asarray(d.xpos[mat])[:2].tolist()
            fixture_rotation = np.asarray(d.xmat[mat]).reshape(3, 3)
        return dict(
            time=self._sim_time,
            physics_samples=self._physics_ticks,
            max_penetration_m=max(self._max_penetration,conservative),
            max_native_penetration_m=self._max_penetration,
            max_conservative_penetration_m=conservative if self.organize_motion_solver else None,
            geometry_complete=bool(native.get('geometry_complete',True)),
            physics_expected_samples=expected,
            physics_coverage_complete=bool(self._physics_ticks==expected),
            native_elapsed_seconds=elapsed,
            objects=objects,
            fixture_origin=origin,
            fixture_rotation=fixture_rotation.tolist(),
            grasped_objects=sorted(
                n for n, sides in grasp_contacts.items() if sides == {1, 2}
            ),
            palm_clearance=self._palm_clearance,
            gripper_contact_bounds=getattr(self, "_gripper_contact_bounds", []),
            gripper_bounds_rotation=self._gripper_bounds_rotation.tolist(),
            gripper_bounds_spans=self._gripper_bounds_spans.tolist(),
            gripper_bounds_fingers=getattr(self,"_gripper_bounds_fingers",[]),
            gripper_bounds_is_pad=getattr(self,"_gripper_bounds_is_pad",[]),
            receptacle_collision_bounds=self._receptacle_collision_bounds,
            fixed_collision_bounds=self._fixed_collision_bounds,
            gripper_target_qpos=np.asarray(self.sim.data.ctrl)[self._gripper_actuator_ids].tolist(),
            gripper_target_step_m=self._gripper_target_step,
            gripper_qpos=self._gripper_qpos().tolist(),
            gripper_released=bool(
                self._gripper_command < -0.5
                and min(np.abs(self._gripper_qpos()), default=0) > 0.025
            ),
            finger_object_contact=contact,
            robot_object_contact=robot_contact,
            robot_contact_objects=sorted(robot_contact_objects),
            supported_objects=sorted(supported_objects),
            finger_contact_objects=sorted(contact_objects),
            ee_pos=np.asarray(d.site_xpos[tip_site_id]).tolist(),
            ee_rotation=np.asarray(d.site_xmat[tip_site_id]).reshape(3,3).tolist(),
            setpoint_pos=self._setpoint_pos.tolist(),
            setpoint_rotation=self._setpoint_rot.tolist(),
            gripper_command=self._gripper_command,
        )

    def finalize_osc_events(self):
        pass

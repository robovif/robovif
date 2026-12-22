"""Cargo frontend for the shared solver's torque-driven native Panda.

The solver API is intentionally confined to this adapter and oracle.py.
There is no linear-control fallback.
"""
from __future__ import annotations
import copy
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.envs.robot import TABLE_TOP_Z
from vifbench.envs.wooden_blocks import model_xml as wooden_model_xml
from vifbench.core.oracle import OracleIncompletableError
from vifbench.envs.tabletop import Trajectory
try:
    from vifbench.envs.native_panda import NativePandaPlant, FingerTool, add_native_panda_actuators
except ImportError:
    NativePandaPlant = object

PARK = np.array([-.04,-.16,TABLE_TOP_Z+.24])
POSTURE = (-1.36,.94,1.08,-2.52,-1.53,2.35,1.77)


def down(yaw=math.pi/2):
    c,s = math.cos(yaw),math.sin(yaw)
    return np.array([[c,s,0],[s,-c,0],[0,0,-1.]])


def model_xml(scene):
    root = ET.fromstring(wooden_model_xml(scene))
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "body" and child.get("mocap") == "true":
                parent.remove(child)
    for geom in root.iter("geom"):
        if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
            geom.set("margin", "0")
            geom.set("gap", "0")
    for body in root.iter("body"):
        body.attrib.pop("gravcomp", None)
    # NativePandaPlant owns all physical actuators, without equality attachments.
    equality = root.find("equality")
    if equality is not None:
        root.remove(equality)
    actuator = root.find("actuator")
    if actuator is not None:
        root.remove(actuator)
    tool = FingerTool(joint_names=tuple(f"gripper0_right_finger_joint{i}" for i in (1,2)),
        actuator_names=("finger_motor1","finger_motor2"),
        contact_prefixes=("gripper0_right_finger1_","gripper0_right_finger2_"),
        open_positions=(.026,-.026), force_limit_N=8., position_gain=8000., damping=190.)
    add_native_panda_actuators(root,tool,joint_names=tuple(f"robot0_joint{i}" for i in range(1,8)))
    return ET.tostring(root,encoding="unicode"),tool


class TrainCargoEnv(NativePandaPlant):
    control_freq = 20
    supports_osc = True
    public_observation_only = True
    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("train_cargo",)
    osc_event_synthesis_contract = "train_cargo.physical_state.v1"

    def __init__(self, seed=0, camera_width=640, camera_height=512, *, enforce_budget=True):
        if NativePandaPlant is object:
            raise RuntimeError("train_cargo requires the shared vifbench.motion/native_panda solver branch")
        super().__init__(camera_name="scene_camera",width=camera_width,height=camera_height)
        self.seed = int(seed)
        self.enforce_budget = enforce_budget
        self.step_budget = None
        self.phase = "reset"

    def reset(self, scene):
        if scene.table.get("family") != "train_cargo":
            raise ValueError("TrainCargoEnv requires train_cargo")
        from .budget import step_budget
        self.step_budget = step_budget(required=False) if self.enforce_budget else None
        self.scene = copy.deepcopy(scene)
        self.specs = {p["id"]:p for p,_ in scene.parts}
        self._trajectory = Trajectory()
        self.frames = []
        self.events = []
        self.training_exclusions = False
        self.phase = "reset"
        self._line_goal = None
        self.xml,tool = model_xml(scene)
        self.initialize_native(self.xml,tool=tool,initial_arm_q=POSTURE,
            object_bodies={p:"object_"+p for p in self.specs},
            joint_names=tuple(f"robot0_joint{i}" for i in range(1,8)),
            site_name="gripper0_right_grip_site",ready_pose=(PARK,down()))
        # Shared builder prefixes its fixed arm-origin site; native OSC reads it by name.
        self.controller.naming_prefix = "robot0_"
        self.objects = self._obj_body_ids
        self.site = self._native_site
        self.arm_q,self.arm_v = self._native_qids,self._native_vids
        self.finger_q,self.finger_v = self._native_finger_qids,self.model.jnt_dofadr[self._native_finger_joints]
        from vifbench.envs.render_style import apply_render_style
        apply_render_style(self.model)
        self._labels = {}
        for g in range(self.model.ngeom):
            body = int(self.model.geom_bodyid[g])
            name = self.model.geom(g).name or ""
            label = next((p for p,b in self.objects.items() if b==body),None)
            if label is None:
                if name in ("table_collision","table_visual"):
                    label = "table"
                elif name in ("fixture_car1","fixture_car2","fixture_car3"):
                    label = name.removeprefix("fixture_")
                elif name.startswith("fixture_car") and "_guide_" in name:
                    # A crate riding up a guide rail is still carried by its car.
                    label = name.removeprefix("fixture_").split("_")[0]
                elif name.startswith(("robot0_","gripper0_")):
                    label = "gripper"
                else:
                    label = "other"
            self._labels[g] = label
        self._scene_starts = {p["id"]: np.array([*pose["xy"], TABLE_TOP_Z+pose.get("z",0)]) for p,pose in scene.parts}
        self._scene_quats = {p["id"]: Rotation.from_euler("z",pose["yaw"]).as_quat()[[3,0,1,2]] for p,pose in scene.parts}
        self._start_errors = {p:dict(xy=0.,z=0.,angle=0.) for p in self.objects}
        self._begin_interval()
        self.initial = self._frame()
        return self.policy_observation()

    @property
    def step_count(self):
        return len(self._trajectory.actions)

    @property
    def grip(self):
        return self._native_last_aux

    @property
    def dart_phase(self):
        near_contact=(self._line_goal is not None and np.linalg.norm(self.eef_pos-self._line_goal)<=.04)
        return 'transport' if self.phase=='transit' and not near_contact else 'task_event'

    def _relevant_contacts(self):
        """Conservative native contact mask for transport-only DART injection."""
        return [c for c in self.data.contact
                if 'gripper' in (self._labels[int(c.geom1)],self._labels[int(c.geom2)])]

    @property
    def eef_pos(self):
        return self._eef_pos()

    @property
    def eef_rot(self):
        return self._eef_matrix()

    @property
    def trajectory(self):
        return self._trajectory

    def _begin_interval(self):
        self._contacts = {}
        self._support_events = {}
        self._interval_held = set()
        self._substeps = 0
        self._start_xyz = {p:self.data.xpos[b].copy() for p,b in self.objects.items()}
        self._start_quat = {p:self.data.xquat[b].copy() for p,b in self.objects.items()}
        self._motion = {p:dict(translation=0.,rotation=0.,peak_linear=0.,peak_angular=0.) for p in self.objects}

    def _on_native_contacts(self, sample):
        if not hasattr(self,"_contacts"):
            return
        self._substeps += 1
        for p,b in self.objects.items():
            delta = self.data.xpos[b]-self._scene_starts[p]
            errors = self._start_errors[p]
            errors["xy"] = max(errors["xy"],float(np.linalg.norm(delta[:2])))
            errors["z"] = max(errors["z"],float(abs(delta[2])))
            errors["angle"] = max(errors["angle"],2*math.acos(float(np.clip(abs(self.data.xquat[b]@self._scene_quats[p]),0,1))))
            motion = self._motion[p]
            import mujoco
            velocity=np.zeros(6)
            mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,b,velocity,0)
            motion["peak_linear"]=max(motion["peak_linear"],float(np.linalg.norm(velocity[3:])))
            motion["peak_angular"]=max(motion["peak_angular"],float(np.linalg.norm(velocity[:3])))
            motion["translation"] = max(motion["translation"],float(np.linalg.norm(self.data.xpos[b]-self._start_xyz[p])))
            angle = 2*math.acos(float(np.clip(abs(self.data.xquat[b]@self._start_quat[p]),0,1)))
            motion["rotation"] = max(motion["rotation"],angle)
        instant_supports={}
        for c in sample.contacts:
            if not c.active:
                continue
            a,b = self._labels[c.geom1],self._labels[c.geom2]
            if a not in self.objects and b not in self.objects:
                continue
            force = abs(c.force_torque_contact_frame[0])
            if a in self.objects and b in self.objects and force>0:
                key=tuple(sorted((a,b)))
                witness=instant_supports.setdefault(key,dict(force=0.,point=np.zeros(3),normal=np.zeros(3)))
                witness["force"]+=force
                witness["point"]+=np.asarray(c.position)*force
                witness["normal"]+=np.abs(c.normal_geom1_to_geom2)*force
            if a=="gripper": self._interval_held.add(b)
            if b=="gripper": self._interval_held.add(a)
            key = tuple(sorted((a,b)))
            row = self._contacts.setdefault(key,dict(impulse=0.,xyz=np.zeros(3),normal=np.zeros(3),distance=1.))
            weight = force*sample.dt
            row["impulse"] += weight
            row["xyz"] += (np.asarray(c.position)-[0,0,TABLE_TOP_Z])*weight
            row["normal"] += np.abs(c.normal_geom1_to_geom2)*weight
            row["distance"] = min(row["distance"],c.distance_m)

        from .design import support_unit, HELDOUT_PAIRS
        for (a,b),witness in instant_supports.items():
            force=witness["force"]
            point=witness["point"]/force
            normal=witness["normal"]/force
            pair=support_unit(a,b,self.data.xipos[self.objects[a]],self.data.xipos[self.objects[b]],point,normal,force)
            if pair is None:
                continue
            lower,upper=pair
            self._support_events[pair]=dict(lower=lower,upper=upper,t=float(sample.time),force=float(force),point=point.tolist(),
                lower_centre=self.data.xipos[self.objects[lower]].tolist(),upper_centre=self.data.xipos[self.objects[upper]].tolist())
            if self.training_exclusions and pair in HELDOUT_PAIRS:
                raise OracleIncompletableError(f"held-out native support in training: {lower}->{upper}")

    def _frame(self):
        import mujoco
        poses,velocities = {},{}
        for p,b in self.objects.items():
            poses[p] = dict(xyz=(self.data.xpos[b]-[0,0,TABLE_TOP_Z]).tolist(),quat=self.data.xquat[b].tolist())
            v = np.zeros(6)
            mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,b,v,0)
            velocities[p] = dict(linear=v[3:].tolist(),angular=v[:3].tolist())
        contacts=[]
        for (a,b),c in self._contacts.items():
            if c["impulse"]>1e-12:
                contacts.append(dict(a=a,b=b,force=c["impulse"]/.05,
                    xyz=(c["xyz"]/c["impulse"]).tolist(),normal=(c["normal"]/c["impulse"]).tolist(),distance=c["distance"]))
        tick = self._tick_contact_depth_info()
        return dict(t=float(self._sim_time),poses=poses,velocities=velocities,
            interval_contacts=contacts,contacts=contacts,interval_motion=copy.deepcopy(self._motion),
            held=sorted(self._interval_held),native_substeps=self._substeps,
            max_start_errors=copy.deepcopy(self._start_errors),
            support_events=list(copy.deepcopy(self._support_events).values()),
            penetration=float(tick.get("conservative_peak_m",0.)),
            max_penetration=float(self._native_peak_conservative_penetration_m),
            eef=self.eef_pos.tolist(),q=self.data.qpos[self.arm_q].tolist(),
            qvel=self.data.qvel[self.arm_v].tolist(),
            phase=("contact_approach" if self.phase=="transit" and self._line_goal is not None
                   and np.linalg.norm(self.eef_pos-self._line_goal)<=.04 else self.phase))

    def _on_control_complete(self, action):
        frame=self._frame()
        self.frames.append(frame)
        self._trajectory.actions.append(dict(osc=action.tolist()))
        self._trajectory.times.append(float(self._sim_time))
        self._trajectory.tool_xy.append(self.eef_pos[:2].tolist())
        self._trajectory.tool_extra.setdefault("cargo_frames",[]).append(frame)
        if self.step_budget is not None and self.step_count > self.step_budget:
            raise OracleIncompletableError("cargo exceeded measured mission-type budget")
        self._begin_interval()

    def state(self):
        return dict(family="train_cargo",scene=self.scene.to_dict(),initial=copy.deepcopy(self.initial),
                    frame=copy.deepcopy(self.frames[-1] if self.frames else self.initial),
                    step_count=self.step_count,judgement_step=self.step_budget,
                    native_fault=self._native_fault, native_elapsed=float(self._sim_time),
                    native_tick_complete=bool(self._native_last_tick is None or self._native_last_tick.get("completed",False)))

    def motion_audit(self):
        transits=[np.linalg.norm(np.asarray(b["eef"])-a["eef"])/.05
                  for a,b in zip(self.frames,self.frames[1:]) if b["phase"]=="transit"]
        return dict(native=self.native_state(),transit_speed_p90=float(np.percentile(transits,90)) if transits else None,
                    planned_trajectories=len(self._motion_plans),execution_steps=getattr(self,"execution_steps",self.step_count))

    def render(self, *, segmentation=False):
        if not segmentation:
            return super().render()
        import mujoco
        if self._renderer is None:
            self._renderer=mujoco.Renderer(self.model,height=self.camera_height,width=self.camera_width)
        self._renderer.enable_segmentation_rendering()
        try:
            self._renderer.update_scene(self.data,camera=self.camera_name,scene_option=self._native_scene_option)
            return self._renderer.render().copy()
        finally:
            self._renderer.disable_segmentation_rendering()

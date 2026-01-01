"""Public 7-D OSC frontend; spring clamps have no attachment constraints."""
import copy
import numpy as np
from vifbench.envs.native_panda import NativePandaPlant
from vifbench.envs.tabletop import Trajectory
from .model import scene_xml, tool, JOINT_NAMES
from .layout import HOME, DOWN
from .contacts import observe


class JumpStartEnv(NativePandaPlant):
    _motion_passive_payload_joints = tuple(f'jaw{i}_{s}' for i in range(4) for s in (-1, 1))
    supports_osc = True
    public_observation_only = True
    public_proprio_state_dim = 24
    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ('jump_start',)
    osc_event_synthesis_contract = 'jump_start.native_contacts.v1'
    requires_control_tick_budget = True

    def _configure_motion_ik(self, ik):
        from .motion import configure_ik
        return configure_ik(ik)

    def __init__(self, seed=0, record=False, camera_width=640, camera_height=512, *, enforce_budget=True):
        super().__init__(camera_name='scene_camera', width=camera_width, height=camera_height)
        self.seed, self.record = seed, record
        self.enforce_budget = bool(enforce_budget)

    def reset(self, scene):
        self.scene = copy.deepcopy(scene)
        self.config = self.scene.table['jump_start']
        self.phase = 'reset'
        self._trajectory = Trajectory()
        self._trajectory.tool_extra['jump_start_physics'] = []
        self.frames, self.states, self.proprio, self.memories = [], [], [], []
        self.peak_depth_witness = None
        from .budgets import step_budget
        self._oracle_control_budget = step_budget(self.config['level'],required=False) if self.enforce_budget else None
        self.xml, self.solids = scene_xml(self.scene)
        self.initialize_native(self.xml, tool=tool(), initial_arm_q=(0., .196, 0., -2.618, 0., 2.942, .785),
            object_bodies={str(i): f'clamp{i}' for i in range(4)}, joint_names=JOINT_NAMES,
            site_name='gripper0_right_grip_site', ready_pose=(HOME, DOWN))
        self.controller.naming_prefix = 'robot0_'
        self.initial_memory = self.command_memory()
        self.initial_physics = self.integration_state().copy()
        return self.policy_observation()

    @property
    def trajectory(self):
        return self._trajectory

    @property
    def step_count(self):
        return len(self._trajectory.actions)

    def _observe_contacts(self, phase, *, notify):
        try:
            sample = super()._observe_contacts(phase,notify=notify)
        except Exception as error:
            details = getattr(error,'diagnostics',{})
            if details.get('pair'):
                self.peak_depth_witness = dict(t=float(getattr(self,'_sim_time',0.)),scope=phase,
                    depth_m=details.get('conservative_peak_m'),pair=details['pair'],
                    native_depth_m=details.get('native_peak_m'))
            raise
        if self.peak_depth_witness is None or sample.maximum_conservative_penetration_m > self.peak_depth_witness['depth_m']:
            deepest = max(sample.contacts,key=lambda c:c.conservative_depth_m,default=None)
            self.peak_depth_witness = dict(t=float(self._sim_time),scope=phase,depth_m=sample.maximum_conservative_penetration_m,
                pair=[self.model.geom(g).name for g in (deepest.geom1,deepest.geom2)] if deepest else None,
                native_depth_m=max(0.,-deepest.distance_m) if deepest else 0.)
        return sample

    def _on_native_contacts(self, sample):
        contacts, seats, held, depth, _ = observe(self.model, self.data, self.config)
        resting = True
        for body in self._obj_body_ids.values():
            joint = int(self.model.body_jntadr[body])
            address = int(self.model.jnt_dofadr[joint])
            speed = self.data.qvel[address:address+6]
            resting &= bool(np.linalg.norm(speed[:3]) <= .015 and np.linalg.norm(speed[3:]) <= .3)
        jaw_dofs = [int(self.model.joint(name).dofadr[0]) for name in self._motion_passive_payload_joints]
        resting &= bool(np.max(abs(self.data.qvel[jaw_dofs])) <= .3)
        self._trajectory.tool_extra['jump_start_physics'].append(dict(
            t=float(self._sim_time), contacts=contacts, seats={str(k):v for k,v in seats.items()}, held=sorted(held),
            at_rest=resting, geometry_complete=sample.geometry_complete,
            depth=max(depth, sample.maximum_conservative_penetration_m)))

    def _on_control_complete(self, action):
        self._trajectory.actions.append({'osc': action.tolist()})
        self._trajectory.times.append(float(self._sim_time))
        self._trajectory.tool_xy.append(self._eef_pos()[:2].tolist())
        if self.record:
            self.states.append(self.integration_state().copy())
            self.proprio.append(self._pre_control_proprio)
            self.memories.append(self._pre_control_memory)

    def _apply_osc_action(self, action, record_samples=True):
        self._require_native()
        if self._oracle_control_budget is not None and self.step_count >= self._oracle_control_budget:
            from vifbench.core.oracle import OracleIncompletableError
            error = OracleIncompletableError('jump_start oracle exceeded its measured step budget')
            error.vif_step_budget_exceeded = True
            raise error
        if self.record:
            self._pre_control_proprio = self.proprioception()
            self._pre_control_memory = self.command_memory()
        return super()._apply_osc_action(action, record_samples=record_samples)

    def proprioception(self):
        """measured state9, arm7, public command xyz+wxyz and grip."""
        from vifbench.proprioception import full_state
        return full_state(self, self._control_state_vector())

    def state(self):
        return dict(jump_start_physics=self._trajectory.tool_extra['jump_start_physics'],
                    native=self.native_state())

    def _render_state(self, model, physics):
        import mujoco
        from .media_support import render_frame
        temporary = model is not self.model or self._backend is None
        renderer = None if temporary else self._renderer
        if renderer is None:
            renderer = mujoco.Renderer(model,height=self.camera_height,width=self.camera_width)
            if not temporary:
                self._renderer = renderer
        try:
            frame, _ = render_frame(model,physics,self.solids,
                width=self.camera_width,height=self.camera_height,renderer=renderer)
            return frame
        finally:
            if temporary:
                renderer.close()

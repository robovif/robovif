"""Dynamic free markers and contact-driven region state on the shared Panda plant."""

import numpy as np
from vifbench.envs.native_panda import NativePandaPlant,FingerTool
from vifbench.envs.robot import LazyFrame
from vifbench.envs.tabletop import Trajectory
from vifbench.envs.robot_pick_place import DEFAULT_SETTLE_ORIENTATION_DELTA_RAD
from .catalog import PAGE_SIZE,PAGE_Z,region_at,artwork
from .state import ColoringState
from .geometry import build_xml,JOINTS,INITIAL_Q,PARK_R,ROLL,FLIP

FINGERS=FingerTool(joint_names=('gripper0_right_finger_joint1','gripper0_right_finger_joint2'),
    actuator_names=('coloring_left_motor','coloring_right_motor'),
    contact_prefixes=('gripper0_right_finger1','gripper0_right_finger2'),
    open_positions=(.024,-.024),closed_positions=(0.,0.))

# A marker standing in its holder can rock in place by up to about 1.6 degrees with
# no external input and under a micrometre of travel (seed 500 task 2: 1.57 deg on a
# still arm). The judge's clock tolerates that rocking; the oracle keeps the shared
# tolerance so recorded episode lengths stay unchanged.
JUDGE_REST_ORIENTATION_DELTA_RAD=.06


def _advance_rest(now,since,anchor,quiet,pose,orientation_delta=DEFAULT_SETTLE_ORIENTATION_DELTA_RAD):
    """One rest clock. Bounding departure from the interval's starting pose admits
    tiny reversing contact jitter, but never steady slow drift."""
    if not quiet:return None,None
    moved=False
    if anchor is not None:
        p,q,a=anchor
        moved=bool(np.max(np.linalg.norm(pose[0]-p,axis=1))>.0005 or
            np.min(np.abs(np.sum(pose[1]*q,axis=1)))<np.cos(orientation_delta/2) or np.max(np.abs(pose[2]-a))>.005)
    if anchor is None or moved:return now,pose
    return since,anchor


class ColoringEnv(NativePandaPlant):
    native_render_size = (640, 512)
    supports_osc_event_synthesis=True
    osc_event_synthesis_families=("coloring",)
    osc_event_synthesis_contract="vifbench.coloring.native_nib_region_contact.v1"
    def _configure_motion_ik(self,ik):
        from .motion import configure_ik
        return configure_ik(ik)
    def __init__(self,*,seed=0,camera_width=640,camera_height=512):
        super().__init__(camera_name='render_camera',width=camera_width,height=camera_height)
        self.scene=None
        self._room_audit_model=None
        self.room_audit=None

    def reset(self,scene):
        self.scene=scene
        self.coloring=ColoringState(scene.table['picture'])
        self.trajectory=Trajectory()
        self._rest_since=None
        self._rest_anchor=None
        self._oracle_rest_since=None
        self._oracle_rest_anchor=None
        self._coloring_canonical_seed=None
        self._events=[]
        self._held_markers=set()
        self._fill_event_count=0
        xml=build_xml(scene,FINGERS)
        self.initialize_native(xml,tool=FINGERS,initial_arm_q=INITIAL_Q,
            object_bodies={str(i):f'marker_{i}' for i in range(8)},joint_names=JOINTS,site_name='gripper0_right_grip_site',
            ready_pose=(np.array([.05,-.10,.40]), PARK_R@ROLL@FLIP))
        from vifbench.envs.render_style import apply_render_style
        apply_render_style(self.model)
        self._coloring_canonical_seed=self._motion_setpoint.ik._coloring_seed.copy()
        self._paper_id=self.model.geom('paper_contact').id
        self._nib_slots={self.model.geom(f'nib_{i}').id:i for i in range(8)}
        self._marker_by_geom={g:i for i in range(8) for g in self._native_object_geoms[str(i)]}
        self._texture_id=self.model.texture('coloring_art').id
        adr=int(self.model.tex_adr[self._texture_id]);h=int(self.model.tex_height[self._texture_id]);w=int(self.model.tex_width[self._texture_id])
        self._texture_pixels=self.model.tex_data[adr:adr+h*w*3].reshape(h,w,3)
        start=self.coloring.texture(0.)
        self._texture_flipped=np.abs(self._texture_pixels.astype(float)-start[::-1]).sum()<np.abs(self._texture_pixels.astype(float)-start).sum()
        self._record_state()
        return self.policy_observation()

    def _on_native_contacts(self,sample):
        if not hasattr(self,'_paper_id') or self._native_initializing:return
        contacts=[]
        sides={i:set() for i in range(8)}
        touching={i:set() for i in range(8)}
        for c in sample.contacts:
            a,b=c.geom1,c.geom2
            if c.active and c.distance_m<=1e-9 and c.force_torque_contact_frame[0]>1e-9:
                for side,geoms in enumerate(self._native_contact_sides):
                    slot=self._marker_by_geom.get(b if a in geoms else a if b in geoms else -1)
                    if slot is not None:
                        touching[slot].add(side)
                        if c.force_torque_contact_frame[0]>.04:sides[slot].add(side)
            slot=self._nib_slots.get(b if a==self._paper_id else a if b==self._paper_id else -1)
            if slot is None or not c.active or c.distance_m>0:continue
            # Require the upper paper face, not its sides or underside.
            point=np.asarray(c.position)
            outward_z=c.normal_geom1_to_geom2[2]*(1. if a==self._paper_id else -1.)
            if abs(point[2]-PAGE_Z)>.001 or outward_z<.9:continue
            region=region_at(self.scene.table['picture'],self.scene.table['page_xy'],point[:2])
            labels,_=artwork(self.scene.table['picture'])
            uv=.5+(point[:2]-self.scene.table['page_xy'])/PAGE_SIZE*[-1,1]
            pixel=np.floor(uv*labels.shape[0]).astype(int)
            contacts.append((slot,region,self.scene.table['slot_shades'][slot],pixel))
        self.coloring.observe_contacts(contacts,sample.time)
        for event in self.coloring.events[self._fill_event_count:]:
            self._events.append({**event,'t':event['time'],'event_index':len(self._events),
                                 'tool_position':self._eef_pos().tolist()})
        self._fill_event_count=len(self.coloring.events)
        for slot in range(8):
            kind=None
            if len(sides[slot])==2 and self._native_aux_on and slot not in self._held_markers:
                self._held_markers.add(slot);kind='pick'
            elif slot in self._held_markers and not touching[slot]:
                self._held_markers.remove(slot);kind='place'
            if kind:
                self._events.append({'kind':kind,'obj_id':str(slot),'shade':self.scene.table['slot_shades'][slot],
                    't':float(sample.time-self._native_clock_origin),'native_time':float(sample.time),
                    'native_time_epoch':float(self._native_clock_origin),'tool_position':self._eef_pos().tolist(),
                    'event_index':len(self._events),'released':kind=='place','success':True})
        self._update_rest()

    def _marker_state(self,i):
        body=self._obj_body_ids[str(i)]
        on_fingers=bool(self._contact_sides(str(i)))
        low=np.full(2,np.inf);high=-low
        top_z=-np.inf
        for geom in self._native_object_geoms[str(i)]:
            # World projected OBB using local primitive bounds. Capsule length
            # and radius are both included, so even a tipped marker is covered.
            kind=int(self.model.geom_type[geom]);size=self.model.geom_size[geom]
            if kind==int(self._mj.mjtGeom.mjGEOM_BOX):extent=size.copy()
            elif kind==int(self._mj.mjtGeom.mjGEOM_CAPSULE):extent=np.array([size[0],size[0],size[1]+size[0]])
            elif kind==int(self._mj.mjtGeom.mjGEOM_CYLINDER):extent=np.array([size[0],size[0],size[1]])
            else:extent=np.full(3,size[0])
            projected=np.abs(self.data.geom_xmat[geom].reshape(3,3))@extent
            top_z=max(top_z,float(self.data.geom_xpos[geom,2]+projected[2]))
            xy=self.data.geom_xpos[geom,:2]
            low=np.minimum(low,xy-projected[:2]);high=np.maximum(high,xy+projected[:2])
        page=np.asarray(self.scene.table['page_xy'])
        # A dropped marker below the table is off the page even when its
        # horizontal projection lies under the page.
        overlaps=bool(top_z>=PAGE_Z-.001 and np.all(high>=page-PAGE_SIZE/2) and np.all(low<=page+PAGE_SIZE/2))
        joint=self.model.joint(f'marker_free_{i}').id;vid=int(self.model.jnt_dofadr[joint])
        velocity=self.data.qvel[vid:vid+6]
        return {'released':not on_fingers,'off_page':not overlaps,'position':self.data.xpos[body].tolist(),
            'linear_speed':float(np.linalg.norm(velocity[:3])),'angular_speed':float(np.linalg.norm(velocity[3:]))}

    def state(self):
        markers={str(i):self._marker_state(i) for i in range(8)}
        return {'timestamp':float(self.data.time),'region_shades':self.coloring.snapshot(),'markers':markers,
            'settled_seconds':0. if self._rest_since is None else max(0.,float(self.data.time)-self._rest_since),
            'oracle_rest_seconds':0. if self._oracle_rest_since is None else max(0.,float(self.data.time)-self._oracle_rest_since),
            'finger_free_seconds':self.finger_free_seconds(),
            'physics_valid':self._native_fault is None,'native_contact_peak_m':self._native_peak_penetration_m}

    def _update_rest(self):
        state=self.state()
        # Rest describes physical motion; release and page overlap are
        # independent evaluator predicates, not prerequisites for measuring it.
        arm_quiet=float(np.max(np.abs(self.data.qvel[self._native_vids])))<.1
        bodies=[self._obj_body_ids[str(i)] for i in range(8)]
        pose=(self.data.xpos[bodies].copy(),self.data.xquat[bodies].copy(),self.data.qpos[self._native_qids].copy())
        # A marker lying on the table chatters in single physics ticks, up to 11 mm/s
        # and 0.36 rad/s, every 65 ms, while staying put. The judge's clock therefore
        # bounds departure from the interval's starting pose, not instantaneous speed.
        # The judge's clock follows the markers only: the result is the page and
        # the markers, and an arm that keeps moving without touching them changes neither.
        # A marker the arm knocks still restarts the clock through its own pose.
        markers_only=(pose[0],pose[1],np.zeros_like(pose[2]))
        self._rest_since,self._rest_anchor=_advance_rest(float(self.data.time),self._rest_since,self._rest_anchor,True,markers_only,
            JUDGE_REST_ORIENTATION_DELTA_RAD)
        # The oracle ends its episode on this stricter clock; keeping it keeps oracle
        # lengths and recordings unchanged.
        speeds_quiet=all(m['linear_speed']<.002 and m['angular_speed']<.1 for m in state['markers'].values())
        self._oracle_rest_since,self._oracle_rest_anchor=_advance_rest(float(self.data.time),self._oracle_rest_since,self._oracle_rest_anchor,arm_quiet and speeds_quiet,pose)

    def _record_state(self):
        state=self.state()
        self.trajectory.tool_extra.setdefault('coloring_states',[]).append(state)
        self.trajectory.events=list(self._events)

    def _on_control_complete(self,action):
        self.trajectory.actions.append({'osc':np.asarray(action).tolist()})
        self.trajectory.times.append(float(self.data.time))
        self.trajectory.tool_xy.append(self._eef_pos()[:2].tolist())
        self._record_state()

    def _render_coloring(self,model,physics,picture,fills,time,flipped):
        scratch=self._mj.MjData(model)
        self._mj.mj_setState(model,scratch,physics,self._mj.mjtState.mjSTATE_INTEGRATION)
        self._mj.mj_forward(model,scratch)
        from .visual import canonical_room_layout
        canonical_room_layout(model,scratch)
        if self._room_audit_model is not model:
            from .visual import room_clearance
            audit=room_clearance(model,scratch)
            if not audit['passes']:
                raise ValueError(f'window/painting overlap: {audit}')
            self._room_audit_model=model
            self.room_audit=audit
        temporary=model is not self.model or not self._native_ready
        renderer=self._renderer if not temporary else None
        if renderer is None:
            width, height = self.native_render_size
            renderer=self._mj.Renderer(model,height=height,width=width)
            if not temporary:self._renderer=renderer
        tid=model.texture("coloring_art").id
        adr=int(model.tex_adr[tid]);h=int(model.tex_height[tid]);w=int(model.tex_width[tid])
        pixels=model.tex_data[adr:adr+h*w*3].reshape(h,w,3)
        image=ColoringState(picture).texture(time,fills)
        pixels[:]=image[::-1] if flipped else image
        try:
            renderer._gl_context.make_current()
            self._mj.mjr_uploadTexture(model,renderer._mjr_context,tid)
            renderer.update_scene(scratch,camera=self.camera_name,scene_option=self._native_scene_option)
            result=renderer.render().copy()
            if result.shape[:2] != (self.camera_height, self.camera_width):
                from PIL import Image
                result=np.asarray(Image.fromarray(result).resize((self.camera_width,self.camera_height),Image.Resampling.BOX))
            return result
        finally:
            if temporary:renderer.close()

    def policy_observation(self):
        self._require_native()
        model,physics=self.model,self.integration_state()
        picture=self.coloring.picture;flipped=self._texture_flipped
        fills,time=self.coloring.visual_snapshot(),float(self.data.time)
        render=lambda:self._render_coloring(model,physics,picture,fills,time,flipped)
        image=LazyFrame(render) if self.lazy_policy_frames else render()
        return {"family":"coloring","image":image,"state":self._control_state_vector().copy(),
            "action_contract":self.action_contract(),"command_memory":self.command_memory()}

    def render(self):
        return self._render_coloring(self.model,self.integration_state(),self.coloring.picture,self.coloring.visual_snapshot(),float(self.data.time),self._texture_flipped)

    def segmentation(self,physics=None):
        """Current geometry IDs for clip admission; never a policy observation."""
        if self._renderer is None:
            self.render()
        renderer=self._renderer
        data=self.data
        if physics is not None:
            data=self._mj.MjData(self.model)
            self._mj.mj_setState(self.model,data,physics,self._mj.mjtState.mjSTATE_INTEGRATION)
            self._mj.mj_forward(self.model,data)
        renderer._gl_context.make_current()
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data,camera=self.camera_name,scene_option=self._native_scene_option)
            return renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()

    def close(self):
        super().close()

    def step(self,action):
        from .generator import STEP_BUDGET
        if hasattr(self,'trajectory') and len(self.trajectory.actions)>=STEP_BUDGET:
            from vifbench.core.oracle import PhysicalActionIncompletableError
            raise PhysicalActionIncompletableError('color_regions mission-type step budget exhausted')
        try:
            return super().step(action)
        except Exception:
            states=self.trajectory.tool_extra.get('coloring_states',[])
            if states and self._native_fault is not None:states[-1]['physics_valid']=False
            raise

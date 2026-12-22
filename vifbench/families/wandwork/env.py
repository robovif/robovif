"""Public Panda dynamics, measured free-wand contact, and board-surface effects."""
import numpy as np
from vifbench.envs.native_panda import NativePandaPlant,FingerTool
from vifbench.envs.tabletop import Trajectory
from vifbench.envs.robot import LazyFrame
from .geometry import build_xml,JOINTS,INITIAL_Q,GRASP_R,DOCK,GRIP,WAND_R,STAR_COUNT,grip_roll
from .path import to_board,to_world,board_rotation,HOLDER

FINGERS=FingerTool(joint_names=('gripper0_right_finger_joint1','gripper0_right_finger_joint2'),
    actuator_names=('wandwork_left_motor','wandwork_right_motor'),
    contact_prefixes=('gripper0_right_finger1','gripper0_right_finger2'),
    open_positions=(.018,-.018),closed_positions=(0.,0.))

class WandworkEnv(NativePandaPlant):
    supports_osc_event_synthesis=True
    osc_event_synthesis_families=('wandwork',)
    osc_event_synthesis_contract='vifbench.wandwork.native_board_projection_contact.v1'
    def _configure_motion_ik(self,ik):
        from .motion import configure_ik
        return configure_ik(ik)
    def __init__(self,*,seed=0,camera_width=640,camera_height=512):
        super().__init__(camera_name='scene_camera',width=camera_width,height=camera_height)
        self.scene=None

    def reset(self,scene):
        subscriptions=(self._control_sample_callback,self._capture_callback,self._capture_interval)
        self.trajectory=Trajectory();self.scene=None;self._tip_id=None
        self.__dict__.pop('_wandwork_preflight_refusals',None)
        self.asset_bindings={};self._wandwork_xml=None
        self._native_initial_depth_observation=None;self._native_last_depth_observation=None
        try:
            from .glyphs import GLYPHS
            if (not 3<=len(scene.parts)<=6 or not set(scene.part_ids())<=set(GLYPHS)
                or scene.table.get('board_angle_deg')!=45. or scene.table.get('board_yaw')!=0.
                or any(p['yaw']!=0. for _,p in scene.parts)):
                raise ValueError('wandwork requires 3–6 upright known runes on its fixed 45-degree, square-to-table board')
            self.scene=scene
            from .holders import dock_positions,holder_rotations
            self.start_dock,self.end_dock=dock_positions(scene.table.get('mission_type','circling'))
            self.start_wand_r,self.end_wand_r=holder_rotations(scene.table.get('mission_type','circling'))
            if scene.table.get('mission_type')=='route':
                from .holders import ROUTE_NATIVE_LEDGER_SCHEMA,route_ledger_geometry
                self.trajectory.tool_extra['wandwork_native_schema']=ROUTE_NATIVE_LEDGER_SCHEMA
                self.trajectory.tool_extra['wandwork_native_ledger_geometry']=route_ledger_geometry()
            self._task=None;self._crystal_lit=False;self._progress_points=[];self.completed={};self._pending={};self._trail=[];self._last_progress_point=None
            self._route_word=[];self._route_armed=False;self._route_finished=False;self._route_seen=set()
            self._wand_in_hand=False
            self._last_native_time=-1.;self._rest_since=None;self._rest_anchor=None;self._tip_id=None
            from .provenance import asset_bindings
            self._wandwork_xml=build_xml(scene,FINGERS)
            self.asset_bindings=asset_bindings(self._wandwork_xml)
            self.initialize_native(self._wandwork_xml,tool=FINGERS,initial_arm_q=INITIAL_Q,
                object_bodies={'wand':'wand'},joint_names=JOINTS,site_name='gripper0_right_grip_site',
                ready_pose=(self.start_dock+self.start_wand_r@np.array([0,0,GRIP+.065]),self.start_wand_r@grip_roll(scene.table.get('mission_type'))@np.diag([1.,-1.,-1.])))
            if asset_bindings(self._wandwork_xml)!=self.asset_bindings:
                self.close();raise RuntimeError('external model assets changed during native reset')
            from vifbench.envs.render_style import apply_render_style
            apply_render_style(self.model)
            self._tip_id=self.model.site('wand_tip_site').id
            self._stone_origins={s['id']:self.data.xpos[self.model.body(f"stone_{s['id']}").id].copy() for s,_ in scene.parts}
            self._centers={s['id']:np.asarray(p['xy']) for s,p in scene.parts}
            from .loop_lights import TurnCounter
            self._loop_closures=TurnCounter(self._centers)
            self._loop_closures.push(to_board(self.tip()))
            from .room import check_room
            self.room_audit=check_room(self.model,self.data,scene.seed)
            self._record_native()
            self._record_state()
            return self.policy_observation()
        except Exception:
            try:self.close()
            except Exception:pass
            self._control_sample_callback,self._capture_callback,self._capture_interval=subscriptions
            raise

    def tip(self):return self.data.site_xpos[self._tip_id].copy()

    def _shaft_support_point(self):
        from .holders import SUPPORT_OFFSET_M
        body=self._obj_body_ids['wand']
        offset=SUPPORT_OFFSET_M if self.scene.table.get('mission_type')=='route' else .105
        return self.data.xpos[body]+self.data.xmat[body].reshape(3,3)[:,2]*offset

    def _record_native(self):
        now=float(self.data.time)
        if now<=self._last_native_time+1e-10:return
        self._last_native_time=now
        tip=self.tip();sides=self._contact_sides('wand');held=len(sides)==2
        event=None
        if held and self._native_aux_on and not self._wand_in_hand:
            self._wand_in_hand=True;event='pick'
        elif self._wand_in_hand and not sides:
            self._wand_in_hand=False;event='place'
        if event:
            self.trajectory.events.append({'kind':event,'obj_id':'wand','t':now-float(self._native_clock_origin),
                'native_time':now,'native_time_epoch':float(self._native_clock_origin),
                'tool_position':self._eef_pos().tolist(),'event_index':len(self.trajectory.events),
                'released':event=='place','success':True})
        displacement=max(float(np.linalg.norm(self.data.xpos[self.model.body('stone_'+i).id]-p)) for i,p in self._stone_origins.items())
        sample={'time':now,'tip_world':tip.tolist(),'held':bool(held),'released':not bool(sides),
                'maximum_stone_displacement_m':displacement}
        support=None
        if self.scene.table.get('mission_type')=='route':
            support=self._shaft_support_point();sample['shaft_support_world']=support.tolist()
            body=self._obj_body_ids['wand']
            qadr=int(self.model.jnt_dofadr[self.model.joint('wand_free').id])
            sample['wand_quaternion_wxyz']=self.data.xquat[body].tolist()
            sample['wand_free_velocity']=self.data.qvel[qadr:qadr+6].tolist()
        self.trajectory.tool_extra.setdefault('wandwork_native',[]).append(sample)
        # Final half-second concerns the released wand. Its speed and pose
        # departure checks reject slow drift, including while the arm retreats.
        qadr=int(self.model.jnt_dofadr[self.model.joint('wand_free').id])
        velocity=self.data.qvel[qadr:qadr+6]
        quiet=(not sides and np.linalg.norm(tip-self.end_dock)<=.004 and np.linalg.norm(velocity[:3])<.002
               and np.linalg.norm(velocity[3:])<.1)
        if support is not None:
            from .holders import SUPPORT_OFFSET_M,SEAT_TOLERANCE
            quiet=quiet and np.linalg.norm(support-(self.end_dock+self.end_wand_r[:,2]*SUPPORT_OFFSET_M))<=SEAT_TOLERANCE
        if not quiet:self._rest_since=None;self._rest_anchor=None
        else:
            body=self._obj_body_ids['wand'];quat=self.data.xquat[body].copy()
            moved=self._rest_anchor is None
            if self._rest_anchor is not None:
                p,q=self._rest_anchor
                moved=(np.linalg.norm(tip-p)>.0005 or abs(quat@q)<np.cos(.01/2))
            if moved:self._rest_since=now;self._rest_anchor=(tip.copy(),quat)

    def _on_native_contacts(self,sample):
        if self._native_initializing or self._tip_id is None:return
        self._record_native()
        self._update_progress()

    def _update_progress(self):
        point=to_board(self.tip());held=len(self._contact_sides('wand'))==2
        previous=self._last_progress_point
        self._last_progress_point=point.copy()
        # The same per-sample tip path the evaluator reads from the ledger.
        self.__dict__.setdefault('_progress_points',[]).append(point.copy())
        route_mode=getattr(self,'scene',None) is not None and self.scene.table.get('mission_type')=='route'
        if route_mode:
            self.completed={}
            if previous is not None:
                for identity,c in self._centers.items():
                    if identity in self._route_seen or not previous[0]>c[0]>=point[0]:continue
                    t=(c[0]-previous[0])/(point[0]-previous[0])
                    y=previous[1]+t*(point[1]-previous[1])
                    self._route_seen.add(identity)
                    self.trajectory.events.append({'kind':'route_pass','identity':identity,
                        'action':'U' if y>c[1] else 'D','t':float(self.data.time),
                        'event_index':len(self.trajectory.events)})
        else:
            route=self._task.mission['route'] if self._task is not None else ()
            for closure in self._loop_closures.push(point,time=float(self.data.time)):
                self.trajectory.events.append(dict(kind='loop_closure',t=float(self.data.time),
                    event_index=len(self.trajectory.events),**closure))
            current=self._loop_closures.credited(route)
            for identity in set(current)-set(self.completed):
                self.trajectory.events.append({'kind':'rune','identity':identity,'action':current[identity],
                    't':float(self.data.time),'event_index':len(self.trajectory.events)})
            self.completed={i:{'action':a,'time':self.completed.get(i,{}).get('time',float(self.data.time))}
                            for i,a in current.items()}
        if held and .040<=point[2]<=.090 and np.all(abs(point[:2])<=[.240,.174]):
            if not self._trail or np.linalg.norm(point[:2]-self._trail[-1][1])>.007:
                self._trail.append((float(self.data.time),point[:2].copy()))
        lifetime=.65 if route_mode else 7.
        self._trail=[x for x in self._trail if float(self.data.time)-x[0]<lifetime]

    def state(self):
        held=bool(self._contact_sides('wand'));docked=np.linalg.norm(self.tip()-self.end_dock)<=.004
        support_error=None
        if self.scene.table.get('mission_type')=='route':
            from .holders import SUPPORT_OFFSET_M,SEAT_TOLERANCE
            support_error=float(np.linalg.norm(self._shaft_support_point()-(self.end_dock+self.end_wand_r[:,2]*SUPPORT_OFFSET_M)))
            docked=docked and support_error<=SEAT_TOLERANCE
        settled=0. if self._rest_since is None else max(0.,float(self.data.time)-self._rest_since)
        state={'timestamp':float(self.data.time),'released':not held,'docked':bool(docked),'dock_world':self.end_dock.tolist(),
                'start_dock_world':self.start_dock.tolist(),'start_holder_empty':bool(np.linalg.norm(self.tip()-self.start_dock)>.004),
                'settled_seconds':settled,'lit_runes':sorted(self.completed),
                'crystal_lit':bool(self._crystal_lit),
                'physics_valid':self._native_fault is None,'native_contact_peak_m':self._native_peak_penetration_m}
        if support_error is not None:state['shaft_support_error_m']=support_error
        return state

    def bind_task(self,task):
        """Bind the requested action counts for feedback, never oracle labels."""
        from dataclasses import replace
        self._task=replace(task,test_scene=self.scene)

    def _update_crystal(self):
        # Feedback follows the same full native verdict as scoring. An
        # unbound environment has no mission and cannot assert success.
        state=self.state()
        if self._task is None:
            self._crystal_lit=False
        elif state['released'] and state['docked'] and state['settled_seconds']>=.5-1e-8:
            from .evaluator import WandworkEvaluator
            self._crystal_lit=bool(WandworkEvaluator(contact_mode=self.contact_mode).score(self.trajectory,
                dict(state,crystal_lit=True),self._task).success)
        else:self._crystal_lit=False
        if self._crystal_lit:self._trail=[]

    def _record_state(self):
        self.trajectory.tool_extra.setdefault('wandwork_states',[]).append(self.state())

    def _on_control_complete(self,action):
        self.trajectory.actions.append({'osc':np.asarray(action).tolist()})
        self.trajectory.times.append(float(self.data.time));self.trajectory.tool_xy.append(self.tip()[:2].tolist())
        self.trajectory.tool_extra.setdefault('eef_world',[]).append(self._eef_pos().tolist())
        self.trajectory.tool_extra.setdefault('arm_q',[]).append(self.data.qpos[self._native_qids].tolist())
        self._update_crystal()
        self._record_state()

    def step(self,action):
        try:return super().step(action)
        except Exception:
            # A failed late tick must remain visible to saved-trajectory
            # rescoring even if it occurred after a successful final frame.
            if self._native_fault is not None:
                self.trajectory.tool_extra['wandwork_terminal_fault']=[str(self._native_fault)]
                if self._tip_id is not None:self._record_state()
            raise

    def _render_wandwork(self,model,physics,completed,trail,time,released,dock_world,crystal_lit=False):
        # A saved frame owns its scene endpoint, even after another reset.
        scratch=self._mj.MjData(model)
        self._mj.mj_setState(model,scratch,physics,self._mj.mjtState.mjSTATE_INTEGRATION)
        self._mj.mj_forward(model,scratch)
        original_rgba=model.mat_rgba.copy();original_emission=model.mat_emission.copy()
        geom_rgba=model.geom_rgba.copy()
        temporary=model is not self.model or not self._native_ready
        renderer=None if temporary else self._renderer
        try:
            for identity in completed:
                mat=model.mat(identity+'_inlay').id
                model.mat_rgba[mat]=[.78,.66,.43,1.];model.mat_emission[mat]=.35
            if crystal_lit:
                mat=model.mat('wandwork_crystal').id
                model.mat_rgba[mat]=[.45,.59,.49,1];model.mat_emission[mat]=.18
            lifetime=.65 if self._mj.mj_name2id(model,self._mj.mjtObj.mjOBJ_GEOM,'holder_start_floor')>=0 else 7.
            for j,(birth,xy) in enumerate(trail[-STAR_COUNT:]):
                age=time-birth
                if not 0<=age<lifetime:continue
                gid=model.geom(f'star_{j}').id
                # Retain MuJoCo's compiled mesh centring/principal-axis
                # compensation. Only translate the original board-surface geom.
                scratch.geom_xpos[gid]+=board_rotation()@np.r_[xy,0.]
                model.geom_rgba[gid]=[.95,.79,.40,float((1-age/lifetime)**1.5)*.8]
            if renderer is None:
                renderer=self._mj.Renderer(model,height=512,width=640)
                if not temporary:self._renderer=renderer
            renderer.update_scene(scratch,camera=self.camera_name,scene_option=self._native_scene_option)
            frame=renderer.render().copy()
            if (self.camera_width,self.camera_height)!=(640,512):
                from PIL import Image
                frame=np.asarray(Image.fromarray(frame).resize((self.camera_width,self.camera_height),Image.Resampling.BOX))
            return frame
        finally:
            model.mat_rgba[:]=original_rgba;model.mat_emission[:]=original_emission;model.geom_rgba[:]=geom_rgba
            if temporary and renderer is not None:renderer.close()

    def render(self):return self._render_wandwork(self.model,self.integration_state(),dict(self.completed),list(self._trail),float(self.data.time),not bool(self._contact_sides('wand')),self.end_dock.copy(),self._crystal_lit)

    def policy_observation(self):
        model=self.model;physics=self.integration_state();done=dict(self.completed);trail=list(self._trail);time=float(self.data.time)
        released=not bool(self._contact_sides('wand'));dock_world=self.end_dock.copy();crystal_lit=getattr(self,'_crystal_lit',False)
        render=lambda:self._render_wandwork(model,physics,done,trail,time,released,dock_world,crystal_lit)
        image=LazyFrame(render) if self.lazy_policy_frames else render()
        return {'family':'wandwork','image':image,
                'state':self._control_state_vector().copy(),'action_contract':self.action_contract(),'command_memory':self.command_memory()}

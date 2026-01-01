"""Physical pouring frontend on the shared native Panda plant.

Requires the motion-solver dependency until it lands on main. There is no
kinematic fallback: an unavailable solver fails explicitly.
"""
from __future__ import annotations
import math
import numpy as np
import mujoco
from vifbench.envs.native_panda import NativePandaPlant
from vifbench.envs.robot import ROBOT_CAMERA
from .geometry import build_xml, HOME, GRIP, TIP, Z, FLOOR, RIM, CUP_RADIUS, TEA, GRASP_R, HOME_YAW, rz, MOUTH_NORMAL, OUTLET_EXIT_X, SPOUT_ROOT


def surface_height(count):
    # All quantities in the accepted full band have one visible end state.
    level=12 if 11<=count<=13 else count
    return FLOOR+.004+.002*level


class PourTrajectory(dict):
    @property
    def actions(self):return self["actions"]

    @property
    def events(self):return []

    @property
    def tool_xy(self):return [r["grip"][:2] for r in self["frames"]]


class PourMannerEnv(NativePandaPlant):
    supports_osc_event_synthesis=True
    osc_event_synthesis_families=frozenset({'pour_manner'})
    osc_event_synthesis_contract='pour_manner.physics_trace.v1'
    def __init__(self, *, seed=0):
        super().__init__(camera_name=ROBOT_CAMERA)
        self.seed=int(seed)
        self.frames=[]
        self.actions=[]
        self.phase='reset'

    def _native_ik_solver(self):
        from .motion import PourIK
        return PourIK(self)

    def _native_additional_arm_torque(self):
        # Gravity of a genuinely supported free body reaches the arm through
        # contact, not through its nominal articulated-tree gravity model.
        # Compensate that wrench at the tool; the pot remains a free body.
        if not self._native_aux_on or not hasattr(self,'pot_id') or self._contact_sides('pot')!={'1','2'}:
            return None
        force=-float(self.model.body_mass[self.pot_id])*np.asarray(self.model.opt.gravity)
        moment=np.cross(self.data.xipos[self.pot_id]-self._eef_pos(),force)
        return self.controller.J_full.T@np.r_[force,moment]

    def reset(self,scene):
        self.scene=scene;self.seed=scene.seed
        from .provenance import freeze_assets,verify_assets,model_asset_lock
        with model_asset_lock(scene.uid):
            xml,tool=build_xml(scene)
            xml,self.asset_bindings=freeze_assets(xml)
        self.xml=xml
        self.frames=[];self.actions=[];self.pot_cup_hits=[]
        self.outlet_events=[];self._released_beads=set();self._previous_local=None;self.support_contacts=[]
        self.xy=np.array([pose['xy'] for _,pose in scene.parts])
        self.inventory=[spec['id'] for spec,_ in scene.parts]
        if hasattr(self,'pot_id'):del self.pot_id
        self.initialize_native(xml,tool=tool,initial_arm_q=[0,-.5,0,-2.3,0,1.8,.8],
            object_bodies={'pot':'pot'},site_name='gripper0_right_grip_site',
            joint_names=tuple(f'robot0_joint{i}' for i in range(1,8)),
            ready_pose=(np.array([-.18,-.12,Z+.24]),rz(HOME_YAW)@GRASP_R))
        if not verify_assets(self.asset_bindings):raise RuntimeError('pouring assets changed during model load')
        # The free pot adds rotational inertia through contact. These fixed
        # public-controller gains apply equally to policies and the oracle.
        self.controller.kp[3:6]=900.
        self.controller.kd[3:6]=90.
        self.pot_id=self.model.body('pot').id
        self.bead_ids=[self.model.body(f'bead{j}').id for j in range(len(scene.parts)*12)]
        self.bead_dofs=[int(self.model.jnt_dofadr[self.model.joint(f'bead_joint{j}').id]) for j in range(len(self.bead_ids))]
        self.xy=np.array([pose['xy'] for _,pose in scene.parts])
        self.inventory=[spec['id'] for spec,_ in scene.parts]
        self._fluid_force=np.zeros(self.model.nv)
        self._native_scene_option.geomgroup[4]=0
        self._native_scene_option.geomgroup[3]=0
        from .motion import PourIK
        self._motion_setpoint.ik=PourIK(self)
        from .angular_feedforward import install
        install(self)
        self.visual_robot_geoms=np.array([g for g in range(self.model.ngeom)
            if (self.model.geom(g).name or '').startswith(('robot0_','gripper0_'))
            and self.model.geom_group[g]==1 and self.model.geom_rgba[g,3]>.01],dtype=int)
        self.visual_pot_geoms=np.array([g for g in self._native_object_geoms['pot']
            if self.model.geom_group[g]==1],dtype=int)
        self.maximum_visual_depth_m=0.;self.visual_geometry_observations=0;self.visual_depth_pair=None
        self._check_visual_depth()
        self.handle_geoms=frozenset(g for g in self._native_object_geoms['pot'] if (self.model.geom(g).name or '').startswith('handle'))
        self._observe_outlet()
        self._snapshot()
        return self.policy_observation()

    def step(self,action):
        from .protocol import STEP_BUDGET
        from vifbench.core.oracle import OracleIncompletableError
        if len(self.actions)>=STEP_BUDGET:
            raise OracleIncompletableError('pour_tea step budget exceeded')
        return super().step(action)

    def _on_native_contacts(self,sample):
        if not hasattr(self,'pot_id'):return
        self._observe_outlet()
        self._check_visual_depth()
        self._update_moving_medium()
        support_force=0.;surfaces=set()
        for c in sample.contacts:
            if not c.active or c.force_torque_contact_frame[0]<=1e-9:continue
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if int(self.model.geom_bodyid[a])!=self.pot_id:continue
                name=self.model.geom(b).name or ''
                if name in ('table_collision','pot_mat') or name.startswith('tray_'):
                    support_force+=max(0.,c.force_torque_contact_frame[0]);surfaces.add(name)
                body=self.model.body(int(self.model.geom_bodyid[b])).name or ''
                if body.startswith('cup'):
                    self.pot_cup_hits.append(dict(time=sample.time,pair=[self.model.geom(a).name,self.model.geom(b).name]))
        if support_force>.05:
            self.support_contacts.append(dict(time=sample.time,force=support_force,surfaces=sorted(surfaces)))

    def _update_moving_medium(self):
        # Viscous resistance inside the vessel is relative to the moving pot,
        # rather than to a stationary world. No positions/velocities are set.
        d=self.data;m=self.model;p=d.xpos[self.pot_id];R=d.xmat[self.pot_id].reshape(3,3)
        balls=d.xpos[self.bead_ids];local=(balls-p)@R
        inside_body=np.sum(((local-np.array([0.,0.,.053]))/np.array([.055,.053,.050]))**2,axis=1)<=1.02
        axis=TIP-SPOUT_ROOT;u=np.clip((local-SPOUT_ROOT)@axis/float(axis@axis),0.,1.)
        centreline=SPOUT_ROOT+u[:,None]*axis
        inside_spout=(np.linalg.norm(local-centreline,axis=1)<=.0055)&((local-TIP)@MOUTH_NORMAL<=.00075)
        active=(inside_body|inside_spout)&np.array([i not in self._released_beads for i in range(len(balls))])
        dof=int(m.jnt_dofadr[m.body_jntadr[self.pot_id]])
        omega=R@d.qvel[dof+3:dof+6]
        carrier=d.qvel[dof:dof+3]+np.cross(np.broadcast_to(omega,balls.shape),balls-p)
        indices=np.asarray(self.bead_dofs)
        damping=m.dof_damping[indices]
        force=np.zeros(m.nv)
        force[(indices[:,None]+np.arange(3))]=np.where(active[:,None],damping[:,None]*carrier,0.)
        velocity=d.qvel[indices[:,None]+np.arange(3)]
        # A fixed cup has a lower effective translational drag (10/s), so
        # deposited grains settle promptly rather than creeping in arches.
        # This compensates part of native ambient damping: combined drag
        # remains dissipative. Selection is geometric, independent of mission.
        in_cup=np.any((np.linalg.norm(balls[:,None,:2]-self.xy[None,:,:],axis=2)<=.029)
                      &(balls[:,None,2]>=FLOOR+.003)&(balls[:,None,2]<=RIM-.0035),axis=1)&~active
        compensation=np.maximum(0.,damping-10.*m.body_mass[self.bead_ids])
        force[indices[:,None]+np.arange(3)]+=np.where(in_cup[:,None],compensation[:,None]*velocity,0.)
        reaction=np.where(active[:,None],damping[:,None]*(velocity-carrier),0.)
        mujoco.mj_applyFT(m,d,reaction.sum(axis=0),np.cross(balls-p,reaction).sum(axis=0),p,self.pot_id,force)
        d.qfrc_applied[:]+=force-self._fluid_force
        self._fluid_force=force

    def _check_visual_depth(self):
        # Query visual meshes too: their shape may differ from collision pads.
        a=self.visual_robot_geoms;b=self.visual_pot_geoms
        delta=self.data.geom_xpos[a,None,:]-self.data.geom_xpos[b][None,:,:]
        bound=self.model.geom_rbound[a,None]+self.model.geom_rbound[b][None,:]+.001
        rows,cols=np.where(np.einsum('ijk,ijk->ij',delta,delta)<bound*bound)
        self.visual_geometry_observations+=1
        for i,j in zip(rows,cols):
            left,right=int(a[i]),int(b[j])
            distance=float(mujoco.mj_geomDistance(self.model,self.data,left,right,.001,None))
            if not math.isfinite(distance):
                from vifbench.envs.contact_mode import ContactMode, PolicyPhysicsError
                if self.contact_mode is ContactMode.POLICY_EVALUATION:
                    raise PolicyPhysicsError('nonfinite visual geometry distance')
                raise RuntimeError('nonfinite visual geometry distance')
            depth=max(0.,-distance)
            if depth>self.maximum_visual_depth_m:
                self.maximum_visual_depth_m=depth
                self.visual_depth_pair=[self.model.geom(left).name,self.model.geom(right).name]
            self._track_policy_penetration(depth)
            if depth>self.contact_limit_m+1e-9:
                from vifbench.envs.native_panda import NativePhysicalActionError
                raise self._contact_failure(NativePhysicalActionError(f'visual robot/pot geometry exceeds {self.contact_limit_m * 1000:g} mm',
                    diagnostics=dict(depth_m=depth,pair=self.visual_depth_pair,time=float(self.data.time))))

    def _observe_outlet(self):
        p=self.data.xpos[self.pot_id];R=self.data.xmat[self.pot_id].reshape(3,3)
        local=(self.data.xpos[self.bead_ids]-p)@R
        if self._previous_local is not None:
            crossed=np.flatnonzero((local[:,0]>=OUTLET_EXIT_X)
                                   &(self._previous_local[:,0]<OUTLET_EXIT_X)
                                   &(np.linalg.norm(local-TIP,axis=1)<.035))
            for b in crossed:
                if int(b) not in self._released_beads:
                    self._released_beads.add(int(b))
                    self.outlet_events.append(dict(ball=int(b),time=float(self.data.time),
                        pot=p.tolist(),rot=R.tolist(),previous_local=self._previous_local[b].tolist(),
                        local=local[b].tolist()))
        self._previous_local=local.copy()

    def _on_control_complete(self,action):
        self.actions.append(np.asarray(action).tolist())
        self._snapshot()

    def handle_contact_forces(self):
        forces=np.zeros(2)
        for c in self._native_contacts:
            if not c.active or c.distance_m>1e-9:continue
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if b in self.handle_geoms:
                    for side,geoms in enumerate(self._native_contact_sides):
                        if a in geoms:forces[side]+=max(0.,c.force_torque_contact_frame[0])
        return forces

    def handle_contact_sides(self):
        sides=set()
        for c in self._native_contacts:
            if not c.active or c.distance_m>1e-9 or c.force_torque_contact_frame[0]<=1e-9:continue
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if b in self.handle_geoms:
                    for side,geoms in zip(('1','2'),self._native_contact_sides):
                        if a in geoms:sides.add(side)
        return sides

    def _snapshot(self):
        if not hasattr(self,'pot_id'):return
        d=self.data;p=self.pot_id
        self.frames.append(dict(time=float(d.time),pot=d.xpos[p].tolist(),
            rot=d.xmat[p].reshape(3,3).tolist(),grip=self._eef_pos().tolist(),
            grip_rot=self._eef_matrix().tolist(),q=d.qpos[self._native_qids].tolist(),
            grip_sides=sorted(self.handle_contact_sides()),
            closed=bool(self._motion_setpoint._grip_closing),
            finger_free_seconds=self.finger_free_seconds(),
            beads=d.xpos[self.bead_ids].tolist(),
            bead_vel=[d.qvel[v:v+3].tolist() for v in self.bead_dofs],
            phase=self.phase,penetration=float(max(self._native_peak_conservative_penetration_m,self.maximum_visual_depth_m)),
            geometry_complete=bool(self._native_geometry_complete and self.visual_geometry_observations>=25*len(self.actions)+1)))

    def trace(self):
        return PourTrajectory(evaluation_contract='pour_tea.native_state.v1',frames=self.frames,xy=self.xy.tolist(),inventory=self.inventory,
                    home=HOME.tolist(),rim=RIM,floor=FLOOR,actions=self.actions,
                    pot_cup_hits=self.pot_cup_hits,outlet_events=self.outlet_events,
                    native_fault=getattr(self,'_native_fault',None),support_contacts=self.support_contacts,
                    maximum_visual_depth_m=getattr(self,'maximum_visual_depth_m',None),
                    visual_geometry_observations=getattr(self,'visual_geometry_observations',0))

    @property
    def trajectory(self):return self.trace()
    def state(self):return self.native_state()

    @staticmethod
    def _view_context(model,data):
        beads=[model.body(i).id for i in range(model.nbody) if (model.body(i).name or '').startswith('bead')]
        cups=sorted((model.body(i).name for i in range(model.nbody)
                     if (model.body(i).name or '').startswith('cup')
                     and (model.body(i).name or '')[3:].isdigit()),key=lambda s:int(s[3:]))
        xy=np.array([data.xpos[model.body(name).id,:2] for name in cups])
        dofs=[int(model.jnt_dofadr[model.body_jntadr[b]]) for b in beads]
        return beads,dofs,model.body('pot').id,xy

    def tea_state(self,data=None):
        d=self.data if data is None else data
        bead_ids,bead_dofs,pot_id,xy=self._view_context(d.model,d)
        balls=d.xpos[bead_ids]
        counts=[int(np.sum((np.linalg.norm(balls[:,:2]-c,axis=1)<=.029)
                &(balls[:,2]>=FLOOR+.003)&(balls[:,2]<=RIM-.0035))) for c in xy]
        p=d.xpos[pot_id];R=d.xmat[pot_id].reshape(3,3);spout=p+R@TIP
        stream=None
        def drift(t,rate):
            return -np.expm1(-rate*t)/rate if rate>1e-10 else t
        def flight(z,v,height,rate):
            lo,hi=0.,1.
            for _ in range(28):
                mid=(lo+hi)/2;u=drift(mid,rate)
                target=z+v*u-9.81/rate*(mid-u) if rate>1e-10 else z+v*mid-4.905*mid*mid
                if target>height:lo=mid
                else:hi=mid
            return (lo+hi)/2
        for b,vadr in enumerate(bead_dofs):
            bp=balls[b];v=d.qvel[vadr:vadr+3]
            local=R.T@(bp-p)
            if not (v[2]<-.03 and R[2,2]<math.cos(math.radians(20))
                    and local[0]>=TIP[0]-.006 and RIM-.0035<bp[2]<spout[2]+.008
                    and np.linalg.norm(bp-spout)<.065):continue
            rate=float(d.model.dof_damping[vadr]/d.model.body_mass[bead_ids[b]])
            if rate>1e-10:
                # Rewind this damped free particle; an unrelated cup rebound
                # or a leak below the reservoir cannot invent an outlet stream.
                back=np.linspace(0.,.3,61);u=np.expm1(rate*back)/rate
                past=np.c_[bp[0]-v[0]*u,bp[1]-v[1]*u,
                           bp[2]-(v[2]+9.81/rate)*u+9.81/rate*back]
                if np.min(np.linalg.norm(past-spout,axis=1))>.018:continue
            elif abs(bp[2]+v[2]**2/(2*9.81)-spout[2])>.008:continue
            dt=flight(bp[2],v[2],RIM,rate)
            pred=bp[:2]+v[:2]*drift(dt,rate)
            i=int(np.argmin(np.linalg.norm(xy-pred,axis=1)))
            height=surface_height(counts[i]) if np.linalg.norm(pred-xy[i])<.029 else FLOOR
            dt=flight(bp[2],v[2],height,rate)
            stream=(spout,np.r_[bp[:2]+v[:2]*drift(dt,rate),height]);break
        return counts,stream

    def _render_state(self,model,physics):
        scratch=mujoco.MjData(model)
        mujoco.mj_setState(model,scratch,physics,mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model,scratch)
        temporary=model is not self.model
        renderer=mujoco.Renderer(model,height=512,width=640) if temporary else self._renderer
        if renderer is None:
            renderer=mujoco.Renderer(model,height=512,width=640)
            self._renderer=renderer
        renderer.update_scene(scratch,camera=self.camera_name,scene_option=self._native_scene_option)
        self._augment_tea_scene(renderer,model,scratch)
        try:return renderer.render().copy()
        finally:
            if temporary:renderer.close()

    def _augment_tea_scene(self,renderer,model,scratch):
        counts,stream=self.tea_state(scratch)
        scene=renderer.scene
        xy=self._view_context(model,scratch)[3]
        for k in range(scene.ngeom):
            g=scene.geoms[k]
            if g.objtype!=mujoco.mjtObj.mjOBJ_GEOM:continue
            name=model.geom(g.objid).name or ''
            if name.startswith('tea_surface'):
                i=int(name[len('tea_surface'):]);count=counts[i]
                g.pos[:]=[*xy[i],surface_height(count)] if count else [0,0,-10]
                g.size[:]=[CUP_RADIUS-.002,CUP_RADIUS-.002,.0003]
                g.rgba[3]=1 if count else 0
            elif name=='tea_stream':
                g.rgba[3]=1 if stream else 0
                if stream:mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0025,*stream)

    def action_contract(self):
        result=super().action_contract()
        result['angular_velocity_feedforward']='guarded world pose difference at 20 Hz'
        result['maximum_angular_goal_lead_rad']=.5
        result['orientation_kp']=[900.,900.,900.]
        result['orientation_kd']=[90.,90.,90.]
        result['payload_gravity_compensation']='live bilateral contact, through clipped arm motor torques'
        return result

    def close(self):
        from .angular_feedforward import remove
        remove(self)
        super().close()

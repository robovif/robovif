"""Private full-physics lookahead; it never restores or writes live state."""
from __future__ import annotations
import copy
import gc
import hashlib
import math
from contextlib import contextmanager
import numpy as np
import mujoco
from .env import PourMannerEnv
from vifbench.envs.native_panda import NativeContact,NativeContactSample


# These checks require the completed mission. Every other reason is already
# binding during a carry or a dose; in particular, process failures cannot be
# repaired by serving the remaining cups.
PENDING_COMPLETION = frozenset({
    'unserved cup','fill quantity','spills','unreleased supply','cup order','cup sides',
    'cup inventory','pot never set down','pot unsupported at judgement','pot off mat',
    'pot not upright','gripper not released','tea not settled','pot not settled','pot rotating',
})


class _ForecastEnv(PourMannerEnv):
    """Uncertified proposals; accepted candidates are replayed strictly."""
    _proposal_only=False

    def _check_visual_depth(self):
        if not self._proposal_only:return super()._check_visual_depth()

    def _observe_contacts(self,phase,*,notify):
        if not self._proposal_only:return super()._observe_contacts(phase,notify=notify)
        d=self.data
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or not math.isfinite(float(d.time)):
            raise self._native_physical_error('nonfinite private proposal state')
        rows=[];peak=0.
        for index in range(int(d.ncon)):
            c=d.contact[index];a,b=int(c.geom1),int(c.geom2)
            if not np.isfinite(c.dist) or not np.isfinite(c.pos).all() or not np.isfinite(c.frame).all():
                raise self._native_physical_error('nonfinite private proposal contact')
            peak=max(peak,max(0.,-float(c.dist)))
            if a in self._proposal_material_geoms or b in self._proposal_material_geoms:continue
            force=np.zeros(6);mujoco.mj_contactForce(self.model,d,index,force)
            if not np.isfinite(force).all():raise self._native_physical_error('nonfinite private proposal force')
            rows.append(NativeContact(a,b,float(c.dist),tuple(map(float,c.pos)),tuple(map(float,c.frame[:3])),
                tuple(map(float,force)),int(c.efc_address)>=0,None,None,False,'private_proposal_uncertified'))
        self._publish_contact_depths(phase,peak,0.,peak,0,int(d.ncon),False)
        if peak>.001+1e-9:raise self._native_physical_error('private proposal exceeds native 1 mm cap')
        sample=NativeContactSample(float(d.time),.002 if notify else 0.,tuple(rows),peak,
            geometry_unavailable_contacts=int(d.ncon),geometry_complete=False,observation_phase=phase)
        if phase!='raw_step':self._native_contacts=sample.contacts
        if notify:self._on_native_contacts(sample)
        return sample


def _digest(env):
    digest=hashlib.sha256(env.integration_state().tobytes())
    # Public inverse/controller memory and material-force ownership determine
    # subsequent physics too, even when the current MuJoCo state is identical.
    for name in ('pos','rot','posture_q','posture_velocity','posture_target_velocity',
                 'posture_acceleration','_posture_previous_valid_q','_posture_elapsed',
                 'posture_failures','_grip_closing','cartesian_velocity','cartesian_net_lead','_pour_reference_omega'):
        value=getattr(env._motion_setpoint,name,None)
        digest.update(name.encode());digest.update(np.asarray(value).tobytes() if isinstance(value,np.ndarray) else repr(value).encode())
    digest.update(env._fluid_force.tobytes())
    if env._previous_local is not None:digest.update(env._previous_local.tobytes())
    digest.update(repr(sorted(env._released_beads)).encode())
    for name,value in sorted(vars(env.controller).items()):
        if isinstance(value,np.ndarray):digest.update(name.encode());digest.update(value.tobytes())
        elif isinstance(value,(int,float,bool,str,type(None))):digest.update(name.encode());digest.update(repr(value).encode())
    return digest.hexdigest()


class CutPredictor:
    def __init__(self,source,*,screen_proposals=False):
        self.screen_proposals=screen_proposals
        self.env=_ForecastEnv();self.env.reset(source.scene)
        if self.env.xml!=source.xml:raise RuntimeError('lookahead model differs from live model')
        from robosuite.utils.binding_utils import MjSim
        from .motion import PourIK
        simulator=MjSim(source.model)
        self.env.model=source.model;self.env.sim=simulator;self.env._backend.sim=simulator
        self.env.data=simulator.data._data;self.env.controller.sim=simulator
        self.env._motion_setpoint.ik=PourIK(self.env)
        self.env._proposal_material_geoms=frozenset(self.env.model.geom(f'bead{i}').id for i in range(len(source.bead_ids)))

    def restore(self,source,*,proposal=False):
        target=self.env
        target._proposal_only=False
        if source._native_fault is not None:raise RuntimeError('lookahead requires a clean live source')
        if source.model is not target.model:raise ValueError('cut predictor cannot cross model resets')
        target.data=copy.copy(source.data)
        target.sim.data._data=target.data
        # These are controller/physics ownership state, not oracle targets.
        for name in ('pos','rot','posture_q','posture_velocity','posture_target_velocity',
                     'posture_acceleration','_posture_previous_valid_q','_posture_elapsed',
                     'posture_failures','_grip_closing','cartesian_velocity','cartesian_net_lead',
                     '_recent_touch_contacts','contact_guard_history_steps','contact_guard_proximity_steps',
                     '_pour_reference_omega'):
            if hasattr(source._motion_setpoint,name):
                setattr(target._motion_setpoint,name,copy.deepcopy(getattr(source._motion_setpoint,name)))
        for name in ('_native_aux_on','_native_last_aux','_native_finger_goal','_native_clock_origin',
                     '_sim_time','_native_contacts','_native_last_finger_contact','_fluid_force','_released_beads','_previous_local',
                     'maximum_visual_depth_m','visual_geometry_observations','visual_depth_pair'):
            setattr(target,name,copy.deepcopy(getattr(source,name)))
        target._native_fault=None
        target.outlet_events=copy.deepcopy(source.outlet_events)
        target.support_contacts=copy.deepcopy(source.support_contacts);target.pot_cup_hits=copy.deepcopy(source.pot_cup_hits)
        target.actions=copy.deepcopy(source.actions);target.frames=copy.deepcopy(source.frames)
        for name,value in vars(source).items():
            if name.startswith(('_native_peak_','_native_tick_','_native_depth_','_native_last_depth',
                                '_native_geometry_','_motion_substep_')) or name=='_native_last_tick':
                setattr(target,name,copy.deepcopy(value))
        target.phase='lookahead'
        # Native OSC retains its null-space target and velocity references.
        # Copy values only; bound methods and simulator handles stay private.
        from vifbench.envs.cartesian_velocity import install_cartesian_velocity,remove_cartesian_velocity
        if hasattr(source.controller,'_vif_cartesian_velocity_installation'):
            install_cartesian_velocity(target.controller,source._motion_setpoint.goal_offset)
        else:remove_cartesian_velocity(target.controller)
        for name,value in list(vars(target.controller).items()):
            if isinstance(value,(np.ndarray,int,float,bool,str,type(None))) and name not in vars(source.controller):
                delattr(target.controller,name)
        # One memo preserves aliases such as initial_ref_pos is ref_pos.
        # Copying arrays one at a time silently breaks those native aliases.
        state={name:value for name,value in vars(source.controller).items()
               if isinstance(value,(np.ndarray,int,float,bool,str,type(None)))}
        for name,value in copy.deepcopy(state).items():setattr(target.controller,name,value)
        gc.collect()
        target._proposal_only=proposal
        return target

    @staticmethod
    def _execute(target,solver,plan,proposal):
        if not proposal:return solver.execute(target,copy.deepcopy(plan))
        from vifbench.motion import MotionPlanningError
        for index,sample in enumerate(plan.samples):
            sp=target._motion_setpoint;failures=sp.posture_failures
            target.step({'osc':sp.oracle_action(sample.position,sample.rotation,sample.aux).tolist()})
            bridge=plan.diagnostics.get('cargo_reference_bridge',{})
            transition=bridge.get('status')=='reference_curve_verified' and index<2
            if sp.posture_failures!=failures or np.max(np.abs(sp.posture_q-sample.q))>(.001 if transition else .0001):
                raise MotionPlanningError('private proposal public inverse departed from reference')

    @contextmanager
    def live_check(self,source,segment):
        expected=getattr(self,segment+'_hashes')
        previous=source._control_sample_callback;observed=[]
        disturbance=getattr(source,'_motion_disturbance_serial',0)
        def mismatch(message):
            if (getattr(source,'_motion_disturbance_serial',0)!=disturbance
                    or getattr(source,'_motion_action_substitution_pending',False)):
                from vifbench.motion import MotionPlanningError
                raise MotionPlanningError('forecast invalidated by external action substitution')
            raise RuntimeError(message)
        def record(sample):
            if previous is not None:previous(sample)
            digest=_digest(source);index=len(observed)
            if index>=len(expected) or digest!=expected[index]:mismatch('live forecast tick mismatch')
            observed.append(digest)
        source.set_control_sample_callback(record)
        try:
            yield
            if observed!=expected:mismatch('live forecast tick count mismatch')
        finally:source.set_control_sample_callback(previous)

    def carry_segment(self,source,plan,solver,mission,prefix_length):
        """Certify the exact carry, including its inherited process prefix."""
        before=_digest(source)
        try:
            target=self.restore(source,proposal=False);target.phase=source.phase
            hashes=[]
            target.set_control_sample_callback(lambda sample:hashes.append(_digest(target)))
            try:self._execute(target,solver,plan,False)
            finally:target.set_control_sample_callback(None)
            reasons=self.prefix_reasons(target,mission,prefix_length)
            self.carry_hashes=hashes
            self.carry_state=target.integration_state().copy()
            return not reasons,reasons
        finally:
            if _digest(source)!=before:raise RuntimeError('private carry changed live state')

    def finish_segment(self,source,finish,mission):
        """Certify the complete suffix, including exactly the final half second.

        Keep public actions and phases from this strictly checked future. Live
        execution consumes those actions verbatim and verifies every tick.
        """
        from .evaluator import evaluate
        before=_digest(source)
        try:
            target=self.restore(source,proposal=False)
            start=len(target.actions);hashes=[]
            target._motion_plans=[]
            target.set_control_sample_callback(lambda sample:hashes.append(_digest(target)))
            try:finish(target)
            finally:target.set_control_sample_callback(None)
            result=evaluate(target.trace(),mission)
            # The judge's fill band is wider; the oracle keeps its 11..13 dose.
            dosed=all(11<=count<=13 for count in result.details.get('counts',[]))
            self.finish_hashes=hashes
            self.finish_state=target.integration_state().copy()
            self.finish_actions=copy.deepcopy(target.actions[start:])
            self.finish_phases=[r['phase'] for r in target.frames[start+1:]]
            self.finish_plans=list(target._motion_plans)
            return result.success and dosed,result.details['reasons']+([] if dosed else ['fill quantity'])
        finally:
            if _digest(source)!=before:raise RuntimeError('private finish changed live state')

    @staticmethod
    def prefix_reasons(target,mission,prefix_length):
        from .evaluator import evaluate
        details=evaluate(target.trace(),mission).details
        reasons=sorted(set(details['reasons'])-PENDING_COMPLETION)
        if details.get('order')!=mission['order'][:prefix_length]:reasons.append('prefix cup order')
        if details.get('sides')!=mission['sides'][:prefix_length]:reasons.append('prefix cup sides')
        counts=target.tea_state()[0]
        if any(not 11<=counts[target.inventory.index(c)]<=13 for c in mission['order'][:prefix_length]):
            reasons.append('previous cup quantity')
        balls=target.data.xpos[target.bead_ids]
        from .geometry import FLOOR,RIM
        inside=np.any((np.linalg.norm(balls[:,None,:2]-target.xy[None,:,:],axis=2)<=.029)
                      &(balls[:,None,2]>=FLOOR+.003)&(balls[:,None,2]<=RIM-.0035),axis=1)
        expired={event['ball'] for event in target.outlet_events if target.data.time-event['time']>.6}
        if sum(not inside[b] for b in expired)>2:reasons.append('expired released material outside cups')
        return sorted(set(reasons))

    def dose_cycle(self,source,plan,cup_index,flow_solver,cut_solver,cut_keys,planner,
                   await_tea,arrival_goal,mission,prefix_length):
        arguments=(source,plan,cup_index,flow_solver,cut_solver,cut_keys,planner,await_tea,arrival_goal,mission,prefix_length)
        if self.screen_proposals:
            candidate=self._cycle(*arguments,proposal=True)
            count,_,valid,_=candidate
            remaining=len(mission['order'])-prefix_length
            reserve=len(source.bead_ids)-sum(source.tea_state()[0][j] for j in range(len(source.inventory)) if j!=cup_index)-count
            if not (11<=count<=13 and valid and self.retained_supply>=11*remaining and reserve<=13*remaining+2):return candidate
            hashes=self.all_hashes.copy()
            verified=self._cycle(*arguments,proposal=False)
            if self.all_hashes!=hashes:raise RuntimeError('proposal and strict forecast differ at a control tick')
            return verified
        return self._cycle(*arguments,proposal=False)

    def _cycle(self,source,plan,cup_index,flow_solver,cut_solver,cut_keys,planner,
               await_tea,arrival_goal,mission,prefix_length,*,proposal):
        target=self.restore(source,proposal=proposal)
        hashes=[];previous=target._control_sample_callback
        def record(sample):
            if previous is not None:previous(sample)
            hashes.append(_digest(target))
        target.set_control_sample_callback(record)
        try:return self._cycle_recorded(target,source,plan,cup_index,flow_solver,cut_solver,cut_keys,planner,
                await_tea,arrival_goal,mission,prefix_length,proposal,hashes)
        finally:target.set_control_sample_callback(previous)

    def _cycle_recorded(self,target,source,plan,cup_index,flow_solver,cut_solver,cut_keys,planner,
               await_tea,arrival_goal,mission,prefix_length,proposal,hashes):
        self.retained_supply=len(target.bead_ids)-len(target._released_beads)
        from .motion import PourIK
        if target._motion_planner_ik is None or target._motion_planner_ik.margin!=flow_solver.collision_margin:
            target._motion_planner_ik=PourIK(target,margin=flow_solver.collision_margin)
        self._execute(target,flow_solver,plan,proposal)
        if await_tea(target,cup_index,arrival_goal) is None:
            return 0,None,False,['no tea arrival']
        self.flow_state=target.integration_state()
        self.flow_hashes=hashes.copy();cut_start=len(hashes)
        cutoff=planner(target,cut_keys(target),cut_solver)
        self._execute(target,cut_solver,cutoff,proposal)
        self.cut_state=target.integration_state()
        self.cut_hashes=hashes[cut_start:].copy()
        # Allow the already airborne material to reach cups in the prediction.
        # No such wait is inserted into the live oracle.
        for _ in range(12):target.step({'osc':[0,0,0,0,0,0,1]})
        self.retained_supply=len(target.bead_ids)-len(target._released_beads)
        self.all_hashes=hashes.copy()
        from .evaluator import evaluate
        details=evaluate(target.trace(),mission).details
        reasons=sorted(set(details['reasons'])-PENDING_COMPLETION)
        if proposal:reasons=[r for r in reasons if r!='geometry coverage']
        if details.get('order')!=mission['order'][:prefix_length]:reasons.append('prefix cup order')
        if details.get('sides')!=mission['sides'][:prefix_length]:reasons.append('prefix cup sides')
        counts=target.tea_state()[0]
        # Freshly airborne grains are not yet spills. A released grain must
        # arrive within the evaluator's existing 0.6 s flight-time bound.
        balls=target.data.xpos[target.bead_ids]
        from .geometry import FLOOR,RIM
        inside=np.any((np.linalg.norm(balls[:,None,:2]-target.xy[None,:,:],axis=2)<=.029)
                      &(balls[:,None,2]>=FLOOR+.003)&(balls[:,None,2]<=RIM-.0035),axis=1)
        expired={event['ball'] for event in target.outlet_events if target.data.time-event['time']>.6}
        if sum(not inside[b] for b in expired)>2:reasons.append('expired released material outside cups')
        if any(not 11<=counts[target.inventory.index(c)]<=13 for c in mission['order'][:prefix_length-1]):
            reasons.append('previous cup quantity')
        return target.tea_state()[0][cup_index],cutoff,not reasons,reasons

    def close(self):self.env.close()

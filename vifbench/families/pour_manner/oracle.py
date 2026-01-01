"""Task-event key poses, shared joint planning, and measured physical dosing."""
from __future__ import annotations
from vifbench.envs.contact_mode import strict_contact
import math
import gc
import numpy as np
from vifbench.motion import KeyPose,MotionPlanningError
from .motion import PourIK,PourMotionSolver
from .geometry import GRIP,TIP,GRASP_R,HOME,HOME_YAW,RIM,rz,ry,SIDES


class PourMannerOracle:
    def __init__(self,*,screen_proposals=True):
        self.screen_proposals=screen_proposals
        # Match the public plant's .65 velocity / .45 acceleration
        # feedforward envelope; Cartesian transit remains brisk.
        self.carry=PourMotionSolver(transit_speed=.42,velocity_scale=.65,acceleration_scale=.45,time_stretch=1.)
        self.flow=PourMotionSolver(transit_speed=.40,velocity_scale=.65,acceleration_scale=.45,time_stretch=1.1)
        self.cut=PourMotionSolver(transit_speed=.40,velocity_scale=.65,acceleration_scale=.45,time_stretch=1.1)
        self.return_solver=PourMotionSolver(transit_speed=.40,velocity_scale=.70,acceleration_scale=.50,time_stretch=1.25)

    def plan(self,env,keys,solver):
        keys=tuple(keys)
        env._motion_planner_ik=PourIK(env,margin=solver.collision_margin)
        # Release obsolete IK/limit closure cycles before allocating another
        # trajectory; this changes memory ownership, never simulator state.
        gc.collect()
        try:
            return solver.plan(env,keys)
        except MotionPlanningError as exc:
            # A supported pot can need a short departure before a long carry.
            # Preserve ordinary plans and all private pouring searches. The
            # shared solver certifies the departure and continuation together.
            if not (solver is self.carry and env.phase=='carry'
                    and exc.diagnostics.get('collision_failures',0)>0
                    and str(exc).startswith('collision after ')
                    and not env._released_beads
                    and np.linalg.norm(env.data.xpos[env.pot_id]-HOME)<.006):
                raise
            return solver.plan_with_initial_escape(env,keys,
                exclude_geoms=tuple(env._native_object_geoms['pot']))

    def execute(self,env,plan,solver,*,abort_if=None):
        solver.execute(env,plan,abort_if=abort_if)
        env._motion_plans.append(plan)

    def move(self,env,keys,solver=None):
        solver=solver or self.carry
        plan=self.plan(env,keys,solver);self.execute(env,plan,solver)
        return plan

    def _predictor(self,env):
        from .prediction import CutPredictor
        if self.predictor is None:
            self.predictor=CutPredictor(env,screen_proposals=self.screen_proposals)
        return self.predictor

    def carry_with_grip(self,env,keys,mission,served):
        """Choose a bounded, strictly checked carry before moving the live pot."""
        keys=tuple(keys);predictor=self._predictor(env);trials=[]
        original=self.carry.time_stretch
        try:
            for factor in (1.,1.3,1.5,1.8):
                self.carry.time_stretch=original*factor
                self.search_note(env,phase='forecast',search='carry_retention',served=served,time_stretch=self.carry.time_stretch)
                try:
                    plan=self.plan(env,keys,self.carry)
                    valid,reasons=predictor.carry_segment(env,plan,self.carry,mission,served)
                    trial=dict(time_stretch=self.carry.time_stretch,controls=len(plan.samples),reasons=reasons)
                except MotionPlanningError as exc:
                    valid=False;trial=dict(time_stretch=self.carry.time_stretch,rejected=str(exc))
                trials.append(trial)
                self.search_note(env,phase='checked',search='carry_retention',served=served,**trial)
                if valid:
                    with predictor.live_check(env,'carry'):self.execute(env,plan,self.carry)
                    error=float(np.max(np.abs(env.integration_state()-predictor.carry_state)))
                    if error>1e-10:raise MotionPlanningError('carry prediction differs from executed physical state')
                    env._pour_forecast_checks.append(dict(segment='carry',served=served,trials=trials,
                        controls=len(plan.samples),maximum_integration_error=error))
                    return plan
        finally:self.carry.time_stretch=original
        raise MotionPlanningError(f'no retained-grip carry: {trials}')

    def finish(self,env,mission):
        predictor=self._predictor(env);original=self.return_solver.time_stretch;trials=[]
        try:
            for factor in (1.,1.08,1.16,1.3,1.5):
                self.return_solver.time_stretch=original*factor
                self.search_note(env,phase='forecast',search='final_suffix',time_stretch=self.return_solver.time_stretch)
                try:
                    valid,reasons=predictor.finish_segment(env,self._finish,mission)
                    trial=dict(time_stretch=self.return_solver.time_stretch,controls=len(predictor.finish_actions),reasons=reasons)
                except MotionPlanningError as exc:
                    valid=False;trial=dict(time_stretch=self.return_solver.time_stretch,rejected=str(exc))
                trials.append(trial)
                self.search_note(env,phase='checked',search='final_suffix',**trial)
                if valid:
                    with predictor.live_check(env,'finish'):
                        for phase,action in zip(predictor.finish_phases,predictor.finish_actions):
                            env.phase=phase;env.step({'osc':action})
                    error=float(np.max(np.abs(env.integration_state()-predictor.finish_state)))
                    if error>1e-10:raise MotionPlanningError('finish prediction differs from executed physical state')
                    env._motion_plans.extend(predictor.finish_plans)
                    env._pour_forecast_checks.append(dict(segment='finish',trials=trials,
                        controls=len(predictor.finish_actions),maximum_integration_error=error))
                    return
        finally:self.return_solver.time_stretch=original
        raise MotionPlanningError(f'no certified final suffix: {trials}')

    @staticmethod
    def hold(env,aux):env.step({'osc':[0.,0.,0.,0.,0.,0.,aux]})

    @staticmethod
    def search_note(env,**fields):
        callback=getattr(env,'_pour_progress_callback',None)
        if callback is not None:callback(dict(steps=len(env.actions),**fields))

    def _recover_dose_timing(self,env,mission,index,prefix_length,available,remaining,
                             trials,tilt_plan,cut_keys):
        """Extend only an exhausted search, using measured arrival events.

        The default search and every previously successful path stay unchanged.
        Each new proposal starts from the same untouched live state and still
        requires the ordinary strict forecast, quantity and process checks.
        """
        from .prediction import _digest
        from vifbench.core.oracle import OracleIncompletableError
        minimum=max(11,available-(13*remaining+2))
        eligible={}
        for trial in trials:
            if trial.get('reasons') or 'rejected' in trial:continue
            count=trial.get('count',0)
            if 0<count<minimum and count<=13:
                key=(float(trial['apex_degrees']),int(trial['arrival_goal']))
                eligible[key]=count
        candidates=sorted(eligible,key=lambda key:(minimum-eligible[key],-key[0]))[:8]
        live_before=_digest(env);cup=env.inventory[index]
        for apex,base_goal in candidates:
            for arrival_goal in (base_goal+1,base_goal+2):
                if arrival_goal>10:continue
                self.search_note(env,cup=cup,phase='forecast',search='arrival_timing_extension',
                    apex_degrees=apex,arrival_goal=arrival_goal)
                try:
                    plan=tilt_plan(apex)
                    predicted,cutoff,valid,reasons=self.predictor.dose_cycle(env,plan,index,
                        self.flow,self.cut,cut_keys,self.plan,self.await_tea,arrival_goal,mission,prefix_length)
                    feasible=(self.predictor.retained_supply>=11*remaining
                              and available-predicted<=13*remaining+2)
                    accepted=11<=predicted<=13 and feasible and valid
                    trial=dict(apex_degrees=apex,arrival_goal=arrival_goal,count=predicted,
                        reasons=reasons,reserve_feasible=feasible,search='arrival_timing_extension')
                except OracleIncompletableError as exc:
                    accepted=False;trial=dict(apex_degrees=apex,arrival_goal=arrival_goal,
                        rejected=str(exc),search='arrival_timing_extension')
                if _digest(env)!=live_before:
                    raise RuntimeError('private timing extension changed live state')
                trials.append(trial);self.search_note(env,cup=cup,phase='checked',**trial)
                if accepted:return plan,cutoff,predicted,arrival_goal
        return self._recover_dose_grid(env,mission,index,prefix_length,available,
            remaining,trials,tilt_plan,cut_keys)

    def _recover_dose_grid(self,env,mission,index,prefix_length,available,remaining,
                           trials,tilt_plan,cut_keys):
        """Try earlier cutoffs and lower angles only after both searches fail.

        Grain flow need not be monotone in tilt angle. In particular a large
        dose with a long arrival gap must not exclude lower-angle proposals.
        These bounded private futures retain the ordinary strict certification.
        """
        from .prediction import _digest
        from vifbench.core.oracle import OracleIncompletableError
        initial=float(trials[0]['apex_degrees'])
        candidates=[(initial,goal) for goal in (2,1,3)]
        candidates.extend((max(40.,initial-delta),4) for delta in (.5,1.,1.5,2.))
        seen={(float(t['apex_degrees']),int(t['arrival_goal'])) for t in trials}
        before=_digest(env);cup=env.inventory[index]
        for apex,goal in candidates:
            if (apex,goal) in seen:continue
            seen.add((apex,goal))
            self.search_note(env,cup=cup,phase='forecast',search='dose_grid_extension',
                apex_degrees=apex,arrival_goal=goal)
            try:
                plan=tilt_plan(apex)
                predicted,cutoff,valid,reasons=self.predictor.dose_cycle(env,plan,index,
                    self.flow,self.cut,cut_keys,self.plan,self.await_tea,goal,mission,prefix_length)
                feasible=(self.predictor.retained_supply>=11*remaining
                          and available-predicted<=13*remaining+2)
                accepted=11<=predicted<=13 and feasible and valid
                trial=dict(apex_degrees=apex,arrival_goal=goal,count=predicted,
                    reasons=reasons,reserve_feasible=feasible,search='dose_grid_extension')
            except OracleIncompletableError as exc:
                accepted=False;trial=dict(apex_degrees=apex,arrival_goal=goal,
                    rejected=str(exc),search='dose_grid_extension')
            if _digest(env)!=before:raise RuntimeError('private dose grid changed live state')
            trials.append(trial);self.search_note(env,cup=cup,phase='checked',**trial)
            if accepted:return plan,cutoff,predicted,goal
        return self._recover_dose_tempo(env,mission,index,prefix_length,available,
            remaining,trials,tilt_plan,cut_keys)

    def _recover_dose_tempo(self,env,mission,index,prefix_length,available,remaining,
                            trials,tilt_plan,cut_keys):
        """Vary solver timing only after the earlier bounded searches fail."""
        from .prediction import _digest
        from vifbench.core.oracle import OracleIncompletableError
        initial=float(trials[0]['apex_degrees'])
        candidates=[(initial-1.5,3,1.),(initial-1.5,4,1.),(initial-1.25,3,1.),
            (initial,3,1.),(initial-1.5,3,1.15),(initial-1.5,4,1.15)]
        before=_digest(env);cup=env.inventory[index]
        for apex,goal,stretch in candidates:
            apex=float(np.clip(apex,40.,64.))
            self.search_note(env,cup=cup,phase='forecast',search='dose_tempo_extension',
                apex_degrees=apex,arrival_goal=goal,flow_time_stretch=stretch)
            previous_stretch=self.flow.time_stretch;previous_screen=self.predictor.screen_proposals
            try:
                self.flow.time_stretch=stretch
                # These few terminal futures are strictly checked directly.
                self.predictor.screen_proposals=False
                plan=tilt_plan(apex)
                predicted,cutoff,valid,reasons=self.predictor.dose_cycle(env,plan,index,
                    self.flow,self.cut,cut_keys,self.plan,self.await_tea,goal,mission,prefix_length)
                feasible=(self.predictor.retained_supply>=11*remaining
                          and available-predicted<=13*remaining+2)
                accepted=11<=predicted<=13 and feasible and valid
                trial=dict(apex_degrees=apex,arrival_goal=goal,flow_time_stretch=stretch,
                    count=predicted,reasons=reasons,reserve_feasible=feasible,search='dose_tempo_extension',
                    flow_controls=len(getattr(plan,'samples',())),cut_controls=len(getattr(cutoff,'samples',())))
            except OracleIncompletableError as exc:
                accepted=False;trial=dict(apex_degrees=apex,arrival_goal=goal,flow_time_stretch=stretch,
                    rejected=str(exc),search='dose_tempo_extension')
            finally:
                self.flow.time_stretch=previous_stretch;self.predictor.screen_proposals=previous_screen
            if _digest(env)!=before:raise RuntimeError('private dose timing changed live state')
            trials.append(trial);self.search_note(env,cup=cup,phase='checked',**trial)
            if accepted:return plan,cutoff,predicted,goal
        return None

    @staticmethod
    def await_tea(env,index,minimum):
        """A physical pouring event, never a robot-stillness condition."""
        for steps in range(61):
            if env.tea_state()[0][index]>=minimum:return steps
            if steps==60:break
            PourMannerOracle.hold(env,1.)
        return None

    @staticmethod
    def pot_key(env,p,R,*,stop=False,approach=None):
        actualR=env.data.xmat[env.pot_id].reshape(3,3)
        relativeR=actualR.T@env._eef_matrix()
        relativep=actualR.T@(env._eef_pos()-env.data.xpos[env.pot_id])
        support=tuple(g for g in range(env.model.ngeom) if env.model.geom(g).name in ('table_collision','pot_mat'))
        return KeyPose(p+R@relativep,rotation=R@relativeR,stop=stop,aux=1.,approach=approach,
                       exclude_geoms=tuple(env._native_object_geoms['pot'])+support,contact=True)

    @strict_contact
    def run(self,env,task):
        self.predictor=None
        env._pour_lookahead_checks=[]
        env._pour_forecast_checks=[]
        try:return self._run(env,task)
        finally:
            if self.predictor is not None:self.predictor.close()

    def _run(self,env,task):
        mission=task.mission;homeR=rz(HOME_YAW);grasp=HOME+homeR@GRIP;graspR=homeR@GRASP_R
        env.phase='pickup'
        self.move(env,[KeyPose(grasp+[0,0,.065],rotation=graspR,aux=-1),
            KeyPose(grasp,rotation=graspR,aux=-1,stop=True,approach='line',
                    exclude_geoms=tuple(env._native_object_geoms['pot']),contact=True)])
        for _ in range(24):
            self.hold(env,1.)
            if np.min(env.handle_contact_forces())>=20.:break
        else:raise MotionPlanningError('handle close did not establish the required force')
        previous=None
        for served,(cup,side) in enumerate(zip(mission['order'],mission['sides'])):
            i=env.inventory.index(cup);d=SIDES[side];yaw=math.atan2(-d[1],-d[0])
            tip=np.r_[env.xy[i]+d[:2]*.013,RIM+.070]
            def key(angle,*,height=0.,stop=True):
                R=rz(yaw)@ry(math.radians(angle));target_tip=tip+[0,0,height]
                return self.pot_key(env,target_tip-R@TIP,R,stop=stop)
            env.phase='carry'
            # Arrive already tilted, below gravity flow. This stop is the
            # start-of-pour alignment event, not a waypoint settling wait.
            self.carry_with_grip(env,[key(25,height=.015,stop=False),key(35)],mission,served)
            # A later dose cannot repair an already observed process failure.
            # Use the released grader instead of searching fourteen more
            # private futures that all inherit the same failed carry.
            from .evaluator import evaluate
            irreversible={'lost handle grasp','handle position','handle orientation',
                'joint limits','joint speed','penetration','geometry coverage',
                'native physics fault','pot hit cup','bead re-entry',
                'arrival without outlet crossing','outlet flight time','interleaved pours',
                'multiple pours into cup','changed side within pour','pour side offset','spout aim','pour tilt'}
            failures=sorted(irreversible.intersection(evaluate(env.trace(),mission).details['reasons']))
            if failures:raise MotionPlanningError(f'irreversible live process failure: {failures}')
            if previous is not None and not 11<=env.tea_state()[0][previous]<=13:
                raise MotionPlanningError('previous physical dose outside 11..13')
            env.phase='pour'
            cut_tip=tip.copy()
            def cut_keys(target):
                R=target.data.xmat[target.pot_id].reshape(3,3)
                tilt=math.degrees(math.acos(float(np.clip(R[2,2],-1.,1.))))
                angles=[*np.arange(4*math.floor((tilt-1)/4),35.,-4.),35.]
                return [self.pot_key(target,cut_tip-(rz(yaw)@ry(math.radians(a)))@TIP,
                        rz(yaw)@ry(math.radians(a)),stop=k==len(angles)-1) for k,a in enumerate(angles)]
            counts=env.tea_state()[0]
            available=len(env.bead_ids)-sum(counts[j] for j in range(len(counts)) if j!=i)
            drain=served==len(mission['order'])-1 and available<=13
            def tilt_plan(apex):
                # Pass-through poses constrain the spout's pivot path. Only
                # the actual pouring pose stops, never the numerical samples.
                angles=[*np.arange(40.,apex,4.),apex]
                return self.plan(env,[key(a,stop=k==len(angles)-1) for k,a in enumerate(angles)],self.flow)
            if drain:
                self.execute(env,tilt_plan(64.),self.flow)
                for _ in range(60):
                    counts=env.tea_state()[0]
                    if counts[i]>=11 and len(env.bead_ids)-sum(counts)<=2:break
                    self.hold(env,1.)
                else:raise MotionPlanningError(f'physical dosing timed out: {cup}')
                self.move(env,cut_keys(env),self.cut)
            else:
                self._predictor(env)
                low,high=40.,64.;trials=[];remaining=len(mission['order'])-served-1
                # An initial volume-dependent proposal only; every accepted
                # dose still needs complete native prediction and grading.
                retained=len(env.bead_ids)-len(env._released_beads)
                apex=float(np.clip(59.5-.1*retained,40.,64.))
                arrival_goal=4
                known_low=known_high=False
                def adjust_angle(lower):
                    nonlocal low,high,known_low,known_high,apex
                    if lower:high=apex;known_high=True
                    else:low=apex;known_low=True
                    proposal=(low+high)/2 if known_low and known_high else (
                        max(low,apex-1.5) if known_high else min(high,apex+1.5))
                    if abs(proposal-apex)<1e-9:raise MotionPlanningError(f'dose angle boundary exhausted: {trials}')
                    apex=proposal
                for _ in range(14):
                    self.search_note(env,cup=cup,phase='forecast',apex_degrees=apex,arrival_goal=arrival_goal)
                    try:
                        plan=tilt_plan(apex)
                        predicted,cutoff,valid,reasons=self.predictor.dose_cycle(env,plan,i,self.flow,self.cut,
                            cut_keys,self.plan,self.await_tea,arrival_goal,mission,served+1)
                    except MotionPlanningError as exc:
                        trials.append(dict(apex_degrees=apex,arrival_goal=arrival_goal,rejected=str(exc)))
                        self.search_note(env,cup=cup,phase='checked',**trials[-1])
                        adjust_angle(True)
                        continue
                    trials.append(dict(apex_degrees=apex,arrival_goal=arrival_goal,count=predicted,reasons=reasons))
                    self.search_note(env,cup=cup,phase='checked',**trials[-1])
                    reserve=available-predicted
                    feasible=self.predictor.retained_supply>=11*remaining and reserve<=13*remaining+2
                    if 11<=predicted<=13 and feasible and valid:break
                    if (predicted<11 or 'multiple pours into cup' in reasons) and apex>63. and arrival_goal==4:
                        arrival_goal=8;low,high=40.,64.;apex=61.
                        known_low=known_high=False
                        continue
                    adjust_angle(not (predicted<11 or reserve>13*remaining+2 or 'multiple pours into cup' in reasons))
                else:
                    recovered=self._recover_dose_timing(env,mission,i,served+1,available,
                        remaining,trials,tilt_plan,cut_keys)
                    if recovered is None:
                        raise MotionPlanningError(f'no physical dose plan for {cup}: {trials}')
                    plan,cutoff,predicted,arrival_goal=recovered
                with self.predictor.live_check(env,'flow'):
                    self.execute(env,plan,self.flow)
                    hold_steps=self.await_tea(env,i,arrival_goal)
                if hold_steps is None:raise MotionPlanningError('live tea arrival event timed out')
                flow_error=float(np.max(np.abs(env.integration_state()-self.predictor.flow_state)))
                if flow_error>1e-10:raise MotionPlanningError('tilt prediction differs from executed physical state')
                with self.predictor.live_check(env,'cut'):
                    self.execute(env,cutoff,self.cut)
                error=float(np.max(np.abs(env.integration_state()-self.predictor.cut_state)))
                env._pour_lookahead_checks.append(dict(cup=cup,maximum_integration_error=error,
                     flow_integration_error=flow_error,arrival_hold_steps=hold_steps,predicted_count=predicted,trials=trials))
                if error>1e-10:raise MotionPlanningError('cut prediction differs from executed physical state')
                if self.await_tea(env,i,predicted) is None:
                    raise MotionPlanningError('live dose completion timed out')
            previous=i
        self.finish(env,mission)
        return env.trace()

    def _finish(self,env):
        """The existing task-event suffix; only its solver timing may vary."""
        homeR=rz(HOME_YAW)
        env.phase='return'
        self.move(env,[self.pot_key(env,HOME+[0,0,.045],homeR,stop=False),
            self.pot_key(env,HOME+[0,0,.0015],homeR,stop=True,approach='line')],self.return_solver)
        env.phase='release'
        for _ in range(20):
            self.hold(env,-1.)
            if not env._contact_sides('pot') and np.min(np.abs(env.data.qpos[env._native_finger_qids]))>=.020:break
        clearance=env._eef_pos()+[.04,0.,.10];R=env._eef_matrix()
        self.move(env,[KeyPose(clearance,rotation=R,aux=-1),
                       KeyPose([-.18,-.12,1.0],rotation=R,aux=-1,stop=True)])
        env.phase='final'
        for _ in range(10):self.hold(env,-1.)

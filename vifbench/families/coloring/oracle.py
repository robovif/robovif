"""Contact-only marker picks, one nib tap per region, and physical returns."""
from vifbench.envs.contact_mode import strict_contact
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.motion import KeyPose
from .motion import ColoringMotionSolver
from .catalog import touch_point
from .geometry import PARK_R,DRAW_R,FLIP,ROLL,GRIP,slots


def nib_contact_target(env,slot,rotation):
    """Measured held nib support at the commanded wrist rotation,100um deep."""
    nib=env.model.geom(f'nib_{slot}').id
    actual=env._eef_matrix()
    centre=actual.T@(env.data.geom_xpos[nib]-env._eef_pos())
    axis=actual.T@env.data.geom_xmat[nib].reshape(3,3)[:,2]
    radius,half=env.model.geom_size[nib,:2]
    support=float((rotation@centre)[2]-radius-half*abs((rotation@axis)[2]))
    target=env._eef_pos().copy()
    correction=.010-.0001-support-target[2]
    target[2]+=np.clip(correction,-.003,.003)
    return target


def ordered_assignments(env,mission):
    """Result missions allow the shortest deterministic holder itinerary."""
    items=sorted(mission['assignments'].items())
    entries={};departures={}
    for region,shade in items:
        slot=env.scene.table['slot_shades'].index(shade)
        body=env._obj_body_ids[str(slot)]
        rotation=env.data.xmat[body].reshape(3,3)
        grip=env.data.xpos[body]+rotation@np.array([0,0,GRIP])
        entries[region]=grip+rotation@np.array([0,0,.050])
        departures[region]=grip+PARK_R@np.array([0,0,.0435])
    start=env._eef_pos();finish=np.array([.05,-.35,.320])
    def cost(order):
        names=[item[0] for item in order]
        distance=np.linalg.norm(start-entries[names[0]])+np.linalg.norm(departures[names[-1]]-finish)
        distance+=sum(np.linalg.norm(departures[a]-entries[b]) for a,b in zip(names[:-1],names[1:]))
        return round(float(distance),12),tuple(names)
    return min(itertools.permutations(items),key=cost)


class ColoringOracle:
    def __init__(self):
        timing=dict(transit_speed=.400,transit_speed_ceiling=.400,velocity_scale=.85,acceleration_scale=.70,
                    collision_margin=.001,time_stretch=1.,approach_speed=.20)
        self.solver=ColoringMotionSolver(**timing)
        self.contact_solver=ColoringMotionSolver(**timing)
        self.key_poses=[]
        self.plan_blocks=[]

    def _move(self,env,keys,*,abort_if=None,slow=False,contact_speed=.04):
        self.key_poses.extend(keys)
        start=len(env.trajectory.actions)
        solver=self.contact_solver if abort_if is not None or slow else self.solver
        solver.slow_target=keys[-1].position.copy() if abort_if is not None or slow else None
        solver.slow_speed=float(contact_speed)
        plan=solver.plan(env,keys)
        solver.execute(env,plan,abort_if=abort_if)
        env._motion_plans.append(dict(plan.diagnostics))
        self.plan_blocks.append({"start_step":start,"end_step":len(env.trajectory.actions),"keys":[{"position":k.position.tolist(),"stop":k.stop,"approach":k.approach} for k in keys]})
        return plan

    def _event_step(self,env,aux):
        before=env._eef_pos().copy();failures=env._motion_setpoint.posture_failures
        env.step({'osc':np.r_[np.zeros(6),aux]})
        diagnostics={}
        self.solver.validate_tick(env,before,diagnostics)
        if env._motion_setpoint.posture_failures!=failures:
            raise PhysicalActionIncompletableError('public inverse failed during a jaw or final-rest event')

    def _jaw(self,env,slot,close):
        # A jaw event ends at measured bilateral contact / measured clearance.
        for _ in range(24):
            sides=env._contact_sides(str(slot))
            q=env.data.qpos[env._native_finger_qids]
            if (len(sides)==2 if close else not sides and np.all(np.abs(q)>=.021)):
                return
            self._event_step(env,1. if close else -1.)
        raise PhysicalActionIncompletableError('marker jaw event did not reach its physical condition')

    @strict_contact
    def execute(self,env,task):
        mission=task.mission if hasattr(task,'mission') else task
        departure=[]
        for region,shade in ordered_assignments(env,mission):
            slot=env.scene.table['slot_shades'].index(shade)
            base=env.data.xpos[env._obj_body_ids[str(slot)]].copy()
            pen_r=env.data.xmat[env._obj_body_ids[str(slot)]].reshape(3,3).copy()
            grip=base+pen_r@np.array([0,0,GRIP])
            grasp_r=pen_r@ROLL@FLIP
            geoms=tuple(env._native_object_geoms[str(slot)])
            fixture=tuple(g for g in range(env.model.ngeom) if (env.model.geom(g).name or '').startswith((f'holder_back_{slot}_',f'holder_front_{slot}_',f'holder_cheek_{slot}_',f'stand_{slot}',f'stop_{slot}')))
            dock=geoms+fixture
            extraction=.060
            self._move(env,departure+[KeyPose(grip+pen_r@np.array([0,0,.050]),rotation=grasp_r,aux=-1.),
                KeyPose(grip,rotation=grasp_r,stop=True,approach='line',aux=-1.,exclude_geoms=geoms,contact=True)])
            self._jaw(env,slot,True)
            # Measure the held transform; never attach or pose-write a marker.
            actual_r=env._eef_matrix().T@env.data.xmat[env._obj_body_ids[str(slot)]].reshape(3,3)
            offset=env._eef_matrix().T@(env.data.xpos[env._obj_body_ids[str(slot)]]-env._eef_pos())
            desired_r=DRAW_R@actual_r.T
            point=touch_point(env.scene,region)
            # Nominal compression with the round capsule's true lowest point.
            origin=point+np.array([0,0,.010+.0005])-DRAW_R@np.array([0,0,.010])
            touch=origin-desired_r@offset
            paper=(env._paper_id,env.model.geom('board').id)
            self._move(env,[
                KeyPose(grip+pen_r@np.array([0,0,.030]),rotation=grasp_r,approach='line',aux=1.,exclude_geoms=dock,contact=True),
                KeyPose(grip+pen_r@np.array([0,0,extraction]),rotation=grasp_r,approach='line',aux=1.,exclude_geoms=dock,contact=True),
                KeyPose(grip+[0,.050,.080],rotation=grasp_r,aux=1.),
                KeyPose(touch+[0,0,.030],rotation=desired_r,aux=1.),
                KeyPose(touch,rotation=desired_r,stop=True,approach='line',aux=1.,exclude_geoms=paper,contact=True)],slow=True)
            # Bounded feedback continues only until actual nib/page contact
            # changes the region. It is a task event, never a fixed settle.
            for _ in range(6):
                if env.coloring.snapshot()[region]==shade:break
                deeper=nib_contact_target(env,slot,desired_r)
                self._move(env,[KeyPose(deeper,rotation=desired_r,stop=True,approach="line",aux=1.,exclude_geoms=paper,contact=True)],
                    slow=True)
            if env.coloring.snapshot()[region]!=shade:
                raise PhysicalActionIncompletableError("no nib contact in target region")
            park=slots(env.scene)[slot]
            held_r=env._eef_matrix().T@env.data.xmat[env._obj_body_ids[str(slot)]].reshape(3,3)
            held_offset=env._eef_matrix().T@(env.data.xpos[env._obj_body_ids[str(slot)]]-env._eef_pos())
            return_r=PARK_R@held_r.T
            returned=park+PARK_R@np.array([0,0,.0035])-return_r@held_offset
            self._move(env,[KeyPose(touch+[0,0,.030],rotation=desired_r,aux=1.,exclude_geoms=paper,contact=True),
                KeyPose(returned+[0,.050,.080],rotation=return_r,aux=1.),
                KeyPose(returned+PARK_R@np.array([0,0,extraction]),rotation=return_r,aux=1.),
                KeyPose(returned+PARK_R@np.array([0,0,.030]),rotation=return_r,approach='line',aux=1.,exclude_geoms=dock,contact=True),
                KeyPose(returned,rotation=return_r,stop=True,approach='line',aux=1.,exclude_geoms=dock,contact=True)],slow=True,contact_speed=.08)
            self._jaw(env,slot,False)
            departure=[KeyPose(returned+PARK_R@np.array([0,0,.040]),rotation=return_r,approach='line',aux=-1.,exclude_geoms=dock,contact=True)]
        # Keep the final page unobstructed; evaluator receives only this final
        # half second of stillness, with no intermediate waypoint settling.
        self._move(env,departure+[KeyPose([.05,-.35,.320],stop=True,aux=-1.)])
        for final_tick in range(40):
            self._event_step(env,-1.)
            if final_tick>=9 and env.state()['oracle_rest_seconds']>=.5-1e-8:break
        else:raise PhysicalActionIncompletableError('final scene did not rest for half a second')
        if getattr(task,'instruction_spec',{}).get('split')=='train':
            from .split import assert_training_rollout_safe
            try:assert_training_rollout_safe(env.scene,env.coloring.events)
            except AssertionError as error:
                raise PhysicalActionIncompletableError(str(error)) from error
        return env.trajectory

    @strict_contact
    def run(self,env,task):return self.execute(env,task)

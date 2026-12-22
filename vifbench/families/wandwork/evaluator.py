"""Whole-rollout topology from simulator poses, never from oracle event labels."""
from vifbench.core.progress import report_progress
from dataclasses import dataclass,field
import numpy as np
from vifbench.envs.contact_mode import ContactMode
from .grammar import valid,ROUTE_MODES,route_word
from .path import to_board,board_envelope  # legacy expert admission; not the topological scoring
from .route_eval import evaluate_route_path,evaluate_route_rollout,credited_route_stones

@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict=field(default_factory=dict)
    violations: dict=field(default_factory=dict)
    notes: str=''
    progress: float | None = None
    @property
    def metrics(self):return self.factor_metrics


LOOPS={'A':0,'C':1,'W':-1,'C2':2,'W2':-2}


CONTACT_BLIP_SAMPLES=5  # 10 ms at the 500 Hz native ledger
# Both pads may lose contact briefly while the fingers stay closed and the wand
# stays in hand (learned policies: gaps of 1-33 samples, then the route goes on and
# seats). A gap shorter than 100 ms is not a drop, as for jump_start; a
# dropped wand falls free for far longer.
RELEASE_GAP_SAMPLES=50  # 100 ms


def _longest_run(mask):
    edges=np.flatnonzero(np.diff(np.r_[0,np.asarray(mask,int),0]))
    return int((edges[1::2]-edges[::2]).max()) if len(edges) else 0


def credited_circling_stones(points,centers,route=None):
    from .circling_eval import credited
    return credited(points,centers,route)


def evaluate_path(points,centers,route,*,primitive=False):
    from .circling_eval import evaluate
    return evaluate(points,centers,route,primitive=primitive)


# Compatibility for historical tooling: current grading is always the topological rule.
evaluate_path_single_visit=evaluate_path


def route_rest_duration(times,world,support,orientation,velocity,released,dock,expected_support):
    """Reconstruct the live quiet timer, including its older fixed anchor."""
    quiet=(released & (np.linalg.norm(world-dock,axis=1)<=.004)
           & (np.linalg.norm(support-expected_support,axis=1)<=.004)
           & (np.linalg.norm(velocity[:,:3],axis=1)<.002)
           & (np.linalg.norm(velocity[:,3:],axis=1)<.1))
    since=anchor=None
    for j in range(len(times)):
        if not quiet[j]:since=anchor=None;continue
        if (anchor is None or np.linalg.norm(world[j]-anchor[0])>.0005
            or abs(orientation[j]@anchor[1])<np.cos(.01/2)):
            since=float(times[j]);anchor=(world[j],orientation[j])
    return 0. if since is None else float(times[-1]-since)


class WandworkEvaluator:
    supports_contact_mode = True

    def __init__(self, *, contact_mode=ContactMode.STRICT):
        if not isinstance(contact_mode, ContactMode):
            raise TypeError('contact_mode must be a ContactMode')
        self.contact_mode = contact_mode

    @report_progress("wandwork")
    def score(self,trajectory,final_state_or_task,task=None):
        if task is None:
            task=final_state_or_task
            states=trajectory.tool_extra.get('wandwork_states',[])
            final=states[-1] if states else {}
        else:final=final_state_or_task
        mission=task.mission if hasattr(task,'mission') else task
        scene=task.test_scene if hasattr(task,'test_scene') else None
        if scene is None:return Evaluation(False,0.,violations={'missing_scene':1})
        centers={s['id']:p['xy'] for s,p in scene.parts}
        samples=trajectory.tool_extra.get('wandwork_native',[])
        try:
            world=np.asarray([s['tip_world'] for s in samples],float)
            points=to_board(world,scene.table['board_angle_deg'])
            if any(type(s.get('held')) is not bool or type(s.get('released')) is not bool for s in samples):
                return Evaluation(False,0.,violations={'malformed_contacts':1})
            held=np.asarray([s['held'] for s in samples],bool)
            released=np.asarray([s['released'] for s in samples],bool)
            times=np.asarray([s['time'] for s in samples],float)
            wellformed=(len(samples)>11 and np.isfinite(times).all() and np.all(np.diff(times)>0)
                        and abs(times[0])<1e-9
                        and np.allclose(np.diff(times),.002,rtol=0.,atol=1e-8)
                        and len(samples)==25*len(trajectory.actions)+1
                        and abs(times[-1]-float(final['timestamp']))<1e-8
                        and not trajectory.tool_extra.get('wandwork_terminal_fault'))
            is_route=mission['mission_type']=='route'
            if is_route:
                from .holders import ROUTE_NATIVE_LEDGER_SCHEMA,route_ledger_geometry
                if (trajectory.tool_extra.get('wandwork_native_schema')!=ROUTE_NATIVE_LEDGER_SCHEMA
                    or trajectory.tool_extra.get('wandwork_native_ledger_geometry')!=route_ledger_geometry()):
                    return Evaluation(False,0.,violations={'incompatible_native_schema':1},notes='incompatible route native ledger; old route baselines require their original evaluator')
                valid_mission=(mission.get('protocol')=='wandwork.path_topology.v1'
                               and valid(mission['route'],centers,ROUTE_MODES))
                route_ok,detail=(evaluate_route_rollout(points,centers,route_word(mission['route'],centers)) if valid_mission else (False,{'reason':'invalid route mission'}))
            else:route_ok,detail=evaluate_path(points,centers,mission['route'],primitive=mission['mission_type']!='circling')
            if is_route and 'extracted' in detail:
                detail['credited_stones']=credited_route_stones(detail['extracted'],mission['route'])
            from .holders import dock_positions
            start_dock,end_dock=dock_positions('route' if is_route else 'circling')
            # Expected seats come from scene geometry, never untrusted final
            # state metadata. Source contact is permitted only before lift-off.
            at_start=np.linalg.norm(world-start_dock,axis=1)<=.004
            docked=np.linalg.norm(world-end_dock,axis=1)<=.004
            holding=np.flatnonzero(held)
            departures=np.flatnonzero(~at_start)
            departure=int(departures[0]) if len(departures) else len(samples)
            allowed_seat=docked.copy()
            allowed_seat[:departure]|=at_start[:departure]
            support=orientation=velocity=None
            if is_route:
                from .holders import holder_rotations,SUPPORT_OFFSET_M,SEAT_TOLERANCE
                support=np.asarray([s.get('shaft_support_world') for s in samples],float)
                orientation=np.asarray([s.get('wand_quaternion_wxyz') for s in samples],float)
                velocity=np.asarray([s.get('wand_free_velocity') for s in samples],float)
                if (support.shape!=world.shape or orientation.shape!=(len(samples),4)
                    or velocity.shape!=(len(samples),6) or not all(np.isfinite(a).all() for a in (support,orientation,velocity))
                    or not np.allclose(np.linalg.norm(orientation,axis=1),1.,rtol=0,atol=1e-6)):
                    return Evaluation(False,0.,violations={'malformed_route_pose':1,'unseated':1})
                w,x,y,z=orientation.T
                shaft_axis=np.c_[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]
                if np.max(np.linalg.norm(support-world-shaft_axis*SUPPORT_OFFSET_M,axis=1))>1e-6:
                    return Evaluation(False,0.,violations={'malformed_route_pose':1,'unseated':1})
                source_support=start_dock+holder_rotations('route')[0][:,2]*SUPPORT_OFFSET_M
                supported_start=at_start & (np.linalg.norm(support-source_support,axis=1)<=SEAT_TOLERANCE)
                allowed_seat[:departure]=docked[:departure]|supported_start[:departure]
            # A drop is losing all contact away from a seat, or holding by one
            # pad for a sustained time. One pad lifting for a few 2 ms contact
            # samples leaves the wand where it was.
            grasp_ok=bool(np.any(held) and not held[0] and released[0] and at_start[0]
                          and not np.any(held & released) and _longest_run(released & ~allowed_seat)<RELEASE_GAP_SAMPLES
                          and _longest_run(~held & ~released & ~allowed_seat)<=CONTACT_BLIP_SAMPLES
                          and _longest_run(~held & ~allowed_seat)<RELEASE_GAP_SAMPLES)
            if is_route:grasp_ok=bool(grasp_ok and supported_start[0])
            # Contact ownership starts at physical lift-off. While the wand
            # is still supported in its source seat, closing fingers may
            # alternate bilateral and unilateral contact without a drop.
            in_flight_holding=holding[holding>=departure]
            if len(in_flight_holding):
                grasp_ok=grasp_ok and _longest_run(released[departure:in_flight_holding[-1]+1])<RELEASE_GAP_SAMPLES
            rest=times>=times[-1]-.5-1e-9
            seat_ok=True
            if is_route:
                expected_support=end_dock+holder_rotations('route')[1][:,2]*SUPPORT_OFFSET_M
                seat_ok=bool(support.shape==world.shape and np.isfinite(support).all()
                             and np.all(np.linalg.norm(support[rest]-expected_support,axis=1)<=SEAT_TOLERANCE))
            depth=float(final.get('native_contact_peak_m',float('inf')))
            contact_ok=bool(np.isfinite(depth) and 0.<=depth<=self.contact_mode.penetration_limit_m+1e-9)
            final_ok=bool(final.get('physics_valid') is True and contact_ok and final.get('released') is True and final.get('docked') is True
                          and final.get('settled_seconds',0)>=.5-1e-8
                          and (not is_route or (not at_start[-1] and final.get('start_holder_empty') is True))
                          )
            rest_ok=bool(times[-1]-times[0]>=.5 and np.all(docked[rest]) and np.all(released[rest]) and
                         np.max(np.linalg.norm(world[rest]-world[rest][0],axis=1))<=.001)
            if is_route:
                rest_ok=bool(rest_ok and route_rest_duration(times,world,support,orientation,velocity,
                    released,end_dock,expected_support)>=.5-1e-8)
            # No late undo can be erased by a retained glow. The whole path
            # remains above, and any drop/moved stone/invalid physics fails.
            stones_ok=all(s.get('maximum_stone_displacement_m',float('inf'))<=.002 for s in samples)
            if not wellformed:detail={'reason':'malformed time samples'}
            success=bool(wellformed and route_ok and grasp_ok and rest_ok and final_ok and stones_ok and seat_ok)
            return Evaluation(success,float(success),{'route':float(route_ok),'grasp':float(grasp_ok),
                'rest':float(rest_ok),'final':float(final_ok),'stones':float(stones_ok),'seat':float(seat_ok)},
                {'wrong_route':int(not route_ok),'dropped':int(not grasp_ok),'unsettled':int(not rest_ok),
                 'invalid_final_state':int(not final_ok),'moved_stone':int(not stones_ok),'unseated':int(not seat_ok)},str(detail))
        except (KeyError,ValueError,TypeError,IndexError):
            return Evaluation(False,0.,violations={'malformed':1})

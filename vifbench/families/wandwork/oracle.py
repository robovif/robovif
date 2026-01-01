"""Contact-held wand, seeded flowing strokes, shared IK/C2/TOPP-RA motion."""
from vifbench.envs.contact_mode import strict_contact
import numpy as np
import os
import json
from vifbench.core.oracle import PhysicalActionIncompletableError,OracleIncompletableError
from vifbench.motion import KeyPose,MotionPlanningError
from .motion import WandworkMotionSolver,CastCurvatureError,CastCrossingError
from .geometry import GRIP,WAND_R,DOCK,FLIP,PARK_R,PARK_POSITION,grip_roll
from .path import to_world,to_board,board_rotation
from .paths_v2 import smooth_path
from .holders import ROUTE_AXIAL_CLEARANCE_M


# Candidate ready points, in order of preference. The preparation leg runs from
# the holder to one of them and leaves a visible trail, so the first stone needs
# a full loop's room from that leg.
READY_DISTANCE_M=.110
READY_OFFSET_STEPS=6
READY_STONE_GAP_M=.052  # a stone's collar; the judge's own contact radius is .034
READY_FIRST_MARGIN_M=.003
READY_FAN_STEPS=8
READY_LEAD_LOOK_M=.060


def _toward_loop(point,center,sign):
    """Unit direction from a point along the tangent that runs into a loop of this sign."""
    away=np.asarray(center,float)-point;distance=float(np.linalg.norm(away))
    angle=-np.arcsin(min(.062,.95*distance)/distance)*sign
    c,s=np.cos(angle),np.sin(angle)
    return np.array([c*away[0]-s*away[1],s*away[0]+c*away[1]])/distance


def circling_ready_xy(first_center,sign=1):
    """Straight from the holder along the tangent into the first loop."""
    from .path import HOLDER
    first_center=np.asarray(first_center,float)
    distance=float(np.linalg.norm(first_center-HOLDER))
    length=np.sqrt(max(distance**2-min(.062,.8*distance)**2,0.))
    return HOLDER+_toward_loop(HOLDER,first_center,sign)*min(READY_DISTANCE_M,.55*length)


def _segment_gap(p,q,center):
    d=q-p;t=np.clip((center-p)@d/max(d@d,1e-12),0.,1.)
    return float(np.linalg.norm(p+t*d-center))


def _ready_clear(p,q,first_center,radius,others):
    """A preparation leg leaves the first loop its room and misses every other stone's collar."""
    return (_segment_gap(p,q,first_center)>=radius+READY_FIRST_MARGIN_M
            and all(_segment_gap(p,q,c)>=READY_STONE_GAP_M for c in others))


def _ready_candidates(first_center,sign,centers):
    """Ready points whose preparation leg touches nothing, best first.

    Straight from the holder along the tangent into the loop; else joining the loop
    further round; else straight out of the holder past whatever stands in the way,
    leaving the planner to go round it. A stone can stand right between the holder
    and the first loop, so the first of these is not always available.
    """
    from .path import HOLDER
    first_center=np.asarray(first_center,float)
    toward=float(np.arctan2(*(first_center-HOLDER)[::-1]))
    radius=min(.062,.8*float(np.linalg.norm(first_center-HOLDER)))
    others=[np.asarray(c,float) for c in centers.values() if np.linalg.norm(np.asarray(c)-first_center)>1e-8]
    inside=lambda p:abs(p[0])<=.205 and abs(p[1])<=.145
    straight=circling_ready_xy(first_center,sign)
    if _ready_clear(HOLDER,straight,first_center,radius,others):yield straight
    for step in range(1,READY_OFFSET_STEPS):
        for offset in (1.5*np.pi-step*np.pi/8,1.5*np.pi+step*np.pi/8):
            theta=toward+sign*offset
            contact=first_center+radius*np.array([np.cos(theta),np.sin(theta)])
            heading=sign*np.array([-np.sin(theta),np.cos(theta)])
            for lead in (.120,.095):
                ready=contact-heading*lead
                if not inside(ready) or np.linalg.norm(ready-HOLDER)<.050:continue
                if _ready_clear(HOLDER,ready,first_center,radius,others) and _ready_clear(ready,ready+heading*.030,first_center,radius,others):yield ready
    aim=np.arctan2(*(first_center-HOLDER)[::-1])
    for step in range(1,READY_FAN_STEPS+1):
        for angle in (aim-step*np.pi/12,aim+step*np.pi/12):
            for length in (.110,.080):
                ready=HOLDER+length*np.array([np.cos(angle),np.sin(angle)])
                if inside(ready) and _ready_clear(HOLDER,ready+.030*(ready-HOLDER)/length,first_center,radius,others):yield ready


def circling_goal():
    """Where the stroke ends over the socket, and the way it is heading there."""
    from .holders import dock_positions,holder_rotations
    _,dock=dock_positions('circling');axis=holder_rotations('circling')[1][:,2]
    entry=to_board(dock+axis*.0025+axis*SOCKET_ENTRY_AXIAL_M)
    direction=-(board_rotation().T@axis)[:2]
    return entry[:2],direction/np.linalg.norm(direction)


def approximate_preparation(centers,route,ready_xy):
    """The preparation a ready point implies, before it is executed: same keys as the oracle's tilt."""
    from scipy.interpolate import BPoly
    from .holders import dock_positions,holder_rotations
    from .path import HEIGHT
    from .paths_v2 import holder_clearance
    source,dock=dock_positions('circling');axis=holder_rotations('circling')[1][:,2]
    goal,direction=circling_goal()
    withdrawn=to_board(source+axis*LIFT_AXIAL_M)
    from .spline_strokes import lift_off,lift_velocities
    ready_xy,lead_xy,lift_length,lift_rest=lift_off(route,centers,withdrawn[:2],(board_rotation().T@axis)[:2])
    ready=np.r_[ready_xy,HEIGHT+float(holder_clearance(ready_xy))]
    stable=ready+np.r_[lead_xy,0.]
    board_axis=board_rotation().T@axis;lead=(stable-ready)/np.linalg.norm(stable-ready)
    stable[2]=HEIGHT+float(holder_clearance(stable[:2]))
    # The same Hermite as the oracle's tilt keys, which bows toward the holder side.
    lift_start,lift_end=lift_velocities(board_axis,lift_length,lead_xy,lift_rest)
    bow=BPoly.from_derivatives([0.,1.],[[withdrawn,lift_start,np.zeros(3)],[ready,lift_end,np.zeros(3)]])
    prefix=np.vstack([to_board(source)+np.linspace(0,LIFT_AXIAL_M,20)[:,None]*board_axis,bow(np.linspace(0,1,120)),ready+np.linspace(0,1,20)[:,None]*(stable-ready)])
    band=prefix[(prefix[:,2]>=.040)&(prefix[:,2]<=.090)][:,:2];emitted=[band[0]]
    for q in band:
        if np.linalg.norm(q-emitted[-1])>.007:emitted.append(q)
    heading=(stable-ready)[:2];heading/=np.linalg.norm(heading)
    return dict(start=stable[:2],goal=goal,goal_direction=direction,source_prefix=prefix,drawing_prefix=np.asarray(emitted),start_heading=heading)


def circling_ready_for_route(route,centers):
    """The first ready point whose preparation leg touches nothing; a loop can be joined anywhere."""
    from .circling_eval import LOOPS
    first=np.asarray(centers[route[0][0]],float);sign=int(np.sign(LOOPS[route[0][1]]))
    return next(iter(_ready_candidates(first,sign,centers)),circling_ready_xy(first,sign))


# Measured executed-minus-planned tip offset over the board, in metres: quadratic in
# (u,v), fitted on 130 qualified circling rollouts. The held wand
# droops toward -v, more on the side far from the robot. Expert motion only.
TIP_DROOP_COEFFICIENTS=np.array([[-.0003,.0045,-.0010,-.0035,.0058,-.0129],
                                 [-.0028,.0006,.0104,-.0471,-.0068,-.1108]])


def tip_droop(xy):
    u,v=np.asarray(xy,float).T
    return (TIP_DROOP_COEFFICIENTS@np.array([np.ones_like(u),u,v,u*u,u*v,v*v])).T


def droop_corrected(points,distance,total,*,ramp_m=.060):
    """Command the tip so it lands on the guide; no correction at the joined ends."""
    t=np.clip(np.minimum(np.asarray(distance)/ramp_m,(total-np.asarray(distance))/(3*ramp_m)),0.,1.)
    weight=t**3*(10.+t*(-15.+6.*t))
    corrected=np.array(points,float)
    corrected[:,:2]-=weight[:,None]*tip_droop(corrected[:,:2])
    return corrected


# Measured natively: at 40 mm the tip caught the holder wall and the inverse failed; these all pass.
SOCKET_ENTRY_AXIAL_M=.060
SOCKET_PREINSERT_AXIAL_M=.048
LIFT_AXIAL_M=.060
LIFT_SPEED_M_S=.07


def solver_samples(xy,z,mission_type,*,normal_rotation=None,held_rotation=None,held_offset=None,initial_body=None,maximum_step_m=.012,body_rotation_function=None,rotation_by_distance=None,return_parameters=False):
    local=np.c_[xy,z]
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(local,axis=0),axis=1))]
    if mission_type=='route':
        from scipy.interpolate import make_interp_spline
        keep=np.r_[True,np.diff(length)>1e-10]
        local=local[keep];length=length[keep]
        if len(local)<2:raise ValueError('route sampling requires two distinct points')
        curve=make_interp_spline(length,local,k=min(3,len(local)-1))
        # Bound geometric turn and wrist rotation per solver key. Uniform
        # 12 mm sampling can alias an otherwise smooth tight shoulder.
        dense_distance=np.linspace(0,length[-1],max(2,int(np.ceil(length[-1]/.001))+1))
        dense=curve(dense_distance)
        delta=np.diff(dense,axis=0)
        endpoint=np.minimum(dense_distance[:-1],dense_distance[-1]-dense_distance[:-1])<.13
        refinement_scale=maximum_step_m/.012
        spacing=np.where(endpoint,.006,.012)*refinement_scale
        travel=np.linalg.norm(delta,axis=1)/spacing
        turn_angle=np.arccos(np.clip(np.sum(delta[:-1]*delta[1:],axis=1)/np.maximum(np.linalg.norm(delta[:-1],axis=1)*np.linalg.norm(delta[1:],axis=1),1e-15),-1.,1.))
        turn=(np.r_[turn_angle[0],.5*(turn_angle[:-1]+turn_angle[1:]),turn_angle[-1]]/(np.where(endpoint,.12,.20)*refinement_scale)
              if len(turn_angle) else np.zeros(len(delta)))
        density=np.maximum(travel,turn)
        if normal_rotation is not None:
            from scipy.spatial.transform import Rotation
            if rotation_by_distance is not None:
                body_rotations=rotation_by_distance(dense_distance)
            elif body_rotation_function is None:
                body_rotations,_=route_body_rotations(dense,normal_rotation,initial_body=initial_body)
            else:body_rotations=body_rotation_function(dense)
            rotations=body_rotations@np.asarray(held_rotation).T
            eef=to_world(dense)-np.einsum('nij,j->ni',rotations,held_offset)
            rotation_delta=np.swapaxes(rotations[:-1],1,2)@rotations[1:]
            orientation=np.linalg.norm(Rotation.from_matrix(rotation_delta).as_rotvec(),axis=1)/(.025*refinement_scale)
            density=np.maximum.reduce([density,np.linalg.norm(np.diff(eef,axis=0),axis=1)/spacing,orientation])
        parameter=np.r_[0.,np.cumsum(density)]
        distances=np.linspace(0,parameter[-1],max(2,int(np.ceil(parameter[-1]))+1))
        sampled_parameters=np.interp(distances,parameter,dense_distance)
        sampled=curve(sampled_parameters)
    else:
        distances=np.linspace(0,length[-1],max(2,int(np.ceil(length[-1]/maximum_step_m))+1))
        sampled=np.column_stack([np.interp(distances,length,local[:,j]) for j in range(3)])
        sampled_parameters=distances
    return sampled,(sampled_parameters if return_parameters else np.zeros(len(distances),dtype=bool))

def route_body_rotations(points,normal_rotation,*,initial_body=None):
    """Keep one route attitude after the source's axial withdrawal.

    Points begin after axial withdrawal. Blend the source attitude over the
    whole stroke, keeping the shaft inward at both ends. Neither loops nor
    destination proximity restart the blend.
    """
    from scipy.spatial.transform import Rotation,Slerp
    points=np.asarray(points)
    travel=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    weight=np.zeros(len(points))
    rotations=np.repeat(np.asarray(normal_rotation)[None],len(points),axis=0)
    if initial_body is not None:
        span=float(travel[-1])
        blend=np.ones(len(points)) if span<=1e-12 else np.clip(travel/span,0.,1.)
        blend=np.clip(blend**3*(10+blend*(-15+6*blend)),0.,1.)
        source_frames=Rotation.from_matrix([initial_body,normal_rotation])
        rotations=Slerp([0.,1.],source_frames)(blend).as_matrix()
    return rotations,weight


def circling_body_rotations(points,initial_body,final_body):
    """Blend the reachable drawing attitude into both upright seat transfers."""
    from scipy.spatial.transform import Rotation,Slerp
    from .path import wand_rotation
    travel=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    normal=board_rotation()@wand_rotation()
    # Finish changing attitude in the seat transfer. A long blend kept
    # rotating the payload while its first connector passed a neighbour.
    span=min(.20,.20*float(travel[-1]))
    frames=[]
    for distance in travel:
        left=np.clip(distance/span,0.,1.);right=np.clip((travel[-1]-distance)/span,0.,1.)
        left=left**3*(10+left*(-15+6*left));right=right**3*(10+right*(-15+6*right))
        if distance<span:
            frames.append(Slerp([0,1],Rotation.from_matrix([initial_body,normal]))([left]).as_matrix()[0])
        elif travel[-1]-distance<span:
            frames.append(Slerp([0,1],Rotation.from_matrix([final_body,normal]))([right]).as_matrix()[0])
        else:frames.append(normal)
    return np.asarray(frames)


def circling_preparation_lead(ready,first_center,first_action,centers=None):
    """Keep going along the tangent into the first loop, or straight on if a stone stands there."""
    from .circling_eval import LOOPS
    from .path import HOLDER
    ready=np.asarray(ready,float)[:2];first_center=np.asarray(first_center,float)
    direction=_toward_loop(ready,first_center,int(np.sign(LOOPS[first_action])))
    if centers is not None:
        for center in centers.values():
            center=np.asarray(center,float)
            if np.linalg.norm(center-first_center)>1e-8 and _segment_gap(ready,ready+direction*READY_LEAD_LOOK_M,center)<READY_STONE_GAP_M:
                direction=(ready-HOLDER)/np.linalg.norm(ready-HOLDER)
                break
    return np.r_[direction*.030,0.]


def route_geometry_admission(points,segments,interior_curvature,*,bound=120.):
    """Measure every quintic and the full assembled three-dimensional guide.

    Analytic derivatives cover the holder fillets and bridges. Sampled turns
    additionally cover their junctions, the axial seat transfers and the
    original admitted guide. This is a sampled admission, not an analytic
    supremum certificate for the later robot reconstruction.
    """
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<3 or not np.isfinite(points).all():
        raise PhysicalActionIncompletableError('malformed assembled route geometry')
    delta=np.diff(points,axis=0);length=np.linalg.norm(delta,axis=1)
    keep=np.r_[True,length>1e-10]
    points=points[keep];delta=np.diff(points,axis=0);length=np.linalg.norm(delta,axis=1)
    turn=np.arctan2(np.linalg.norm(np.cross(delta[:-1],delta[1:]),axis=1),
                    np.sum(delta[:-1]*delta[1:],axis=1))
    curvature=turn/np.maximum(.5*(length[:-1]+length[1:]),1e-12)
    maximum=max(float(np.max(curvature,initial=0.)),float(interior_curvature),
                *[segment['maximum_curvature_per_m'] for segment in segments])
    regular=all(segment['minimum_parameter_speed']>1e-8 for segment in segments)
    detail={'schema':'wandwork.assembled_route_geometry.v1','bound_per_m':float(bound),
        'sample_count':len(points),'sampled_whole_guide_max_curvature_per_m':float(np.max(curvature,initial=0.)),
        'interior_guide_max_curvature_per_m':float(interior_curvature),'segments':segments,
        'maximum_curvature_per_m':maximum,'regular_segments':regular,
        'success':bool(regular and maximum<=bound*(1.+1e-6))}
    return detail

class WandworkOracle:
    def __init__(self,*,seed=0):
        self.seed=int(seed)
        self.solver=WandworkMotionSolver(transit_speed=.55,transit_speed_ceiling=.60,velocity_scale=.85,
            acceleration_scale=.70,collision_margin=.001,time_stretch=1.,approach_speed=.60,max_replans=2)
        self.key_poses=[];self.plan_blocks=[]

    @staticmethod
    def _emitted_stroke_chunks(native,mission_type):
        """The existing visible star emissions, split at invisible gaps."""
        chunks=[];chunk=[];last=None;birth=None
        lifetime=.65 if mission_type=='route' else 7.
        for row in native:
            point=to_board(row['tip_world']);time=float(row['time'])
            drawing=(row['held'] and .040<=point[2]<=.090 and np.all(abs(point[:2])<=[.240,.174]))
            if drawing:
                if last is None or np.linalg.norm(point[:2]-last)>.007:
                    last=point[:2].copy();birth=time;chunk.append(last)
            elif chunk:
                chunks.append(np.asarray(chunk));chunk=[]
            if birth is not None and time-birth>=lifetime:last=None;birth=None
        if chunk:chunks.append(np.asarray(chunk))
        return chunks

    @staticmethod
    def _admit_executed_stroke(env,route,mission_type):
        """Reject a physical demonstration that acquired an empty curl.

        Match the existing star-trail rendering interval, excluding seated
        contact jitter before/after drawing. This is expert admission only;
        the task judge still reads the whole native path without a height
        preference. The solved curve was independently checked before motion.
        """
        from .stroke_admission import admit_stroke,closed_subloops
        native=env.trajectory.tool_extra['wandwork_native']
        samples=native[::5]  # raw-motion diagnostic at 100 Hz
        points=to_board(np.asarray([row['tip_world'] for row in samples if row['held']]))
        keep=np.r_[True,np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)>1e-10]
        points=points[keep]
        visible=(points[:,2]>=.040)&(points[:,2]<=.090)&np.all(abs(points[:,:2])<=[.240,.174],axis=1)
        centers={part['id']:np.asarray(pose['xy']) for part,pose in env.scene.parts}
        detail=admit_stroke(points,centers,route,mission_type,tracking_margin_m=0.)
        # Do not connect across a gap in the rendered trail: that would
        # invent a segment and could invent a crossing. Keep the full path,
        # ignoring only empty contact jitter wholly outside the trail band.
        raw_visible=[loop for loop in detail['invalid_subloops'] if loop['winding'] or
                     visible[loop['first_segment']:loop['last_segment']+2].any()]
        # Match the existing renderer's actual star emission, not a new
        # distance rule in the task judge. Sub-star-spacing servo settling
        # does not draw a closed loop; keep its raw count visible below.
        chunks=WandworkOracle._emitted_stroke_chunks(native,mission_type)
        drawn=[]
        from .stroke_admission import small_curl
        for index,segment in enumerate(chunks):
            if len(segment)<4:continue
            drawn.extend(dict(loop,trail_segment=index) for loop in closed_subloops(segment,centers)
                         if (not loop['winding'] if mission_type=='route' else small_curl(loop)))
        invalid=[loop for loop in detail['invalid_subloops'] if loop['winding']]+drawn
        detail['raw_empty_curls_including_contact']=detail['empty_curls']
        detail['raw_empty_curls_in_trail_band']=sum(not loop['winding'] for loop in raw_visible)
        detail['emitted_star_points']=sum(len(segment) for segment in chunks)
        detail['invalid_subloops']=invalid
        detail['empty_curls']=sum(not loop['winding'] for loop in invalid)
        detail['success']=not invalid and detail['closure_order']==detail['expected_closure_order']
        detail['scope']='actual emitted star-trail projection; strict solved-path and whole-native task checks remain separate'
        env._wandwork_route_diagnostics['native_stroke_admission']=detail
        if not detail['success']:
            raise PhysicalActionIncompletableError('native expert stroke has an unrequested curl or closure: '+str(detail))

    def _move(self,env,keys,*,phase=None,cast_refiner=None,_cast_refinement=0):
        self.key_poses.extend(keys)
        start=len(env.trajectory.actions)
        if os.environ.get('WANDWORK_PLAN_LOG'):
            print(json.dumps({'kind':'planning_start','pid':os.getpid(),'scene_seed':int(env.scene.seed),'step':start,'keys':len(keys)}),flush=True)
        try:
            plan=self.solver.plan(env,keys)
        except CastCrossingError as error:
            if os.environ.get('WANDWORK_PLAN_LOG'):
                print(json.dumps(dict(kind='crossing_refusal',detail=error.diagnostics)),flush=True)
            if phase=='cast' and cast_refiner is not None and _cast_refinement<3:
                return self._move(env,cast_refiner(_cast_refinement+1),phase=phase,
                                  cast_refiner=cast_refiner,_cast_refinement=_cast_refinement+1)
            raise
        except CastCurvatureError as error:
            detail=dict(stage='cast_curvature_admission_before_timing',
                        maximum_curvature_per_m=error.curvature,cast_key_refinement_level=_cast_refinement,
                        parameter=error.parameter,tip_board=to_board(error.tip_world).tolist())
            env.__dict__.setdefault('_motion_failed_plans',[]).append(detail)
            if os.environ.get('WANDWORK_PLAN_LOG'):print(json.dumps(detail),flush=True)
            if phase=='cast' and cast_refiner is not None and _cast_refinement<3:
                return self._move(env,cast_refiner(_cast_refinement+1),phase=phase,
                                  cast_refiner=cast_refiner,_cast_refinement=_cast_refinement+1)
            error.diagnostics=detail
            raise
        if phase=='cast' and getattr(self.solver,'cast_mission_type',None)=='route':
            expected=env._wandwork_route_diagnostics.get('source_public_reference_q')
            planned=plan.diagnostics.get('reference_start_q')
            if expected is not None and planned is not None:
                plan.diagnostics['wandwork_source_reference_origin']={
                    'maximum_q_difference_rad':float(np.max(np.abs(np.asarray(expected)-planned))),
                    'cargo_bridge':plan.diagnostics.get('cargo_reference_bridge'),
                    'scope':'Compare the authored public-FK source origin with the actual shared-planner origin; native start/transition validation remains separate.'}
        if phase=='cast':plan.diagnostics['cast_key_refinement_level']=_cast_refinement
        geometry=plan.diagnostics.get('cast_solved_path')
        if geometry is not None:
            geometry['final_reference_duration_s']=float(plan.duration)
            scale=plan.duration/geometry['raw_toppra_duration_s']
            worst=plan.diagnostics.get('cast_curvature_worst')
            if worst is not None:
                if plan.diagnostics.get('cast_timing')=='toppra_with_minimum_jerk_endpoint_ramps':
                    from types import SimpleNamespace
                    from .natural_strokes import MinimumJerkTiming
                    clock=MinimumJerkTiming(SimpleNamespace(duration=geometry['raw_toppra_duration_s']*geometry['family_time_scale']))
                    times=np.linspace(0.,clock.duration,10001)
                    mapped_times,_,_=clock._phase(times)
                    at=float(np.interp(worst['time_s']*geometry['family_time_scale'],mapped_times,times))
                    rate=float(clock._phase(at)[1])
                    worst['final_reference_time_s']=at*plan.duration/clock.duration
                    worst['final_reference_tip_speed_m_s']=worst['tip_time_speed_m_s']*rate/(geometry['family_time_scale']*plan.duration/clock.duration)
                else:
                    worst['final_reference_time_s']=worst['time_s']*scale
                    worst['final_reference_tip_speed_m_s']=worst['tip_time_speed_m_s']/scale
        if phase=='cast' and plan.diagnostics.get('cast_max_sampled_solved_curvature_per_m',0.)>120.*(1.+1e-6):
            if os.environ.get('WANDWORK_PLAN_LOG'):
                print(json.dumps({'kind':'curvature_refusal','pid':os.getpid(),
                    'maximum':plan.diagnostics['cast_max_sampled_solved_curvature_per_m'],
                    'worst':plan.diagnostics.get('cast_curvature_worst')}),flush=True)
            detail=dict(plan.diagnostics,stage='cast_curvature_admission',maximum_allowed_curvature_per_m=120.)
            if not hasattr(env,'_motion_failed_plans'):env._motion_failed_plans=[]
            env._motion_failed_plans.append(detail)
            if cast_refiner is not None and _cast_refinement<3:
                return self._move(env,cast_refiner(_cast_refinement+1),phase=phase,
                    cast_refiner=cast_refiner,_cast_refinement=_cast_refinement+1)
            error=PhysicalActionIncompletableError('solved casting curve exceeds 120 rad/m; refusing a tight bend instead of timing it near a stop')
            error.diagnostics=detail
            raise error
        if os.environ.get('WANDWORK_PLAN_LOG'):
            print(json.dumps({'kind':'planned','pid':os.getpid(),'scene_seed':int(env.scene.seed),'duration':plan.duration,
                'samples':len(plan.samples),'curvature':plan.diagnostics.get('cast_max_sampled_solved_curvature_per_m'),
                'time_ratio':plan.diagnostics.get('cast_dense_speed_tightening'),'minimum_speed':plan.diagnostics.get('cast_spatial_speed_min_m_s'),
                'curvature_worst':plan.diagnostics.get('cast_curvature_worst')}),flush=True)
        if phase=='cast':env._wandwork_route_diagnostics['solver_tip_key_count']=len(keys)
        completed=False
        try:
            self.solver.execute(env,plan)
            completed=True
        finally:
            env._motion_plans.append(dict(plan.diagnostics,execution_completed=completed))
            self.plan_blocks.append({'phase':phase,'start_step':start,'end_step':len(env.trajectory.actions),
                'execution_completed':completed,'duration':plan.duration,
                'keys':[{'position':k.position.tolist(),'stop':k.stop,'approach':k.approach} for k in keys]})
            if phase=='cast':env._wandwork_route_diagnostics['cast_control_interval']=[start,len(env.trajectory.actions)]
        return plan

    def _event_step(self,env,aux):
        before=env._eef_pos().copy();failures=env._motion_setpoint.posture_failures
        env.step({'osc':np.r_[np.zeros(6),aux]})
        self.solver.validate_tick(env,before,{})
        if env._motion_setpoint.posture_failures!=failures:
            raise PhysicalActionIncompletableError('wandwork public inverse failed during a task event')

    def _jaw(self,env,close):
        start=len(env.trajectory.actions)
        completed=False
        try:
            for tick in range(24):
                sides=env._contact_sides('wand')
                q=env.data.qpos[env._native_finger_qids]
                supported_touch=(not close and len(sides)==1 and env.scene.table.get('mission_type')=='circling'
                                 and env.state()['docked'])
                open_jaws=np.all(abs(q)>=np.maximum(abs(np.asarray(env._native_tool.open_positions))-.001,0.))
                ready=len(sides)==2 if close else ((not sides or supported_touch) and open_jaws)
                if tick>=4 and ready:
                    completed=True
                    return
                self._event_step(env,1. if close else -1.)
            raise PhysicalActionIncompletableError('wand jaw event did not reach bilateral contact/clearance')
        finally:
            self.plan_blocks.append({'phase':'finger_close' if close else 'finger_release',
                'start_step':start,'end_step':len(env.trajectory.actions),'execution_completed':completed,
                'duration':.05*(len(env.trajectory.actions)-start),'keys':[]})

    def _show_goal_light(self,env,seconds=.75):
        """Stay still long enough to see the goal light; it can come on at the last tick.

        A residual creep can still restart the rest clock during this hold, so finish
        only once the wand has rested again. The judge reads the final state.
        """
        for _ in range(int(round(seconds*20))):
            self._event_step(env,-1.)
        for _ in range(80):
            if env.state()['settled_seconds']>=.5-1e-8:return
            self._event_step(env,-1.)
        raise PhysicalActionIncompletableError('wand did not stay at rest after the goal light')

    def _cast(self,env,route,*,mission_type="circling"):
        if mission_type=='route':return self._cast_path_topology(env,route)
        return self._cast_circling(env,route)

    def _transfer(self,env,keys,phase,ceiling=.15):
        """Handle the wand above its socket, before or after the planar cast."""
        previous=self.solver.transit_speed_ceiling
        self.solver.cast_profile=None
        self.solver.minimum_jerk_transfer=True
        self.solver.transit_speed_ceiling=ceiling
        try:return self._move(env,keys,phase=phase)
        finally:
            self.solver.transit_speed_ceiling=previous
            self.solver.minimum_jerk_transfer=False

    @staticmethod
    def _tilt_keys(start,finish,initial_body,final_body,held_offset,held_r,dock,
                   *,start_velocity=None,end_velocity=None,stop=True,steps=24):
        from scipy.interpolate import BPoly
        from scipy.spatial.transform import Rotation,Slerp
        zero=np.zeros(3)
        curve=BPoly.from_derivatives([0.,1.],[[start,zero if start_velocity is None else start_velocity,zero],
                                            [finish,zero if end_velocity is None else end_velocity,zero]])
        blend=Slerp([0.,1.],Rotation.from_matrix([initial_body,final_body]))
        keys=[]
        for j,t in enumerate(np.linspace(0.,1.,steps+1)[1:]):
            weight=float(np.clip(t**3*(10.+t*(-15.+6.*t)),0.,1.))
            rotation=blend([weight]).as_matrix()[0]@held_r.T
            keys.append(KeyPose(curve(t)-rotation@held_offset,rotation=rotation,aux=1.,
                exclude_geoms=dock,contact=True,stop=bool(stop and j==steps-1)))
        return keys

    def _cast_circling(self,env,route):
        """One fixed-attitude cast, with socket handling outside the gesture."""
        from .path import wand_rotation,HEIGHT
        from .paths_v2 import holder_clearance
        from .room_strokes import swept_turns
        from .spline_strokes import circling_guide
        from .evaluator import evaluate_path
        from .topology import minimum_segment_radius
        self.solver.cast_mission_type='circling';self.solver.curve_acceleration=2.
        self.solver.stroke_mission=dict(route=route,mission_type='circling')
        self.solver.tip_heading_rate=5.;self.solver.gentle_dock=True
        self.solver.dock_target=None;self.solver.cast_profile=None
        body=env._obj_body_ids['wand'];body_r=env.data.xmat[body].reshape(3,3).copy()
        grip=env.data.xpos[body]+body_r@np.array([0.,0.,GRIP])
        grasp_r=body_r@grip_roll('circling')@FLIP
        wand_geoms=tuple(env._native_object_geoms['wand'])
        dock=wand_geoms+tuple(g for g in range(env.model.ngeom)
                             if (env.model.geom(g).name or '').startswith('holder_'))
        self._move(env,[KeyPose(grip+body_r[:,2]*.012,rotation=grasp_r,aux=-1.),
            KeyPose(grip,rotation=grasp_r,aux=-1.,stop=True,approach='line',
                    exclude_geoms=wand_geoms,contact=True)],phase='pickup')
        self._jaw(env,True)
        held_offset=env._eef_matrix().T@(env.data.xpos[body]-env._eef_pos())
        held_r=env._eef_matrix().T@env.data.xmat[body].reshape(3,3)
        ik=self.solver._ik(env,self.solver.collision_margin)
        tool_p,tool_r=ik.forward(env._motion_setpoint.posture_q.copy())
        source=tool_p+tool_r@held_offset;axis=(tool_r@held_r)[:,2]
        withdrawn=source+axis*LIFT_AXIAL_M;ready=to_board(withdrawn)
        # Keep projected progress substantial while changing tilt. A nearly
        # stationary tip made translation and payload rotation cancel;
        # native tracking then drew small preparation/docking curls.
        # This neutral point clears every inset layout's stone buffers.
        centers={s['id']:np.asarray(p['xy']) for s,p in env.scene.parts}
        from .spline_strokes import lift_off,lift_velocities
        rising=board_rotation().T@axis
        ready[:2],lead_xy,lift_length,lift_rest=lift_off(route,centers,ready[:2],rising[:2])
        ready[2]=HEIGHT+float(holder_clearance(ready[:2]))
        stable=ready+np.r_[lead_xy,0.]
        stable[2]=HEIGHT+float(holder_clearance(stable[:2]))
        ready_key=ready.copy()
        normal=board_rotation()@wand_rotation()
        lead=to_world(stable)-to_world(ready);lead/=np.linalg.norm(lead)
        prepare=[KeyPose(tool_p+axis*.010,rotation=tool_r,aux=1.,approach='line',exclude_geoms=dock,contact=True),
                 KeyPose(tool_p+axis*LIFT_AXIAL_M,rotation=tool_r,aux=1.,approach='line',exclude_geoms=dock,contact=True,stop=lift_rest)]
        lift_start,lift_end=lift_velocities(rising,lift_length,lead_xy,lift_rest)
        prepare+=self._tilt_keys(withdrawn,to_world(ready),tool_r@held_r,normal,
                                held_offset,held_r,dock,start_velocity=board_rotation()@lift_start,
                                end_velocity=board_rotation()@lift_end,stop=False)
        fixed_r=normal@held_r.T
        for j,fraction in enumerate(np.linspace(0.,1.,7)[1:]):
            tip=to_world((1-fraction)*ready+fraction*stable)
            prepare.append(KeyPose(tip-fixed_r@held_offset,rotation=fixed_r,aux=1.,
                exclude_geoms=dock,contact=True,stop=bool(j==5)))
        # Tilting fast swings the long wand about 10 mm off its path (native trace), which reads as a corner.
        self._transfer(env,prepare,'prepare_wand',ceiling=LIFT_SPEED_M_S)
        # Re-measure the real contact-held transform after changing attitude.
        held_offset=env._eef_matrix().T@(env.data.xpos[body]-env._eef_pos())
        held_r=env._eef_matrix().T@env.data.xmat[body].reshape(3,3)
        ik=self.solver._ik(env,self.solver.collision_margin)
        reference_q=env._motion_setpoint.posture_q.copy();tool_p,draw_r=ik.forward(reference_q)
        ready=to_board(tool_p+draw_r@held_offset)
        seat_tip=env.end_dock+env.end_wand_r[:,2]*.0025
        entry=seat_tip+env.end_wand_r[:,2]*SOCKET_ENTRY_AXIAL_M
        preinsert_distance=SOCKET_PREINSERT_AXIAL_M
        preinsert_tip=seat_tip+env.end_wand_r[:,2]*preinsert_distance
        entry_board=to_board(entry);axis_board=board_rotation().T@env.end_wand_r[:,2]
        source_prefix=to_board(np.asarray([sample['tip_world']
            for sample in env.trajectory.tool_extra['wandwork_native']]))
        source_chunks=self._emitted_stroke_chunks(env.trajectory.tool_extra['wandwork_native'],'circling')
        drawing_prefix=source_chunks[-1] if source_chunks else np.empty((0,2))
        self.solver.stroke_prefix=np.asarray(drawing_prefix)[:,:2]
        desired_r=env.end_wand_r@held_r.T;seat=seat_tip-desired_r@held_offset
        self.solver.dock_target=seat.copy()
        centers={s['id']:np.asarray(p['xy']) for s,p in env.scene.parts}
        start_heading=(stable-ready_key)[:2]/np.linalg.norm((stable-ready_key)[:2])
        for attempt in range(4):
            self.solver.hand_seed=self.seed+int(env.scene.seed)*104729+attempt*1299709
            self.solver.hand_loop_speed=float(np.random.default_rng(self.solver.hand_seed).uniform(.115,.125))
            self.solver.hand_speed=.28
            goal_direction=-(board_rotation().T@env.end_wand_r[:,2])[:2]
            goal_direction/=np.linalg.norm(goal_direction)
            try:
                xy,detail=circling_guide(route,centers,self.solver.hand_seed,start=ready[:2],goal=entry_board[:2],
                                        goal_direction=goal_direction,source_prefix=source_prefix,drawing_prefix=drawing_prefix,
                                        start_heading=start_heading)
            except OracleIncompletableError as error:
                # Every seeded draw was refused; another seed searches the same room.
                raise PhysicalActionIncompletableError(str(error)) from error
            distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            def shoulder(t):
                t=np.clip(t,0.,1.);return 1.-t**3*(10.+t*(-15.+6.*t))
            height=np.asarray(detail['heights']).copy()
            delta=float(ready[2]-height[0])
            height+=delta*shoulder(distance/.12)
            # XY is already topology-admitted through the final axial
            # approach. Change height and attitude along that same path,
            # never by appending a second planar arc across the trail.
            from scipy.interpolate import BPoly,make_interp_spline
            last=detail['last_closure_index']
            if distance[-1]-distance[last]<.015:
                if attempt==3:raise PhysicalActionIncompletableError('Too little post-loop socket approach room')
                continue
            # A socket axis close to the board normal descends steeply. Over a
            # long window the C2 height curve would hump above the workspace,
            # so take the shortest rise that keeps the curve regular.
            drawn_height=height.copy()
            # Spread the rise and the attitude change: squeezed into 100 mm they slowed the pen and jogged the tip about 15 mm.
            for window in (.300,.200,.120,.090,.070,.055):
                height_start=int(np.searchsorted(distance,distance[-1]-window))
                # A closed loop still has a short outgoing tail. Keep the
                # drawing attitude through it; changing gravity load there
                # bent the contact-held tip across its previous trail.
                # A last stone beside the holder leaves too short a return for the tilt: squeezed in
                # there it threw the tip 20 to 40 mm into the stone, so it may start back on the coil.
                body_start=min(len(xy)-2,height_start)
                base=make_interp_spline(distance,drawn_height,k=3);at=distance[height_start]
                height_curve=BPoly.from_derivatives([at,distance[-1]],
                    [[base(at),base(at,1),base(at,2)],
                     [entry_board[2],0.,0.]])  # the stroke rests at the entry; the seat keys then run down the axis
                height=drawn_height.copy()
                height[height_start:]=height_curve(distance[height_start:])
                guide=np.c_[xy,height]
                spatial=make_interp_spline(distance,guide,k=3);v,a=spatial(distance,1),spatial(distance,2)
                curvature=float(np.max(np.linalg.norm(np.cross(v,a),axis=1)/np.maximum(np.linalg.norm(v,axis=1),1e-12)**3))
                if curvature<=105. and height.min()>=.040 and height.max()<=.115:break
            else:
                if attempt==3:raise PhysicalActionIncompletableError('No regular 3D socket approach: '+str(dict(
                    curvature=curvature,lowest=float(height.min()),highest=float(height.max()),entry=float(entry_board[2]))))
                continue
            from .room_strokes import assembled_circling_path
            good,verdict=evaluate_path(assembled_circling_path(guide,source_prefix),centers,route,primitive=True)
            if not good:raise OracleIncompletableError('fixed-attitude guide refused: '+str(verdict))
            env._wandwork_route_diagnostics=dict({k:v for k,v in detail.items() if k!='heights'},
                guide_board=guide.tolist(),assembled_guide_evaluator=verdict,
                maximum_curvature_per_m=max(detail['maximum_curvature_per_m'],curvature),
                height_endpoint_correction_m=delta,swept_turns=swept_turns(guide,centers),
                minimum_stone_radius_m=min(float(minimum_segment_radius(xy,c).min()) for c in centers.values()),
                drawing_attitude='constant through stone work, then one continuous shoulder into the socket')
            self.solver.cast_profile=(centers,frozenset(centers),held_offset.copy())
            self.solver.fixed_attitude_cast=True
            from scipy.spatial.transform import Rotation,Slerp
            joined=guide
            joined_distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(joined,axis=0),axis=1))]
            drawing_end=joined_distance[body_start]
            orientation=Slerp([0.,1.],Rotation.from_matrix([draw_r@held_r,env.end_wand_r]))
            def body_at(distance):
                fraction=np.clip((np.asarray(distance)-drawing_end)/(joined_distance[-1]-drawing_end),0.,1.)
                fraction=fraction**3*(10.+fraction*(-15.+6.*fraction))
                return orientation(fraction).as_matrix()
            def keys_at(refinement):
                sampled,parameters=solver_samples(joined[:,:2],joined[:,2],'route',normal_rotation=env.end_wand_r,
                    held_rotation=held_r,held_offset=held_offset,rotation_by_distance=body_at,
                    maximum_step_m=.012/(2**refinement),return_parameters=True)
                rotations=body_at(parameters)@held_r.T
                commanded=droop_corrected(sampled,parameters,joined_distance[-1])
                keys=[KeyPose(to_world(p)-rotation@held_offset,rotation=rotation,aux=1.,
                    exclude_geoms=dock if s>drawing_end else (),contact=bool(s>drawing_end))
                    for p,rotation,s in zip(commanded[1:],rotations[1:],parameters[1:])]
                # Any arrival direction meets the socket axis here, so the pen comes to rest first.
                keys[-1]=KeyPose(keys[-1].position,rotation=keys[-1].rotation,aux=1.,exclude_geoms=dock,contact=True,stop=True)
                return keys
            origin=(len(env.trajectory.actions),float(env.data.time))
            try:
                self._move(env,keys_at(0),phase='cast',cast_refiner=keys_at)
                break
            except (MotionPlanningError,PhysicalActionIncompletableError) as error:
                if os.environ.get('WANDWORK_PLAN_LOG'):
                    print(json.dumps(dict(kind='cast_proposal_refusal',attempt=attempt,error=str(error))),flush=True)
                if (origin!=(len(env.trajectory.actions),float(env.data.time))
                    or env.trajectory.tool_extra.get('wandwork_terminal_fault') or attempt==3):raise
            finally:
                self.solver.cast_profile=None
                self.solver.fixed_attitude_cast=False
        # Finish unloading the wand while moving along the socket axis, then
        # measure its real grip before contact insertion.
        self._transfer(env,[KeyPose((1-fraction)*entry+fraction*preinsert_tip-desired_r@held_offset,rotation=desired_r,aux=1.,
            exclude_geoms=dock,contact=True,stop=bool(j==5)) for j,fraction in enumerate(np.linspace(0.,1.,7)[1:])],'preinsert')
        ik=self.solver._ik(env,self.solver.collision_margin)
        tool_p,desired_r=ik.forward(env._motion_setpoint.posture_q.copy())
        # Correct the observed tip error in the public pose reference. Keep
        # the settled wrist attitude: re-imposing a rigid grasp after the
        # gravity load changes can push the tip sideways into the bore.
        seat=tool_p+(seat_tip-env.tip())
        self.solver.dock_target=seat.copy()
        self._transfer(env,[
            KeyPose(seat+env.end_wand_r[:,2]*(preinsert_distance-.020),rotation=desired_r,aux=1.,exclude_geoms=dock,contact=True),
            KeyPose(seat+env.end_wand_r[:,2]*.025,rotation=desired_r,aux=1.,approach='line',exclude_geoms=dock,contact=True),
            KeyPose(seat,rotation=desired_r,aux=1.,stop=True,approach='line',exclude_geoms=dock,contact=True)],'seat')
        self._jaw(env,False);self.solver.dock_target=None
        retreat_axis=env.data.xmat[body].reshape(3,3)[:,2].copy()
        park=env.start_dock+env.start_wand_r[:,2]*(GRIP+.065)+np.array([-.20,.08,.035])
        self._move(env,[KeyPose(env._eef_pos()+retreat_axis*.050,rotation=desired_r,aux=-1.,
                               approach='line',exclude_geoms=dock,contact=True),
                        KeyPose(park,rotation=desired_r,aux=-1.,stop=True)],phase='retreat')
        for _ in range(80):
            if env.state()['settled_seconds']>=.5-1e-8:
                self._admit_executed_stroke(env,route,'circling')
                self._show_goal_light(env)
                return env.trajectory
            self._event_step(env,-1.)
        raise PhysicalActionIncompletableError('circling wand did not seat and rest for half a second')

    def _cast_path_topology(self,env,route,*,mission_type='route',_preflight=0):
        """One solver-timed C2 gesture through side corridors, then axial seating."""
        from .route_topo import smooth_guide,word
        from .route_eval import evaluate_route_rollout
        self.solver.cast_mission_type=mission_type
        self.solver.stroke_mission=dict(route=route,mission_type=mission_type)
        self.solver.curve_acceleration=2.
        self.solver.gentle_dock=True
        self.solver.dock_target=None
        self.solver.hand_seed=self.seed+int(env.scene.seed)*104729+_preflight*1299709
        self.solver.hand_loop_speed=float(np.random.default_rng(self.solver.hand_seed).uniform(.115,.125))
        self.solver.hand_speed=(float(np.random.default_rng(self.solver.hand_seed).uniform(.153,.163))
                                if mission_type=='route' else .28)
        self.solver.tip_heading_rate=None if mission_type=='route' else 3.0
        body=env._obj_body_ids['wand']
        body_r=env.data.xmat[body].reshape(3,3).copy()
        grip=env.data.xpos[body]+body_r@np.array([0,0,GRIP])
        grasp_r=body_r@grip_roll(mission_type)@FLIP
        wand_geoms=tuple(env._native_object_geoms['wand'])
        dock=wand_geoms+tuple(g for g in range(env.model.ngeom)
                             if (env.model.geom(g).name or '').startswith('holder_'))
        if not _preflight:
            self._move(env,[KeyPose(grip+body_r[:,2]*.012,rotation=grasp_r,aux=-1.),
                           KeyPose(grip,rotation=grasp_r,aux=-1.,stop=True,approach='line',
                                   exclude_geoms=wand_geoms,contact=True)],phase='pickup')
            self._jaw(env,True)
        held_offset=env._eef_matrix().T@(env.data.xpos[body]-env._eef_pos())
        held_r=env._eef_matrix().T@env.data.xmat[body].reshape(3,3)
        ik=self.solver._ik(env,self.solver.collision_margin)
        reference_q=env._motion_setpoint.posture_q.copy()
        tool_p,tool_r=ik.forward(reference_q)
        source_tip=tool_p+tool_r@held_offset
        source_axis=(tool_r@held_r)[:,2]
        desired_r=env.end_wand_r@held_r.T
        seat_tip=env.end_dock+env.end_wand_r[:,2]*.0025
        axial_clearance=ROUTE_AXIAL_CLEARANCE_M if mission_type=='route' else .075
        extracted=source_tip+source_axis*axial_clearance
        entry=seat_tip+env.end_wand_r[:,2]*axial_clearance
        centers={s['id']:np.asarray(p['xy']) for s,p in env.scene.parts}
        if mission_type=='route':
            guide,detail=smooth_guide(route,centers,self.solver.hand_seed,to_board(extracted),
                board_rotation().T@source_axis,to_board(entry),board_rotation().T@env.end_wand_r[:,2])
        else:raise ValueError('circling is cast by _cast_circling')
        whole=np.vstack([to_board(env.tip()),to_board(extracted),guide,to_board(seat_tip)])
        if mission_type=='route':good,verdict=evaluate_route_rollout(whole,centers,word(route,centers))
        else:
            from .evaluator import evaluate_path
            good,verdict=evaluate_path(whole,centers,route,primitive=True)
        detail={k:v for k,v in detail.items() if k!='heights'}
        from .topology import minimum_segment_radius
        from .room_strokes import swept_turns
        detail['minimum_stone_radius_m']=min(float(minimum_segment_radius(whole[:,:2],c).min()) for c in centers.values())
        detail['swept_turns']=swept_turns(whole,centers)
        env._wandwork_route_diagnostics=dict(detail,assembled_guide_evaluator=verdict,
            source_public_reference_q=reference_q.tolist(),source_tip_board=to_board(source_tip).tolist(),
            source_axis_board=(board_rotation().T@source_axis).tolist(),guide_board=guide.tolist())
        if os.environ.get('WANDWORK_PLAN_LOG'):
            print(json.dumps({'kind':'route_guide','pid':os.getpid(),'detail':detail,
                'source_tip_board':to_board(source_tip).tolist(),
                'source_axis_board':(board_rotation().T@source_axis).tolist()}),flush=True)
        if not good or detail['minimum_stone_radius_m']<.038:
            raise PhysicalActionIncompletableError('path topology guide refused: '+str(dict(verdict,**detail)))
        self.solver.route_source_contact_target=grip.copy()
        self.solver.route_source_dock=env.start_dock.copy()
        self.solver.dock_target=seat_tip-desired_r@held_offset
        self.solver.cast_profile=(centers,frozenset(centers),held_offset.copy())
        def keys_at(refinement):
            sampled,_=solver_samples(guide[:,:2],guide[:,2],'route',normal_rotation=env.end_wand_r,
                held_rotation=held_r,held_offset=held_offset,initial_body=tool_r@held_r,
                maximum_step_m=.012/(2**refinement),
                body_rotation_function=(None if mission_type=='route' else
                    lambda points:circling_body_rotations(points,tool_r@held_r,env.end_wand_r)))
            bodies,_=route_body_rotations(sampled,env.end_wand_r,initial_body=tool_r@held_r)
            if mission_type!='route':bodies=circling_body_rotations(sampled,tool_r@held_r,env.end_wand_r)
            rotations=bodies@held_r.T
            keys=[KeyPose(tool_p+source_axis*.010,rotation=tool_r,aux=1.,approach='line',exclude_geoms=dock,contact=True),
                  KeyPose(tool_p+source_axis*axial_clearance,rotation=tool_r,aux=1.,approach='line',exclude_geoms=dock,contact=True)]
            for local,rotation in zip(sampled[1:],rotations[1:]):
                from .holders import holder_points
                contact=min(np.linalg.norm(local[:2]-h) for h in holder_points(mission_type))<.05
                keys.append(KeyPose(to_world(local)-rotation@held_offset,rotation=rotation,aux=1.,
                                    exclude_geoms=dock if contact else (),contact=contact))
            seat=self.solver.dock_target
            insertion_clearance=min(.040 if mission_type=='route' else .080,.8*axial_clearance)
            keys.extend([KeyPose(seat+env.end_wand_r[:,2]*insertion_clearance,rotation=desired_r,aux=1.,
                                 approach='line',exclude_geoms=dock,contact=True),
                         KeyPose(seat,rotation=desired_r,aux=1.,stop=True,approach='line',exclude_geoms=dock,contact=True)])
            return keys
        cast_start=(len(env.trajectory.actions),float(env.data.time))
        try:self._move(env,keys_at(0),phase='cast',cast_refiner=keys_at)
        except (MotionPlanningError,PhysicalActionIncompletableError) as error:
            unchanged=(cast_start==(len(env.trajectory.actions),float(env.data.time))
                       and not env.trajectory.tool_extra.get('wandwork_terminal_fault'))
            if not unchanged or _preflight>=3:raise
            refusals=env.__dict__.setdefault('_wandwork_preflight_refusals',[])
            refusals.append(str(error))
            return self._cast_path_topology(env,route,mission_type=mission_type,_preflight=_preflight+1)
        finally:
            self.solver.cast_profile=None
            self.solver.route_source_contact_target=None
        env._wandwork_route_diagnostics['preflight_refusals']=list(getattr(env,'_wandwork_preflight_refusals',[]))
        self._jaw(env,False)
        self.solver.dock_target=None
        retreat_axis=(env.end_wand_r[:,2] if mission_type=='route' else
                      env.data.xmat[body].reshape(3,3)[:,2].copy())
        if mission_type=='route':park_position,park_rotation=np.array([.285,.120,1.030]),desired_r
        else:
            park_position=(env.start_dock+env.start_wand_r[:,2]*(GRIP+.065)+np.array([-.20,.08,.035]))
            park_rotation=desired_r
        self._move(env,[KeyPose(env._eef_pos()+retreat_axis*.050,rotation=desired_r,aux=-1.,
                               approach='line',exclude_geoms=dock,contact=True),
                        KeyPose(park_position,rotation=park_rotation,aux=-1.,stop=True)],phase='retreat')
        for _ in range(80):
            if env.state()['settled_seconds']>=.5-1e-8:
                self._admit_executed_stroke(env,route,mission_type)
                self._show_goal_light(env)
                return env.trajectory
            self._event_step(env,-1.)
        raise PhysicalActionIncompletableError('route wand did not seat and rest for half a second')

    def return_and_release(self,env):
        """Seat by gravity after release, rather than squeezing against the V-rest."""
        body=env._obj_body_ids['wand']
        wand_geoms=tuple(env._native_object_geoms['wand'])
        holder=tuple(g for g in range(env.model.ngeom) if (env.model.geom(g).name or '').startswith('holder_'))
        dock=wand_geoms+holder
        self.solver.gentle_dock=True
        self.solver.cast_profile=None
        held_offset=env._eef_matrix().T@(env.data.xpos[body]-env._eef_pos())
        held_r=env._eef_matrix().T@env.data.xmat[body].reshape(3,3)
        desired_r=WAND_R@held_r.T
        returned=np.asarray(getattr(env,'end_dock',DOCK))+WAND_R[:,2]*.0025-desired_r@held_offset
        # Keep clearance through the narrow axial entry.
        entry=returned+board_rotation()[:,2]*.0002
        self.solver.dock_target=returned.copy()
        self._move(env,[KeyPose(entry+WAND_R@np.array([0,0,.028])+board_rotation()[:,2]*.020,
                               rotation=desired_r,aux=1.,exclude_geoms=dock,contact=True),
                       KeyPose(entry+WAND_R@np.array([0,0,.028]),rotation=desired_r,aux=1.,approach='line',exclude_geoms=dock,contact=True),
                       KeyPose(returned,rotation=desired_r,aux=1.,stop=True,approach='line',exclude_geoms=dock,contact=True)],phase='dock')
        self._jaw(env,False)
        # Clear the board in one departure. The released wand can accumulate
        # its required half second of quiet during this retreat.
        self._move(env,[KeyPose(returned+WAND_R@np.array([0,0,.050]),rotation=desired_r,aux=-1.,approach='line',exclude_geoms=dock,contact=True),
                        KeyPose(PARK_POSITION,rotation=PARK_R,aux=-1.,stop=True)],phase='retreat')
        for tick in range(40):
            if env.state()['settled_seconds']>=.5-1e-8:break
            self._event_step(env,-1.)
        else:raise PhysicalActionIncompletableError('wand did not dock and rest for half a second')
        return env.trajectory

    @strict_contact
    def execute(self,env,task):
        mission=task.mission if hasattr(task,'mission') else task
        original_step=env.step
        def bounded_step(action):
            if len(env.trajectory.actions)>=mission['step_budget']:
                raise PhysicalActionIncompletableError('wandwork oracle exceeded its mission-type step budget')
            return original_step(action)
        env.step=bounded_step
        env.bind_task(task)
        try:return self._cast(env,tuple(tuple(x) for x in mission['route']),mission_type=mission.get('mission_type') if mission.get('mission_type') in ('circling','route') else 'circling')
        finally:env.step=original_step

    @strict_contact
    def demonstrate_primitive(self,env,action):
        # Single operated stone; the other scene stones stay untouched. Text
        # carries the multi-stone identities/order, absent from this video.
        identity=env.scene.parts[0][0]['id']
        from vifbench.core.test_case import Task
        from vifbench.core.axes import Cell
        env.bind_task(Task({'family':'wandwork','mission_type':'demonstrate_primitive','route':[[identity,action]]},Cell.parse('a1.b1.c2.d5'),{},env.scene))
        result=self._cast(env,((identity,action),))
        from vifbench.core.test_case import Task
        from vifbench.core.axes import Cell
        from .evaluator import WandworkEvaluator
        task=Task({'family':'wandwork','mission_type':'demonstrate_primitive','selection':[identity],
                   'route':[[identity,action]]},Cell.parse('a1.b1.c2.d5'),{},env.scene)
        verdict=WandworkEvaluator().score(env.trajectory,env.state(),task)
        if not verdict.success:raise PhysicalActionIncompletableError('measured primitive failed: '+verdict.notes)
        return result

    @strict_contact
    def run(self,env,task):return self.execute(env,task)

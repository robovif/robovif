"""Shared solver with a measured, local docking speed cap."""
import numpy as np
from vifbench.motion import MotionSolver,MotionPlanningError


class CastCurvatureError(MotionPlanningError):
    """A solved bend already violates the existing cast admission bound."""
    def __init__(self,curvature):
        self.curvature=float(curvature)
        super().__init__(f'solved casting curve exceeds 120 rad/m before timing: {self.curvature:.6g}')


SETTLE_PLANAR_M=.02  # planar length of the axial leg from socket entry to pre-insert


class CastCrossingError(MotionPlanningError):
    """A final solved tip path contains an unrequested closed sub-loop."""
    def __init__(self, detail):
        self.diagnostics=detail
        super().__init__('solved casting path fails crossing/closure admission: '+str({
            'invalid_subloops':detail['invalid_subloops'][:2],
            'closures':detail.get('closure_order'),'expected':detail.get('expected_closure_order')}))

def configure_ik(ik):
    """Converge the shared public posture before fitting short docking curves.

    The default stationarity tolerance is comparable to the joint-curve fit
    tolerance. A short return can otherwise refine that numerical residual
    rather than a different physical path. Keep the same seven-axis mink
    objective, joint/self-collision limits and declared ready posture.
    """
    if getattr(ik,'_wandwork_public_precision',False):return ik
    solve=ik.solve
    def precise(position,rotation=None,seed=None,**kwargs):
        if kwargs.get('converged_posture'):
            scene=getattr(getattr(ik,'env',None),'scene',None)
            # Circling's quarter-turned wrist can relax slowly in the null space.
            # Stay below the shared 2e-5 joint-step limit without demanding
            # the route socket's 1e-8 precision throughout a long cast.
            precision=5e-6 if getattr(scene,'table',{}).get('mission_type')=='circling' else 1e-8
            kwargs['joint_tolerance']=min(float(kwargs.get('joint_tolerance',2e-5)),precision)
            kwargs['iterations']=max(int(kwargs.get('iterations',100)),400)
        from vifbench.motion.ik import IKError
        try:return solve(position,rotation,seed=seed,**kwargs)
        except IKError as error:
            if not kwargs.get('converged_posture'):
                # The upright grip can need more than 100 small constrained
                # IK steps at the board's far corner. Continue the same
                # iterate with the same objective and collision tolerances.
                continuation=ik.configuration.q[ik.qpos_ids].copy()
                kwargs['iterations']=max(int(kwargs.get('iterations',100)),400)
                return solve(position,rotation,seed=continuation,**kwargs)
            if not kwargs.get('converged_posture') or 'posture step' not in str(error):raise
            # Continue the same scratch IK iterate at the same tolerances.
            # This never advances the native plant or accepts an unconverged q.
            continuation=ik.configuration.q[ik.qpos_ids].copy()
            kwargs['iterations']=max(int(kwargs['iterations']),1200)
            return solve(position,rotation,seed=continuation,**kwargs)
    ik.solve=precise;ik._wandwork_public_precision=True
    return ik

def coalesce_dock_timing_grid(grid,knots):
    """Remove redundant timing samples, preserving every geometric knot."""
    grid=np.asarray(grid,float);knots=np.asarray(knots,float)
    distances=abs(grid[:,None]-knots[None,:])
    keep=np.any(distances==0.,axis=1)|(np.min(distances,axis=1)>1e-6)
    return grid[keep]


def coalesce_route_line_entries(ik,knots,exclusions,lines,contacts,global_lines,global_rotations,diagnostics):
    """Remove only a microscopic posture-only node before a checked line.

    The retained node must meet the line's original pose tolerance and both
    collision policies. The stricter intersection policy and line constraint
    apply to the merged edge; the complete inherited pipeline checks it again.
    """
    from scipy.spatial.transform import Rotation
    qs=list(knots);policies=list(exclusions);linear=list(lines);touch=list(contacts)
    chords=list(global_lines);rotations=list(global_rotations)
    index=1
    while index<len(qs)-1:
        if linear[index-1] or not linear[index] or chords[index] is None or rotations[index] is None:
            index+=1;continue
        before_p,before_r=ik.forward(qs[index-1]);entry_p,entry_r=ik.forward(qs[index])
        pose_delta=float(np.linalg.norm(before_p-entry_p))
        angle_delta=float(Rotation.from_matrix(before_r@entry_r.T).magnitude())
        if pose_delta>1e-6 or angle_delta>1e-5:
            index+=1;continue
        if (np.linalg.norm(before_p-chords[index][0])>.00015 or
            Rotation.from_matrix(rotations[index]@before_r.T).magnitude()>.003):
            index+=1;continue
        policy=tuple(g for g in policies[index-1] if g in set(policies[index]))
        contact=bool(touch[index-1] and touch[index])
        if not ik.clearance(qs[index-1],policy,contact=contact)[0]:
            index+=1;continue
        diagnostics.setdefault('wandwork_coalesced_line_entries',[]).append({
            'index_at_merge':index,'position_difference_m':pose_delta,'rotation_difference_rad':angle_delta,
            'retained_exclusions':list(policy),'retained_contact':contact})
        qs.pop(index)
        policies[index-1:index+1]=[policy]
        linear[index-1:index+1]=[True]
        touch[index-1:index+1]=[contact]
        chords[index-1:index+1]=[chords[index]]
        rotations[index-1:index+1]=[rotations[index]]
    return qs,policies,linear,touch,chords,rotations


def route_payload_derivatives(ik,path,s,domain,offset,*,step_scale=1.):
    """Exact q'' term plus a local rigid-body Jacobian directional derivative.

    The virtual joint perturbation has fixed norm and never samples another
    path interval. These scratch FK points are neither clamped nor executed.
    """
    q=np.asarray(path(float(s)));dq=np.asarray(path(float(s),1));ddq=np.asarray(path(float(s),2))
    offset=np.asarray(offset)
    def payload(value):
        position,rotation=ik.forward(value);jacobian=np.asarray(ik.tool_jacobian(value))
        lever=np.asarray(rotation)@offset
        matrix=jacobian[:3]+np.cross(jacobian[3:].T,lever).T
        return np.asarray(position)+lever,matrix
    position,matrix=payload(q);velocity=matrix@dq;acceleration=matrix@ddq
    norm=float(np.linalg.norm(dq))
    if norm>0.:
        direction=dq/norm;step=1e-4*float(step_scale)
        plus=payload(q+step*direction)[1]@dq
        minus=payload(q-step*direction)[1]@dq
        acceleration+=(plus-minus)*(norm/(2*step))
    if not all(np.isfinite(x).all() for x in (position,velocity,acceleration)):
        raise ValueError('nonfinite route payload derivatives')
    return position,velocity,acceleration


class WandworkMotionSolver(MotionSolver):
    def _trajectory_candidate(self,ik,knots,exclusions,lines,diagnostics,*,aux,contacts=None,
                              global_lines=None,global_rotations=None,task_poses=()):
        if (getattr(self,'cast_mission_type',None) in ('route','circling')
                and (getattr(self,'cast_profile',None) is not None
                     or (getattr(self,'gentle_dock',False) and getattr(self,'dock_target',None) is not None))
                and not diagnostics.get('ik_initial_clearance_floors')
                and contacts is not None and global_lines is not None and global_rotations is not None):
            knots,exclusions,lines,contacts,global_lines,global_rotations=coalesce_route_line_entries(
                ik,knots,exclusions,lines,contacts,global_lines,global_rotations,diagnostics)
        return super()._trajectory_candidate(ik,knots,exclusions,lines,diagnostics,aux=aux,
            contacts=contacts,global_lines=global_lines,global_rotations=global_rotations,task_poses=task_poses)

    def curvature_speed_limit(self,ik,path,s,domain):
        """Time the solved payload curve gently at bends, with FK in scratch.

        Centripetal acceleration and a three-radian-per-second heading cap
        slow tight bends while preserving one common speed on broad arcs.
        Circling retains its raised-holder contact-transfer exclusion.
        Route transfers use 3-D curvature where planar heading vanishes.
        """
        profile=getattr(self,'cast_profile',None)
        if profile is None or path is None or domain is None:return self.transit_speed_ceiling,0.
        from .path import to_board,HOLDER
        from .holders import holder_points
        offset=profile[2]
        def point(value):
            p,r=ik.forward(path(float(value)))
            return to_board(np.asarray(p)+np.asarray(r)@offset)
        lo,hi=map(float,domain);s=float(s);span=hi-lo
        if span<=0:return self.transit_speed_ceiling,0.
        fixed_cast=bool(getattr(self,'fixed_attitude_cast',False))
        if fixed_cast and hasattr(path,'cspl'):
            breaks=np.asarray(path.cspl.x)
            if len(breaks)>3 and (s<=breaks[1] or s>=breaks[-2]):
                # A clamped joint endpoint has zero speed and no defined
                # geometric heading. Its first/last polynomial can have
                # divergent curvature over an imperceptibly short distance.
                return self.transit_speed_ceiling,0.
        if (getattr(self,'cast_mission_type','circling')=='route' and s in (lo,hi)
                and np.linalg.norm(path(s,1))<=1e-9):
            # A clamped task endpoint has no heading. Its exact zero
            # derivative must not divide finite-difference roundoff.
            return self.transit_speed_ceiling,0.
        route_estimate=None
        if (getattr(self,'cast_mission_type','circling')=='route'
                and callable(getattr(ik,'tool_jacobian',None))):
            from .path import board_rotation
            basis=board_rotation().T;previous=None
            for refinement in range(6):
                world,world_velocity,world_acceleration=route_payload_derivatives(
                    ik,path,s,(lo,hi),offset,step_scale=2.**-refinement)
                p=to_board(world);v=basis@world_velocity;a=basis@world_acceleration
                near=min(np.linalg.norm(p[:2]-home) for home in holder_points('route'))<=.050
                speed=float(np.linalg.norm(v));planar=float(np.linalg.norm(v[:2]))
                if speed<1e-6:return self.transit_speed_ceiling,0.
                components=np.r_[np.cross(v,a)/speed**3,
                    0. if near or planar<1e-6 else (v[0]*a[1]-v[1]*a[0])/planar**3]
                value=max(float(np.linalg.norm(components[:3])),abs(float(components[3])))
                if previous is not None:
                    error=max(float(np.linalg.norm(components[:3]-previous[:3])),abs(float(components[3]-previous[3])))
                    prior=max(float(np.linalg.norm(previous[:3])),abs(float(previous[3])))
                    if error<=max(.01,.005*max(value,prior)):
                        # Retain the larger estimate plus its residual error;
                        # never choose the smaller value to admit a tight bend.
                        route_estimate=max(value,prior)+error
                        break
                previous=components
            if route_estimate is None:
                raise MotionPlanningError('route curvature derivative did not converge')
        else:
            h=span*1e-4
            if s-h<lo:
                h=min(h,(hi-s)/2);x0=point(s);x1=point(s+h);x2=point(s+2*h)
                v=(-3*x0+4*x1-x2)/(2*h);a=(x0-2*x1+x2)/h**2;p=x0
            elif s+h>hi:
                h=min(h,(s-lo)/2);x0=point(s);x1=point(s-h);x2=point(s-2*h)
                v=(3*x0-4*x1+x2)/(2*h);a=(x0-2*x1+x2)/h**2;p=x0
            else:
                left=point(s-h);p=point(s);right=point(s+h)
                v=(right-left)/(2*h);a=(right-2*p+left)/h**2
        mission_type=getattr(self,'cast_mission_type','circling')
        near_holder=(not fixed_cast and min(np.linalg.norm(p[:2]-home) for home in holder_points(mission_type))<=.050)
        if mission_type!='route' and not fixed_cast and (near_holder or not .035<=p[2]<=.095):
            return self.transit_speed_ceiling,0.
        planar=float(np.linalg.norm(v[:2]));speed=float(np.linalg.norm(v))
        if speed<1e-6 or (mission_type!='route' and planar<1e-6 and not near_holder):return self.transit_speed_ceiling,0.
        # A normal holder transfer has no planar heading. Its 3-D turn still
        # needs the same angular-speed bound as the rest of the route.
        k2=0. if near_holder or (mission_type=='route' and planar<1e-6) else abs(v[0]*a[1]-v[1]*a[0])/planar**3
        k3=float(np.linalg.norm(np.cross(v,a)))/speed**3
        curvature=max(float(k2),k3) if route_estimate is None else route_estimate
        if curvature<1e-6:return self.transit_speed_ceiling,curvature
        acceleration=float(getattr(self,'curve_acceleration',4.))
        heading=getattr(self,'tip_heading_rate',None)
        power_speed=(float(getattr(self,'hand_loop_speed',.12))*(16./curvature)**(1./3.)
                     if mission_type=='circling' else .16/(1.+.04*curvature)**(1./3.))
        return min(self.transit_speed_ceiling,np.sqrt(acceleration/curvature),power_speed,
                   float('inf') if heading is None else float(heading)/curvature),curvature

    def cast_speed_limit(self,position,rotation):
        """One stroke speed; disk boundaries are evaluator events, not stops."""
        if getattr(self,'cast_profile',None) is None:return self.transit_speed_ceiling
        from .path import to_board
        world_tip=np.asarray(position)+np.asarray(rotation)@self.cast_profile[2]
        tip=to_board(world_tip)
        if getattr(self,'cast_mission_type','circling')!='route' and not .035<=tip[2]<=.095:
            return self.transit_speed_ceiling
        if getattr(self,'cast_mission_type','circling')=='route':
            source=getattr(self,'route_source_dock',None)
            if source is not None and np.linalg.norm(world_tip-np.asarray(source))<=.040:
                return min(self.transit_speed_ceiling,.16)
        # A small seeded spatial speed change stays continuous through a loop.
        speed=float(getattr(self,'hand_speed',.16))
        phase=float(getattr(self,'hand_seed',0)%997)*2*np.pi/997
        if hasattr(self,'hand_seed'):speed*=1.+.025*np.sin(23.*tip[0]+17.*tip[1]+phase)
        return min(self.transit_speed_ceiling,speed)

    def cast_payload_speed(self,ik,q,dq,rotation):
        """Time a stroke at its wand tip, with world-frame twist: a long tilt moves the tip faster than the tool."""
        profile=getattr(self,'cast_profile',None)
        if profile is None:
            return float(np.linalg.norm(ik.tool_velocity(q,dq)))
        offset=np.asarray(profile[2])
        if np.linalg.norm(offset)<1e-12:
            return float(np.linalg.norm(ik.tool_velocity(q,dq)))
        jacobian=ik.tool_jacobian(q)
        linear=jacobian[:3]@dq;angular=jacobian[3:]@dq
        return float(np.linalg.norm(linear+np.cross(angular,np.asarray(rotation)@offset)))

    def _approach_velocity_constraint(self,ik,path,ss,locked,*,path_rate_limit=None):
        base=super()._approach_velocity_constraint(ik,path,ss,locked,path_rate_limit=path_rate_limit)
        if getattr(self,'cast_profile',None) is None:return base
        owner=self
        domain=(float(ss[0]),float(ss[-1]))
        class ClearanceVelocityConstraint(type(base)):
            def compute_constraint_params(self,candidate_path,gridpoints):
                params=list(base.compute_constraint_params(candidate_path,gridpoints))
                bounds=params[-1].copy()
                self.maximum_sampled_curvature_per_m=0.
                for index,s in enumerate(gridpoints):
                    q=candidate_path(float(s));position,rotation=ik.forward(q)
                    speed=owner.cast_payload_speed(ik,q,candidate_path(float(s),1),rotation)
                    if speed>1e-10:
                        curve_limit,curvature=owner.curvature_speed_limit(ik,candidate_path,s,domain)
                        self.maximum_sampled_curvature_per_m=max(self.maximum_sampled_curvature_per_m,curvature)
                        if curvature>120.*(1.+1e-6):
                            # Timing a cusp can create hours of near-zero
                            # motion before the oracle rejects the same bend.
                            error=CastCurvatureError(curvature)
                            error.parameter=float(s)
                            error.tip_world=(position+rotation@owner.cast_profile[2]).tolist()
                            raise error
                        limit=min(owner.cast_speed_limit(position,rotation),curve_limit)
                        bounds[index,1]=min(bounds[index,1],(limit/speed)**2)
                params[-1]=bounds
                return tuple(params)
        return ClearanceVelocityConstraint()

    def _time_path(self,ik,path,ss,locked,grid,velocity,acceleration,diagnostics):
        admission=getattr(self,'stroke_mission',None)
        profile=getattr(self,'cast_profile',None)
        transfer=False
        if admission is not None and profile is None:
            payload=next((p for p in getattr(ik,'payloads',()) if p.object_id=='wand'),None)
            if payload is not None:
                centers={part['id']:np.asarray(pose['xy']) for part,pose in ik.env.scene.parts}
                profile=(centers,frozenset(centers),payload.tool_to_body_position)
                admission=dict(route=[],mission_type='route')
                transfer=True
        if admission is not None and profile is not None and path is not None and ss is not None:
            from .path import to_board
            from .stroke_admission import admit_stroke
            def tip(s):
                position,rotation=ik.forward(path(float(s)))
                return to_board(position+rotation@profile[2])
            coarse=np.asarray([tip(s) for s in ss])
            length=float(np.linalg.norm(np.diff(coarse,axis=0),axis=1).sum())
            parameters=np.unique(np.r_[ss,np.linspace(ss[0],ss[-1],max(300,int(length/.0005)+1))])
            points=np.asarray([tip(s) for s in parameters])
            if not transfer and admission['mission_type']=='circling':
                # The judge reads the lift-off and the whole stroke together, so this check does too.
                # The cast ends above the socket; the axial settle is a separate transfer.
                prefix=getattr(self,'stroke_prefix',None)
                if prefix is not None and len(prefix):points=np.vstack([np.c_[prefix,np.full(len(prefix),points[0,2])],points])
            detail=admit_stroke(points,profile[0],admission['route'],admission['mission_type'],
                return_tracking_margin_m=.020 if not transfer and admission['mission_type']=='circling' else None)
            detail['samples']=len(points)
            diagnostics['transfer_stroke_admission' if transfer else 'cast_stroke_admission']=detail
            if not detail['success']:raise CastCrossingError(detail)
        trajectory,constraint=super()._time_path(ik,path,ss,locked,grid,velocity,acceleration,diagnostics)
        # Preserve every successful shared-solver result. Only a refused
        # docking plan retries redundant timing nodes; the geometric curve,
        # all spline knots and every physical bound remain unchanged.
        if (trajectory is None and getattr(self,'gentle_dock',False)
                and getattr(self,'dock_target',None) is not None
                and getattr(self,'cast_profile',None) is None):
            cleaned=coalesce_dock_timing_grid(grid,path.cspl.x)
            if len(cleaned)<len(grid):
                diagnostics['wandwork_dock_timing_grid_retry']={
                    'original_grid':np.asarray(grid).tolist(),'retry_grid':cleaned.tolist(),
                    'retained_spline_knots':np.asarray(path.cspl.x).tolist()}
                trajectory,constraint=super()._time_path(ik,path,ss,locked,cleaned,velocity,acceleration,diagnostics)
        if trajectory is None:return trajectory,constraint
        if getattr(self,'cast_profile',None) is None:
            if getattr(self,'minimum_jerk_transfer',False):
                from .natural_strokes import MinimumJerkTiming
                diagnostics['wandwork_transfer_timing']='minimum_jerk_endpoint_ramps'
                return MinimumJerkTiming(trajectory),constraint
            return trajectory,constraint
        times=np.linspace(0.,trajectory.duration,max(100,int(trajectory.duration/.0025)))
        ratio=1.;minimum=self.transit_speed_ceiling
        parameters=(trajectory._eval_params(times)[0] if path is not None and ss is not None else np.zeros(len(times)))
        maximum_curvature=0.
        for sample_index,(q,dq,s) in enumerate(zip(trajectory(times),trajectory(times,1),parameters)):
            position,rotation=ik.forward(q);limit=self.cast_speed_limit(position,rotation)
            curve_limit,curvature=self.curvature_speed_limit(ik,path,s,None if ss is None else (ss[0],ss[-1]))
            limit=min(limit,curve_limit)
            if (getattr(self,'cast_mission_type','circling')=='route' and curvature>maximum_curvature
                    and path is not None and ss is not None):
                from .path import to_board
                parameter_velocity=path(float(s),1)
                diagnostics['cast_curvature_worst']={
                    'curvature_per_m':float(curvature),'time_s':float(times[sample_index]),
                    'parameter':float(s),'parameter_domain':[float(ss[0]),float(ss[-1])],
                    'board_tip':to_board(position+rotation@self.cast_profile[2]).tolist(),
                    'joint_parameter_speed_norm':float(np.linalg.norm(parameter_velocity)),
                    'tip_parameter_speed_norm':self.cast_payload_speed(ik,q,parameter_velocity,rotation),
                    'tip_time_speed_m_s':self.cast_payload_speed(ik,q,dq,rotation),
                    'eef_time_speed_m_s':float(np.linalg.norm(ik.tool_velocity(q,dq)))}
            maximum_curvature=max(maximum_curvature,curvature)
            minimum=min(minimum,limit)
            ratio=max(ratio,self.cast_payload_speed(ik,q,dq,rotation)/limit)
        diagnostics['cast_spatial_speed_min_m_s']=minimum
        diagnostics['cast_dense_speed_tightening']=ratio
        diagnostics['cast_max_sampled_solved_curvature_per_m']=maximum_curvature
        if path is not None and hasattr(path,'cspl'):
            diagnostics['cast_solved_path']={
                'polynomial_convention':'scipy.PPoly descending powers',
                'breaks':np.asarray(path.cspl.x).tolist(),'coefficients':np.asarray(path.cspl.c).tolist(),
                'held_tip_offset_tool_m':np.asarray(self.cast_profile[2]).tolist(),
                'raw_toppra_duration_s':float(trajectory.duration),'raw_toppra_times_s':times.tolist(),
                'parameters':np.asarray(parameters).tolist(),'family_time_scale':float(ratio),
                'scope':'Solved geometric joint spline and sampled timing map before subsequent shared time scaling; native tracking is measured separately.'}
        if 'cast_curvature_worst' in diagnostics:
            diagnostics['cast_curvature_worst']['timing_stage']='before family and shared time scaling'
        from .natural_strokes import MinimumJerkTiming
        diagnostics['cast_timing']='toppra_with_minimum_jerk_endpoint_ramps'
        if ratio<=1.+1e-8:return MinimumJerkTiming(trajectory),constraint
        class SlowerTrajectory:
            duration=trajectory.duration*ratio
            def __call__(self,t,order=0):return trajectory(np.asarray(t)/ratio,order)/ratio**order
            def _eval_params(self,t):return trajectory._eval_params(np.asarray(t)/ratio)
            def __getattr__(self,name):return getattr(trajectory,name)
        return MinimumJerkTiming(SlowerTrajectory()),constraint

    def approach_speed_limit(self,position):
        target=getattr(self,'dock_target',None)
        if target is None:return min(self.approach_speed,.12)
        source=getattr(self,'route_source_contact_target',None)
        if source is not None and np.linalg.norm(np.asarray(position)-source)<=.040:return min(self.approach_speed,.12)
        distance=float(np.linalg.norm(np.asarray(position)-target))
        if getattr(self,'gentle_dock',False):
            if (getattr(self,'cast_mission_type','circling')=='route'
                    and getattr(self,'cast_profile',None) is not None and distance<=.060):
                return min(self.approach_speed,self.transit_speed_ceiling,.16)
            if getattr(self,'cast_mission_type',None)=='circling' and getattr(self,'cast_profile',None) is not None:
                return min(self.approach_speed,float(np.interp(distance,[0.,.040,.060],[.025,.025,self.transit_speed_ceiling])))
            return min(self.approach_speed,float(np.interp(distance,[0.,.040,.060],[.08,.08,self.transit_speed_ceiling])))
        return min(self.approach_speed,float(np.interp(distance,[0.,.015,.035],[.035,.035,.12])))

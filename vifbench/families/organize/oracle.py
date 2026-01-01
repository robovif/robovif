"""Privileged state solver using only public setpoint actions and real contact."""

from vifbench.envs.contact_mode import strict_contact
import math
import numpy as np
from vifbench.core.oracle import OracleIncompletableError,PhysicalActionIncompletableError
from vifbench.envs.robot import TABLE_TOP_Z, _tool_down_matrix
from .rotation import rotation_error_vector as _rotation_error_vector
from vifbench.envs.touch_robot import _rotvec_to_matrix
from .geometry import (
    local_bounds,
    packing_bounds,
    target_positions,
    object_bounds,
    object_pose_bounds,
    visible_bounds,
    SCALES,
)
from .split import training_rollout_violations


class _ReleaseFailure(OracleIncompletableError):
    """Stop in place when release is blocked; never regrasp and drop it."""


class _ContactLimit(OracleIncompletableError):
    """An irreversible rollout-wide contact-limit violation."""


def _failed_execution(error):
    diagnostics=getattr(error,'diagnostics',{})
    return bool(isinstance(error,PhysicalActionIncompletableError)
                or getattr(error,'recorded_execution_failure',False)
                or getattr(error,'execution_failure_record',None) is not None
                or (isinstance(diagnostics,dict) and diagnostics.get('execution_failed')))


def _placement_object_rotation(rotation):
    rotation=np.asarray(rotation)
    # Neither result mission requires leveling. Correct table yaw while
    # retaining harmless roll/pitch, including a marker's arbitrary axial roll.
    yaw=math.atan2(rotation[1,0],rotation[0,0])
    return _rotvec_to_matrix(np.array([0.,0.,-yaw]))@rotation


def _placement_body_position(name,kind,target,rotation,*,clearance=0.):
    lo,hi=object_bounds(dict(id=name,pos=[0.,0.,0.],rotation=rotation.tolist()),kind)
    a,b=packing_bounds(name,kind)
    center=np.asarray(target)[:2]+(a[:2]+b[:2])/2
    return np.r_[center-(lo[:2]+hi[:2])/2,target[2]-.0005+clearance-lo[2]]


def _target_object_rotation(name,kind,rotation):
    rotation=np.asarray(rotation)
    target=rotation if kind=='copy_placement' else _placement_object_rotation(rotation)
    if name in ('pear','grapes'):
        target=_rotvec_to_matrix(np.array([0.,0.,math.atan2(rotation[1,0],rotation[0,0])]))
    return target


class OrganizeOracle:
    @strict_contact
    def run(self, env, task):
        env = _Motion(env, task.test_scene, task.mission)
        mission = task.mission
        targets = target_positions(env.scene, mission)
        if mission["mission_type"] == "copy_placement":
            self.arrange_copy(env,targets)
            self.park(env)
            return self.finish(env,task)
        if mission["mission_type"] == "desk_zones":
            self.arrange_desk(env, targets)
            self.park(env)
            return self.finish(env, task)

    def arrange_copy(self,env,targets):
        """Do not fill a receptacle that obstructs a remaining source pinch."""
        from vifbench.motion.solver import MotionPlanningError
        kind='copy_placement';pending=set(targets);parked=set()
        parking_hint=None;parking_failures=set()
        for _ in range(12*len(targets)):
            if not pending:return
            objects={o['id']:o for o in env.state()['objects']}
            hands={n:self.landing_hand_bounds(env,n,objects[n],kind,
                    np.asarray(objects[n]['pos']),np.asarray(objects[n]['rotation'])) for n in pending}
            def hits(a,b,envelopes):
                return any(np.all(np.minimum(b+.004,hi)-np.maximum(a-.004,lo)>0) for lo,hi in envelopes)
            source_blockers={n:{other for other in objects if other!=n and
                hits(*object_bounds(objects[other],kind),hands[n])} for n in pending}
            destination_blockers={}
            for n in pending:
                R=_target_object_rotation(n,kind,objects[n]['rotation'])
                p=_placement_body_position(n,kind,targets[n],R)
                a,b=object_bounds(dict(objects[n],pos=p.tolist(),rotation=R.tolist()),kind)
                destination_blockers[n]={other for other in pending if other!=n and hits(a,b,hands[other])}
            # These AABBs are a broad phase, not proof of collision. Let the
            # shared IK validate a pickup even when its broad bounds overlap.
            ready=[n for n in pending if not destination_blockers[n]]
            blocked_pick=None
            if ready and parking_hint is None:
                name=min(ready,key=lambda n:(bool(source_blockers[n]),-object_bounds(objects[n],kind)[1][2],n))
                try:
                    self.pick_place(env,name,targets[name],kind)
                except MotionPlanningError as error:
                    # No failed plan has executed. Switching subjects is safe
                    # only with an empty hand; a held payload failure stops.
                    if (_failed_execution(error) or env.state()['robot_object_contact']
                            or not source_blockers[name]):raise
                    blocked_pick=name
                else:
                    pending.remove(name);parked.discard(name);continue
            movable=({parking_hint} if parking_hint is not None else
                     source_blockers[blocked_pick] if blocked_pick is not None else pending)
            parking_hint=None
            name=min(movable,key=lambda n:(n in parked,-object_bounds(objects[n],kind)[1][2],n))
            pending.add(name)
            if blocked_pick is not None:
                objects={o['id']:o for o in env.state()['objects']}
                hands={n:self.landing_hand_bounds(env,n,objects[n],kind,
                        np.asarray(objects[n]['pos']),np.asarray(objects[n]['rotation'])) for n in pending}
            R=_target_object_rotation(name,kind,objects[name]['rotation'])
            for y in (.220,.245,.265,.190,-.245,-.265):
                for x in (-.18,.18,-.09,.09,0.):
                    target=np.array([x,y,.0005]);p=_placement_body_position(name,kind,target,R)
                    if name in parked and np.linalg.norm(p[:2]-objects[name]['pos'][:2])<.025:continue
                    a,b=object_bounds(dict(objects[name],pos=p.tolist(),rotation=R.tolist()),kind)
                    half=np.asarray(env.scene.table['size'])[:2]
                    if np.any(a[:2]<-half+.002) or np.any(b[:2]>half-.002):continue
                    if not visible_bounds(a,b,(a[:2]+b[:2])/2):continue
                    if any(hits(a,b,hands[n]) for n in pending if n!=name):continue
                    # Parking is on bare table, including clearance from the
                    # subject's own assigned receptacle, not just its neighbours.
                    fixed=[*env.state()['receptacle_collision_bounds'],*env.state()['fixed_collision_bounds']]
                    if any(np.all(np.minimum(b,np.asarray(o['bounds'][1])+.004)-
                                      np.maximum(a,np.asarray(o['bounds'][0])-.004)>0) for o in fixed):continue
                    hand=self.landing_hand_bounds(env,name,objects[name],kind,p,R)
                    if any(np.all(np.minimum(hi,np.asarray(o['bounds'][1])+.004)-
                                      np.maximum(lo,np.asarray(o['bounds'][0])-.004)>0)
                           for lo,hi in hand for o in [*self.placement_obstacles(env,name,kind),*fixed]):continue
                    if any(np.linalg.norm(np.maximum(0,np.maximum(c[:2]-b[:2],a[:2]-d[:2])))<.024
                           for other in objects if other!=name for c,d in [object_bounds(objects[other],kind)]):continue
                    env.event('parking_plan',name,point=[x,y],frees=sorted(destination_blockers.get(name,set())),
                              blocked_pickup=blocked_pick)
                    try:
                        self.pick_place(env,name,target,kind,validate_destination=False)
                    except MotionPlanningError as error:
                        if _failed_execution(error) or env.state()['robot_object_contact']:raise
                        actual={o['id']:o for o in env.state()['objects']}
                        subject=actual[name]
                        source_hand=self.landing_hand_bounds(env,name,subject,kind,
                            np.asarray(subject['pos']),np.asarray(subject['rotation']))
                        parking_failures.add(name)
                        blockers=[n for n in actual if n not in parking_failures and
                                  hits(*object_bounds(actual[n],kind),source_hand)]
                        if not blockers:raise
                        parking_hint=min(blockers,key=lambda n:(-object_bounds(actual[n],kind)[1][2],n))
                        pending.add(parking_hint)
                        env.event('parking_pickup_blocked',name,blocker=parking_hint,error=str(error))
                    else:
                        parked.add(name);parking_failures.clear()
                    break
                else:continue
                break
            else:
                raise OracleIncompletableError('no clear temporary copy placement')
        raise OracleIncompletableError('copy placement dependencies did not resolve')

    def park(self, env):
        # Keep the release aperture until the whole hand has cleared nearby
        # objects; open fully only at the high parking pose.
        target=np.array([-.20,-.17,TABLE_TOP_Z+.22])
        rotation=np.asarray(env.state()['ee_rotation'])
        self.transfer(env,target,"",env.mission["mission_type"],
                      rotation=rotation,gripper=0.0,safe=TABLE_TOP_Z+.22)
        if not env.pose_event(target,rotation):
            raise OracleIncompletableError('arm did not reach the final readable pose')
        # Opening is an event. The evaluator supplies the only rest window.
        for _ in range(24):
            if env.state()['gripper_released']:
                break
            env.hold(1, gripper=-1.0)

    def finish(self, env, task):
        from .evaluator import OrganizeEvaluator, geometry_success

        # Result missions allow repairs. Revisit any object displaced after
        # its own placement.
        targets = target_positions(env.scene, task.mission)
        for _ in range(2):
            state = env.state()
            bad = []
            for name in task.mission["selection"]:
                partial = dict(
                    state, objects=[o for o in state["objects"] if o["id"] == name]
                )
                mission = dict(
                    mission_type=task.mission["mission_type"],
                    assignment={name: task.mission["assignment"][name]},
                )
                if not geometry_success(partial, env.scene, mission):
                    bad.append(name)
            if task.mission["mission_type"] == "desk_zones":
                from itertools import combinations

                for pair in combinations(task.mission["selection"], 2):
                    partial = dict(
                        state,
                        objects=[o for o in state["objects"] if o["id"] in pair],
                    )
                    mission = dict(
                        mission_type="desk_zones",
                        assignment={n: task.mission["assignment"][n] for n in pair},
                    )
                    if not geometry_success(partial, env.scene, mission):
                        bad.extend(n for n in pair if n not in bad)
            if not bad:
                break
            if task.mission['mission_type']=='desk_zones':
                self.arrange_desk(env,targets,force=bad)
            else:
                for name in bad:self.pick_place(env,name,targets[name],task.mission['mission_type'])
            self.park(env)
        evaluator = OrganizeEvaluator()
        # Objects settle during departure and subsequent manipulation. The
        # evaluator's terminal half second is the only remaining rest wait.
        env.hold(10, gripper=-1.0)
        trajectory = env.trajectory
        physical = env.state()
        if physical["physics_samples"] <= 0 or physical["physics_samples"] < len(
            trajectory.actions
        ):
            raise OracleIncompletableError("physical contact monitor did not run")
        if (physical.get('physics_coverage_complete') is False or physical.get('geometry_complete') is False):
            raise OracleIncompletableError('physical contact monitor coverage is incomplete')
        if physical["max_penetration_m"] > 0.001:
            raise OracleIncompletableError(
                "oracle exceeded the 1 mm contact-depth limit"
            )
        if not evaluator.score(trajectory,physical,task).success:
            raise OracleIncompletableError("organize did not reach the released half-second rest window")
        if task.instruction_spec.get("split") == "train":
            leaks = training_rollout_violations(
                task.test_scene, trajectory.tool_extra["simulator_states"]
            )
            if leaks:
                raise OracleIncompletableError(
                    "training rollout showed held-out units: " + str(leaks)
                )
        return trajectory

    def arrange_desk(self, env, targets,*,force=()):
        # Follow destinations that have no object in the landing footprint.
        # A temporary placement outside the mat breaks a genuine blocking cycle.
        from .evaluator import geometry_success

        pending = set(targets)
        completed = set()
        parked = {}
        initial=env.state()
        for name in sorted(pending):
            partial=dict(initial,objects=[o for o in initial["objects"] if o["id"]==name])
            mission=dict(mission_type="desk_zones",assignment={name:env.mission["assignment"][name]})
            if name not in force and geometry_success(partial,env.scene,mission):
                completed.add(name)
        pending-=completed
        for iteration in range(12 * len(targets)):
            if not pending:
                return
            objects = {o["id"]: o for o in env.state()["objects"]}
            candidates = sorted(
                pending, key=lambda n: (local_bounds(n, "desk_zones")[1][2], n)
            )
            blockers = {}
            landing_envelopes={}
            pickup_envelopes={name:self.landing_hand_bounds(env,name,objects[name],'desk_zones',
                np.asarray(objects[name]['pos']),np.asarray(objects[name]['rotation'])) for name in objects}
            pickup_blockers={name:{other for other in objects if other!=name and
                any(np.all(np.minimum(b,object_bounds(objects[other],'desk_zones')[1]+.001)
                    -np.maximum(a,object_bounds(objects[other],'desk_zones')[0]-.001)>0)
                    for a,b in pickup_envelopes[name])} for name in objects}
            for name in candidates:
                destination_rotation=_placement_object_rotation(objects[name]['rotation'])
                destination_position=_placement_body_position(name,'desk_zones',targets[name],destination_rotation)
                ob = dict(objects[name],pos=destination_position.tolist(),rotation=destination_rotation.tolist())
                lo, hi = object_bounds(ob, "desk_zones")
                # Match the native solver's 3 mm payload clearance, with
                # 1 mm for measured settling/tracking error. A neighbor that
                # already satisfies its zone may still need relocating.
                lo = lo - np.array([0.004, 0.004, 0])
                hi = hi + np.array([0.004, 0.004, 0])
                gripper_envelopes=self.landing_hand_bounds(env,name,objects[name],'desk_zones',
                    destination_position,destination_rotation)
                landing_envelopes[name]=gripper_envelopes
                blocked = set()
                for other in sorted(objects):
                    if other == name:
                        continue
                    a, b = object_bounds(objects[other], "desk_zones")
                    source_hit=any(np.all(np.minimum(gb,b+.001)-np.maximum(ga,a-.001)>0)
                                   for ga,gb in pickup_envelopes[name])
                    if source_hit:pickup_blockers[name].add(other)
                    if (np.all(np.minimum(hi[:2], b[:2])-np.maximum(lo[:2],a[:2])>0)
                        or any(np.all(np.minimum(gb,b+.001)-np.maximum(ga,a-.001)>0)
                               for ga,gb in [*gripper_envelopes,*pickup_envelopes[name]])):
                        blocked.add(other)
                blockers[name] = blocked
            # A parked object must stay out of the way until the blocked work
            # has progressed. Returning the lowest object immediately creates
            # the same dependency again on every iteration.
            active=[n for n in candidates if n not in parked]
            # Prefer all ready unparked work. If it is blocked, a ready parked
            # object can still free a dependency; return those in FIFO order.
            returning=sorted((n for n in candidates if n in parked),
                             key=lambda n:(parked[n],n))
            physical_blockers={n:set(v) for n,v in blockers.items()}
            return_pickup_waits={}
            def return_waits_for(name):
                R=_placement_object_rotation(objects[name]['rotation'])
                p=_placement_body_position(name,'desk_zones',targets[name],R)
                a,b=object_bounds(dict(objects[name],pos=p.tolist(),rotation=R.tolist()),'desk_zones')
                return_pickup_waits[name]={other for other in pending if other!=name and any(
                    np.all(np.minimum(b+.001,hi)-np.maximum(a-.001,lo)>0)
                    for lo,hi in pickup_envelopes[other])}
                return {other for other in pending if other!=name and any(
                    np.all(np.minimum(b+.001,hi)-np.maximum(a-.001,lo)>0)
                    for envelopes in (landing_envelopes[other],pickup_envelopes[other])
                    for lo,hi in envelopes)}
            for name in returning:blockers[name]|=return_waits_for(name)
            ready = next((n for n in active+returning if not blockers[n]), None)
            if ready is not None:
                self.pick_place(env, ready, targets[ready], "desk_zones")
                pending.remove(ready)
                completed.add(ready)
                parked.pop(ready,None)
                # A later pickup can displace a completed neighbor. Re-open its
                # work rather than silently treating the old placement as done.
                state = env.state()
                for name in sorted(completed):
                    partial = dict(
                        state, objects=[o for o in state["objects"] if o["id"] == name]
                    )
                    mission = dict(
                        mission_type="desk_zones",
                        assignment={name: env.mission["assignment"][name]},
                    )
                    if not geometry_success(partial, env.scene, mission):
                        completed.remove(name)
                        pending.add(name)
                continue
            name = cycle_blocker(blockers)
            physical_movers=set().union(*physical_blockers.values())
            if physical_movers and name not in physical_movers:
                name=min(physical_movers,key=lambda n:(bool(pickup_blockers[n]),n not in parked,
                    -object_bounds(objects[n],'desk_zones')[1][2],n))
            elif not physical_movers:
                movable_sources=set().union(*return_pickup_waits.values())
                if movable_sources:
                    name=min(movable_sources,key=lambda n:(bool(pickup_blockers[n]),-object_bounds(objects[n],'desk_zones')[1][2],n))
            clearing=set()
            while pickup_blockers.get(name):
                if name in clearing:
                    raise OracleIncompletableError('desk source pickup clearances form a cycle')
                clearing.add(name)
                name=max(pickup_blockers[name],key=lambda n:(object_bounds(objects[n],'desk_zones')[1][2],n))
            dependents=[n for n in candidates if n!=name and name in physical_blockers[n]]
            if not dependents:dependents=[n for n in candidates if n!=name and name in return_pickup_waits.get(n,set())]
            if not dependents:dependents=list(clearing)
            if not dependents:dependents=[n for n in candidates if n!=name and name in blockers[n]]
            critical=min(dependents,key=lambda n:(len(physical_blockers.get(n,set())),n)) if dependents else None
            critical_envelopes=[]
            if critical is not None:
                critical_rotation=_placement_object_rotation(objects[critical]['rotation'])
                critical_position=_placement_body_position(critical,'desk_zones',targets[critical],critical_rotation)
                critical_envelopes=[*pickup_envelopes[critical],*self.landing_hand_bounds(env,critical,
                    objects[critical],'desk_zones',critical_position,critical_rotation)]
            if name in parked:env.event('parking_relocate',name,previous_iteration=parked[name])
            if name in completed:
                completed.remove(name)
                pending.add(name)
            parked_rotation=_placement_object_rotation(objects[name]['rotation'])
            preferred=(
                [0, 0.220],
                [-0.115, 0.220],
                [0.115, 0.220],
                [0, 0.245],
                [-0.18, 0.220],
                [0.18, 0.220],
            )
            search=[(x,y) for y in (.205,.225,.245,.265)
                    for x in (0.,-.07,.07,-.035,.035,-.10,.10,-.14,.14,-.18,.18,-.21,.21,-.235,.235)]
            for point in (*preferred,*search):
                parked_position=_placement_body_position(name,'desk_zones',np.r_[point,.0005],parked_rotation)
                if name in parked and np.linalg.norm(parked_position[:2]-objects[name]['pos'][:2])<.020:
                    continue
                a,b=object_bounds(dict(objects[name],pos=parked_position.tolist(),rotation=parked_rotation.tolist()),'desk_zones')
                half=np.asarray(env.scene.table['size'])[:2]
                if np.any(a[:2]<-half+.002) or np.any(b[:2]>half-.002):continue
                if a[1]<env.scene.table['fixture_origin'][1]+.170:continue
                if not visible_bounds(a,b,(a[:2]+b[:2])/2):
                    continue
                clear = True
                hand=self.landing_hand_bounds(env,name,objects[name],'desk_zones',parked_position,parked_rotation)
                if any(np.all(np.minimum(gh,np.asarray(o['bounds'][1])+.001)
                        -np.maximum(gl,np.asarray(o['bounds'][0])-.001)>0)
                       for gl,gh in hand for o in self.placement_obstacles(env,name,'desk_zones')):
                    continue
                if critical is not None:
                    R=_placement_object_rotation(objects[critical]['rotation'])
                    p=_placement_body_position(critical,'desk_zones',targets[critical],R)
                    future_lo,future_hi=object_bounds(dict(objects[critical],pos=p.tolist(),rotation=R.tolist()),'desk_zones')
                    if any(np.all(np.minimum(gh,future_hi+.001)-np.maximum(gl,future_lo-.001)>0) for gl,gh in hand):
                        continue
                if any(np.all(np.minimum(b+.001,gb)-np.maximum(a-.001,ga)>0)
                       for ga,gb in critical_envelopes):
                    continue
                for other in objects:
                    if other == name:
                        continue
                    c, d = object_bounds(objects[other], "desk_zones")
                    if (
                        np.linalg.norm(
                            np.maximum(0, np.maximum(c[:2] - b[:2], a[:2] - d[:2]))
                        )
                        < 0.024
                    ):
                        clear = False
                        break
                if clear:
                    env.event('parking_plan',name,point=list(point),frees=critical)
                    self.pick_place(
                        env,
                        name,
                        [*point, 0.0005],
                        "desk_zones",
                        validate_destination=False,
                    )
                    parked[name]=iteration
                    # A completed object may still need relocating to unblock
                    # pending work. Keep that dependency in the pending graph
                    # so the parked blocker cannot return before its pickup.
                    if critical in completed:
                        completed.remove(critical)
                        pending.add(critical)
                        env.event('parking_reopens_dependency',critical,blocker=name)
                    break
            else:
                raise OracleIncompletableError("no visible temporary desk pickup area")
        raise OracleIncompletableError("desk placement dependencies did not resolve")

    def landing_hand_bounds(self,env,name,source,kind,position,rotation):
        _,_,center,z,pickup_rotation=self.grasp_spec(env,name,source,kind)
        source_rotation=np.asarray(source['rotation'])
        offset=np.r_[center[:2],z]-source['pos']-[0,0,TABLE_TOP_Z]
        ee=position+[0,0,TABLE_TOP_Z]+rotation@source_rotation.T@offset
        hand_rotation=rotation@source_rotation.T@pickup_rotation
        lo,hi=object_bounds(dict(source,pos=position.tolist(),rotation=rotation.tolist()),kind)
        width=self.pinch_width(name,kind,lo,hi,hand_rotation)
        step=env.state()['gripper_target_step_m']
        spans=np.full(2,min(.04,math.ceil((width/2+.006)/step)*step))
        return [(a+ee-[.002,.002,TABLE_TOP_Z+.001],b+ee+[.002,.002,-TABLE_TOP_Z+.001])
            for a,b in env.gripper_bounds(target_spans=spans,initial_spans=np.zeros(2),pose_rotation=hand_rotation)]

    def pick_place(self, env, name, target, kind, *, validate_destination=True):
        from vifbench.motion.solver import MotionPlanningError
        env.event("placement_start", name, target=list(target))
        for recovery in range(3):
            try:
                self._pick_place_attempt(env, name, target, kind, validate_destination=validate_destination)
                if validate_destination:
                    from .evaluator import geometry_success

                    state = env.state()
                    state["objects"] = [o for o in state["objects"] if o["id"] == name]
                    partial = dict(
                        mission_type=kind,
                        assignment={name: env.mission["assignment"][name]},
                    )
                    if not geometry_success(
                        state, env.scene, partial
                    ):
                        raise OracleIncompletableError(
                            f"{name} did not settle inside its destination"
                        )
                env.event("placement_complete" if validate_destination else "parking_complete", name)
                return
            except (_ReleaseFailure,_ContactLimit) as exc:
                env.event("placement_failure",name,recovery=recovery,error=str(exc))
                raise
            except MotionPlanningError as exc:
                # Shared planning already exhausted its bounded candidates;
                # retrying the same pickup cannot repair an obstruction.
                env.event('placement_failure',name,recovery=recovery,error=str(exc))
                raise
            except OracleIncompletableError as exc:
                env.event("placement_failure", name, recovery=recovery, error=str(exc))
                if recovery == 2 or _failed_execution(exc):
                    raise
                state=env.state()
                if state.get("robot_object_contact",state["finger_object_contact"]):
                    raise
                p = env._eef_pos()
                retreat=np.array([p[0],p[1],TABLE_TOP_Z+.20])
                if (np.linalg.norm(retreat-p)>.003 or
                        np.linalg.norm(retreat-np.asarray(state['setpoint_pos']))>.003):
                    self.transfer(env,retreat,"",kind,
                                  rotation=np.asarray(env.state()['ee_rotation']),gripper=0.0,safe=TABLE_TOP_Z+.20)
                for _ in range(24):
                    if env.state()['gripper_released']:break
                    env.hold(1, gripper=-1.0)

    def pinch_width(self,name,kind,lo,hi,rotation):
        # Clamp's isolated screw rod is the pinch surface, rather than its
        # entire U frame. Plan and execute the same aperture around that rod.
        if name=='clamp':return .008*SCALES[kind].get(name,1.0)
        return float(abs(np.asarray(rotation)[:,0])@(hi-lo))

    def _move_to_grasp(self,env,name,kind,target,rotation,width,alternatives):
        """Keep nominal pickup unchanged; narrow empty jaws after exhaustion."""
        from vifbench.motion.solver import MotionPlanningError
        trajectory=getattr(env,'trajectory',None)
        before=len(trajectory.actions) if trajectory is not None else None
        def descend():
            return env.move(target,rotation=rotation,gripper=0.0,speed=.065,settle=0,
                            contact_object=name,approach='line',position_options=alternatives)
        try:return descend()
        except MotionPlanningError as error:
            if (kind!='copy_placement' or name not in ('screwdriver','stapler')
                    or before is None or len(trajectory.actions)!=before or _failed_execution(error)):
                raise
            state=env.state()
            if (state.get('robot_object_contact',state.get('finger_object_contact',True))
                    or state.get('grasped_objects')):
                raise
            minimum=width/2+.003
            step=state['gripper_target_step_m']
            spans=abs(np.asarray(state['gripper_target_qpos']))
            if not np.isfinite(minimum) or not np.isfinite(step) or step<=0 or min(spans)-step<minimum:
                raise
            env.event('narrow_grasp_aperture_retry',name,original_error=str(error),
                old_target_spans=spans.tolist(),minimum_half_aperture_m=float(minimum),
                trigger='original_contact_planning_options_exhausted')
            # This is an empty-hand jaw event at the already reached high
            # pregrasp pose. Every tick retains the ordinary native guards.
            for pulse in range(25):
                state=env.state();spans=abs(np.asarray(state['gripper_target_qpos']))
                if (state.get('robot_object_contact',state.get('finger_object_contact',True))
                        or state.get('grasped_objects')):
                    raise _ReleaseFailure(f'{name} contacted an object during empty-jaw narrowing')
                if min(spans)-state['gripper_target_step_m']<minimum:break
                if pulse==24:raise _ReleaseFailure(f'{name} narrowed pickup aperture did not terminate')
                env.hold(1,gripper=1.0)
            for wait in range(49):
                state=env.state()
                if (state.get('robot_object_contact',state.get('finger_object_contact',True))
                        or state.get('grasped_objects')):
                    raise _ReleaseFailure(f'{name} contacted an object during empty-jaw convergence')
                if np.max(abs(abs(np.asarray(state['gripper_qpos']))-
                              abs(np.asarray(state['gripper_target_qpos']))))<=.00025:break
                if wait==48:raise _ReleaseFailure(f'{name} narrowed pickup aperture did not converge')
                env.hold(1,gripper=0.0)
            state=env.state()
            if (state.get('robot_object_contact',state.get('finger_object_contact',True))
                    or state.get('grasped_objects') or min(abs(np.asarray(state['gripper_qpos'])))<width/2+.002):
                raise _ReleaseFailure(f'{name} narrowed pickup aperture lost empty-hand clearance')
            return descend()

    def grasp_spec(self,env,name,ob,kind):
        """One nominal pinch calculation for pickup and desk clearance."""
        # Long objects lie along table X; fingers close along table Y.
        # Fruits/cups have their recipe's own conservative pinch point.
        world_lo, world_hi = object_bounds(ob, kind)
        center = (world_lo + world_hi) / 2 + np.array([0, 0, TABLE_TOP_Z])
        # Pinch the handle rather than a tool's narrow shaft or open jaw.
        pinch = {
            "screwdriver": [-0.023, 0, 0.010],
            "wrench": [-0.018, 0, 0.007],
            "paintbrush": [0.023, 0, 0.006],
            "pliers": [-0.018, 0, 0.007],
            "hammer": [-0.020, 0, 0.009],
            "clamp": [0.020, 0.008, 0.008],
            "spoon": [0.025, 0, 0.005],
            "car": [-0.003, 0, 0.023],
        }.get(name)
        if pinch is not None:
            from .household import build

            scale = SCALES[kind].get(name, 1.0)
            # Landmarks above use the authored design frame. build
            # recentres each recipe and moves its support plane to zero.
            local_pinch = (np.array(pinch) - build(name).design_origin) * scale
            center = (
                np.array(ob["rotation"]) @ local_pinch
                + ob["pos"]
                + np.array([0, 0, TABLE_TOP_Z])
            )
        fruit_center=name in ('pear','strawberry','grapes')
        if fruit_center:
            from .geometry import mass_properties
            centroid=np.fromstring(mass_properties(name,kind)['pos'],sep=' ')
            center=np.asarray(ob['rotation'])@centroid+ob['pos']+[0,0,TABLE_TOP_Z]
        finger_clearance = (
            -min(lo[2] for lo, hi in env.state()["gripper_contact_bounds"]) + 0.0015
        )
        grasp_z = max(
            world_lo[2] + TABLE_TOP_Z + finger_clearance,
            center[2] - 0.0036,
            world_hi[2] + TABLE_TOP_Z - env.state()["palm_clearance"] + 0.004,
        )
        if fruit_center:
            # Decorative stems/leaves are poor pinch targets. The palm's
            # lowest knuckle is beside the central slot, not a solid ceiling
            # over a thin stem; grip the physical fruit's broad centre.
            grasp_z=max(world_lo[2]+TABLE_TOP_Z+finger_clearance,center[2]+.004)
            if name == 'pear':
                # The pear's neck reaches the palm before a low body pinch.
                # Keep the palm above its full physical envelope and close
                # around the narrower upper body with the same real pads.
                grasp_z=max(grasp_z,world_hi[2]+TABLE_TOP_Z-env.state()['palm_clearance']+.003)
            if name == 'grapes':
                grasp_z=max(grasp_z,world_hi[2]+TABLE_TOP_Z-env.state()['palm_clearance']+.008)
        # Use the upper part of the available pinch surface. A low pinch
        # leaves the hand below a bowl/box rim before the object reaches
        # its support. Keep at least 6 mm of vertical pad overlap.
        pad_bottom=min(a[2] for a,b in env.state()["gripper_contact_bounds"])
        if name in ("block","eraser","sharpener","stapler","car","glue_stick"):
            raise_by=0. if name=='eraser' and kind=='copy_placement' else .008
            grasp_z=min(grasp_z+raise_by,world_hi[2]+TABLE_TOP_Z-pad_bottom-.006)
        if kind=='desk_zones' and name in ('stapler','mug'):
            # Pinch the upper body so the fingers clear nearby low objects,
            # retaining 8 mm of measured pad/object height overlap.
            actual_pad_bottom=min(a[2] for (a,b),is_pad in zip(
                env.state()['gripper_contact_bounds'],env.state()['gripper_bounds_is_pad']) if is_pad)
            grasp_z=world_hi[2]+TABLE_TOP_Z-actual_pad_bottom-.008
        if name=="car":
            from .household import build
            height=.029
            high=np.array(ob["rotation"]) @ ((np.array([-.003,0,height])-build(name).design_origin)
                *SCALES[kind].get(name,1.0))+ob["pos"]+[0,0,TABLE_TOP_Z]
            grasp_z=max(grasp_z,float(high[2]))
        if name=='tape':grasp_z+=.004
        object_rotation=np.asarray(ob["rotation"])
        object_yaw=math.atan2(object_rotation[1,0],object_rotation[0,0])
        rot = _tool_down_matrix((math.pi if name=="clamp" else math.pi/2)+object_yaw)
        if fruit_center:
            # A fallen fruit's long axis is no longer its authored table X.
            # Closing across the narrower horizontal extent avoids pinching
            # stem-to-base and keeps the fingers inside the receptacle rim.
            extent=world_hi-world_lo
            rot=_tool_down_matrix(0. if extent[0]<extent[1] else math.pi/2)
        if name == 'cup':
            # A round tumbler can be pinched along either table axis. Choose
            # the jaw sweep with most measured space beside nearby objects.
            obstacles=self.placement_obstacles(env,name,kind)
            best_margin=-math.inf
            for yaw in (math.pi/2,0.,math.pi,3*math.pi/2):
                candidate=_tool_down_matrix(yaw+object_yaw)
                width=self.pinch_width(name,kind,world_lo,world_hi,candidate)
                spans=np.full(2,min(.039,width/2+.006))
                margin=math.inf
                for a,b in env.gripper_bounds(target_spans=spans,initial_spans=np.zeros(2),pose_rotation=candidate):
                    lo=a+np.r_[center[:2],grasp_z]-[0,0,TABLE_TOP_Z]
                    hi=b+np.r_[center[:2],grasp_z]-[0,0,TABLE_TOP_Z]
                    for obstacle in obstacles:
                        p,q=np.asarray(obstacle['bounds'])
                        margin=min(margin,float(np.max(np.maximum(p-hi,lo-q))))
                if margin>best_margin+1e-6:
                    best_margin=margin;rot=candidate
        return world_lo,world_hi,center,float(grasp_z),rot

    def _pick_place_attempt(self, env, name, target, kind, *, validate_destination=True):
        for attempt in range(3):
            ob = next(o for o in env.state()["objects"] if o["id"] == name)
            world_lo,world_hi,center,grasp_z,rot=self.grasp_spec(env,name,ob,kind)
            env.event("grasp_plan", name, attempt=attempt, center=center.tolist(),
                      grasp_z=float(grasp_z), rotation=rot.tolist())
            env._desired_rotation = rot
            safe = max(TABLE_TOP_Z + 0.17, grasp_z + 0.10)
            # Approach above the whole object before changing aperture. This
            # also lets departure blend into the next pickup after release.
            pad_bottom=min(a[2] for a,b in env.state()["gripper_contact_bounds"])
            pregrasp=max(grasp_z+.020,world_hi[2]+TABLE_TOP_Z-pad_bottom+.025)
            closing_axis=rot[:,0]
            width=self.pinch_width(name,kind,world_lo,world_hi,rot)
            span=min(.04,max(max(abs(np.asarray(env.state()['gripper_target_qpos']))),width/2+.008))
            # A short object can sit beside a taller one. Reach an aperture-
            # changing pose above every neighbor intersecting the hand sweep.
            for a,b in env.gripper_bounds(target_spans=np.full(2,span),pose_rotation=rot):
                lo=a[:2]+center[:2];hi=b[:2]+center[:2]
                for obstacle in self.placement_obstacles(env,name,kind):
                    p,q=np.asarray(obstacle['bounds'])
                    if np.all(np.minimum(hi,q[:2]+.001)-np.maximum(lo,p[:2]-.001)>0):
                        pregrasp=max(pregrasp,TABLE_TOP_Z+q[2]-a[2]+.008)
            self.transfer(env,[*center[:2],pregrasp],name,kind,
                          rotation=rot,gripper=0.0,safe=safe,
                          rotation_options=(_rotvec_to_matrix(np.array([0.,0.,math.pi]))@rot,))
            if getattr(env.env,'organize_motion_solver',False):
                rot=np.asarray(env.state()['setpoint_rotation'])
                env._desired_rotation=rot
            if not self.aperture_event(env, name, kind, [*center[:2],pregrasp], rot, span):
                raise OracleIncompletableError(f'{name} did not reach aperture clearance')
            closing_axis = rot[:,0]
            width = self.pinch_width(name,kind,world_lo,world_hi,rot)
            opening = min(.039, width/2+.006)
            for _ in range(24):
                state=env.state()
                spans=abs(np.asarray(state["gripper_target_qpos"]))
                step=state["gripper_target_step_m"]
                if min(spans)<opening-1e-7:
                    env.hold(1,gripper=-1.0)
                elif min(spans)-step>=opening:
                    env.hold(1,gripper=1.0)
                else:break
            # Wait only for the requested aperture, not a fixed settle delay.
            for _ in range(12):
                aperture=abs(np.asarray(env.state()['gripper_qpos']))
                requested=abs(np.asarray(env.state()['gripper_target_qpos']))
                if np.max(abs(aperture-requested)) <= .001:
                    break
                env.hold(1,gripper=0.0)
            else:
                raise OracleIncompletableError(f'{name} pickup aperture did not converge')
            if min(abs(np.array(env.state()["gripper_qpos"]))) < width/2+.002:
                env.hold(1,gripper=-1.0)
                env.hold(1,gripper=0.0)
            grasp_target=np.r_[center[:2],grasp_z]
            pad_low=min(a[2] for a,b in env.gripper_bounds(pads_only=True,pose_rotation=rot))
            alternatives=[grasp_target+[0,0,dz] for dz in (.003,.006)
                          if grasp_z+dz+pad_low<=TABLE_TOP_Z+world_hi[2]-.003]
            self._move_to_grasp(env,name,kind,grasp_target,rot,width,alternatives)
            if getattr(env.env,'organize_motion_solver',False):
                grasp_target=np.asarray(env.state()['setpoint_pos'])
                grasp_z=float(grasp_target[2])
            if not env.pose_event(grasp_target, rot):
                raise OracleIncompletableError(f'{name} did not reach the grasp pose')
            pinch_acquired=False
            bounded_pinch=kind=='copy_placement' and name=='eraser'
            if bounded_pinch:
                # Advance one native increment only when the previous jaw
                # motion has completed; stop at stable bilateral contact.
                native_step=env.state()['gripper_target_step_m']
                floor=native_step
                pinch_acquired=False
                bilateral_ticks=0
                previous=np.asarray(env.state()['gripper_qpos'])
                for _ in range(64):
                    state=env.state()
                    current=np.asarray(state['gripper_qpos'])
                    steady=np.max(abs(current-previous))<.00025
                    bilateral=name in state['grasped_objects']
                    bilateral_ticks=bilateral_ticks+1 if bilateral and steady else 0
                    if bilateral_ticks>=2:
                        pinch_acquired=True
                        break
                    command=0.0
                    if not bilateral and steady:
                        if min(abs(np.asarray(state['gripper_target_qpos'])))-native_step<floor-1e-7:break
                        command=1.0
                    previous=current
                    env.hold(1,gripper=command)
            else:
                # Stop closing at physical bilateral contact. Continuing to
                # integrate the jaw command stores preload that kicks on open.
                bilateral_ticks=0
                previous=np.asarray(env.state()['gripper_qpos'])
                for _ in range(32):
                    state=env.state()
                    bilateral=name in state['grasped_objects']
                    current=np.asarray(state['gripper_qpos'])
                    steady=np.max(abs(current-previous)) < .00025
                    bilateral_ticks=bilateral_ticks+1 if bilateral and steady else 0
                    if bilateral_ticks>=2:
                        pinch_acquired=True
                        break
                    previous=current
                    env.hold(1,gripper=0.0 if bilateral else 1.0)
            if name not in env.state()['grasped_objects'] or not pinch_acquired:
                # Reject an empty or one-sided pinch while still at support
                # height. Opening it after a high lift causes a needless drop.
                env.event("grasp_contact_rejected",name,attempt=attempt)
                if not self.wait_for_clear_gripper(env):
                    state=env.state()
                    if set(state['robot_contact_objects'])-{name}:
                        raise _ReleaseFailure(f'{name} rejected pinch contacts another object')
                    if name not in state['supported_objects']:
                        raise _ReleaseFailure(f'{name} remained unsupported after rejected pinch')
                    subject=next(o for o in state['objects'] if o['id']==name)
                    lo,hi=object_bounds(subject,kind)
                    self.withdraw(env,name,kind,np.r_[(lo[:2]+hi[:2])/2,lo[2]+.0005],safe,gripper=-1.0)
                    if not self.wait_for_clear_gripper(env):
                        raise _ReleaseFailure(f'{name} remained in contact after rejected-pinch withdrawal')
                self.transfer(env,[*center[:2],safe],name,kind,rotation=np.asarray(env.state()['ee_rotation']),
                              gripper=-1.0,safe=safe)
                continue
            before = object_bounds(
                next(o for o in env.state()["objects"] if o["id"] == name), kind
            )[0]
            # The measured grasp transform is a planning estimate, not an
            # attachment. Re-measure the foot after the clearance transport.
            held=next(o for o in env.state()["objects"] if o["id"]==name)
            hand_rotation=np.asarray(env.state()["ee_rotation"])
            relative=hand_rotation.T@(np.asarray(held["pos"])+[0,0,TABLE_TOP_Z]-env._eef_pos())
            # Straighten the measured held object while approaching its pose.
            # A tilted parked object must not be transported upright by hand
            # yaw alone, then pushed into the book during descent.
            object_rotation=np.asarray(held['rotation'])
            object_target_rotation=_target_object_rotation(name,kind,object_rotation)
            rot=object_target_rotation@object_rotation.T@hand_rotation
            env._desired_rotation=rot
            offset=rot@relative
            body_position=_placement_body_position(name,kind,target,object_target_rotation,
                clearance=.0008 if getattr(env.env,'organize_motion_solver',False) else .080)
            goal=body_position+[0,0,TABLE_TOP_Z]-offset
            carry_start=len(env.trajectory.actions)
            self.transfer(env,goal,name,kind,
                          rotation=rot,gripper=0.0,safe=safe,carrying=True,support_target=target)
            after = object_bounds(
                next(o for o in env.state()["objects"] if o["id"] == name), kind
            )[0]
            env.event("lift", name, attempt=attempt,
                      lifted_m=float(max(object_bounds(next(o for o in s['objects'] if o['id']==name),kind)[0][2]
                                         for s in env.trajectory.tool_extra['simulator_states'][carry_start:])-before[2]),
                      bilateral=name in env.state()["grasped_objects"])
            if (name in env.state()["grasped_objects"] and
                    (getattr(env.env,'organize_motion_solver',False) or after[2] > target[2]+.005)):
                break
            # This is now a destination-side transport, not a source-local
            # test lift. Never return a contacting payload along an unchecked
            # low diagonal to its old pickup point.
            raise _ReleaseFailure(f'{name} did not retain a raised bilateral grasp')
        else:
            raise OracleIncompletableError(f"physical grasp failed for {name}")
        # Transport already settles under the measured slip guard. Enter the
        # measured-foot contact controller directly; it remeasures the free
        # body's pose every step rather than assuming a rigid attachment.
        env.event("carry_grip_retained",name,target_qpos=env.state()["gripper_target_qpos"])
        env.event("transport", name, bilateral=name in env.state()["grasped_objects"])
        if name not in env.state()["grasped_objects"]:
            raise OracleIncompletableError(f"lost {name} during transport")
        self.place_approach(env, name, target, kind,validate_destination=validate_destination)
        self.release(env, name, target, kind, safe)

    def transfer(self,env,target,name,kind,*,rotation,gripper,safe,carrying=False,support_target=None,rotation_options=()):
        if getattr(env.env, 'organize_motion_solver', False):
            # Give the contact line a vertical entry above the destination.
            # Without this pass-through pose, "line" follows the long source
            # diagonal and approaches a low receptacle almost horizontally.
            via=[np.asarray(target)+[0,0,.08]] if carrying else []
            env.event('transfer_plan',name,via=[p.tolist() for p in via],carrying=carrying,solver='mink_toppra')
            # Clamp and cup pickup turns can outrun the wrist near pickup.
            # Retime its coupled joint path before execution; retain the
            # public windup and verified-posture guards unchanged.
            env.move(target,rotation=rotation,gripper=gripper,
                     require_grasp=name if carrying else None,
                     approach='line' if carrying else None,
                     contact_object=name if carrying else None,support_target=support_target,via=via,
                     rotation_options=rotation_options,
                     rotation_speed_limit=1.2 if kind=='copy_placement' and name in ('clamp','cup') and not carrying and gripper==0.0 else None)
            return
        from .motion import pose_path
        target=np.asarray(target,dtype=float)
        state=env.state()
        actual_start=np.asarray(state['ee_pos'])
        start=np.asarray(state['setpoint_pos'])
        reference_rotation=np.asarray(state['setpoint_rotation'])
        import itertools
        current_rotation=np.asarray(state["ee_rotation"])
        final_spans=(np.zeros(2) if gripper is not None and gripper>.5 else
                     np.full(2,.04) if gripper is not None and gripper<-.5 else
                     abs(np.asarray(state['gripper_target_qpos'])))
        envelopes=env.gripper_bounds(target_spans=final_spans)
        hand_count=len(envelopes)
        payload_reserve=.020 if kind=='copy_placement' and name=='clamp' else .015
        if carrying:
            ob=next(o for o in state["objects"] if o["id"]==name)
            payload_rotation=np.asarray(ob['rotation'])
            payload_offset=np.asarray(ob['pos'])+[0,0,TABLE_TOP_Z]-actual_start
            a,b=object_bounds(ob,kind)
            envelopes.append((a+[0,0,TABLE_TOP_Z]-actual_start-payload_reserve,b+[0,0,TABLE_TOP_Z]-actual_start+payload_reserve))
        corners=[np.array(list(itertools.product(*zip(a,b)))) for a,b in envelopes]
        obstacles=self.placement_obstacles(env,name,kind)
        if not carrying and name:
            subject=next(o for o in state["objects"] if o["id"]==name)
            obstacles.append(dict(id=name,bounds=object_bounds(subject,kind)))
        corner_array=np.asarray(corners)
        corner_radii=np.linalg.norm(corner_array,axis=2).max(axis=1)
        reference_corners=corner_array@(reference_rotation@current_rotation.T).T
        hand_floor=min(.0002,float(corner_array[:hand_count,:,2].min()+actual_start[2]-TABLE_TOP_Z),
                       float(reference_corners[:hand_count,:,2].min()+start[2]-TABLE_TOP_Z))
        obstacle_lo=np.asarray([o['bounds'][0] for o in obstacles])
        obstacle_hi=np.asarray([o['bounds'][1] for o in obstacles])
        def overlap_depths(positions,rotations,*,padded=True):
            points=np.einsum('nij,ekj->neki',rotations@current_rotation.T,corner_array)
            lo=points.min(2)+positions[:,None,:]-[0,0,TABLE_TOP_Z]
            hi=points.max(2)+positions[:,None,:]-[0,0,TABLE_TOP_Z]
            if carrying:
                relative_rotation=rotations@current_rotation.T
                payload_positions=positions+relative_rotation@payload_offset-[0,0,TABLE_TOP_Z]
                payload_lo,payload_hi=object_pose_bounds(name,kind,payload_positions,
                    relative_rotation@payload_rotation)
                lo[:,-1,:]=payload_lo-payload_reserve
                hi[:,-1,:]=payload_hi+payload_reserve
            # The OSC follows the timed target with finite tracking error,
            # especially while raising a payload. Reserve vertical clearance
            # for that lag instead of planning a grazing straight line.
            # Taper the tracking reserve near the deliberately close endpoint,
            # where minimum-jerk timing has already braked the hand.
            reserve=np.minimum(1.,np.linalg.norm(positions-target,axis=1)/.06)
            if len(positions)>1:
                # Enclose the whole straight reference segment and the curved
                # quaternion corner arcs between successive samples.
                relative=rotations[1:]@rotations[:-1].transpose(0,2,1)
                angles=np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1))
                sag=(1-np.cos(angles/2))[:,None,None]*corner_radii[None,:,None]
                lo=np.minimum(lo[:-1],lo[1:])-sag
                hi=np.maximum(hi[:-1],hi[1:])+sag
                reserve=np.maximum(reserve[:-1],reserve[1:])
            if np.any(lo[:,:hand_count,2]<hand_floor-1e-6):return None
            margin=np.stack([.001+.003*reserve,.001+.003*reserve,.001+.019*reserve],axis=1)
            obstacle_margin=np.broadcast_to(margin[:,None,None,:],(len(margin),1,len(obstacles),3)).copy()
            # Large wrist rotations can move the realized hand away from the
            # straight reference. Keep additional clearance from the robot's
            # fixed support during transit, tapering only after braking.
            fixed=np.array([o['id'].startswith('fixed_mount') for o in obstacles])
            obstacle_margin[:,:,fixed,:]+=reserve[:,None,None,None]*np.array([.060,.060,.040])
            if not padded:obstacle_margin[:]=0
            return np.min(np.minimum(hi[:,:,None,:],obstacle_hi[None,None,:,:]+obstacle_margin)
                -np.maximum(lo[:,:,None,:],obstacle_lo[None,None,:,:]-obstacle_margin),axis=-1)
        initial_depths=np.maximum(overlap_depths(actual_start[None,:],current_rotation[None,:,:])[0],
            overlap_depths(start[None,:],reference_rotation[None,:,:])[0])
        initial_raw=np.maximum(overlap_depths(actual_start[None,:],current_rotation[None,:,:],padded=False)[0],
            overlap_depths(start[None,:],reference_rotation[None,:,:],padded=False)[0])
        escape=np.zeros(2)
        for i,j in np.argwhere(initial_depths>0):
            lo=reference_corners[i].min(0)+start-[0,0,TABLE_TOP_Z]
            hi=reference_corners[i].max(0)+start-[0,0,TABLE_TOP_Z]
            overlap=np.minimum(hi,obstacle_hi[j])-np.maximum(lo,obstacle_lo[j])
            axis=int(np.argmin(overlap))
            if axis<2:
                direction=np.sign((lo[axis]+hi[axis])-(obstacle_lo[j,axis]+obstacle_hi[j,axis]))
                escape[axis]+=.025*direction
        if np.linalg.norm(escape)>.04:escape*=.04/np.linalg.norm(escape)
        def clear(positions,rotations):
            # A conservative hand box can already overlap a neighbor although
            # the actual mesh is clear. Permit only escape from that initial
            # overlap, never re-entry. Physical monitoring still covers it.
            depths=overlap_depths(positions,rotations)
            if depths is None:return False
            raw=overlap_depths(positions,rotations,padded=False)
            # Initial overlap in a tracking reserve must never license entry
            # into the uninflated obstacle. Existing conservative AABB overlap
            # may only escape, with no meaningful increase in actual overlap.
            if np.any(raw>np.maximum(initial_raw,0)[None,:,:]+.0002):return False
            hit=depths>0
            invalid=hit & ((initial_depths<=0)[None,:,:] | (depths>initial_depths[None,:,:]+.002))
            reentry=np.maximum.accumulate(~hit,axis=0)&hit
            return not (invalid.any() or reentry.any() or hit[-1].any())
        direct=np.linspace(start,target,65)
        via=[]
        from scipy.spatial.transform import Rotation,Slerp
        direct_rotations=Slerp([0,1],Rotation.from_matrix([reference_rotation,rotation]))(np.linspace(0,1,65)).as_matrix()
        supported_lift=carrying and name in state['supported_objects']
        if supported_lift or not clear(direct,direct_rotations):
            delta=target-start
            # Offsets start XY movement during ascent and preserve movement
            # through both clearance poses. These are obstacle-clearance poses,
            # not sequential axes or separate timing segments.
            heights=([max(start[2]+.060,target[2]+.020)] if supported_lift else [])+[safe,safe+.04,safe+.08]
            biases=(.025,.005,.001) if supported_lift else (.10,.025,.005,.001)
            for height,bias,escape_offset in ((height,bias,offset)
                                for height in heights for bias in biases
                                for offset in (np.zeros(2),escape)):
                via=[np.r_[start[:2]+bias*delta[:2]+escape_offset,height],
                     np.r_[target[:2]-bias*delta[:2],height]]
                if np.linalg.norm(delta[:2])<1e-6:
                    via=via[:1]
                positions,orientations=pose_path(start,target,reference_rotation,rotation,
                                      speed=.21,via=via)
                # Check all obstacles through arrival, including the full
                # interpolated hand/payload rotation sweep.
                if clear(positions,orientations):break
            else:
                env.event("transit_blocked",name,carrying=carrying,start=start.tolist(),target=target.tolist(),
                          envelopes=[[a.tolist(),b.tolist()] for a,b in envelopes],
                          obstacles=[dict(id=o["id"],bounds=[np.asarray(v).tolist() for v in o["bounds"]]) for o in obstacles])
                raise OracleIncompletableError(f"no clear transit path for {name}")
        env.event("transfer_plan",name,via=[v.tolist() for v in via],carrying=carrying,support_clearance=supported_lift)
        env.move(target,rotation=rotation,gripper=gripper,speed=.18 if carrying and name=='clamp' else .21,settle=0,
                 require_grasp=name if carrying else None,via=via)

    def place_approach(self, env, name, target, kind, *, validate_destination=True):
        env.event("descent_start",name)
        foot_gap=.0003
        from .evaluator import geometry_success
        def destination_ready(state):
            ob=next(o for o in state["objects"] if o["id"]==name)
            lo,hi=object_bounds(ob,kind)
            if not validate_destination:
                a,b=packing_bounds(name,kind)
                center=np.asarray(target)[:2]+(a[:2]+b[:2])/2
                return (abs(lo[2]-(target[2]-.0005))<=.002 and
                        np.linalg.norm((lo[:2]+hi[:2])/2-center)<.004)
            return (lo[2]<=target[2]-.0005+.002 and geometry_success(
                dict(state,objects=[ob]),env.scene,
                dict(mission_type=kind,assignment={name:env.mission["assignment"][name]})))
        # Re-measure the friction grasp after transport. Off-centre tools can
        # sag in the fingers; the lift-time transform is not an attachment.
        grip_relaxed=False
        for approach in range(100):
            state=env.state()
            ob = next(o for o in state["objects"] if o["id"] == name)
            history=env.trajectory.tool_extra["simulator_states"]
            velocity=(np.asarray(history[-1]["ee_pos"])-np.asarray(history[-2]["ee_pos"]))/.05
            quiet=abs(velocity[2])<.0015
            bottom, _ = object_bounds(ob, kind)
            initial_lo, initial_hi = packing_bounds(name, kind)
            desired_center = (
                np.asarray(target)[:2] + (initial_lo[:2] + initial_hi[:2]) / 2
            )
            current_lo, current_hi = object_bounds(ob, kind)
            if (approach and quiet and name in state["supported_objects"] and
                    bottom[2]<=target[2]-.0005+.0012 and destination_ready(state)):
                break
            if approach and name not in state["grasped_objects"]:
                if bottom[2]-(target[2]-.0005)>.002:
                    raise _ReleaseFailure(f'lost {name} above the supported release region')
                env.event("descent_grasp_lost",name,bottom_gap_m=float(bottom[2]-(target[2]-.0005)))
                pose=env._eef_pos()
                spans=self.release_aperture(env,name,kind,pose[2])
                self.open_fingers(env,spans,kind,name=name)
                self.withdraw(env,name,kind,target,TABLE_TOP_Z+.20,gripper=0.0)
                if not destination_ready(env.state()):
                    # A one-sided residual touch can remain after a lost grip.
                    # Clear it using the same bounded withdrawal as a normal
                    # release before deciding whether a fresh pickup is safe.
                    safe=TABLE_TOP_Z+.20
                    self.withdraw(env,name,kind,target,safe,gripper=0.0)
                    state=env.state()
                    ob=next(o for o in state["objects"] if o["id"]==name)
                    if (name not in state["robot_contact_objects"]
                            and name in state["supported_objects"]
                            and ob["linear_speed"]<=.005 and ob["angular_speed"]<=.05):
                        # The object has already landed and detached. An ordinary
                        # fresh pickup is safe; an attached/airborne object is not.
                        raise OracleIncompletableError(f"{name} landed outside destination")
                    raise _ReleaseFailure(f"lost {name} before supported placement")
                break
            correction = np.r_[
                desired_center - (current_lo[:2] + current_hi[:2]) / 2,
                target[2] - 0.0005 + foot_gap - bottom[2],
            ]
            goal = env._eef_pos() + correction
            # Enter the measured-foot contact phase above support. The
            # velocity brake below slows the realized hand before release.
            gap = bottom[2] - (target[2]-.0005)
            if name=="glue_stick" and gap<.012 and not grip_relaxed:
                state=env.state()
                wanted=max(0,min(abs(np.asarray(state["gripper_qpos"]))) -.0007)
                for _ in range(12):
                    state=env.state()
                    if max(abs(np.asarray(state["gripper_target_qpos"])))+state["gripper_target_step_m"]>wanted:break
                    env.hold(1,gripper=-1.0)
                env.event("placement_grip_relax",name,bottom_gap_m=float(gap))
                grip_relaxed=True
                continue
            horizontal_error=np.linalg.norm(correction[:2])
            if (approach and quiet and horizontal_error<.001 and (gap <= foot_gap+.00025
                    or (name in env.state()["supported_objects"] and gap<=.0012))):
                break
            if gap > .016 and not getattr(env.env,'organize_motion_solver',False):
                env.move(goal+[0,0,.008],gripper=0.0,speed=.12,settle=0,require_grasp=name)
                continue
            # The old incremental descent fed achieved-pose sag back into the
            # reference every other step. Use measured velocity as well as foot
            # error; brake BEFORE support instead of resetting below a moving
            # hand. The public controller/force limit is unchanged.
            history=env.trajectory.tool_extra["simulator_states"]
            velocity=(np.asarray(history[-1]["ee_pos"])-np.asarray(history[-2]["ee_pos"]))/.05
            distance=max(0.,gap-foot_gap)
            native=getattr(env.env,'organize_motion_solver',False)
            desired_velocity=-min(.04 if native else .025, distance*(6. if native else 5.))
            dz=desired_velocity*.05 if native else np.clip((desired_velocity-velocity[2])*.10, -.0015, .003)
            reference=np.asarray(state["setpoint_pos"]).copy()
            reference[:2]+=np.clip(correction[:2]*.25,-.0005,.0005)
            reference[2]+=dz
            if native:
                reference[2]=max(reference[2],env._eef_pos()[2]-distance)
            env.step({"osc":env.reference_action(reference,gripper=0.0)})
            history=env.trajectory.tool_extra["simulator_states"]
            velocity=(np.asarray(history[-1]["ee_pos"])-np.asarray(history[-2]["ee_pos"]))/ .05
            quiet=abs(velocity[2])<.0015
            ob = next(o for o in env.state()["objects"] if o["id"] == name)
            if (
                np.linalg.norm(
                    (object_bounds(ob, kind)[0][:2] + object_bounds(ob, kind)[1][:2])
                    / 2
                    - desired_center
                )
                < 0.001
                and quiet and abs(object_bounds(ob,kind)[0][2]-(target[2]-.0005+foot_gap))<.00015
            ):
                break
        ob=next(o for o in env.state()["objects"] if o["id"]==name)
        lo,hi=object_bounds(ob,kind)
        gap=float(lo[2]-(target[2]-.0005))
        error=float(np.linalg.norm((lo[:2]+hi[:2])/2-desired_center))
        release_limit=.002
        history=env.trajectory.tool_extra['simulator_states']
        vertical_speed=abs((history[-1]['ee_pos'][2]-history[-2]['ee_pos'][2])/.05)
        if (gap>release_limit or gap<-.0008 or vertical_speed>.004
                or (error>.002 and not destination_ready(env.state()))):
            env.event("descent_blocked",name,bottom_gap_m=gap,center_error_m=error)
            raise _ReleaseFailure(f"{name} approach did not reach support: gap={gap:.6f}, xy={error:.6f}, vz={vertical_speed:.6f}")
        env.event("descent_complete",name,bottom_gap_m=gap,center_error_m=error)

    def release(self, env, name, target, kind, safe):
        state=env.state()
        ob=next(o for o in state['objects'] if o['id']==name)
        gap=object_bounds(ob,kind)[0][2]-(target[2]-.0005)
        if not -.0008<=gap<=.002:
            raise _ReleaseFailure(f'{name} left support before opening: gap={gap:.6f}')
        spans=self.release_aperture(env,name,kind,safe)
        env.event('release_height',name,bottom_gap_m=float(gap))
        env.event('release_start',name)
        self.open_fingers(env,spans,kind,name=name)
        self.withdraw(env,name,kind,target,safe,gripper=0.0)
        for _ in range(20):
            state=env.state()
            if np.max(abs(np.asarray(state['gripper_qpos'])-
                          np.asarray(state['gripper_target_qpos'])))<.001:
                break
            env.hold(1,gripper=0.0)
        else:
            raise _ReleaseFailure(f'{name} aperture did not complete after guarded withdrawal')
        env.env._organize_last_release=name
        env.event('release_complete',name)

    def open_fingers(self,env,release_spans,kind,*,name=None):
        # Native increments until the requested aperture is physically open.
        for tick in range(32):
            state=env.state()
            if (tick and name is not None and name not in state['robot_contact_objects']
                    and name in state['supported_objects']):
                # A supported object can detach before the full aperture.
                # The checked native opening increment remains active in the
                # guarded departure, including any residual one-pad touch.
                return
            if np.all(abs(np.asarray(state['gripper_qpos'])) >= release_spans-.001):
                return
            command=-1.0 if np.any(abs(np.asarray(state['gripper_target_qpos'])) < release_spans-1e-7) else 0.0
            env.hold(1,gripper=command)
        raise _ReleaseFailure('release aperture did not open')

    def aperture_event(self,env,name,kind,target,rotation,span):
        """Prove measured swept-hand clearance before changing aperture."""
        obstacles=self.placement_obstacles(env,name,kind)
        subject=next(o for o in env.state()['objects'] if o['id']==name)
        obstacles.append(dict(id=name,bounds=object_bounds(subject,kind)))
        for _ in range(20):
            position=env._eef_pos()
            clear=True
            for a,b in env.gripper_bounds(target_spans=np.full(2,span)):
                lo=a+position-[0,0,TABLE_TOP_Z]
                hi=b+position-[0,0,TABLE_TOP_Z]
                if lo[2]<.0002:
                    clear=False
                for obstacle in obstacles:
                    p,q=np.asarray(obstacle['bounds'])
                    if np.all(np.minimum(hi,q+.001)-np.maximum(lo,p-.001)>0):
                        clear=False
            if clear:return True
            env.step({'osc':env.reference_action(target,rotation,0.0)})
        return False

    def withdraw(self,env,name,kind,target,safe,*,gripper):
        initial=object_bounds(next(o for o in env.state()['objects'] if o['id']==name),kind)[0][2]
        release_pose=np.asarray(env.state()['setpoint_pos']).copy()
        start=env._eef_pos()
        for tick in range(40):
            state=env.state()
            if not state['robot_object_contact'] and name in state['supported_objects']:
                return
            bottom=object_bounds(next(o for o in state['objects'] if o['id']==name),kind)[0][2]
            if bottom>initial+.003:
                raise _ReleaseFailure(f'withdrawal lifted {name}')
            p=env._eef_pos()
            if tick>=12 and p[2]-start[2]<.001:
                raise _ReleaseFailure(f'{name} release retreat stalled')
            reference=release_pose.copy()
            reference[2]=min(max(release_pose[2],start[2])+.001*(tick+1),p[2]+.004)
            env.step({'osc':env.reference_action(reference,gripper=gripper)})
        raise _ReleaseFailure(f'{name} remained attached or unsupported after release')

    def release_aperture(self,env,name,kind,safe,*,minimum_extra=.0015,require_clear=False):
        # Plan once at the realized pose, after all feedback corrections.
        goal=env._eef_pos()
        neighbors=self.placement_obstacles(env,name,kind)
        minimum=env.release_target_spans(minimum_extra)
        step=env.state()["gripper_target_step_m"]
        # Opening across the whole U frame hooks its opposite bar. Release
        # the isolated screw rod locally before withdrawing the empty hand.
        ceiling=(min(.04,max(abs(np.array(env.state()['gripper_qpos'])))+.006) if name=='clamp' else
                 .04 if kind=='copy_placement' else
                 min(.04,max(abs(np.array(env.state()["gripper_qpos"])))+.004))
        ticks_range = (range(1,int(math.floor(ceiling/step))+1) if name=="clamp" else
                       range(int(math.floor(ceiling/step)),0,-1))
        for ticks in ticks_range:
            candidate=np.full(2,min(.04,ticks*step))
            if np.any(candidate<minimum-1e-7):continue
            clear=True
            for a,b in env.gripper_bounds(target_spans=candidate):
                gl=a+goal-[0,0,TABLE_TOP_Z]
                gh=b+np.r_[goal[:2],safe]-[0,0,TABLE_TOP_Z]
                if any(np.all(np.minimum(gh,np.array(o["bounds"][1])+.001)
                    -np.maximum(gl,np.array(o["bounds"][0])-.001)>0) for o in neighbors):
                    clear=False;break
            if clear:
                env.event("release_plan",name,target_spans=candidate.tolist())
                return candidate
        # Analytic envelopes can overlap at a valid contact-rich exit. They
        # guide the opening, never replace actual simulator admission.
        if require_clear:
            raise _ReleaseFailure(f"no clear wider aperture for {name} release retry")
        candidate=minimum
        env.event("release_plan_contact",name,target_spans=candidate.tolist())
        return candidate

    def wait_for_clear_gripper(self,env):
        for _ in range(40):
            state=env.state()
            if not state['robot_object_contact'] and state['gripper_released']:return True
            env.hold(1,gripper=-1.0)
        return False

    def placement_obstacles(self,env,name,kind):
        state=env.state()
        obstacles=[dict(id=o["id"],bounds=object_bounds(o,kind)) for o in state["objects"] if o["id"]!=name]
        obstacles.extend(state.get("fixed_collision_bounds",[]))
        if kind=="copy_placement":
            obstacles.extend(state["receptacle_collision_bounds"])
        if kind=="desk_zones":
            origin=np.array(env.scene.table["fixture_origin"])
            obstacles.append(dict(id="_book",bounds=[np.r_[origin+[-.064,-.059],.003],
                                                       np.r_[origin+[.064,.035],.0145]]))
        return obstacles


def oracle_rollout(env, task):
    return OrganizeOracle().run(env, task)


class _Motion:
    """Privileged oracle motion through the runner's budgeted public step API."""

    def __init__(self, env, scene, mission):
        self.env = env
        self.scene = scene
        self.mission = mission
        self._desired_rotation = _tool_down_matrix(math.pi / 2)

    @property
    def trajectory(self):
        return self.env.trajectory

    def state(self):
        return self.env.state()

    def event(self, phase, name, **fields):
        state = self.state()
        self.trajectory.tool_extra.setdefault("oracle_events", []).append(dict(
            phase=phase, object=name, step=len(self.trajectory.actions),
            max_penetration_m=state["max_penetration_m"],
            object_state=next((o for o in state["objects"] if o["id"] == name), None),
            ee_pos=state["ee_pos"], gripper_qpos=state["gripper_qpos"], **fields))

    def _eef_pos(self):
        return np.array(self.state()["ee_pos"])

    def gripper_bounds(self, opening_extra=None, target_spans=None, pads_only=False,
                       *,pose_rotation=None,initial_spans=None):
        """World offsets enclosing each finger's current-to-release sweep."""
        import itertools
        state=self.state()
        ee_rotation=np.array(state["ee_rotation"] if pose_rotation is None else pose_rotation)
        rotation=ee_rotation @ np.array(state["gripper_bounds_rotation"]).T
        axis=ee_rotation[:,0]
        spans=(abs(np.array(state["gripper_qpos"])) if initial_spans is None
               else np.asarray(initial_spans))
        final_spans=(np.asarray(target_spans) if target_spans is not None else
                     np.full(2,.04) if opening_extra is None else self.release_target_spans(opening_extra))
        result=[]
        for (lo,hi),finger,is_pad in zip(state["gripper_contact_bounds"],state["gripper_bounds_fingers"],state["gripper_bounds_is_pad"]):
            if pads_only and not is_pad:continue
            points=np.array(list(itertools.product(*zip(lo,hi)))) @ rotation.T
            if finger>=0:
                side=-1 if finger==0 else 1
                initial=state["gripper_bounds_spans"][finger]
                points=np.concatenate([points+axis*side*(span-initial)
                                       for span in (spans[finger],final_spans[finger])])
            result.append((points.min(0),points.max(0)))
        if pads_only and not result:
            raise OracleIncompletableError("gripper has no measured pad envelopes")
        return result

    def release_target_spans(self, extra):
        state=self.state()
        target=abs(np.array(state["gripper_target_qpos"]))
        wanted=min(.0395,max(abs(np.array(state["gripper_qpos"])))+extra)
        step=state["gripper_target_step_m"]
        pulses=max(0,int(math.ceil((wanted-min(target)-1e-9)/step)))
        return np.minimum(.04,target+pulses*step)

    def step(self, a):
        result=self.env.step(a)
        if self.env.state()["max_penetration_m"]>.001:
            raise _ContactLimit("oracle exceeded the 1 mm contact-depth limit")
        return result

    def _current_gripper_target(self) -> float:
        model = getattr(self.env, "_gripper_model", None)
        if model is not None:
            return float(np.asarray(model.current_action, dtype=float)[-1])
        return float(self.state()["gripper_command"])

    def _desired_gripper(self, gripper: float | None, *, multi_step: bool = False) -> float:
        """Convert internal oracle pulse intent (-1 open, 0 hold, +1 close)
        into the desired tool target in [-1, 1]."""
        current = self._current_gripper_target()
        if gripper is None:
            return current
        g = float(gripper)
        if g == 0.0:
            return current
        if multi_step:
            return 1.0 if g > 0.0 else -1.0
        model = getattr(self.env, "_gripper_model", None)
        step = float(model.speed) if model is not None else 0.2
        return float(np.clip(current + (step if g > 0.0 else -step), -1.0, 1.0))

    def reference_action(self, pos, rotation=None, gripper=None):
        s = self.state()
        return np.r_[
            np.asarray(pos) - s["setpoint_pos"],
            _rotation_error_vector(
                self._desired_rotation if rotation is None else rotation,
                np.array(s["setpoint_rotation"]),
            ),
            self._desired_gripper(gripper),
        ]

    def move(self, target, *, rotation=None, gripper=None, speed=0.21, settle=0,
             require_grasp=None, via=(), approach=None, contact_object=None,support_target=None,rotation_options=(),position_options=(),rotation_speed_limit=None):
        target = np.asarray(target, float)
        s = self.state()
        if require_grasp is not None and require_grasp not in s["grasped_objects"]:
            raise _ReleaseFailure(f"lost {require_grasp} before guarded motion")
        missing_contact=0
        payload_reserve=.020 if self.mission['mission_type']=='copy_placement' and require_grasp=='clamp' else .015
        if require_grasp is not None:
            held=next(o for o in s['objects'] if o['id']==require_grasp)
            grasp_offset=np.asarray(s['ee_rotation']).T@(np.asarray(held['pos'])+[0,0,TABLE_TOP_Z]-s['ee_pos'])
            grasp_rotation=np.asarray(s['ee_rotation']).T@np.asarray(held['rotation'])
            a,b=local_bounds(require_grasp,self.mission['mission_type'])
            grasp_radius=float(np.linalg.norm(np.maximum(abs(a),abs(b))))
        def advance(action):
            nonlocal missing_contact
            result=self.step(action)
            if require_grasp is not None:
                state=self.state()
                held=next(o for o in state['objects'] if o['id']==require_grasp)
                expected=np.asarray(state['ee_pos'])+np.asarray(state['ee_rotation'])@grasp_offset
                slip=np.linalg.norm(np.asarray(held['pos'])+[0,0,TABLE_TOP_Z]-expected)
                angle=np.linalg.norm(_rotation_error_vector(np.asarray(held['rotation']),
                    np.asarray(state['ee_rotation'])@grasp_rotation))
                slip+=2*grasp_radius*math.sin(min(math.pi,float(angle))/2)
                if slip>payload_reserve:
                    raise _ReleaseFailure(f'{require_grasp} slipped outside the planned payload reserve')
                if require_grasp in state['grasped_objects']:
                    missing_contact=0
                else:
                    missing_contact+=1
                    # Contact manifolds can lose one pad for one 20 Hz sample.
                    # Permit a brief, still-contacting pinch only while the
                    # measured free body continues to follow the hand.
                    if missing_contact>2 or require_grasp not in state['finger_contact_objects']:
                        raise _ReleaseFailure(f"lost {require_grasp} during guarded motion")
            return result
        from .motion import motion_keys, pose_path
        start = np.array(s["setpoint_pos"])
        r1 = self._desired_rotation if rotation is None else np.asarray(rotation)
        keys = motion_keys(via, target, r1,
                           self._desired_gripper(gripper, multi_step=True),
                           approach=approach)
        if getattr(self.env,'organize_motion_solver',False):
            from dataclasses import replace
            from .shared_motion import execute, object_geoms, support_geoms, pickup_support_geoms
            if contact_object is not None:
                geoms=object_geoms(self.env,contact_object)
                if require_grasp is not None:
                    geoms=(*geoms,*support_geoms(self.env,contact_object,self.mission,target=support_target))
                else:
                    geoms=(*geoms,*pickup_support_geoms(self.env,contact_object))
                keys=[replace(k,exclude_geoms=tuple(geoms),contact=True) for k in keys]
            self.trajectory.tool_extra.setdefault('motion_keys', []).append([
                dict(position=np.asarray(k.position).tolist(),rotation=np.asarray(k.rotation).tolist(),
                     stop=k.stop,approach=k.approach,aux=k.aux,
                     exclude_geoms=list(k.exclude_geoms),contact=k.contact) for k in keys])
            return execute(self,keys,require_grasp=require_grasp,advance=advance,support_target=support_target,
                           rotation_options=rotation_options,position_options=position_options,
                           rotation_speed_limit=rotation_speed_limit)
        self.trajectory.tool_extra.setdefault('motion_keys', []).append([
            dict(position=np.asarray(k.position).tolist(), rotation=np.asarray(k.rotation).tolist(),
                 stop=k.stop, approach=k.approach, aux=k.aux,
                 exclude_geoms=list(k.exclude_geoms), contact=k.contact)
            for k in keys])
        positions, rotations = pose_path(start, target, s["setpoint_rotation"], r1,
                                         speed=speed, via=via)
        self.trajectory.tool_extra.setdefault("motion_segments", []).append(dict(
            start_step=len(self.trajectory.actions),end_step=len(self.trajectory.actions)+len(positions),
            start=start.tolist(),target=target.tolist(),via=[list(v) for v in via],
            achieved_start=s['ee_pos'],rotation_start=s["setpoint_rotation"],rotation_target=r1.tolist(),speed=speed))
        for position, orientation in zip(positions, rotations):
            advance({"osc": self.reference_action(position,orientation,gripper)})
        for _ in range(settle):
            advance({"osc": self.reference_action(target, r1, gripper)})

    def hold(self, n, gripper=None):
        for _ in range(n):
            self.step(
                {
                    "osc": np.r_[
                        np.zeros(6),
                        self._desired_gripper(gripper),
                    ]
                }
            )

    def pose_event(self, target, rotation, *, max_steps=20, position_tolerance=.004):
        """A bounded grasp-stop check on measured pose and speed."""
        for _ in range(max_steps):
            state=self.state()
            history=self.trajectory.tool_extra['simulator_states']
            speed=(np.linalg.norm(np.asarray(history[-1]['ee_pos'])-
                                  np.asarray(history[-2]['ee_pos']))/.05 if len(history)>1 else 0.)
            if (np.linalg.norm(np.asarray(state['ee_pos'])-target)<position_tolerance
                    and np.linalg.norm(_rotation_error_vector(rotation,np.asarray(state['ee_rotation'])))<.04
                    and speed<.03):
                return True
            correction=np.clip((np.asarray(target)-np.asarray(state['ee_pos']))*.4,-.001,.001)
            reference=np.asarray(state['setpoint_pos'])+correction
            self.step({'osc':self.reference_action(reference,rotation,0.0)})
        return False


def cycle_blocker(blockers):
    """Choose a cycle member, or a completed object blocking the pending graph."""
    current = min(blockers)
    path = []
    seen = {}
    while current not in seen:
        if current not in blockers:
            return current
        seen[current] = len(path)
        path.append(current)
        edges = blockers[current]
        if not edges:
            raise ValueError("a free destination needs no temporary placement")
        current = min(edges)
    return min(path[seen[current] :])

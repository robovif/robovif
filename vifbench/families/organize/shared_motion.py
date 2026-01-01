"""Adapter for the pending shared mink / TOPP-RA Panda motion runtime.

Imports are lazy: the family still supports physical diagnostics before that
runtime is merged. No solver code is copied into the family.
"""

from collections import Counter
import numpy as np


def initialize(env, *, observe=True):
    from vifbench.envs.planned_setpoint import PlannedSetpoint
    env._motion_plans = []
    env._motion_failed_plans = []
    env._motion_failed_executions = []
    env._motion_disturbance_serial = 0
    env._motion_hold_diagnostics = []
    env._motion_contact_planning_seconds = 0.
    env._motion_contact_ticks = Counter()
    env._motion_contact_seconds = Counter()
    env._motion_substep_samples = []
    env._motion_substep_consumed = True
    env._motion_substep_max_contact_depth_m = 0.
    env._motion_substep_native_max_contact_depth_m = 0.
    env._motion_substep_native_union_max_contact_depth_m = 0.
    env._motion_substep_geometric_max_contact_depth_m = 0.
    env._motion_depth_observations = 0
    env._motion_depth_observer = None
    from vifbench.motion.contact_observer import ContactDepthObserver
    if getattr(ContactDepthObserver,'supports_box_axis_certificates',False):
        env._motion_depth_observer=ContactDepthObserver(env.sim.model,certify_normals=True,certify_boxes=True)
    env._motion_substep_observed_steps = 0
    env._motion_substep_diagnostics = dict(physics_steps=0, contact_steps=0,
                                         maximum_all_contact_depth_m=0.)
    env._motion_setpoint = PlannedSetpoint(env)
    env._motion_episode_native_epoch = float(env.sim.data.time)
    if observe:
        env._install_motion_substep_observer()


def apply_action(env, action, *, record_samples):
    from vifbench.envs.robot import RobotTabletopEnv
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError('osc must be seven finite numbers')
    before = env._eef_pos().copy()
    env._gripper_command = float(np.clip(action[6], -1.0, 1.0))
    # Shared public dynamics, feedforward, contact lead and native substep
    # observer are identical for oracle and action replay. Family recording
    # adds its evaluator snapshots after the same physical control tick.
    RobotTabletopEnv._apply_osc_action(env, action, record_samples=False)
    env._setpoint_pos = env._motion_setpoint.pos.copy()
    env._setpoint_rot = env._motion_setpoint.rot.copy()
    env._desired_rotation = env._setpoint_rot.copy()
    env._measure_penetration()
    env._record_physical_tick(action, action, before, record_samples=record_samples)


class _GuardedExecution:
    """Forward solver state while retaining the family's public step guard."""
    def __init__(self, env, advance):
        object.__setattr__(self, '_env', env)
        object.__setattr__(self, '_advance', advance)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)

    def step(self, action):
        return self._advance(action)


def _maximum_rotation_speed(plan, start_rotation):
    """Include the first public tick when measuring the planned angular rate."""
    from scipy.spatial.transform import Rotation
    previous_rotation=np.asarray(start_rotation)
    previous_time=0.
    maximum=0.
    if not plan.samples:
        raise ValueError('rotation speed check needs a nonempty motion plan')
    for sample in plan.samples:
        interval=float(sample.time)-previous_time
        if not np.isfinite(interval) or interval<=0.:
            raise ValueError('rotation speed check needs increasing finite sample times')
        rotation=np.asarray(sample.rotation)
        speed=float(Rotation.from_matrix(rotation@previous_rotation.T).magnitude())/interval
        if not np.isfinite(speed):
            raise ValueError('rotation speed check needs finite rotations')
        maximum=max(maximum,speed)
        previous_rotation=rotation
        previous_time=float(sample.time)
    return maximum


def _grape_departure_solver(base, motion):
    """Hold the existing public wrist target through a supported short lift.

    A tiny measured wrist correction at the line's supported entry can produce
    an unstable curved-geometry distance query. Change only that generated key;
    measured payload capture and the shared full-path checks remain authoritative.
    """
    from dataclasses import replace
    from scipy.spatial.transform import Rotation

    class _PublicDepartureSolver(base):
        def plan_with_initial_escape(self, env, key_poses, **kwargs):
            self._organize_departure_context=(tuple(key_poses),np.asarray(env._motion_setpoint.rot).copy())
            try:
                return super().plan_with_initial_escape(env,key_poses,**kwargs)
            finally:
                self._organize_departure_context=None

        def plan(self, env, key_poses, **kwargs):
            keys=list(key_poses);context=getattr(self,'_organize_departure_context',None)
            alignment=None
            if (context is not None and len(keys)==len(context[0])+1
                    and all(a is b for a,b in zip(keys[1:],context[0]))):
                first=keys[0];public_rotation=context[1]
                if first.contact and first.approach=='line' and not first.stop and first.rotation is not None:
                    measured_rotation=np.asarray(first.rotation).copy()
                    difference=float(Rotation.from_matrix(public_rotation@measured_rotation.T).magnitude())
                    # Only suppress the tiny at-support correction, never a
                    # deliberate wrist turn or any later carry/placement key.
                    if 1e-12<difference<=.003:
                        keys[0]=replace(first,rotation=public_rotation.copy())
                        alignment=dict(original_rotation=measured_rotation.tolist(),
                            requested_rotation=public_rotation.tolist(),change_rad=difference,
                            position=np.asarray(first.position).tolist(),stop=first.stop,
                            approach=first.approach,exclude_geoms=list(first.exclude_geoms))
                        motion.event('native_grape_departure_alignment','grapes',**alignment)
            plan=super().plan(env,keys,**kwargs)
            if alignment is not None:plan.diagnostics['organize_grape_departure_alignment']=alignment
            return plan
    return _PublicDepartureSolver


def execute(motion, keys, *, require_grasp=None, advance, support_target=None,rotation_options=(),position_options=(),rotation_speed_limit=None):
    from vifbench.motion import KeyPose, MotionSolver
    from vifbench.motion.solver import MotionPlanningError
    from dataclasses import replace
    from vifbench.core.oracle import OracleIncompletableError
    env = motion.env
    if rotation_speed_limit is not None:
        rotation_speed_limit=float(rotation_speed_limit)
        if not np.isfinite(rotation_speed_limit) or rotation_speed_limit<=0.:
            raise ValueError('rotation speed limit must be finite and positive')
    keys = [KeyPose(position=k.position, rotation=k.rotation, stop=k.stop,
                    approach=k.approach, aux=k.aux,
                    exclude_geoms=k.exclude_geoms, contact=k.contact) for k in keys]
    # Tight desk layouts need less than the generic 10 mm scene buffer.
    # This remains a positive planning gap; the physical cap is still 1 mm.
    solver_class=MotionSolver
    if rotation_speed_limit is not None:
        class _RotationRateSolver(MotionSolver):
            """Apply the same check to initial and adaptive continuation plans."""
            def plan(self, env, keys, **kwargs):
                import time
                self.time_stretch=1.2
                initial_rotation=np.asarray(env._motion_setpoint.rot).copy()
                trials=[]
                reason='planned rotation speed did not converge under bounded retiming'
                for retiming in range(4):
                    started=time.monotonic()
                    plan=super().plan(env,keys,**kwargs)
                    maximum_rotation_speed=_maximum_rotation_speed(plan,initial_rotation)
                    trials.append(dict(time_stretch=self.time_stretch,
                        planned_duration_seconds=float(plan.duration),
                        planning_wall_seconds=time.monotonic()-started,
                        maximum_planned_rotation_speed_rad_s=maximum_rotation_speed))
                    diagnostics=dict(rotation_speed_limit_rad_s=rotation_speed_limit,
                        maximum_planned_rotation_speed_rad_s=maximum_rotation_speed,
                        original_maximum_planned_rotation_speed_rad_s=trials[0]['maximum_planned_rotation_speed_rad_s'],
                        rotation_speed_retimings=retiming,rotation_speed_trials=trials,
                        maximum_rotation_time_stretch=6.)
                    if maximum_rotation_speed<=rotation_speed_limit+1e-8:
                        plan.diagnostics.update(diagnostics)
                        if retiming:
                            motion.event('native_rotation_retime',require_grasp or '',
                                limit_rad_s=rotation_speed_limit,
                                initial_maximum_rad_s=trials[0]['maximum_planned_rotation_speed_rad_s'],
                                final_maximum_rad_s=maximum_rotation_speed,attempts=retiming,
                                initial_time_stretch=1.2,final_time_stretch=self.time_stretch,
                                trials=trials)
                        return plan
                    if retiming==3:break
                    # Rebuild and validate the same keys before any execution.
                    # Bound each call independently, including outer fallback
                    # candidates and disturbance-triggered self.plan calls.
                    # Timing is quantized to20Hz. A sub-tick increase can
                    # reproduce the identical samples and exhaust retries.
                    # Buffer against the unknown unrounded duration in the
                    # current ceil bin. Internal solver retiming or geometric
                    # refits can still change the duration; every candidate
                    # must pass the measured-rate check before execution.
                    duration=float(plan.duration)
                    tick_factor=(duration/(duration-self.dt) if duration>self.dt else 2.)
                    following=self.time_stretch*max(
                        maximum_rotation_speed/rotation_speed_limit,
                        tick_factor)*(1.+1e-6)
                    if self.time_stretch>=6.:
                        reason='planned rotation speed exceeds the bounded time stretch'
                        break
                    # Do not skip the last legal candidate when the buffer
                    # crosses the resource ceiling.
                    self.time_stretch=min(6.,following)
                motion.event('native_rotation_retime_rejected',require_grasp or '',
                    reason=reason,trials=trials)
                raise MotionPlanningError(reason,diagnostics=diagnostics)
        solver_class=_RotationRateSolver
    if require_grasp=='grapes' and getattr(motion,'mission',{}).get('mission_type')=='copy_placement':
        solver_class=_grape_departure_solver(solver_class,motion)
    solver = solver_class(collision_margin=.003,time_stretch=1.2)
    departure=getattr(env,'_organize_last_release',None) if require_grasp is None else None
    if departure is not None:
        # Cached contacts can already be empty while the exact geometry is
        # tens of micrometres from the just-released object. Declare that
        # contact only on a short, non-stop departure, then regain clearance.
        from vifbench.envs.robot import TABLE_TOP_Z
        from .geometry import object_bounds
        released=next(o for o in env.state()['objects'] if o['id']==departure)
        initial_foot,top=object_bounds(released,env.scene.table['mission_type'])
        floor=min(a[2] for a,b in motion.gripper_bounds())
        position=np.asarray(env._eef_pos()).copy()
        position[2]=max(position[2]+.025,TABLE_TOP_Z+top[2]-floor+.012)
        release_geoms=(*object_geoms(env,departure),*pickup_support_geoms(env,departure))
        keys.insert(0,KeyPose(position,
            rotation=np.asarray(env._eef_matrix()),stop=False,approach='line',
            aux=keys[0].aux,exclude_geoms=release_geoms,contact=True))
        ordinary_advance=advance
        initial_z=released['pos'][2]

        def departure_advance(action):
            from .oracle import _ReleaseFailure
            result=ordinary_advance(action)
            actual=next(o for o in env.state()['objects'] if o['id']==departure)
            foot,_=object_bounds(actual,env.scene.table['mission_type'])
            if foot[2]>initial_foot[2]+.003 or actual['pos'][2]>initial_z+.003:
                raise _ReleaseFailure(f'departure lifted released {departure}')
            return result

        advance=departure_advance
        motion.event('release_departure_plan',departure,position=position.tolist())
    original_keys=tuple(keys)
    poses=[(None,None),*[(r,None) for r in rotation_options],*[(None,p) for p in position_options]]
    trial=0
    try:
        while trial<3*len(poses):
            pose_index,height_index=divmod(trial,3)
            keys=list(original_keys)
            rotation,position=poses[pose_index]
            if rotation is not None:
                keys=[replace(k,rotation=rotation) if i or departure is None else k
                      for i,k in enumerate(keys)]
            if position is not None:keys[-1]=replace(keys[-1],position=position)
            if height_index:
                delta=.02*height_index
                if len(keys)>1:
                    key=keys[-2]
                    keys[-2]=replace(key,position=np.asarray(key.position)+[0,0,delta])
                else:
                    key=keys[-1]
                    keys.insert(0,replace(key,position=np.asarray(key.position)+[0,0,.04+delta],
                                          stop=False,approach=None))
            try:
                if require_grasp is None:
                    plan = solver.plan(env, keys)
                else:
                    from vifbench.motion.payload import capture_payload
                    payload = capture_payload(env, require_grasp)
                    geoms = (*object_geoms(env, require_grasp), *pickup_support_geoms(env, require_grasp))
                    plan = solver.plan_with_initial_escape(env, keys, exclude_geoms=geoms, aux=keys[0].aux)
                    if not any(p.body_id == payload.body_id for p in plan.payloads):
                        raise OracleIncompletableError('carry plan omitted the physically supported payload')
                break
            except MotionPlanningError as error:
                retryable=any(term in str(error) for term in ('TOPP-RA','public inverse projection'))
                # Nothing has executed. Change a pass-through clearance and
                # revalidate the complete IK, curve, timing and collision path.
                if retryable and height_index<2:
                    trial+=1
                elif pose_index+1<len(poses):
                    trial=3*(pose_index+1)
                else:
                    raise
                motion.event('native_plan_retry',require_grasp or '',attempt=trial,error=str(error))
    except OracleIncompletableError:
        ik=getattr(env,'_motion_planner_ik',None)
        if ik is not None:
            key=keys[-1]
            ok,gap,pair=ik.clearance(ik.configuration.q[ik.qpos_ids],key.exclude_geoms,contact=key.contact)
            motion.event('native_plan_clearance',require_grasp or '',clear=bool(ok),gap_m=float(gap) if np.isfinite(gap) else None,
                         pair=[ik.model.geom(int(g)).name for g in pair] if pair is not None else None,
                         permitted_geoms=[ik.model.geom(int(g)).name for g in key.exclude_geoms])
        raise
    env._motion_plans.append(plan)
    start = len(env.trajectory.actions)
    if require_grasp is not None and support_target is not None:
        from .geometry import object_bounds
        airborne=False
        floor=float(support_target[2]-.0005)
        def contact_entry():
            nonlocal airborne
            state=env.state()
            subject=next(o for o in state['objects'] if o['id']==require_grasp)
            lo,_=object_bounds(subject,motion.mission['mission_type'])
            gap=float(lo[2]-floor)
            airborne=airborne or gap>.055
            near=np.linalg.norm(np.asarray(state['ee_pos'])[:2]-np.asarray(keys[-1].position)[:2])<.02
            if airborne and near and gap<.05:
                motion.event('support_approach_handoff',require_grasp,bottom_gap_m=gap)
                return True
            return False
        solver.execute(_GuardedExecution(env,advance),plan,abort_if=contact_entry)
    else:
        solver.execute(_GuardedExecution(env,advance),plan)
    if departure is not None:
        env._organize_last_release=None
    env.trajectory.tool_extra.setdefault('motion_segments', []).append(dict(
        start_step=start, end_step=len(env.trajectory.actions),
        start=plan.samples[0].position.tolist(), target=np.asarray(keys[-1].position).tolist(),
        via=[np.asarray(k.position).tolist() for k in keys[:-1]],
        speed=solver.transit_speed, solver='mink_toppra',
        planning_clearance_m=solver.collision_margin,time_stretch=solver.time_stretch,
        executed_duration=(len(env.trajectory.actions)-start)*.05,
        planned_duration=plan.duration))


def object_geoms(env, name):
    model = getattr(env.sim.model, '_model', env.sim.model)
    body = env._object_bodies[name]
    return tuple(int(g) for g in np.flatnonzero(
        (np.asarray(model.geom_bodyid) == body) &
        ((np.asarray(model.geom_contype) != 0) | (np.asarray(model.geom_conaffinity) != 0))))


def support_geoms(env, name, mission, *, target=None):
    """Exact destination support policy; unrelated surfaces keep clearance."""
    model = getattr(env.sim.model, '_model', env.sim.model)
    if mission['mission_type'] == 'desk_zones':
        label = 'table_collision' if target is not None and target[2]<.002 else 'organize_mat_base'
        return tuple(sorted({int(model.geom(label).id), int(model.geom('table_collision').id)}))
    if target is not None and target[2]<.002:
        return (int(model.geom('table_collision').id),)
    body = int(model.body('receptacle_'+mission['assignment'][name]).id)
    result=tuple(int(g) for g in np.flatnonzero(
        (np.asarray(model.geom_bodyid) == body) &
        ((np.asarray(model.geom_contype) != 0) | (np.asarray(model.geom_conaffinity) != 0))))
    if target is not None and target[2]<.01:
        result=(*result,int(model.geom('table_collision').id))
    return tuple(sorted(set(result)))


def pickup_support_geoms(env, name):
    """Measured support contacts and the same surfaces just below the body.

    Closing a real pinch can raise a light tool a fraction of a millimetre.
    That does not turn its source mat into an unrelated transit obstacle.
    """
    model = getattr(env.sim.model, '_model', env.sim.model)
    data = getattr(env.sim.data, '_data', env.sim.data)
    body = env._object_bodies[name]
    result = set()
    for contact in data.contact[:data.ncon]:
        for subject, other in ((int(contact.geom1), int(contact.geom2)),
                               (int(contact.geom2), int(contact.geom1))):
            normal_z=float(contact.frame[2])*(1 if subject==int(contact.geom2) else -1)
            if (int(model.geom_bodyid[subject]) == body and normal_z>.5
                    and other not in env._robot_geom_ids
                    and int(model.geom_bodyid[other]) not in env._object_body_set):
                result.add(other)
    from vifbench.envs.robot import TABLE_TOP_Z
    from .geometry import object_bounds
    subject=next(o for o in env.state()['objects'] if o['id']==name)
    lo,hi=object_bounds(subject,env.scene.table['mission_type'])
    for geom in range(model.ngeom):
        label=model.geom(geom).name
        if not (label in ('table_collision','organize_mat_base') or label.startswith('organize_receptacle_')):
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):continue
        box=np.asarray(model.geom_aabb[geom])
        rotation=np.asarray(data.geom_xmat[geom]).reshape(3,3)
        centre=np.asarray(data.geom_xpos[geom])+rotation@box[:3]-[0,0,TABLE_TOP_Z]
        half=abs(rotation)@box[3:]
        gap=lo[2]-(centre[2]+half[2])
        if (-.001<=gap<.01 and
                np.all(np.minimum(hi[:2],centre[:2]+half[:2])-np.maximum(lo[:2],centre[:2]-half[:2])>0)):
            result.add(geom)
    return tuple(sorted(result))

"""The privileged organize solver still obeys the public fixed step budget."""
import copy
import pytest


@pytest.mark.parametrize('marker',['diagnostics','recorded_execution_failure','physical_action','planning'])
def test_pick_place_propagates_exhausted_planning_and_execution_failures(monkeypatch,marker):
    from types import SimpleNamespace
    from vifbench.motion.solver import MotionPlanningError
    from vifbench.core.oracle import PhysicalActionIncompletableError
    from vifbench.families.organize.oracle import OrganizeOracle
    error=(PhysicalActionIncompletableError if marker=='physical_action' else MotionPlanningError)(
        'native planning or physical validation failure')
    if marker=='diagnostics':error.diagnostics={'execution_failed':True}
    elif marker=='recorded_execution_failure':error.recorded_execution_failure=True
    calls=[]
    oracle=OrganizeOracle()
    def attempt(*args,**kwargs):
        calls.append(1)
        raise error
    monkeypatch.setattr(oracle,'_pick_place_attempt',attempt)
    env=SimpleNamespace(event=lambda *args,**kwargs:None)
    with pytest.raises(type(error)) as caught:
        oracle.pick_place(env,'clamp',[0.,0.,.004],'copy_placement',validate_destination=False)
    assert caught.value is error and len(calls)==1


@pytest.mark.parametrize('marker',['diagnostics','recorded_execution_failure'])
def test_copy_dependency_recovery_propagates_executed_failures(monkeypatch,marker):
    from types import SimpleNamespace
    import numpy as np
    from vifbench.motion.solver import MotionPlanningError
    from vifbench.families.organize.oracle import OrganizeOracle
    error=MotionPlanningError('executed tick failed')
    if marker=='diagnostics':error.diagnostics={'execution_failed':True}
    else:error.recorded_execution_failure=True
    oracle=OrganizeOracle();calls=[]
    objects=[dict(id=n,pos=[0.,0.,0.],rotation=np.eye(3).tolist()) for n in ('block','eraser')]
    monkeypatch.setattr(oracle,'landing_hand_bounds',lambda *a,**k:[(np.full(3,-.05),np.full(3,.05))])
    def failed_pick(*a,**k):
        calls.append(1)
        raise error
    monkeypatch.setattr(oracle,'pick_place',failed_pick)
    env=SimpleNamespace(state=lambda:dict(objects=objects,robot_object_contact=False),
                        event=lambda *a,**k:None)
    with pytest.raises(MotionPlanningError) as caught:
        oracle.arrange_copy(env,{'block':[.15,0.,.004],'eraser':[-.15,0.,.004]})
    assert caught.value is error and len(calls)==1

from vifbench.core.instruction import Instruction
from vifbench.envs.tabletop import Trajectory
from vifbench.families.organize import generate_test_case, OrganizeOracle
from vifbench.eval import runner
from vifbench.eval.reference import OracleAdapter
from vifbench.core.oracle import OracleIncompletableError


@pytest.mark.parametrize('oracle_steps', [4, 7])
def test_trusted_organize_oracle_uses_raw_planner_and_fixed_budget(monkeypatch, oracle_steps):
    case = generate_test_case(10000, 'a1.b1.c1.d7', mission_type='desk_zones')

    class Env:
        def __init__(self):
            self.trajectory = Trajectory()
            self.closed = False
            self.planner_marker = object()

        def reset(self, scene):
            return {'state': [0.] * 9}

        def state(self):
            return {'steps': len(self.trajectory.actions)}

        def step(self, action):
            self.trajectory.actions.append(copy.deepcopy(action))
            return {}, False, {}

        def close(self):
            self.closed = True

    env = Env()
    monkeypatch.setattr(runner, '_env', lambda *a: env)
    monkeypatch.setattr(runner, '_oracle_budget', lambda *a, **kw: (6, 'fixed'))

    def solve(self, received, task):
        assert received is env and received.planner_marker is env.planner_marker
        for _ in range(oracle_steps):
            received.step({'osc': [0.] * 7})

    monkeypatch.setattr(OrganizeOracle, 'run', solve)
    args = (case, 0, Instruction(text='Place the desk objects.', c=case.tasks[0].cell.c),
            OracleAdapter(), 'robot')
    if oracle_steps > 6:
        with pytest.raises(OracleIncompletableError, match='fixed mission-type budget'):
            runner._execute_rollout(*args)
    else:
        trajectory, state, info = runner._execute_rollout(*args)
        assert len(trajectory.actions) == state['steps'] == info['control_steps'] == 6
        assert info['oracle_actions'] == oracle_steps
        assert info['step_budget'] == 6
        assert all(a['osc'][-1] == -1 for a in trajectory.actions[oracle_steps:])
    assert len(env.trajectory.actions) == 6 and env.closed


@pytest.mark.parametrize('execution_failure', [False, True])
def test_native_retries_plans_before_execution_only(monkeypatch, execution_failure):
    from types import SimpleNamespace
    import numpy as np
    import vifbench.motion as native
    from vifbench.motion import KeyPose
    from vifbench.motion.solver import MotionPlanningError
    from vifbench.families.organize import shared_motion

    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,
                        trajectory=Trajectory(tool_extra={}))
    events=[]; calls=[]
    plan=SimpleNamespace(samples=[SimpleNamespace(position=np.array([0.,0.,1.]))],duration=.1)

    class Solver:
        transit_speed=.4
        collision_margin=.003
        time_stretch=1.3
        def __init__(self,**kwargs):pass
        def plan(self, received, keys):
            assert received is env and not env.trajectory.actions
            calls.append([k.position.copy() for k in keys])
            if not execution_failure and len(calls)<3:
                raise MotionPlanningError('public inverse projection did not converge')
            return plan
        def execute(self, received, actual):
            assert actual is plan
            received.step({'osc':[0.]*7})
            if execution_failure:raise OracleIncompletableError('physical execution stopped')
            received.step({'osc':[0.]*7})

    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,event=lambda *a,**kw:events.append((a,kw)))
    def advance(action):env.trajectory.actions.append(action)
    keys=[KeyPose([0.,0.,1.]),KeyPose([.1,0.,.9],stop=True)]
    if execution_failure:
        with pytest.raises(OracleIncompletableError,match='physical execution stopped'):
            shared_motion.execute(motion,keys,advance=advance)
        assert len(calls)==1 and len(env.trajectory.actions)==1
    else:
        shared_motion.execute(motion,keys,advance=advance)
        assert len(calls)==3 and len(env.trajectory.actions)==2
        assert [c[0][2] for c in calls]==pytest.approx([1.,1.02,1.04])
        assert len(events)==2
    assert keys[0].position[2]==1.


@pytest.mark.parametrize('rotation_speed_limit',[None,1.2])
def test_rotation_rate_replans_before_execution_without_changing_keys(monkeypatch,rotation_speed_limit):
    from types import SimpleNamespace
    import math
    import numpy as np
    from scipy.spatial.transform import Rotation
    import vifbench.motion as native
    from vifbench.motion import KeyPose
    from vifbench.families.organize import shared_motion

    trajectory=Trajectory(tool_extra={})
    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,trajectory=trajectory)
    # The default path must not inspect public angular state or plan samples.
    if rotation_speed_limit is not None:
        env._motion_setpoint=SimpleNamespace(rot=np.eye(3))
    plans=[];stretches=[];events=[]
    keys=[KeyPose([0.,0.,1.],stop=False),KeyPose([.1,0.,.9],stop=True)]

    class Solver:
        transit_speed=.4;collision_margin=.003;dt=.05
        def __init__(self,**kwargs):self.time_stretch=kwargs['time_stretch'];self.dt=.05
        def plan(self,received,actual_keys):
            assert received is env and not trajectory.actions
            assert [(k.position.tolist(),k.stop,k.approach) for k in actual_keys]==[
                (k.position.tolist(),k.stop,k.approach) for k in keys]
            stretches.append(self.time_stretch)
            count=math.ceil(2*self.time_stretch/1.2)
            samples=[SimpleNamespace(position=np.array([i/count,0.,1.]),
                rotation=Rotation.from_rotvec([0.,0.,.3*i/count]).as_matrix(),time=.05*i)
                for i in range(1,count+1)]
            if rotation_speed_limit is None:
                samples=[SimpleNamespace(position=np.array([0.,0.,1.]))]
            plan=SimpleNamespace(samples=samples,duration=count*.05,diagnostics={})
            plans.append(plan)
            return plan
        def execute(self,received,actual):
            assert actual is plans[-1]
            assert len(plans)==(1 if rotation_speed_limit is None else 2)
            received.step({'osc':[0.]*7})

    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,event=lambda *a,**kw:events.append((a,kw)))
    shared_motion.execute(motion,keys,advance=lambda a:trajectory.actions.append(a),
                          rotation_speed_limit=rotation_speed_limit)
    assert len(trajectory.actions)==1 and env._motion_plans==[plans[-1]]
    if rotation_speed_limit is None:
        assert stretches==[1.2] and not events and not plans[-1].diagnostics
    else:
        assert stretches[1]>stretches[0]
        assert plans[-1].diagnostics['original_maximum_planned_rotation_speed_rad_s']==pytest.approx(3.)
        assert plans[-1].diagnostics['maximum_planned_rotation_speed_rad_s']<=1.2+1e-8
        assert plans[-1].diagnostics['rotation_speed_retimings']==1
        assert events[0][0][0]=='native_rotation_retime'
        # The first tick is included: checking only adjacent samples misses it.
        first_only=SimpleNamespace(samples=[SimpleNamespace(
            rotation=Rotation.from_rotvec([0.,0.,.15]).as_matrix(),time=.05)])
        assert shared_motion._maximum_rotation_speed(first_only,np.eye(3))==pytest.approx(3.)


@pytest.mark.parametrize('rate,attempts,message',[
    (1.3,4,'rotation speed did not converge'),(3.,3,'rotation speed exceeds the bounded time stretch')])
def test_rotation_rate_retiming_fails_closed_before_execution(monkeypatch,rate,attempts,message):
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation
    import vifbench.motion as native
    from vifbench.motion import KeyPose
    from vifbench.motion.solver import MotionPlanningError
    from vifbench.families.organize import shared_motion

    trajectory=Trajectory(tool_extra={})
    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,trajectory=trajectory,
                        _motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    calls=[]
    class Solver:
        def __init__(self,**kwargs):self.time_stretch=kwargs['time_stretch'];self.dt=.05
        def plan(self,*args):
            calls.append(self.time_stretch)
            return SimpleNamespace(samples=[SimpleNamespace(time=.05,
                rotation=Rotation.from_rotvec([0.,0.,rate*.05]).as_matrix())],diagnostics={},duration=.05)
        def execute(self,*args):raise AssertionError('unsafe-rate plan must not execute')
    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,event=lambda *a,**kw:None)
    with pytest.raises(MotionPlanningError,match=message):
        shared_motion.execute(motion,[KeyPose([0.,0.,1.],stop=True)],
            advance=lambda a:trajectory.actions.append(a),rotation_speed_limit=1.2)
    assert len(calls)==attempts and max(calls)<=6. and not trajectory.actions and not env._motion_plans


def test_rotation_rate_checks_adaptive_self_plan_from_fresh_public_rotation(monkeypatch):
    from types import SimpleNamespace
    import math
    import numpy as np
    from scipy.spatial.transform import Rotation
    import vifbench.motion as native
    from vifbench.motion import KeyPose
    from vifbench.families.organize import shared_motion

    trajectory=Trajectory(tool_extra={})
    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,trajectory=trajectory,
                        _motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    stretches=[];starts=[];plans=[]
    keys=[KeyPose([0.,0.,1.],stop=True)]
    class Solver:
        transit_speed=.4;collision_margin=.003
        def __init__(self,**kwargs):self.time_stretch=kwargs['time_stretch'];self.dt=.05
        def plan(self,received,actual_keys,**kwargs):
            stretches.append(self.time_stretch)
            initial=received._motion_setpoint.rot.copy();starts.append(initial)
            count=math.ceil(2*self.time_stretch/1.2)
            samples=[SimpleNamespace(position=np.array([0.,0.,1.]),time=.05*i,
                rotation=Rotation.from_rotvec([0.,0.,.3*i/count]).as_matrix()@initial)
                for i in range(1,count+1)]
            result=SimpleNamespace(samples=samples,duration=count*.05,diagnostics={})
            plans.append(result)
            return result
        def execute(self,received,initial_plan):
            assert len(plans)==2 and initial_plan is plans[-1]
            received.step({'osc':[0.]*7})
            # The shared adaptive executor calls self.plan through the same
            # solver after an externally substituted public action.
            received._motion_setpoint.rot=Rotation.from_rotvec([0.,0.,.7]).as_matrix()
            continuation=self.plan(received,keys)
            assert continuation.diagnostics['maximum_planned_rotation_speed_rad_s']<=1.2+1e-8
            assert continuation.diagnostics['rotation_speed_retimings']==1
            received.step({'osc':[0.]*7})
    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,event=lambda *a,**kw:None)
    shared_motion.execute(motion,keys,advance=lambda a:trajectory.actions.append(a),rotation_speed_limit=1.2)
    assert len(plans)==4 and len(trajectory.actions)==2
    assert stretches[0]==stretches[2]==1.2
    assert stretches[1]==pytest.approx(stretches[3])
    assert np.array_equal(starts[0],np.eye(3))
    assert np.array_equal(starts[2],Rotation.from_rotvec([0.,0.,.7]).as_matrix())


def test_rotation_rate_outer_fallback_resets_timing_allowance(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation
    import vifbench.motion as native
    from vifbench.motion import KeyPose
    from vifbench.families.organize import shared_motion

    trajectory=Trajectory(tool_extra={})
    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,trajectory=trajectory,
                        _motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    alternative=Rotation.from_rotvec([0.,0.,.1]).as_matrix()
    stretches=[]
    class Solver:
        transit_speed=.4;collision_margin=.003
        def __init__(self,**kwargs):self.time_stretch=kwargs['time_stretch'];self.dt=.05
        def plan(self,received,actual_keys):
            assert not trajectory.actions
            stretches.append(self.time_stretch)
            rate=1. if np.array_equal(actual_keys[-1].rotation,alternative) else 3.
            return SimpleNamespace(samples=[SimpleNamespace(position=np.array([0.,0.,1.]),time=.05,
                rotation=Rotation.from_rotvec([0.,0.,rate*.05]).as_matrix())],diagnostics={},duration=.05)
        def execute(self,received,actual):received.step({'osc':[0.]*7})
    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,event=lambda *a,**kw:None)
    shared_motion.execute(motion,[KeyPose([0.,0.,1.],rotation=np.eye(3),stop=True)],
        advance=lambda a:trajectory.actions.append(a),rotation_speed_limit=1.2,rotation_options=[alternative])
    assert len(stretches)==4 and stretches[0]==stretches[-1]==1.2 and stretches[-2]==6.
    assert len(trajectory.actions)==1


@pytest.mark.parametrize('kind,name,carrying,gripper,expected',[
    ('copy_placement','clamp',False,0.,1.2),('copy_placement','clamp',True,0.,None),
    ('copy_placement','cup',False,0.,1.2),('copy_placement','cup',True,0.,None),
    ('copy_placement','marker',False,0.,None),('desk_zones','clamp',False,0.,None),
    ('copy_placement','clamp',False,-1.,None)])
def test_rotation_rate_limit_only_routes_to_copy_clamp_and_cup_pregrasp(kind,name,carrying,gripper,expected):
    from types import SimpleNamespace
    import numpy as np
    from vifbench.families.organize.oracle import OrganizeOracle
    calls=[]
    env=SimpleNamespace(env=SimpleNamespace(organize_motion_solver=True),
        event=lambda *a,**kw:None,move=lambda *a,**kw:calls.append(kw))
    OrganizeOracle().transfer(env,[0.,0.,1.],name,kind,rotation=np.eye(3),
        gripper=gripper,safe=1.,carrying=carrying)
    assert calls[0]['rotation_speed_limit']==expected
    assert calls[0]['require_grasp']==(name if carrying else None)


def test_carry_hands_off_above_support_only_after_real_lift(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    import vifbench.motion as native
    import vifbench.motion.payload as payload_module
    from vifbench.motion import KeyPose
    from vifbench.families.organize import shared_motion

    height=[.001];events=[]
    trajectory=Trajectory(tool_extra={})
    def state():
        return dict(ee_pos=[0.,0.,.86],objects=[dict(id='block',pos=[0.,0.,height[0]],rotation=np.eye(3).tolist())])
    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,trajectory=trajectory,state=state)
    payload=SimpleNamespace(body_id=1)
    plan=SimpleNamespace(samples=[SimpleNamespace(position=np.array([0.,0.,.86]))],duration=.3,payloads=[payload])
    monkeypatch.setattr(payload_module,'capture_payload',lambda *a:payload)
    monkeypatch.setattr(shared_motion,'object_geoms',lambda *a:(1,))
    monkeypatch.setattr(shared_motion,'pickup_support_geoms',lambda *a:(2,))
    class Solver:
        transit_speed=.4;collision_margin=.003;time_stretch=1.3
        def __init__(self,**kw):pass
        def plan_with_initial_escape(self,*a,**kw):return plan
        def execute(self,received,actual,abort_if):
            for z in (.001,.03,.08,.06,.045,.02):
                height[0]=z;received.step({'osc':[0.]*7})
                if abort_if():break
    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,mission={'mission_type':'copy_placement'},event=lambda *a,**kw:events.append((a,kw)))
    shared_motion.execute(motion,[KeyPose([0.,0.,.86],stop=True)],require_grasp='block',
                          support_target=[0.,0.,.0005],advance=lambda a:trajectory.actions.append(a))
    assert len(trajectory.actions)==5
    assert events[-1][0][0]=='support_approach_handoff'
    assert events[-1][1]['bottom_gap_m']==pytest.approx(.045)


@pytest.mark.parametrize('base_ticks,angle,expected',[(25.05,2.9484,[31,48,49,50]),(8.08,2.939,[10,48,49])])
def test_rotation_retiming_handles_tick_rounding_and_tests_its_ceiling(monkeypatch,base_ticks,angle,expected):
    from types import SimpleNamespace
    import math
    import numpy as np
    from scipy.spatial.transform import Rotation
    import vifbench.motion as native
    from vifbench.motion import KeyPose
    from vifbench.families.organize import shared_motion
    trajectory=Trajectory(tool_extra={})
    env=SimpleNamespace(_motion_plans=[],_organize_last_release=None,trajectory=trajectory,
                        _motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    counts=[]
    class Solver:
        transit_speed=.4;collision_margin=.003;dt=.05
        def __init__(self,**kwargs):self.time_stretch=kwargs['time_stretch']
        def plan(self,*args):
            assert not trajectory.actions
            count=math.ceil(base_ticks*self.time_stretch);counts.append(count)
            samples=[SimpleNamespace(position=np.array([0.,0.,1.]),
                rotation=Rotation.from_rotvec([0.,0.,angle*i/count]).as_matrix(),time=.05*i)
                for i in range(1,count+1)]
            return SimpleNamespace(samples=samples,duration=count*.05,diagnostics={})
        def execute(self,received,plan):received.step({'osc':[0.]*7})
    monkeypatch.setattr(native,'MotionSolver',Solver)
    motion=SimpleNamespace(env=env,event=lambda *a,**k:None)
    shared_motion.execute(motion,[KeyPose([0.,0.,1.],stop=True)],
        advance=lambda a:trajectory.actions.append(a),rotation_speed_limit=1.2)
    assert counts==expected
    assert len(trajectory.actions)==1
    assert env._motion_plans[0].diagnostics['maximum_planned_rotation_speed_rad_s']<=1.2


@pytest.mark.parametrize('angle,expected',[(.0005,True),(.004,False)])
def test_grape_departure_changes_only_tiny_generated_entry_rotation(monkeypatch,angle,expected):
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation
    from vifbench.motion import KeyPose
    from vifbench.families.organize.shared_motion import _grape_departure_solver
    measured=Rotation.from_rotvec([angle,0,0]).as_matrix();events=[];received=[]
    payloads=(object(),)
    prefix=KeyPose([0,0,.025],rotation=measured,stop=False,approach='line',
                   aux=0,exclude_geoms=('cargo','table'),contact=True)
    continuation=[KeyPose([.1,0,.1],rotation=np.eye(3),stop=False,aux=0),
                  KeyPose([.1,0,.03],rotation=np.eye(3),stop=True,aux=0)]
    class Base:
        def plan_with_initial_escape(self,env,keys,**kwargs):
            return self.plan(env,[prefix,*keys],payloads=payloads)
        def plan(self,env,keys,**kwargs):
            received.append((keys,kwargs));return SimpleNamespace(diagnostics={})
    env=SimpleNamespace(_motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    motion=SimpleNamespace(event=lambda *a,**k:events.append((a,k)))
    solver=_grape_departure_solver(Base,motion)()
    result=solver.plan_with_initial_escape(env,continuation)
    keys,kwargs=received[-1]
    assert kwargs['payloads'] is payloads
    assert all(a is b for a,b in zip(keys[1:],continuation))
    assert np.array_equal(keys[0].position,prefix.position)
    assert keys[0].exclude_geoms==prefix.exclude_geoms and keys[0].contact and not keys[0].stop
    assert keys[0].approach=='line' and keys[0].aux==prefix.aux
    assert np.allclose(keys[0].rotation,np.eye(3) if expected else measured)
    assert np.array_equal(prefix.rotation,measured)
    assert bool(events)==expected and bool(result.diagnostics)==expected
    # An adaptive or ordinary later plan cannot inherit the escape context.
    solver.plan(env,[prefix,*continuation],payloads=payloads)
    assert received[-1][0][0] is prefix and solver._organize_departure_context is None


def test_grape_departure_context_is_cleared_when_shared_planning_rejects():
    from types import SimpleNamespace
    import numpy as np
    from vifbench.motion import KeyPose
    from vifbench.families.organize.shared_motion import _grape_departure_solver
    class Base:
        def plan_with_initial_escape(self,*a,**k):raise RuntimeError('unchanged shared rejection')
    env=SimpleNamespace(_motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    solver=_grape_departure_solver(Base,SimpleNamespace(event=lambda *a,**k:None))()
    with pytest.raises(RuntimeError,match='unchanged shared rejection'):
        solver.plan_with_initial_escape(env,[KeyPose([0,0,.025])])
    assert solver._organize_departure_context is None


@pytest.mark.parametrize('defect',['stop','approach','contact','continuation','shared_rejection'])
def test_grape_departure_keeps_scope_and_shared_rejections(defect):
    from dataclasses import replace
    from types import SimpleNamespace
    import numpy as np
    from scipy.spatial.transform import Rotation
    from vifbench.motion import KeyPose
    from vifbench.motion.solver import MotionPlanningError
    from vifbench.families.organize.shared_motion import _grape_departure_solver
    rotation=Rotation.from_rotvec([.0005,0,0]).as_matrix()
    prefix=KeyPose([0,0,.025],rotation=rotation,stop=False,approach='line',contact=True)
    if defect=='stop':prefix=replace(prefix,stop=True)
    elif defect=='approach':prefix=replace(prefix,approach=None)
    elif defect=='contact':prefix=replace(prefix,contact=False)
    continuation=[KeyPose([.1,0,.1],rotation=np.eye(3),stop=True)]
    received=[];events=[]
    class Base:
        def plan_with_initial_escape(self,env,keys,**kwargs):
            tail=[replace(k) for k in keys] if defect=='continuation' else keys
            return self.plan(env,[prefix,*tail])
        def plan(self,env,keys,**kwargs):
            received.append(keys)
            if defect=='shared_rejection':raise MotionPlanningError('shared collision rejection')
            return SimpleNamespace(diagnostics={})
    env=SimpleNamespace(_motion_setpoint=SimpleNamespace(rot=np.eye(3)))
    solver=_grape_departure_solver(Base,SimpleNamespace(event=lambda *a,**k:events.append((a,k))))()
    if defect=='shared_rejection':
        with pytest.raises(MotionPlanningError,match='shared collision rejection'):
            solver.plan_with_initial_escape(env,continuation)
        assert len(events)==1
    else:
        solver.plan_with_initial_escape(env,continuation)
        assert received[0][0] is prefix and not events
    assert solver._organize_departure_context is None


def test_contact_pickup_nominal_success_does_not_read_or_change_aperture():
    from types import SimpleNamespace
    env=SimpleNamespace(trajectory=Trajectory(),move=lambda *a,**k:'original plan')
    env.state=lambda:(_ for _ in ()).throw(AssertionError('nominal path must not query retry state'))
    assert OrganizeOracle()._move_to_grasp(env,'screwdriver','copy_placement',[0,0,1],None,.02,[])=='original plan'


@pytest.mark.parametrize('blocked',['desk','other_object','executed','execution_marker','contact','held','unreachable_grid'])
def test_contact_pickup_preserves_original_rejections_when_retry_is_unsafe(blocked):
    from types import SimpleNamespace
    from vifbench.motion.solver import MotionPlanningError
    error=MotionPlanningError('original planner exhausted')
    if blocked=='execution_marker':error.diagnostics={'execution_failed':True}
    trajectory=Trajectory();holds=[]
    def move(*a,**k):
        if blocked=='executed':trajectory.actions.append([0.]*7)
        raise error
    state=dict(robot_object_contact=blocked=='contact',grasped_objects=['x'] if blocked=='held' else [],
               gripper_target_qpos=[.016,-.016] if blocked=='unreachable_grid' else [.020,-.020],
               gripper_target_step_m=.004)
    env=SimpleNamespace(trajectory=trajectory,move=move,state=lambda:state,
                        hold=lambda *a,**k:holds.append(1),event=lambda *a,**k:None)
    kind='desk_zones' if blocked=='desk' else 'copy_placement'
    name='paintbrush' if blocked=='other_object' else 'screwdriver'
    with pytest.raises(MotionPlanningError) as caught:
        OrganizeOracle()._move_to_grasp(env,name,kind,[0,0,1],None,.020000016,[])
    assert caught.value is error and not holds


def test_contact_pickup_narrows_on_native_grid_then_rechecks_same_descent():
    from types import SimpleNamespace
    import numpy as np
    from vifbench.motion.solver import MotionPlanningError
    trajectory=Trajectory();span=[.020];calls=[];events=[];holds=[]
    def state():
        return dict(robot_object_contact=False,grasped_objects=[],gripper_target_qpos=[span[0],-span[0]],
                    gripper_qpos=[span[0],-span[0]],gripper_target_step_m=.004)
    def move(*args,**kwargs):
        calls.append((args,kwargs,span[0]))
        if len(calls)==1:raise MotionPlanningError('original contact candidates rejected')
        return 'fully rechecked plan'
    def hold(ticks,gripper):
        assert ticks==1;holds.append(gripper)
        if gripper>0:span[0]-=.004
        trajectory.actions.append([0.]*6+[gripper])
    env=SimpleNamespace(trajectory=trajectory,state=state,move=move,hold=hold,
                        event=lambda *a,**k:events.append((a,k)))
    target=np.array([0.,0.,1.]);rotation=np.eye(3);alternatives=[target+[0,0,.006]]
    result=OrganizeOracle()._move_to_grasp(env,'screwdriver','copy_placement',target,rotation,.020000016,alternatives)
    assert result=='fully rechecked plan' and holds==[1.0]
    assert calls[0][0][0] is calls[1][0][0] is target
    assert calls[0][1]['rotation'] is calls[1][1]['rotation'] is rotation
    assert calls[0][1]['position_options'] is calls[1][1]['position_options'] is alternatives
    assert calls[0][1]==calls[1][1] and calls[1][2]==pytest.approx(.016)
    assert events[0][0]==('narrow_grasp_aperture_retry','screwdriver')
    assert events[0][1]['original_error']=='original contact candidates rejected'


@pytest.mark.parametrize('mode',['last_tick','timeout','contact_after_pulse','contact_during_wait','second_rejection'])
def test_narrow_grasp_retry_checks_measured_safety_and_final_permitted_tick(mode):
    from types import SimpleNamespace
    from vifbench.motion.solver import MotionPlanningError
    from vifbench.families.organize.oracle import _ReleaseFailure
    trajectory=Trajectory();span=[.020];waits=[0];pulses=[0];calls=[]
    second=MotionPlanningError('second guarded plan rejected')
    def state():
        contact=(mode=='contact_after_pulse' and pulses[0]>0) or (mode=='contact_during_wait' and waits[0]>0)
        residual=(.0002 if mode=='last_tick' and waits[0]>=48 else .0005)
        if mode=='second_rejection':residual=0.
        return dict(robot_object_contact=contact,grasped_objects=[],gripper_target_qpos=[span[0],-span[0]],
                    gripper_qpos=[span[0]+residual,-span[0]-residual],gripper_target_step_m=.004)
    def hold(ticks,gripper):
        assert ticks==1
        if gripper>0:span[0]-=.004;pulses[0]+=1
        else:waits[0]+=1
        trajectory.actions.append([0.]*6+[gripper])
    def move(*a,**k):
        calls.append(1)
        if len(calls)==1:raise MotionPlanningError('original exhausted')
        if mode=='second_rejection':raise second
        return 'checked'
    env=SimpleNamespace(trajectory=trajectory,state=state,hold=hold,move=move,event=lambda *a,**k:None)
    invoke=lambda:OrganizeOracle()._move_to_grasp(env,'stapler','copy_placement',[0,0,1],None,.02200001,[])
    if mode=='last_tick':
        assert invoke()=='checked' and waits[0]==48 and len(calls)==2
    elif mode=='second_rejection':
        with pytest.raises(MotionPlanningError) as caught:invoke()
        assert caught.value is second and len(calls)==2
    else:
        with pytest.raises(_ReleaseFailure):invoke()
        assert len(calls)==1
        if mode=='timeout':assert waits[0]==48
        elif mode=='contact_after_pulse':assert waits[0]==0
        elif mode=='contact_during_wait':assert waits[0]==1

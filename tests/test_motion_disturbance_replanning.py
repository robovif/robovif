"""Recorder strategy signals may replan, but never bypass physical validation."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.motion import MotionPlan, MotionSample, MotionSolver, MotionPlanningError, KeyPose


def fixture_solver(substitutions=3, *, marked=True, depth=0.):
    solver = MotionSolver()
    state = SimpleNamespace(q=np.zeros(7), ticks=0)
    public = SimpleNamespace(posture_failures=0, posture_q=np.zeros(7),
        oracle_action=lambda p,r,aux:np.r_[p,np.zeros(3),aux])
    env = SimpleNamespace(_motion_setpoint=public, _motion_disturbance_serial=0, dt=.05,
        _eef_pos=lambda:state.q[:3].copy(), _eef_matrix=lambda:np.eye(3))
    ik = SimpleNamespace(current_q=lambda:state.q.copy(),
        forward=lambda q:(q[:3].copy(),np.eye(3)),
        runtime_metrics=lambda before:{'tool_step_m':0.,'arm_scene_penetration_m':getattr(env,'depth',depth),'joint_velocity':np.zeros(7)})
    solver._ik=lambda *args:ik
    def step(action):
        state.ticks+=1
        public.posture_q=np.r_[action['osc'][:3],np.zeros(4)]
        if state.ticks<=substitutions:
            public.posture_q[0]+=.001
            if marked:env._motion_disturbance_serial+=1
        state.q=public.posture_q.copy()
    env.step=step
    keys=(KeyPose([.01,0,0],np.eye(3)),KeyPose([.02,0,0],np.eye(3),stop=True))
    def make_plan(remaining):
        samples=[MotionSample(np.r_[key.position,np.zeros(4)],key.position,np.eye(3),(i+1)*.05,1.,
                             min(i,len(remaining)-1)) for i,key in enumerate(remaining)]
        return MotionPlan(samples,{'planning_seconds':2.,'ik_calls':1,'ik_failures':1,'collision_checks':2,'collision_failures':1,
            'stop_sample_indices':[len(samples)-1]},key_poses=tuple(remaining))
    calls=[]
    def replan(env,remaining):
        calls.append(tuple(remaining))
        return make_plan(remaining)
    solver.plan=replan
    return solver,env,state,make_plan(keys),calls


def test_three_frame_burst_is_retained_and_replans_remaining_event_goal():
    solver,env,state,plan,calls=fixture_solver()
    original_first=plan.samples[0].q.copy()
    result=solver.execute(env,plan)
    assert result is plan and state.ticks==5 and env._motion_disturbance_serial==3
    assert len(calls)==3 and all(len(keys)==2 and keys[-1].stop for keys in calls)
    np.testing.assert_array_equal(plan.samples[0].q,original_first) # No relabeling noisy action as reference.
    assert len(plan.samples)==5 and plan.diagnostics['executed_steps']==5
    assert plan.diagnostics['disturbance_replans']==3
    assert plan.diagnostics['planning_seconds']==8. # Four successful plans, once each.
    assert len(plan.diagnostics['interrupted_reference_segments'])==3
    assert plan.diagnostics['stop_sample_indices']==[4]
    assert plan.diagnostics['stop_measurements'][-1]['sample_index']==4
    assert plan.diagnostics['ik_calls']==4 and plan.diagnostics['ik_failures']==4
    assert plan.diagnostics['collision_checks']==8 and plan.diagnostics['collision_failures']==4
    assert not hasattr(env,'_motion_failed_executions')


def test_unmarked_public_inverse_divergence_remains_a_failure():
    solver,env,state,plan,calls=fixture_solver(1,marked=False)
    with pytest.raises(MotionPlanningError,match='public inverse departed'):
        solver.execute(env,plan)
    assert state.ticks==1 and not calls and len(env._motion_failed_executions)==1


def test_actual_penetration_wins_over_disturbance_and_contact_abort():
    solver,env,state,plan,calls=fixture_solver(1,depth=.0012)
    with pytest.raises(MotionPlanningError,match='penetration'):
        solver.execute(env,plan,abort_if=lambda:True)
    assert state.ticks==1 and not calls and len(env._motion_failed_executions)==1


def test_real_contact_abort_after_substitution_does_not_replan_or_erase_tick():
    solver,env,state,plan,calls=fixture_solver(1)
    solver.execute(env,plan,abort_if=lambda:True)
    assert state.ticks==1 and not calls and plan.diagnostics['aborted_on_event']
    assert plan.diagnostics['executed_steps']==1
    assert len(plan.diagnostics['disturbed_ticks'])==1


def test_unbounded_perturbations_fail_at_eight_replans_without_dropping_frames():
    solver,env,state,plan,calls=fixture_solver(20)
    with pytest.raises(MotionPlanningError,match='eight-replan'):
        solver.execute(env,plan)
    assert state.ticks==9 and len(calls)==8 and env._motion_disturbance_serial==9
    assert plan.diagnostics['executed_steps']==9
    assert plan.diagnostics['planning_seconds']==18.
    assert len(env._motion_failed_executions)==1


def test_failed_replanning_does_not_hide_programming_error_or_count_failed_plan_twice():
    solver,env,state,plan,calls=fixture_solver(1)
    def broken(*args):raise TypeError('fixture contract')
    solver.plan=broken
    with pytest.raises(TypeError,match='fixture contract'):
        solver.execute(env,plan)
    assert state.ticks==1 and plan.diagnostics['planning_seconds']==2.
    assert env._motion_failed_executions[0]['execution_failure_stage']=='disturbance_replan'


def test_progress_never_discards_key_crossed_by_the_substituted_tick():
    boundaries=[.25,.75,1.]
    parameters=[.25,.5,.8,1.]
    remaining=MotionSolver._remaining_task_index
    assert remaining(boundaries,parameters,0,0.)==0
    assert remaining(boundaries,parameters,1,0.)==1
    assert remaining(boundaries,parameters,2,0.)==1
    assert remaining(boundaries,parameters,3,0.)==2
    assert remaining(boundaries,parameters,1,0.,True)==0


def test_later_physical_failure_updates_single_cumulative_failure_ledger():
    solver,env,state,plan,calls=fixture_solver(1)
    original_step=env.step
    def collide(action):
        original_step(action)
        if state.ticks==2:env.depth=.0012
    env.step=collide
    with pytest.raises(MotionPlanningError,match='penetration') as caught:
        solver.execute(env,plan)
    assert len(env._motion_failed_executions)==1
    record=env._motion_failed_executions[0]
    assert record['executed_steps']==2 and record['planning_seconds']==4.
    assert record['disturbance_replans']==1 and len(record['interrupted_reference_segments'])==1
    assert record['adaptive_failed_segment']['executed_steps']==1
    assert caught.value.diagnostics['executed_steps']==record['executed_steps']


def test_native_failure_after_replan_identifies_cumulative_and_local_attempt():
    solver,env,state,plan,calls=fixture_solver(1)
    original_step=env.step
    def fail_native(action):
        original_step(action)
        if state.ticks==3:
            error=RuntimeError('native contact failure')
            error.native_contact_depth_m=.0012
            error.native_observed_steps=25
            raise error
    env.step=fail_native
    with pytest.raises(RuntimeError,match='native contact failure'):
        solver.execute(env,plan)
    record=env._motion_failed_executions[0]
    assert record['failed_sample_index']==2
    assert record['failed_segment_sample_index']==1 and record['failed_segment_index']==1
    assert record['executed_steps']==2 and record['planning_seconds']==4.


def test_event_abort_after_replanning_keeps_original_goal_and_stop_metadata():
    solver,env,state,plan,calls=fixture_solver(3)
    solver.execute(env,plan,abort_if=lambda:state.ticks>=4)
    assert state.ticks==4 and plan.diagnostics['aborted_on_event']
    np.testing.assert_array_equal(plan.samples[-1].position,[.02,0,0])
    np.testing.assert_array_equal(plan.diagnostics['original_task_endpoint']['position'],[.02,0,0])
    assert plan.diagnostics['stop_sample_indices']==[4]
    assert plan.diagnostics['executed_steps']==4 and len(plan.samples)==5


def test_adaptive_preflight_failure_does_not_reuse_old_attempted_sample_index():
    solver,env,state,plan,calls=fixture_solver(1)
    original_plan=solver.plan
    def changed(env,keys):
        replacement=original_plan(env,keys)
        replacement.model_identity=42
        return replacement
    solver.plan=changed
    # Give the native-free fixture a stable model identity for preflight.
    original_ik=solver._ik
    def with_model(*args):
        ik=original_ik(*args);ik.model=object();return ik
    solver._ik=with_model
    with pytest.raises(MotionPlanningError,match='model changed'):
        solver.execute(env,plan)
    row=env._motion_failed_executions[0]
    assert '_attempted_sample_index' not in row
    assert row['execution_failure_stage']=='preflight'

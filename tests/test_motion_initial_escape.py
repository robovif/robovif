"""Native scratch geometry tests for raised/outward cargo departures (CI)."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.motion import IKSolver, MotionSolver, MotionPlanningError
from vifbench.motion.escape import translated_gap_gradients
from vifbench.motion.payload import planning_payloads


def _translation_env(opposing=False):
    import mujoco
    types=['slide']*3+['hinge']*4
    axes=['1 0 0','0 1 0','0 0 1','1 0 0','0 1 0','0 0 1','0 0 1']
    bodies=''.join(f'<body name="robot0_link{i+1}" '+('pos="0 0 .7"' if i==0 else '')+'>'
        f'<inertial mass=".1" pos="0 0 0" diaginertia=".0001 .0001 .0001"/>'
        f'<joint name="robot0_joint{i+1}" type="{kind}" axis="{axis}" range="-3 3"/>'
        for i,(kind,axis) in enumerate(zip(types,axes)))
    obstacles=('<body pos=".166 0 .7"><geom name="obstacle" type="sphere" size=".02"/></body>' if not opposing else
        '<body pos=".084 0 .7"><geom name="left_wall" type="box" size=".01 .2 .2"/></body>'
        '<body pos=".156 0 .7"><geom name="right_wall" type="box" size=".01 .2 .2"/></body>')
    # Pure FK/geometry fixture: its unactuated slides have no gravity
    # compensation. Real Panda controller/native probes retain9.81m/s².
    model=mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><option gravity="0 0 0"/><worldbody>'+bodies+
        '<geom name="robot0_finger" type="sphere" size=".004"/><site name="tool"/>'+'</body>'*7+
        '<body name="cargo" pos=".12 0 .7"><freejoint/><geom name="cargo_col" type="sphere" size=".02"/></body>'+
        obstacles+'</worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data);ids=np.arange(7)
    env=SimpleNamespace(dt=.05,_backend=SimpleNamespace(sim=SimpleNamespace(model=model,data=data),
        vif_fingertip_geom_ids={model.geom('robot0_finger').id}),
        _motion_setpoint=SimpleNamespace(_grip_closing=True),
        _obj_body_ids={'cargo':model.body('cargo').id},_contact_sides=lambda obj:{'1','2'},
        _arm_kinematics=lambda:(model,mujoco.MjData(model),ids,ids,model.jnt_range[:7].copy(),model.site('tool').id))
    solver=MotionSolver();ik=solver._ik(env,.01)
    # Neutral secondary posture isolates geometric departure from this fixture's
    # deliberately redundant coaxial seventh joint; native Panda tests retain it.
    ik.posture.cost[:]=0.
    # This geometric scratch fixture has an exact neutral public reference;
    # native Panda reset/controller tests exercise physical initialization.
    public=env._motion_setpoint
    public.posture_q=ik.current_q()
    public.pos,public.rot=ik.forward(public.posture_q)
    public.posture_velocity=np.zeros(7)
    public.posture_target_velocity=np.zeros(7)
    public._posture_previous_valid_q=None
    public._posture_elapsed=0.
    env._eef_pos=lambda: data.site_xpos[model.site('tool').id].copy()
    return env,solver,ik


def test_native_payload_translation_gradient_does_not_touch_live_state():
    env,solver,ik=_translation_env();ik.set_payloads(planning_payloads(env))
    q=ik.current_q();pair=next(iter(ik.initial_buffer_gaps(q,())))
    before=env._backend.sim.data.qpos.copy()
    gradient=translated_gap_gradients(ik,q,[pair])
    np.testing.assert_allclose(gradient,[[-1.,0.,0.]],atol=1e-6)
    np.testing.assert_array_equal(env._backend.sim.data.qpos,before)


def test_native_cargo_departure_is_raised_outward_and_recovers_the_nominal_buffer():
    env,solver,ik=_translation_env();before=env._backend.sim.data.qpos.copy();details={}
    key=solver.initial_escape_key(env,diagnostics=details)
    assert key.approach=='line' and not key.stop
    assert key.position[0]<-.003 and key.position[2]>.708
    assert np.linalg.norm(key.position-np.array([0.,0.,.7]))<=.035+1e-9
    assert details['status']=='verified'
    plan=solver.plan(env,[key])
    assert plan.diagnostics['initial_buffer_escape_verified']
    assert ik.clearance(plan.samples[-1].q)[0]
    np.testing.assert_array_equal(env._backend.sim.data.qpos,before)


def test_opposing_native_walls_cannot_be_escaped_by_claiming_a_positive_floor():
    env,solver,ik=_translation_env(opposing=True);before=env._backend.sim.data.qpos.copy();details={}
    with pytest.raises(MotionPlanningError,match='no bounded monotone cargo departure'):
        solver.initial_escape_key(env,diagnostics=details)
    assert details['status']=='no_verified_escape'
    assert 0<len(details['attempts'])<=6
    assert not any(item['success'] for item in details['attempts'])
    np.testing.assert_array_equal(env._backend.sim.data.qpos,before)


def test_no_supported_cargo_does_not_create_ik_or_change_the_touch_planning_path():
    env,solver,ik=_translation_env();env._motion_setpoint._grip_closing=False
    def forbidden(*args):raise AssertionError('no-cargo branch constructed IK')
    solver._ik=forbidden
    assert solver.initial_escape_key(env) is None


def test_complete_carry_rejection_advances_to_the_next_departure():
    from vifbench.motion.escape import plan_with_initial_escape
    from vifbench.motion import KeyPose, MotionPlan
    from unittest.mock import patch
    calls=[]
    payload=SimpleNamespace(geom_ids=(1,))
    ik=SimpleNamespace(set_payloads=lambda p:None,current_q=lambda:np.zeros(7),
        forward=lambda q:(np.zeros(3),np.eye(3)),payload_geoms={1},self_geoms=set(),
        initial_buffer_gaps=lambda *a,**kw:{(1,2):(.006,.01)})
    continuation=KeyPose([.2,0.,.1])
    accepted=MotionPlan([])
    def plan(env, keys, **kwargs):
        calls.append(keys)
        assert keys[-1] is continuation and not keys[0].stop
        if len(calls)==1:raise MotionPlanningError('full spline rejects first departure')
        return accepted
    solver=SimpleNamespace(_ik=lambda *a:ik,collision_margin=.01,plan=plan)
    with patch('vifbench.motion.payload.planning_payloads',return_value=(payload,)),\
         patch('vifbench.motion.escape.translated_gap_gradients',return_value=np.array([[-1.,0.,0.]])),\
         patch('vifbench.motion.escape.escape_candidates',return_value=[np.array([-.004,0.,.025]),np.array([-.006,0.,.015])]):
        result=plan_with_initial_escape(solver,object(),[continuation])
    assert result is accepted and len(calls)==2


def test_departure_public_limit_keeps_headroom_inside_the40mm_recovery_budget():
    env,solver,ik=_translation_env()
    with pytest.raises(ValueError,match='35mm'):
        solver.initial_escape_key(env,maximum_distance=.04)


def test_no_cargo_complete_carry_keeps_the_original_planning_call():
    from unittest.mock import patch
    from vifbench.motion.escape import plan_with_initial_escape
    from vifbench.motion import KeyPose, MotionPlan
    env=object();keys=[KeyPose([.1,0.,.2])];expected=MotionPlan([]);calls=[]
    solver=SimpleNamespace(plan=lambda *a,**kw:(calls.append((a,kw)) or expected))
    with patch('vifbench.motion.payload.planning_payloads',return_value=()):
        assert plan_with_initial_escape(solver,env,keys) is expected
    assert calls==[((env,keys),{})]


def test_native_complete_departure_selection_and_trajectory_are_repeatable():
    from vifbench.motion import KeyPose
    env,solver,ik=_translation_env()
    keys=[KeyPose([-.03,0.,.75],np.eye(3),stop=True)]
    first=solver.plan_with_initial_escape(env,keys)
    second=solver.plan_with_initial_escape(env,keys)
    np.testing.assert_array_equal(np.array([sample.q for sample in first.samples]),
                                  np.array([sample.q for sample in second.samples]))
    assert first.diagnostics['initial_buffer_escape_verified']


def _accounting_fixture(monkeypatch):
    from vifbench.motion import MotionPlan
    from vifbench.motion import escape
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(escape.time,'perf_counter',lambda:clock.now)
    env=SimpleNamespace(_motion_failed_plans=[])
    ik=SimpleNamespace(set_payloads=lambda p:None,current_q=lambda:np.zeros(7),
        forward=lambda q:(np.zeros(3),np.eye(3)),payload_geoms={1},self_geoms=set(),
        initial_buffer_gaps=lambda *a,**kw:{(1,2):(.006,.01)})
    solver=SimpleNamespace(_ik=lambda *a:ik,collision_margin=.01)
    monkeypatch.setattr('vifbench.motion.payload.planning_payloads',lambda *a:(object(),))
    def gradients(*a):
        clock.now+=2.
        return np.array([[-1.,0.,0.]])
    monkeypatch.setattr(escape,'translated_gap_gradients',gradients)
    monkeypatch.setattr(escape,'escape_candidates',lambda *a:[np.array([-.004,0.,.025]),np.array([-.006,0.,.015])])
    return env,solver,clock


def test_search_cost_charges_gradient_overhead_once_with_a_failed_candidate(monkeypatch):
    import json
    from vifbench.motion import MotionPlan
    from vifbench.motion.escape import plan_with_initial_escape
    env,solver,clock=_accounting_fixture(monkeypatch);calls=[];details={}
    def plan(*a,**kw):
        calls.append(1)
        if len(calls)==1:
            clock.now+=3.
            env._motion_failed_plans.append({'planning_seconds':3.})
            raise MotionPlanningError('first candidate',diagnostics={'planning_seconds':3.})
        clock.now+=5.
        return MotionPlan([],diagnostics={'planning_seconds':5.})
    solver.plan=plan
    result=plan_with_initial_escape(solver,env,[],diagnostics=details)
    assert result.diagnostics['planning_seconds']==7.
    assert result.diagnostics['initial_escape_search_overhead_seconds']==2.
    assert result.diagnostics['initial_escape_search_total_seconds']==10.
    assert sum(x['planning_seconds'] for x in env._motion_failed_plans)+result.diagnostics['planning_seconds']==10.
    assert details['attempts'][-1]['diagnostics']['planning_seconds']==5.
    json.dumps(details);json.dumps(result.diagnostics)


def test_standalone_verified_proposal_cost_reaches_evidence_without_execution(monkeypatch):
    from vifbench.motion import MotionPlan
    from vifbench.motion.escape import initial_escape_key
    from scripts.motion_solver_evidence import diagnostic_stats, final_tracking
    env, solver, clock = _accounting_fixture(monkeypatch)
    def plan(*args, **kwargs):
        clock.now += 5.
        return MotionPlan([], diagnostics={"planning_seconds": 5.})
    solver.plan = plan
    key = initial_escape_key(solver, env)
    assert key is not None
    rows = diagnostic_stats(env)
    assert len(rows) == 1
    assert rows[0]["planning_seconds"] == 7.
    assert rows[0]["proposal_only"] and rows[0]["executed_steps"] == 0
    assert rows[0]["evidence_status"] == "verified_proposal"
    assert final_tracking(env, {}) is None


def test_gradient_programming_error_records_only_overhead_and_keeps_error_identity(monkeypatch):
    from vifbench.motion import escape
    env,solver,clock=_accounting_fixture(monkeypatch);error=ValueError('native gradient failed')
    def fail(*a):
        clock.now+=2.
        raise error
    monkeypatch.setattr(escape,'translated_gap_gradients',fail)
    with pytest.raises(ValueError) as caught:
        escape.plan_with_initial_escape(solver,env,[])
    assert caught.value is error
    assert len(env._motion_failed_plans)==1
    assert env._motion_failed_plans[0]['initial_escape_overhead_marker']
    assert env._motion_failed_plans[0]['planning_seconds']==2.


def test_inner_programming_error_does_not_duplicate_prior_failed_plan_time(monkeypatch):
    from vifbench.motion.escape import plan_with_initial_escape
    env,solver,clock=_accounting_fixture(monkeypatch);error=TypeError('second plan invalid');calls=[]
    def plan(*a,**kw):
        calls.append(1);duration=3. if len(calls)==1 else 1.;clock.now+=duration
        env._motion_failed_plans.append({'planning_seconds':duration})
        if len(calls)==1:raise MotionPlanningError('first candidate',diagnostics={'planning_seconds':duration})
        raise error
    solver.plan=plan
    with pytest.raises(TypeError) as caught:
        plan_with_initial_escape(solver,env,[])
    assert caught.value is error
    assert [entry['planning_seconds'] for entry in env._motion_failed_plans]==[3.,1.,2.]

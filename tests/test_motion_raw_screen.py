"""Pre-projection checks route real collisions without rejecting virtual prefixes."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.motion import MotionSolver, MotionPlanningError, KeyPose


def path(s):
    q=np.zeros(7);q[0]=s
    return q


from scipy.interpolate import PPoly
_linear_coefficients=np.zeros((2,1,7));_linear_coefficients[0,0,0]=1.
path.cspl=PPoly(_linear_coefficients,[0.,1.])


def inverse_with_collision(left,right):
    calls=[]
    def clearance(q,*args,**kwargs):
        calls.append(float(q[0]))
        bad=left<=q[0]<=right
        return (not bad,.000277 if bad else .02,(1,2) if bad else None)
    return SimpleNamespace(clearance=clearance),calls


def test_raw_late_self_collision_is_witnessed_before_projection():
    ik,calls=inverse_with_collision(.48,.52)
    diagnostics={'collision_checks':0,'cargo_reference_bridge':{'status':'origin_proposal_only'}}
    failure=MotionSolver()._raw_path_failure(ik,path,np.array([0.,1.]),[()],[False],{},diagnostics)
    assert failure is not None and failure[2]==(1,2)
    assert .48<=diagnostics['raw_failed_path_parameter']<=.52
    assert diagnostics['raw_possible_prefix_samples_skipped']>0


def test_raw_screen_does_not_reject_a_prefix_that_will_be_replaced():
    ik,calls=inverse_with_collision(.01,.02)
    diagnostics={'collision_checks':0,'cargo_reference_bridge':{'status':'origin_proposal_only'}}
    failure=MotionSolver()._raw_path_failure(ik,path,np.array([0.,1.]),[()],[False],{},diagnostics)
    assert failure is None
    assert diagnostics['raw_possible_prefix_samples_skipped']>0
    assert not any(.01<=value<=.02 for value in calls)
    assert calls  # The retained late path is still screened.


def test_ordinary_motion_has_no_bootstrap_prefix_exception():
    ik,calls=inverse_with_collision(.01,.02)
    diagnostics={'collision_checks':0}
    assert MotionSolver()._raw_path_failure(ik,path,np.array([0.,1.]),[()],[False],{},diagnostics) is not None


def test_locked_contact_line_cannot_be_bent_to_hide_a_raw_collision():
    with pytest.raises(MotionPlanningError,match='contact approach collision'):
        MotionSolver()._insert_visible_clearance_via(object(),[np.zeros(7),np.ones(7)],
            [()],[True],[True],[None],[None],0,{}, {'ik_calls':0,'via_configurations':0})


def test_continuous_prefix_exit_survives_an_unsampled_return_into_box():
    from scipy.interpolate import PPoly
    # A short quartic bump exits and returns before a17-point global grid sees it.
    c=np.zeros((5,2,7)); width=.04
    c[:,0,0]=np.array([1.,-2*width,width**2,0.,0.])*20000000.
    spline=PPoly(c,[0.,width,1.])
    candidate=lambda s:spline(s)
    candidate.cspl=spline
    d={'cargo_reference_bridge':{'status':'origin_proposal_only'}}
    end=MotionSolver()._possible_replaced_prefix_end(candidate,np.array([0.,1.]),d)
    assert 0.<end<.02
    assert np.max(np.abs(candidate(.02)))>1.
    assert np.max(np.abs(candidate(.0625)))==0.


def test_prefix_inverse_failure_is_only_a_proposal_until_final_certification(monkeypatch):
    import toppra
    from vifbench.motion import IKError
    solver=MotionSolver()
    qs=[np.zeros(7),np.array([.1,0,0,0,0,0,0])]
    ss=np.array([0.,1.]);source=toppra.SplineInterpolator(ss,np.asarray(qs),bc_type='clamped')
    ik=SimpleNamespace(forward=lambda q:(np.asarray(q)[:3],np.eye(3)))
    def inverse(ik,p,r,seed,d):
        if 0.<p[0]<.035:
            raise IKError('unexecuted prefix pose self constraint')
        q=np.zeros(7);q[:3]=p
        return SimpleNamespace(q=q)
    monkeypatch.setattr(solver,'_public_inverse',inverse)
    diagnostics={'cargo_reference_bridge':{'status':'origin_proposal_only'}}
    result=solver._project_public_path(ik,qs,ss,source,[()],[False],[False],[None],[None],diagnostics)
    assert len(result[0])>2
    assert diagnostics['replaceable_prefix_inverse_failures']>0
    assert diagnostics['cargo_reference_bridge']['status']=='origin_proposal_only'


def test_projection_budget_checked_before_first_inverse(monkeypatch):
    import toppra
    solver=MotionSolver();qs=[np.zeros(7),np.ones(7)*100.]
    ss=np.array([0.,1.]);source=toppra.SplineInterpolator(ss,np.asarray(qs),bc_type='clamped')
    def forbidden(*args):raise AssertionError('budget must stop before geometry or IK')
    ik=SimpleNamespace(forward=forbidden)
    monkeypatch.setattr(solver,'_public_inverse',forbidden)
    with pytest.raises(MotionPlanningError,match='knot budget before IK'):
        solver._project_public_path(ik,qs,ss,source,[()],[False],[False],[None],[None],{})


def test_retained_composite_witness_retries_original_coarse_keys(monkeypatch):
    from vifbench.motion.solver import _VisibleContinuationRetry
    solver=MotionSolver(max_replans=1);calls=[]
    coarse=([np.zeros(7),np.ones(7)],[()],[False],[False],[None],[None])
    def candidate(ik,qs,policies,lines,d,**kwargs):
        calls.append(len(qs))
        if len(calls)==1:
            raise _VisibleContinuationRetry(coarse,0,(0,.0002,(1,2)),{})
        return ['verified']
    def insert(ik,qs,policies,locked,contacts,lines,rotations,edge,floors,d):
        assert edge==0 and len(qs)==2
        qs.insert(1,np.full(7,.5));d['visible_clearance_vias']=1
    monkeypatch.setattr(solver,'_trajectory_candidate',candidate)
    monkeypatch.setattr(solver,'_insert_visible_clearance_via',insert)
    ik=SimpleNamespace(model=SimpleNamespace(geom=lambda g:SimpleNamespace(name=str(g))))
    d={'collision_failures':0}
    assert solver._trajectory(ik,coarse[0],coarse[1],coarse[2],d,aux=1.)==['verified']
    assert calls==[2,3] and d['composite_continuation_replans']==1
    assert '_visible_replan_limit_count' not in d


def test_visible_via_pool_prefers_raw_curve_over_first_valid_endpoint(monkeypatch):
    solver=MotionSolver();qs=[np.zeros(7),np.array([.1,0,0,0,0,0,0])]
    ik=SimpleNamespace(forward=lambda q:(np.asarray(q)[:3],np.eye(3)),
        collision_pair_caps=lambda *a,**kw:{},payload_geoms=(),self_geoms=())
    def proposal(ik,p,r,seed,d,**kwargs):
        q=np.zeros(7);q[:3]=p
        return q
    def score(ik,proposed,*args):
        return (abs(proposed[1][2]-.05),1,1.)
    monkeypatch.setattr(solver,'_scene_public_proposal',proposal)
    monkeypatch.setattr(solver,'_raw_curve_deficit',score)
    d={'ik_calls':0,'via_configurations':0}
    solver._insert_visible_clearance_via(ik,qs,[()],[False],[False],[None],[None],0,{},d)
    assert qs[1][2]==pytest.approx(.05)
    assert 6<=d['clearance_via_attempts']<=14 and d['selected_visible_via_raw_score'][0]==0.


def test_boundary_failure_keeps_the_incoming_policy_edge():
    assert MotionSolver._coarse_edge_for_interval(np.array([0.,.5,1.]),.4,.5)==0
    assert MotionSolver._coarse_edge_for_interval(np.array([0.,.5,1.]),.5,.6)==1


def test_retained_retry_preserves_stricter_duplicate_terminal_policy(monkeypatch):
    from vifbench.motion.solver import _VisibleContinuationRetry
    solver=MotionSolver(max_replans=1);calls=[]
    coarse=([np.zeros(7),np.ones(7)],[(1,2)],[False],[True],[None],[None])
    def candidate(ik,qs,policies,lines,d,**kwargs):
        calls.append(len(qs))
        if len(calls)==1:
            raise _VisibleContinuationRetry(coarse,0,(0,.0002,(1,2)),{},[((),False)])
        assert np.array_equal(qs[-1],qs[-2])
        assert policies[-1]==() and kwargs['contacts'][-1] is False
        assert policies[-2]==(1,2) and kwargs['contacts'][-2] is True
        return ['verified']
    def insert(ik,qs,policies,locked,contacts,lines,rotations,edge,floors,d):
        qs.insert(1,np.full(7,.5));policies.insert(0,policies[0]);locked.insert(0,False)
        contacts.insert(0,True);lines.insert(0,None);rotations.insert(0,None)
    monkeypatch.setattr(solver,'_trajectory_candidate',candidate)
    monkeypatch.setattr(solver,'_insert_visible_clearance_via',insert)
    ik=SimpleNamespace(model=SimpleNamespace(geom=lambda g:SimpleNamespace(name=str(g))))
    assert solver._trajectory(ik,coarse[0],coarse[1],coarse[2],{'collision_failures':0},aux=1.)==['verified']
    assert calls==[2,4]


def test_task_vertex_inside_possible_prefix_is_deferred_not_counted(monkeypatch):
    import toppra
    from vifbench.motion import KeyPose, IKError
    solver=MotionSolver();qs=[np.zeros(7),np.array([.1,0,0,0,0,0,0])]
    ss=np.array([0.,1.]);source=toppra.SplineInterpolator(ss,np.asarray(qs),bc_type='clamped')
    ik=SimpleNamespace(forward=lambda q:(np.asarray(q)[:3],np.eye(3)))
    def failing(*args):raise IKError('virtual source is not an executable inverse')
    monkeypatch.setattr(solver,'_public_inverse',failing)
    d={'cargo_reference_bridge':{'status':'origin_proposal_only'}}
    solver._verify_task_pose_vertices(ik,qs,ss,source,[KeyPose(np.zeros(3))],d)
    assert d['task_pose_visits_deferred_to_physical_bridge']==1
    assert d['cargo_reference_bridge']['status']=='origin_proposal_only'
    # Without a physical replacement, that same failure must remain fatal.
    with pytest.raises(IKError):
        solver._verify_task_pose_vertices(ik,qs,ss,source,[KeyPose(np.zeros(3))],{})


@pytest.mark.parametrize('keys', [[object()], [KeyPose([0.,0.,0.]), object()]])
def test_all_key_types_are_rejected_before_environment_access(keys):
    class NoEnvironmentAccess:
        def __getattr__(self, name):
            raise AssertionError(f"invalidkeys must not accessenv.{name}")
    with pytest.raises(TypeError, match='KeyPose'):
        MotionSolver().plan(NoEnvironmentAccess(), keys)


def test_visible_pool_retains_raised_routes_and_adds_lower_center_and_both_lateral_routes():
    a=np.array([-.2,-.15,.93]);b=np.array([-.177,.135,.93])
    midpoint=(a+b)/2
    pool=MotionSolver._visible_via_positions(a,b)
    assert len(pool)<=14
    np.testing.assert_allclose(pool[0],midpoint+[0,0,.03])
    assert any(np.array_equal(v[:2],np.zeros(2)) and v[2]==midpoint[2] for v in pool)
    chord=b[:2]-a[:2];side=np.array([-chord[1],chord[0]])/np.linalg.norm(chord)
    assert any(np.dot(v[:2]-midpoint[:2],side)>.049 for v in pool)
    assert any(np.dot(v[:2]-midpoint[:2],side)<-.049 for v in pool)
    assert all(np.isfinite(v).all() for v in pool)

"""Topology and leakage regressions for / fixed-end ."""
import copy
import numpy as np
import pytest
from vifbench.core.oracle import OracleIncompletableError
from vifbench.families.wandwork import generate_test_case
from vifbench.families.wandwork.grammar import TYPE_MODES,route_word,key,units
from vifbench.families.wandwork.split import allocation,SEED_RANGES
from vifbench.families.wandwork.topology import crossing_word,classify,encounters
from vifbench.families.wandwork.path import HEIGHT
from vifbench.families.wandwork.paths_v2 import START,END,_local,smooth_path
from vifbench.families.wandwork.route_eval import evaluate_route_path,evaluate_route_rollout,cut_system_valid
from vifbench.families.wandwork.evaluator import evaluate_path

@pytest.mark.parametrize('mission_type',['circling','route'])
def test_two_finite_allocations_are_disjoint_and_heldout(mission_type):
    pool=allocation(mission_type)
    train=[m for row in pool['train'] for m in row['missions']]
    unseen=[m for row in pool['unseen_combinations'] for m in row['missions']]
    assert (len(set(map(key,train)))==1800 if mission_type=='circling' else len(train)==1800 and len(set(map(key,train)))<1800)
    assert len(set(map(key,unseen)))==150
    assert not set(map(key,train))&set(map(key,unseen))
    assert not any(units(m) for m in train+unseen)
    assert all(units(m) for row in pool['heldout_mission'] for m in row['missions'])
    assert set(a for m in train for _,a in m)==set(TYPE_MODES[mission_type])

@pytest.mark.parametrize('mission_type',['circling','route'])
@pytest.mark.parametrize('split',list(SEED_RANGES))
def test_types_reproduce_and_have_separate_scene_identity(mission_type,split):
    seed=SEED_RANGES[split][0]
    a=generate_test_case(seed,split=split,mission_type=mission_type)
    assert a.canonical_json()==generate_test_case(seed,split=split,mission_type=mission_type).canonical_json()
    a.validate();assert a.k==3
    assert all(t.mission['mission_type']==mission_type for t in a.tasks)
    if mission_type=='route':
        assert all(t.mission['protocol']=='wandwork.path_topology.v1' for t in a.tasks)
        assert not a.test_scene.table['start_marker_visible']
        assert a.test_scene.table['holder_protocol']=='opposite_ends_brass_to_ceramic.v2'
    centers={s['id']:p['xy'] for s,p in a.test_scene.parts}
    if mission_type=='route':assert cut_system_valid(centers)

@pytest.mark.parametrize('action',['A','C','W','C2','W2'])
def test_disk_winding_counts_whole_loops_and_rejects_half(action):
    c=np.array([.14,.07]);xy=_local(c,action,np.random.default_rng(7))
    tip=np.c_[xy,np.full(len(xy),HEIGHT)]
    visits=encounters(tip,c);assert len(visits)==1
    assert classify(visits[0][2],c)==action
    theta=np.linspace(0,np.pi,80)
    half=np.c_[c+.047*np.c_[np.cos(theta),np.sin(theta)],np.full(80,HEIGHT)]
    assert classify(half,c) is None

@pytest.mark.parametrize('mission_type',['circling','route'])
def test_seeded_guides_have_bounded_curvature_and_are_topologically_exclusive(mission_type):
    case=generate_test_case(10000,mission_type=mission_type)
    centers={s['id']:np.array(p['xy']) for s,p in case.test_scene.parts}
    for t in case.tasks:
        xy,meta=smooth_path(t.mission['route'],centers,13,mission_type=mission_type)
        tip=np.c_[xy,meta['heights']]
        assert meta['maximum_curvature_per_m']<=120.
        evaluate=(lambda task:evaluate_route_rollout(tip,centers,route_word(task.mission['route'],centers))[0]) if mission_type=='route' else (lambda task:evaluate_path(tip,centers,task.mission['route'])[0])
        assert [evaluate(other) for other in case.tasks]==[other is t for other in case.tasks]
        if mission_type=='route':
            bad=tip.copy();near=np.linalg.norm(bad[:,:2]-END,axis=1)<.020;bad[near,0]-=.030
            assert not evaluate_route_rollout(bad,centers,route_word(t.mission['route'],centers))[0]
            assert meta['continuity']=='C2'
            assert meta['spline_degree']>=3
            assert meta['max_3d_curvature_per_m']<=120.


def test_word_retains_noncommuting_loop_order_and_cancels_inverse_pairs():
    centers={'r0':np.array([-.10,.08]),'r1':np.array([.10,.08])}
    # Hand-built path crosses the two disjoint upward cuts in known order.
    xy=np.array([[-.15,0],[-.15,.12],[-.05,.12],[-.05,0],[.05,0],[.05,.12],[.15,.12],[.15,0]])
    assert crossing_word(xy,centers,outward=True)==[('r0',1),('r1',1)]
    assert crossing_word(xy[::-1],centers,outward=True)==[('r1',-1),('r0',-1)]
    assert crossing_word(np.vstack([xy,xy[::-1]]),centers,outward=True)==[]
    assert route_word([('r0','U'),('r1','D')],centers)==(('r0',-1),)


@pytest.mark.parametrize('degrees',[180,250,330,610,690])
def test_incomplete_revolutions_cannot_use_the_boundary_closure_as_a_shortcut(degrees):
    theta=np.linspace(0,np.deg2rad(degrees),400)
    points=np.c_[.047*np.cos(theta),.047*np.sin(theta),np.full(len(theta),HEIGHT)]
    assert classify(points,np.zeros(2)) is None


def test_whole_route_endpoints_cannot_be_replaced_by_intermediate_holder_visits():
    centers={'r0':np.array([0.,.10])}
    xy=np.array([START,END])
    assert evaluate_route_rollout(np.c_[xy,np.full(2,HEIGHT)],centers,())[0]
    # Intermediate visits never erase the route's true beginning or end.
    xy=np.array([START+[.012,0],START,END,END+[-.012,0]])
    assert not evaluate_route_rollout(np.c_[xy,np.full(4,HEIGHT)],centers,())[0]


def test_generator_sampler_honors_the_type_and_rejects_route_multimodal(monkeypatch):
    from vifbench.families.wandwork.generator import WandworkGenerator
    monkeypatch.setenv('VIF_WANDWORK_MISSION_TYPE','route')
    case=WandworkGenerator().sample_test_case(np.random.default_rng(1))
    assert case.tasks[0].mission['mission_type']=='route'
    with pytest.raises(ValueError):WandworkGenerator('a1.b1.c4a.d5')


def test_full_and_multimodal_circling_have_no_pooled_train_unseen_leak():
    from vifbench.families.wandwork.split import multimodal_allocation
    full=allocation('circling');mm=multimodal_allocation()
    def ids(rows):return {key([(i,a) for i in order]) for r in rows for a in r['actions'] for order in r['orders']}
    trained={key(m) for r in full['train'] for m in r['missions']}|ids(mm['train'])
    unseen={key(m) for r in full['unseen_combinations'] for m in r['missions']}|ids(mm['unseen_combinations'])
    assert not trained&unseen


def test_holder_clearance_profile_derivatives_and_height_cap():
    from vifbench.families.wandwork.paths_v2 import holder_clearance,holder_clearance_derivatives
    from vifbench.families.wandwork.path import HOLDER
    t=np.linspace(-.1,.1,50);xy=HOLDER+np.c_[t,.4*t*t]
    v=np.c_[np.ones(len(t)),.8*t];a=np.c_[np.zeros(len(t)),np.full(len(t),.8)]
    h,dh,d2h=holder_clearance_derivatives(xy,v,a)
    eps=1e-5
    plus=holder_clearance(HOLDER+np.c_[t+eps,.4*(t+eps)**2])
    minus=holder_clearance(HOLDER+np.c_[t-eps,.4*(t-eps)**2])
    np.testing.assert_allclose(dh,(plus-minus)/(2*eps),atol=1e-6)
    np.testing.assert_allclose(d2h,(plus-2*h+minus)/eps**2,atol=1e-4)
    assert np.max(.058+h)<.095
    assert holder_clearance(HOLDER)==.030


def test_a_complete_loop_and_its_inverse_do_not_masquerade_as_an_approach():
    theta=np.r_[np.linspace(0,2*np.pi,160),np.linspace(2*np.pi,0,160)]
    points=np.c_[.047*np.cos(theta),.047*np.sin(theta),np.full(len(theta),HEIGHT)]
    assert classify(points,np.zeros(2)) is None


def _native_route_record(*,extra_wrap=False):
    from tests.test_wandwork_path_topology import native_record
    trajectory,final,task=native_record()
    if extra_wrap:
        from vifbench.families.wandwork.path import to_world
        from vifbench.families.wandwork.holders import holder_rotations,SUPPORT_OFFSET_M
        axis=holder_rotations('route')[0][:,2]
        theta=np.linspace(0,2*np.pi,241)
        circle=np.c_[np.array([.13,0.])+.067*np.c_[np.cos(theta),np.sin(theta)],np.full(len(theta),.058)]
        for row,point in zip(trajectory.tool_extra['wandwork_native'][200:441],to_world(circle)):
            row['tip_world']=point.tolist();row['shaft_support_world']=(point+axis*SUPPORT_OFFSET_M).tolist()
    return trajectory,final,task


def test_route_native_scoring_accepts_side_paths_with_no_stone_lights():
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    trajectory,final,task=_native_route_record()
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert verdict.success,verdict.notes


def test_one_pad_lifting_for_a_contact_sample_is_not_a_drop():
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    trajectory,final,task=_native_route_record(extra_wrap=False)
    assert WandworkEvaluator().score(trajectory,final,task).success
    samples=trajectory.tool_extra['wandwork_native']
    samples[100]['held']=False;samples[100]['released']=False
    assert WandworkEvaluator().score(trajectory,final,task).success


@pytest.mark.parametrize('attack',['wrong_side','extra_wrap','returned_to_start','never_seated','dropped','occupied_start','spoofed_dock'])
def test_route_holder_native_adversaries_fail(attack):
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    from vifbench.families.wandwork.path import to_world
    trajectory,final,task=_native_route_record(extra_wrap=attack=='extra_wrap')
    samples=trajectory.tool_extra['wandwork_native']
    if attack=='wrong_side':
        for row in samples[:10]:row['tip_world']=final['dock_world']
    elif attack=='returned_to_start':
        for row in samples[-325:]:row['tip_world']=final['start_dock_world']
    elif attack=='never_seated':
        for row in samples[-325:]:row['tip_world']=to_world([*END,HEIGHT]).tolist()
    elif attack=='dropped':
        for row in samples[100:150]:row['held']=False;row['released']=True
    elif attack=='occupied_start':final['start_holder_empty']=False
    elif attack=='spoofed_dock':
        for row in samples[-325:]:row['tip_world']=to_world([*END,.032]).tolist()
        final['dock_world']=to_world([*END,.032]).tolist()
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert not verdict.success,(attack,verdict.notes)


def test_completed_loop_accepts_different_exit_shoulders():
    theta=np.linspace(0,np.deg2rad(490),400)
    p=np.c_[.047*np.cos(theta),.047*np.sin(theta),np.full(len(theta),HEIGHT)]
    assert classify(p,np.zeros(2))=='C'


def test_two_point_approach_is_invariant_to_collinear_resampling():
    c=np.zeros(2)
    for xy in (np.array([[-.10,.05],[.10,.05]]),np.array([[-.10,.05],[0,.05],[.10,.05]])):
        p=np.c_[xy,np.full(len(xy),HEIGHT)]
        assert classify(encounters(p,c)[0][2],c)=='A'


def test_route_holder_revisits_do_not_change_the_whole_path_homotopy_rule():
    c=np.array([0.,.08]);theta=np.linspace(-np.pi/2,3*np.pi/2,150)
    circle=c+.05*np.c_[np.cos(theta),np.sin(theta)]
    xy=np.vstack([START,END,circle,END])
    p=np.c_[xy,np.full(len(xy),HEIGHT)]
    assert not evaluate_route_rollout(p,{'r0':c},(('r0',-1),))[0]
    # A later workspace violation cannot be discarded after a destination visit.
    xy=np.vstack([START,circle,END,[.20,0],[.065,-.15]])
    p=np.c_[xy,np.full(len(xy),HEIGHT)];p[-2,2]=.20;p[-1,2]=.022
    assert not evaluate_route_rollout(p,{'r0':c},(('r0',-1),))[0]


def test_oracle_adapter_propagates_its_explicit_seed(monkeypatch):
    from vifbench.eval.reference import OracleAdapter
    import vifbench.families.wandwork as family
    observed=[]
    class Oracle:
        def __init__(self,seed=0):observed.append(seed)
        def run(self,env,task):pass
    monkeypatch.setattr(family,'WandworkOracle',Oracle)
    adapter=OracleAdapter();adapter.set_rollout_seed(7)
    adapter._bind_rollout(generate_test_case(10000),0,'robot');adapter.plan({},None)
    assert observed==[7]


def test_training_replay_preserves_recorded_length_without_changing_eval_budget(monkeypatch):
    from vifbench.eval import runner
    from vifbench.envs.tabletop import Trajectory
    from vifbench.families.wandwork.evaluator import Evaluation
    case=generate_test_case(10000);binding={'model_xml_sha256':'model','external_asset_sha256':{'mesh':'hash'}}
    class Env:
        model_xml_sha256='model';asset_bindings={'mesh':'hash'}
        def __init__(self):self.trajectory=Trajectory()
        def reset(self,scene):return self.policy_observation()
        def bind_task(self,task):self.task=task
        def policy_observation(self):return {'state':np.zeros(9)}
        def step(self,action):self.trajectory.actions.append(action)
        def state(self):return {'n':len(self.trajectory.actions)}
        def replay_admission_state(self):return {'n':len(self.trajectory.actions)}
        def close(self):pass
    class Judge:
        def score(self,*args):return Evaluation(True,1.)
    env=Env();monkeypatch.setattr(runner,'_env',lambda *a:env)
    monkeypatch.setattr(runner,'_family_components',lambda *a:(None,Judge,None))
    trajectory,final,_=runner.replay_recorded_wandwork_actions(case,0,np.zeros((17,7)),expected_model_binding=binding)
    assert env.task is case.tasks[0]
    assert len(trajectory.actions)==final['n']==17
    assert case.tasks[0].mission['step_budget']>17


def test_solver_route_samples_have_no_internal_marker_stops():
    from vifbench.families.wandwork.oracle import solver_samples
    xy=np.vstack([START,[.12,.05],END])
    sampled,stops=solver_samples(xy,np.full(len(xy),HEIGHT),'route')
    assert stops.dtype.kind=='b' and stops.shape==(len(sampled),)
    assert not stops.any()
    np.testing.assert_allclose(sampled[[0,-1],:2],np.vstack([START,END]),atol=1e-12)


def _component_visit(center,turns,start=0.):
    c=np.asarray(center,float)
    if turns==0:
        xy=c+np.array([[.08,0],[.047,0],[.049,.003],[.08,.003]])
    else:
        theta=np.linspace(start,start+turns*2*np.pi,801)
        xy=np.vstack([c+.08*np.array([np.cos(theta[0]),np.sin(theta[0])]),
                      c+.047*np.c_[np.cos(theta),np.sin(theta)],
                      c+.08*np.array([np.cos(theta[-1]),np.sin(theta[-1])])])
    return np.c_[xy,np.full(len(xy),HEIGHT)]








def _separate_components(centers,operations):
    pieces=[]
    for identity,turns in operations:
        part=_component_visit(centers[identity],turns)
        if pieces:
            old=pieces[-1][-1];new=part[0]
            pieces.append(np.array([[old[0],-.15,HEIGHT],[new[0],-.15,HEIGHT],new]))
        pieces.append(part)
    return np.vstack(pieces)


def test_turn_order_and_non_target_exclusion():
    # completed turns in time order; a turn round a stone outside the mission fails.
    centers={'r0':np.array([-.12,.05]),'r1':np.array([.12,.05])}
    u=np.linspace(-np.pi/2,3*np.pi/2,240)
    def ring(identity):return centers[identity]+.06*np.c_[np.cos(u),np.sin(u)]
    xy=np.vstack([ring('r0'),np.linspace(ring('r0')[-1],ring('r1')[0],60),ring('r1')])
    path=np.c_[xy,np.full(len(xy),HEIGHT)]
    assert evaluate_path(path,centers,[('r0','C'),('r1','C')],primitive=True)[0]
    assert not evaluate_path(path,centers,[('r1','C'),('r0','C')],primitive=True)[0]
    assert not evaluate_path(path,centers,[('r0','C')],primitive=True)[0]


def test_overlapping_disks_do_not_require_an_exit_before_the_next_first_entry():
    centers={'r0':np.zeros(2),'r1':np.array([.11,0])}
    theta=np.linspace(-np.pi/4,4*np.pi,1001)
    xy=np.vstack([.08*np.array([np.cos(theta[0]),np.sin(theta[0])]),
                  .04*np.c_[np.cos(theta),np.sin(theta)],
                  [[.065,0],[.04,0],[.04,-.1]]])
    p=np.c_[xy,np.full(len(xy),HEIGHT)]
    assert evaluate_path(p,centers,[('r0','C2'),('r1','A')],primitive=True)[0]


def test_route_scene_has_two_distinct_physical_holders_and_no_board_rings():
    import xml.etree.ElementTree as ET
    from vifbench.families.wandwork.geometry import build_xml
    from vifbench.families.wandwork.env import FINGERS
    from vifbench.families.wandwork.holders import ROUTE_START_HOLDER,ROUTE_END_HOLDER
    case=generate_test_case(20000,split='heldout_scene',mission_type='route')
    root=ET.fromstring(build_xml(case.test_scene,FINGERS))
    assert root.find(".//body[@name='wand_socket_start']") is not None
    assert root.find(".//body[@name='wand_socket_end']") is not None
    assert root.find(".//geom[@name='holder_start_floor']").get('type')=='cylinder'
    assert root.find(".//geom[@name='holder_end_floor']").get('type')=='box'
    for label in ('start','end'):
        floor=root.find(f".//geom[@name='holder_{label}_floor']")
        center=np.fromstring(floor.get('pos'),sep=' ')
        half_height=float(floor.get('size').split()[-1])
        assert center[2]+half_height<=-.007
    assert root.find(".//material[@name='wandwork_holder_brass']").get('specular')!=root.find(".//material[@name='wandwork_holder_ceramic']").get('specular')
    assert not any(g.get('name','').startswith(('route_start_','route_end_')) for g in root.iter('geom'))
    assert ROUTE_START_HOLDER[0]>0. and ROUTE_END_HOLDER[0]<0.
    assert np.linalg.norm(ROUTE_START_HOLDER-ROUTE_END_HOLDER)>.150
    assert np.linalg.norm(ROUTE_START_HOLDER-ROUTE_END_HOLDER)>.400
    single=generate_test_case(20000,split='heldout_scene',mission_type='circling')
    xml=ET.fromstring(build_xml(single.test_scene,FINGERS))
    assert xml.find(".//body[@name='wand_socket']") is not None
    assert xml.find(".//body[@name='wand_socket_end']") is None


def test_route_grasp_contact_can_change_while_still_supported_in_source():
    from vifbench.families.wandwork.evaluator import WandworkEvaluator,CONTACT_BLIP_SAMPLES
    trajectory,final,task=_native_route_record()
    samples=trajectory.tool_extra['wandwork_native']
    samples[4]['held']=True;samples[4]['released']=False
    samples[5]['held']=False;samples[5]['released']=False
    samples[6]['held']=True;samples[6]['released']=False
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert verdict.success,verdict.notes
    # Sustained unilateral contact after departure has no seat support.
    for row in samples[100:100+CONTACT_BLIP_SAMPLES+1]:
        row['held']=False;row['released']=False
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert not verdict.success


def test_lazy_route_observation_retains_its_destination_after_another_scene():
    from vifbench.families.wandwork.env import WandworkEnv
    from vifbench.families.wandwork.holders import dock_positions
    env=object.__new__(WandworkEnv)
    env.model=object();env.completed={};env._trail=[]
    env.data=type('Data',(),{'time':0.})()
    env.end_dock=dock_positions('route')[1]
    env.integration_state=lambda:np.array([0.])
    env._contact_sides=lambda name:[]
    env._control_state_vector=lambda:np.zeros(9)
    env.action_contract=lambda:{}
    env.command_memory=lambda:{}
    env._render_wandwork=lambda model,physics,done,trail,time,released,dock_world,crystal_lit=False:np.array(dock_world)
    observation=env.policy_observation()
    expected=env.end_dock.copy()
    env.end_dock=dock_positions('circling')[1]
    np.testing.assert_array_equal(np.asarray(observation['image']),expected)


def test_route_holder_brackets_do_not_intersect_any_stone_collar():
    import xml.etree.ElementTree as ET
    from vifbench.families.wandwork.geometry import build_xml
    from vifbench.families.wandwork.generator import make_scene
    from vifbench.families.wandwork.env import FINGERS
    from vifbench.families.wandwork.templates import TRAIN_TEMPLATES,HELD_TEMPLATES
    from vifbench.families.wandwork.path import R_INNER
    for count in (3,4):
        for template in TRAIN_TEMPLATES+HELD_TEMPLATES:
            scene=make_scene(100,tuple('r'+str(i) for i in range(count)),template,mission_type='route')
            xml=ET.fromstring(build_xml(scene,FINGERS))
            for label in ('start','end'):
                bracket=xml.find(".//geom[@name='holder_"+label+"_bracket']")
                center=np.fromstring(bracket.get('pos'),sep=' ')[:2]
                half=np.fromstring(bracket.get('size'),sep=' ')[:2]
                for _,pose in scene.parts:
                    xy=np.asarray(pose['xy'])
                    closest=np.clip(xy,center-half,center+half)
                    assert np.linalg.norm(xy-closest)>R_INNER,(count,template,label,xy)


def test_route_tip_only_seating_does_not_hide_wrong_or_missing_shaft_pose():
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    trajectory,final,task=_native_route_record()
    for row in trajectory.tool_extra['wandwork_native']:
        if row['time']>=final['timestamp']-.5-1e-9:
            row['shaft_support_world'][0]+=.020
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert not verdict.success and verdict.violations['unseated']==1
    trajectory,final,task=_native_route_record()
    for row in trajectory.tool_extra['wandwork_native']:row.pop('shaft_support_world')
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert not verdict.success


def test_route_shaft_support_survives_saved_array_reconstruction():
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    from vifbench.families.wandwork.gates import trajectory_from_arrays
    trajectory,final,task=_native_route_record()
    rows=trajectory.tool_extra['wandwork_native'];count=len(trajectory.actions)
    import json
    from vifbench.families.wandwork.holders import ROUTE_NATIVE_LEDGER_SCHEMA,route_ledger_geometry
    arrays={'native_ledger_schema':np.asarray(ROUTE_NATIVE_LEDGER_SCHEMA),'native_ledger_geometry_json':np.asarray(json.dumps(route_ledger_geometry(),sort_keys=True)),'actions':np.zeros((count,7)),'times':np.arange(1,count+1)*.05,
        'native_times':np.asarray([row['time'] for row in rows]),'native_tip':np.asarray([row['tip_world'] for row in rows]),
        'native_shaft_support':np.asarray([row['shaft_support_world'] for row in rows]),
        'native_wand_quaternion':np.asarray([row['wand_quaternion_wxyz'] for row in rows]),
        'native_wand_free_velocity':np.asarray([row['wand_free_velocity'] for row in rows]),
        'native_held':np.asarray([row['held'] for row in rows]),'native_released':np.asarray([row['released'] for row in rows]),
        'native_stone_motion':np.zeros(len(rows))}
    restored=trajectory_from_arrays(arrays)
    assert WandworkEvaluator().score(restored,final,task).success
    arrays['native_shaft_support'][-1,0]+=.020
    assert not WandworkEvaluator().score(trajectory_from_arrays(arrays),final,task).success


def test_old_route_ledger_is_explicitly_incompatible_with_pose_grading():
    from vifbench.families.wandwork.gates import require_route_ledger
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    with pytest.raises(ValueError,match='incompatible route native ledger'):
        require_route_ledger({'native_tip':np.zeros((251,3))})
    import json
    from vifbench.families.wandwork.holders import ROUTE_NATIVE_LEDGER_SCHEMA,route_ledger_geometry
    wrong_geometry=route_ledger_geometry();wrong_geometry['support_offset_m']+=.001
    with pytest.raises(ValueError,match='incompatible route native ledger geometry'):
        require_route_ledger({'native_ledger_schema':np.asarray(ROUTE_NATIVE_LEDGER_SCHEMA),
            'native_ledger_geometry_json':np.asarray(json.dumps(wrong_geometry)),
            'native_shaft_support':np.zeros((251,3))})
    trajectory,final,task=_native_route_record()
    trajectory.tool_extra.pop('wandwork_native_schema')
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert not verdict.success and verdict.violations['incompatible_native_schema']==1


def test_circling_holder_zone_does_not_relax_horizontal_workspace():
    from vifbench.families.wandwork.evaluator import board_envelope
    assert not board_envelope(np.array([[.065,-.190,.058],[.065,-.189,.058]]),'circling')[0]


@pytest.mark.parametrize('attack',['source_shaft','rocking','angular_velocity'])
def test_route_rest_and_source_pose_are_checked_from_native_samples(attack):
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    trajectory,final,task=_native_route_record()
    rows=trajectory.tool_extra['wandwork_native']
    if attack=='source_shaft':
        from scipy.spatial.transform import Rotation
        rotated=Rotation.from_rotvec([0,.5,0])*Rotation.from_quat(np.roll(rows[0]['wand_quaternion_wxyz'],-1))
        xyzw=rotated.as_quat()
        rows[0]['wand_quaternion_wxyz']=np.r_[xyzw[3],xyzw[:3]].tolist()
        rows[0]['shaft_support_world']=(np.asarray(rows[0]['tip_world'])+rotated.as_matrix()[:,2]*.070).tolist()
    elif attack=='rocking':
        from scipy.spatial.transform import Rotation
        for j,row in enumerate(rows):
            if row['time']<final['timestamp']-.5:continue
            xyzw=np.roll(row['wand_quaternion_wxyz'],-1)
            rotated=Rotation.from_rotvec([.02*np.sin(j*.2),0,0])*Rotation.from_quat(xyzw)
            quaternion=rotated.as_quat()
            row['wand_quaternion_wxyz']=np.r_[quaternion[3],quaternion[:3]].tolist()
            row['shaft_support_world']=(np.asarray(row['tip_world'])+rotated.as_matrix()[:,2]*.070).tolist()
    else:
        rows[-1]['wand_free_velocity'][3]=.101
    assert not WandworkEvaluator().score(trajectory,final,task).success


@pytest.mark.parametrize('kind',['non_boolean','extra_contact','short_tip'])
def test_saved_contact_reconstruction_rejects_malformed_arrays(kind):
    from vifbench.families.wandwork.gates import trajectory_from_arrays
    arrays={'actions':np.zeros((1,7)),'times':np.array([.05]),'native_times':np.arange(26)*.002,
            'native_tip':np.zeros((26,3)),'native_held':np.ones(26,bool),
            'native_released':np.zeros(26,bool),'native_stone_motion':np.zeros(26)}
    if kind=='non_boolean':arrays['native_held']=np.full(26,np.nan)
    elif kind=='extra_contact':arrays['native_released']=np.zeros(27,bool)
    else:arrays['native_tip']=np.zeros((25,3))
    with pytest.raises(ValueError,match='malformed retained'):
        trajectory_from_arrays(arrays)


@pytest.mark.xfail(strict=False,raises=OracleIncompletableError,reason='circling planner admission is below target; open until the judge is decided')
@pytest.mark.parametrize('seed',[30000,30002])
def test_approach_guides_keep_entry_margin_on_retained_mm_misses(seed):
    case=generate_test_case(seed,'a1.b1.c4a.d5',split='unseen_combinations',mission_type='circling')
    route=case.tasks[0].mission['route']
    centers={spec['id']:np.asarray(pose['xy']) for spec,pose in case.test_scene.parts}
    xy,meta=smooth_path(route,centers,int(case.test_scene.seed)*104729,mission_type='circling')
    for identity,action in route:
        if action=='A':assert np.min(np.linalg.norm(xy-centers[identity],axis=1))<=.055
    assert evaluate_path(np.c_[xy,meta['heights']],centers,route,primitive=True)[0]


def test_route_rest_reconstruction_preserves_the_live_older_anchor():
    from scipy.spatial.transform import Rotation
    from vifbench.families.wandwork.evaluator import route_rest_duration
    times=np.arange(501)*.002
    angle=np.interp(times,[0.,.25,1.],[0.,-.009,.009])
    rotation=Rotation.from_rotvec(np.c_[angle,np.zeros((len(times),2))])
    xyzw=rotation.as_quat();orientation=np.c_[xyzw[:,3],xyzw[:,:3]]
    world=np.zeros((len(times),3));expected=np.array([0.,0.,.070])
    support=rotation.apply(np.tile(expected,(len(times),1)))
    velocity=np.zeros((len(times),6));velocity[:,3]=.036
    assert route_rest_duration(times,world,support,orientation,velocity,np.ones(len(times),bool),
        np.zeros(3),expected)==1.
    # The trailing window's first orientation differs by more than .01 rad
    # from the last, while every sample stays within .009 of the live anchor.
    assert abs(orientation[-1]@orientation[250])<np.cos(.01/2)


@pytest.mark.parametrize('kind',['aux_range','float32_overflow','missing_times','wrong_action_shape'])
def test_saved_controls_follow_native_replay_input_contract(kind):
    from vifbench.families.wandwork.gates import trajectory_from_arrays
    arrays={'actions':np.zeros((1,7)),'times':np.array([.05]),'native_times':np.arange(26)*.002,
            'native_tip':np.zeros((26,3)),'native_held':np.ones(26,bool),
            'native_released':np.zeros(26,bool),'native_stone_motion':np.zeros(26)}
    if kind=='aux_range':arrays['actions'][0,6]=2.
    elif kind=='float32_overflow':arrays['actions'][0,0]=1e100
    elif kind=='missing_times':arrays['times']=np.zeros(0)
    else:arrays['actions']=np.zeros((1,1))
    with pytest.raises(ValueError,match='retained controls'):
        trajectory_from_arrays(arrays)


def test_gentle_approach_fallback_is_one_deep_smooth_arc():
    from vifbench.families.wandwork.paths_v2 import _local
    center=np.array([.15,.11])
    curve=_local(center,'A',np.random.default_rng(17),incoming=np.array([-.1,0.]),outgoing=np.array([0.,-.1]),
        centers={'r0':center},fallback=True)
    radius=np.linalg.norm(curve-center,axis=1)
    assert .049<radius.min()<.053 and min(radius[0],radius[-1])>.068
    delta=np.diff(curve,axis=0);length=np.linalg.norm(delta,axis=1)
    turn=np.arctan2(abs(delta[:-1,0]*delta[1:,1]-delta[:-1,1]*delta[1:,0]),np.sum(delta[:-1]*delta[1:],axis=1))
    assert (turn/(.5*(length[:-1]+length[1:]))).max()<11.
    assert classify(np.c_[curve,np.full(len(curve),HEIGHT)],center)=='A'


@pytest.mark.xfail(strict=False,raises=OracleIncompletableError,reason='circling planner admission is below target')
@pytest.mark.parametrize('seed',[20007,20008])
def test_gentle_fallback_preserves_order_and_entry_margin_on_crowded_mm(seed):
    case=generate_test_case(seed,'a1.b1.c4a.d5',split='heldout_scene',mission_type='circling')
    route=case.tasks[0 if seed==20008 else 1].mission['route']
    centers={spec['id']:np.asarray(pose['xy']) for spec,pose in case.test_scene.parts}
    xy,meta=smooth_path(route,centers,int(case.test_scene.seed)*104729,mission_type='circling',fallback=True)
    assert evaluate_path(np.c_[xy,meta['heights']],centers,route,primitive=True)[0]
    for identity,action in route:
        if action=='A':assert np.min(np.linalg.norm(xy-centers[identity],axis=1))<=.055
    assert meta['max_3d_curvature_per_m']<=90.


def test_route_hover_height_does_not_change_its_topology():
    centers={'r0':np.array([0.,.10])}
    good=np.array([[*START,HEIGHT],[0.,0.,HEIGHT],[*END,HEIGHT]])
    accepted,detail=evaluate_route_rollout(good,centers,())
    assert accepted and detail['reason']=='ok'
    bad=good.copy();bad[1,2]=.20
    accepted,detail=evaluate_route_rollout(bad,centers,())
    assert accepted and detail['reason']=='ok'  # native contact and seating are separate


def test_route_contact_gap_under_100ms_in_flight_is_not_a_drop():
    """closed fingers that lose both pads for under 100 ms keep the wand in hand."""
    from vifbench.families.wandwork.evaluator import WandworkEvaluator,RELEASE_GAP_SAMPLES
    trajectory,final,task=_native_route_record()
    samples=trajectory.tool_extra['wandwork_native']
    for row in samples[100:100+RELEASE_GAP_SAMPLES-1]:
        row['held']=False;row['released']=True
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert verdict.success,verdict.notes
    samples[100+RELEASE_GAP_SAMPLES-1]['held']=False;samples[100+RELEASE_GAP_SAMPLES-1]['released']=True
    verdict=WandworkEvaluator().score(trajectory,final,task)
    assert not verdict.success

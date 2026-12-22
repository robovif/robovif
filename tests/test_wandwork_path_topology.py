"""Adversaries: every side matters; small wiggles do not; loops do."""
import itertools
import numpy as np
import pytest
from vifbench.families.wandwork.route_eval import evaluate_route_path
from vifbench.families.wandwork.route_topo import word, smooth_guide, allocation, canonical, units
from vifbench.families.wandwork.holders import holder_points

CENTERS={'r0':np.array([.13,0.]),'r1':np.array([0.,0.]),'r2':np.array([-.13,0.])}

def path(route, seed=0):
    from vifbench.families.wandwork.path import board_rotation
    from vifbench.families.wandwork.holders import holder_rotations,SEAT_HEIGHT
    start,end=holder_points('route')
    axis=board_rotation().T@holder_rotations('route')[0][:,2]
    points,_=smooth_guide(route,CENTERS,seed,np.r_[start,SEAT_HEIGHT]+axis*.050,axis,
                         np.r_[end,SEAT_HEIGHT]+(board_rotation().T@holder_rotations('route')[1][:,2])*.0525,
                         board_rotation().T@holder_rotations('route')[1][:,2])
    return np.vstack([np.r_[start,SEAT_HEIGHT],points,np.r_[end,SEAT_HEIGHT]])

@pytest.mark.parametrize('sides',list(itertools.product(('U','D'),repeat=3)))
def test_each_side_is_exclusive_and_shape_is_free(sides):
    route=tuple(zip(CENTERS,sides))
    for seed in (0,91):
        points=path(route,seed)
        assert evaluate_route_path(points,CENTERS,word(route,CENTERS))[0]
        for identity in CENTERS:
            wrong=tuple((i,('D' if a=='U' else 'U') if i==identity else a) for i,a in route)
            assert not evaluate_route_path(points,CENTERS,word(wrong,CENTERS))[0]

def test_inverse_cut_wiggle_reduces_but_completed_opposite_loops_fail():
    route=(('r0','U'),('r1','D'),('r2','U'))
    points=path(route)
    # Backtrack across an active upward cut; the inverse letters must cancel.
    k=int(np.argmin(abs(points[:,0]-.13)))
    wiggle=np.array([points[k]+[.001,0,0],points[k]+[-.001,0,0],points[k]])
    assert evaluate_route_path(np.vstack([points[:k+1],wiggle,points[k+1:]]),CENTERS,word(route,CENTERS))[0]
    # Insert one full revolution and its reverse. The reduced word is unchanged.
    k=int(np.argmin(np.linalg.norm(points[:,:2]-[.13,.052],axis=1)))
    radius=np.linalg.norm(points[k,:2]-CENTERS['r0'])
    angle=np.arctan2(*(points[k,:2]-CENTERS['r0'])[::-1])
    theta=np.r_[np.linspace(angle,angle+2*np.pi,241),np.linspace(angle+2*np.pi,angle,241)[1:]]
    loops=np.c_[CENTERS['r0']+radius*np.c_[np.cos(theta),np.sin(theta)],np.full(len(theta),.058)]
    result,detail=evaluate_route_path(np.vstack([points[:k+1],loops,points[k+1:]]),CENTERS,word(route,CENTERS))
    assert not result and detail['reason']=='loop around stone'

def test_between_sample_contact_and_wrong_endpoints_fail():
    route=(('r0','U'),('r1','D'),('r2','U'))
    points=path(route)
    bad=points.copy();bad[len(points)//2,:2]=[0.,0.]
    assert not evaluate_route_path(bad,CENTERS,word(route,CENTERS))[0]
    bad=points.copy();bad[-1,0]+=.02
    assert not evaluate_route_path(bad,CENTERS,word(route,CENTERS))[0]
    start,end=holder_points('route')
    sparse=np.array([np.r_[start,.058],[.06,0.,.058],[-.06,0.,.058],np.r_[end,.058]])
    good,detail=evaluate_route_path(sparse,CENTERS,word(route,CENTERS))
    assert not good and detail['reason']=='stone intersection'

def test_allocation_and_instruction_sides_are_semantic():
    from vifbench.families.wandwork.generator import generate_test_case
    rows=allocation()
    train={canonical(m) for r in rows['train'] for m in r['missions']}
    unseen=[canonical(m) for r in rows['unseen_combinations'] for m in r['missions']]
    assert len(unseen)==len(set(unseen))==150
    assert not train.intersection(unseen)
    assert not any(units(m) for m in train)
    for split,seed in [('train',10000),('validation',10600),('heldout_scene',20000),
                       ('unseen_combinations',30000),('heldout_mission',40000)]:
        case=generate_test_case(seed,split=split,mission_type='route')
        assert case.k==3
        assert len({canonical(t.mission['route']) for t in case.tasks})==3
        for task in case.tasks:
            assert all(a in ('U','D') for _,a in task.mission['route'])
            assert task.mission['protocol']=='wandwork.path_topology.v1'


def native_record():
    """A numeric ledger fixture; native physics is qualified separately."""
    from scipy.spatial.transform import Rotation
    from vifbench.core.axes import Cell
    from vifbench.core.test_case import Task
    from vifbench.envs.tabletop import Trajectory
    from vifbench.families.wandwork.generator import make_scene
    from vifbench.families.wandwork.path import to_world
    from vifbench.families.wandwork.holders import (holder_rotations,SEAT_HEIGHT,
        ROUTE_NATIVE_LEDGER_SCHEMA,route_ledger_geometry,SUPPORT_OFFSET_M)
    route=(('r0','U'),('r1','D'),('r2','U'))
    start,end=holder_points('route')
    stroke=path(route)
    points=np.vstack([np.tile(np.r_[start,SEAT_HEIGHT],(10,1)),stroke,
                      np.tile(np.r_[end,SEAT_HEIGHT],(330,1))])
    points=np.vstack([points,np.tile(points[-1],((-(len(points)-1))%25,1))])
    world=to_world(points);r=holder_rotations('route')[0]
    end_r=holder_rotations('route')[1]
    rotations=[r if j<10 else end_r for j in range(len(world))]
    quats=[Rotation.from_matrix(q).as_quat()[[3,0,1,2]] for q in rotations]
    trajectory=Trajectory(actions=[{'osc':[0.]*7} for _ in range((len(points)-1)//25)])
    trajectory.tool_extra['wandwork_native_schema']=ROUTE_NATIVE_LEDGER_SCHEMA
    trajectory.tool_extra['wandwork_native_ledger_geometry']=route_ledger_geometry()
    trajectory.tool_extra['wandwork_native']=[dict(time=j*.002,tip_world=q.tolist(),
        held=bool(10<=j<10+len(stroke)),released=bool(not 10<=j<10+len(stroke)),
        maximum_stone_displacement_m=0.,shaft_support_world=(q+rotations[j][:,2]*SUPPORT_OFFSET_M).tolist(),
        wand_quaternion_wxyz=quats[j].tolist(),wand_free_velocity=[0.]*6) for j,q in enumerate(world)]
    scene=make_scene(1,tuple(CENTERS),'train_0',positions=np.array(list(CENTERS.values())),mission_type='route')
    task=Task(dict(family='wandwork',mission_type='route',protocol='wandwork.path_topology.v1',
                   selection=list(CENTERS),route=list(map(list,route))),Cell.parse('a1.b1.c2.d5'),{},scene)
    final=dict(timestamp=(len(points)-1)*.002,physics_valid=True,released=True,docked=True,
               start_holder_empty=True,settled_seconds=.65,lit_runes=[],crystal_lit=False,native_contact_peak_m=0.)
    final.update(dock_world=to_world(np.r_[end,SEAT_HEIGHT]).tolist(),
                 start_dock_world=to_world(np.r_[start,SEAT_HEIGHT]).tolist())
    return trajectory,final,task


def test_native_verdict_and_goal_light_require_every_side():
    from dataclasses import replace
    from vifbench.families.wandwork.evaluator import WandworkEvaluator
    from vifbench.families.wandwork.env import WandworkEnv
    trajectory,final,task=native_record()
    evaluator=WandworkEvaluator()
    verdict=evaluator.score(trajectory,final,task)
    assert verdict.success,verdict.notes
    env=object.__new__(WandworkEnv)
    env.trajectory=trajectory;env.scene=task.test_scene;env._task=task
    env.state=lambda:dict(final)
    env._update_crystal()
    assert env._crystal_lit
    for k in range(3):
        route=[list(x) for x in task.mission['route']]
        route[k][1]='D' if route[k][1]=='U' else 'U'
        wrong=replace(task,mission=dict(task.mission,route=route))
        assert not evaluator.score(trajectory,final,wrong).success
        env._task=wrong;env._update_crystal()
        assert not env._crystal_lit
    env._task=None;env._update_crystal()
    assert not env._crystal_lit


def test_buffered_source_join_keeps_the_requested_side_word():
    from vifbench.families.wandwork import generate_test_case
    from vifbench.families.wandwork.route_topo import smooth_guide,word
    from vifbench.families.wandwork.holders import dock_positions,holder_rotations
    from vifbench.families.wandwork.path import to_board,board_rotation
    case=generate_test_case(10001,split='train',mission_type='route')
    centers={s['id']:np.array(p['xy']) for s,p in case.test_scene.parts}
    source=np.array([.18423666711598333,-.07209980540315135,.05512910468115283])
    axis=np.array([-.41634005149926867,.6434216121521238,.6423936414171157])
    end=dock_positions('route')[1];rotation=holder_rotations('route')[1]
    seat=to_board(end+rotation[:,2]*.0525)
    guide,detail=smooth_guide(case.tasks[1].mission['route'],centers,10001*104729,
                             source,axis,seat,board_rotation().T@rotation[:,2])
    assert detail['buffered_endpoints'] and detail['minimum_stone_radius_m']>.045
    from vifbench.families.wandwork.route_eval import evaluate_route_path
    from vifbench.families.wandwork.holders import holder_points
    start,goal=holder_points('route')
    points=np.vstack([np.r_[start,.022],guide,np.r_[goal,.022]])
    assert evaluate_route_path(points,centers,word(case.tasks[1].mission['route'],centers))[0]

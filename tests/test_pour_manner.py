"""Mission allocation and evaluator attacks; run only on a simulator machine."""
import copy
import itertools
import numpy as np
import pytest
from vifbench.core.axes import Cell
from vifbench.families.pour_manner import split
from vifbench.families.pour_manner.generator import PourMannerGenerator
from vifbench.families.pour_manner.evaluator import evaluate
from vifbench.families.pour_manner.text import multimodal


def test_exact_space_and_split_exclusions():
    allm=list(split.all_missions())
    held=[m for m in allm if split.heldout_units(split.mission_dict(m))]
    assert len(allm)==len(set(allm))==40695
    assert len(held)==4045
    a=split.allocation()
    pools={s:{m for triple in triples for m in triple} for s,triples in a.items()}
    assert len(pools['train'])==1800
    assert len(pools['unseen_combinations'])==150
    assert not pools['train']&pools['unseen_combinations']
    assert pools['validation']<=pools['train']
    assert pools['heldout_scene']<=pools['train']
    for s,triples in a.items():
        assert len(triples)==split.COUNTS[s]
        for triple in triples:
            assert len(set(triple))==3
            assert len({frozenset(m[0]) for m in triple})==1
            assert all(bool(split.heldout_units(split.mission_dict(m)))==(s=='heldout_mission') for m in triple)
    covered=set().union(*(split.heldout_units(split.mission_dict(m)) for m in pools['heldout_mission']))
    assert covered==set(split.HELDOUT_UNITS)
    good=split.mission_dict(next(iter(pools['train'])))
    bad=split.mission_dict(next(iter(pools['heldout_mission'])))
    split.assert_training_pair(good,good)
    with pytest.raises(AssertionError):split.assert_training_pair(good,bad)
    with pytest.raises(AssertionError):split.assert_training_pair(bad,good)


@pytest.mark.parametrize('s',split.COUNTS)
def test_case_determinism_and_square_scene(s):
    g=PourMannerGenerator(Cell.parse('a1.b1.c2.d2'),s)
    seed=split.STARTS[s]
    a=g.generate_test_case(seed);b=g.generate_test_case(seed)
    assert a.canonical_json()==b.canonical_json()
    a.validate()
    assert a.k==3
    assert a.test_scene.canonical_json()!=a.instruction_scenes[0].canonical_json()
    for scene in [a.test_scene,*a.instruction_scenes]:
        assert all(p['yaw']==0 for _,p in scene.parts)
    # Moving cups cannot rename them.
    assert set(a.test_scene.part_ids())==set(a.instruction_scenes[0].part_ids())


def test_multimodal_neutral_primitive():
    g=PourMannerGenerator(Cell.parse('a1.b1.c2.d2'))
    mission=dict(mission_type='pour_tea',selection=['red','blue'],order=['red','blue'],sides=['far','far'])
    spec=g.multimodal_spec(mission,87)
    assert 'red cup' in spec['text'] and 'blue cup' in spec['text']
    assert 'opposite' not in spec['text']
    assert len(spec['instruction_scenes'][0]['parts'])==1
    assert spec['scripts'][0][0]['mission']['order']==['white']
    mission['sides'][1]='back'
    with pytest.raises(ValueError):multimodal(mission)


def test_empty_and_malformed_sensor_records_fail_closed():
    m=split.missions_for('train',1)[0]
    for tr in [{},dict(frames=[],inventory=['red'],xy=[[0.,0.]]),dict(frames=None)]:
        assert not evaluate(tr,m).success


def test_full_video_cell_has_no_text_leak():
    c=PourMannerGenerator(Cell.parse('a1.b1.c2.d2')).generate_test_case(1)
    assert all(t.instruction_spec['text'] is None for t in c.tasks)
    assert all(t.instruction_spec['ordinary_text'] for t in c.tasks)
    side=PourMannerGenerator(Cell.parse('a1.b1.c4a.d2')).generate_test_case(1)
    assert side.k==4 and all(t.instruction_spec['text'] for t in side.tasks)


@pytest.mark.parametrize('angle,expected',[(0,'far'),(-22.49,'far'),(-22.51,'corner'),
    (-45,'corner'),(-67.49,'corner'),(-67.51,'back'),(-90,'back'),(25.01,None),(-115.01,None)])
def test_side_boundaries_are_disjoint(angle,expected):
    import math
    from vifbench.families.pour_manner.evaluator import classify_side
    a=math.radians(angle)
    assert classify_side(.013*np.array([math.cos(a),math.sin(a)]))==expected


def test_side_offset_boundaries():
    from vifbench.families.pour_manner.evaluator import classify_side
    assert classify_side([.00599,0]) is None
    assert classify_side([.006,0])=='far'
    assert classify_side([.024,0])=='far'
    assert classify_side([.02401,0]) is None


def test_all_published_cases_have_position_replay_witness():
    from vifbench.families.pour_manner.generator import position_replay_witness
    for s,count in split.COUNTS.items():
        g=PourMannerGenerator(Cell.parse('a1.b1.c2.d2'),s)
        for i in range(count):
            case=g.generate_test_case(split.STARTS[s]+i)
            assert position_replay_witness(case.test_scene,case.instruction_scenes[0])>=.070


def test_training_sampler_cannot_inherit_a_heldout_environment(monkeypatch):
    from vifbench.families.pour_manner.generator import generate_training_case
    monkeypatch.setenv('VIF_POUR_SPLIT','heldout_mission')
    case=generate_training_case(1)
    assert all(not split.heldout_units(t.mission) for t in case.tasks)
    with pytest.raises(ValueError):generate_training_case(3000,split='heldout_mission')

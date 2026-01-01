"""Side allocation: one pouring primitive multiplied by recipient order.

K=4 uses the shared c4a 2x2 certificate. The full-video K=3 allocation is
independent. Side holdouts project the published complete-action pairs onto
recipient identities, since the primitive supplies one common side.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import itertools
import random
import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.c4a import certify_text_video,split_record
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task,TestCase,shuffle_tasks
from .split import CUPS,SIDES,HELDOUT_UNITS,STARTS,COUNTS,mission_dict
from .text import multimodal as recipient_text,ordinary,technical

HELDOUT_RECIPIENT_PAIRS=tuple((a[0],b[0]) for a,b in HELDOUT_UNITS)


def heldout_units(order):
    return frozenset(zip(order,order[1:])) & frozenset(HELDOUT_RECIPIENT_PAIRS)


def _grids(buckets):
    """A ring covers every order, including odd-sized inventory buckets."""
    grids=[]
    for inventory,orders in sorted(buckets.items()):
        if len(orders)<2:raise ValueError('a c4a inventory requires two recipient orders')
        pairs=sorted({tuple(sorted((orders[i],orders[(i+1)%len(orders)]))) for i in range(len(orders))})
        for pair in pairs:
            for sides in itertools.combinations(SIDES,2):
                grids.append(tuple((order,(side,)*len(order)) for order in pair for side in sides))
    return grids


@lru_cache(maxsize=1)
def allocation():
    rng=random.Random(193)
    eligible,held=defaultdict(list),defaultdict(list)
    # A one-cup clip remains the primitive; two orders require >=2 recipients.
    for n in range(2,6):
        for order in itertools.permutations(CUPS,n):
            (held if heldout_units(order) else eligible)[tuple(sorted(order))].append(order)
    for buckets in (eligible,held):
        for key in sorted(buckets):rng.shuffle(buckets[key])
    # An inventory with only one order cannot form a 2x2 case. Keep those
    # missions in the conceptual pool, but never fabricate a second sibling.
    eligible={k:v for k,v in eligible.items() if len(v)>=2}
    held={k:v for k,v in held.items() if len(v)>=2}
    # The K4-compatible eligible pool has 435 missions, below the 450
    # threshold. Reserve 45 orders (135 missions), leaving 300 for training.
    # Both
    # halves of each inventory partition have zero or at least two orders.
    unseen=defaultdict(list);need=45
    for key in sorted(eligible,key=lambda k:(-len(eligible[k]),k)):
        size=len(eligible[key]);take=min(need,max(0,size-2))
        if need-take==1:take-=1
        if take<2:continue
        unseen[key]=eligible[key][:take];eligible[key]=eligible[key][take:];need-=take
        if need==0:break
    if need:raise RuntimeError('cannot reserve the side-benchmark mission pool')
    train=_grids(eligible);reserved=_grids(unseen);held_grids=_grids(held)
    for grids in (train,reserved,held_grids):rng.shuffle(grids)
    if min(len(train),len(reserved),len(held_grids))<50:
        raise RuntimeError('side allocation cannot supply the fixed case counts')
    return dict(train=tuple(train[i%len(train)] for i in range(COUNTS['train'])),
        validation=tuple(train[:30]),heldout_scene=tuple(train[30:80]),
        unseen_combinations=tuple(reserved[:50]),heldout_mission=tuple(held_grids[:50]))


def missions_for(split,index):
    if split not in COUNTS or not 0<=index<COUNTS[split]:raise ValueError('unknown side split or index')
    return [mission_dict(raw) for raw in allocation()[split][index]]


def assert_training_pair(mission,primitive):
    assert not heldout_units(mission['order']),'held-out recipient pair in training'
    assert len(set(mission['sides']))==1,'primitive needs a common side'
    assert primitive['order']==['white'] and primitive['selection']==['white'],'primitive must use one neutral cup'
    assert primitive['sides']==[mission['sides'][0]],'primitive side differs from mission'
    permitted={raw for grid in allocation()['train'] for raw in grid}
    assert (tuple(mission['order']),tuple(mission['sides'])) in permitted,'outside side training allocation'


def primitive_spec(mission,seed):
    from .generator import sample_scene
    text=recipient_text(mission)
    primitive=mission_dict((('white',),(mission['sides'][0],)))
    scene=sample_scene(seed,['white'],instruction=True)
    return dict(benchmark='vif-multi-modal',text=text,
        instruction_scenes=[scene.to_dict()],scripts=[[dict(op='pour_tea',mission=primitive)]],
        c4a=split_record(video_factor='pour_side',text_factor='recipient_order',
            video_value=mission['sides'][0],text_value=mission['order'],protocol='pour_primitive_v1'))


def generate_case(seed,cell,split):
    from .generator import sample_scene
    missions=missions_for(split,int(seed)-STARTS[split]);scene=sample_scene(seed,missions[0]['selection'])
    tasks=[]
    for mission in missions:
        spec=primitive_spec(mission,100000+seed)
        spec.update(ordinary_text=ordinary(mission),technical_text=technical(mission),sibling_missions=missions)
        if split=='train':assert_training_pair(mission,spec['scripts'][0][0]['mission'])
        tasks.append(Task(mission,cell,spec,scene))
    instruction=Scene.from_dict(tasks[0].instruction_spec['instruction_scenes'][0])
    case=TestCase(scene,shuffle_tasks(np.random.default_rng(seed+193),tasks),[instruction],('order','sides'))
    case.validate()
    certificate=c4a_certificate(case)
    if not certificate['ok']:raise ValueError(f'invalid pour c4a case: {certificate}')
    return case


def c4a_certificate(case):
    def decode(test_case,task):
        scripts=task.instruction_spec['scripts']
        scenes=task.instruction_spec['instruction_scenes']
        if len(scripts)!=1 or len(scripts[0])!=1 or scripts[0][0]['op']!='pour_tea':
            raise ValueError('video must contain one pour primitive')
        if len(scenes)!=1:raise ValueError('video must have one instruction scene')
        primitive=scripts[0][0]['mission'];scene=Scene.from_dict(scenes[0])
        if scene.part_ids()!=['white']:
            raise ValueError('video must contain one neutral cup')
        if primitive['selection']!=['white'] or primitive['order']!=['white'] or len(primitive['sides'])!=1:
            raise ValueError('invalid neutral-cup primitive')
        side=primitive['sides'][0]
        if side not in SIDES:raise ValueError('unknown primitive side')
        return side
    def bank(test_case):
        for order in itertools.permutations(sorted(test_case.test_scene.part_ids())):
            yield list(order),recipient_text(dict(order=order,sides=['far']*len(order)))
    def compose(test_case,side,order):
        return dict(order=list(order),sides=[side]*len(order))
    return certify_text_video(case,decode_video=decode,text_bank=bank,compose=compose)

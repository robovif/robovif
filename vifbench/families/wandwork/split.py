"""Glyph and immediate-action-pair holdouts; finite schedule."""
import functools
import itertools
import os
import numpy as np
from .grammar import IDENTITIES, MAX_STOPS, TRAIN_RUNES, HELD_RUNES, HOLDOUTS, TYPE_MODES, key, units, valid

SEED_RANGES = {'train': (10000,10600), 'validation': (10600,10630),
               'heldout_scene': (20000,20050), 'unseen_combinations': (30000,30050),
               'heldout_mission': (40000,40050)}
SPARE_SEEDS = 5

def copied_route(route,inventory,permutation):
    mapping={identity:inventory[int(permutation[j])] for j,identity in enumerate(inventory)}
    result=tuple((mapping[i],a) for i,a in route)
    return tuple(sorted(result)) if all(a in ('U','D') for _,a in route) else result

def copy_admissible(inventory,siblings):
    candidates=[p for p in itertools.permutations(range(len(inventory))) if all(j!=v for j,v in enumerate(p))]
    return all(any(copied_route(route,inventory,p) not in siblings for p in candidates) for route in siblings)

def split_mode(value=None):
    mode=value or os.environ.get('VIF_WANDWORK_SPLIT','train')
    if mode not in SEED_RANGES: raise ValueError(f'unknown wandwork split: {mode}')
    return mode

@functools.lru_cache(maxsize=2)
def allocation(mission_type="circling"):
    if mission_type=='route':
        from .route_topo import allocation as route_allocation
        return route_allocation()
    modes=TYPE_MODES[mission_type]
    rng=np.random.default_rng(20261027+(mission_type=="route"))
    used=set()
    def triple(inventory, held=False, unit=None):
        for _ in range(10000):
            k=int(rng.integers(3,min(len(inventory),MAX_STOPS)+1))
            selected=tuple(rng.choice(inventory,k,replace=False))
            if isinstance(unit,str) and unit not in selected: continue
            if isinstance(unit,tuple) and not {p[0] for p in unit}<=set(selected): continue
            siblings=[]
            for attempt in range(5000):
                order=tuple(rng.permutation(selected))
                actions=tuple(rng.choice(modes,k))
                mission=tuple(zip(order,actions))
                if not valid(mission,inventory,modes) or bool(units(mission))!=held: continue
                if unit is not None and unit not in units(mission): continue
                if key(mission) in used or mission in siblings: continue
                siblings.append(mission)
                if len(siblings)==3:
                    if len(inventory)==3 and not copy_admissible(inventory,tuple(siblings)):
                        siblings=[];continue
                    used.update(key(m) for m in siblings)
                    return tuple(siblings)
        raise RuntimeError('wandwork finite allocation exhausted')
    def row(seed,inventory,missions,held_scene=False):
        return dict(scene_seed=seed,inventory=tuple(inventory),missions=missions,
                    template=('held_' if held_scene else 'train_')+str(seed%6))
    training=[]
    for j in range(600):
        n=3 if j%10==0 else 4+j%3
        inventory=tuple(rng.choice(TRAIN_RUNES,n,replace=False))
        training.append(row(10000+j,inventory,triple(inventory)))
    unseen=[row(30000+j,TRAIN_RUNES,triple(TRAIN_RUNES)) for j in range(50)]
    hm=[]
    for j in range(50):
        inventory=TRAIN_RUNES[:4]+HELD_RUNES if j%2==0 else TRAIN_RUNES
        unit=HELD_RUNES[(j//2)%2] if j%2==0 else HOLDOUTS[(j//2)%6]
        hm.append(row(40000+j,inventory,triple(inventory,True,unit)))
    def reuse(start,count,held=False):
        return [row(start+j,training[j]['inventory'],training[j]['missions'],held) for j in range(count)]
    return {'train':training, 'validation':reuse(10600,30),
            'heldout_scene':reuse(20000,50,True), 'unseen_combinations':unseen,'heldout_mission':hm}

@functools.lru_cache(maxsize=2)
def spare_allocation(mission_type="circling"):
    """Five spare rows per eval split without altering the primary allocation()."""
    if mission_type=='route':
        from .route_topo import spare_allocation as route_spare_allocation
        return route_spare_allocation()
    base=allocation('circling')
    mm=multimodal_allocation()
    modes=TYPE_MODES['circling']
    used=({key(m) for mode in ('train','unseen_combinations','heldout_mission')
           for r in base[mode] for m in r['missions']}
          | {key([(i,a) for i in order])
             for mode in ('train','unseen_combinations','heldout_mission')
             for r in mm[mode] for a in r['actions'] for order in r['orders']})
    rng=np.random.default_rng(2026121901)
    def triple(inventory, held=False, unit=None):
        for _ in range(10000):
            k=int(rng.integers(3,min(len(inventory),MAX_STOPS)+1))
            selected=tuple(rng.choice(inventory,k,replace=False))
            if isinstance(unit,str) and unit not in selected: continue
            if isinstance(unit,tuple) and not {p[0] for p in unit}<=set(selected): continue
            siblings=[]
            for _attempt in range(5000):
                order=tuple(rng.permutation(selected))
                actions=tuple(rng.choice(modes,k))
                mission=tuple(zip(order,actions))
                if not valid(mission,inventory,modes) or bool(units(mission))!=held: continue
                if unit is not None and unit not in units(mission): continue
                if key(mission) in used or mission in siblings: continue
                siblings.append(mission)
                if len(siblings)==3:
                    if len(inventory)==3 and not copy_admissible(inventory,tuple(siblings)):
                        siblings=[];continue
                    used.update(key(m) for m in siblings)
                    return tuple(siblings)
        raise RuntimeError('wandwork spare allocation exhausted')
    def row(seed,inventory,missions,held_scene=False):
        return dict(scene_seed=seed,inventory=tuple(inventory),missions=missions,
                    template=('held_' if held_scene else 'train_')+str(seed%6))
    training=base['train']
    unseen=[row(30050+j,TRAIN_RUNES,triple(TRAIN_RUNES)) for j in range(SPARE_SEEDS)]
    hm=[]
    for j in range(SPARE_SEEDS):
        inventory=TRAIN_RUNES[:4]+HELD_RUNES if j%2==0 else TRAIN_RUNES
        unit=HELD_RUNES[(j//2)%2] if j%2==0 else HOLDOUTS[(j//2)%6]
        hm.append(row(40050+j,inventory,triple(inventory,True,unit)))
    return {
        'validation': [row(10630+j,training[30+j]['inventory'],training[30+j]['missions']) for j in range(SPARE_SEEDS)],
        'heldout_scene': [row(20050+j,training[50+j]['inventory'],training[50+j]['missions'],True) for j in range(SPARE_SEEDS)],
        'unseen_combinations': unseen,
        'heldout_mission': hm,
    }


def case_row(seed,mode,mission_type="circling"):
    lo,hi=SEED_RANGES[mode]
    if lo<=seed<hi:
        return allocation(mission_type)[mode][seed-lo]
    if mode!='train' and hi<=seed<hi+SPARE_SEEDS:
        return spare_allocation(mission_type)[mode][seed-hi]
    limit=hi+(SPARE_SEEDS if mode!='train' else 0)
    raise ValueError(f'{mode} seed must be in [{lo}, {limit})')

def assert_training_safe(scene,mission,*,primitive=False,mission_type="circling"):
    assert set(scene.part_ids())<=set(TRAIN_RUNES), 'held-out rune in training inventory/video'
    assert not units(mission), 'held-out action unit in training mission/video'
    if primitive:
        assert 3<=len(mission)<=MAX_STOPS and len({i for i,_ in mission})==len(mission), 'invalid primitive targets'
        assert all(i in scene.part_ids() and a in TYPE_MODES[mission_type] for i,a in mission), 'invalid primitive mission'
        assert len({a for _,a in mission})==1, 'primitive targets must use one demonstrated manner'
    else:assert valid(mission,scene.part_ids(),TYPE_MODES[mission_type]), 'invalid training mission'

FRESH_DRAWS=2000  # tries for a mission not yet used before a training row may repeat one


@functools.lru_cache(maxsize=1)
def multimodal_allocation():
    """A separate 2x2 schedule of 2,400 train IDs.

    At most four stops in one manner leave at most 1,920 distinct training missions
   , fewer after the holdouts, so train IDs repeat once fresh draws run out. The
    test splits are drawn first and stay disjoint from training.
    The held-out mission split tests unseen glyphs here. Circling adjacent C/W pair
    holdouts still apply to training but are not this variant's test unit.
    """
    rng=np.random.default_rng(20261026)
    # Both products implement circling. Keep the pooled training and unseen
    # mission IDs disjoint, including each other's video-instruction tasks.
    full=allocation('circling')
    used={key(m) for mode in ('train','unseen_combinations') for r in full[mode] for m in r['missions']}
    reserved=set(used)
    def draw(inventory,held=False,subset=False,repeat=False):
        for attempt in range(100000):
            n=int(rng.integers(3,min(len(inventory),MAX_STOPS)+1)) if subset else min(len(inventory),MAX_STOPS)
            selected=tuple(rng.choice(inventory,n,replace=False))
            if held and not set(selected)&set(HELD_RUNES):continue
            first=tuple(rng.permutation(selected));second=tuple(rng.permutation(selected))
            if first==second:continue
            orders=(first,second)
            actions=tuple(rng.choice(TYPE_MODES['circling'],2,replace=False))
            missions=[tuple((i,a) for i in order) for a in actions for order in orders]
            if not held and any(units(m) for m in missions):continue
            if any(key(m) in used for m in missions):
                if not repeat or attempt<FRESH_DRAWS or any(key(m) in reserved for m in missions):continue
            used.update(key(m) for m in missions)
            return dict(inventory=tuple(inventory),orders=orders,actions=actions)
        raise RuntimeError(f'multimodal allocation exhausted: inventory={inventory}, held={held}, used={len(used)}')
    import itertools
    unseen=[draw(TRAIN_RUNES,subset=True) for _ in range(50)]
    hm=[draw(TRAIN_RUNES[:4]+HELD_RUNES,True,True) for _ in range(50)]
    reserved|=used
    train=[];inventory_counts={3:0,4:0,5:0,6:0}
    for j in range(600):
        n=3 if j%10==0 else 4+j%3
        choices=tuple(itertools.combinations(TRAIN_RUNES,n))
        inventory=choices[inventory_counts[n]%len(choices)];inventory_counts[n]+=1
        train.append(draw(inventory,repeat=True))
    return {'train':train,'validation':train[:30],'heldout_scene':train[:50],
            'unseen_combinations':unseen,'heldout_mission':hm}

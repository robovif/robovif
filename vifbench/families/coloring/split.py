"""Allocation: distinct training goals, with 150 unseen combinations.

Two levels share the seed ranges and split names:
  hard  (the default; unchanged) every goal colours four regions.
  easy  every goal colours one or two regions; a test case draws n in {1, 2}
        and its three siblings share n. VIF_COLORING_LEVEL or ``profile=``
        selects it. Its allocation is separate (``easy_allocation``).
"""
from functools import lru_cache
import os
import numpy as np
from .catalog import PICTURES,PALETTES,regions,novel_pairs

SEED_RANGES={'train':(0,600),'validation':(600,630),'heldout_scene':(11000,11050),
             'heldout_mission':(12000,12050),'unseen_combination':(13000,13050)}
SPARE_SEEDS=5

LEVEL_ENV='VIF_COLORING_LEVEL'
LEVELS=('hard','easy')
EASY_SIZES=(1,2)
EASY_ALLOCATION_SEED=20261030


def level_mode(value=None):
    """Explicit profile wins over VIF_COLORING_LEVEL; the empty default is hard."""
    mode=value if value is not None else (os.environ.get(LEVEL_ENV,'').strip().lower() or 'hard')
    if mode not in LEVELS:
        raise ValueError(f'unknown coloring level: {mode!r} (expected one of {LEVELS})')
    return mode


def split_mode(value=None):
    mode=value or os.environ.get('VIF_COLORING_SPLIT','heldout_scene')
    if mode not in SEED_RANGES:
        raise ValueError(f'unknown coloring split: {mode}')
    return mode


def goal_key(picture,assignment):
    return (picture,tuple(sorted(assignment.items())))


def sample_goal(rng,picture,palette,*,novel=False,size=4):
    for _ in range(10000):
        rr=rng.choice(regions(picture),size,replace=False)
        ss=rng.choice(PALETTES[palette],size,replace=False)
        assignment=dict(zip(map(str,rr),map(str,ss)))
        count=len(novel_pairs(picture,assignment))
        if (count==1 if novel else count==0):
            return assignment
    raise RuntimeError('could not construct a split-eligible coloring goal')


@lru_cache(maxsize=1)
def allocation():
    """50 unseen groups, 600 training groups; no goal repeats across recipes."""
    rng=np.random.default_rng(203182)
    used=set(); groups=[]
    for i in range(650):
        picture=PICTURES[i%len(PICTURES)]
        palette=tuple(PALETTES)[int(rng.integers(len(PALETTES)))]
        goals=[]
        while len(goals)<3:
            assignment=sample_goal(rng,picture,palette)
            key=goal_key(picture,assignment)
            if key in used or any(set(g)==set(assignment) for g in goals): continue
            used.add(key);goals.append(assignment)
        groups.append((picture,palette,goals))
    return tuple(groups)


def _trained_units(groups):
    return {(picture,r,s) for picture,_,goals in groups for goal in goals for r,s in goal.items()}


@lru_cache(maxsize=1)
def easy_allocation():
    """Easy level: 600 training groups (n drawn per group), then 50 unseen groups.

    Unseen-combination groups use n=2 only: a one-region goal has no
    combination to hold out. Each of their goals pairs two units that both
    occur in training goals, while the pair itself is never a training goal.
    Training goals are distinct across all groups (as in the hard level).
    """
    rng=np.random.default_rng(EASY_ALLOCATION_SEED)
    used=set();train=[]
    for i in range(600):
        picture=PICTURES[i%len(PICTURES)]
        palette=tuple(PALETTES)[int(rng.integers(len(PALETTES)))]
        size=int(EASY_SIZES[int(rng.integers(len(EASY_SIZES)))])
        goals=[]
        while len(goals)<3:
            assignment=sample_goal(rng,picture,palette,size=size)
            key=goal_key(picture,assignment)
            if key in used or any(set(g)==set(assignment) for g in goals): continue
            used.add(key);goals.append(assignment)
        train.append((picture,palette,goals))
    trained=_trained_units(train)
    unseen=[]
    for i in range(50):
        picture=PICTURES[i%len(PICTURES)]
        goals=[]
        while not goals:
            palette=tuple(PALETTES)[int(rng.integers(len(PALETTES)))]
            for _ in range(2000):
                if len(goals)==3:break
                assignment=sample_goal(rng,picture,palette,size=2)
                key=goal_key(picture,assignment)
                if key in used or any(set(g)==set(assignment) for g in goals): continue
                if not all((picture,r,s) in trained for r,s in assignment.items()): continue
                used.add(key);goals.append(assignment)
            if len(goals)<3:
                for g in goals: used.discard(goal_key(picture,g))
                goals=[]
        unseen.append((picture,palette,goals))
    return tuple(unseen)+tuple(train)


@lru_cache(maxsize=1)
def _spare_unseen_allocation():
    """SPARE_SEEDS extra unseen-combination groups disjoint from all 650 primary groups."""
    primary=allocation()
    used={goal_key(p,g) for p,_,goals in primary for g in goals}
    rng=np.random.default_rng(20318201)
    spares=[]
    for i in range(SPARE_SEEDS):
        picture=PICTURES[(50+i)%len(PICTURES)]
        palette=tuple(PALETTES)[int(rng.integers(len(PALETTES)))]
        goals=[]
        while len(goals)<3:
            assignment=sample_goal(rng,picture,palette)
            key=goal_key(picture,assignment)
            if key in used or any(set(g)==set(assignment) for g in goals): continue
            used.add(key);goals.append(assignment)
        spares.append((picture,palette,goals))
    return tuple(spares)


@lru_cache(maxsize=1)
def _spare_easy_unseen_allocation():
    """SPARE_SEEDS extra easy unseen-combination groups disjoint from all 650 primary groups."""
    primary=easy_allocation()
    used={goal_key(p,g) for p,_,goals in primary for g in goals}
    trained=_trained_units(primary[50:])
    rng=np.random.default_rng(2026103001)
    spares=[]
    for i in range(SPARE_SEEDS):
        picture=PICTURES[(50+i)%len(PICTURES)]
        goals=[]
        while not goals:
            palette=tuple(PALETTES)[int(rng.integers(len(PALETTES)))]
            for _ in range(2000):
                if len(goals)==3:break
                assignment=sample_goal(rng,picture,palette,size=2)
                key=goal_key(picture,assignment)
                if key in used or any(set(g)==set(assignment) for g in goals): continue
                if not all((picture,r,s) in trained for r,s in assignment.items()): continue
                used.add(key);goals.append(assignment)
            if len(goals)<3:
                for g in goals: used.discard(goal_key(picture,g))
                goals=[]
        spares.append((picture,palette,goals))
    return tuple(spares)


def case_goals(seed,mode,level='hard'):
    lo,hi=SEED_RANGES[mode]
    limit=hi+(SPARE_SEEDS if mode!='train' else 0)
    if not lo<=seed<limit:
        raise ValueError(f'{mode} requires seeds in [{lo}, {limit})')
    index=seed-lo
    if level_mode(level)=='easy':
        return _easy_case_goals(seed,mode,index)
    if mode=='train':
        return allocation()[50+index]
    if mode=='unseen_combination':
        return allocation()[index] if index<50 else _spare_unseen_allocation()[index-50]
    if mode in ('validation','heldout_scene'):
        # Exactly trained goals in fresh layouts, rather than accidentally
        # measuring novel compositions in the scene-only split.
        return allocation()[50+(index*37+19)%600]
    rng=np.random.default_rng(seed)
    picture=PICTURES[index%len(PICTURES)]
    palette=tuple(PALETTES)[index%len(PALETTES)]
    goals=[]
    while len(goals)<3:
        goal=sample_goal(rng,picture,palette,novel=True)
        if goal not in goals and all(set(g)!=set(goal) for g in goals): goals.append(goal)
    return picture,palette,goals


def _easy_case_goals(seed,mode,index):
    groups=easy_allocation()
    if mode=='train':
        return groups[50+index]
    if mode=='unseen_combination':
        return groups[index] if index<50 else _spare_easy_unseen_allocation()[index-50]
    if mode in ('validation','heldout_scene'):
        # Trained goals in fresh layouts, same stride as the hard level.
        return groups[50+(index*37+19)%600]
    rng=np.random.default_rng(seed)
    picture=PICTURES[index%len(PICTURES)]
    palette=tuple(PALETTES)[index%len(PALETTES)]
    size=int(EASY_SIZES[int(rng.integers(len(EASY_SIZES)))])
    goals=[]
    while len(goals)<3:
        goal=sample_goal(rng,picture,palette,novel=True,size=size)
        if goal not in goals and all(set(g)!=set(goal) for g in goals): goals.append(goal)
    return picture,palette,goals


def _unseen_keys(level):
    is_easy=level_mode(level)=='easy'
    groups=easy_allocation() if is_easy else allocation()
    spares=_spare_easy_unseen_allocation() if is_easy else _spare_unseen_allocation()
    return {goal_key(p,g) for p,_,goals in (*groups[:50], *spares) for g in goals}


def scene_level(scene):
    return 'easy' if scene.table.get('level')=='easy' else 'hard'


def assert_training_safe(scene,assignments):
    assert not novel_pairs(scene.table['picture'],assignments), 'reserved region/shade pair leaked into training'
    unseen=_unseen_keys(scene_level(scene))
    assert goal_key(scene.table['picture'],assignments) not in unseen,'unseen combination leaked into training'
    assert set(assignments.values()) <= set(scene.table['slot_shades'])


def assert_training_rollout_safe(scene,events):
    """Reject transient leakage too, including a later-corrected bad touch."""
    unseen=_unseen_keys(scene_level(scene))
    painted={}
    for event in events:
        if event.get('kind')!='region_fill':continue
        region,shade=event['region'],event['shade']
        assert not novel_pairs(scene.table['picture'],{region:shade}), 'reserved pair appeared transiently in training'
        painted[region]=shade
        assert goal_key(scene.table['picture'],painted) not in unseen, 'unseen combination appeared transiently in training'

"""Published finite mission space and allocation.

Units are adjacent pairs of complete (cup identity, pouring side) actions.
A held-out pair may not occur in either half of a training example.
"""
from __future__ import annotations
from functools import lru_cache
import itertools
import random
from collections import defaultdict

CUPS = ('red', 'blue', 'green', 'white', 'yellow')
SIDES = ('far', 'back', 'corner')
HELDOUT_UNITS = (
    (('red', 'far'), ('blue', 'corner')),
    (('blue', 'back'), ('green', 'far')),
    (('green', 'corner'), ('white', 'back')),
    (('white', 'far'), ('yellow', 'corner')),
    (('yellow', 'back'), ('red', 'back')),
)
STARTS = dict(train=0, validation=600, heldout_scene=1000,
              unseen_combinations=2000, heldout_mission=3000)
COUNTS = dict(train=600, validation=30, heldout_scene=50,
              unseen_combinations=50, heldout_mission=50)
SPARE_SEEDS = 5


def actions(mission):
    return tuple(zip(mission['order'], mission['sides']))


def heldout_units(mission):
    a = actions(mission)
    return frozenset(zip(a, a[1:])) & frozenset(HELDOUT_UNITS)


def all_missions():
    for n in range(1, 6):
        for order in itertools.permutations(CUPS, n):
            for sides in itertools.product(SIDES, repeat=n):
                yield (order, sides)


def mission_dict(raw):
    order, sides = raw
    return dict(family='pour_manner', mission_type='pour_tea', selection=sorted(order),
                order=list(order), sides=list(sides))


def _held(raw):
    return bool(heldout_units(mission_dict(raw)))


@lru_cache(maxsize=1)
def _allocations():
    # Same ordering and RNG as the published robot_space.py, with named cups.
    rng = random.Random(163)
    authored = [
        [(('red','blue','white'), ('far','back','corner')),
         (('white','red','blue'), ('back','corner','far')),
         (('blue','white','red'), ('corner','far','back'))],
        [(('red',), (s,)) for s in SIDES],
    ]
    five = [
        (CUPS, ('far','corner','back','far','back')),
        (('green','red','blue','yellow','white'), ('corner','far','corner','far','back')),
        (('yellow','white','red','blue','green'), ('far','back','far','corner','far')),
    ]
    exempt = {m for triple in authored for m in triple}
    eligible, held = defaultdict(list), defaultdict(list)
    for m in all_missions():
        key = tuple(sorted(CUPS.index(c) for c in m[0]))
        if _held(m):
            if m not in five: held[key].append(m)
        elif m not in exempt: eligible[key].append(m)
    def triples(buckets, *, sorted_keys=True):
        result = []
        for key in (sorted(buckets) if sorted_keys else buckets):
            bucket = buckets[key]
            rng.shuffle(bucket)
            result.extend(tuple(bucket[i:i+3]) for i in range(0,len(bucket)-2,3))
        rng.shuffle(result)
        return result
    groups = triples(eligible)
    unseen = groups[:50]
    train = [*map(tuple, authored), *groups[50:648]]
    hg = triples(held,sorted_keys=False)
    primary = dict(train=tuple(train), validation=tuple(train[:30]),
                   heldout_scene=tuple(train[30:80]), unseen_combinations=tuple(unseen),
                   heldout_mission=(tuple(five), *hg[:49]))
    spares = dict(
        validation=tuple(train[80:80 + SPARE_SEEDS]),
        heldout_scene=tuple(train[80 + SPARE_SEEDS:80 + 2 * SPARE_SEEDS]),
        unseen_combinations=tuple(groups[648:648 + SPARE_SEEDS]),
        heldout_mission=tuple(hg[49:49 + SPARE_SEEDS]),
    )
    return primary, spares


def allocation():
    return _allocations()[0]


def spare_allocation():
    return _allocations()[1]


def missions_for(split, index):
    if split not in COUNTS:
        raise ValueError(f'unknown split or case index: {split}/{index}')
    if 0 <= index < COUNTS[split]:
        return [mission_dict(m) for m in allocation()[split][index]]
    if split != 'train' and COUNTS[split] <= index < COUNTS[split] + SPARE_SEEDS:
        return [mission_dict(m) for m in spare_allocation()[split][index - COUNTS[split]]]
    raise ValueError(f'unknown split or case index: {split}/{index}')


def assert_training_pair(episode_mission, instruction_mission):
    for m in (episode_mission, instruction_mission):
        assert not heldout_units(m), 'held-out adjacent action pair in training'
    assert actions(episode_mission) == actions(instruction_mission), 'paired mission mismatch'
    eligible = {m for triple in allocation()['train'] for m in triple}
    for m in (episode_mission, instruction_mission):
        assert (tuple(m['order']), tuple(m['sides'])) in eligible, 'mission outside training allocation'

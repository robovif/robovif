"""Finite circling grammar and fixed-end route words."""
from __future__ import annotations
import itertools
import math

IDENTITIES=tuple(f'r{i}' for i in range(8))
TRAIN_RUNES=IDENTITIES[:6]
HELD_RUNES=IDENTITIES[6:]
MODES=('C','W','C2','W2')  # Zero turns cannot encode a topological approach.
ROUTE_MODES=('U','D')
TYPE_MODES={'wandwork':MODES,'circling':MODES,'route':ROUTE_MODES}
# Immediate ordered pairs; each constituent occurs in training independently.
HOLDOUTS=tuple(((f'r{i}','C'),(f'r{(i+1)%6}','W')) for i in range(6))
UNTOUCHED_RADIUS=.060

def key(mission):return '|'.join(f'{i}:{a}' for i,a in mission)
def units(mission):
    m=tuple(tuple(x) for x in mission)
    if m and all(a in ROUTE_MODES for _,a in m):
        from .route_topo import units as route_units
        return route_units(m)
    return [i for i,_ in m if i in HELD_RUNES]+[p for p in zip(m,m[1:]) if p in HOLDOUTS]
MAX_STOPS=4  # Circling missions and the circling part of multimodal


def valid(mission,inventory=IDENTITIES,modes=MODES):
    if tuple(modes)==ROUTE_MODES:
        from .route_topo import valid as route_valid
        return route_valid(mission,inventory)
    try:
        m=tuple(tuple(x) for x in mission);inventory=tuple(inventory)
        return (3<=len(m)<=MAX_STOPS and len(m)<=len(inventory) and 3<=len(inventory)<=8
                and len(set(inventory))==len(inventory) and set(inventory)<=set(IDENTITIES)
                and len({i for i,_ in m})==len(m) and all(i in inventory and a in modes for i,a in m))
    except (TypeError,ValueError):return False

def missions(modes=MODES,inventory=IDENTITIES):
    if tuple(modes)==ROUTE_MODES:
        for k in (3,4):
            for ids in itertools.combinations(inventory,k):
                for sides in itertools.product(ROUTE_MODES,repeat=k):yield tuple(zip(ids,sides))
        return
    for k in range(3,min(MAX_STOPS,len(inventory))+1):
        for ids in itertools.permutations(inventory,k):
            for actions in itertools.product(modes,repeat=k):yield tuple(zip(ids,actions))

def route_word(route,centers=None):
    """Upward cuts, ordered by this scene's stone positions."""
    from .route_topo import word
    if centers is None:raise ValueError('route word requires scene centers')
    return word(route,centers)

def counts(modes=MODES):
    if tuple(modes)==ROUTE_MODES:
        from .route_topo import units as route_units
        all_missions=list(missions(ROUTE_MODES))
        eligible=[m for m in all_missions if not route_units(m)]
        admitted=[m for m in all_missions if len({a for _,a in m})>1]
        return dict(total=len(all_missions),eligible=len(eligible),heldout=len(all_missions)-len(eligible),
                    allocation_admissible=dict(total=len(admitted),eligible=sum(not route_units(m) for m in admitted)),
                    heldout_units=list(HELD_RUNES))
    # Exact DP by used identity mask and last action. 'safe' states omit every
    # reserved adjacency. Held glyphs are excluded from the eligible universe.
    def count(ids,safe):
        states={(1<<j,j,a):1 for j in range(len(ids)) for a in modes};out={}
        for k in range(1,7):
            if k>=3:out[k]=sum(states.values())
            if k==6:break
            nxt={}
            for (mask,j,a),n in states.items():
                for l,i in enumerate(ids):
                    if mask&(1<<l):continue
                    for b in modes:
                        if safe and ((ids[j],a),(i,b)) in HOLDOUTS:continue
                        s=(mask|(1<<l),l,b);nxt[s]=nxt.get(s,0)+n
            states=nxt
        return out
    total={k:math.perm(8,k)*len(modes)**k for k in range(3,MAX_STOPS+1)}
    eligible=count(TRAIN_RUNES,True)
    return dict(total=sum(total.values()),eligible=sum(eligible.values()),
                heldout=sum(total.values())-sum(eligible.values()),
                by_subset_length={k:dict(total=total[k],eligible=eligible[k],heldout=total[k]-eligible[k]) for k in total},
                heldout_units=list(HOLDOUTS)+list(HELD_RUNES))

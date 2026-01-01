"""Circling is judged by local turn counts: see loop_lights. No crossing or tour shape counts."""
import numpy as np
from .loop_lights import count_turns
from .path import R_INNER
from .topology import minimum_segment_radius

LOOPS={'A':0,'C':1,'W':-1,'C2':2,'W2':-2}


def expected_sequence(route):
    """Each target repeated by its turn count, in mission order."""
    return tuple(i for i,a in route for _ in range(abs(LOOPS[a])))


def angle_progress(points,center):
    rel=np.asarray(points)[:,:2]-center
    step=np.arctan2(rel[:-1,0]*rel[1:,1]-rel[:-1,1]*rel[1:,0],np.sum(rel[:-1]*rel[1:],axis=1))
    return np.r_[0.,np.cumsum(step)]


def turn_events(points,centers,route=None):
    """(sample index, identity, sign) of every counted turn, in time order."""
    return list(count_turns(points,centers).turns)


def turn_sequence(points,centers,route=None):
    """Completed turns in time order."""
    return tuple(identity for _,identity,_ in turn_events(points,centers,route))


def credited(points,centers,route=None):
    if route is None:return {}
    return count_turns(points,centers).credited(route)


def evaluate(points,centers,route,*,primitive=False):
    from .grammar import valid
    try:
        p=np.asarray(points,float);route=tuple(tuple(x) for x in route)
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<4 or not np.isfinite(p).all():return False,{'reason':'malformed path'}
        good=(1<=len(route)<=6 and len(dict(route))==len(route) and all(i in centers and a in LOOPS for i,a in route)) if primitive else valid(route,centers)
        if not good:return False,{'reason':'invalid mission'}
        for i,c in centers.items():
            if minimum_segment_radius(p[:,:2],np.asarray(c)).min()<=R_INNER:return False,{'reason':'stone intersection','identity':i}
        state=count_turns(p,centers)
        requested={i:LOOPS[a] for i,a in route}
        extracted=tuple(i for _,i,_ in state.turns)
        for identity in centers:
            wanted=requested.get(identity,0);counts=state.counts[identity]
            if not wanted and (counts[1] or counts[-1]):
                return False,{'reason':'turn round a stone not in the mission','identity':identity,'extracted':extracted}
            if not wanted:continue
            sign=int(np.sign(wanted))
            if counts[-sign]:return False,{'reason':'turn the wrong way round','identity':identity,'extracted':extracted}
            if counts[sign]!=abs(wanted):return False,{'reason':'wrong turn count','identity':identity,'extracted':extracted}
        finished={}
        for k,(_,identity,_) in enumerate(state.turns):finished[identity]=k
        order=tuple(sorted((i for i,a in route if LOOPS[a]),key=lambda i:finished[i]))
        expected=tuple(i for i,a in route if LOOPS[a])
        if order!=expected:return False,{'reason':'wrong turn order','extracted':extracted,'expected':expected}
        return True,{'reason':'ok','extracted':extracted,'expected':expected_sequence(route)}
    except (KeyError,ValueError,TypeError,IndexError):return False,{'reason':'malformed'}

"""Whole-rollout grading from measured physics, never oracle event labels."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from .geometry import TIP, GRIP, GRASP_R, MOUTH_NORMAL, OUTLET_EXIT_X, BODY_CENTER, BODY_RADII, SPOUT_ROOT
from .split import SIDES
from vifbench.envs.contact_mode import ContactMode
from vifbench.core.progress import bounded_progress
from vifbench.core.release import released_for_settle
BEARINGS = np.array([[1.,0],[0,-1.],[math.sqrt(.5),-math.sqrt(.5)]])
# Balls that must rest in each cup. Replays of the oracle under small timing and
# position changes land 5..17; a cup poured twice lands 19 or more unless another check
# catches it first. The oracle still doses 11..13 (oracle.py).
FILL_MIN,FILL_MAX = 5,18


@dataclass(frozen=True)
class Evaluation:
    success: bool
    score: float
    details: dict
    factor_metrics: dict = field(default_factory=dict)
    violations: dict = field(default_factory=dict)
    notes: str = ""
    progress: float | None = None


def classify_side(offset):
    offset=np.asarray(offset,float)
    if offset.shape!=(2,) or not np.isfinite(offset).all():return None
    length=float(np.linalg.norm(offset))
    if not .006<=length<=.024:return None
    dots=BEARINGS@(offset/length)
    if float(np.max(dots))<math.cos(math.radians(25)):return None
    # A shared bisector belongs to the first published bearing, once only.
    index=int(np.flatnonzero(dots>=np.max(dots)-1e-12)[0])
    return SIDES[index]


def cup_progress(mission, inventory, counts, per, valid_cups, *, success=False):
    """Count the noninterleaved prefix with correct quantity and manner."""
    completed=0
    for j,(row,cup,side) in enumerate(zip(per,mission['order'],mission['sides'])):
        i=inventory.index(row['cup'])
        if (row['cup']!=cup or row['side']!=side or i not in valid_cups
                or not FILL_MIN<=counts[i]<=FILL_MAX
                or (j and per[j-1]['last']>=row['first'])):
            break
        completed+=1
    return bounded_progress(success,completed,len(mission['order']))


def airborne_frames(pot, home, times, support_times):
    """Frames where the pot is away from its mat and nothing carries it from below.

    A pot rocked or pushed on its surface is not carried: its origin can rise 9 mm on
    a 10 degree rock, so displacement alone does not mean lifted.
    """
    supported=np.zeros(len(times),bool)
    supported[np.clip(np.searchsorted(times,np.asarray(support_times,float)),0,len(times)-1)]=True
    return ((np.linalg.norm(pot[:,:2]-home[:2],axis=1)>.006)|(pot[:,2]>home[2]+.006))&~supported


def evaluate(trace, mission, *, contact_mode=ContactMode.STRICT):
    """All inequalities here are part of the released evaluator contract.

    A side belongs to exactly one nearest-bearing Voronoi cell, including at
    the 22.5-degree bisectors; tolerance does not create overlapping labels.
    Arrival groups are separated by 0.45 s, not by authored pour events.
    """
    if not isinstance(contact_mode, ContactMode):
        raise TypeError("contact_mode must be a ContactMode")
    reasons=[]
    def need(condition,reason):
        if not bool(condition): reasons.append(reason)
    try:
        need(trace.get('evaluation_contract')=='pour_tea.native_state.v1','evaluation contract')
        need(trace.get('native_fault') is None,'native physics fault')
        need(not trace['pot_cup_hits'],'pot hit cup')
        frames=trace['frames'];inventory=trace['inventory'];xy=np.asarray(trace['xy'],float)
        t=np.array([r['time'] for r in frames]);T=len(t);n=len(inventory);B=n*12
        depth=np.array([r['penetration'] for r in frames],float)
        from .protocol import STEP_BUDGET
        need(T-1<=STEP_BUDGET,'step budget')
        pot=np.array([r['pot'] for r in frames]);rot=np.array([r['rot'] for r in frames])
        balls=np.array([r['beads'] for r in frames]);grip=np.array([r['grip'] for r in frames])
        grot=np.array([r['grip_rot'] for r in frames]);q=np.array([r['q'] for r in frames])
        closed=np.array([r['closed'] for r in frames])
        held=np.array([len(r['grip_sides'])==2 and set(r['grip_sides'])=={'1','2'} for r in frames])
        if (T<12 or xy.shape!=(n,2) or pot.shape!=(T,3) or rot.shape!=(T,3,3)
            or balls.shape!=(T,B,3) or grip.shape!=(T,3) or grot.shape!=(T,3,3)
            or q.shape!=(T,7) or closed.dtype!=np.bool_):
            raise ValueError('malformed sensor record')
        if not all(np.isfinite(a).all() for a in [xy,t,pot,rot,balls,grip,grot,q,depth]):
            raise ValueError('nonfinite sensor record')
        if not np.allclose(np.diff(t),.05,atol=1e-8,rtol=0):raise ValueError('sensor clock')
        if not np.allclose(rot@rot.transpose(0,2,1),np.eye(3),atol=1e-5):raise ValueError('pot rotation')
        if not np.all(np.linalg.det(rot)>.99999):raise ValueError('pot handedness')
        if not np.allclose(grot@grot.transpose(0,2,1),np.eye(3),atol=1e-5):raise ValueError('gripper rotation')
        if not np.all(np.linalg.det(grot)>.99999):raise ValueError('gripper handedness')
        low=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973])
        high=np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973])
        need(np.all(q>=low-1e-5)&np.all(q<=high+1e-5),'joint limits')
        need(np.all(np.abs(np.diff(q,axis=0))<=np.array([2.175]*4+[2.61]*3)*.05+1e-5),'joint speed')
        if contact_mode is ContactMode.STRICT:
            need(all(r['geometry_complete'] is True for r in frames),'geometry coverage')
        need(np.max(depth)<=contact_mode.penetration_limit_m+1e-9,'penetration')
        spout=pot+np.einsum('tij,j->ti',rot,TIP)
        local=np.einsum('tji,tbj->tbi',rot,balls-pot[:,None,:])
        rim=float(trace['rim']);floor=float(trace['floor'])
        need(np.all(np.sum(((local[0]-BODY_CENTER)/BODY_RADII)**2,axis=1)<1.),'tea outside initial reservoir')
        releases={}
        for b in range(B):
            plane=local[:,b,0]-OUTLET_EXIT_X
            ids=np.flatnonzero((plane[1:]>=0)&(plane[:-1]<0))+1
            ids=[i for i in ids if np.linalg.norm(balls[i,b]-spout[i])<.035]
            if ids:releases[b]=int(ids[0])
        events=[];landings={};bad_cups=set()
        for b in range(B):
            arrivals=[]
            for i,c in enumerate(xy):
                z0=balls[:-1,b,2];z1=balls[1:,b,2]
                for k in np.flatnonzero((z0>rim)&(z1<=rim)&(z1<z0)):
                    u=(z0[k]-rim)/(z0[k]-z1[k]);p=balls[k,b,:2]*(1-u)+balls[k+1,b,:2]*u
                    if np.linalg.norm(p-c)<=.029:arrivals.append((t[k]+u*.05,i))
            if not arrivals:continue
            arrivals.sort();arrival,i=arrivals[0];landings[b]=i
            if len(arrivals)!=1:bad_cups.add(i)
            need(len(arrivals)==1,'bead re-entry')
            if b not in releases:bad_cups.add(i);reasons.append('arrival without outlet crossing');continue
            r=releases[b]
            if not 0<=arrival-t[r]<=.6:bad_cups.add(i)
            need(0<=arrival-t[r]<=.6,'outlet flight time')
            v=spout[r,:2]-xy[i];distance=float(np.linalg.norm(v));dots=BEARINGS@(v/max(distance,1e-9))
            label=classify_side(v)
            side=SIDES.index(label) if label is not None else int(np.argmax(dots))
            need(label is not None,'pour side offset')
            forward=(rot[r]@(TIP-SPOUT_ROOT))[:2];horizontal=float(np.linalg.norm(forward))
            if (label is None or horizontal<=1e-6 or forward@(-BEARINGS[side])/max(horizontal,1e-9)<.65
                    or rot[r,2,2]>math.cos(math.radians(20))):bad_cups.add(i)
            need(horizontal>1e-6 and forward@(-BEARINGS[side])/max(horizontal,1e-9)>=.65,'spout aim')
            need(rot[r,2,2]<=math.cos(math.radians(20)),'pour tilt')
            events.append((arrival,i,b,side))
        per=[]
        for i in range(n):
            own=sorted(e for e in events if e[1]==i)
            if not own:reasons.append('unserved cup');continue
            styles={e[3] for e in own};times=np.array([e[0] for e in own])
            need(len(styles)==1,'changed side within pour')
            need(np.max(np.diff(times),initial=0)<=.45,'multiple pours into cup')
            per.append(dict(cup=inventory[i],first=float(times[0]),last=float(times[-1]),
                            side=SIDES[min(styles)],arrivals=len(own)))
        per.sort(key=lambda row:row['first'])
        need(all(a['last']<b['first'] for a,b in zip(per,per[1:])),'interleaved pours')
        final=balls[-1]
        inside=np.array([(np.linalg.norm(final[:,:2]-c,axis=1)<=.029)
                         &(final[:,2]>=floor+.003)&(final[:,2]<=rim-.0035) for c in xy])
        counts=inside.sum(axis=1);spill=int((~inside.any(axis=0)).sum())
        need(np.all((counts>=FILL_MIN)&(counts<=FILL_MAX)),'fill quantity')
        need(spill<=2,'spills')
        need(len(releases)>=B-2,'unreleased supply')
        need(all(inside[:,b].any()==(b in landings) for b in range(B)),'fill without arrival')
        need(all(inside[i,b] for b,i in landings.items()),'fulfilled then undone')
        home=np.array(trace['home'])
        support=trace['support_contacts']
        if any(not math.isfinite(float(s['time'])) or not math.isfinite(float(s['force'])) or s['force']<=.05 for s in support):
            raise ValueError('invalid support contact')
        airborne=airborne_frames(pot,home,t,[s['time'] for s in support])
        need(np.any(airborne),'pot never lifted')
        need(np.all(held[airborne]&closed[airborne]),'lost handle grasp')
        handle_error=np.linalg.norm(grip-(pot+np.einsum('tij,j->ti',rot,GRIP)),axis=1)
        need(np.max(handle_error[airborne],initial=0)<=.004,'handle position')
        rotation_error=np.linalg.norm(grot-rot@GRASP_R,axis=(1,2))
        need(np.max(rotation_error[airborne],initial=0)<=.05,'handle orientation')
        # Exactly one contiguous carry, including pickup and return.
        a=np.flatnonzero(airborne)
        need(not len(a) or np.all(airborne[a[0]:a[-1]+1]),'multiple carries')
        if len(a):
            contacts=sorted(s['time'] for s in support if s['time']>=t[a[0]])
            need(bool(contacts),'pot never set down')
            if contacts:
                need(sum(np.diff(contacts)>.1)==0,'multiple set-downs')
                need(bool(per) and contacts[0]>=max(r['last'] for r in per),'intermediate set-down')
                need(contacts[-1]>=t[-1]-.02,'pot unsupported at judgement')
        need(np.linalg.norm(pot[-1]-home)<=.004,'pot off mat')
        need(rot[-1,2,2]>=math.cos(math.radians(2)),'pot not upright')
        need(released_for_settle(frames[-1]['finger_free_seconds']),'gripper not released')
        need(np.max(np.linalg.norm(np.diff(balls[-11:],axis=0),axis=2),initial=0)<.0005,'tea not settled')
        need(np.max(np.linalg.norm(np.diff(pot[-11:],axis=0),axis=1),initial=0)<.0005,'pot not settled')
        need(np.max(np.linalg.norm(np.diff(rot[-11:],axis=0),axis=(1,2)),initial=0)<.002,'pot rotating')
        observed_order=[r['cup'] for r in per];observed_sides=[r['side'] for r in per]
        need(observed_order==mission['order'],'cup order')
        need(observed_sides==mission['sides'],'cup sides')
        need(set(inventory)==set(mission['selection']) and len(per)==n,'cup inventory')
        details=dict(reasons=sorted(set(reasons)),counts=counts.tolist(),spill=spill,
                     order=observed_order,sides=observed_sides,per_pour=per,releases=len(releases))
        valid_cups=set()
        for row in per:
            i=inventory.index(row['cup']);own=sorted(e for e in events if e[1]==i)
            if (i in bad_cups or len({e[3] for e in own})!=1
                    or max(np.diff([e[0] for e in own]),default=0)>.45
                    or any(not inside[i,b] for b,landed in landings.items() if landed==i)):
                continue
            valid_cups.add(i)
        return Evaluation(not reasons,float(not reasons),details,
                          progress=cup_progress(mission,inventory,counts,per,valid_cups,success=not reasons))
    except (ValueError,TypeError,KeyError,IndexError) as error:
        return Evaluation(False,0.,dict(reasons=['invalid sensors'],error=str(error)),progress=0.)


class PourMannerEvaluator:
    supports_contact_mode = True
    def __init__(self, *, contact_mode=ContactMode.STRICT):
        if not isinstance(contact_mode, ContactMode):
            raise TypeError('contact_mode must be a ContactMode')
        self.contact_mode = contact_mode

    def score(self,trajectory,final_state,task):
        return evaluate(trajectory,task.mission,contact_mode=self.contact_mode)

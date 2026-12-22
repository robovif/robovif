"""Mockup evaluator: only numeric state logs; no supplied gesture/event labels."""
from __future__ import annotations
import numpy as np
from .path import R_ENCOUNTER, EXIT_EPS, R_INNER


def episodes(inside):
    padded=np.r_[False,inside,False].astype(int)
    return list(zip(np.flatnonzero(np.diff(padded)==1),np.flatnonzero(np.diff(padded)==-1)))


def minimum_segment_radius(xy,center):
    a=xy[:-1]-center;v=np.diff(xy,axis=0);den=np.sum(v*v,axis=1)
    t=np.clip(-np.sum(a*v,axis=1)/np.maximum(den,1e-20),0,1)
    return np.linalg.norm(a+t[:,None]*v,axis=1)


def encounters(tip,center,with_exit_frame=False,*,radius=R_ENCOUNTER):
    """Exact disk entry/exit for the piecewise-linear path, including between samples."""
    runs=[];current=[];start=None
    for j,(a,b) in enumerate(zip(tip,tip[1:])):
        end_outside=np.linalg.norm(b[:2]-center)>radius+EXIT_EPS
        v=b[:2]-a[:2];d=a[:2]-center;aa=float(v@v);bb=float(2*d@v);cc=float(d@d-radius**2)
        if aa<1e-20:
            interval=(0.,1.) if cc<0 else None
        else:
            disc=bb*bb-4*aa*cc
            if disc<=0:interval=None
            else:
                root=np.sqrt(disc);lo=max(0.,(-bb-root)/(2*aa));hi=min(1.,(-bb+root)/(2*aa))
                interval=(lo,hi) if hi-lo>1e-12 else None
        if interval is None:
            if current:
                if end_outside:runs.append((start,j,current,j+1));current=[]
                else:current.append(b.copy())
            continue
        lo,hi=interval
        if not current:start=j+lo;current=[a+lo*(b-a)]
        elif lo>0:current.append(a+lo*(b-a))
        current.append(a+hi*(b-a))
        if end_outside:runs.append((start,j+hi,current,j+1));current=[]
    if current:runs.append((start,len(tip)-1,current,len(tip)))
    # Preserve the local exit segment: j+hi can round up to an integer when
    # hi<1. Its integer sum must not move the first post-exit sample later.
    return [(a,b,np.asarray(p),frame) if with_exit_frame else (a,b,np.asarray(p)) for a,b,p,frame in runs]


def classify(points,center):
    """Integer winding within one open 60 mm interaction disk.

    Close by the shorter boundary arc from exit to entry. Antipodal
    endpoints are ambiguous and unclassified. A half-circle is not an action.
    Signed net turns are counted. Approach has a <120 degree angular span;
    small backtracking is allowed, but a completed opposite turn fails.
    """
    points=np.asarray(points,float);center=np.asarray(center,float)
    if len(points)<2 or not np.isfinite(points).all():return None
    if np.any(points[:,2]<.040) or np.any(points[:,2]>.090):return None
    if np.any(minimum_segment_radius(points[:,:2],center)<=R_INNER):return None
    rel=points[:,:2]-center
    delta=float(np.arctan2(rel[0,0]*rel[-1,1]-rel[0,1]*rel[-1,0],rel[0]@rel[-1]))
    if abs(delta)>=np.pi-1e-6:return None
    a,b=rel[:-1],rel[1:]
    increments=np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],np.sum(a*b,axis=1))
    lifted=np.r_[0.,np.cumsum(increments)];turn=float(lifted[-1])
    winding=int(round((turn-delta)/(2*np.pi)))
    if winding==0 and np.ptp(lifted)>=2*np.pi/3:return None
    reverse=(np.maximum.accumulate(lifted)-lifted if winding>0 else
             lifted-np.minimum.accumulate(lifted))
    if winding and reverse.max()>=2*np.pi-1e-6:return None
    # Boundary closure alone would call a 250-degree shortcut one loop.
    # A nonzero action must actually accumulate every requested full turn.
    if winding and abs(turn)<abs(winding)*2*np.pi-1e-6:return None
    return {0:'A',1:'C',-1:'W',2:'C2',-2:'W2'}.get(winding)


def exterior_winding(tip,center):
    """Integer winding of each outside encounter run, closed in the fixed outward-cut chart.

    This is a homotopy check, not an angular-monotonicity or fitted-shape test.
    Opposing excursions that cancel topologically do not add a winding.
    """
    rel=np.asarray(tip)[:,:2]-center
    for begin,end in episodes(np.linalg.norm(rel,axis=1)>=R_ENCOUNTER-1e-9):
        theta=np.unwrap(np.arctan2(rel[begin:end,1],rel[begin:end,0]))
        if len(theta)<2:continue
        delta=float(theta[-1]-theta[0]);cut=np.pi/2 if center[1]>=0 else -np.pi/2
        chart=(np.array([theta[0],theta[-1]])-cut)%(2*np.pi)
        if int(round((delta-float(chart[1]-chart[0]))/(2*np.pi)))!=0:return True
    return False


def crossing_word(xy,centers,*,outward=False,initial=()):
    """Ordered reduced crossings; optional vertical cuts point outward to +/-v."""
    xy=np.asarray(xy,float);a,b=xy[:-1],xy[1:];hits=[]
    for identity in centers:
        cx,cy=centers[identity];left=a[:,0]-cx;right=b[:,0]-cx
        plus=(left<0)&(right>=0);minus=(right<0)&(left>=0)
        for j in np.flatnonzero(plus|minus):
            t=left[j]/(left[j]-right[j]);y=a[j,1]+t*(b[j,1]-a[j,1])
            side=1 if not outward or cy>=0 else -1
            if side*(y-cy)>0:hits.append((j+float(t),identity,side*(1 if plus[j] else -1)))
    hits.sort();stack=list(initial)
    for _,identity,sign in hits:
        if stack and stack[-1]==(identity,-sign):stack.pop()
        else:stack.append((identity,sign))
    return stack

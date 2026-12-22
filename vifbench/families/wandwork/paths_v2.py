"""Seeded, curvature-admitted planar guides; never writes simulator poses.

The polygonal search is only a homotopy proposal. Only the smooth C2 spline
is executed, through the shared mink / TOPP-RA robot solver.
"""
from __future__ import annotations
import heapq
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_interp_spline
from vifbench.core.oracle import OracleIncompletableError
from .path import HOLDER,HEIGHT,stroke_height

from .holders import ROUTE_START_HOLDER as START, ROUTE_END_HOLDER as END
MARK_RADIUS=.008
MAX_CURVATURE=120.  # rad/m; minimum turning radius 8.333 mm


def _near_route_holder(xy):
    xy=np.asarray(xy)
    return (np.linalg.norm(xy-START,axis=-1)<=.050)|(np.linalg.norm(xy-END,axis=-1)<=.050)


def route_endpoint_height(u,span):
    """Flat-ended C2 shoulders give both holder fillets a 20 mm radius."""
    width=.120;u=np.asarray(u)
    left=np.clip(u/width,0,1);right=np.clip((span-u)/width,0,1)
    def smooth(x):return x**3*(10+x*(-15+6*x))
    def first(x):return 30*x*x*(1-x)**2
    def second(x):return 60*x*(1-x)*(1-2*x)
    return (.012*(2-smooth(left)-smooth(right)),
            .012/width*(-first(left)+first(right)),
            -.012/width**2*(second(left)+second(right)))


def holder_clearance(xy):
    """Raise the tip near the socket/V-rest, with native tracking headroom below the 95 mm ceiling."""
    r2=np.sum((np.asarray(xy)-HOLDER)**2,axis=-1)
    return .030*np.exp(-r2*r2/.075**4)


def holder_clearance_derivatives(xy,velocity,acceleration):
    rel=np.asarray(xy)-HOLDER;r2=np.sum(rel*rel,axis=1);scale=.075**4
    first=2*np.sum(rel*velocity,axis=1)
    second=2*np.sum(velocity*velocity+rel*acceleration,axis=1)
    value=holder_clearance(xy)
    df=-2*r2/scale
    return value,value*df*first,value*((df*df-2/scale)*first*first+df*second)


def route_holder_clearance_derivatives(xy,velocity,acceleration):
    """Bounded C2 union lifts the free wand clear of both route fixtures."""
    values=[];firsts=[];seconds=[];scale=.075**4
    for holder in (START,END):
        rel=np.asarray(xy)-holder;r2=np.sum(rel*rel,axis=1)
        dr=2*np.sum(rel*velocity,axis=1)
        d2r=2*np.sum(velocity*velocity+rel*acceleration,axis=1)
        value=np.exp(-r2*r2/scale);df=-2*r2/scale
        values.append(value);firsts.append(value*df*dr)
        seconds.append(value*((df*df-2/scale)*dr*dr+df*d2r))
    e0,e1=values;d0,d1=firsts;a0,a1=seconds
    union=e0+e1-e0*e1
    derivative=d0*(1-e1)+d1*(1-e0)
    second=a0*(1-e1)+a1*(1-e0)-2*d0*d1
    return .026*union,.026*derivative,.026*second


def route_holder_free_path(xy,radius=.035):
    """Only initial departure/final arrival may occupy each marker disk."""
    from .topology import minimum_segment_radius
    xy=np.asarray(xy);source=np.linalg.norm(xy-START,axis=1)<radius
    destination=np.linalg.norm(xy-END,axis=1)<radius
    left=np.flatnonzero(~source);right=np.flatnonzero(~destination)
    return bool(len(left) and len(right) and not np.any(source[int(left[0]):])
                and not np.any(destination[:int(right[-1])+1])
                and np.all(minimum_segment_radius(xy[int(left[0]):],START)>=radius)
                and np.all(minimum_segment_radius(xy[:int(right[-1])+1],END)>=radius))


def _connector(a,b,centers,*,cuts=False,radius=.073,start_direction=None,end_direction=None,_anchored=False,markers=(),marker_radius=.018,inflated=(),fallback=False):
    """Visibility graph in a disk-punctured rectangle; optional disjoint cuts."""
    radii={i:(max(radius,.074) if i in inflated else radius) for i in centers}
    shoulder=.010 if fallback else .018
    if not _anchored and (start_direction is not None or end_direction is not None):
        start=np.asarray(a)+(0 if start_direction is None else shoulder*np.asarray(start_direction)/np.linalg.norm(start_direction))
        finish=np.asarray(b)-(0 if end_direction is None else shoulder*np.asarray(end_direction)/np.linalg.norm(end_direction))
        for marker in markers:
            from .topology import minimum_segment_radius
            if (minimum_segment_radius(np.asarray([a,start]),marker)[0]<marker_radius
                    or minimum_segment_radius(np.asarray([finish,b]),marker)[0]<marker_radius):
                raise ValueError('tangent shoulder marker blocked')
        if (np.any(abs(start)>[.288,.166]) or np.any(abs(finish)>[.288,.166]) or
            any(min(np.linalg.norm(start-c),np.linalg.norm(finish-c))<radii[i] for i,c in centers.items())):
            raise ValueError('tangent shoulder blocked')
        core=_connector(start,finish,centers,cuts=cuts,radius=radius,
                        start_direction=start_direction,end_direction=end_direction,_anchored=True,markers=markers,marker_radius=marker_radius,inflated=inflated,fallback=fallback)
        return np.vstack([a,core,b])
    cs=list(centers.values());points=[np.asarray(a),np.asarray(b)]
    for identity,c in centers.items():
        obstacle_radius=radii[identity]
        sides=64 if fallback else 32
        for theta in np.linspace(0,2*np.pi,sides,endpoint=False):
            p=c+(obstacle_radius+.001)/np.cos(np.pi/sides)*np.array([np.cos(theta),np.sin(theta)])
            if np.all(abs(p)<=[.229,.162]) and all(np.linalg.norm(p-q)>=radii[j] for j,q in centers.items()):points.append(p)
    for x in np.linspace(-.225,.225,16):
        for y in np.linspace(-.158,.158,12):
            p=np.array([x,y])
            if all(np.linalg.norm(p-c)>radii[j]+.001 for j,c in centers.items()):points.append(p)
    points=np.asarray(points)
    origin=points[:,None];delta=points[None]-origin;den=np.sum(delta*delta,axis=2)
    clear=np.ones(den.shape,bool)
    for identity,c in centers.items():
        obstacle_radius=radii[identity]
        frac=np.clip(np.sum((c-origin)*delta,axis=2)/np.maximum(den,1e-20),0,1)
        clear&=np.linalg.norm(origin+frac[:,:,None]*delta-c,axis=2)>=obstacle_radius-1e-9
        if cuts:
            dx=delta[:,:,0];vertical=abs(dx)<1e-12
            t=(c[0]-origin[:,:,0])/np.where(vertical,1.,dx)
            side=1 if c[1]>=0 else -1
            clear&=~((~vertical)&(t>=0)&(t<=1)&(side*(origin[:,:,1]+t*delta[:,:,1]-c[1])>=0))
            clear&=~(vertical&(abs(origin[:,:,0]-c[0])<1e-10)&(np.maximum(side*(origin[:,:,1]-c[1]),side*(points[None,:,1]-c[1]))>=0))
    for marker in markers:
        frac=np.clip(np.sum((marker-origin)*delta,axis=2)/np.maximum(den,1e-20),0,1)
        clear&=np.linalg.norm(origin+frac[:,:,None]*delta-marker,axis=2)>=marker_radius
    np.fill_diagonal(clear,False)
    dist=np.linalg.norm(delta,axis=2)
    neighbors=[]
    for j in range(len(points)):
        candidates=np.flatnonzero(clear[j] & (dist[j]>=(.008 if fallback else .020)))
        nearest=candidates[np.lexsort((candidates,dist[j,candidates]))[:40 if fallback else 20]]
        if clear[j,1]:nearest=np.unique(np.r_[nearest,1])
        neighbors.append(nearest)
    def unit(v):return np.asarray(v)/max(float(np.linalg.norm(v)),1e-12)
    # Immutable point pairs have the same normalization on every visit.
    directions={}
    def edge_direction(j,k):
        key=(j,k)
        if key not in directions:directions[key]=unit(points[k]-points[j])
        return directions[key]
    end_unit=unit(end_direction) if end_direction is not None else None
    start=(-1,0);cost={start:0.};parents={};queue=[(float(dist[0,1]),0.,start)];goal=None
    while queue:
        _,score,state=heapq.heappop(queue)
        if score!=cost[state]:continue
        previous,j=state
        if j==1:goal=state;break
        incoming=edge_direction(previous,j) if previous>=0 else (unit(start_direction) if start_direction is not None else None)
        previous_length=.025 if previous<0 else float(dist[previous,j])
        for k in neighbors[j]:
            k=int(k);length=float(dist[j,k])
            if k==previous or length<1e-8:continue
            direction=edge_direction(j,k)
            cosine=1. if incoming is None else float(direction@incoming)
            if cosine<0.:continue
            angle=float(np.arccos(max(-1.,min(1.,cosine))))
            if angle/max(.010,min(previous_length,length))>(100. if fallback else 75.):continue
            if k==1 and end_direction is not None and float(direction@end_unit)<.25:continue
            ns=(j,k);v=score+length+.025*(1-cosine)**2
            if v<cost.get(ns,float('inf')):
                cost[ns]=v;parents[ns]=state
                heapq.heappush(queue,(v+float(dist[k,1]),v,ns))
    if goal is None:raise ValueError('no tangent-compatible cut-complement connector')
    order=[];state=goal
    while state!=start:order.append(state[1]);state=parents[state]
    order.append(0)
    return points[order[::-1]]


def _resample(points,step):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    keep=np.r_[True,np.diff(d)>1e-10];d=d[keep];points=np.asarray(points)[keep]
    u=np.linspace(0,d[-1],max(12,int(np.ceil(d[-1]/step))+1))
    return u,np.column_stack([np.interp(u,d,points[:,j]) for j in range(points.shape[1])])


def _return_connector(a,b,centers,last_identity,**kwargs):
    """Leave the last stone once; never orbit it to satisfy a dock heading.

    The holder join supplies the final axial insertion in three dimensions.
    Its planar guide can arrive from whichever side admits a short return.
    Reject a port here so the caller tries another exit on the same stone.
    """
    points=_connector(a,b,centers,**kwargs)
    points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-10]]
    relative=points-centers[last_identity]
    angle=np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
    if np.abs(np.diff(angle)).sum()>np.pi:
        raise ValueError('return circles last stone')
    return points


def _approach_arc(c,rng,incoming,outgoing,centers,rank_window):
    """A gentle offset-circle dip, with its actual entry/exit tangents."""
    port=float(rng.uniform(.0685,.072));dip=float(rng.uniform(.050,.052));radius=float(rng.uniform(.10,.16))
    half=float(np.arccos(1-(port*port-dip*dip)/(2*radius*(dip+radius))))
    direction,angle=np.meshgrid((-1,1),np.linspace(-np.pi,np.pi,48,endpoint=False),indexing='ij')
    angle=angle.ravel();direction=direction.ravel()
    normal=np.c_[np.cos(angle),np.sin(angle)]
    tangent=direction[:,None]*np.c_[-normal[:,1],normal[:,0]]
    def point(t):return np.asarray(c)+radius*np.sin(t)*tangent+(dip+radius*(1-np.cos(t)))*normal
    entry,exit=point(-half),point(half)
    din=np.cos(half)*tangent-np.sin(half)*normal
    dout=np.cos(half)*tangent+np.sin(half)*normal
    checks=np.stack([entry,exit,entry-.010*din,exit+.010*dout],axis=1)
    free=np.all(abs(checks)<=[.233,.166],axis=(1,2))
    if centers:
        obstacles=np.asarray(list(centers.values()))
        free&=np.min(np.linalg.norm(checks[:,None]-obstacles[None,:,None],axis=-1),axis=(1,2))>=.068
    candidates=np.flatnonzero(free)
    if not len(candidates):raise ValueError('no free gentle approach ports')
    arrival=entry[candidates]-incoming;departure=outgoing-exit[candidates]
    arrival/=np.maximum(np.linalg.norm(arrival,axis=1),1e-12)[:,None]
    departure/=np.maximum(np.linalg.norm(departure,axis=1),1e-12)[:,None]
    alignment=np.c_[np.sum(arrival*din[candidates],axis=1),np.sum(departure*dout[candidates],axis=1)]
    score=alignment[:,0]+1.8*alignment[:,1]-2.*np.maximum(-alignment,0).sum(axis=1)+rng.uniform(-.12,.12,len(candidates))
    order=np.argsort(-score,kind='stable');chosen=candidates[order[int(rng.integers(min(rank_window,len(candidates))))]]
    parameter=np.linspace(-half,half,160)
    return (np.asarray(c)+radius*np.sin(parameter)[:,None]*tangent[chosen]
            +(dip+radius*(1-np.cos(parameter)))[:,None]*normal[chosen])


def vary_loop(points,center,rng):
    """A single low-frequency radial wave, like the winding_trace hand.

    Fade to the selected tangent ports. No independent per-point noise, fitted
    ellipse or drifting centre; the complete guide is checked afterwards.
    """
    from .natural_strokes import radial_arc
    t=np.linspace(0.,1.,len(points))
    fade=np.minimum(np.clip(t/.16,0,1),np.clip((1-t)/.16,0,1))
    fade=fade**3*(10+fade*(-15+6*fade))
    relative=points-np.asarray(center)
    theta=np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
    return radial_arc(center,theta,np.linalg.norm(relative,axis=1),rng,fade=fade)


def _local(c,action,rng,*,route=False,incoming=None,outgoing=None,centers=None,rank_window=8,fallback=False,entry_markers=None,exit_markers=None,final_exit=False):
    """Choose directed entry/exit ports together from surrounding travel.

    Incoming travel follows the entry tangent and departure follows the exit
    tangent. A zero-loop action uses the same shallow dipping arc.
    """
    loops=0 if action=='A' else 2 if action.endswith('2') else 1
    signs=(-1,1) if action=='A' else (-1,) if action.startswith('W') else (1,)
    incoming=HOLDER if incoming is None else np.asarray(incoming)
    outgoing=HOLDER if outgoing is None else np.asarray(outgoing)
    if fallback and action=='A':return _approach_arc(c,rng,incoming,outgoing,centers,rank_window)
    port=float(rng.uniform(.0685,.072));radius=float(rng.uniform(.052,.056) if route else rng.uniform(.046,.049))
    extras=(.85,1.05,1.25,1.45) if not loops else (.35,.55,.75,1.0,1.3,1.6,2.0,2.35)
    direction,begin,extra=np.meshgrid(signs,np.linspace(-np.pi,np.pi,48,endpoint=False),extras,indexing='ij')
    direction=direction.ravel();begin=begin.ravel();extra=extra.ravel()
    finish=begin+direction*extra
    radial0=np.c_[np.cos(begin),np.sin(begin)];radial1=np.c_[np.cos(finish),np.sin(finish)]
    entry=c+port*radial0;exit=c+port*radial1
    tangent0=direction[:,None]*np.c_[-radial0[:,1],radial0[:,0]]
    tangent1=direction[:,None]*np.c_[-radial1[:,1],radial1[:,0]]
    shoulder=.010 if fallback else .018
    checks=np.stack([entry,exit,entry-shoulder*tangent0,exit+shoulder*tangent1],axis=1)
    free=np.all(abs(checks)<=[.233,.166],axis=(1,2))
    if route:
        # Match each port to its actual connector policy. Initial departure
        # omits START; final arrival omits END. Ordinary links avoid both.
        for marker in (START,END) if entry_markers is None else entry_markers:
            free&=np.min(np.linalg.norm(checks[:,[0,2]]-marker,axis=-1),axis=1)>=.040
        for marker in (START,END) if exit_markers is None else exit_markers:
            free&=np.min(np.linalg.norm(checks[:,[1,3]]-marker,axis=-1),axis=1)>=.040
        side=1 if c[1]>=0 else -1
        # The last exit may leave past the cut toward the destination holder
        # instead of curling back around the stone; the word is still judged.
        free&=(side*(entry[:,1]-c[1]) if final_exit else np.maximum(side*(entry[:,1]-c[1]),side*(exit[:,1]-c[1])))<-.004
    if centers:
        obstacles=np.asarray(list(centers.values()))
        clearances=np.linalg.norm(checks[:,None]-obstacles[None,:,None],axis=-1)
        free&=np.min(clearances,axis=(1,2))>=(.052 if route else .068)
    candidates=np.flatnonzero(free)
    if not len(candidates):raise ValueError('no free directed port pair')
    arrival=entry[candidates]-incoming;departure=outgoing-exit[candidates]
    arrival/=np.maximum(np.linalg.norm(arrival,axis=1),1e-12)[:,None]
    departure/=np.maximum(np.linalg.norm(departure,axis=1),1e-12)[:,None]
    alignment=np.c_[np.sum(arrival*tangent0[candidates],axis=1),np.sum(departure*tangent1[candidates],axis=1)]
    score=alignment[:,0]+1.8*alignment[:,1]-2.*np.maximum(-alignment,0).sum(axis=1)
    score+=rng.uniform(-.12,.12,len(candidates))
    order=np.lexsort((extra[candidates],begin[candidates],direction[candidates],score))[::-1]
    chosen=candidates[order[int(rng.integers(min(rank_window,len(candidates))))]]
    sign=int(direction[chosen]);begin=float(begin[chosen]);extra=float(extra[chosen])
    sweep=2*np.pi*loops+extra
    t=np.linspace(0,1,max(120,loops*240));theta=begin+sign*sweep*t
    width=min(.40,.45*extra)/sweep
    shoulder=np.exp(-(t/width)**2)+np.exp(-((1-t)/width)**2)
    rr=radius+(port-radius)*shoulder
    points=c+rr[:,None]*np.c_[np.cos(theta),np.sin(theta)]
    return vary_loop(points,c,rng) if loops and not fallback else points


def smooth_path(route,centers,seed=0,*,mission_type='circling',fallback=False):
    if mission_type=='route':
        from .route_topo import smooth_guide,valid,word
        from .route_eval import evaluate_route_path
        if not valid(route,centers):raise ValueError('route requires a side for every stone')
        from .path import board_rotation
        from .holders import holder_rotations,SEAT_HEIGHT
        axis=board_rotation().T@holder_rotations('route')[0][:,2]
        points,detail=smooth_guide(route,centers,seed,np.r_[START,SEAT_HEIGHT]+axis*.05,axis,
                                 np.r_[END,SEAT_HEIGHT]+axis*.0525,axis)
        points=np.vstack([np.r_[START,SEAT_HEIGHT],points,np.r_[END,SEAT_HEIGHT]])
        good,verdict=evaluate_route_path(points,centers,word(route,centers))
        if not good:raise OracleIncompletableError('No smooth side path: '+str(verdict))
        curvature=detail['maximum_curvature_per_m']
        return points[:,:2],dict(detail,heights=points[:,2],max_3d_curvature_per_m=curvature,
            max_abs_curvature_per_m=curvature,minimum_turning_radius_m=1/max(curvature,1e-12),
            continuity='C2',spline_degree=5,mission_type='route')
    from .oracle import approximate_preparation
    from .spline_strokes import circling_guide
    centers={i:np.asarray(c,float) for i,c in centers.items()}
    return circling_guide(route,centers,seed,**approximate_preparation(centers,tuple(map(tuple,route)),None))

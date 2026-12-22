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
    start=(-1,0);cost={start:0.};parents={};queue=[(float(dist[0,1]),0.,start)];goal=None
    while queue:
        _,score,state=heapq.heappop(queue)
        if score!=cost[state]:continue
        previous,j=state
        if j==1:goal=state;break
        incoming=unit(points[j]-points[previous]) if previous>=0 else (unit(start_direction) if start_direction is not None else None)
        for k in neighbors[j]:
            k=int(k)
            if k==previous or dist[j,k]<1e-8:continue
            direction=unit(points[k]-points[j])
            cosine=1. if incoming is None else float(direction@incoming)
            if cosine<0.:continue
            angle=float(np.arccos(np.clip(cosine,-1,1)))
            previous_length=.025 if previous<0 else float(dist[previous,j])
            if angle/max(.010,min(previous_length,float(dist[j,k])))>(100. if fallback else 75.):continue
            if k==1 and end_direction is not None and float(direction@unit(end_direction))<.25:continue
            ns=(j,k);v=score+float(dist[j,k])+.025*(1-cosine)**2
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


def _local(c,action,rng,*,route=False,incoming=None,outgoing=None,centers=None,rank_window=8,fallback=False,entry_markers=None,exit_markers=None):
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
        free&=np.maximum(side*(entry[:,1]-c[1]),side*(exit[:,1]-c[1]))<-.004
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
    local=c+rr[:,None]*np.c_[np.cos(theta),np.sin(theta)]
    if loops:local=_STRICT.vary_loop(local,c,rng)
    if route:
        local=_protect_loops(local,[c])
        from .topology import minimum_segment_radius
        if any(minimum_segment_radius(local,home).min()<.035 for home in (START,END)):
            raise ValueError('profile local holder clearance')
    return local


def _usable_lookahead_portal(portal,centers):
    """A proxy inside an obstacle cannot witness the next entry's reachability.

    This is only a search heuristic. The next actual connector, complete guide,
    holder joins and solved curve still receive their ordinary admission checks.
    Keep the original probe whenever its endpoint is in the connector's space.
    """
    portal=np.asarray(portal,float)
    return bool(np.all(abs(portal)<=[.288,.166])
                and all(np.linalg.norm(portal-c)>=.052 for c in centers.values())
                and all(np.linalg.norm(portal-home)>=.040 for home in (START,END)))


def _profile_smooth_path(route,centers,seed=0,*,mission_type='circling',fallback=False,curvature_ceiling=None):
    from .evaluator import evaluate_path_single_visit as evaluate_path
    from .topology import encounters
    from .route_eval import evaluate_route_rollout
    from .grammar import route_word
    centers={i:np.asarray(c,float) for i,c in sorted(centers.items())}
    route=tuple(tuple(a) for a in route);is_route=mission_type=='route'
    rng=np.random.default_rng(seed);failures={};best_curvature=float("inf");worst_location=None
    curvature_bound=90. if fallback else MAX_CURVATURE
    if curvature_ceiling is not None:
        if not 0.<curvature_ceiling<=MAX_CURVATURE:raise ValueError('invalid stricter route curvature ceiling')
        curvature_bound=min(curvature_bound,float(curvature_ceiling))
    shoulder=.010 if fallback else .018
    skipped_invalid_lookahead_probes=0
    for attempt in range(80):
        if attempt and attempt%20==0:
            if os.environ.get('WANDWORK_GUIDE_LOG'):print({'attempt':attempt,'rejections':failures,'best_curvature':best_curvature,'worst_location':worst_location},flush=True)
        pieces=[];p=START.copy() if is_route else HOLDER.copy()
        out_direction=np.array([-1.,0.]) if is_route else None
        if is_route:route_tail=None
        try:
            for target_index,(i,action) in enumerate(route):
                next_point=centers[route[target_index+1][0]] if target_index+1<len(route) else (END if is_route else HOLDER)
                for proposal in range(24):
                    rank_window=512 if is_route and target_index==len(route)-1 and proposal>=8 else min(64,8+4*proposal)
                    local=_local(centers[i],action,rng,route=is_route,incoming=p,outgoing=next_point,centers=centers,rank_window=rank_window,fallback=fallback,
                        entry_markers=((END,) if not pieces else (START,END)) if is_route else None,
                        exit_markers=((START,) if target_index==len(route)-1 else (START,END)) if is_route else None)
                    # Both shoulders must be in free space. Select ports per
                    # stone before discarding an otherwise feasible prefix.
                    radial0=local[0]-centers[i];radial1=local[-1]-centers[i]
                    second=local[1]-centers[i]
                    sign=1 if radial0[0]*second[1]-radial0[1]*second[0]>0 else -1
                    din=sign*np.array([-radial0[1],radial0[0]])/np.linalg.norm(radial0)
                    dout=sign*np.array([-radial1[1],radial1[0]])/np.linalg.norm(radial1)
                    if fallback and action=='A':
                        din=(local[1]-local[0])/np.linalg.norm(local[1]-local[0])
                        dout=(local[-1]-local[-2])/np.linalg.norm(local[-1]-local[-2])
                    checks=np.array([local[0],local[-1],local[0]-shoulder*din,local[-1]+shoulder*dout])
                    if (np.any(abs(checks)>[.233,.166]) or
                        any(np.linalg.norm(checks-c,axis=1).min()<(.052 if is_route else .068) for j,c in centers.items())):continue
                    try:
                        connector=_connector(p,local[0],centers,cuts=is_route,radius=.052 if is_route else .068,start_direction=out_direction,end_direction=din,markers=(() if not is_route else (END,) if not pieces else (START,END)),marker_radius=.040 if is_route else .018,inflated=(),fallback=fallback)
                        if is_route and target_index==len(route)-1:
                            # Accept the last port only when its outgoing
                            # tangent can reach the endpoint. Retain the
                            # already feasible prefix while trying its peers.
                            route_tail=_STRICT._return_connector(local[-1],END,centers,i,cuts=True,radius=.052,
                                start_direction=dout,
                                markers=(START,),marker_radius=.040,inflated=(),fallback=fallback)
                        elif is_route:
                            # Reject an outgoing tangent trapped behind the
                            # next cut before accepting this stone's ports.
                            # The inward portal is a reachability probe only;
                            # it is never added to the executed guide.
                            portal=next_point+np.array([0.,-.075 if next_point[1]>=0 else .075])
                            if _usable_lookahead_portal(portal,centers):
                                _connector(local[-1],portal,centers,cuts=True,radius=.052,
                                    start_direction=dout,markers=(START,END),marker_radius=.040,
                                    inflated=(),fallback=fallback)
                            else:skipped_invalid_lookahead_probes+=1
                        break
                    except ValueError as error:
                        if proposal%8==7 and os.environ.get('WANDWORK_GUIDE_LOG'):
                            print({'attempt':attempt,'target':i,'proposal':proposal,'connector':str(error)},flush=True)
                        continue
                else:raise ValueError('no feasible local port pair: '+i+':'+action)
                pieces.extend([connector,local]);p=local[-1];out_direction=dout
            finish=END if is_route else HOLDER
            pieces.append(route_tail if is_route and route_tail is not None else
                _connector(p,finish,centers,cuts=is_route,radius=.052 if is_route else .068,start_direction=out_direction,
                    end_direction=np.array([-1.,0.]) if is_route else None,markers=(START,) if is_route else (),marker_radius=.040 if is_route else .018,inflated=(),fallback=fallback))
        except ValueError as error:
            failures[str(error)]=failures.get(str(error),0)+1;_PROFILE_LOG.append({'attempt':attempt+1,'stage':'construction','reason':str(error)});continue
        u,guide=_resample(np.vstack(pieces),.003)
        sigma=float(rng.uniform(5.,8.))
        pad=int(np.ceil(4*sigma))
        extended=np.vstack([2*guide[0]-guide[1:pad+1][::-1],guide,2*guide[-1]-guide[-pad-1:-1][::-1]])
        guide=gaussian_filter1d(extended,sigma,axis=0,mode='nearest')[pad:-pad]
        t=u/u[-1]
        guide+=rng.uniform(.0005,.002)*np.sin(np.pi*t)[:,None]**2*np.sin(2*np.pi*t[:,None]*[3,4]+rng.uniform(0,6.28,2))
        if is_route:guide=_protect_loops(guide,[centers[i] for i,_ in route])
        guide[0]=pieces[0][0];guide[-1]=finish
        if is_route:
            arrival=pieces[-1][-1]-pieces[-1][-2]
            arrival=arrival/np.linalg.norm(arrival)
            # Fairing must preserve a finite tangent shoulder, not merely its
            # endpoint. Otherwise a clamped derivative forces a correction
            # into the last three millimetres of the global interpolation.
            for distance,point,direction in ((u,guide[0],np.array([-1.,0.])),
                (u-u[-1],guide[-1],arrival)):
                weight=np.clip(1-abs(distance)/.060,0,1)
                weight=weight**3*(10+weight*(-15+6*weight))
                guide+=weight[:,None]*(point+distance[:,None]*direction-guide)
        boundary=([(1,np.array([-1.,0.]))],[(1,arrival)]) if is_route else None
        spline=make_interp_spline(u,guide,k=3,bc_type=boundary)
        parameter=np.unique(np.r_[np.linspace(0,u[-1],max(800,int(u[-1]/.0005))),np.unique(spline.t)])
        xy=spline(parameter);v=spline(parameter,1);a=spline(parameter,2);speed=np.linalg.norm(v,axis=1)
        kappa=abs(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.maximum(speed,1e-12)**3
        if kappa.max()<best_curvature:
            best_curvature=float(kappa.max());worst_location=xy[kappa.argmax()].tolist()
        points=np.c_[xy,np.full(len(xy),HEIGHT)]
        good,detail=(evaluate_route_rollout(points,centers,route_word(route)) if is_route else evaluate_path(points,centers,route,primitive=True))
        reason='ok'
        if not good:reason=detail['reason']
        elif not is_route and any(len(encounters(points,c,radius=.065))!=1 for i,c in centers.items() if i in {j for j,_ in route}):
            # Transits must not graze a different visit to a named stone.
            # The physical tracker gets a 5 mm band outside its scored disk.
            reason='extra buffered encounter'
        elif speed.min()<.10:reason='small parameter speed'
        elif kappa.max()>curvature_bound:reason='curvature bound'
        elif np.any((abs(xy[:,0])>.232)&(~_near_route_holder(xy) if is_route else True)) or np.any(abs(xy[:,1])>.166):reason='planner workspace'
        else:
            # Keep tracking margin from the physical collar and all unintended
            # disk entries. The final evaluator uses the unchanged 60 mm disk.
            from .topology import minimum_segment_radius
            named={i for i,_ in route}
            if any(minimum_segment_radius(xy,c).min()<(.045 if is_route else .040 if i in named else .064) for i,c in centers.items()):reason='tracking margin'
        if reason=='ok' and is_route and not route_holder_free_path(xy):reason='holder tracking clearance'
        if reason=='ok' and not is_route:
            for identity,action in route:
                local=encounters(points,centers[identity])[0][2]
                rel=local[:,:2]-centers[identity];angle=np.unwrap(np.arctan2(rel[:,1],rel[:,0]))
                if action=='A':
                    if np.min(np.linalg.norm(rel,axis=1))>.055:
                        reason='approach entry margin';break
                    if np.ptp(angle)>np.deg2rad(100):reason='approach angular margin';break
                elif abs(angle[-1]-angle[0])<(2 if action.endswith('2') else 1)*2*np.pi+.20:
                    reason='loop angular margin';break
        if reason!='ok':
            failures[reason]=failures.get(reason,0)+1;_PROFILE_LOG.append({'attempt':attempt+1,'stage':'guide','reason':reason,'curvature2':float(kappa.max())});continue
        length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
        amplitude=float(rng.uniform(.001,.003));phase=float(rng.uniform(0,2*np.pi))
        bump,dbump,d2bump=route_holder_clearance_derivatives(xy,v,a) if is_route else holder_clearance_derivatives(xy,v,a)
        wave=stroke_height(parameter,u[-1],amplitude,phase)-HEIGHT
        dwave=stroke_height(parameter,u[-1],amplitude,phase,1)
        d2wave=stroke_height(parameter,u[-1],amplitude,phase,2)
        if is_route:
            attenuation=1-bump/.026
            heights=HEIGHT+wave*attenuation+bump
            v3=np.c_[v,dwave*attenuation-wave*dbump/.026+dbump]
            a3=np.c_[a,d2wave*attenuation-2*dwave*dbump/.026-wave*d2bump/.026+d2bump]
        else:
            attenuation=1-bump/.030
            heights=HEIGHT+wave*attenuation+bump
            v3=np.c_[v,dwave*attenuation-wave*dbump/.030+dbump]
            a3=np.c_[a,d2wave*attenuation-2*dwave*dbump/.030-wave*d2bump/.030+d2bump]
        curvature3=np.linalg.norm(np.cross(v3,a3),axis=1)/np.linalg.norm(v3,axis=1)**3
        if curvature3.max()>curvature_bound:
            failures['3d curvature bound']=failures.get('3d curvature bound',0)+1;_PROFILE_LOG.append({'attempt':attempt+1,'stage':'guide3d','reason':'3d curvature bound','curvature3':float(curvature3.max())})
            continue
        checked_points=np.c_[xy,heights]
        final_good,final_detail=(evaluate_route_rollout(checked_points,centers,route_word(route)) if is_route else
            evaluate_path(checked_points,centers,route,primitive=True))
        if not final_good:
            reason='3d guide '+final_detail['reason'];failures[reason]=failures.get(reason,0)+1
            continue
        maximum2=float(kappa.max());maximum3=float(curvature3.max());tangent_error=curvature_jump=None
        return xy,dict(seed=int(seed),attempts=attempt+1,heights=heights,length_m=length,
            fallback=bool(fallback),curvature_bound_per_m=float(curvature_bound),
            max_abs_curvature_per_m=maximum2,minimum_turning_radius_m=1/maximum2,
            max_3d_curvature_per_m=maximum3,minimum_3d_turning_radius_m=1/maximum3,
            maximum_turning_angle_per_unit_length_rad_m=maximum2,spline_degree=3,
            transfer_spline_degree=None,transfer_junction_tangent_error_norm=tangent_error,
            transfer_junction_curvature_jump_per_m=curvature_jump,
            continuity='C2',mission_type=mission_type,
            **({'skipped_invalid_lookahead_probes':skipped_invalid_lookahead_probes}
               if skipped_invalid_lookahead_probes else {}))
    raise OracleIncompletableError(f'No smooth {mission_type} guide: {route}; seed={seed}; rejections={failures}; best_curvature={best_curvature}; worst_location={worst_location}')

# Failure-only route recovery; strict paths remain in paths_v2.
from vifbench.families.wandwork import paths_v2 as _STRICT
_PROFILE_LOG=[]
PROFILE={'attempts':80,'stone_margin_m':.045,'holder_margin_m':.035,'curvature_bound_per_m':120.,'flat_radius_m':.048,'fade_radius_m':.090,'maximum_protected_radius_m':.050,'eligibility_holder_distance_m':.090}
def _protect_loops(xy,centers):
    xy=np.asarray(xy,float);correction=np.zeros_like(xy)
    for c in centers:
        c=np.asarray(c,float);distance=min(np.linalg.norm(c-home) for home in (START,END))
        if not .0805<distance<.090:continue
        target=min(.050,(.045+distance-.035)/2)
        rel=xy-c;radius=np.linalg.norm(rel,axis=1)
        u=np.clip((.090-radius)/.042,0.,1.);weight=u**3*(10+u*(-15+6*u))
        correction+=weight[:,None]*(target/np.maximum(radius,1e-12)-1)[:,None]*rel
    return xy+correction
def recover_after_no_guide(route,centers,seed,strict_refusal):
    global _PROFILE_LOG
    if not strict_refusal.startswith('No smooth route guide:'):raise ValueError('recovery requires a retained or newly observed strict NoGuide')
    _PROFILE_LOG=[]
    try:xy,meta=_profile_smooth_path(route,centers,seed,mission_type='route',fallback=False)
    except OracleIncompletableError as first:
        first_log=list(_PROFILE_LOG);_PROFILE_LOG=[]
        xy,meta=_profile_smooth_path(route,centers,seed+1299709,mission_type='route',fallback=False)
        meta['alternate_seed']=int(seed+1299709);meta['initial_profile_refusal']=str(first)
        meta['profile_refusals']=first_log+list(_PROFILE_LOG)
    else:meta['profile_refusals']=list(_PROFILE_LOG)
    meta['route_recovery_profile']=dict(PROFILE);meta['strict_refusal']=strict_refusal
    return xy,meta
def smooth_path(route,centers,seed=0,*,mission_type='circling',fallback=False,route_recovery=False):
    if not route_recovery:return _STRICT.smooth_path(route,centers,seed,mission_type=mission_type,fallback=fallback)
    try:return _STRICT.smooth_path(route,centers,seed,mission_type=mission_type,fallback=fallback)
    except OracleIncompletableError as error:
        if mission_type!='route' or 'No smooth route guide:' not in str(error):raise
        return recover_after_no_guide(route,centers,seed,str(error))


def refine_holder_joins(factory,guide,arguments,keywords,strict_refusal):
    """Bounded failure-only refinement; all new curves use the same validator."""
    if strict_refusal.get('success') is not False:raise ValueError('refinement requires strict49 refusal')
    base_widths=(.040,.060,.080,.100,.120,.160,.200)
    fields=('source_join_request_m','destination_join_request_m')
    flags=('curvature_success','evaluator_success','tracking_margin_success','holder_marker_success')
    samples=[{},{}]
    for axis,field in enumerate(fields):
        for width in base_widths:
            samples[axis][width]=[c for c in strict_refusal['candidates'] if c[field]==width]
    def promising(axis,left,right):
        opposite=fields[1-axis]
        a={c[opposite]:c for c in samples[axis][left]}
        b={c[opposite]:c for c in samples[axis][right]}
        return any(all(bool(a[w].get(flag)) or bool(b[w].get(flag)) for flag in flags)
            for w in a.keys()&b.keys())
    pending=sorted((0,axis,left,right) for axis in (0,1)
        for left,right in zip(base_widths[:-1],base_widths[1:]) if promising(axis,left,right))
    trials=[];selected=None;admission=strict_refusal.copy()
    while pending and len(trials)<24:
        depth,axis,left,right=pending.pop(0);middle=(left+right)/2
        source_widths=(middle,) if axis==0 else None
        dest_widths=(middle,) if axis==1 else base_widths
        proposal,report=factory(guide,*arguments,**keywords,
            candidate_widths=source_widths,destination_widths=dest_widths)
        trials.append({'axis':fields[axis],'depth':depth,'interval_m':[left,right],
            'midpoint_m':middle,'admission':report})
        samples[axis][middle]=report['candidates']
        if report['success']:
            selected=proposal;admission=report.copy();break
        if depth<5:
            pending.extend((depth+1,axis,a,b) for a,b in ((left,middle),(middle,right))
                if promising(axis,a,b))
            pending.sort()
    admission['strict_49_grid_refusal']=strict_refusal
    admission['recovery_search']='failure-only dyadic holder-join refinement; unchanged gate crossover heuristic'
    admission['recovery_trials']=trials;admission['recovery_trial_cap']=24;admission['recovery_depth_cap']=5
    admission['route_join_refinement_attempted']=True;admission['route_join_refinement_applied']=bool(admission['success'])
    return selected,admission


def recover_after_preflight(route,centers,seed,refusal_kind,strict_refusal):
    """A stricter guide, called only after an untouched public preflight refusal."""
    if refusal_kind not in ('knot_budget','solved_curvature') or not strict_refusal:
        raise ValueError('gentler route requires a named untouched preflight refusal')
    global _PROFILE_LOG
    _PROFILE_LOG=[]
    xy,meta=_profile_smooth_path(route,centers,seed,mission_type='route',fallback=False,curvature_ceiling=90.)
    meta['route_recovery_profile']={**PROFILE,'curvature_bound_per_m':90.,'kind':refusal_kind}
    meta['strict_refusal']=strict_refusal;meta['profile_refusals']=list(_PROFILE_LOG)
    return xy,meta

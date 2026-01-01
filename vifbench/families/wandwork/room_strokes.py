"""Taut pulley paths for route, and the stroke checks circling shares (spline_strokes draws circling).

Clearance is an expert drawing choice. Only topology and physical contact
enter the judge. Adapted from the reference stroke planner.
"""
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d
from .natural_strokes import catmull_rom, connector_midpoint

STONE_RADIUS = .030


def tangents(circles):
    segments=[]
    for (a,ra,sa),(b,rb,sb) in zip(circles,circles[1:]):
        delta=b-a;length=np.linalg.norm(delta);offset=sb*rb-sa*ra
        if abs(offset)>=.98*length:raise ValueError('overlapping pulley tangents')
        theta=np.arctan2(delta[1],delta[0])+np.arccos(offset/length)
        normal=np.array([np.cos(theta),np.sin(theta)])
        segments.append((a-sa*ra*normal,b-sb*rb*normal))
    return segments


def plan(start,goal,stops,radii,centers):
    stops=list(stops);radii=list(radii)
    while True:
        segments=tangents([(start,0.,1)]+[(centers[i],r,s) for (i,s,_),r in zip(stops,radii)]+[(goal,0.,1)])
        arcs=[];drop=None
        for j,((identity,sign,turns),radius) in enumerate(zip(stops,radii)):
            center=centers[identity];entry=segments[j][1];exit=segments[j+1][0]
            a=np.arctan2(*(entry-center)[::-1]);b=np.arctan2(*(exit-center)[::-1])
            sweep=sign*((sign*(b-a))%(2*np.pi))
            if abs(sweep)>1.5*np.pi:
                if not turns:drop=j;break
                sweep-=sign*2*np.pi
            arcs.append((identity,center,radius,sign,turns,a,sweep+sign*2*np.pi*turns,entry,exit))
        if drop is None:return segments,arcs
        del stops[drop],radii[drop]


def envelope(center,centers,start,goal):
    neighbours=[np.linalg.norm(center-c) for c in centers.values() if np.linalg.norm(center-c)>1e-8]
    return min(.78*min(neighbours,default=1.),.86*np.linalg.norm(center-start),
               .86*np.linalg.norm(center-goal),.234-abs(center[0]),.165-abs(center[1]))


def draw(start,goal,stops,centers,rng,*,natural=True):
    """A route's planar guide past each stone on its side, in one near/middle/far clearance band.

    Circling strokes are drawn by spline_strokes; stops here carry no turns.
    """
    if any(turns for _,_,turns in stops):raise ValueError('circling strokes are drawn by spline_strokes')
    band=int(rng.integers(3))
    lo,hi=((.044,.049),(.050,.056),(.057,.064))[band]
    radii=[]
    for identity,_,_ in stops:
        maximum=envelope(centers[identity],centers,start,goal)/1.10
        if maximum<.043:raise ValueError('no buffered drawing room')
        radii.append(float(rng.uniform(min(lo,maximum-.001),min(hi,maximum))))
    for j in range(len(stops)-1):
        i,sa,_=stops[j];k,sb,_=stops[j+1]
        if sa!=sb:
            bound=.94*np.linalg.norm(centers[i]-centers[k])
            scale=min(1.,bound/(radii[j]+radii[j+1]))
            radii[j]*=scale;radii[j+1]*=scale
    segments,arcs=plan(np.asarray(start),np.asarray(goal),stops,radii,centers)
    controls=[np.asarray(start)]
    for segment,arc in zip(segments,arcs+[None]):
        a,b=segment
        if np.linalg.norm(b-a)>.035:
            controls.append(connector_midpoint(a,b,rng,.002 if natural else 0.))
        if arc is None:continue
        _,c,r,sign,turns,theta,sweep,entry,exit=arc
        angles=theta+sweep*np.linspace(0,1,max(4,int(abs(sweep)/(np.pi/10))+1))
        amplitude=float(rng.uniform(.035,.065)) if natural else .035
        phase=float(rng.uniform(0,2*np.pi))
        radius=r*(1+amplitude*np.sin(angles+phase))
        controls.extend(c+radius[:,None]*np.c_[np.cos(angles),np.sin(angles)])
    controls.append(np.asarray(goal))
    raw=catmull_rom(controls,.001)
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(raw,axis=0),axis=1))]
    keep=np.r_[True,np.diff(s)>1e-10];raw=raw[keep];s=s[keep]
    grid=np.linspace(0,s[-1],max(20,int(s[-1]/.001)+1))
    p=np.column_stack([np.interp(grid,s,raw[:,j]) for j in range(2)])
    pad=min(20,len(p)-1)
    extended=np.vstack([2*p[0]-p[1:pad+1][::-1],p,2*p[-1]-p[-pad-1:-1][::-1]])
    p=gaussian_filter1d(extended,3.,axis=0)[pad:-pad]
    p[0]=start;p[-1]=goal
    curve=make_interp_spline(grid,p,k=3)
    sample=np.linspace(0,grid[-1],max(300,int(grid[-1]/.0005)))
    p,v,a=curve(sample),curve(sample,1),curve(sample,2)
    curvature=abs(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.maximum(np.linalg.norm(v,axis=1),1e-12)**3
    return p,dict(clearance_band=('near','middle','far')[band],pulley_radii_m=radii,
        drift_per_turn_m=[0.]*len(arcs),maximum_curvature_per_m=float(curvature.max()),
        recipe='taut_pulleys.centripetal.style_F.v2',connector_hairpins=[],
        attempted_stones=[i for i,_,_ in stops])


def swept_turns(points,centers):
    values={}
    for identity,center in centers.items():
        rel=np.asarray(points)[:,:2]-center
        d=np.arctan2(rel[:-1,0]*rel[1:,1]-rel[:-1,1]*rel[1:,0],np.sum(rel[:-1]*rel[1:],axis=1))
        values[identity]=float(d.sum()/(2*np.pi))
    return values


def assembled_circling_path(points,source_prefix=None):
    """Keep the real preparation prefix when grading an expert proposal.

    A straight holder-to-start chord can cross a stone even though the
    executed preparation went safely around it. It is not a physical path.
    """
    from .path import HOLDER,HEIGHT
    p=np.asarray(points,float)
    if p.shape[1]==2:p=np.c_[p,np.full(len(p),HEIGHT)]
    prefix=np.array([np.r_[HOLDER,HEIGHT]]) if source_prefix is None else np.asarray(source_prefix,float)
    return np.vstack([prefix,p,np.r_[HOLDER,HEIGHT]])


# Stars live seven seconds and the drawing moves at least about .12 m/s, so the
# preparation trail can only meet the first stretch of the stroke.
PREFIX_VISIBLE_PATH_M=.84
# The last stretch rises above the star band on its way into the socket.
UNDRAWN_RETURN_M=.05


def _drawn_points(points):
    p=np.asarray(points)[:,:2]
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    if s[-1]<=2*UNDRAWN_RETURN_M:return p
    keep=s<=s[-1]-UNDRAWN_RETURN_M
    return np.vstack([p[keep],[np.interp(s[-1]-UNDRAWN_RETURN_M,s,p[:,j]) for j in range(2)]])


def checked_drawing_path(points,drawing_prefix=None):
    """The stroke as a viewer can see it, optionally joined to the live prefix."""
    p=_drawn_points(points)
    if drawing_prefix is None:return p
    prefix=np.asarray(drawing_prefix)[:,:2];emitted=list(prefix.copy())
    last=emitted[-1] if emitted else None
    # Do not join a 7 mm past trail to an over-dense future trail. Such a
    # join invented tiny polygons behind its last emitted star. The dense
    # main path is checked independently below, without sampling it away.
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    for q in p[s<=PREFIX_VISIBLE_PATH_M]:
        if last is None or np.linalg.norm(q-last)>.007:
            emitted.append(q);last=q
    return np.asarray(emitted)


def drawing_stroke_admission(points,centers,route,drawing_prefix=None):
    from .stroke_admission import admit_stroke,closed_subloops,small_curl
    # A first loop's turn can be read across the preparation it came in on.
    drawn=checked_drawing_path(points)
    whole=drawn if drawing_prefix is None else np.vstack([np.asarray(drawing_prefix)[:,:2],drawn[:,:2]])
    detail=admit_stroke(whole,centers,route,'circling',
        return_tracking_margin_m=.020 if drawing_prefix is not None else None)
    if drawing_prefix is not None:
        visible=checked_drawing_path(points,drawing_prefix)
        bad=[loop for loop in closed_subloops(visible,centers) if small_curl(loop)]
        detail['source_join_empty_curls']=len(bad)
        detail['source_join_sampling']='existing 7 mm star emission; dense main curve checked separately'
        detail['invalid_subloops'].extend(bad)
        detail['empty_curls']+=len(bad)
        detail['success']=bool(detail['success'] and not bad)
    return detail

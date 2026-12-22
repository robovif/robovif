"""Circling strokes as one smooth curve.

A guide runs through a cursive coil at each target: the pen spirals in along its direction of travel,
runs round, and spirals out toward the next stone. Curved connectors join the coils, S-bends included;
where one comes too near a stone an elastic pass eases it clear. The whole guide is faired once and
carried by a single quintic spline, so curvature is continuous from the holder to the socket. Timing
is the oracle's.

Admission reads only what the judge or physics asks (turns, contact, clearance, workspace,
curvature the arm can track) and no small curl.
"""
import numpy as np

CONTACT_M=.034            # the judge's stone contact radius (path.R_INNER)
CLEARANCE_M=.038          # contact plus 4 mm for tracking, measured on the final curve
GUIDE_CLEARANCE_M=.052    # what the elastic pass asks of the guide, since fairing pulls curves inward
SHOULDER_M=.067           # coil ends spiral out to here, inside the 75 mm turn disk
LEG_SWEEP=.93             # rad a connector adds to the count inside the disk, both ends together
TURN_MARGIN=.30           # rad kept clear of a whole-turn count on either side, by construction
CORRECTIONS=3             # times one draw's exits are moved before a fresh draw
COUNT_ROOM=.40            # rad the final curve must keep from a whole count; native tracking moves it this much
WORKSPACE=np.array([.233,.165])
SPACING_M=.007
RETURN_CLEARANCE_M=.052
RETURN_GUIDE_CLEARANCE_M=.066
NEAR_ENTRY_RAD=1.1
MAX_CURVATURE=95.         # plan curvature; the oracle's 3D bound is 105


LIFT_READY_M=.080        # plan distance the tilt needs: a nearly still tip lets translation and payload rotation cancel
LIFT_RADII=(.055,.040,.075)  # the turn out of the rise
LIFT_MAX_ARC=np.deg2rad(100.)
LIFT_LEAD_M=.030         # the pen keeps this heading into the stroke
LIFT_STONE_GAP_M=.050    # contact plus tracking room plus what fairing takes


def lift_off(route,centers,lifted,rising):
    """Where the tilt ends, the heading it leaves with, its plan length, and whether it starts from rest.

    A turn out of the rise of up to LIFT_MAX_ARC runs along one arc. A larger one (a clockwise
    loop on a stone beside the holder needs nearly a reversal, and the stone leaves no room
    for an arc) rests at the top of the rise and leaves straight, as the return rests at the socket.
    """
    from .circling_eval import LOOPS
    lifted=np.asarray(lifted,float)[:2];start=_unit(rising);start_angle=float(np.arctan2(start[1],start[0]))
    first=next(i for i,a in route if LOOPS[a]);center=np.asarray(centers[first],float);sign=np.sign(LOOPS[dict(route)[first]])
    others=[np.asarray(c,float) for i,c in centers.items() if i!=first]
    def aim_from(point):
        away=center-point;distance=max(float(np.linalg.norm(away)),1e-9)
        return float(np.arctan2(away[1],away[0])-sign*np.arcsin(min(.060,.95*distance)/distance)),distance
    def arc(turn,radius,extra):
        n=max(8,int(abs(turn)*radius/.004)+1);a=start_angle+turn*np.linspace(0.,1.,n);side=np.sign(turn) or 1.
        points=lifted+side*radius*np.c_[np.sin(a)-np.sin(start_angle),np.cos(start_angle)-np.cos(a)]
        heading=np.array([np.cos(a[-1]),np.sin(a[-1])])
        return np.vstack([points,points[-1]+heading*extra]),heading
    def clear(points):
        step=np.asarray(points)
        return (min((float(np.linalg.norm(step-c,axis=1).min()) for c in others),default=1.)>=LIFT_STONE_GAP_M
                and float(np.linalg.norm(step-center,axis=1).min())>=.046 and np.all(abs(step)<=WORKSPACE-.004))
    room=aim_from(lifted)[1];cap=max(.045,.55*float(np.sqrt(max(room**2-min(.060,.8*room)**2,0.))))
    fallback=None
    for offset in (0.,*[o*step*np.pi/12 for step in range(1,7) for o in (1.,-1.)]):
        aim=aim_from(lifted)[0];turn=(aim+offset-start_angle+np.pi)%(2*np.pi)-np.pi
        if abs(turn)>LIFT_MAX_ARC:
            heading=np.array([np.cos(aim+offset),np.sin(aim+offset)]);run=min(LIFT_READY_M,cap)
            points=lifted+np.linspace(0.,run+LIFT_LEAD_M,12)[:,None]*heading
            result=lifted+heading*run,heading*LIFT_LEAD_M,run,True
            if fallback is None:fallback=result
            if clear(points):return result
            continue
        for radius in LIFT_RADII:
            aim=aim_from(lifted)[0]
            for _ in range(3):
                turn=(aim+offset-start_angle+np.pi)%(2*np.pi)-np.pi
                aim=aim_from(arc(turn,radius,0.)[0][-1])[0]
            tight=max(.025,min(radius,cap/max(abs(turn),1e-6)))
            run=float(abs(turn)*tight);extra=max(0.,min(LIFT_READY_M,cap)-run)
            points,heading=arc(turn,tight,extra)
            result=points[-1],heading*LIFT_LEAD_M,run+extra,False
            if fallback is None:fallback=result
            if clear(np.vstack([points,points[-1]+heading*LIFT_LEAD_M])):return result
    return fallback


def lift_velocities(rising,length,lead,rest=False):
    """End velocities of the tilt curve per unit parameter, so the Hermite follows the arc without a hook.

    Plan handles match the arc's length. The rise's height rate stays as it was: a longer
    handle along the axis would hump the wand above the workspace.
    """
    rising=np.asarray(rising,float);plan=_unit(rising[:2])*length
    start=np.zeros(3) if rest else np.r_[plan,rising[2]*.04];end=np.r_[_unit(lead)*length,0.]
    return start,end


def _unit(v):
    return np.asarray(v,float)/max(float(np.linalg.norm(v)),1e-12)


def coil_sweep(enter,leave,sign,turns):
    """Angle run from enter to leave, the way the pen turns, counted as exactly this many turns."""
    between=float(sign*(leave-enter))%(2*np.pi)
    lowest=2*np.pi*turns+TURN_MARGIN-LEG_SWEEP
    highest=2*np.pi*(turns+1)-TURN_MARGIN-LEG_SWEEP
    sweep=between+2*np.pi*max(0.,np.ceil((lowest-between)/(2*np.pi)))
    return sweep if sweep<=highest else None


def coil_style(rng):
    """One demonstration's hand on one coil, kept while the entry and exit settle."""
    return dict(enter=float(rng.uniform(-.35,.35)),leave=float(rng.uniform(-.35,.35)),radius=float(rng.uniform(.055,.063)),
                ell=float(rng.uniform(.96,1.04)),tight=float(rng.uniform(.5,.8)),phase=float(rng.uniform(0,2*np.pi)))


def coil_points(center,sign,turns,arrive,depart,style):
    """A cursive coil. An exit that lands on a whole-turn count leaves a little later instead."""
    enter=np.arctan2(arrive[1],arrive[0])-sign*np.pi/2+style['enter']
    leave=np.arctan2(depart[1],depart[0])-sign*np.pi/2+style['leave']
    for nudge in (0.,.35,.7):
        sweep=coil_sweep(enter,leave+sign*nudge,sign,turns)
        if sweep is not None:break
    n=max(60,int(sweep/.10));u=np.linspace(0.,1.,n);theta=enter+sign*sweep*u
    radius,ell=style['radius'],style['ell'];fade=np.sin(np.pi*u)**2
    rho=radius*(1+fade*(.03*np.sin(2*theta+style['phase'])+.02*np.sin(3*theta-style['phase'])))
    angle=sweep*u
    rho=rho+(SHOULDER_M-radius)*np.exp(-angle/style['tight'])+(SHOULDER_M-radius)*np.exp(-(sweep-angle)/style['tight'])
    # Passes of a coil sit apart: the centre swings one way, then the other, and comes back.
    swing=np.array([np.cos(enter),np.sin(enter)])*(.006*np.sin(2*np.pi*u)*fade)[:,None]
    return center+swing+rho[:,None]*np.c_[np.cos(theta),ell*np.sin(theta)]


def connector(p,tangent_p,q,tangent_q,rng):
    """A cubic with the given end headings and a seeded sideways S."""
    chord=float(np.linalg.norm(q-p));n=max(8,int(chord/.004))
    u=np.linspace(0.,1.,n)[:,None]
    h00,h10,h01,h11=2*u**3-3*u**2+1,u**3-2*u**2+u,-2*u**3+3*u**2,u**3-u**2
    # A heading against the chord needs a longer handle, or the cubic folds into a cusp instead of a U-turn.
    way=(q-p)/max(chord,1e-9)
    handle_p=chord*(1.+float(1.-tangent_p@way));handle_q=chord*(1.+float(1.-tangent_q@way))
    curve=h00*p+h10*tangent_p*handle_p+h01*q+h11*tangent_q*handle_q
    side=np.array([-way[1],way[0]])
    bend=float(rng.uniform(-1,1))*min(.030,.12*chord)
    return curve+bend*np.sin(2*np.pi*u)*side[None]*np.sin(np.pi*u)


def ease_clear(path,pinned,stones,return_start=None):
    """Elastic pass: free points relax toward their neighbours and are pushed out of each stone's clearance.

    The return keeps more room, since the tilt toward the socket deflects the tip there.
    """
    p=np.asarray(path,float).copy()
    wanted=np.full(len(p),GUIDE_CLEARANCE_M)
    if return_start is not None:wanted[return_start:]=RETURN_GUIDE_CLEARANCE_M
    for _ in range(120):
        relaxed=p.copy();relaxed[1:-1]=.5*p[1:-1]+.25*(p[:-2]+p[2:])
        p[~pinned]=relaxed[~pinned]
        moved=False
        for stone in stones:
            r=p-stone;d=np.linalg.norm(r,axis=1);near=(d<wanted)&~pinned
            if near.any():
                p[near]=stone+r[near]/np.maximum(d[near],1e-9)[:,None]*wanted[near,None];moved=True
        p=np.clip(p,-(WORKSPACE-.004),WORKSPACE-.004)
        if not moved and _>10:break
    return p


def draw_guide(start,goal,stops,centers,rng,*,start_heading,last_exit_shift=0.,exit_shifts=None):
    """The rough guide through every coil, before fairing, as (points, free-to-move mask)."""
    start=np.asarray(start,float);goal=np.asarray(goal,float)
    heading=None if start_heading is None else _unit(start_heading)
    tail=goal  # any arrival direction: the socket's axis matters only below this point, in the oracle's seat keys
    way=[start]+[centers[i] for i,_,_ in stops]+[tail]
    styles=[coil_style(rng) for _ in stops]
    if stops:styles[-1]['leave']+=stops[-1][1]*last_exit_shift
    for j,shift in (exit_shifts or {}).items():styles[j]['leave']+=stops[j][1]*shift
    # A stone beside the lift-off: join its loop further round, past the point the pen is already heading for.
    if stops and np.linalg.norm(start-centers[stops[0][0]])<SHOULDER_M+.040:
        styles[0]['enter']=stops[0][1]*NEAR_ENTRY_RAD
    # The heading each coil meets depends on where its neighbours end, so settle them in two passes.
    coils=[None]*len(stops)
    for _ in range(2):
        for j,(identity,sign,turns) in enumerate(stops):
            came=way[j] if j==0 or coils[j-1] is None else coils[j-1][-1]
            goes=way[j+2] if j+1==len(stops) or coils[j+1] is None else coils[j+1][0]
            arrive=_unit(way[j+1]-way[j]) if coils[j] is None else _unit(coils[j][0]-came)
            depart=_unit(way[j+2]-way[j+1]) if coils[j] is None else _unit(goes-coils[j][-1])
            coils[j]=coil_points(centers[identity],sign,turns,arrive,depart,styles[j])
    pieces=[];pinned=[];at=start
    leaving=heading if heading is not None else _unit(coils[0][0]-start) if coils else _unit(tail-start)
    for j,coil in enumerate(coils):
        arriving=_unit(coil[1]-coil[0])
        link=connector(at,leaving,coil[0],arriving,rng)
        pieces.append(link[:-1]);pinned.append(np.zeros(len(link)-1,bool))
        pieces.append(coil);pinned.append(np.ones(len(coil),bool))
        at=coil[-1];leaving=_unit(coil[-1]-coil[-2])
    arriving=_unit(_unit(tail-at)+.5*leaving)  # the least turning from where the last coil ends
    link=connector(at,leaving,tail,arriving,rng)
    pieces.append(link[1:]);pinned.append(np.zeros(len(link)-1,bool))
    points=np.vstack(pieces);mask=np.concatenate(pinned);mask[0]=True;mask[-1]=True
    return_start=len(points)-len(link)+1
    return points,mask,return_start


def fair_spline(points,start,goal,rng,*,softer=1.):
    """One quintic spline through the faired guide; returns dense points and the largest curvature."""
    from scipy.interpolate import make_interp_spline
    from scipy.ndimage import gaussian_filter1d
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    keep=np.r_[True,np.diff(s)>1e-10];points=points[keep];s=s[keep]
    u=np.linspace(0,s[-1],max(20,int(s[-1]/SPACING_M)))
    guide=np.c_[np.interp(u,s,points[:,0]),np.interp(u,s,points[:,1])]
    sigma=float(rng.uniform(2.5,3.1))*softer;pad=int(np.ceil(4*sigma))
    extended=np.vstack([2*guide[0]-guide[1:pad+1][::-1],guide,2*guide[-1]-guide[-pad-1:-1][::-1]])
    guide=gaussian_filter1d(extended,sigma,axis=0,mode='nearest')[pad:-pad]
    guide[0]=start;guide[-1]=goal
    spline=make_interp_spline(u,guide,k=5)
    dense=np.linspace(0,u[-1],max(800,int(u[-1]/.0005)))
    v,a=spline(dense,1),spline(dense,2);speed=np.linalg.norm(v,axis=1)
    return spline(dense),float(np.max(abs(v[:,0]*a[:,1]-v[:,1]*a[:,0])/np.maximum(speed,1e-12)**3))


def swept_in_a_visit(points,center):
    """Largest absolute angle swept in one visit to this stone's turn disk, as the judge accumulates it."""
    from .loop_lights import DISK_RADIUS_M
    r=np.asarray(points)[:,:2]-center;inside=np.sum(r*r,axis=1)<=DISK_RADIUS_M**2
    step=np.r_[0.,np.arctan2(r[:-1,0]*r[1:,1]-r[:-1,1]*r[1:,0],np.sum(r[:-1]*r[1:],axis=1))]*inside*np.r_[False,inside[:-1]]
    return max((abs(float(v.sum())) for v in np.split(step,np.flatnonzero(~inside))),default=0.)


def turns_clear_of_a_whole_count(points,stops,centers):
    """The executed tip runs a little off this curve, so each visit's count must not be nearly another."""
    return all(2*np.pi*turns+COUNT_ROOM<=swept_in_a_visit(points,centers[identity])<=2*np.pi*(turns+1)-COUNT_ROOM
               for identity,_,turns in stops)


def exit_corrections(points,stops,centers):
    """How far each coil's exit should move to bring its count to the middle of its window; empty if all are fine."""
    corrections={}
    for j,(identity,_,turns) in enumerate(stops):
        swept=swept_in_a_visit(points,centers[identity])
        if not 2*np.pi*turns+COUNT_ROOM<=swept<=2*np.pi*(turns+1)-COUNT_ROOM:
            corrections[j]=2*np.pi*(turns+.5)-swept
    return corrections


def circling_guide(route,centers,seed,*,start,goal,goal_direction=None,source_prefix=None,drawing_prefix=None,start_heading=None,attempts=40):
    """The first seeded stroke that today's rules admit."""
    from vifbench.core.oracle import OracleIncompletableError
    from .circling_eval import LOOPS,turn_events
    from .evaluator import evaluate_path
    from .path import HEIGHT
    from .paths_v2 import holder_clearance
    from .room_strokes import assembled_circling_path,drawing_stroke_admission,swept_turns
    from .topology import minimum_segment_radius
    start=np.asarray(start,float);goal=np.asarray(goal,float)
    centers={k:np.asarray(v,float) for k,v in centers.items()};stones=list(centers.values())
    rng=np.random.default_rng(seed);failures={}
    stops=[(i,1 if LOOPS[a]>0 else -1,abs(LOOPS[a])) for i,a in route if LOOPS[a]]
    before=np.empty((0,2)) if drawing_prefix is None or not len(drawing_prefix) else np.asarray(drawing_prefix)[:,:2]
    expected=[(i,int(np.sign(LOOPS[a]))) for i,a in route for _ in range(abs(LOOPS[a]))]
    def refuse(reason):failures[reason]=failures.get(reason,0)+1
    shifts={};corrected=0;state=None
    for attempt in range(attempts):
        if state is not None:rng.bit_generator.state=state  # the same hand, with its exits moved
        else:shifts={};corrected=0
        state=None;drawing=rng.bit_generator.state
        # A last coil that keeps leaving too tightly runs on further round.
        shift=float(rng.uniform(0.,1.6)) if failures.get('curvature',0)>=2 else 0.
        rough,mask,return_start=draw_guide(start,goal,stops,centers,rng,start_heading=start_heading,last_exit_shift=shift,exit_shifts=shifts)
        rough=ease_clear(rough,mask,stones,return_start)
        p,curvature=fair_spline(rough,start,goal,rng,softer=1.+failures.get('curvature',0)/12)  # only a draw too tight to track gets more fairing
        if curvature>MAX_CURVATURE:refuse('curvature');continue
        if np.any(abs(p)>WORKSPACE):refuse('workspace');continue
        minimum=min(float(minimum_segment_radius(p,c).min()) for c in stones)
        if minimum<CLEARANCE_M:refuse('clearance');continue
        # The tilt toward the socket deflects the tip on the return (native trace), so it keeps more room from stones it only passes.
        r=p-centers[stops[-1][0]];tail=p[int(np.flatnonzero(np.sum(r*r,axis=1)<=.075**2)[-1]):]
        if len(tail)>1 and any(float(minimum_segment_radius(tail,c).min())<RETURN_CLEARANCE_M for i,c in centers.items() if i!=stops[-1][0]):refuse('return clearance');continue
        points=np.c_[p,HEIGHT+holder_clearance(p)]
        whole=np.vstack([before,p])
        corrections=exit_corrections(whole,stops,centers)
        if corrections:
            refuse('too near a whole turn')
            if corrected<CORRECTIONS:
                for j,value in corrections.items():shifts[j]=shifts.get(j,0.)+value
                corrected+=1;state=drawing
            continue
        good,detail=evaluate_path(assembled_circling_path(points,source_prefix),centers,route,primitive=True)
        if not good:refuse(detail['reason']);continue
        events=turn_events(np.vstack([before,p]),centers,tuple(map(tuple,route)))
        if [(i,sign) for _,i,sign in events]!=expected:refuse('turn order');continue
        admission=drawing_stroke_admission(points,centers,route,drawing_prefix)
        if not admission['success']:refuse('small curl');continue
        from scipy.interpolate import make_interp_spline
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))];keep=np.r_[True,np.diff(arc)>1e-10]
        spatial=make_interp_spline(arc[keep],points[keep],k=3);v,acc=spatial(arc[keep],1),spatial(arc[keep],2)
        curvature3=float(np.max(np.linalg.norm(np.cross(v,acc),axis=1)/np.maximum(np.linalg.norm(v,axis=1),1e-12)**3))
        return p,dict(maximum_curvature_per_m=curvature,max_3d_curvature_per_m=curvature3,max_abs_curvature_per_m=curvature,
            seed=int(seed),attempts=attempt+1,heights=points[:,2],
            length_m=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),minimum_stone_radius_m=minimum,
            swept_turns=swept_turns(p,centers),continuity='C4 quintic spline',mission_type='circling',stroke_admission=admission,
            last_closure_index=max(0,events[-1][0]-len(before)) if events else 0,recipe='one_spline_cursive.v1',
            pulley_radii_m=[],hairpin_degrees=[],via_pulleys=0,s_bends=0,fallback=False)
    raise OracleIncompletableError('No smooth stroke: '+str(failures))

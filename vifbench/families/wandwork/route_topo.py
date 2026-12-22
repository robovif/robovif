"""Loop-free paths between opposite ends, with one side per stone.

Route missions are maps from rune identities to U/D (board above/below).
Their cut word is derived in each scene, so rearranging the runes does not
turn an instruction into a copied arm trajectory. Circling uses its own grammar.
"""
from functools import lru_cache
import itertools
import numpy as np

SIDES = ('U', 'D')
# The predecessor's ordered C/W action-pair units have no meaning for a side
# map. Route holds out rune identities r6/r7; new pair units need a design review.
PAIR_HOLDOUTS = ()


def canonical(route):
    return tuple(sorted(tuple(x) for x in route))


def units(route):
    route = dict(route)
    return ([i for i in route if i in ('r6', 'r7')] +
            [pair for pair in PAIR_HOLDOUTS if all(route.get(i) == a for i, a in pair)])


def valid(route, centers):
    try:
        route = tuple(tuple(x) for x in route)
        return (3 <= len(route) <= 4 and len(route) == len(centers)
                and len(dict(route)) == len(route) and set(dict(route)) == set(centers)
                and all(a in SIDES for _, a in route))
    except (TypeError, ValueError):
        return False


def word(route, centers):
    """All cuts go upward. Right-to-left crossings have sign -1.

    Below is the empty generator, above contributes one. Identities are
    ordered by the scene's cut positions, not by a fitted path shape.
    """
    choices = dict(route)
    return tuple((i, -1) for i in sorted(centers, key=lambda i: -centers[i][0])
                 if choices[i] == 'U')


def arrangement(n, template):
    """Staggered 2D scatter with ordered, disjoint cuts and side corridors."""
    family, index = template.split('_')
    index = int(index)
    x = np.linspace(.120 if n == 3 else .135, -.120 if n == 3 else -.135, n)
    # Distinct columns keep the upward cuts disjoint. Alternating rows use
    # the same vertical room as circling, including on three-stone boards.
    y = np.array([.065, -.075, .070] if n == 3 else [.025, -.075, .075, .025])
    if index % 2: y = y[::-1].copy()
    y += (.002 if family == 'held' else .001)*np.sin(np.arange(n)*1.71+index*.8)
    return np.c_[x, y]


@lru_cache(maxsize=1)
def allocation():
    """600 scenes reuse a finite side-choice bank; 150 combinations are unseen.

    The old 1,800 unique wrap missions do not apply to this smaller grammar.
    Validation and held-out layouts reuse the corresponding training missions.
    """
    rng = np.random.default_rng(20261031)
    all_ids = tuple(f'r{i}' for i in range(8))
    safe = []
    held = []
    for n in (3, 4):
        for inventory in itertools.combinations(all_ids, n):
            for sides in itertools.product(SIDES, repeat=n):
                mission = tuple(zip(inventory, sides))
                if len(set(sides))==1:continue  # A copied path cannot distinguish these.
                (held if units(mission) else safe).append(mission)
    rng.shuffle(safe)
    groups = {}
    for mission in safe:
        groups.setdefault(tuple(i for i, _ in mission), []).append(mission)
    def row(seed, missions, held_scene=False):
        return dict(scene_seed=seed, inventory=tuple(i for i, _ in missions[0]),
                    missions=tuple(missions),
                    template=('held_' if held_scene else 'train_')+str(seed%6))
    def draw(ms):
        from .split import copy_admissible
        for _ in range(1000):
            chosen=[ms[int(k)] for k in rng.choice(len(ms),3,replace=False)]
            if copy_admissible(tuple(i for i,_ in chosen[0]),chosen):return chosen
        raise RuntimeError('no copy-safe route siblings')
    unseen_rows = []
    for j in range(50):
        options = [ids for ids, ms in groups.items() if len(ms) >= 6]
        ids = options[int(rng.integers(len(options)))]
        for _ in range(1000):
            chosen=draw(groups[ids])
            remaining=[m for m in groups[ids] if m not in chosen]
            from .split import copy_admissible
            if len(remaining)!=3 or copy_admissible(ids,remaining):break
        else:raise RuntimeError('route reservation exhausted')
        unseen_rows.append(row(30000+j, chosen))
        groups[ids]=[m for m in groups[ids] if m not in chosen]
    groups = {ids: ms for ids, ms in groups.items() if len(ms) >= 3}
    training = []
    for j in range(600):
        options = [ids for ids in groups if len(ids) == 3+j%2]
        ids = options[int(rng.integers(len(options)))]
        training.append(row(10000+j, draw(groups[ids])))
    held_groups = {}
    for mission in held:
        held_groups.setdefault(tuple(i for i, _ in mission), []).append(mission)
    choices = [ms for ms in held_groups.values() if len(ms) >= 3]
    held_rows = [row(40000+j, draw(ms))
                 for j, ms in enumerate(choices[j%len(choices)] for j in range(50))]
    return {'train': training,
            'validation': [row(10600+j, training[j]['missions']) for j in range(30)],
            'heldout_scene': [row(20000+j, training[j]['missions'], True) for j in range(50)],
            'unseen_combinations': unseen_rows, 'heldout_mission': held_rows}


@lru_cache(maxsize=1)
def spare_allocation():
    """Five spare rows per eval split for refused-case replacement without altering primary cases."""
    base = allocation()
    training = base['train']
    primary_unseen = base['unseen_combinations']
    primary_held = base['heldout_mission']
    def row(seed, missions, held_scene=False):
        return dict(scene_seed=seed, inventory=tuple(i for i, _ in missions[0]),
                    missions=tuple(missions),
                    template=('held_' if held_scene else 'train_')+str(seed%6))
    return {
        'validation': [row(10630+j, training[30+j]['missions']) for j in range(5)],
        'heldout_scene': [row(20050+j, training[50+j]['missions'], True) for j in range(5)],
        # All 330 safe route missions are split 179 train + 150 unseen (+1 leftover), so spare
        # unseen seeds pair fresh scene layouts with unseen-pool triples (100% disjoint from train).
        'unseen_combinations': [row(30050+j, primary_unseen[j]['missions']) for j in range(5)],
        'heldout_mission': [row(40050+j, primary_held[j]['missions']) for j in range(5)],
    }


def _template_guide(route, centers, seed, source, source_axis, seat, seat_axis,*,buffered=False):
    """C2 pass-through curve, with axial tangents at both seat transfers."""
    from scipy.interpolate import BPoly
    from .topology import minimum_segment_radius
    rng = np.random.default_rng(seed)
    order = sorted(centers, key=lambda i: -centers[i][0])
    nodes = [np.asarray(source)]
    for j,i in enumerate(order):
        x, y = centers[i]
        outer=j in (0,len(order)-1)
        offset = rng.uniform(.066,.068) if outer else rng.uniform(.052,.054)
        offset *= 1 if dict(route)[i] == 'U' else -1
        nodes.append(np.array([x, y+offset, (.080 if outer else .058)+rng.uniform(-.0008, .0008)]))
    nodes.append(np.asarray(seat))
    tangents = [np.asarray(source_axis)] + [np.array([-1., 0., 0.]) for _ in order] + [-np.asarray(seat_axis)]
    pieces = []
    maximum = 0.
    segment_curvatures=[]
    buffered_segments=[]
    for j, (a, b) in enumerate(zip(nodes, nodes[1:])):
        # Interior x is exactly linear. Endpoint curves turn into the axial
        # direction before insertion, without an end-of-stroke hook.
        scale = abs(b[0]-a[0])
        t = np.linspace(0., 1., 201)
        proposals=[(scale*left,scale*right) for left in (.8,1.,1.5,2.,2.5)
                   for right in (.8,1.,1.5,2.,2.5)]
        if j==0 or j==len(nodes)-2:
            proposals=[(axial,lateral) if j==0 else (lateral,axial)
                       for axial in (.06,.08,.10,.12,.14,.16)
                       for lateral in (.04,.06,.08,.10,.12)]
        candidates=[]
        for left,right in proposals:
            va,vb=tangents[j]*left,tangents[j+1]*right
            curve=BPoly.from_derivatives([0.,1.],[[a,va,np.zeros(3)],[b,vb,np.zeros(3)]])
            p,v,acc=curve(t),curve(t,1),curve(t,2)
            curvature=_curvature(p,v,acc)
            collar=min(float(minimum_segment_radius(p[:,:2],c).min()) for c in centers.values())
            if collar<.038 or p[:,2].min()<.040 or p[:,2].max()>.090:continue
            if np.any(abs(p[:,:2])>[.240,.174]):continue
            candidates.append((float(curvature.max()),p))
        if buffered and j in (0,len(nodes)-2) and (not candidates or min(item[0] for item in candidates)>105.):
            joined=(_buffered_join(True,a,np.asarray(source_axis),b,tangents[j+1],np.zeros(3),centers)
                    if j==0 else _buffered_join(False,b,-np.asarray(seat_axis),a,tangents[j],np.zeros(3),centers))
            if joined is not None:
                candidates.append(joined);buffered_segments.append(j)
        if not candidates:raise ValueError('no clear smooth route join '+str((j,a.tolist(),b.tolist())))
        curvature,p=min(candidates,key=lambda item:item[0])
        maximum = max(maximum,curvature)
        segment_curvatures.append(curvature)
        pieces.append(p if j == 0 else p[1:])
    points = np.vstack(pieces)
    minimum = min(float(minimum_segment_radius(points[:, :2], c).min()) for c in centers.values())
    return points, {'seed': int(seed), 'maximum_curvature_per_m': maximum,
                    'segment_curvature_per_m':segment_curvatures,'buffered_template_segments':buffered_segments,
                    'minimum_stone_radius_m': minimum,
                    'length_m': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())}


def _curvature(p, v, acc):
    """Bound both the spatial stroke and its visible board projection."""
    k3=np.linalg.norm(np.cross(v,acc),axis=1)/np.maximum(np.linalg.norm(v,axis=1),1e-12)**3
    planar=np.linalg.norm(v[:,:2],axis=1)
    k2=abs(v[:,0]*acc[:,1]-v[:,1]*acc[:,0])/np.maximum(planar,1e-12)**3
    return np.maximum(k3,k2)


def _buffered_join(at_start,anchor,axis,q,tangent,second,centers):
    """Turn outside the end column before crossing its stone's side corridor."""
    from scipy.interpolate import BPoly
    from .topology import minimum_segment_radius
    candidates=[];t=np.linspace(0.,1.,241)
    for offset in (.045,.060,.075):
        corner=q+np.array([offset if at_start else -offset,0.,0.])
        for axial in (.04,.08,.12,.16):
            end=[anchor,axis*axial,np.zeros(3)]
            for bend in (.04,.08,.12,.16):
                middle=[corner,np.array([-bend,0.,0.]),np.zeros(3)]
                for lateral in (.04,.06,.10,.14):
                    interior=[q,tangent*lateral,second*lateral*lateral]
                    nodes=[end,middle,interior] if at_start else [interior,middle,end]
                    chunks=[];maximum=0.
                    for a,b in zip(nodes,nodes[1:]):
                        if (np.linalg.norm(a[0][1:]-b[0][1:])<1e-12
                            and np.linalg.norm(np.r_[a[1][1:],b[1][1:],a[2],b[2]])<1e-12):
                            # A taut horizontal connector is a straight line.
                            # Large Hermite endpoint speeds can fold back on
                            # that line; joint reconstruction turns the fold
                            # into a tiny empty curl. Keep its spatial path
                            # exactly monotone, independent of timing.
                            p=a[0]+t[:,None]*(b[0]-a[0])
                            v=np.broadcast_to(b[0]-a[0],p.shape);acc=np.zeros_like(p)
                        else:
                            curve=BPoly.from_derivatives([0.,1.],[a,b])
                            p,v,acc=curve(t),curve(t,1),curve(t,2)
                        k=float(_curvature(p,v,acc).max())
                        if (not np.isfinite(k) or k>105. or np.linalg.norm(v,axis=1).min()<1e-6
                            or p[:,2].min()<.040 or p[:,2].max()>.090
                            or np.any(abs(p[:,:2])>[.240,.174])
                            or any(minimum_segment_radius(p[:,:2],c).min()<.039 for c in centers.values())):
                            break
                        maximum=max(maximum,k);chunks.append(p)
                    if len(chunks)==2:
                        candidates.append((maximum,np.vstack([chunks[0][:-1],chunks[1]])))
    return min(candidates,key=lambda x:x[0]) if candidates else None


def smooth_guide(route, centers, seed, source, source_axis, seat, seat_axis):
    """Preserve every existing success; retry only refused endpoint geometry."""
    try:
        return _smooth_guide(route,centers,seed,source,source_axis,seat,seat_axis)
    except ValueError as refusal:
        points,detail=_smooth_guide(route,centers,seed,source,source_axis,seat,seat_axis,buffered=True)
        return points,dict(detail,buffered_endpoints=True,original_refusal=str(refusal))


def _smooth_guide(route, centers, seed, source, source_axis, seat, seat_axis,*,buffered=False):
    """Natural side arcs, centripetal Catmull-Rom and C2 axial seat joins.

    Like winding_trace, check topology and clearance on each of at most 24
    seeded draws. The constrained template is a checked fallback. Quintic
    endpoint joins preserve axial pickup/insertion without a corner.
    """
    from scipy.interpolate import BPoly, make_interp_spline
    from scipy.ndimage import gaussian_filter1d
    from .natural_strokes import catmull_rom, radial_arc, connector_midpoint
    from .topology import minimum_segment_radius, crossing_word
    from .holders import holder_points, SEAT_HEIGHT
    rng=np.random.default_rng(seed)
    order=sorted(centers,key=lambda i:-centers[i][0])
    sides=dict(route)
    failures={}
    for attempt in range(24):
        from .room_strokes import draw
        stops=[(i,1 if sides[i]=='U' else -1,0) for i in order]
        try:
            planar,room_meta=draw(np.asarray(source)[:2],np.asarray(seat)[:2],stops,centers,rng)
        except ValueError:
            failures['pulley room']=failures.get('pulley room',0)+1
            continue
        distance2=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(planar,axis=0),axis=1))]
        # Leave finite endpoint shoulders for the C2 axial seat transfers.
        interior=(planar[:,0]<=centers[order[0]][0]+.001)&(planar[:,0]>=centers[order[-1]][0]-.001)
        planar=planar[interior]
        if len(planar)<5:continue
        u2=np.linspace(0,1,len(planar))
        height=.060+.018*(np.exp(-(u2/.20)**4)+np.exp(-((1-u2)/.20)**4))
        raw=np.c_[planar,height]
        distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(raw,axis=0),axis=1))]
        grid=np.linspace(0.,distance[-1],max(3,int(distance[-1]/.001)+1))
        core=np.column_stack([np.interp(grid,distance,raw[:,k]) for k in range(3)])
        # The robot reconstructs a C2 joint spline. Fair the C1 geometric
        # proposal over 4 mm so its knot curvature jumps are not reproduced.
        pad=20
        extended=np.vstack([2*core[0]-core[1:pad+1][::-1],core,2*core[-1]-core[-pad-1:-1][::-1]])
        core=gaussian_filter1d(extended,4.,axis=0)[pad:-pad]
        spline=make_interp_spline(grid,core,k=3)
        p=spline(grid);v=spline(grid,1);acc=spline(grid,2)
        maximum=float(_curvature(p,v,acc).max())
        pieces=[p]
        join_curvatures=[]
        for at_start,anchor,axis in ((True,np.asarray(source),np.asarray(source_axis)),
                                     (False,np.asarray(seat),-np.asarray(seat_axis))):
            q=p[0] if at_start else p[-1]
            tangent=v[0] if at_start else v[-1]
            second=acc[0] if at_start else acc[-1]
            candidates=[]
            for axial in (.04,.06,.08,.10,.12,.16,.20):
                for lateral in (.04,.06,.08,.10,.14):
                    endpoint=[anchor,axis*axial,np.zeros(3)]
                    interior=[q,tangent*lateral,second*lateral*lateral]
                    curve=BPoly.from_derivatives([0.,1.],[endpoint,interior] if at_start else [interior,endpoint])
                    t=np.linspace(0.,1.,241)
                    points,velocity,acceleration=curve(t),curve(t,1),curve(t,2)
                    k=float(_curvature(points,velocity,acceleration).max())
                    if k>105. or points[:,2].min()<.040 or points[:,2].max()>.090:continue
                    if np.any(abs(points[:,:2])>[.240,.174]):continue
                    if any(minimum_segment_radius(points[:,:2],c).min()<.039 for c in centers.values()):continue
                    candidates.append((k,points))
            if not candidates and buffered:
                joined=_buffered_join(at_start,anchor,axis,q,tangent,second,centers)
                if joined is not None:candidates.append(joined)
            if not candidates:break
            k,joined=min(candidates,key=lambda item:item[0])
            join_curvatures.append(k)
            maximum=max(maximum,k)
            if at_start:pieces.insert(0,joined[:-1])
            else:pieces.append(joined[1:])
        if len(join_curvatures)!=2:
            failures['axial join']=failures.get('axial join',0)+1
            continue
        points=np.vstack(pieces)
        minimum=min(float(minimum_segment_radius(points[:,:2],c).min()) for c in centers.values())
        source_holder,goal_holder=holder_points('route')
        whole=np.vstack([np.r_[source_holder,SEAT_HEIGHT],source,points,seat,np.r_[goal_holder,SEAT_HEIGHT]])
        from .route_eval import evaluate_route_path
        good,verdict=evaluate_route_path(whole,centers,word(route,centers))
        from .stroke_admission import admit_stroke
        crossing_admission=admit_stroke(whole,centers,route,'route')
        if (not good or tuple(crossing_word(points[:,:2],centers))!=word(route,centers)
                or minimum<.039 or maximum>105. or not crossing_admission['success']):
            reason=verdict['reason'] if not good else 'clearance or curvature'
            failures[reason]=failures.get(reason,0)+1
            continue
        return points,dict(room_meta,seed=int(seed),attempts=attempt+1,fallback=False,stroke_admission=crossing_admission,
            swept_turns=__import__('vifbench.families.wandwork.room_strokes',fromlist=['swept_turns']).swept_turns(whole,centers),
            recipe='taut_pulleys.centripetal.v1',maximum_curvature_per_m=maximum,
            join_curvature_per_m=join_curvatures,minimum_stone_radius_m=minimum,
            length_m=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()))
    try:
        points,detail=_template_guide(route,centers,seed,source,source_axis,seat,seat_axis,buffered=buffered)
    except ValueError as error:
        raise ValueError(str(error)+'; natural proposals: '+str(failures)) from error
    source_holder,goal_holder=holder_points('route')
    whole=np.vstack([np.r_[source_holder,SEAT_HEIGHT],points,np.r_[goal_holder,SEAT_HEIGHT]])
    from .route_eval import evaluate_route_path
    good,verdict=evaluate_route_path(whole,centers,word(route,centers))
    from .stroke_admission import admit_stroke
    crossings=admit_stroke(whole,centers,route,'route')
    if not good or detail['maximum_curvature_per_m']>120. or not crossings['success']:
        raise ValueError('no admitted natural route or template: '+str(verdict))
    return points,dict(detail,attempts=24,fallback=True,natural_rejections=failures,stroke_admission=crossings,
                       recipe='side_corridor.template.v1')

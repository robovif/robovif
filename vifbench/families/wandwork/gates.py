"""Adversarial grading of retained native paths and physical terminal state.

The labels below follow declared changes to a correct rollout; no oracle path
fit supplies ground truth. Source traces and perturbed input hashes are retained
by the command-line harness.
"""
import copy
import hashlib
import json
from dataclasses import replace
import numpy as np
from vifbench.envs.tabletop import Trajectory
from .evaluator import evaluate_path,WandworkEvaluator,RELEASE_GAP_SAMPLES
from .path import to_board,to_world,HOLDER
from .topology import encounters
from .route_eval import evaluate_route_rollout
from .grammar import route_word

def require_route_ledger(arrays):
    from .holders import ROUTE_NATIVE_LEDGER_SCHEMA,route_ledger_geometry
    marker=np.asarray(arrays.get('native_ledger_schema'))
    if marker.shape!=() or str(marker.item())!=ROUTE_NATIVE_LEDGER_SCHEMA or 'native_shaft_support' not in arrays:
        raise ValueError('incompatible route native ledger: require '+ROUTE_NATIVE_LEDGER_SCHEMA+' with native_shaft_support; old route baselines require their original evaluator')
    try:
        geometry=json.loads(str(np.asarray(arrays.get('native_ledger_geometry_json')).item()))
    except (ValueError,TypeError):
        raise ValueError('incompatible route native ledger geometry metadata') from None
    if geometry!=route_ledger_geometry():raise ValueError('incompatible route native ledger geometry metadata')
    return ROUTE_NATIVE_LEDGER_SCHEMA


def trajectory_from_arrays(arrays):
    actions=np.asarray(arrays['actions']);control_times=np.asarray(arrays['times'])
    with np.errstate(over='ignore',invalid='ignore'):
        public_actions=np.asarray(actions,dtype=np.float32)
    if (actions.ndim!=2 or actions.shape[1]!=7 or not np.isfinite(actions).all()
        or not np.isfinite(public_actions).all() or np.any(abs(public_actions[:,6])>1.)
        or control_times.shape!=(len(actions),) or not np.isfinite(control_times).all()
        or not np.allclose(control_times,.05*np.arange(1,len(actions)+1),rtol=0,atol=1e-8)):
        raise ValueError('malformed retained controls or timestamps')
    count=len(np.asarray(arrays['native_times']))
    for name in ('native_held','native_released'):
        values=np.asarray(arrays[name])
        if values.shape!=(count,) or values.dtype.kind!='b':
            raise ValueError('malformed retained contact ledger: '+name)
    for name,shape in (('native_times',(count,)),('native_tip',(count,3)),('native_stone_motion',(count,))):
        values=np.asarray(arrays[name])
        if values.shape!=shape or not np.isfinite(values).all():
            raise ValueError('malformed retained native samples: '+name)
    result=Trajectory(actions=[{'osc':a.tolist()} for a in arrays['actions']],times=arrays['times'].tolist())
    result.tool_extra['wandwork_native']=[{'time':float(t),'tip_world':p.tolist(),'held':bool(h),'released':bool(r),
        'maximum_stone_displacement_m':float(m)} for t,p,h,r,m in zip(arrays['native_times'],arrays['native_tip'],
            arrays['native_held'],arrays['native_released'],arrays['native_stone_motion'])]
    if 'native_shaft_support' in arrays:
        result.tool_extra['wandwork_native_schema']=require_route_ledger(arrays)
        result.tool_extra['wandwork_native_ledger_geometry']=json.loads(str(np.asarray(arrays['native_ledger_geometry_json']).item()))
        support=np.asarray(arrays['native_shaft_support'])
        if support.shape!=(len(result.tool_extra['wandwork_native']),3):raise ValueError('malformed retained shaft support samples')
        for row,point in zip(result.tool_extra['wandwork_native'],support):row['shaft_support_world']=point.tolist()
        for field,name,width in (('wand_quaternion_wxyz','native_wand_quaternion',4),
                                 ('wand_free_velocity','native_wand_free_velocity',6)):
            values=np.asarray(arrays.get(name))
            if values.shape!=(count,width) or not np.isfinite(values).all():
                raise ValueError('malformed retained route pose: '+name)
            for row,value in zip(result.tool_extra['wandwork_native'],values):row[field]=value.tolist()
    return result

def gate_record(case,task_index,scene,arrays,final_state):
    """Return explicit expected/observed labels for one successful native run."""
    task=replace(case.tasks[task_index],test_scene=scene)
    route=tuple(tuple(a) for a in task.mission['route'])
    centers={s['id']:np.asarray(p['xy']) for s,p in scene.parts}
    local=to_board(arrays['native_tip'])
    is_route=task.mission['mission_type']=='route'
    if is_route:require_route_ledger(arrays)
    primitive=task.mission['mission_type']!='circling'
    from .holders import holder_points,dock_positions
    seat_points=np.asarray(holder_points('route' if is_route else 'circling'))
    source_dock,destination_dock=dock_positions('route' if is_route else 'circling')
    rows=[]
    def topology(name,points,expected,mission=route):
        actual,detail=(evaluate_route_rollout(points,centers,route_word(mission,centers)) if is_route else evaluate_path(points,centers,mission,primitive=primitive))
        digest=hashlib.sha256(np.ascontiguousarray(points,dtype='<f8').tobytes()).hexdigest()
        rows.append({'case':name,'layer':'topology','expected':bool(expected),'observed':bool(actual),'detail':detail,
                     'input_sha256':digest})
    def native(name,trajectory,state,expected,scored_task=task):
        verdict=WandworkEvaluator().score(trajectory,state,scored_task)
        digest=hashlib.sha256(json.dumps({'trajectory':trajectory.to_dict(),'final_state':state,
            'mission':scored_task.mission},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        rows.append({'case':name,'layer':'native','expected':bool(expected),'observed':verdict.success,
                     'detail':{'notes':verdict.notes,'violations':verdict.violations},'input_sha256':digest})
    topology('correct_native_projection',local,True)
    trajectory=trajectory_from_arrays(arrays)
    native('correct_native_rollout',trajectory,final_state,True)
    for j,sibling in enumerate(case.tasks):
        native(f'sibling_{j}',trajectory,final_state,j==task_index,replace(sibling,test_scene=scene))
    # Topology is unchanged by smooth stand-off variation. Docked/released
    # samples are untouched, so these are not artificial noisy final rests.
    held=np.asarray(arrays['native_held'],bool)
    for amplitude in (.0002,.0005,.001):
        changed=local.copy();indices=np.flatnonzero(held)
        if len(indices):
            phase=np.linspace(0,np.pi,len(indices))
            # Keep a strict margin to every applicable upper height bound.
            near=np.min(np.linalg.norm(local[indices,None,:2]-seat_points[None,:,:],axis=2),axis=1)<=.050
            ceiling=np.where(near,.095,.090)
            available=np.maximum(0.,ceiling-local[indices,2])
            changed[indices,2]+=np.minimum(amplitude,np.min(available)/2)*np.sin(phase)**2
        topology(f'smooth_standoff_{amplitude:g}',changed,True)
    # A smooth radial twist inside each encounter disk leaves its boundary,
    # radius and integer homotopy fixed. This tests planar shape tolerance.
    for amplitude in (.003,.008):
        changed=local.copy()
        for identity,_ in route:
            c=centers[identity];rel=changed[:,:2]-c;radius=np.linalg.norm(rel,axis=1)
            weight=np.where(radius<.056,np.sin(np.pi*radius/.056)**2,0.)
            angle=amplitude*weight;co=np.cos(angle);si=np.sin(angle)
            changed[:,:2]=c+np.c_[co*rel[:,0]-si*rel[:,1],si*rel[:,0]+co*rel[:,1]]
        topology(f'smooth_planar_twist_{amplitude:g}',changed,True)
    for identity,action in route:
        if action=='A':continue
        visits=encounters(local,centers[identity])
        if not visits:
            # Route wraps may stay outside the circling interaction disk.
            shortcut=local.copy()
            shortcut[np.linalg.norm(local[:,:2]-centers[identity],axis=1).argmin(),:2]=centers[identity]
            topology('through_stone_shortcut_'+identity,shortcut,False)
            break
        begin,end,fragment=visits[0]
        # A chord need not cross the collar on an asymmetric loop. Force the
        # intended violation through the centre instead of rejecting a valid path.
        first=int(np.floor(begin));last=int(np.ceil(end))
        centre=np.r_[centers[identity],fragment[0,2]]
        shortcut=np.vstack([local[:first+1],fragment[0],centre,fragment[-1],local[last:]])
        topology('straight_shortcut_'+identity,shortcut,False)
        break
    if is_route:
        topology('side_map_serialization_order',local,True,tuple(reversed(route)))
        for j,(identity,side) in enumerate(route):
            changed=list(route);changed[j]=(identity,'D' if side=='U' else 'U')
            topology(f'wrong_side_{identity}',local,False,tuple(changed))
    else:
        swapped=(route[1],route[0],*route[2:])
        topology('wrong_order',local,False,swapped)
        for j in range(len(route)):
            changed=list(route)
            identity,action=changed[j]
            changed[j]=(identity,{'A':'C','C':'W','W':'C','C2':'W2','W2':'C2'}[action])
            topology(f'loop_instead_of_approach_{j}' if action=='A' else f'wrong_direction_{j}',local,False,tuple(changed))
            if action!='A':
                changed=list(route);changed[j]=(identity,{'C':'C2','C2':'C','W':'W2','W2':'W'}[action])
                topology(f'wrong_loop_count_{j}',local,False,tuple(changed))
                if not is_route:
                    changed[j]=(identity,'A');topology(f'approach_instead_of_loop_{j}',local,False,tuple(changed))
    topology('partial_before_first_action',np.tile(local[0],(len(local),1)),False)
    # Repeating the complete held stroke adds recorded encounters even though
    # its first run already lit every required rune.
    away=np.min(np.linalg.norm(local[:,None,:2]-seat_points[None,:,:],axis=2),axis=1)>.050
    active=np.flatnonzero(away & held)
    if len(active):
        first,last=active[0],active[-1]
        retry=np.vstack([local[:last+1],local[first:last+1],local[last+1:]])
        topology('retry_complete_stroke',retry,not is_route and all(a=='A' for _,a in route))
    for seed in range(8):
        rng=np.random.default_rng(seed)
        random=local.copy()
        random[held,:2]=rng.uniform([-.23,-.16],[.23,.16],(held.sum(),2))
        random[held,2]=.058
        topology(f'random_motion_{seed}',random,False)
    for name,key,value in [('fulfilled_then_unlit','crystal_lit',False),('unreleased','released',False),
                           ('fulfilled_then_dark_rune','lit_runes',[]),
                           ('undocked','docked',False),('unsettled','settled_seconds',.499),
                           ('late_physics_fault','physics_valid',False)]:
        state=copy.deepcopy(final_state);state[key]=value
        native(name,trajectory,state,is_route and key in ('crystal_lit','lit_runes'))
    changed=copy.deepcopy(trajectory)
    changed.tool_extra['wandwork_terminal_fault']=['adversarial late native failure']
    native('saved_late_fault',changed,final_state,False)
    changed=copy.deepcopy(trajectory)
    changed.tool_extra['wandwork_native'][len(local)//2]['maximum_stone_displacement_m']=.0020001
    native('knocked_stone_then_returned',changed,final_state,False)
    changed=copy.deepcopy(trajectory)
    native_rows=changed.tool_extra['wandwork_native']
    if len(active):
        drop_samples=max(RELEASE_GAP_SAMPLES+10,60)
        mid=int(active[len(active)//2])
        start=max(int(active[0]),min(mid-drop_samples//2,int(active[-1])+1-drop_samples))
        stop=min(int(active[-1])+1,start+drop_samples)
        for k in range(start,stop):
            native_rows[k]['held']=False;native_rows[k]['released']=True
        native('dropped_wand_mid_stroke',changed,final_state,False)
    changed=copy.deepcopy(trajectory)
    changed.tool_extra['wandwork_native'].pop(len(local)//2)
    native('missing_native_sample',changed,final_state,False)
    changed=copy.deepcopy(trajectory)
    changed.tool_extra['wandwork_native'][-1]['tip_world']=(destination_dock+np.array([.005,0.,0.])).tolist()
    native('late_undo_after_success',changed,final_state,False)
    if not is_route:
        for identity in sorted(set(centers)-{i for i,_ in route}):
            boundary=local.copy();boundary[len(local)//2]=np.r_[centers[identity]+[.059,0],.058]
            topology(f'non_target_approach_{identity}',boundary,False)
    else:
        from .paths_v2 import END
        altered=local.copy()
        # Remove the destination-seat arrival, rather than its last sample.
        near=np.linalg.norm(altered[:,:2]-END,axis=1)<.020
        altered[near,0]-=.030
        topology('path_ends_elsewhere',altered,False)
        # These attacks retain the native sample cadence/action count and
        # final claims. Expected seat geometry must defeat spoofed metadata.
        changed=copy.deepcopy(trajectory)
        before_lift=np.flatnonzero(np.linalg.norm(arrays['native_tip']-source_dock,axis=1)>.004)
        departure=int(before_lift[0]) if len(before_lift) else len(local)
        for row in changed.tool_extra['wandwork_native'][:departure]:row['tip_world']=destination_dock.tolist()
        native('route_wrong_source_side',changed,final_state,False)
        changed=copy.deepcopy(trajectory);state=copy.deepcopy(final_state)
        at_destination=np.linalg.norm(arrays['native_tip']-destination_dock,axis=1)<=.008
        for index in np.flatnonzero(at_destination):
            changed.tool_extra['wandwork_native'][int(index)]['tip_world']=source_dock.tolist()
        state['dock_world']=source_dock.tolist();state['start_holder_empty']=True
        native('route_returned_to_source_with_spoofed_dock',changed,state,False)
        changed=copy.deepcopy(trajectory)
        for index in np.flatnonzero(at_destination):
            changed.tool_extra['wandwork_native'][int(index)]['tip_world']=to_world(np.r_[END,.034]).tolist()
        native('route_never_seated',changed,final_state,False)
        state=copy.deepcopy(final_state);state['start_holder_empty']=False
        native('route_source_holder_not_empty',trajectory,state,False)
        from .holders import holder_rotations,SUPPORT_OFFSET_M
        expected_support=destination_dock+holder_rotations('route')[1][:,2]*SUPPORT_OFFSET_M
        changed=copy.deepcopy(trajectory)
        for row in changed.tool_extra['wandwork_native']:
            if row['time']>=float(final_state['timestamp'])-.5-1e-9:
                row['shaft_support_world']=(expected_support+np.array([.020,0.,0.])).tolist()
        native('route_tip_seated_but_wrong_shaft_pose',changed,final_state,False)
        # Insert a same-direction full circle at the closest held sample of
        # the first named stone. It adds a noncanceling letter to its block.
        identity,action=route[0];center=centers[identity]
        choices=np.flatnonzero(held)
        if len(choices):
            index=int(choices[np.linalg.norm(local[choices,:2]-center,axis=1).argmin()])
            rel=local[index,:2]-center;angle=np.arctan2(rel[1],rel[0])
            sign=-1 if action.startswith('W') else 1
            theta=np.linspace(angle,angle+sign*2*np.pi,401)
            circle=np.c_[center+np.linalg.norm(rel)*np.c_[np.cos(theta),np.sin(theta)],np.full(len(theta),local[index,2])]
            extra=np.vstack([local[:index+1],circle,local[index+1:]])
            topology('route_extra_same_direction_wrap',extra,False)

    return rows

def summarize(rows):
    positive=[r for r in rows if r['expected']];negative=[r for r in rows if not r['expected']]
    return {'judgments':len(rows),'positive':len(positive),'negative':len(negative),
            'false_rejects':sum(not r['observed'] for r in positive),
            'false_accepts':sum(r['observed'] for r in negative)}

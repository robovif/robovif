"""Labelled adversarial state-log cases, separate from physical qualification."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.envs.tabletop import Trajectory
from . import design as d
from .evaluator import TrainCargoEvaluator, LOADED_XY_TOL, LOADED_Z_TOL, UPRIGHT_RAD, XY_TOL, Z_TOL


def ideal_rollout(task):
    """Synthetic positive fixture; never presented as a MuJoCo oracle rollout."""
    scene=task.test_scene
    poses={p['id']:dict(xyz=[*pose['xy'],pose.get('z',0)],
                        quat=Rotation.from_euler('z',pose['yaw']).as_quat()[[3,0,1,2]].tolist())
           for p,pose in scene.parts}
    contacts=[]
    rows=d.placements(task.mission['parameters'],scene.table['build_frame']['origin'])
    used={r['id'] for r in rows}
    for row in rows:
        poses[row['id']]=dict(xyz=list(row['xyz']),quat=[1.,0.,0.,0.])
        contacts.append(dict(a=row['id'],b=row['supports'][0],xyz=list(row['xyz']),
                             normal=[0.,0.,1.],force=.4,distance=0.))
    contacts += [dict(a=p,b='table',xyz=list(poses[p]['xyz']),normal=[0.,0.,1.],force=.4,distance=0.)
                 for p in set(poses)-used]
    frame=dict(poses=poses,velocities={p:dict(linear=[0.,0.,0.],angular=[0.,0.,0.]) for p in poses},
               interval_motion={p:dict(translation=0.,rotation=0.,peak_linear=0.,peak_angular=0.) for p in poses},
               max_start_errors={p:dict(xy=0.,z=0.,angle=0.) for p in poses},
               contacts=contacts,interval_contacts=contacts,held=[],penetration=0.,max_penetration=0.,native_substeps=25)
    frames=[dict(copy.deepcopy(frame),t=(i+1)*.05) for i in range(12)]
    traj=Trajectory(actions=[dict(osc=[0.]*7) for _ in frames],times=[f['t'] for f in frames],tool_extra=dict(cargo_frames=frames))
    state=dict(family='train_cargo',scene=scene.to_dict(),frame=copy.deepcopy(frames[-1]),step_count=len(frames),
               judgement_step=None,native_fault=None,native_tick_complete=True,native_elapsed=len(frames)*.05)
    return traj,state


def adversarial_gate(trajectory,state,task,*,siblings=(),out=None):
    """Apply declared counterexamples to a valid rollout and retain verdicts."""
    evaluator=TrainCargoEvaluator(require_budget=False)
    rows=d.placements(task.mission['parameters'],task.test_scene.table['build_frame']['origin'])
    pid=rows[-1]['id'];used={r['id'] for r in rows};unused=sorted(set(d.COLORS)-used)
    records=[]
    def add(name,expected,mutate=None,early=False,whole=False,alter_state=None):
        tr,st=copy.deepcopy(trajectory),copy.deepcopy(state)
        st['judgement_step']=None
        frames=tr.tool_extra['cargo_frames']
        affected=frames[:2] if early else frames if whole else frames[-10:]
        if mutate:
            for f in affected:mutate(f)
        peak=0.
        for f in frames:
            peak=max(peak,f['max_penetration'],f['penetration'])
            f['max_penetration']=peak
        st['frame']=copy.deepcopy(frames[-1])
        if alter_state:alter_state(st)
        verdict=evaluator.score(tr,st,task)
        records.append(dict(category=name,expected=expected,actual=bool(verdict.success),reason=verdict.notes))
    def shift(f,amount):
        f['poses'][pid]['xyz'][0]=rows[-1]['xyz'][0]+amount
        f['poses'][pid]['xyz'][1]=rows[-1]['xyz'][1]
    add('correct',True)
    add('small_pose_noise',True,lambda f:shift(f,.0002))
    add('used_crate_retry',True,lambda f:shift(f,.1),early=True)
    add('fulfilled_then_undone',False,lambda f:shift(f,.03))
    add('wrong_car',False,lambda f:shift(f,.09))
    add('wrong_level',False,lambda f:f['poses'][pid]['xyz'].__setitem__(2,f['poses'][pid]['xyz'][2]+.03))
    add('held',False,lambda f:f['held'].append(pid))
    add('arm_still_touching',False,lambda f:f['interval_contacts'].append(dict(a='gripper',b=pid,xyz=[0,0,0],normal=[1,0,0],distance=0,force=.01)))
    add('moving_endpoint',False,lambda f:f['velocities'][pid]['linear'].__setitem__(0,.02))
    add('moving_between_controls',False,lambda f:f['interval_motion'][pid].__setitem__('translation',.0006))
    add('fast_small_native_excursion',False,lambda f:f['interval_motion'][pid].__setitem__('peak_linear',.02))
    add('fast_native_rotation_returned',False,lambda f:f['interval_motion'][pid].__setitem__('peak_angular',.2))
    add('angular_motion',False,lambda f:f['velocities'][pid]['angular'].__setitem__(0,.2))
    add('tipped_label_hidden',False,lambda f:f['poses'][pid].__setitem__('quat',[0.,1.,0.,0.]))
    add('no_physical_support',False,lambda f:f.__setitem__('interval_contacts',[c for c in f['interval_contacts'] if pid not in (c['a'],c['b'])]))
    def force(f):
        for c in f['interval_contacts']:
            if pid in (c['a'],c['b']):c['force']=.004
    add('support_force_below_threshold',False,force)
    def lateral(f):
        for c in f['interval_contacts']:
            if pid in (c['a'],c['b']):c['normal']=[1.,0.,0.]
    add('side_contact_is_not_support',False,lateral)
    add('outside_position_tolerance',False,lambda f:shift(f,LOADED_XY_TOL+1e-6))
    # The loaded-crate rule's own example. A wider offset of a stacked crate shows the label below it, a
    # separate rule, so the full tolerance is only claimed for a crate alone on its car.
    add('resting_against_a_rail',True,lambda f:shift(f,.0048))
    if len(rows)==1 or rows[-1]['supports'][0] not in used:
        add('inside_position_tolerance',True,lambda f:shift(f,LOADED_XY_TOL-1e-6))
    add('missing_native_tick',False,lambda f:f.__setitem__('native_substeps',24))
    add('native_fault_after_valid_prefix',False,alter_state=lambda st:st.__setitem__('native_fault','contact cap'))
    add('partial_native_tick_after_valid_prefix',False,alter_state=lambda st:st.__setitem__('native_tick_complete',False))
    add('advanced_native_clock',False,alter_state=lambda st:st.__setitem__('native_elapsed',st['native_elapsed']+.002))
    def excessive(f):f.update(penetration=.00101,max_penetration=.00101)
    add('early_penetration_repaired_later',False,excessive,early=True)
    add('last_frame_copy_from_instruction_scene',False,lambda f:shift(f,.04))
    add('random_unloaded_scene',False,lambda f:f['poses'][pid]['xyz'].__setitem__(2,0.))
    if unused:
        spare=unused[0]
        add('unused_moved_then_returned',False,lambda f:f['poses'][spare]['xyz'].__setitem__(0,f['poses'][spare]['xyz'][0]+.01),early=True)
        add('unused_transient_outward_excursion',False,lambda f:f['max_start_errors'][spare].__setitem__('xy',.0058),early=True)
        add('unused_transient_vertical_excursion',False,lambda f:f['max_start_errors'][spare].__setitem__('z',.002),early=True)
    for i,sibling in enumerate(siblings):
        if sibling.mission==task.mission:continue
        verdict=evaluator.score(trajectory,dict(state,judgement_step=None),sibling)
        records.append(dict(category=f'sibling_{i}',expected=False,actual=bool(verdict.success),reason=verdict.notes))
    result=dict(scope='synthetic state-log adversaries; physical oracle rates are separate',n=len(records),
                false_accepts=sum(r['actual'] and not r['expected'] for r in records),
                false_rejects=sum(not r['actual'] and r['expected'] for r in records),cases=records)
    if out:Path(out).write_text(json.dumps(result,indent=2)+'\n')
    return result

"""Adversarial sensor gate, anchored to successful physical oracle rollouts."""
from __future__ import annotations
import copy
import math
import numpy as np
from .evaluator import evaluate


def adversarial_gate(trace,missions,instructed):
    """No synthetic record here is presented as a physical oracle success."""
    gold=[evaluate(trace,m).success for m in missions]
    expected=[i==instructed for i in range(len(missions))]
    if gold!=expected:raise ValueError(f'gold rollout is not exclusive/successful: {gold} != {expected}')
    trials=[dict(name='physical_gold_cross_score',expected=expected,observed=gold)]
    airborne=[i for i,r in enumerate(trace['frames']) if r['pot'][2]>trace['home'][2]+.006]
    if not airborne:raise ValueError('gold has no carried interval')
    active=airborne[len(airborne)//2]
    final=np.asarray(trace['frames'][-1]['beads'])
    landed=np.flatnonzero(np.any(np.linalg.norm(final[:,None,:2]-np.asarray(trace['xy'])[None,:,:],axis=2)<=.029,axis=1)
                         &(final[:,2]>=trace['floor']+.003)&(final[:,2]<=trace['rim']-.0035)).tolist()
    if len(landed)<3:raise ValueError('gold has fewer than three landed beads')
    def trial(name,mutate,want=None):
        tr=copy.deepcopy(trace);mutate(tr)
        result=[evaluate(tr,m).success for m in missions]
        trials.append(dict(name=name,expected=want or [False]*len(missions),observed=result))
    def final_ball(tr,number):
        for r in tr['frames'][-11:]:
            for b in landed[:number]:r['beads'][b]=[.24,.21,.78]
    trial('three_spills',lambda tr:final_ball(tr,3))
    trial('fulfilled_then_undone',lambda tr:final_ball(tr,1))
    trial('native_fault',lambda tr:tr.update(native_fault='rejected physical tick'))
    trial('duplicate_finger_contact',lambda tr:tr['frames'][active].update(grip_sides=['1','1']))
    trial('lost_handle_contact',lambda tr:tr['frames'][active].update(grip_sides=['1']))
    def shifted_grip(tr):tr['frames'][active]['grip'][0]+=.02
    trial('grasp_away_from_handle',shifted_grip)
    trial('wrong_grasp_rotation',lambda tr:tr['frames'][active].update(grip_rot=np.eye(3).tolist()))
    def early_down(tr):tr['frames'][active]['pot'][2]=tr['home'][2]
    trial('intermediate_set_down',early_down)
    def rapid_second_lift(tr):
        # A 50 ms second lift after the pour, outside the final 0.5 s.
        # Its support-contact gap is below the old 0.1 s chatter allowance.
        r=tr['frames'][-12]
        if r['time']<=tr['frames'][airborne[-1]]['time']:
            raise ValueError('gold has no released interval for a second-lift attack')
        from .geometry import GRIP,GRASP_R
        r['pot']=(np.asarray(tr['home'])+[0.,0.,.007]).tolist()
        r['rot']=np.eye(3).tolist()
        r['grip']=(np.asarray(r['pot'])+GRIP).tolist()
        r['grip_rot']=GRASP_R.tolist()
        r.update(closed=True,grip_sides=['1','2'])
        tr['support_contacts']=[s for s in tr['support_contacts'] if abs(s['time']-r['time'])>.025]
    trial('rapid_second_lift_after_pour',rapid_second_lift)
    def off_mat(tr):
        for r in tr['frames'][-11:]:r['pot'][0]+=.04
    trial('pot_not_on_mat',off_mat)
    trial('pot_not_released',lambda tr:tr['frames'][-1].update(finger_free_seconds=.499))
    trial('moving_final_pot',lambda tr:tr['frames'][-1]['pot'].__setitem__(0,tr['frames'][-1]['pot'][0]+.001))
    trial('pot_hit_cup',lambda tr:tr.update(pot_cup_hits=[dict(time=2.,pair=['pot_belly','cup0_wall0'])]))
    trial('geometry_not_covered',lambda tr:tr['frames'][active].update(geometry_complete=False))
    trial('over_1mm_penetration',lambda tr:tr['frames'][active].update(penetration=.00101))
    trial('missing_packet',lambda tr:tr['frames'].pop(active))
    trial('non_boolean_grip',lambda tr:tr['frames'][active].update(closed=1))
    trial('nan_penetration',lambda tr:tr['frames'][active].update(penetration=float('nan')))
    trial('nan_joint',lambda tr:tr['frames'][active]['q'].__setitem__(0,float('nan')))
    trial('joint_limit',lambda tr:tr['frames'][active]['q'].__setitem__(0,3.))
    def joint_jump(tr):tr['frames'][active]['q'][0]+=.2
    trial('joint_jump',joint_jump)
    def prefilled(tr):
        # One bead stays in its final cup for the entire rollout.
        b=landed[0];p=tr['frames'][-1]['beads'][b]
        for r in tr['frames']:r['beads'][b]=list(p)
    trial('fill_without_outlet_or_arrival',prefilled)
    def final_only(tr):
        final=copy.deepcopy(tr['frames'][-1]);count=len(tr['frames']);start=tr['frames'][0]['time']
        tr['frames']=[dict(copy.deepcopy(final),time=start+.05*i) for i in range(count)]
    trial('copy_goal_image_state',final_only)
    # Small common translation keeps every geometric relationship and label.
    def translation(tr):
        delta=np.array([.0001,-.0001,0.])
        tr['xy']=(np.array(tr['xy'])+delta[:2]).tolist();tr['home']=(np.array(tr['home'])+delta).tolist()
        for r in tr['frames']:
            for key in ('pot','grip'):r[key]=(np.array(r[key])+delta).tolist()
            r['beads']=(np.array(r['beads'])+delta).tolist()
    trial('small_geometric_perturbation',translation,expected)
    false_accept=sum(any(t['observed']) for t in trials if not any(t['expected']))
    false_reject=sum(t['observed']!=t['expected'] for t in trials if any(t['expected']))
    return dict(trials=trials,false_accept=false_accept,false_reject=false_reject,
                pass_=all(t['observed']==t['expected'] for t in trials),
                scope='physical gold and sibling cross-scores; synthetic adversarial sensor mutations')

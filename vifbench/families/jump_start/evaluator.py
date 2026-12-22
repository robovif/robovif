"""verdict from native contacts at every 2 ms physics step.

Role/order/contact are separate from final bilateral jaw seating. This module
does not use the oracle's target path, clamp index convention or video pixels.
"""
from __future__ import annotations
import re
import math
from functools import lru_cache
from dataclasses import dataclass, field
from vifbench.envs.contact_mode import ContactMode


@lru_cache(maxsize=4096)
def conductor(name):
    match=re.fullmatch(r'clamp([0-3])_(.+)',name)
    if not match:return None
    i=int(match[1]);part=match[2]
    if any(word in part for word in ('handle','strain','coil')):return None
    return i


@lru_cache(maxsize=4096)
def terminal(name):
    match=re.fullmatch(r'car([0-2])_(plus|minus)_post',name)
    return (int(match[1]),match[2]) if match else None


class Evaluator:
    def __init__(self,flat,donor,*,contact_mode=ContactMode.STRICT):
        if flat==donor:raise ValueError('distinct roles required')
        if not isinstance(contact_mode,ContactMode):raise TypeError('contact_mode must be a ContactMode')
        self.contact_mode=contact_mode
        self.targets=[(flat,'plus'),(donor,'plus'),(donor,'minus'),(flat,'minus')]
        self.events=[];self.violations=[];self.assignment={};self.last_contact={}
        self.final_seats={};self.release_since=None;self.samples=0;self.time=-1.
        self.ever_seated=set();self.contact_lost_since={}

    def fail(self,reason):
        if reason not in self.violations:self.violations.append(reason)

    def step(self,t,contacts,seats,held,*,at_rest=True,geometry_complete=True,depth=0.):
        """contacts include every conductive collision; seats map clamp to
        target only for two opposing jaws with actual post contact and proper
        height/orientation. held is the set touching either gripper finger.
        """
        if not math.isfinite(t) or t<=self.time:raise ValueError('strictly increasing finite physics time required')
        if self.samples and abs(t-self.time-.002)>1e-7:self.fail('missing_physics_sample')
        if self.contact_mode is ContactMode.STRICT and not geometry_complete:self.fail('incomplete_geometry')
        limit=self.contact_mode.penetration_limit_m
        if not math.isfinite(depth) or depth>limit+1e-9:
            self.fail('contact_depth_over_1mm' if self.contact_mode is ContactMode.STRICT
                      else f'invalid physics: penetration above {limit*1000:g} mm')
        self.time=t;self.samples+=1;touches={}
        for a,b in contacts:
            ca,cb=conductor(a),conductor(b)
            if ca is not None and cb is not None and ca//2!=cb//2:
                self.fail('opposite_leads_touch')
            for clamp,target in ((ca,terminal(b)),(cb,terminal(a))):
                if clamp is None or target is None:continue
                touches.setdefault(clamp,set()).add(target)
        new=[]
        for clamp,targets in touches.items():
            self.last_contact[clamp]=t
            if len(targets)!=1:self.fail('conductor_bridges_posts')
            target=sorted(targets)[0]
            allowed=self.targets[:2] if clamp<2 else self.targets[2:]
            if target not in allowed:self.fail('wrong_terminal_contact')
            if clamp in self.assignment:
                if self.assignment[clamp]!=target:self.fail('clamp_changed_terminal')
            else:new.append((clamp,target))
        # Distinct new attachments in the same 2 ms sample are ambiguous and
        # fail rather than receiving an arbitrary sorted order.
        if len(new)>1:self.fail('simultaneous_first_contacts')
        for clamp,target in new:
            index=len(self.events)
            if index>=4 or target!=self.targets[index]:self.fail('wrong_order')
            self.assignment[clamp]=target
            self.events.append(dict(t=t,clamp=clamp,target=list(target)))
        self.ever_seated.update(seats)
        # A jaw may brush its correct post on the approach before both jaws
        # seat. That contact already counts for order. Removal means losing
        # contact after a bilateral seat, not a brief correct approach touch.
        # loss must persist for >=100 ms. Check the elapsed loss even
        # on the returning-contact sample so a 100 ms gap cannot be hidden by
        # replacement. Short gaps reset independently for each clamp.
        for clamp in self.ever_seated:
            if clamp not in touches:
                self.contact_lost_since.setdefault(clamp,t)
            since=self.contact_lost_since.get(clamp)
            if since is not None and t-since>=.100-1e-9:
                self.fail('removed_after_contact')
            if clamp in touches:
                self.contact_lost_since.pop(clamp,None)
        self.final_seats=dict(seats)
        correct=self.placement_ok(seats)
        released=correct and not held and at_rest
        self.release_since=(t if self.release_since is None else self.release_since) if released else None

    def verdict(self):
        settled=self.release_since is not None and self.time-self.release_since>=.5-1e-9
        return dict(success=not self.violations and len(self.events)==4 and settled,
                    violations=self.violations,events=self.events,physics_samples=self.samples,
                    released_settled=settled,placement_ok=self.placement_ok(self.final_seats),
                    final_seats={str(k):list(v) for k,v in self.final_seats.items()})

    def placement_ok(self,seats):
        return (len(seats)==4 and set(seats)==set(range(4))
                and len(set(seats.values()))==4 and set(seats.values())==set(self.targets)
                and all(kind==('plus' if clamp<2 else 'minus') for clamp,(_,kind) in seats.items()))


@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict = field(default_factory=dict)
    violations: dict = field(default_factory=dict)
    notes: str = ''
    progress: float | None = None
    details: dict = field(default_factory=dict)

    @property
    def metrics(self):
        return self.factor_metrics


class JumpStartEvaluator:
    supports_contact_mode = True

    def __init__(self, *, contact_mode=ContactMode.STRICT):
        if contact_mode is None:
            contact_mode = ContactMode.STRICT
        if not isinstance(contact_mode, ContactMode):
            raise TypeError('contact_mode must be a ContactMode')
        self.contact_mode = contact_mode

    def score(self, trajectory, final_state_or_task, task=None):
        task = final_state_or_task if task is None else task
        mission = task.mission if hasattr(task, 'mission') else task
        judge = Evaluator(mission['flat'], mission['donor'], contact_mode=self.contact_mode)
        rows = trajectory.tool_extra.get('jump_start_physics', []) if hasattr(trajectory, 'tool_extra') else trajectory
        for row in rows:
            judge.step(row['t'], row['contacts'], {int(k): tuple(v) for k,v in row['seats'].items()},
                       row['held'], at_rest=row['at_rest'], geometry_complete=row['geometry_complete'], depth=row['depth'])
        result = judge.verdict()
        prefix = 0
        for event, target in zip(judge.events, judge.targets):
            if tuple(event['target']) != target:
                break
            prefix += 1
        progress = 1. if result['success'] else min(prefix/4, math.nextafter(1., 0.))
        metrics = dict(placement_ok=float(result['placement_ok']),
                       released_settled=float(result['released_settled']),
                       first_contacts=len(judge.events), physics_samples=judge.samples)
        return Evaluation(result['success'], float(result['success']), metrics,
                          {reason: True for reason in result['violations']},
                          '; '.join(result['violations']), progress, result)

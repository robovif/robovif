"""Microscopic line-entry posture motion must retain every path constraint."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from vifbench.motion import MotionSolver
from vifbench.families.wandwork.motion import WandworkMotionSolver,coalesce_route_line_entries


class PoseIK:
    def __init__(self,clear=True):self.clear=clear;self.calls=[]
    def forward(self,q):return np.asarray(q[:3]),Rotation.from_rotvec([0,0,q[3]]).as_matrix()
    def clearance(self,q,excluded,*,contact=False):
        self.calls.append((tuple(excluded),contact));return self.clear,.01,None


def fixture():
    start=np.zeros(7);entry=start.copy();entry[-1]=.0001
    finish=entry.copy();finish[0]=.002
    return [start,entry,finish],[('floor','wand'),('floor',)],[False,True],[True,True],\
        [None,(np.zeros(3),np.array([.010,0,0]))],[None,np.eye(3)]


def test_only_the_pose_duplicate_is_removed_with_the_stricter_edge_policy():
    values=fixture();diagnostics={};ik=PoseIK()
    qs,policies,lines,contacts,chords,rotations=coalesce_route_line_entries(ik,*values,diagnostics)
    assert len(qs)==2 and qs[0] is values[0][0] and qs[1] is values[0][-1]
    assert policies==[('floor',)] and lines==[True] and contacts==[True]
    assert chords[0] is values[4][1] and rotations[0] is values[5][1]
    assert ik.calls==[(('floor',),True)]
    assert len(diagnostics['wandwork_coalesced_line_entries'])==1


@pytest.mark.parametrize('change',['translation','rotation','line_start','line_rotation','collision'])
def test_a_real_motion_or_failed_constraint_keeps_the_original_knot(change):
    values=fixture();ik=PoseIK();diagnostics={}
    if change=='translation':values[0][1][0]=2e-6
    elif change=='rotation':values[0][1][3]=2e-5
    elif change=='line_start':values[4][1][0][0]=.000151
    elif change=='line_rotation':values[5][1][:]=Rotation.from_rotvec([0,0,.0031]).as_matrix()
    else:ik.clear=False
    result=coalesce_route_line_entries(ik,*values,diagnostics)
    assert len(result[0])==3 and not diagnostics


def test_contact_policy_cannot_become_more_permissive():
    values=fixture();values[3][1]=False;ik=PoseIK()
    result=coalesce_route_line_entries(ik,*values,{})
    assert result[3]==[False] and ik.calls==[(('floor',),False)]


@pytest.mark.parametrize('mode,profile,floors',[
    ('route',False,False),('route',True,True)])
def test_other_phases_and_measured_cargo_escapes_delegate_unchanged(monkeypatch,mode,profile,floors):
    values=fixture();solver=WandworkMotionSolver();solver.cast_mission_type=mode
    solver.cast_profile=({},frozenset(),np.zeros(3)) if profile else None
    diagnostics={'ik_initial_clearance_floors':[{'floor_m':.0005}]} if floors else {}
    def original(self,ik,knots,policies,lines,diagnostics,**kwargs):
        assert knots is values[0] and policies is values[1] and lines is values[2]
        return 'unchanged'
    monkeypatch.setattr(MotionSolver,'_trajectory_candidate',original)
    assert solver._trajectory_candidate(PoseIK(),*values[:3],diagnostics,aux=1.,
        contacts=values[3],global_lines=values[4],global_rotations=values[5])=='unchanged'

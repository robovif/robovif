"""Counterexamples for pose-conditioned holder result visibility."""
import numpy as np
import pytest
from vifbench.families.wandwork.visual import _holder_pose_state,_holder_visibility_gate,_visibility_ratio
from vifbench.families.wandwork.visual import board_visibility_admission


@pytest.mark.parametrize('tip,support,expected',[
    ([0,0,0],[0,0,.07],True),
    ([.004,0,0],[.004,0,.07],True),
    ([.005,0,0],[0,0,.07],False),
    ([0,0,0],[.005,0,.07],False),
    ([.005,0,.005],[.005,0,.075],False),
])
def test_seated_reference_requires_tip_and_shaft(tip,support,expected):
    result=_holder_pose_state(tip,support,np.zeros(3),np.array([0,0,.07]),.004)
    assert result['seated_wand_pose'] is expected


def test_body_gate_rejects_assembly_denominator_dilution():
    body_reference=np.ones(100);assembly_reference=np.ones(200)
    body_observed=body_reference.copy();assembly_observed=assembly_reference.copy()
    body_observed[:11]=0;assembly_observed[:11]=0
    body=_visibility_ratio(body_observed,body_reference)
    assembly=_visibility_ratio(assembly_observed,assembly_reference)
    assert body==pytest.approx(.89) and assembly==pytest.approx(.945)
    assert not _holder_visibility_gate(body,100,assembly,200)


def test_assembly_occlusion_and_small_holder_remain_rejected():
    assert not _holder_visibility_gate(1.,100,.89,200)
    assert not _holder_visibility_gate(1.,24,1.,200)
    assert _holder_visibility_gate(.90,25,.90,25)


def test_zero_reference_is_not_visible():
    assert _visibility_ratio(np.ones(4),np.zeros(4))==0.


def test_one_fully_occluded_frame_rejects_an_otherwise_clear_clip():
    samples=[{'frame':i,**{str(size):{'visible_fraction':1.,'reference_pixels':100.}
                         for size in (640,224)}} for i in range(3)]
    assert board_visibility_admission(samples,3)['passes']
    samples[1]['224']['visible_fraction']=0.
    result=board_visibility_admission(samples,3)
    assert not result['passes'] and result['minimum']['224']['frame']==1


def test_sparse_board_checks_cannot_admit_a_video():
    sample={'frame':0,**{str(size):{'visible_fraction':1.,'reference_pixels':100.} for size in (640,224)}}
    assert not board_visibility_admission([sample],2)['passes']
    assert not board_visibility_admission([],0)['passes']


def test_circling_board_bar_is_lower_than_routes():
    """0.35 for circling and multimodal; route keeps 0.50."""
    from vifbench.families.wandwork.visual import CIRCLING_BOARD_BAR,ROUTE_BOARD_BAR
    assert (CIRCLING_BOARD_BAR,ROUTE_BOARD_BAR)==(.35,.50)
    samples=[{'frame':i,**{str(size):{'visible_fraction':.40,'reference_pixels':100.} for size in (640,224)}} for i in range(2)]
    assert not board_visibility_admission(samples,2)['passes']
    assert board_visibility_admission(samples,2,CIRCLING_BOARD_BAR)['passes']
    samples[0]['224']['visible_fraction']=.34
    assert not board_visibility_admission(samples,2,CIRCLING_BOARD_BAR)['passes']

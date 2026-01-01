import numpy as np
from vifbench.families.wandwork.holders import CIRCLING_LEAN_DEG,holder_rotations,lean_frame
from vifbench.families.wandwork.path import HOLDER,TEMPLATES,board_rotation,wand_rotation


def test_lean_frame_axis_and_least_tilt_from_drawing():
    theta,phi=CIRCLING_LEAN_DEG
    frame=lean_frame(theta,phi)
    assert np.allclose(frame.T@frame,np.eye(3)) and np.isclose(np.linalg.det(frame),1.)
    assert np.isclose(np.degrees(np.arccos(frame[2,2])),theta)
    horizontal=frame[:2,2]/np.linalg.norm(frame[:2,2])
    assert np.allclose(horizontal,[-np.cos(np.radians(phi)),np.sin(np.radians(phi))])
    # Least rotation: the turn's axis is normal to both wand axes, so no wrist twist.
    drawing=board_rotation()@wand_rotation()
    relative=frame@drawing.T
    turn=np.array([relative[2,1]-relative[1,2],relative[0,2]-relative[2,0],relative[1,0]-relative[0,1]])
    assert abs(turn@drawing[:,2])<1e-9


def test_circling_holder_is_closer_to_the_drawing_attitude_than_the_upright_lean():
    drawing=(board_rotation()@wand_rotation())[:,2]
    source,goal=holder_rotations('circling')
    assert np.allclose(source,goal)
    assert np.degrees(np.arccos(source[:,2]@drawing))<70.
    # The old lean sat 89 degrees from the drawing attitude.
    assert source[:,2]@(board_rotation()[:,2])>.8


def test_route_keeps_its_inward_shafts():
    source,goal=holder_rotations('route')
    assert source[0,2]>0. and goal[0,2]<0.
    assert np.isclose(source[2,2],np.cos(np.radians(22.))) and np.isclose(goal[2,2],np.cos(np.radians(22.)))


def test_every_circling_slot_keeps_room_from_the_moved_holder():
    for slots in TEMPLATES.values():
        assert np.min(np.linalg.norm(slots-HOLDER,axis=1))>.075


def test_preparation_heads_for_where_the_first_loop_is_joined():
    from vifbench.families.wandwork.oracle import circling_ready_xy
    center=np.array([.165,.095])
    for sign in (1,-1):
        ready=circling_ready_xy(center,sign)
        heading=(ready-HOLDER)/np.linalg.norm(ready-HOLDER)
        # The line from the holder through the ready point touches the loop on the side
        # that runs into its direction, so no reversal is needed to join it.
        rel=center-HOLDER;along=rel@heading;tangent=HOLDER+along*heading
        assert abs(np.linalg.norm(center-tangent)-.062)<1e-6
        radial=tangent-center
        assert np.sign(radial[0]*heading[1]-radial[1]*heading[0])==sign


def test_ready_point_prefers_straight_from_the_holder_and_is_one_the_planner_can_draw_from():
    from vifbench.families.wandwork.oracle import _ready_candidates,circling_ready_for_route,circling_ready_xy
    centers=dict(a=np.array([-.165,.095]),b=np.array([.165,.095]))
    candidates=list(_ready_candidates(centers['a'],-1,centers))
    np.testing.assert_array_equal(candidates[0],circling_ready_xy(centers['a'],-1))
    assert len(candidates)>1 and all(abs(c[0])<=.205 and abs(c[1])<=.145 for c in candidates[1:])
    chosen=circling_ready_for_route((('a','W'),('b','C')),centers)
    assert any(np.array_equal(chosen,c) for c in candidates)
    np.testing.assert_array_equal(chosen,circling_ready_for_route((('a','W'),('b','C')),centers))


def test_no_preparation_leg_runs_through_a_stone_standing_in_the_way():
    # dbg5: the bottom-middle stone stands between the holder and a bottom-left first
    # loop. The straight leg passed 9-33 mm from its centre and failed every draw.
    from vifbench.families.wandwork.oracle import READY_STONE_GAP_M,_ready_candidates,_segment_gap,circling_preparation_lead
    centers=dict(first=np.array([-.168,-.096]),blocker=np.array([-.001,-.095]),other=np.array([.166,-.098]))
    candidates=list(_ready_candidates(centers['first'],1,centers))
    assert candidates
    for ready in candidates:
        assert _segment_gap(HOLDER,ready,centers['blocker'])>=READY_STONE_GAP_M
        lead=circling_preparation_lead(ready,centers['first'],'C',centers)[:2]
        assert _segment_gap(ready,ready+lead,centers['blocker'])>=READY_STONE_GAP_M


def test_droop_correction_is_zero_at_the_joined_ends_and_opposes_the_measured_droop():
    from vifbench.families.wandwork.oracle import droop_corrected,tip_droop
    points=np.c_[np.linspace(-.2,.2,101),np.zeros(101),np.full(101,.058)]
    distance=np.linspace(0.,.4,101)
    corrected=droop_corrected(points,distance,.4)
    assert np.allclose(corrected[[0,-1]],points[[0,-1]])
    middle=corrected[50]-points[50]
    assert np.allclose(middle[:2],-tip_droop(points[[50],:2])[0]) and middle[2]==0.
    # The wand droops toward -v, so the command is raised toward +v.
    assert middle[1]>.002

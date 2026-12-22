"""Fixed physical wand seats, shared by geometry and grading.

The route runs 410 mm across the board, from the brass source at +u
to the ceramic goal at -u. Circling retains its single holder.
"""
import numpy as np
from .path import HOLDER, to_world, board_rotation, wand_rotation, BOARD_ANGLE

ROUTE_START_HOLDER = np.array([.205, -.105])
ROUTE_END_HOLDER = np.array([-.205, -.105])
ROUTE_NATIVE_LEDGER_SCHEMA = 'wandwork.native.route_pose.v3'
# Route pose witness; the physical guide is lower. Circling retains its V-rest.
SUPPORT_OFFSET_M = .070
GUIDE_HEIGHT_M = .025
GUIDE_BORE_RADIUS_M = .0056
MOUTH_HEIGHT_M = .040
ROUTE_AXIAL_CLEARANCE_M = .050
SEAT_HEIGHT = .022
SEAT_TOLERANCE = .004
HOLDER_ZONE_RADIUS = .050


def holder_points(mission_type):
    if mission_type == 'route':
        return ROUTE_START_HOLDER.copy(), ROUTE_END_HOLDER.copy()
    return HOLDER.copy(), HOLDER.copy()


def dock_positions(mission_type):
    start, end = holder_points(mission_type)
    return to_world([*start, SEAT_HEIGHT]), to_world([*end, SEAT_HEIGHT])


# Attitudes measured on the shared IK and camera (scripts/wandwork/holder_sweep.py).
# Circling: the grip end leans toward the camera side and away from the board, close
# to the board normal, so drawing needs a smaller tilt and the hand stays off the slate.
# Leaning straight at the base folds the elbow to its limit this close to the robot.
# Route stays at 22 degrees: 35 at the source raised joint margin but hid stones behind the arm.
CIRCLING_LEAN_DEG = (20., 65.)
ROUTE_SOURCE_LEAN_DEG = 22.
ROUTE_GOAL_LEAN_DEG = 22.


def lean_frame(theta,phi):
    """Drawing frame turned by the least rotation onto a leaning axis.

    The axis leans ``theta`` from vertical; ``phi`` runs from -x (the robot side)
    toward +y (the camera side). Taking the wand to the board is then a pure tilt.
    """
    from scipy.spatial.transform import Rotation
    t,p=np.deg2rad([theta,phi])
    axis=np.array([-np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
    drawing=board_rotation()@wand_rotation()
    turn,_=Rotation.align_vectors([axis],[drawing[:,2]])
    return turn.as_matrix()@drawing


def holder_rotations(mission_type):
    """Route shafts lean inward so the camera sees both transfers."""
    upright=np.diag([-1.,-1.,1.])
    def tilted(degrees):
        angle=np.deg2rad(degrees);c,s=np.cos(angle),np.sin(angle)
        return upright@np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    if mission_type=='route':return tilted(-ROUTE_SOURCE_LEAN_DEG),tilted(ROUTE_GOAL_LEAN_DEG)
    frame=lean_frame(*CIRCLING_LEAN_DEG)
    return frame,frame.copy()


def route_ledger_geometry():
    return {'support_offset_m':SUPPORT_OFFSET_M,'seat_tolerance_m':SEAT_TOLERANCE,
            'holder_board_xy':[ROUTE_START_HOLDER.tolist(),ROUTE_END_HOLDER.tolist()],
            'holder_axis':'inward_22deg_from_world_vertical',
            'holder_axis_world':[rotation[:,2].tolist() for rotation in holder_rotations('route')],
            'fixture_profile':'low_chamfered_bore.v1','physical_guide_height_m':GUIDE_HEIGHT_M,
            'physical_guide_bore_radius_m':GUIDE_BORE_RADIUS_M,'mouth_height_m':MOUTH_HEIGHT_M,
            'board_angle_deg':float(BOARD_ANGLE)}

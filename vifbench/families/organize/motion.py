"""Simultaneous SE(3) targets with minimum-jerk timing and clearance blends."""
import math
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class KeyPose:
    """Family keys matching the pending shared solver's public fields.

    Clearance keys pass through; grasp, aperture and release are task stops.
    This local declaration keeps the family importable before the shared
    motion package lands. It is not a joint-space solver.
    """
    position: object
    rotation: object = None
    stop: bool = False
    approach: str = None
    aux: float = 0.0
    exclude_geoms: tuple = ()
    contact: bool = False


def motion_keys(via, target, rotation, gripper, *, approach=None,
                exclude_geoms=(), contact=False):
    return [*[KeyPose(p, rotation=rotation, aux=gripper) for p in via],
            KeyPose(target, rotation=rotation, stop=True, approach=approach,
                    aux=gripper, exclude_geoms=tuple(exclude_geoms), contact=contact)]


def pose_path(start, target, rotation_start, rotation_target, *, speed, via=()):
    """Return control poses; intermediate clearance poses have no timing stop.

    A direct move is a straight line. Clearance points define a shape-preserving cubic path;
    one minimum-jerk clock and one shortest-arc quaternion slerp cover the whole
    move. The caller verifies clearance before executing a curved candidate.
    """
    points = [np.asarray(start,dtype=float)]
    for point in (*via,target):
        point=np.asarray(point,dtype=float)
        if np.linalg.norm(point-points[-1])>=1e-6:points.append(point)
    if len(points)==1:points.append(np.asarray(target,dtype=float))
    points=np.asarray(points)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = float(lengths.sum())
    knots = np.r_[0., np.cumsum(lengths)] / max(distance, 1e-9)
    curve = PchipInterpolator(knots, points) if len(points)>2 else None
    rr = Rotation.from_matrix(np.asarray([rotation_start, rotation_target]))
    angle = float((rr[1]*rr[0].inv()).magnitude())
    # speed is the mean movement speed, so the direct minimum-jerk peak is
    # 1.875*speed. Dense spatial sampling also bounds curved-path step sizes.
    if curve is not None:
        dense=curve(np.linspace(0,1,257))
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(dense,axis=0),axis=1))]
        distance=float(arc[-1])
    n = max(8, math.ceil(distance / speed / .05), math.ceil(angle / .06))
    clock = np.arange(1,n+1,dtype=float)/n
    phase = clock**3*(10-15*clock+6*clock**2)
    positions = (curve(np.interp(phase*distance,arc,np.linspace(0,1,257))) if curve is not None else
                 points[0]+phase[:,None]*(points[-1]-points[0]))
    rotations = Slerp([0.,1.],rr)(phase).as_matrix()
    return positions, rotations

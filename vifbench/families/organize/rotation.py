"""Family-local rotation logarithm, including exact wrist half-turns."""
import math
import numpy as np
from vifbench.envs.robot import _rotation_error_vector as _shared_error


def rotation_error_vector(target, current):
    error=np.asarray(target,dtype=float)@np.asarray(current,dtype=float).T
    cosine=float(np.clip((np.trace(error)-1)/2,-1,1))
    skew=np.array([error[2,1]-error[1,2],error[0,2]-error[2,0],error[1,0]-error[0,1]])
    if cosine>-.9999999999 or np.linalg.norm(skew)>1e-6:
        return _shared_error(target,current)
    # At pi the skew part vanishes. The rotation axis is the eigenvector
    # with eigenvalue +1; the other two eigenvalues are -1.
    values,vectors=np.linalg.eigh((error+error.T)*.5)
    axis=vectors[:,int(np.argmax(values))]
    if axis[int(np.argmax(abs(axis)))]<0:axis=-axis
    if np.linalg.norm(skew)>1e-14 and float(axis@skew)<0:axis=-axis
    return axis*math.atan2(float(np.linalg.norm(skew))*.5, cosine)

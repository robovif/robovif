"""Finite proposed arrangement families for the symbolic scene split.

These coordinates define units, not additional missions. A full randomized
scene generator must still run physical and view admission on every sample.
"""
import numpy as np
from .path import TEMPLATES,IDENTITIES

TRAIN_TEMPLATES=tuple('train_'+str(j) for j in range(6))
HELD_TEMPLATES=tuple('held_'+str(j) for j in range(6))


def arrangement(n,template):
    if template not in TRAIN_TEMPLATES+HELD_TEMPLATES:raise ValueError(template)
    family,j=template.split('_');j=int(j)
    slots=np.array([[-.165,.095],[.165,.095],[-.165,-.095],[.165,-.095],[0.,.095],[0.,-.095]])
    p=slots[:n].copy()
    # At most 3 mm per axis plus 3 mm scene/instruction jitter. The 165 mm
    # smallest slot gap leaves room for a 70 mm loop at every slot and an open
    # corridor between the rows. Loop envelopes also exclude neighbours and
    # the holder individually after smoothing.
    phase=np.arange(n)*1.73+j*.8
    radius=.002 if family=='train' else .003
    p+=radius*np.c_[np.cos(phase),np.sin(phase)]
    return dict(zip(IDENTITIES[:n],p))

"""Fixed board geometry shared by the two native mission types.

This module never moves the live arm or wand. Numerical work runs on machines.
"""
from __future__ import annotations
import numpy as np

from .grammar import IDENTITIES
# Slots describe scene geometry, never mission identity. Runes move between slots.
TEMPLATES = {
    3: np.array([[.018,.096],[.151,-.070],[-.153,-.085]]),
    4: np.array([[.142,.086],[.155,-.076],[-.147,-.094],[-.156,.067]]),
    5: np.array([[.012,.102],[.158,.071],[.146,-.084],[-.144,-.094],[-.159,.074]]),
    6: np.array([[.010,.103],[.158,.071],[.151,-.082],[-.005,-.101],[-.158,-.077],[-.145,.079]])}
JITTER_M = .0025  # independently bounded displacement per stone, not a scene shift
HOLDER = np.array([.060, -.150])
BOARD_ANGLE = 45.0
BOARD_HALF = np.array([.242,.174])
BOARD_BOTTOM = .022
TABLE_Z = .8  # Must equal the immutable simulator table plane; checked in render.build.

def board_rotation(angle=BOARD_ANGLE):
    t=np.deg2rad(angle);c,s=np.cos(t),np.sin(t)
    return np.array([[-1.,0.,0.],[0.,-c,s],[0.,s,c]])

def board_origin(angle=BOARD_ANGLE):
    return np.array([.010,.080,TABLE_Z+BOARD_BOTTOM+BOARD_HALF[1]*np.sin(np.deg2rad(angle))])

def to_world(points,angle=BOARD_ANGLE):
    return np.einsum('...j,ij->...i',np.asarray(points),board_rotation(angle))+board_origin(angle)

def to_board(points,angle=BOARD_ANGLE):
    return np.einsum('...i,ij->...j',np.asarray(points)-board_origin(angle),board_rotation(angle))

STONE_HALF_WIDTH = .030
R_ENCOUNTER = .060
EXIT_EPS = 1e-9  # 1 nm numerical boundary band; never a visible guide.
R_ROUTE = .047
R_AVOID = .073
ENTRY_X = .064
R_INNER = .034
R_CIRCLE_OUTER = .049
R_NECK = .054
HEIGHT = .058
WAND_AXIS = np.array([.65,-.30,.698212])
WAND_AXIS /= np.linalg.norm(WAND_AXIS)

def wand_axis(angle=BOARD_ANGLE):
    # A wall needs the grip slightly above the tip; the lectern admits a lower hand.
    axis=np.array([.65,.15,.745]) if angle>=80 else WAND_AXIS.copy()
    return axis/np.linalg.norm(axis)

def wand_rotation(angle=BOARD_ANGLE):
    z=wand_axis(angle);x=np.cross([0,1,0],z);x/=np.linalg.norm(x)
    return np.column_stack([x,np.cross(z,x),z])


_CAMERA=None
def project(points,angle=BOARD_ANGLE):
    global _CAMERA
    if _CAMERA is None:
        from .camera import board_camera
        _CAMERA=board_camera('circling')
    camera=_CAMERA;x,y=np.asarray(camera['xyaxes']).reshape(2,3);rot=np.column_stack([x,y,np.cross(x,y)])
    local=np.einsum('...i,ij->...j',to_world(points,angle)-camera['frame_pos'],rot)
    focal=256/np.tan(np.deg2rad(camera['fovy']/2))
    return np.stack([320+focal*local[...,0]/-local[...,2],256-focal*local[...,1]/-local[...,2]],axis=-1)

def visible(point,margin=14,*,surface_projection=False):
    pixel=project(np.r_[point,.0043 if surface_projection else HEIGHT])
    return bool(np.all(pixel>margin) and np.all(pixel<[640-margin,512-margin]))


def stroke_height(u,span,amplitude,phase,derivative=0):
    k=np.pi/span;u=np.asarray(u)
    if derivative==0:return HEIGHT+amplitude*np.sin(k*u)**2*np.sin(2*k*u+phase)
    if derivative==1:return amplitude*k*(np.cos(2*k*u+phase)-np.cos(4*k*u+phase))
    if derivative==2:return amplitude*k*k*(-2*np.sin(2*k*u+phase)+4*np.sin(4*k*u+phase))
    raise ValueError('Height derivative must be 0, 1 or 2')


def board_envelope(points,mission_type='circling'):
    """Legacy expert workspace admission; never a scoring rule."""
    from .holders import holder_points,HOLDER_ZONE_RADIUS
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        return False,{'reason':'malformed path'}
    zones=np.asarray(holder_points(mission_type))
    radius=HOLDER_ZONE_RADIUS
    if np.any((points[:,2]<.012)|(points[:,2]>.095)):
        return False,{'reason':'normal workspace'}
    if mission_type!='route' and np.any(abs(points[:,:2])>[.240+1e-9,.174+1e-9]):
        return False,{'reason':'horizontal workspace'}
    def regular(p):
        return bool(np.all(abs(p[:2])<=[.240+1e-9,.174+1e-9]) and .040-1e-9<=p[2]<=.090+1e-9)
    for a,b in zip(points,points[1:]):
        if regular(a) and regular(b):continue
        # Split at every box/slab plane. On each resulting interval either
        # the whole segment is regular, or it must fit one convex seat zone.
        cuts=[0.,1.];d=b-a
        for axis,bounds in ((0,(-.240,.240)),(1,(-.174,.174)),(2,(.040,.090))):
            if abs(d[axis])>1e-15:
                cuts.extend(t for bound in bounds if 0<(t:=(bound-a[axis])/d[axis])<1)
        cuts=sorted(set(cuts))
        for lo,hi in zip(cuts,cuts[1:]):
            if regular(a+(lo+hi)/2*d):continue
            ends=np.array([a+lo*d,a+hi*d])
            if not any(np.max(np.linalg.norm(ends[:,:2]-zone,axis=1))<=radius+1e-9 for zone in zones):
                return False,{'reason':'between-sample workspace or standoff'}
    # A single stationary sample still has to occupy the regular workspace
    # or a physical seat zone; the normal bound always applies.
    for point in (points[0],points[-1]):
        if not regular(point) and np.min(np.linalg.norm(zones-point[:2],axis=1))>radius+1e-9:
            return False,{'reason':'workspace or standoff'}
    return True,{'reason':'ok'}

"""Optional scalar compilation of the existing visual-cable projection."""
import math
try:
    from numba import njit, config
except ImportError:
    njit = None


def _project(points, centers, matrices, sizes, kinds, racks, radius2):
    padding = .0022
    for p in range(len(points)):
        x,y,z = points[p]
        z = max(z,.8+padding+.00015)
        if z < .82:
            ox,oy = max(abs(x)-(.222-.020),0.),max(abs(y)-(.185-.020),0.)
            norm = math.sqrt(ox*ox+oy*oy)
            excess = max(norm-.020,0.)
            if norm > 0:
                x -= (1. if x>0 else -1. if x<0 else 0.)*ox/max(norm,1e-12)*excess
                y -= (1. if y>0 else -1. if y<0 else 0.)*oy/max(norm,1e-12)*excess
        points[p,0],points[p,1],points[p,2] = x,y,z
    for kind in (6,5,3):  # box, cylinder, capsule: preserve original order
        for p in range(len(points)):
            best = -1.
            wx,wy,wz = points[p]
            bx,by,bz = wx,wy,wz
            for g in range(len(kinds)):
                if kinds[g] != kind:
                    continue
                dx,dy,dz = wx-centers[g,0],wy-centers[g,1],wz-centers[g,2]
                if dx*dx+dy*dy+dz*dz > radius2[g]:
                    continue
                mat = matrices[g]
                x = dx*mat[0,0]+dy*mat[1,0]+dz*mat[2,0]
                y = dx*mat[0,1]+dy*mat[1,1]+dz*mat[2,1]
                z = dx*mat[0,2]+dy*mat[1,2]+dz*mat[2,2]
                qx,qy,qz = x,y,z
                priority = -1.
                if kind == 6:
                    hx,hy,hz = sizes[g,0]+padding+.0018,sizes[g,1]+padding+.0018,sizes[g,2]+padding+.0018
                    ax,ay,az = hx-abs(x),hy-abs(y),hz-abs(z)
                    if ax>0 and ay>0 and az>0:
                        priority = min(ax,ay,az)
                        choice_z = az
                        if racks[g] and wz<.84:
                            qz = hz
                        elif ax<=ay and ax<=choice_z:
                            qx = hx if x>=0 else -hx
                        elif ay<=choice_z:
                            qy = hy if y>=0 else -hy
                        else:
                            qz = hz if z>=0 else -hz
                elif kind == 5:
                    radial = math.sqrt(x*x+y*y)
                    rr,zz = sizes[g,0]+padding+.0018,sizes[g,1]+padding+.0018
                    dr,dzcap = rr-radial,zz-abs(z)
                    if dr>0 and dzcap>0:
                        priority = min(dr,dzcap)
                        if dr<dzcap:
                            qx,qy = x*rr/max(radial,1e-10),y*rr/max(radial,1e-10)
                        else:
                            qz = zz if z>=0 else -zz
                else:
                    nearest = min(max(z,-sizes[g,1]),sizes[g,1])
                    delta = z-nearest
                    distance = math.sqrt(x*x+y*y+delta*delta)
                    rr = sizes[g,0]+padding+.0010
                    if distance<rr:
                        priority = rr-distance
                        scale = rr/max(distance,1e-10)
                        qx,qy,qz = x*scale,y*scale,nearest+delta*scale
                if priority>best:
                    best = priority
                    bx = qx*mat[0,0]+qy*mat[0,1]+qz*mat[0,2]+centers[g,0]
                    by = qx*mat[1,0]+qy*mat[1,1]+qz*mat[1,2]+centers[g,1]
                    bz = qx*mat[2,0]+qy*mat[2,1]+qz*mat[2,2]+centers[g,2]
            if best>0:
                points[p,0],points[p,1],points[p,2] = bx,by,bz


project = njit(cache=True,fastmath=False)(_project) if njit is not None and not config.DISABLE_JIT else None

"""Shared motion with a deterministic six-axis canonical posture chart.

The shoulder swivel stays at its authored reference in the public inverse.
Mink still solves scene-aware keys; exact pose refinement fixes its redundant
coordinate consistently for planning and public steps. Shared checks remain.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from vifbench.motion import MotionSolver,IKError,IKResult


def configure_ik(ik):
    if getattr(ik,'_coloring_precision_applied',False):return ik
    solve=ik.solve
    active=np.array([0,1,3,4,5,6]);reference=np.asarray(ik._declared_ready_arm_q,float).copy()
    # Expose the chart boundary to the shared spline's analytic range check,
    # so its C2 bounded fallback prevents a cubic from crossing the wrist fold.
    ik.ranges=np.array(ik.ranges,float,copy=True)
    ik.ranges[5,1]=min(ik.ranges[5,1],np.pi-.015)
    origin=getattr(ik.env,'_coloring_canonical_seed',None)
    origin=ik.current_q().copy() if origin is None else origin.copy()
    ik._coloring_seed=origin.copy()
    def canonical(position,rotation=None,seed=None,**kwargs):
        if not kwargs.get('converged_posture'):return solve(position,rotation,seed=seed,**kwargs)
        if kwargs.get('collision',True) or kwargs.get('minimum_distances'):
            raise ValueError('public posture convergence uses self-only limits; validate scene clearance separately')
        target=np.asarray(position,float)
        if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('IK position must be finite xyz')
        if seed is not None and (np.asarray(seed).shape!=(7,) or not np.isfinite(seed).all()):raise ValueError('IK seed must have seven finite joints')
        if rotation is None:rotation=ik.forward(ik.current_q() if seed is None else seed)[1]
        rotation=np.asarray(rotation,float)
        if rotation.shape!=(3,3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or np.linalg.det(rotation)<.99:
            raise ValueError('IK orientation must be a rotation matrix')
        iterations=kwargs.get('iterations',100)
        if not isinstance(iterations,(int,np.integer)) or iterations<2:raise ValueError('IK iterations must be at least two')
        pt=float(kwargs.get('position_tolerance',.001));rt=float(kwargs.get('rotation_tolerance',.015))
        jt=float(kwargs.get('joint_tolerance',2e-5))
        if not np.isfinite([pt,rt,jt]).all() or min(pt,rt,jt)<=0:raise ValueError('IK tolerances must be finite and positive')
        ik._coloring_inverse_diagnostics=None
        def expand(values):
            q=reference.copy();q[active]=values;return q
        def error(values):
            point,matrix=ik.forward(expand(values))
            return np.r_[point-target,Rotation.from_matrix(matrix@rotation.T).as_rotvec()]
        def jacobian(values):
            q=expand(values);jac=ik.tool_jacobian(q);point,matrix=ik.forward(q)
            v=Rotation.from_matrix(matrix@rotation.T).as_rotvec();angle=float(np.linalg.norm(v))
            x,y,z=v;skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
            a=1/12 if angle<1e-5 else 1/angle**2-(1+np.cos(angle))/(2*angle*np.sin(angle))
            inverse=np.eye(3)-.5*skew+a*skew@skew
            return np.vstack((jac[:3,active],inverse@jac[3:,active]))
        lower=ik.ranges[active,0]+.005;upper=ik.ranges[active,1]-.005
        # Keep one wrist branch; otherwise valid endpoint solutions can
        # differ by a wrist flip and the interpolating arm leaves the table.
        upper[np.flatnonzero(active==5)[0]]=min(upper[np.flatnonzero(active==5)[0]],np.pi-.02)
        folded=reference.copy();folded[[0,1,3,4,5,6]]=[.2,.6,-2.4,1.8,2.7,-1.]
        seeds=[folded[active],origin[active]]
        best=None
        for initial in seeds:
            result=least_squares(error,np.clip(initial,lower+1e-9,upper-1e-9),jac=jacobian,bounds=(lower,upper),
                                 ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=int(iterations))
            q=expand(result.x);residual=error(result.x)
            pe=float(np.linalg.norm(residual[:3]));re=float(np.linalg.norm(residual[3:]))
            best=(result,q,pe,re)
            ik._coloring_inverse_diagnostics={'terminal_q':q.tolist(),'optimality':float(result.optimality),
                'function_evaluations':int(result.nfev),'status':int(result.status),'position_error':pe,'rotation_error':re}
            if pe<=min(pt,1e-7) and re<=min(rt,1e-6) and ik.self_clearance(q)[0]:
                return IKResult(q,pe,re,int(result.nfev),None)
        result,q,pe,re=best
        raise IKError(f'canonical posture chart failed: position={pe:.9g}, rotation={re:.9g}; {result.message}')
    ik.solve=canonical;ik._coloring_precision_applied=True
    return ik


class ColoringMotionSolver(MotionSolver):
    def approach_speed_limit(self,position):
        target=getattr(self,'slow_target',None)
        if target is None:return self.approach_speed
        local=min(getattr(self,'slow_speed',.04),self.approach_speed)
        return float(np.interp(np.linalg.norm(np.asarray(position)-target),[0.,.010,.025],[local,local,self.approach_speed]))

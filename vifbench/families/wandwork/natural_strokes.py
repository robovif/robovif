"""The winding_trace hand: coherent radial variation and centripetal splines.

Adapted from the winding_trace family. Randomness belongs to whole arcs and
connector midpoints, never to individual samples of the executed stroke.
"""
import numpy as np


def catmull_rom(controls, spacing=.002):
    """Centripetal Catmull-Rom (alpha .5), sampled without duplicate knots.

    Centripetal parameterization avoids cusps within a segment. The caller
    still checks the whole curve's topology, clearance and curvature.
    """
    points = np.asarray(controls, float)
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]]
    if len(points) < 3:
        return points
    extended = np.vstack([2*points[0]-points[1], points, 2*points[-1]-points[-2]])
    samples = [points[:1]]
    for index in range(1, len(extended)-2):
        p0, p1, p2, p3 = extended[index-1:index+3]
        t0 = 0.
        t1 = t0 + np.sqrt(np.linalg.norm(p1-p0))
        t2 = t1 + np.sqrt(np.linalg.norm(p2-p1))
        t3 = t2 + np.sqrt(np.linalg.norm(p3-p2))
        steps = max(3, int(np.ceil(np.linalg.norm(p2-p1)/spacing)))
        t = np.linspace(t1, t2, steps+1)[1:, None]
        a1 = (t1-t)/(t1-t0)*p0 + (t-t0)/(t1-t0)*p1
        a2 = (t2-t)/(t2-t1)*p1 + (t-t1)/(t2-t1)*p2
        a3 = (t3-t)/(t3-t2)*p2 + (t-t2)/(t3-t2)*p3
        b1 = (t2-t)/(t2-t0)*a1 + (t-t0)/(t2-t0)*a2
        b2 = (t3-t)/(t3-t1)*a2 + (t-t1)/(t3-t1)*a3
        samples.append((t2-t)/(t2-t1)*b1 + (t-t1)/(t2-t1)*b2)
    return np.vstack(samples)


def radial_arc(center, theta, radius, rng, *, fade=None):
    """One sinusoidal radius modulation across an entire arc; no sample noise."""
    amplitude = float(rng.uniform(.06, .10))
    phase = float(rng.uniform(0., 2*np.pi))
    scale = 1. + amplitude*np.sin(theta+phase)*(1. if fade is None else fade)
    return np.asarray(center) + (np.asarray(radius)*scale)[:, None]*np.c_[np.cos(theta), np.sin(theta)]


def connector_midpoint(a, b, rng, jitter=.003):
    a, b = np.asarray(a), np.asarray(b)
    sideways = np.r_[-(b-a)[1], (b-a)[0], np.zeros(max(0, len(a)-2))]
    sideways /= max(float(np.linalg.norm(sideways)), 1e-12)
    return .5*(a+b) + sideways*float(rng.uniform(-jitter, jitter))


class MinimumJerkTiming:
    """Ease one complete solver stroke without stops at intermediate controls.

    Compose TOPP-RA's safe timing with minimum-jerk start/end ramps and a
    cruising middle. Each ramp solves the zero-acceleration boundary problem
    from rest to unit clock speed (the quintic's fifth coefficient is zero).
    Clock speed never exceeds one, so this never speeds up the solution.
    The shared solver then rechecks joint acceleration and public actions and
    may add further time. Geometry and collision policies are unchanged.
    """
    def __init__(self, trajectory):
        self.trajectory=trajectory
        self.ramp=min(.4,.1*float(trajectory.duration))
        self.duration=float(trajectory.duration)+self.ramp

    def _phase(self,t):
        time=np.clip(np.asarray(t),0.,self.duration)
        u=np.minimum(time,self.duration-time)/self.ramp
        u=np.clip(u,0.,1.)
        ramp_position=self.ramp*(u**3-.5*u**4)
        phase=np.where(time<self.ramp,ramp_position,
            np.where(time>self.duration-self.ramp,self.trajectory.duration-ramp_position,time-.5*self.ramp))
        first=u*u*(3-2*u)
        second=np.where(time<self.ramp,1.,-1.)*6*u*(1-u)/self.ramp
        return phase,first,second

    def __call__(self,t,order=0):
        phase,first,second=self._phase(t)
        if order==0:return self.trajectory(phase)
        if order==1:return self.trajectory(phase,1)*first[...,None]
        if order==2:
            return (self.trajectory(phase,2)*first[...,None]**2+
                    self.trajectory(phase,1)*second[...,None])
        raise ValueError('minimum-jerk timing supports derivative orders 0, 1, 2')

    def _eval_params(self,t):
        phase,first,second=self._phase(t)
        s,sd,sdd=self.trajectory._eval_params(phase)
        return s,sd*first,sdd*first**2+sd*second

    def __getattr__(self,name):return getattr(self.trajectory,name)

"""CPU C2 configuration splines with TOPP-RA limits, independent of a robot model.

This helper only interpolates configurations. The backend supplies native
collision checks and the public action mapping; it does not invent IK or dynamics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ConfigurationTrajectory:
    path: object
    timed: object
    duration: float
    native_duration: float
    knots: np.ndarray
    dt: float

    def configuration(self, time: float) -> np.ndarray:
        return np.asarray(self.timed(min(max(time, 0.), self.duration)
                                    * self.native_duration / self.duration))

    def samples(self, dt: float | None = None):
        if dt is not None and not math.isclose(dt, self.dt, rel_tol=0., abs_tol=1e-12):
            raise ValueError("sample timestep must match trajectory construction")
        dt = self.dt
        count = int(round(self.duration / dt))
        for index in range(1, count + 1):
            yield index * dt, self.configuration(index * dt)


def configuration_trajectory(keys, *, velocity, acceleration, dt=.05,
                             metric_speed_limit=None, extra_constraints=(), position_limits=None):
    """Interpolate all keys without intermediate stops; stop at both ends.

    ``velocity`` and ``acceleration`` are per-coordinate limits in the native
    configuration's units. An optional Euclidean speed cap suits Cartesian
    identity configurations. Extra LinearConstraints may supply finite,
    nonnegative path-speed upper bounds only; their evaluated grid bounds are
    validated and frozen before solving. Extra bounds constrain the solver
    grid; native callers must separately check between gridpoints. Existing
    coordinate derivative certificates below remain independent of extras.
    Optional per-coordinate position limits retain the usual cubic when its
    exact extrema fit; otherwise the shared bounded C2 quintic preserves all
    keys without position overshoot. No keys or limits are clamped.
    Call separately for each event stop.
    """
    import toppra as ta
    from toppra import algorithm, constraint
    keys = np.asarray(keys, dtype=float)
    if keys.ndim != 2 or len(keys) < 2 or not np.isfinite(keys).all():
        raise ValueError("keys must contain at least two finite configurations")
    velocity = np.asarray(velocity, dtype=float)
    acceleration = np.asarray(acceleration, dtype=float)
    if velocity.shape != keys.shape[1:] or acceleration.shape != velocity.shape:
        raise ValueError("limits must match the configuration dimension")
    if not np.isfinite(velocity).all() or not np.isfinite(acceleration).all() or np.any(velocity <= 0) or np.any(acceleration <= 0) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("limits and timestep must be finite and positive")
    if position_limits is not None:
        position_limits = np.asarray(position_limits, dtype=float)
        if (position_limits.shape != (keys.shape[1], 2)
                or not np.isfinite(position_limits).all()
                or np.any(position_limits[:, 0] > position_limits[:, 1])):
            raise ValueError("position limits must be finite ordered coordinate pairs")
        if (np.any(keys < position_limits[:, 0] - 1e-9)
                or np.any(keys > position_limits[:, 1] + 1e-9)):
            raise ValueError("configuration key exceeds position limits")
    lengths = np.linalg.norm(np.diff(keys, axis=0), axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("consecutive configurations must differ")
    ss = np.r_[0., np.cumsum(lengths)]
    ss /= ss[-1]
    if np.any(np.diff(ss) <= 1e-10):
        raise ValueError("configuration knot spacing is numerically ill-conditioned")
    path = ta.SplineInterpolator(ss, keys, bc_type="clamped")
    if position_limits is not None and not _position_bounds_satisfied(path, ss, position_limits):
        from .solver import MotionSolver
        path = MotionSolver._bounded_joint_path(ss, keys)
        if not _position_bounds_satisfied(path, ss, position_limits):
            raise RuntimeError("bounded configuration path exceeds position limits")
    proposals = np.concatenate([np.linspace(0., 1., 201),
                    *[np.linspace(a, b, 15) for a, b in zip(ss[:-1], ss[1:])]])
    # Keep exact spline knots and coalesce almost-equal grid points. A
    # midpoint rounded beside 0.5 otherwise creates a near-zero time span
    # whose derivative bounds are dominated by floating-point cancellation.
    grid = np.sort(np.r_[ss, [value for value in proposals
                    if np.min(np.abs(ss-value)) > 1e-10]])
    grid = grid[np.r_[True, np.diff(grid) > 1e-10]]
    limits = [constraint.JointVelocityConstraint(velocity),
              constraint.JointAccelerationConstraint(acceleration)]
    for extra in tuple(extra_constraints):
        if not isinstance(extra, constraint.LinearConstraint) or extra.get_dof() != keys.shape[1]:
            raise ValueError("extra constraints must be dimension-matched TOPP-RA LinearConstraints")
        parameters = extra.compute_constraint_params(path, grid)
        if len(parameters) != 7 or any(value is not None for value in parameters[:6]):
            raise ValueError("extra constraints may supply only path-speed bounds")
        bounds = np.asarray(parameters[6], dtype=float)
        if (bounds.shape != (len(grid), 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] != 0.) or np.any(bounds[:, 1] < 0.)):
            raise ValueError("extra path-speed bounds require zero lower and finite nonnegative upper bounds")
        frozen = bounds.copy()

        class FrozenPathSpeedBound(constraint.LinearConstraint):
            def __init__(self, values):
                super().__init__()
                self.dof = keys.shape[1]
                self.values = values.copy()

            def compute_constraint_params(self, candidate_path, gridpoints):
                if candidate_path is not path or not np.array_equal(gridpoints, grid):
                    raise ValueError("extra constraint evaluated on a different path or grid")
                return None, None, None, None, None, None, self.values.copy()

        limits.append(FrozenPathSpeedBound(frozen))
    timed = algorithm.TOPPRA(limits, path, gridpoints=grid,
        parametrizer="ParametrizeConstAccel").compute_trajectory(0., 0.)
    if timed is None or not math.isfinite(timed.duration) or timed.duration <= 0:
        raise RuntimeError("TOPP-RA found no finite trajectory")
    # TOPP-RA constrains a grid. Certify the continuous curve too: each
    # timed span composes a cubic (or bounded quintic) with a quadratic.
    # Bernstein coefficients bound its derivatives over the whole interval.
    # Reject unsupported parametrizers instead of trusting grid samples.
    from numpy.polynomial import Polynomial
    from math import comb
    if not all(hasattr(timed, name) for name in ("_ts", "_ss", "_velocities", "_us")):
        raise RuntimeError("unsupported TOPP-RA constant-acceleration parametrizer")
    def bound(poly):
        coefficients = poly.coef
        if not np.isfinite(coefficients).all():
            raise RuntimeError("non-finite timed polynomial")
        degree = len(coefficients)-1
        bernstein = [sum(coefficients[i]*comb(k,i)/comb(degree,i)
                         for i in range(k+1)) for k in range(degree+1)]
        return max(abs(value) for value in bernstein) * (1+1e-10)
    maximum_velocity = np.zeros(keys.shape[1])
    maximum_acceleration = np.zeros(keys.shape[1])
    maximum_metric_speed = 0.
    for index, (left, right) in enumerate(zip(timed._ts[:-1], timed._ts[1:])):
        width = right-left
        if not math.isfinite(width) or width <= 0:
            raise RuntimeError("non-finite TOPP-RA time interval")
        origin = float(timed._ss[index])
        knot = min(len(ss)-2, max(0,int(np.searchsorted(ss,origin,side="right")-1)))
        end = float(timed._ss[index+1])
        if (not math.isfinite(origin) or not math.isfinite(end)
                or end <= origin or origin < ss[knot]-1e-12
                or end > ss[knot+1]+1e-12):
            raise RuntimeError("TOPP-RA time interval crosses a spline knot")
        z = Polynomial([origin-ss[knot], timed._velocities[index]*width,
                        .5*timed._us[index]*width**2])
        interval_velocity = []
        interval_acceleration = []
        for axis in range(keys.shape[1]):
            c = path.cspl.c[:,knot,axis]
            if len(c) == 4:
                # Preserve the existing cubic expression and arithmetic.
                poly = c[0]*z**3+c[1]*z**2+c[2]*z+c[3]
            elif len(c) == 6:
                poly = Polynomial([0.])
                for coefficient in c:
                    poly = poly*z+coefficient
            else:
                raise RuntimeError("unsupported configuration polynomial degree")
            interval_velocity.append(bound(poly.deriv()/width))
            interval_acceleration.append(bound(poly.deriv(2)/width**2))
        maximum_velocity = np.maximum(maximum_velocity,interval_velocity)
        maximum_acceleration = np.maximum(maximum_acceleration,interval_acceleration)
        maximum_metric_speed = max(maximum_metric_speed,float(np.linalg.norm(interval_velocity)))
    stretch = max(1., float(np.max(maximum_velocity/velocity)),
                  float(np.sqrt(np.max(maximum_acceleration/acceleration))))
    if metric_speed_limit is not None:
        if not math.isfinite(metric_speed_limit) or metric_speed_limit <= 0:
            raise ValueError("metric speed limit must be finite and positive")
        stretch = max(stretch,maximum_metric_speed/metric_speed_limit)
    duration = math.ceil(timed.duration * stretch / dt) * dt
    return ConfigurationTrajectory(path, timed, duration, timed.duration, ss.copy(), dt)


def _position_bounds_satisfied(path, knots, limits):
    """Check polynomial extrema throughout each spline span."""
    for segment, width in enumerate(np.diff(knots)):
        for axis in range(len(limits)):
            coefficients = path.cspl.c[:, segment, axis]
            if not np.isfinite(coefficients).all():
                raise RuntimeError("non-finite configuration polynomial")
            points = [0., float(width)]
            points.extend(float(root.real) for root in np.roots(np.polyder(coefficients))
                          if abs(root.imag) <= 1e-10 and 0. < root.real < width)
            values = np.polyval(coefficients, points)
            if (np.min(values) < limits[axis, 0] - 1e-9
                    or np.max(values) > limits[axis, 1] + 1e-9):
                return False
    return True


def collision_samples(trajectory, *, spacing=.004, max_depth=28, max_samples=100000):
    """Adaptively subdivide the actual polynomial path with a derivative bound.

    A cubic's derivative is quadratic. The component bounds on each interval
    include endpoints and its stationary point; their Euclidean norm bounds
    configuration displacement, including bends between endpoint samples.
    Bounded quintics use all stationary roots of each quartic derivative.
    """
    if spacing <= 0 or not math.isfinite(spacing):
        raise ValueError("spacing must be finite and positive")
    if not isinstance(max_depth,int) or max_depth < 0 or not isinstance(max_samples,int) or max_samples < 2:
        raise ValueError("collision subdivision budgets must be finite nonnegative integers")
    path = trajectory.path
    coefficients = getattr(getattr(path, "cspl", None), "c", None)
    # Existing derivative-only callables use the original cubic contract.
    degree = 3 if coefficients is None else coefficients.shape[0]-1
    count = 1
    # scipy PPoly coefficients are not part of TOPP-RA's public interface.
    # Bound derivative using its quadratic values at endpoints and midpoint;
    # recover each coordinate's exact quadratic and include its vertex.
    def visit(a, b, depth=0):
        nonlocal count
        mid = (a + b) / 2
        va, vm, vb = [np.asarray(path(x, 1)) for x in (a, mid, b)]
        if not np.isfinite([va,vm,vb]).all():
            raise RuntimeError("non-finite path derivative in collision subdivision")
        if degree == 3:
            quadratic = 2 * (vb + va - 2 * vm)
            linear = vb - va - quadratic
            bound = np.maximum(np.abs(va), np.abs(vb))
            for axis, coef in enumerate(quadratic):
                if abs(coef) > 1e-15:
                    vertex = -linear[axis] / (2 * coef)
                    if 0 < vertex < 1:
                        bound[axis] = max(bound[axis], abs(coef * vertex**2 + linear[axis] * vertex + va[axis]))
        elif degree == 5:
            knot = min(len(trajectory.knots)-2, max(0, int(np.searchsorted(trajectory.knots, mid, side="right")-1)))
            lower, upper = a-trajectory.knots[knot], b-trajectory.knots[knot]
            bound = np.maximum(np.abs(va), np.abs(vb))
            for axis in range(len(bound)):
                derivative = np.polyder(path.cspl.c[:, knot, axis])
                if not np.isfinite(derivative).all():
                    raise RuntimeError("non-finite configuration polynomial")
                for root in np.roots(np.polyder(derivative)):
                    if abs(root.imag) <= 1e-10 and lower < root.real < upper:
                        bound[axis] = max(bound[axis], abs(float(np.polyval(derivative, root.real))))
        else:
            raise RuntimeError("unsupported configuration polynomial degree")
        if np.linalg.norm(bound) * (b - a) <= spacing:
            point = np.asarray(path(b))
            if not np.isfinite(point).all():
                raise RuntimeError("non-finite collision configuration")
            count += 1
            if count > max_samples:
                raise RuntimeError("collision subdivision sample budget exceeded")
            yield point
        else:
            if depth >= max_depth:
                raise RuntimeError("collision subdivision depth budget exceeded")
            yield from visit(a, mid, depth+1)
            yield from visit(mid, b, depth+1)
    first = np.asarray(path(0.))
    if not np.isfinite(first).all():
        raise RuntimeError("non-finite initial collision configuration")
    yield first
    # Split at every spline knot before applying the quadratic derivative bound.
    knots = trajectory.knots
    for a, b in zip(knots[:-1], knots[1:]):
        yield from visit(float(a), float(b))

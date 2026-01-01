"""Shared IK precision for small, scene-authored clamp seat orientations."""


def configure_ik(ik):
    """Converge the same public posture before fitting its continuous path.

    As in wandwork, the default stationarity residual can exceed the shared
    spline fit tolerance. Tighten convergence for both public and planning
    calls. Reduce the weak posture penalty's primary-pose bias while retaining
    its authored reference and all joint/collision limits. The default weight
    otherwise moves an inverse of its own FK beyond the shared fit tolerance.
    """
    if getattr(ik, '_jump_start_public_precision', False):
        return ik
    ik.posture.cost = ik.posture.cost.copy() * .3
    solve = ik.solve

    def precise(position, rotation=None, seed=None, **kwargs):
        if kwargs.get('converged_posture'):
            kwargs['joint_tolerance'] = min(float(kwargs.get('joint_tolerance', 2e-5)), 1e-8)
            kwargs['iterations'] = max(int(kwargs.get('iterations', 100)), 200)
        return solve(position, rotation, seed=seed, **kwargs)

    ik.solve = precise
    ik._jump_start_public_precision = True
    return ik

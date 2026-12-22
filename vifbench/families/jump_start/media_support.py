"""One stateless cable renderer for policy frames, instructions and exports."""
import time
import numpy as np
import mujoco
from .cables import Cables, Checker
from .contacts import tails

FPS = 20


def prepare_geometry(model, physics, solids):
    """Derive cable geometry from measured state, without role or history.

    Each frame starts from the same role-independent U-shaped cable seed.
    This prevents a hidden cable-relaxation history from encoding event order.
    All physical object poses remain measured. The visual cable model has
    no forces; signed cable gaps are checked before a frame can be delivered.
    """
    started = time.monotonic()
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, physics, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model, data)
    projection = [s for s in solids if not any(x in s for x in ('coil','tooth','mark','wheel','headlamp'))]
    cable = Cables(model, data, tails(model, data), projection)
    checker = Checker(model, solids)
    checker.groups = {k:v for k,v in checker.groups.items() if k in ('cable_scene','cable_cable')}
    iterations = 0
    for refinement in range(7):
        cable.step(tails(model, data),120)
        iterations += 120
        for _ in range(30):
            gaps = checker.frame(data, float(data.time), record=False)
            if all(row['gap_m'] >= -1e-7 for k,row in gaps.items() if k != 't'):
                break
            cable.repair(gaps)
        else:
            raise RuntimeError(f'jump_start rendered cable clearance failed: {gaps}')
        lengths = np.linalg.norm(np.diff(cable.paths,axis=1),axis=2)
        if (np.max(abs(lengths-cable.rest[:,None])) <= .005
                and np.max(abs(lengths.sum(axis=1)-cable.lengths)) <= .010):
            break
    else:
        raise RuntimeError('stateless cable did not converge within link/total-length tolerances')
    return data, cable.paths.copy(), dict(geometry_seconds=time.monotonic()-started, gaps=gaps,
                       relaxation_iterations=iterations,
                       cable_lengths_m=lengths.sum(axis=1).tolist(),
                       maximum_link_residual_m=float(np.max(abs(lengths-cable.rest[:,None]))))


def render_prepared(model, physics, paths, *, width=640, height=512, renderer=None):
    """Render authenticated precomputed paths with the same capsule geometry."""
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, physics, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model, data)
    cable = Cables(model,data,tails(model,data),[])
    if np.asarray(paths).shape != cable.paths.shape or not np.isfinite(paths).all():
        raise ValueError('invalid prepared cable path')
    cable.paths[:] = paths
    cable.update_geometry()
    temporary = renderer is None
    renderer = renderer or mujoco.Renderer(model, height=height, width=width)
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    options.sitegroup[:] = 0
    try:
        renderer.update_scene(data, camera='scene_camera', scene_option=options)
        frame = renderer.render().copy()
    finally:
        if temporary:
            renderer.close()
    return frame


def render_frame(model, physics, solids, *, width=640, height=512, renderer=None):
    """One path for online frames and deferred EGL media."""
    started = time.monotonic()
    _, paths, diagnostics = prepare_geometry(model,physics,solids)
    frame = render_prepared(model,physics,paths,width=width,height=height,renderer=renderer)
    return frame, {**diagnostics, 'wall_seconds':time.monotonic()-started}

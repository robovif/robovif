"""Rendered final-frame witnesses at the policy's 224 x 224 resolution."""

import numpy as np
from PIL import Image


def clear_witness(env, *, threshold=.90):
    """Count visible object pixels with/without the robot in the render scene.

    Only the renderer's private scene is changed. Live model, qpos, controls
    and integration state are untouched. The denominator retains receptacle
    and other scene occlusion: this measures the arm-clear requirement, not
    amodal object visibility or human recognition.
    """
    import mujoco
    from vifbench.envs.robot import ROBOT_CAMERA

    model = getattr(env.sim.model, '_model', env.sim.model)
    data = getattr(env.sim.data, '_data', env.sim.data)
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0
    option.geomgroup[1] = 1
    samples = model.vis.quality.offsamples
    try:
        # ID colours must not be averaged across geometry boundaries.
        model.vis.quality.offsamples = 0
        renderer = mujoco.Renderer(model, height=512, width=640)
    finally:
        model.vis.quality.offsamples = samples
    try:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=ROBOT_CAMERA, scene_option=option)
        for flag in ('mjRND_REFLECTION', 'mjRND_SHADOW', 'mjRND_FOG', 'mjRND_HAZE'):
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        # With excluded geom groups, some MuJoCo builds leave sparse segids
        # above scene.ngeom; Renderer.render indexes a dense lookup table.
        for index, geom in enumerate(renderer.scene.geoms[:renderer.scene.ngeom]):
            geom.segid = index
        full = renderer.render().copy()
        robot = set(env._robot_geom_ids)
        for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid in robot:
                geom.pos[:] = [0., 0., -100.]
                geom.size[:] = 0.
        arm_clear = renderer.render().copy()
        rows = {}
        for name, body in env._object_bodies.items():
            ids = np.flatnonzero(np.asarray(model.geom_bodyid) == body)
            counts = []
            for im in (full, arm_clear):
                mask = ((im[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(im[..., 0], ids))
                policy_mask = np.asarray(Image.fromarray(mask.astype(np.float32)).resize(
                    (224,224), Image.Resampling.BOX))
                counts.append(float(policy_mask.sum()))
            visible, reference = counts
            fraction = min(1., visible / reference) if reference else 0.
            rows[name] = dict(visible_pixels=visible, arm_clear_pixels=reference,
                              fraction=fraction, clear=bool(reference and fraction >= threshold))
        return dict(resolution=[224, 224], render_resolution=[640,512], threshold=threshold,
                    method='segmentation pixel ratio to the same scene with robot hidden',
                    objects=rows, clear=all(row['clear'] for row in rows.values()))
    finally:
        renderer.close()

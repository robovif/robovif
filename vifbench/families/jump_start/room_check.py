"""Segmentation check: does the camera see past the room, or wall art?

Arms and other moving things only occlude, so a frame with them hidden bounds every frame
of the episode. A pixel with no geom is skybox: the camera is looking out of the room.
"""
import mujoco
import numpy as np
from vifbench.envs.backdrop import _library_assets

WALL_ART_STEMS = tuple(f'_{asset.asset_id[:10]}_' for asset in _library_assets('wall_art'))


def is_wall_art(name):
    return 'wall_art' in name or any(stem in name for stem in WALL_ART_STEMS)


def room_violations(model, data, *, camera='scene_camera', hide=lambda name: False, width=640, height=512):
    """Skybox pixels and visible wall art in this camera, with ``hide``'s geoms removed."""
    model.vis.quality.offsamples = 0
    groups = model.geom_group.copy()
    names = [model.geom(g).name or '' for g in range(model.ngeom)]
    model.geom_group[[g for g, name in enumerate(names) if hide(name)]] = 5
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera, scene_option=options)
        ids = renderer.render()[:, :, 0].copy()
    finally:
        renderer.close()
        model.geom_group[:] = groups
    sky = ids < 0
    art = {}
    for g in np.unique(ids[~sky]):
        if is_wall_art(names[g]):
            yy, xx = np.where(ids == g)
            art[names[g]] = dict(pixels=int(len(xx)), bbox_xyxy=[int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1])
    rows = np.where(sky.any(axis=1))[0]
    columns = np.where(sky.any(axis=0))[0]
    return dict(camera=camera, resolution=[width, height], sky_pixels=int(sky.sum()),
                sky_bbox_xyxy=[int(columns[0]), int(rows[0]), int(columns[-1])+1, int(rows[-1])+1] if len(rows) else None,
                wall_art=art)


def is_room(name):
    return name.startswith(('vif_backdrop_', 'vif_style_'))


def scene_room_violations(scene, *, width=640, height=512):
    """The strictest jump_start view: only the room itself is drawn."""
    from .model import scene_xml
    model = mujoco.MjModel.from_xml_string(scene_xml(scene)[0])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return room_violations(model, data, hide=lambda name: not is_room(name), width=width, height=height)

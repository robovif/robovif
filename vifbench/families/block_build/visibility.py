"""Final-frame arm visibility and room geometry checks, independent of grading."""
from itertools import product
import re

import numpy as np


def backdrop_audit(env):
    import mujoco
    groups = {}
    model, data = env.model, env.data
    for g in range(model.ngeom):
        name = model.geom(g).name or ''
        if model.geom_rgba[g, 3] <= .01 or model.geom_group[g] != 1:
            continue
        if name.startswith(('vif_style_window_', 'vif_backdrop_window')):
            key = 'window'
        elif name.startswith('vif_style_frame'):
            key = 'styled_art'
        elif '_wall_art_' in name:
            match = re.search(r'prop_[0-9]+', name)
            key = match.group() if match else name
        else:
            continue
        size = model.geom_size[g]
        rotation = data.geom_xmat[g].reshape(3, 3)
        kind = int(model.geom_type[g])
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent = np.abs(rotation) @ size
        elif kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            extent = np.sqrt((rotation**2) @ (size**2))
        elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            extent = size[0] + size[1]*np.abs(rotation[:, 2])
        elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            extent = size[0]*np.linalg.norm(rotation[:, :2], axis=1) + size[1]*np.abs(rotation[:, 2])
        elif kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            extent = np.full(3, size[0])
        else:
            raise ValueError(f'unsupported visible room geometry {name}')
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            vertices = np.array(list(product((-1., 1.), repeat=3)))*size
            vertices = vertices @ rotation.T + data.geom_xpos[g]
        else:
            vertices = np.array(list(product(*zip(data.geom_xpos[g]-extent, data.geom_xpos[g]+extent))))
        groups.setdefault(key, []).append((data.geom_xpos[g]-extent, data.geom_xpos[g]+extent, vertices))
    boxes = {key: (np.min([r[0] for r in values], axis=0),
                   np.max([r[1] for r in values], axis=0)) for key, values in groups.items()}
    cid = env.model.camera('scene_camera').id
    cam = env.data.cam_xpos[cid]
    rotation = env.data.cam_xmat[cid].reshape(3, 3)
    tangent = np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
    aspect = env.camera_width/env.camera_height
    def project(corners):
        local = (corners-cam) @ rotation
        near = -1e-5
        points = list(local[local[:, 2] < near])
        for i in range(8):
            for bit in (1, 2, 4):
                j = i ^ bit
                if j > i and (local[i, 2] < near) != (local[j, 2] < near):
                    t = (near-local[i, 2])/(local[j, 2]-local[i, 2])
                    points.append(local[i]+t*(local[j]-local[i]))
        if not points:
            return np.array([2*aspect, 2.]), np.array([-2*aspect, -2.])
        points = np.asarray(points)
        projected = points[:, :2]/(-points[:, 2:3]*tangent)
        lo = np.maximum(projected.min(axis=0), [-aspect, -1.])
        hi = np.minimum(projected.max(axis=0), [aspect, 1.])
        return lo, hi
    projected = {}
    for key, values in groups.items():
        rectangles = [project(row[2]) for row in values]
        rectangles = [rect for rect in rectangles if np.all(rect[1] > rect[0])]
        projected[key] = ((np.min([rect[0] for rect in rectangles], axis=0),
                           np.max([rect[1] for rect in rectangles], axis=0)) if rectangles
                          else (np.array([2*aspect, 2.]), np.array([-2*aspect, -2.])))
    checks = []
    if 'window' in boxes:
        window = boxes['window']; wr = projected['window']
        for key, box in boxes.items():
            if key == 'window':
                continue
            rect = projected[key]
            overlap3 = bool(np.all(np.minimum(window[1], box[1])-np.maximum(window[0], box[0]) > 1e-8))
            overlap2 = bool(np.all(np.minimum(wr[1], rect[1])-np.maximum(wr[0], rect[0]) > 1e-8))
            checks.append(dict(art=key, overlap_3d=overlap3, overlap_projected=overlap2))
    return dict(passed=('window' in boxes and len(boxes)>1 and
                all(not r['overlap_3d'] and not r['overlap_projected'] for r in checks)),
                checks=checks, boxes={key:dict(lower=box[0].tolist(),upper=box[1].tolist(),
                    projected=[v.tolist() for v in projected[key]]) for key,box in boxes.items()},
                method='styled-model world AABBs; per-component oriented bounds projected before rectangle union')


def final_visibility(env, selected):
    """Visible selected-piece pixels divided by the robot-hidden reference."""
    import cv2
    import mujoco
    samples = int(env.model.vis.quality.offsamples)
    try:
        env.model.vis.quality.offsamples = 0
        renderer = mujoco.Renderer(env.model, width=280, height=224)
    finally:
        env.model.vis.quality.offsamples = samples
    option = mujoco.MjvOption(); option.geomgroup[0] = 0; option.sitegroup[:] = 0
    renderer.enable_segmentation_rendering()
    robot = np.array([g for g in range(env.model.ngeom)
        if (env.model.geom(g).name or '').startswith(('robot0_', 'gripper0_'))], dtype=int)
    def mask():
        renderer.update_scene(env.data, camera='scene_camera', scene_option=option)
        seg = renderer.render()
        ids = np.where(seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[:, :, 0], -1)
        return cv2.resize(ids.astype(np.float32), (224, 224), interpolation=cv2.INTER_NEAREST).astype(int)
    try:
        visible = mask()
        alpha = env.model.geom_rgba[robot, 3].copy()
        try:
            env.model.geom_rgba[robot, 3] = 0
            reference = mask()
        finally:
            env.model.geom_rgba[robot, 3] = alpha
        pieces = {}
        for pid in selected:
            geoms = np.flatnonzero((env.model.geom_bodyid == env.objects[pid]) & (env.model.geom_group == 1))
            count = int(np.isin(visible, geoms).sum())
            available = int(np.isin(reference, geoms).sum())
            fraction = min(1., count/available) if available else 0.
            pieces[pid] = dict(visible_pixels=count, reference_pixels=available, fraction=fraction)
        return dict(passed=bool(pieces) and all(r['reference_pixels'] >= 4 and r['fraction'] >= .90
                                               for r in pieces.values()), pieces=pieces,
            width=224, height=224, method='two-pass segmentation; robot hidden only in denominator')
    finally:
        renderer.close()

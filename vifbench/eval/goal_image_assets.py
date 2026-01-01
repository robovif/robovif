"""Goal-frame appearance matching for the declared realistic-object catalog.

Inputs are one RGB goal image and the public test object/receptacle specifications.
Catalog references supply only independently rendered shape/texture templates.
No instruction scene, family label, script, occupancy, earlier video frame or target
state is accepted. Matching evidence always comes from the supplied pixels.
"""

from __future__ import annotations

from functools import lru_cache
from collections.abc import Mapping
import itertools
import json
import math
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


_ASSET_FIELDS = (
    "asset_ref", "asset_id", "asset_category", "asset_display_name",
    "asset_scale", "asset_scale_policy", "asset_bbox_m",
    "asset_stable_quaternion_wxyz", "asset_canonical_yaw", "asset_mass_kg",
    "asset_package_sha256", "asset_root",
)
_TEMPLATE_VIEWS = tuple(itertools.product((110.0, 135.0, 160.0), (30.0, 50.0, 70.0)))


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def _components(mask):
    # Reuse the existing four-connected pixel operation, without introducing
    # OpenCV or a learned feature model as an undeclared dependency.
    from .reference import _components as connected_components
    return connected_components(mask)


def _palette_masks(image: np.ndarray, receptacles: list[dict]) -> list[np.ndarray]:
    pixels = image.astype(np.float32)
    shifted = pixels - pixels.min(axis=2, keepdims=True)
    chroma = shifted / np.maximum(np.linalg.norm(shifted, axis=2, keepdims=True), 1)
    palette = np.asarray([receptacle["rgb"] for receptacle in receptacles], dtype=np.float32)
    palette_saturation = np.ptp(palette, axis=1) / np.maximum(palette.max(axis=1), 1)
    palette -= palette.min(axis=1, keepdims=True)
    palette /= np.maximum(np.linalg.norm(palette, axis=1, keepdims=True), 1)
    distances = np.linalg.norm(chroma[:, :, None] - palette[None, None], axis=3)
    nearest = np.argmin(distances, axis=2)
    peak = pixels.max(axis=2)
    saturation = np.ptp(pixels, axis=2) / np.maximum(peak, 1)
    colored = (peak >= 100) & (np.ptp(pixels, axis=2) >= 40)
    # Actual borders retain 90-94% of their declared saturated identity
    # color. Hue alone admits the brown backdrop as "coral"; require both
    # chroma agreement and substantial relative saturation for these rims.
    return [(nearest == i) & (distances[:, :, i] <= 0.20) & colored
            & (saturation >= 0.65 * palette_saturation[i]) for i in range(len(receptacles))]


def _rim_region(mask: np.ndarray):
    candidates = []
    minimum = max(8, int(round(mask.size / (640 * 512) * 16)))
    for raw in _components(mask):
        if len(raw) < minimum:
            continue
        points = np.asarray(raw)
        y0, x0 = points.min(axis=0)
        y1, x1 = points.max(axis=0) + 1
        area = int((y1 - y0) * (x1 - x0))
        if min(y1 - y0, x1 - x0) < 4:
            continue
        fill = len(raw) / area
        # Colored borders surround a largely uncolored support. This selects
        # a hollow rim over a similarly colored solid object texture.
        middle = (
            (np.abs(points[:, 0] - 0.5 * (y0 + y1)) < 0.2 * (y1 - y0))
            & (np.abs(points[:, 1] - 0.5 * (x0 + x1)) < 0.2 * (x1 - x0))
        )
        middle_density = min(1.0, float(middle.sum()) / max(0.16 * area, 1))
        score = area * (1.0 - fill) ** 2 * (1.0 - middle_density) ** 6
        candidates.append((score, area, (int(x0), int(y0), int(x1), int(y1)), points))
    if not candidates:
        raise ValueError("realistic goal image has no visibly grounded receptacle border")
    chosen = max(candidates, key=lambda item: item[:3])
    rim = np.zeros_like(mask)
    rim[chosen[3][:, 0], chosen[3][:, 1]] = True
    return chosen[2], rim


def _background_color(samples):
    # Estimate the dominant observed background, including warm birch.
    # Neutral-only selection mistakes black/grey object pixels for background
    # whenever the actual tabletop is chromatic, erasing those objects.
    if len(samples) < 8:
        raise ValueError("visible support/background pixels are insufficient")
    bins = np.minimum((samples * 16).astype(int), 15)
    codes = bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]
    counts = np.bincount(codes, minlength=4096)
    return np.median(samples[codes == int(np.argmax(counts))], axis=0)


def _object_patches(image: np.ndarray, box: tuple[int, int, int, int], border_mask: np.ndarray,
                    all_centers: np.ndarray, receptacle_index: int, receptacle: dict):
    x0, y0, x1, y1 = box
    cx, cy = 0.5 * (x0 + x1 - 1), 0.5 * (y0 + y1 - 1)
    rx, ry = max((x1 - x0) / 2, 2), max((y1 - y0) / 2, 2)
    yy, xx = np.indices(image.shape[:2])
    nx, ny = (xx - cx) / rx, (yy - cy) / ry
    radius = nx * nx + ny * ny
    surface_mask = (radius > 0.45) & (radius < 0.82) & ~border_mask
    pixels = image.astype(float) / 255
    surface = _background_color(pixels[surface_mask])
    nearest = np.argmin((xx[:, :, None] - all_centers[None, None, :, 0]) ** 2
                       + (yy[:, :, None] - all_centers[None, None, :, 1]) ** 2, axis=2) == receptacle_index
    table_samples = (radius > 1.6) & (radius < 3.5) & nearest & ~border_mask
    table = _background_color(pixels[table_samples])
    difference = np.minimum(np.linalg.norm(pixels - surface, axis=2), np.linalg.norm(pixels - table, axis=2))
    # Real goal images can show a long tool overhanging a small support or
    # only the visible ends of a flat tool under a plate. Keep local partial
    # components, instead of assuming the whole object is inside the rim.
    region = nearest & ((radius < 6.25) | ((np.abs(nx) < 0.75) & (ny > -3.2) & (ny < 0)))
    foreground = region & (difference > 0.12) & ~border_mask
    candidates = []
    for raw in _components(foreground):
        points = np.asarray(raw)
        if len(raw) < 4:
            continue
        distances = radius[points[:, 0], points[:, 1]]
        proximity = float(np.mean(1 / (1 + distances)))
        candidates.append((len(raw) * proximity, raw))
    if not candidates:
        raise ValueError("receptacle has no visibly separated realistic-object pixels")
    selected = sorted(candidates, key=lambda item: item[0], reverse=True)[:4]
    point_sets = [value[1] for value in selected]
    if len(point_sets) > 1:
        point_sets.append([point for value in selected for point in value[1]])
    patches = []
    # Apparent size is measured in pixels. Public support dimensions provide
    # only a rough image scale; they never directly choose an object/receptacle map.
    # Organize has one public marker geometry: ceramic plates, with a 45 mm
    # minimum radius and 10 mm footprint margin. No hidden layout is read.
    outer_radius = max(0.045, float(receptacle["footprint_radius"]) + 0.010)
    pixels_per_metre = 2 * max(rx, ry) / (2 * outer_radius)
    for selected in point_sets:
        mask = np.zeros(image.shape[:2], dtype=bool)
        points = np.asarray(selected)
        mask[points[:, 0], points[:, 1]] = True
        description = _describe(image, mask)
        description["pixels_per_metre"] = pixels_per_metre
        patches.append((description, mask))
    return patches, [cx, cy]


def _describe(image: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    points = np.argwhere(mask)
    if len(points) < 4:
        raise ValueError("appearance descriptor requires visible object pixels")
    y0, x0 = points.min(axis=0)
    y1, x1 = points.max(axis=0) + 1
    samples = image[mask].astype(float) / 255
    maximum, minimum = samples.max(axis=1), samples.min(axis=1)
    chroma = maximum - minimum
    saturation = chroma / np.maximum(maximum, 1e-6)
    channel = samples.argmax(axis=1)
    hue = np.zeros(len(samples))
    for index, (a, b, offset) in enumerate(((1, 2, 0), (2, 0, 2), (0, 1, 4))):
        selected = (channel == index) & (chroma > 1e-6)
        hue[selected] = ((samples[selected, a] - samples[selected, b]) / chroma[selected] + offset) % 6
    hbin = np.minimum((hue * 2).astype(int), 11)
    sbin = np.minimum((saturation * 3).astype(int), 2)
    vbin = np.minimum((maximum * 4).astype(int), 3)
    histogram = np.bincount(hbin * 12 + sbin * 4 + vbin, minlength=144).reshape(12, 3, 4).astype(float)
    # Quantization is descriptive, not a lookup from object IDs to answers.
    histogram = 0.6 * histogram + 0.2 * np.roll(histogram, 1, axis=0) + 0.2 * np.roll(histogram, -1, axis=0)
    histogram /= histogram.sum()
    shape = np.asarray(Image.fromarray(mask[y0:y1, x0:x1]).resize((48, 48), Image.Resampling.NEAREST), dtype=bool)
    return {"histogram": histogram.ravel(), "shape": shape,
            "aspect": (x1 - x0) / (y1 - y0),
            "span_pixels": max(x1 - x0, y1 - y0),
            "luminance": np.quantile(samples @ [0.2126, 0.7152, 0.0722], [0.1, 0.5, 0.9])}


@lru_cache(maxsize=192)
def _catalog_templates(serialized_spec: str, yaw: float) -> tuple[dict, ...]:
    """Render the public catalog asset alone, with no goal/layout information."""
    import mujoco
    from vifbench.envs.asset_objects import asset_object_dimensions, emit_asset_object_mjcf
    from vifbench.envs.render_style import COZY, _lights

    spec = json.loads(serialized_spec)
    bundle = emit_asset_object_mjcf(spec, instance_name="appearance", collision_name="appearance_collision")
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="128", offheight="128")
    ET.SubElement(visual, "headlight")
    for element in bundle.defaults:
        root.append(element)
    assets = ET.SubElement(root, "asset")
    for element in bundle.assets:
        assets.append(element)
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", name="appearance_key")
    body = ET.SubElement(world, "body", name="object", euler=f"0 0 {yaw:.17g}")
    bundle.append_body_children_to(body)
    dimensions = np.asarray(asset_object_dimensions(spec))
    box_center = 0.5 * (np.asarray(spec["asset_bbox_m"]["min"]) + np.asarray(spec["asset_bbox_m"]["max"])) * float(spec["asset_scale"])
    rotation = np.asarray([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    target = np.r_[rotation @ box_center[:2], dimensions[2] / 2]
    distance = float(np.linalg.norm(dimensions) * 2.4)
    # Hidden collision hull bounds must not alter the renderer's clip planes.
    ET.SubElement(root, "statistic", center=" ".join(map(str, target)),
                  extent=str(float(np.linalg.norm(dimensions) * 2)))
    camera_positions = []
    for index, (azimuth, elevation) in enumerate(_TEMPLATE_VIEWS):
        az, el = math.radians(azimuth), math.radians(elevation)
        delta = distance * np.asarray([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        forward = -delta / np.linalg.norm(delta)
        xaxis = np.cross(forward, [0, 0, 1]); xaxis /= np.linalg.norm(xaxis)
        yaxis = np.cross(xaxis, forward)
        camera_positions.append(target + delta)
        ET.SubElement(world, "camera", name=f"view_{index}", fovy="40",
            pos=" ".join(map(str, target + delta)), xyaxes=" ".join(map(str, np.r_[xaxis, yaxis])))
    _lights(world, root, camera_positions[0], COZY, 0.0)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    descriptions = []
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[3:] = 0
    collision_ids = {
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        for name in bundle.collision_names
    }
    visible_geom_ids = np.asarray([
        index for index in range(model.ngeom)
        if index not in collision_ids and int(model.geom_group[index]) < 3
        and float(model.geom_rgba[index, 3]) > 0
    ])
    renderer = mujoco.Renderer(model, height=128, width=128)
    try:
        for index in range(len(_TEMPLATE_VIEWS)):
            # The same camera-relative cozy rig used by tabletop RGB.
            _lights(world, root, camera_positions[index], COZY, 0.0)
            for light_index, light in enumerate(world.findall("light")):
                model.light_pos[light_index] = np.fromstring(light.get("pos"), sep=" ")
                model.light_dir[light_index] = np.fromstring(light.get("dir"), sep=" ")
            mujoco.mj_forward(model, data)
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=f"view_{index}", scene_option=scene_option)
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=f"view_{index}", scene_option=scene_option)
            segmentation = renderer.render()
            mask = ((segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                    & np.isin(segmentation[:, :, 0], visible_geom_ids))
            description = _describe(rgb, mask)
            description["span_m"] = description["span_pixels"] * (2 * distance * math.tan(math.radians(20)) / 128)
            descriptions.append(description)
    finally:
        renderer.close()
    return tuple(descriptions)


def _appearance_cost(observed: dict, expected: dict) -> float:
    color = np.linalg.norm(np.sqrt(observed["histogram"]) - np.sqrt(expected["histogram"])) / math.sqrt(2)
    union = np.logical_or(observed["shape"], expected["shape"]).sum()
    shape = 1 - np.logical_and(observed["shape"], expected["shape"]).sum() / max(union, 1)
    aspect = min(1, abs(math.log(observed["aspect"] / expected["aspect"])))
    luminance = float(np.mean(np.abs(observed["luminance"] - expected["luminance"])))
    expected_span = expected["span_m"] * observed["pixels_per_metre"]
    size = min(1, abs(math.log(observed["span_pixels"] / max(expected_span, 1))))
    return float(0.45 * color + 0.25 * shape + 0.10 * aspect + 0.05 * luminance + 0.15 * size)


def realistic_goal_assignment(image: np.ndarray, objects: list[dict], receptacles: list[dict]):
    """Return a pixel-grounded catalog/receptacle assignment and inspectable costs."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("realistic goal matching requires an RGB uint8 frame")
    if not objects or len(objects) != len(receptacles) or not all(t["spec"].get("asset_ref") for t in objects):
        raise ValueError("realistic matching requires one declared catalog object per receptacle")
    if len({tuple(receptacle["rgb"]) for receptacle in receptacles}) != len(receptacles):
        raise ValueError("realistic receptacles need visibly distinct border colors")
    objects, receptacles = sorted(objects, key=lambda t: str(t["id"])), sorted(receptacles, key=lambda s: str(s["id"]))
    regions = [_rim_region(mask) for mask in _palette_masks(image, receptacles)]
    # Exclude only the observed border components. Object textures can share
    # a palette hue and must not be erased merely for being colorful.
    all_borders = np.logical_or.reduce([region[1] for region in regions])
    centers = np.asarray([[0.5 * (r[0][0] + r[0][2] - 1), 0.5 * (r[0][1] + r[0][3] - 1)] for r in regions])
    patches, receptacle_pixels = [], {}
    for j, (receptacle, (box, _rim)) in enumerate(zip(receptacles, regions)):
        candidates, center = _object_patches(image, box, all_borders, centers, j, receptacle)
        patches.append(candidates)
        receptacle_pixels[str(receptacle["id"])] = center
    costs = np.zeros((len(objects), len(receptacles)))
    mask_choices = {}
    for i, obj in enumerate(objects):
        spec = {key: _plain(obj["spec"][key]) for key in _ASSET_FIELDS if key in obj["spec"]}
        templates = _catalog_templates(json.dumps(spec, sort_keys=True, separators=(",", ":")), float(obj["pose"].get("yaw", 0)))
        for j, candidates in enumerate(patches):
            options = [(min(_appearance_cost(patch, template) for template in templates), index)
                       for index, (patch, _mask) in enumerate(candidates)]
            costs[i, j], chosen = min(options)
            mask_choices[i, j] = candidates[chosen][1]
    permutation = min(itertools.permutations(range(len(receptacles))),
        key=lambda p: (sum(costs[i, j] for i, j in enumerate(p)), p))
    assignment = {str(objects[i]["id"]): str(receptacles[j]["id"]) for i, j in enumerate(permutation)}
    obj_pixels = {}
    for i, j in enumerate(permutation):
        obj_id = str(objects[i]["id"])
        ys, xs = np.nonzero(mask_choices[i, j])
        obj_pixels[obj_id] = [float(np.mean(xs)), float(np.mean(ys))]
    return assignment, obj_pixels, receptacle_pixels, {
        str(obj["id"]): {str(receptacle["id"]): float(costs[i, j]) for j, receptacle in enumerate(receptacles)}
        for i, obj in enumerate(objects)}

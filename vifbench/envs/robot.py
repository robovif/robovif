"""Lazy robosuite execution backend for the Stage 1 tabletop contract."""

from __future__ import annotations

import copy
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from numbers import Integral
from typing import Any, Callable

import numpy as np

from assetgen.parts import write_obj
from assetgen.textures import cap_texture_name, render_bank
from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.core.scene import Scene, canonicalize

from .asset_objects import (
    asset_object_dimensions,
    emit_asset_object_mjcf,
    is_realistic_object,
)
from .backdrop import (
    backdrop_descriptor,
    emit_backdrop_mjcf,
    tabletop_model_statistic,
    tabletop_texture_path,
)
from .decals import part_decals, table_decals
from .rendering import DEFAULT_SUPERSAMPLE, SupersampledRenderer
from .tv_remote_state import (
    MechanicalPressLatch,
    display_ids as tv_display_ids,
    initial_state as tv_initial_state,
    record_press as tv_record_press,
    update_display as tv_update_display,
)
from .robot_observation import CONTROL_STATE_DIM, OSC_ACTION_DIM, control_state_vector
from .receptacle_geometry import (
    receptacle_geometry_primitives,
    receptacle_material_finish,
    receptacle_material_colors,
    receptacle_outer_radius,
    receptacle_plate_shoulder_mesh,
    receptacle_release_height,
    validate_receptacle_geometry_style,
)
from .tabletop import (
    Trajectory,
    _asset_directory,
    _material_finish,
    _part_instance,
    block_dimensions,
    block_mark_offsets,
    footprint_radius,
)


CONTROL_FREQ = 20
TABLE_TOP_Z = 0.8
# Planning speed for timed demo motions (shared with the demo renderer).
DEMO_MAX_EE_SPEED = 0.30
# Maximum settle steps reserved at the hover target inside a timed demo
# goto's budget (see _demo_goto).  Deliberately without an early break so
# the budget is consumed exactly.
DEMO_GOTO_SETTLE_MAX = 16
ROBOT_CAMERA = "scene_camera"
RENDER_SCALE = DEFAULT_SUPERSAMPLE
BUTTON_TRAVEL = 0.0035
BUTTON_CAP_MASS = 0.0015
BUTTON_SPRING_STIFFNESS = 20.0
BUTTON_SPRING_DAMPING = 0.35
BUTTON_SPRING_REF = 0.0002
BUTTON_RESET_SETTLE_STEPS = 32
BUTTON_PRESS_HOLD_STEPS = 12
BUTTON_RETURN_SETTLE_STEPS = 12
# Touch-toy motion settings (pose hold, press, end-effector speed / OSC
# gains): touch_in_order only, so they live in the touch module (under the
# touch_in_order render/physics contract key, not "shared").
from .touch_robot import (  # noqa: E402,F401
    PRESS_CONTACT_HOLD_STEPS,
    TOUCH_GOTO_SETTLE_MAX,
    TOUCH_MAX_COMMAND_STEP,
    TOUCH_MAX_COMMAND_STEP_Z,
    TOUCH_MOTION_SPEED,
    TOUCH_ORIENTATION_GAIN,
    TOUCH_OSC_KP,
    TOUCH_OSC_KP_ROT,
    TOUCH_OSC_OFFSET_MAX,
    TOUCH_SETPOINT_STEP_MAX,
    TouchSetpoint,
    TOUCH_POSTURE_SEED,
    TOUCH_PRESS_LEAD,
    TOUCH_PRESS_SPEED,
    TOUCH_PRESS_XY_TOLERANCE,
    TOUCH_TOOL_YAW,
    configure_touch_controller,
)

_BACKEND_CLASS: type[Any] | None = None


def _safe_name(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    return cleaned or "unnamed"


def part_geom_name(part_id: Any) -> str:
    return f"vif_part_{_safe_name(part_id)}"


def button_base_geom_name(part_id: Any) -> str:
    return f"{part_geom_name(part_id)}_base"


def button_support_geom_name(part_id: Any) -> str:
    return f"{part_geom_name(part_id)}_support"


def part_body_name(part_id: Any) -> str:
    return f"{part_geom_name(part_id)}_body"


def button_cap_body_name(part_id: Any) -> str:
    return f"{part_geom_name(part_id)}_cap_body"


def part_joint_name(part_id: Any) -> str:
    return f"vif_part_joint_{_safe_name(part_id)}"


def button_joint_name(part_id: Any) -> str:
    return f"vif_button_joint_{_safe_name(part_id)}"


def part_weld_name(part_id: Any) -> str:
    return f"vif_part_weld_{_safe_name(part_id)}"


def part_site_name(part_id: Any) -> str:
    return f"vif_part_site_{_safe_name(part_id)}"


def _quat_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to MuJoCo's wxyz quaternion convention."""

    matrix = np.asarray(matrix, dtype=float)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.asarray(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(
                1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]
            ) * 2.0
            quat = np.asarray(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = math.sqrt(
                1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]
            ) * 2.0
            quat = np.asarray(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(
                1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]
            ) * 2.0
            quat = np.asarray(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return quat / np.linalg.norm(quat)


def _tool_axis_world_from_site_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return the current world-space +Z axis of a MuJoCo site matrix."""

    rotation = np.asarray(matrix, dtype=float).reshape(3, 3)
    axis = rotation @ np.asarray([0.0, 0.0, 1.0], dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError("site orientation matrix has no finite tool axis")
    return axis / norm


def _tool_frame_roll_action(
    site_matrix: np.ndarray,
    roll_radians: float,
    orientation_output_max: np.ndarray,
) -> np.ndarray:
    """Map a tool-frame roll delta into OSC orientation action channels."""

    roll = float(roll_radians)
    if not math.isfinite(roll):
        raise ValueError("roll_radians must be finite")
    output_max = np.maximum(
        np.abs(np.asarray(orientation_output_max, dtype=float).reshape(3)),
        1e-6,
    )
    if roll == 0.0:
        return np.zeros(3, dtype=np.float32)
    axis = _tool_axis_world_from_site_matrix(site_matrix)
    desired_world_delta = axis * roll
    return np.clip(desired_world_delta / output_max, -1.0, 1.0).astype(np.float32)


def _tool_down_matrix(yaw: float) -> np.ndarray:
    """World rotation of a site whose +Z points down and +X sits at ``yaw``."""

    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return np.asarray(
        [[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]], dtype=float
    )


def _rotation_error_vector(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """World-frame axis-angle vector rotating ``current`` onto ``target``."""

    error = np.asarray(target, dtype=float) @ np.asarray(current, dtype=float).T
    cosine = float(np.clip((np.trace(error) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    axis = np.asarray(
        [
            error[2, 1] - error[1, 2],
            error[0, 2] - error[2, 0],
            error[1, 0] - error[0, 1],
        ],
        dtype=float,
    )
    norm = float(np.linalg.norm(axis))
    if angle < 1e-9 or norm < 1e-12:
        return np.zeros(3, dtype=float)
    return axis / norm * angle


def _scene_frame_bounds(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Bound the visible family scene while intentionally excluding the robot base."""

    lower = np.asarray([math.inf, math.inf, TABLE_TOP_Z], dtype=float)
    upper = np.asarray([-math.inf, -math.inf, TABLE_TOP_Z + 0.12], dtype=float)

    def include(xy: np.ndarray, radius: float, bottom: float, top: float) -> None:
        nonlocal lower, upper
        lower = np.minimum(lower, [xy[0] - radius, xy[1] - radius, bottom])
        upper = np.maximum(upper, [xy[0] + radius, xy[1] + radius, top])

    for spec, pose in scene.parts:
        xy = np.asarray(pose["xy"], dtype=float)
        radius = max(
            float(spec["radius"] if spec.get("kind") == "Household" else footprint_radius(spec)),
            0.005,
        )
        if str(spec["kind"]) == "Workpiece":
            radius = max(
                (
                    float(np.linalg.norm(np.asarray(geom["pos"][:2], dtype=float)))
                    + float(np.linalg.norm(np.asarray(geom["size"][:2], dtype=float)))
                    for geom in spec.get("geoms", [])
                ),
                default=radius,
            )
        bottom = TABLE_TOP_Z + float(pose.get("z", 0.0))
        top = bottom + _part_height(spec)
        include(xy, radius, bottom, top)

    marker = np.asarray(scene.table.get("start_marker", [0.0, 0.0]), dtype=float)
    include(marker, 0.012, TABLE_TOP_Z, TABLE_TOP_Z + 0.002)
    receptacle_style = scene.table.get("receptacle_geometry_style")
    for receptacle in scene.table.get("receptacles", []):
        radius = (
            receptacle_outer_radius(receptacle, receptacle_style)
            if receptacle_style is not None
            else float(receptacle.get("visual_radius", 0.032))
        )
        receptacle_top = (
            float(receptacle_style["rim_height"])
            if isinstance(receptacle_style, dict)
            and receptacle_style.get("kind") == "ceramic_plate"
            else float(receptacle_style["thickness"])
            if isinstance(receptacle_style, dict)
            else 0.002
        )
        include(
            np.asarray(receptacle["xy"], dtype=float),
            radius,
            TABLE_TOP_Z,
            TABLE_TOP_Z + float(receptacle.get("z", 0.0)) + receptacle_top,
        )
    if not np.isfinite(lower[:2]).all() or not np.isfinite(upper[:2]).all():
        table_half = scene.table.get("size", [0.24, 0.20, 0.008])
        lower[:2] = [-float(table_half[0]), -float(table_half[1])]
        upper[:2] = [float(table_half[0]), float(table_half[1])]
    padding = np.maximum(0.06 * (upper - lower), [0.015, 0.015, 0.01])
    lower -= padding
    upper += padding
    return lower, upper


def _camera_pose(
    camera: dict[str, Any], frame_bounds: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    relative_position = np.asarray(camera["pos"], dtype=float).copy()
    axes = np.asarray(camera["xyaxes"], dtype=float)
    if axes.shape != (6,):
        raise ValueError("camera.xyaxes must contain six numbers")
    horizontal_radius = float(np.linalg.norm(relative_position[:2]))
    if horizontal_radius > 0.0 and not camera.get("preserve_azimuth", False):
        # View mostly across table y so the Panda pedestal at negative x
        # projects laterally out of the family-object crop instead of behind it.
        safe_x = 0.25 * horizontal_radius
        safe_y = math.sqrt(max(horizontal_radius**2 - safe_x**2, 0.0))
        safe_y = math.copysign(safe_y, float(relative_position[1]) or 1.0)
        relative_position[:2] = [safe_x, safe_y]
        forward = -relative_position / np.linalg.norm(relative_position)
        xaxis = np.cross(forward, np.asarray([0.0, 0.0, 1.0]))
        xaxis /= np.linalg.norm(xaxis)
        yaxis = np.cross(xaxis, forward)
        zaxis = -forward
    else:
        xaxis = axes[:3] / np.linalg.norm(axes[:3])
        yaxis = axes[3:] - np.dot(axes[3:], xaxis) * xaxis
        yaxis /= np.linalg.norm(yaxis)
        zaxis = np.cross(xaxis, yaxis)
    if frame_bounds is None or camera.get("preserve_azimuth", False):
        position = relative_position + np.asarray(
            [0.0, 0.0, TABLE_TOP_Z], dtype=float
        )
    else:
        lower, upper = (np.asarray(value, dtype=float) for value in frame_bounds)
        target = 0.5 * (lower + upper)
        resolution = camera.get("resolution", [640, 512])
        width, height = (int(value) for value in resolution)
        vertical_tangent = math.tan(
            math.radians(float(camera.get("fovy", 45.0))) / 2.0
        )
        horizontal_tangent = vertical_tangent * width / height
        forward = -zaxis
        minimum_distance = 0.0
        for x in (lower[0], upper[0]):
            for y in (lower[1], upper[1]):
                for z in (lower[2], upper[2]):
                    delta = np.asarray([x, y, z], dtype=float) - target
                    forward_offset = float(np.dot(delta, forward))
                    minimum_distance = max(
                        minimum_distance,
                        abs(float(np.dot(delta, xaxis))) / horizontal_tangent
                        - forward_offset,
                        abs(float(np.dot(delta, yaxis))) / vertical_tangent
                        - forward_offset,
                    )
        distance = max(0.35, 1.03 * minimum_distance)
        position = target + distance * zaxis
    return position, _quat_from_matrix(np.column_stack((xaxis, yaxis, zaxis)))


def _part_height(spec: dict[str, Any]) -> float:
    if spec.get("asset_ref"):
        return asset_object_dimensions(spec)[2]
    kind = str(spec["kind"])
    if kind == "Household":
        return float(spec["height"])
    if kind == "Toy":
        from .touch_toys import toy_height

        return toy_height(spec)
    if kind == "BezelButton":
        return float(spec.get("bezel_height", 0.010)) + float(
            spec.get("cap_height", 0.007)
        )
    if kind == "HexBolt":
        return 0.0025 + float(spec.get("head_height", 0.006)) + float(
            spec.get("shank_height", 0.006)
        )
    if kind == "Token":
        return float(spec.get("thickness", 0.007))
    if kind == "Block":
        return block_dimensions(spec)[2]
    if kind == "LatchedPanel":
        base = 0.003 + float(spec.get("thickness", 0.010))
        return base + (
            float(spec.get("post_height", 0.012))
            if spec.get("posts", "diagonal") != "none"
            else 0.0
        )
    if kind == "Workpiece":
        return float(spec["height"])
    if kind == "WorkpieceBolt":
        return float(spec["mount_z"]) + 0.0084
    raise ValueError(f"unknown assetgen part kind: {kind!r}")


def build_robot_arena(
    scene: Scene,
    *,
    camera_name: str = ROBOT_CAMERA,
    camera_dict: dict[str, Any] | None = None,
    trail_capacity: int = 0,
) -> Any:
    """Compile a core Scene into a robosuite TableArena with static meshes."""

    from robosuite.models.arenas import TableArena
    from robosuite.utils.mjcf_utils import array_to_string

    if not isinstance(scene, Scene):
        raise TypeError("scene must be a Scene")
    table_half = scene.table.get("size", [0.24, 0.20, 0.008])
    if len(table_half) != 3:
        raise ValueError("table.size must contain three half-extents")
    table_full = tuple(2.0 * float(value) for value in table_half)
    arena = TableArena(
        table_full_size=table_full,
        table_friction=(1.0, 0.005, 0.0001),
        table_offset=(0.0, 0.0, TABLE_TOP_Z),
        has_legs=True,
    )
    arena.set_origin([0.0, 0.0, 0.0])
    statistic_center, statistic_extent = tabletop_model_statistic(
        table_half,
        tabletop_z=TABLE_TOP_Z,
    )
    statistic = arena.root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(arena.root, "statistic")
    statistic.attrib.update(
        {
            "center": " ".join(f"{value:.9g}" for value in statistic_center),
            "extent": f"{statistic_extent:.9g}",
        }
    )
    # Robosuite collapses both y coordinates to zero for our 40 cm-deep family
    # table, which makes its four stock cylinders read as no legs at all. The
    # shared backdrop emitter supplies correctly cornered seeded legs/aprons.
    for stock_leg in arena.table_legs_visual:
        if stock_leg is not None:
            arena.table_body.remove(stock_leg)
    arena.table_legs_visual = []
    selected_camera = copy.deepcopy(camera_dict or scene.camera)
    resolution = selected_camera.get("resolution", scene.camera["resolution"])
    if len(resolution) != 2:
        raise ValueError("camera.resolution must contain width and height")
    work = _asset_directory(scene)
    laminate_path = tabletop_texture_path(work, int(scene.table.get("room_seed", scene.seed)))
    visual = arena.root.find("visual")
    if visual is None:
        visual = ET.SubElement(arena.root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    global_visual.set("offwidth", str(RENDER_SCALE * int(resolution[0])))
    global_visual.set("offheight", str(RENDER_SCALE * int(resolution[1])))
    quality = visual.find("quality")
    if quality is None:
        quality = ET.SubElement(visual, "quality")
    quality.set("shadowsize", "4096")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    # Transfer neutral energy from the unshadowed headlight into the key.  The
    # equal per-channel key increment compensates the 0.15 ambient reduction
    # at the key's 0.9722 normal incidence, preserving the flat-patch exposure
    # while making the existing soft contact-shadow profile visible.
    headlight.set("ambient", "0.35 0.35 0.35")
    headlight.set("diffuse", "0.12 0.12 0.12")
    headlight.set("specular", "0.046 0.046 0.046")

    ET.SubElement(
        arena.asset,
        "texture",
        name="vif_laminate_tex",
        type="2d",
        file=str(laminate_path),
    )
    # Preserve robosuite's stock floor collider, but hide its tiled dressing
    # behind the shared, independently visual-only household room.
    stock_floor = arena.worldbody.find("geom[@name='floor']")
    if stock_floor is not None:
        stock_floor.attrib.pop("material", None)
        stock_floor.set("rgba", "0 0 0 0")
    for wall in list(arena.worldbody.findall("geom")):
        if str(wall.get("name", "")).startswith("wall_"):
            arena.worldbody.remove(wall)
    for texture in list(arena.asset.findall("texture")):
        if texture.get("type") == "skybox":
            arena.asset.remove(texture)
    backdrop = emit_backdrop_mjcf(
        int(scene.table.get("room_seed", scene.seed)),
        work,
        prefix="vif_backdrop",
        tabletop_z=TABLE_TOP_Z,
        table_half_size=tuple(float(value) for value in table_half),
        absolute_texture_paths=True,
    )
    for asset in ET.fromstring(f"<asset>{backdrop.assets_xml}</asset>"):
        arena.asset.append(asset)
    for geom in ET.fromstring(f"<worldbody>{backdrop.worldbody_xml}</worldbody>"):
        arena.worldbody.append(geom)

    lights = arena.worldbody.findall("light")
    key_light = lights[0] if lights else ET.SubElement(arena.worldbody, "light")
    for extra_light in lights[1:]:
        arena.worldbody.remove(extra_light)
    key_light.attrib.update(
        {
            "pos": "-0.42 0.38 1.85",
            "dir": "0.18 -0.16 -1.0",
            "diffuse": "0.436289 0.422289 0.402289",
            "specular": "0.091 0.087 0.080",
            "directional": "true",
            "castshadow": "true",
        }
    )
    ET.SubElement(
        arena.worldbody,
        "light",
        pos="0.35 -0.35 1.55",
        dir="-0.25 0.25 -0.85",
        diffuse="0.114 0.129 0.150",
        specular="0.023 0.027 0.030",
        directional="true",
        castshadow="false",
    )

    if scene.table.get("family") == "organize":
        from vifbench.families.organize.geometry import populate_arena

        populate_arena(arena, scene, camera_name, selected_camera, work)
        return arena

    parts = [
        None
        if spec["kind"] in ("Workpiece", "WorkpieceBolt", "Toy")
        or is_realistic_object(scene.table, spec)
        else _part_instance(spec)
        for spec, _ in scene.parts
    ]
    table_material = str(scene.table.get("material", "oak"))
    cap_materials = {
        cap_texture_name(part.material)
        for (spec, _), part in zip(scene.parts, parts)
        if spec["kind"] == "BezelButton" and part is not None
    }
    material_names = sorted(
        {
            table_material,
            *(part.material for part in parts if part is not None),
            *cap_materials,
        }
    )
    textures = render_bank(work, seed=scene.seed, names=material_names)
    for name, filename in textures.items():
        safe = _safe_name(name)
        ET.SubElement(
            arena.asset,
            "texture",
            name=f"vif_tex_{safe}",
            type="2d",
            file=str(work / filename),
        )
        specular, shininess, reflectance = _material_finish(name)
        ET.SubElement(
            arena.asset,
            "material",
            name=f"vif_mat_{safe}",
            texture=f"vif_tex_{safe}",
            specular=str(specular),
            shininess=str(shininess),
            reflectance=str(reflectance),
        )
    table_surface_material = "vif_table_laminate"
    ET.SubElement(
        arena.asset,
        "material",
        name=table_surface_material,
        texture="vif_laminate_tex",
        rgba="0.78 0.78 0.78 1",
        texrepeat="1 1",
        texuniform="false",
        specular="0.08",
        shininess="0.08",
        reflectance="0",
    )
    table_decal_assets, table_decal_geoms = table_decals(
        scene.table, prefix="vif_table_decal", z_offset=TABLE_TOP_Z
    )
    for asset in table_decal_assets:
        arena.asset.append(asset)
    for geom in table_decal_geoms:
        arena.worldbody.append(geom)
    arena.table_visual.set("material", table_surface_material)
    # Robosuite's table geom carries an explicit rgba, which overrides the
    # material modulation above.  Tone only this visual geom; the separately
    # named collision geom remains byte-identical and fully transparent.
    arena.table_visual.set("rgba", "0.6 0.6 0.6 1")
    # Collision bit 2 is reserved for the welded stylus. The table admits it;
    # raised family parts retain the default robot-only bit so the calibrated
    # tip plane is not laterally blocked by visual landmarks or panels.
    arena.table_collision.set("conaffinity", "3")
    arena.table_collision.set("rgba", "0 0 0 0")

    mode = str(scene.table.get("mode", "touch"))
    suction = mode == "suction"
    physical_pick_place = mode in ("suction", "gripper")
    geom_to_part: dict[str, str] = {}
    obj_body_names: dict[str, str] = {}
    obj_joint_names: dict[str, str] = {}
    obj_weld_names: dict[str, str] = {}
    button_joint_names: dict[str, str] = {}
    for index, ((spec, pose), part) in enumerate(zip(scene.parts, parts)):
        part_id = str(spec["id"])
        geom_name = part_geom_name(part_id)
        realistic = is_realistic_object(scene.table, spec)
        x, y = (float(value) for value in pose["xy"])
        z = float(pose.get("z", 0.0))
        body_name = part_body_name(part_id)
        body = ET.SubElement(
            arena.worldbody,
            "body",
            name=body_name,
            pos=array_to_string([x, y, TABLE_TOP_Z + z]),
        )
        block_body_yaw = (
            spec["kind"] == "Block" and scene.table.get("block_build_large") is True
        )
        if block_body_yaw:
            # The observer measures body orientation. Keep the collision and
            # visual frames aligned with it for seeded ladder rotations.
            body.set("euler", array_to_string([0.0, 0.0, float(pose["yaw"])]))
        if physical_pick_place:
            joint_name = part_joint_name(part_id)
            weld_name = part_weld_name(part_id)
            if realistic:
                width, depth, height = asset_object_dimensions(spec)
                mass = float(spec["asset_mass_kg"])
                if not math.isfinite(mass) or mass <= 0.0:
                    raise ValueError("asset_mass_kg must be finite and positive")
                bbox = spec["asset_bbox_m"]
                scale = float(spec["asset_scale"])
                low = [float(value) * scale for value in bbox["min"]]
                high = [float(value) * scale for value in bbox["max"]]
                inertia = [
                    mass * (depth**2 + height**2) / 12.0,
                    mass * (width**2 + height**2) / 12.0,
                    mass * (width**2 + depth**2) / 12.0,
                ]
                inertial_attrs = {
                    "pos": array_to_string(
                        [
                            (low[0] + high[0]) / 2.0,
                            (low[1] + high[1]) / 2.0,
                            height / 2.0,
                        ]
                    ),
                    # Preserve the serialized asset mass exactly; all emitted
                    # visual and collision geoms are deliberately massless.
                    "mass": f"{mass:.17g}",
                    "diaginertia": array_to_string(inertia),
                }
            elif spec["kind"] == "Block":
                width, depth, height = block_dimensions(spec)
                mass = 0.045
                inertia = [
                    mass * (depth**2 + height**2) / 12.0,
                    mass * (width**2 + height**2) / 12.0,
                    mass * (width**2 + depth**2) / 12.0,
                ]
                inertial_attrs = {
                    "pos": array_to_string([0.0, 0.0, height / 2.0]),
                    "mass": f"{mass:.9g}",
                    "diaginertia": array_to_string(inertia),
                }
            else:
                inertial_attrs = {
                    "pos": "0 0 0.006",
                    "mass": "0.035",
                    "diaginertia": "0.00001 0.00001 0.000018",
                }
            ET.SubElement(
                body,
                "inertial",
                **inertial_attrs,
            )
            ET.SubElement(body, "freejoint", name=joint_name)
            obj_body_names[part_id] = body_name
            obj_joint_names[part_id] = joint_name
            obj_weld_names[part_id] = weld_name
        marker_parent = body
        marker_z = _part_height(spec) + 0.001
        if realistic:
            body.set("euler", array_to_string([0.0, 0.0, float(pose["yaw"])]))
            bundle = emit_asset_object_mjcf(
                spec,
                instance_name=f"{index}_{part_id}",
                collision_name=geom_name,
                asset_root=spec.get("asset_root"),
            )
            insertion = list(arena.root).index(arena.asset)
            for offset, default in enumerate(bundle.defaults):
                arena.root.insert(insertion + offset, default)
            for asset in bundle.assets:
                arena.asset.append(asset)
            bundle.append_body_children_to(body)
            for collision_geom_name in bundle.collision_names:
                geom_to_part[collision_geom_name] = part_id
        elif spec["kind"] == "BezelButton":
            radius = float(spec.get("radius", 0.024))
            bezel_height = float(spec.get("bezel_height", 0.010))
            cap_radius = radius * float(spec.get("cap_radius_ratio", 0.78))
            cap_height = float(spec.get("cap_height", 0.007))
            base_geom_name = button_base_geom_name(part_id)
            support_geom_name = button_support_geom_name(part_id)
            bezel_mesh_name = f"vif_button_bezel_mesh_{index}"
            bezel_obj = work / f"robot_part_{index}_bezel.obj"
            write_obj(bezel_obj, *part.bezel_mesh())
            ET.SubElement(
                arena.asset,
                "mesh",
                name=bezel_mesh_name,
                file=str(bezel_obj),
            )
            geom_to_part[base_geom_name] = part_id
            geom_to_part[support_geom_name] = part_id
            geom_to_part[geom_name] = part_id
            ET.SubElement(
                body,
                "geom",
                name=base_geom_name,
                type="mesh",
                mesh=bezel_mesh_name,
                material=f"vif_mat_{_safe_name(part.material)}",
                euler=array_to_string([0.0, 0.0, float(pose["yaw"])]),
                contype="0",
                conaffinity="0",
                group="1",
                mass="0",
            )
            support_height = max(bezel_height - BUTTON_TRAVEL, 0.001)
            ET.SubElement(
                body,
                "geom",
                name=support_geom_name,
                type="cylinder",
                size=array_to_string([radius, support_height / 2.0]),
                pos=array_to_string([0.0, 0.0, support_height / 2.0]),
                rgba="0 0 0 0",
                friction="1 0.005 0.0001",
                solref="0.006 1",
                solimp="0.97 0.995 0.0005",
                conaffinity="1",
                group="0",
                mass="0",
            )
            cap_body = ET.SubElement(
                body,
                "body",
                name=button_cap_body_name(part_id),
                pos=array_to_string([0.0, 0.0, bezel_height]),
                gravcomp="1",
            )
            radial_inertia = BUTTON_CAP_MASS * (
                3.0 * cap_radius**2 + cap_height**2
            ) / 12.0
            axial_inertia = BUTTON_CAP_MASS * cap_radius**2 / 2.0
            ET.SubElement(
                cap_body,
                "inertial",
                pos=array_to_string([0.0, 0.0, cap_height / 2.0]),
                mass=f"{BUTTON_CAP_MASS:.9g}",
                diaginertia=array_to_string(
                    [radial_inertia, radial_inertia, axial_inertia]
                ),
            )
            joint_name = button_joint_name(part_id)
            button_joint_names[part_id] = joint_name
            ET.SubElement(
                cap_body,
                "joint",
                name=joint_name,
                type="slide",
                axis="0 0 1",
                limited="true",
                range=f"-{BUTTON_TRAVEL:.9g} 0",
                springref=f"{BUTTON_SPRING_REF:.9g}",
                stiffness=f"{BUTTON_SPRING_STIFFNESS:.9g}",
                damping=f"{BUTTON_SPRING_DAMPING:.9g}",
                armature="0.0002",
                solreflimit="0.001 1",
                solimplimit="0.99 0.9999 0.0001",
            )
            ET.SubElement(
                cap_body,
                "geom",
                name=geom_name,
                type="cylinder",
                size=array_to_string([cap_radius, cap_height / 2.0]),
                pos=array_to_string([0.0, 0.0, cap_height / 2.0]),
                material=(
                    f"vif_mat_{_safe_name(cap_texture_name(part.material))}"
                ),
                euler=array_to_string([0.0, 0.0, float(pose["yaw"])]),
                friction="1 0.005 0.0001",
                solref="0.006 1",
                solimp="0.97 0.995 0.0005",
                conaffinity="1",
                group="1",
                mass="0",
            )
            marker_parent = cap_body
            marker_z = cap_height + 0.001
        elif spec["kind"] == "Toy":
            pass  # the toy (visual, press slide, collision) is added by emit_touch_toys_xml
        elif spec["kind"] == "Workpiece":
            body.set("euler", array_to_string([0.0, 0.0, float(pose["yaw"])]))
            rgb = [float(value) / 255.0 for value in spec.get("rgb", [90, 110, 140])]
            workpiece_material = f"vif_workpiece_mat_{index}"
            ET.SubElement(
                arena.asset,
                "material",
                name=workpiece_material,
                rgba=array_to_string([*rgb, 1.0]),
                specular="0.5",
                shininess="0.45",
            )
            # Solid geoms are NOT registered in geom_to_part: touching the
            # casting is a miss (and, for the driver tool, a violation) —
            # never an attributed press. conaffinity 3 admits the robot AND
            # the bit-2 welded tool, like LatchedPanel obstacles.
            for solid_index, solid in enumerate(spec["geoms"]):
                attributes = {
                    "name": f"{geom_name}_solid_{solid_index}",
                    "type": str(solid["type"]),
                    "size": array_to_string([float(v) for v in solid["size"]]),
                    "pos": array_to_string([float(v) for v in solid["pos"]]),
                    "material": workpiece_material,
                    "friction": "1 0.005 0.0001",
                    "solref": "0.006 1",
                    "solimp": "0.97 0.995 0.0005",
                    "conaffinity": "3",
                    "group": "1",
                }
                if solid.get("euler") is not None:
                    attributes["euler"] = array_to_string(
                        [float(v) for v in solid["euler"]]
                    )
                if spec.get("collision") is False:
                    attributes.update(contype="0", conaffinity="0")
                ET.SubElement(body, "geom", **attributes)
        elif spec["kind"] == "WorkpieceBolt":
            mount_z = float(spec["mount_z"])
            head_radius = float(spec.get("head_radius", 0.0062))
            hub_radius = min(0.0030, 0.48 * head_radius)
            geom_to_part[geom_name] = part_id
            ET.SubElement(
                body,
                "geom",
                name=geom_name,
                type="cylinder",
                size=array_to_string([head_radius, 0.0028]),
                pos=array_to_string([0.0, 0.0, mount_z + 0.0028]),
                rgba="0.20 0.21 0.25 1",
                friction="1 0.005 0.0001",
                solref="0.006 1",
                solimp="0.97 0.995 0.0005",
                conaffinity="3",
                group="1",
            )
            ET.SubElement(
                body,
                "geom",
                name=f"{geom_name}_hub",
                type="cylinder",
                size=array_to_string([hub_radius, 0.0014]),
                pos=array_to_string([0.0, 0.0, mount_z + 0.0070]),
                rgba="0.20 0.21 0.25 1",
                friction="1 0.005 0.0001",
                solref="0.006 1",
                solimp="0.97 0.995 0.0005",
                conaffinity="3",
                group="1",
            )
            geom_to_part[f"{geom_name}_hub"] = part_id
        else:
            bundle = part.compile(work, f"robot_part_{index}")
            mesh_name = f"vif_mesh_{index}"
            ET.SubElement(
                arena.asset,
                "mesh",
                name=mesh_name,
                file=str(work / bundle["obj"]),
            )
            geom_to_part[geom_name] = part_id
            if spec["kind"] == "Block":
                # Blocks collide as exact boxes, not mesh hulls. Hull-hull
                # contact left blocks resting ~5 mm INTO the table (objects sit
                # at ~1 mm), so every stacked release computed from nominal
                # heights dropped its block ~8 mm onto the layer below and
                # tipped it -- the failure three placement-primitive rewrites
                # could not fix, because the error was in the resting depth,
                # not the release logic. Box-box contact is the well-
                # conditioned case for stacking; the visual mesh (marks and
                # material) rides along as a contactless geom below.
                width, depth, height = block_dimensions(spec)
                ET.SubElement(
                    body,
                    "geom",
                    name=geom_name,
                    type="box",
                    size=array_to_string([width / 2.0, depth / 2.0, height / 2.0]),
                    pos=array_to_string([0.0, 0.0, height / 2.0]),
                    euler=array_to_string([0.0, 0.0, 0.0 if block_body_yaw else float(pose["yaw"])]),
                    rgba="1 1 1 0",
                    friction="1 0.005 0.0001",
                    solref="0.006 1",
                    solimp="0.97 0.995 0.0005",
                    conaffinity="1",
                    group="0",
                    **({"mass": "0"} if physical_pick_place else {}),
                )
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{geom_name}_visual",
                    type="mesh",
                    mesh=mesh_name,
                    material=f"vif_mat_{_safe_name(part.material)}",
                    euler=array_to_string([0.0, 0.0, 0.0 if block_body_yaw else float(pose["yaw"])]),
                    contype="0",
                    conaffinity="0",
                    group="1",
                    mass="0",
                )
            else:
                ET.SubElement(
                    body,
                    "geom",
                    name=geom_name,
                    type="mesh",
                    mesh=mesh_name,
                    material=f"vif_mat_{_safe_name(part.material)}",
                    euler=array_to_string([0.0, 0.0, float(pose["yaw"])]),
                    friction="1 0.005 0.0001",
                    solref="0.006 1",
                    solimp="0.97 0.995 0.0005",
                    conaffinity="3" if spec["kind"] == "LatchedPanel" else "1",
                    group="1",
                    **({"mass": "0"} if physical_pick_place else {}),
                )
        if spec["kind"] == "Block":
            marker_rgb = spec.get("identity_rgb", [28, 28, 26])
            if not isinstance(marker_rgb, list) or len(marker_rgb) != 3:
                raise ValueError("Block identity_rgb must contain three channels")
            marker_color = [float(value) / 255.0 for value in marker_rgb]
            if not all(0.0 <= value <= 1.0 for value in marker_color):
                raise ValueError("Block identity_rgb channels must lie in [0,255]")
            marker_material = f"vif_block_mark_material_{index}"
            ET.SubElement(
                arena.asset,
                "material",
                name=marker_material,
                rgba=array_to_string([*marker_color, 1.0]),
                emission="0.18",
            )
            mark_radius = min(block_dimensions(spec)[:2]) * 0.045
            for mark_index, (dx, dy) in enumerate(block_mark_offsets(spec)):
                ET.SubElement(
                    marker_parent,
                    "geom",
                    name=f"vif_block_mark_geom_{index}_{mark_index}",
                    type="cylinder",
                    size=array_to_string([mark_radius, 0.00035]),
                    pos=array_to_string([dx, dy, _part_height(spec) + 0.00065]),
                    material=marker_material,
                    contype="0",
                    conaffinity="0",
                    group="1",
                    mass="0",
                )
        marker_rgb = spec.get("identity_rgb")
        if marker_rgb is not None and not (
            scene.table.get("block_build_large") is True
            and spec.get("identity_marker", True) is False
        ):
            if not isinstance(marker_rgb, list) or len(marker_rgb) != 3:
                raise ValueError("part identity_rgb must contain three channels")
            marker_color = [float(value) / 255.0 for value in marker_rgb]
            if not all(0.0 <= value <= 1.0 for value in marker_color):
                raise ValueError("part identity_rgb channels must lie in [0,255]")
            marker_material = f"vif_identity_marker_{index}"
            ET.SubElement(
                arena.asset,
                "material",
                name=marker_material,
                rgba=array_to_string([*marker_color, 1.0]),
                emission="0.8",
            )
            ET.SubElement(
                marker_parent,
                "geom",
                name=f"vif_identity_marker_geom_{index}",
                type="cylinder",
                size="0.008 0.001",
                pos=array_to_string([0.0, 0.0, marker_z]),
                material=marker_material,
                contype="0",
                conaffinity="0",
                group="1",
                mass="0",
            )
        if spec.get("decals") is not None and not realistic:
            decal_assets, decal_geoms = part_decals(
                spec,
                yaw=float(pose["yaw"]),
                top_z=_part_height(spec),
                prefix=f"vif_part_decal_{index}",
                massless=physical_pick_place,
            )
            for asset in decal_assets:
                arena.asset.append(asset)
            for geom in decal_geoms:
                marker_parent.append(geom)
        ET.SubElement(
            body,
            "site",
            name=part_site_name(part_id),
            type="sphere",
            size="0.001",
            rgba="1 1 1 0",
        )

    if physical_pick_place:
        dynamic_body_names = set(obj_body_names.values())
        for dynamic_body in arena.worldbody.iter("body"):
            if dynamic_body.get("name") not in dynamic_body_names:
                continue
            for dynamic_geom in dynamic_body.iter("geom"):
                if dynamic_geom.get("contype", "1") != "0":
                    # Bit 2 is the receptacle-support channel. Dynamic objects admit
                    # it while the stock robot remains on bit 1, preventing a
                    # wide hand from kicking a plate/mat during release.
                    dynamic_geom.set("conaffinity", "3")

    receptacle_style = scene.table.get("receptacle_geometry_style")
    if receptacle_style is not None:
        validate_receptacle_geometry_style(receptacle_style)
    for receptacle_index, receptacle in enumerate(scene.table.get("receptacles", [])):
        if not isinstance(receptacle, dict):
            raise TypeError("table.receptacles entries must be dictionaries")
        xy = receptacle.get("xy")
        rgb = receptacle.get("rgb", [245, 245, 245])
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or not isinstance(rgb, list)
            or len(rgb) != 3
        ):
            raise ValueError("rendered receptacles require xy and three-channel rgb")
        receptacle_z = float(receptacle.get("z", 0.0))
        if not math.isfinite(receptacle_z):
            raise ValueError("receptacle z must be finite")
        center = [float(xy[0]), float(xy[1])]
        if receptacle_style is None:
            color = [float(value) / 255.0 for value in rgb]
            if not all(0.0 <= value <= 1.0 for value in color):
                raise ValueError("receptacle rgb channels must lie in [0,255]")
            material_name = f"vif_slot_ring_material_{receptacle_index}"
            ET.SubElement(
                arena.asset,
                "material",
                name=material_name,
                rgba=array_to_string([*color, 1.0]),
                emission="0.55",
            )
            radius = float(receptacle.get("visual_radius", 0.032))
            width = float(receptacle.get("ring_width", 0.004))
            if radius <= 0.0 or width <= 0.0 or width >= radius:
                raise ValueError("receptacle visual radius and ring width are invalid")
            ET.SubElement(
                arena.worldbody,
                "site",
                name=f"vif_slot_ring_{receptacle_index}",
                type="cylinder",
                size=array_to_string([radius, 0.00055]),
                pos=array_to_string(
                    [center[0], center[1], TABLE_TOP_Z + receptacle_z + 0.00065]
                ),
                material=material_name,
                group="1",
            )
            ET.SubElement(
                arena.worldbody,
                "site",
                name=f"vif_slot_ring_hole_{receptacle_index}",
                type="cylinder",
                size=array_to_string([radius - width, 0.00055]),
                pos=array_to_string(
                    [center[0], center[1], TABLE_TOP_Z + receptacle_z + 0.00125]
                ),
                material=table_surface_material,
                group="1",
            )
            continue

        colors = receptacle_material_colors(receptacle, receptacle_style)
        material_names = {
            role: f"vif_slot_{role}_material_{receptacle_index}"
            for role in ("surface", "border")
        }
        specular, shininess, reflectance = receptacle_material_finish(
            str(receptacle_style["kind"])
        )
        for role, rgba in colors.items():
            ET.SubElement(
                arena.asset,
                "material",
                name=material_names[role],
                rgba=array_to_string([*rgba, 1.0]),
                specular=str(specular),
                shininess=str(shininess),
                reflectance=str(reflectance),
                emission="0",
            )
        if receptacle_style["kind"] == "ceramic_plate":
            shoulder_mesh = f"vif_slot_plate_shoulder_mesh_{receptacle_index}"
            shoulder_obj = work / f"{shoulder_mesh}.obj"
            write_obj(
                shoulder_obj,
                *receptacle_plate_shoulder_mesh(receptacle, receptacle_style),
            )
            ET.SubElement(
                arena.asset,
                "mesh",
                name=shoulder_mesh,
                file=str(shoulder_obj),
            )
            ET.SubElement(
                arena.worldbody,
                "geom",
                name=f"vif_slot_plate_shoulder_visual_{receptacle_index}",
                type="mesh",
                mesh=shoulder_mesh,
                pos=array_to_string([center[0], center[1], TABLE_TOP_Z + receptacle_z]),
                material=material_names["surface"],
                contype="0",
                conaffinity="0",
                group="1",
            )
        for primitive in receptacle_geometry_primitives(receptacle, receptacle_style, receptacle_index):
            attributes = {
                "name": f"vif_{primitive['name']}",
                "type": str(primitive["type"]),
                "group": "1" if primitive["visible"] else "0",
                "contype": "2" if primitive["collision"] else "0",
                "conaffinity": "2" if primitive["collision"] else "0",
            }
            if primitive["visible"]:
                attributes["material"] = material_names[str(primitive["role"])]
            else:
                attributes["rgba"] = "0 0 0 0"
            if primitive["collision"]:
                attributes.update(
                    friction=array_to_string(receptacle_style["friction"]),
                    solref="0.006 1",
                    solimp="0.97 0.995 0.0005",
                )
            if "size" in primitive:
                attributes["size"] = array_to_string(primitive["size"])
            if "pos" in primitive:
                local = primitive["pos"]
                attributes["pos"] = array_to_string(
                    [
                        center[0] + float(local[0]),
                        center[1] + float(local[1]),
                        TABLE_TOP_Z + receptacle_z + float(local[2]),
                    ]
                )
            if "fromto" in primitive:
                local = primitive["fromto"]
                attributes["fromto"] = array_to_string(
                    [
                        center[0] + float(local[0]),
                        center[1] + float(local[1]),
                        TABLE_TOP_Z + receptacle_z + float(local[2]),
                        center[0] + float(local[3]),
                        center[1] + float(local[4]),
                        TABLE_TOP_Z + receptacle_z + float(local[5]),
                    ]
                )
            ET.SubElement(arena.worldbody, "geom", **attributes)

    if suction:
        for part_id, body_name in obj_body_names.items():
            ET.SubElement(
                arena.equality,
                "weld",
                name=obj_weld_names[part_id],
                body1="vif_suction_anchor",
                body2=body_name,
                active="false",
                solref="0.004 1",
                solimp="0.99 0.999 0.0001",
            )

    if bool(scene.table.get("start_marker_visible", True)):
        marker = scene.table.get("start_marker", [-0.20, -0.15])
        ET.SubElement(
            arena.worldbody,
            "geom",
            name="vif_start_marker",
            type="cylinder",
            size="0.008 0.001",
            pos=array_to_string(
                [float(marker[0]), float(marker[1]), TABLE_TOP_Z + 0.001]
            ),
            rgba=(
                "0.46 0.32 0.20 0.38"
                if physical_pick_place
                else "0.2 0.85 0.3 1"
            ),
            contype="0",
            conaffinity="0",
            group="1",
        )

    trail_geom_names: list[str] = []
    for index in range(int(trail_capacity)):
        name = f"vif_trace_{index}"
        trail_geom_names.append(name)
        ET.SubElement(
            arena.worldbody,
            "geom",
            name=name,
            type="sphere",
            size="0.0028",
            pos=array_to_string([0.0, 0.0, TABLE_TOP_Z - 0.10]),
            rgba="0.05 0.72 0.92 0.92",
            contype="0",
            conaffinity="0",
            group="1",
        )

    if "frame_pos" in selected_camera:
        # the pose fixed at scene generation (touch_in_order: framed once on
        # the toys, see generator.frame_camera)
        position = np.asarray(selected_camera["frame_pos"], dtype=float)
        quaternion = np.asarray(selected_camera["frame_quat"], dtype=float)
    else:
        position, quaternion = _camera_pose(
            selected_camera, frame_bounds=_scene_frame_bounds(scene)
        )
    arena.set_camera(
        camera_name,
        pos=position,
        quat=quaternion,
        camera_attribs={
            "mode": "fixed",
            "fovy": str(float(selected_camera.get("fovy", 45.0))),
        },
    )
    arena._vif_geom_to_part = geom_to_part
    arena._vif_table_geom_name = str(arena.table_collision.get("name"))
    arena._vif_part_site_names = {
        part_id: part_site_name(part_id) for part_id in scene.part_ids()
    }
    arena._vif_trail_geom_names = trail_geom_names
    arena._vif_obj_body_names = obj_body_names
    arena._vif_obj_joint_names = obj_joint_names
    arena._vif_obj_weld_names = obj_weld_names
    arena._vif_button_joint_names = button_joint_names
    arena._vif_suction_anchor_body = "vif_suction_anchor" if suction else None
    arena._vif_backdrop_descriptor = copy.deepcopy(backdrop.descriptor)
    # touch_in_order: every part is a spring-mounted toy
    from .touch_toys import emit_touch_toys_xml, toys_applicable

    if toys_applicable(scene):
        emit_touch_toys_xml(arena, scene, position)
    # Shared cozy tabletop artwork.
    from .render_style import apply_render_style_xml

    apply_render_style_xml(arena, camera_pos=position, work_dir=work, table_top_z=TABLE_TOP_Z)
    return arena


def _ensure_sawyer_base_link0_exclusion(root: ET.Element, robot_model: Any) -> None:
    """Preserve stock Sawyer's adjacent base/link-0 collision exemption."""

    from robosuite.models.robots.manipulators.sawyer_robot import Sawyer

    # A user-provided robot label is not a model identity. Keep other models,
    # including custom subclasses, outside this measured compatibility rule.
    if type(robot_model) is not Sawyer:
        return
    names = {
        name: robot_model.correct_naming(name)
        for name in ("right_arm_base_link", "right_l0", "right_j0")
    }
    parents = {child: parent for parent in root.iter() for child in parent}
    bodies = []
    for name in ("right_arm_base_link", "right_l0"):
        matches = root.findall(f".//body[@name='{names[name]}']")
        if len(matches) != 1:
            raise RuntimeError(f"stock Sawyer requires one body {names[name]!r}")
        bodies.append(matches[0])
    base, link0 = bodies
    ancestor = base
    while ancestor is not None and ancestor.tag != "worldbody":
        if ancestor.tag == "body" and (
            ancestor.find("joint") is not None
            or ancestor.find("freejoint") is not None
            or ancestor.get("mocap", "false") not in ("false", "0")
        ):
            raise RuntimeError("stock Sawyer arm base must remain fixed to world")
        ancestor = parents.get(ancestor)
    if ancestor is None:
        raise RuntimeError("stock Sawyer arm base must belong to worldbody")
    joints = link0.findall("joint")
    if (
        parents.get(link0) is not base
        or len(joints) != 1
        or joints[0].get("name") != names["right_j0"]
        or joints[0].get("type", "hinge") != "hinge"
        or link0.find("freejoint") is not None
    ):
        raise RuntimeError("stock Sawyer right_j0 must hinge right_l0 directly under right_arm_base_link")
    contacts = root.findall("contact")
    if len(contacts) > 1:
        raise RuntimeError("stock Sawyer requires an unambiguous contact section")
    contact = contacts[0] if contacts else None
    pair = {names["right_arm_base_link"], names["right_l0"]}
    exclusion_name = robot_model.correct_naming("vif_base_link0_adjacent")
    existing = []
    for node in [] if contact is None else contact.findall("exclude"):
        same_pair = {node.get("body1"), node.get("body2")} == pair
        if node.get("name") == exclusion_name and not same_pair:
            raise RuntimeError("Sawyer adjacent exclusion name refers to a different body pair")
        if same_pair:
            existing.append(node)
    if len(existing) > 1:
        raise RuntimeError("duplicate Sawyer base/link-0 exclusions")
    if existing:
        return
    if contact is None:
        contact = ET.SubElement(root, "contact")
    # The fixed arm base has world weld ID 0, which is exempt from MuJoCo's
    # parent filtering. Exclude this one adjacent body pair, not its weld group.
    ET.SubElement(contact, "exclude", name=exclusion_name,
                  body1=names["right_arm_base_link"], body2=names["right_l0"])


def _assemble_robot_family(
    scene: Scene,
    robot_model: Any,
    *,
    camera_name: str = ROBOT_CAMERA,
    camera_dict: dict[str, Any] | None = None,
    trail_capacity: int = 0,
    robot_model_hook: Callable[[Any], None] | None = None,
) -> tuple[Any, Any]:
    """Build the robosuite family model shared by runtime and XML-only checks."""

    from robosuite.models.tasks import ManipulationTask

    table_width = 2.0 * float(scene.table["size"][0])
    base = robot_model.base_xpos_offset["table"](table_width)
    robot_model.set_base_xpos(base)
    if robot_model_hook is not None:
        robot_model_hook(robot_model)
    arena = build_robot_arena(
        scene,
        camera_name=camera_name,
        camera_dict=camera_dict,
        trail_capacity=trail_capacity,
    )
    family = ManipulationTask(
        mujoco_arena=arena,
        mujoco_robots=[robot_model],
        mujoco_objects=None,
    )
    # robosuite merges arena assets/worldbody but not its top-level visual
    # settings. Carry the render-only framebuffer, shadow, and headlight
    # attributes into the assembled document explicitly.
    arena_visual = arena.root.find("visual")
    family_visual = family.root.find("visual")
    if arena_visual is not None:
        if family_visual is None:
            family_visual = ET.SubElement(family.root, "visual")
        for child in arena_visual:
            merged = family_visual.find(child.tag)
            if merged is None:
                family_visual.append(copy.deepcopy(child))
            else:
                merged.attrib.update(child.attrib)
    # MujocoXML.merge, which backs ManipulationTask.merge_arena, also
    # omits the arena's top-level statistic.  Preserve the tabletop-centered
    # extent in the final model used by both runtime and XML-only assembly.
    arena_statistic = arena.root.find("statistic")
    if arena_statistic is not None:
        family_statistic = family.root.find("statistic")
        if family_statistic is None:
            statistic_insertion = list(family.root).index(family.asset)
            family.root.insert(statistic_insertion, copy.deepcopy(arena_statistic))
        else:
            family_statistic.attrib.update(arena_statistic.attrib)
    # MujocoXML.merge, which backs ManipulationTask.merge_arena, copies
    # arena bodies, assets, and constraints but omits top-level defaults. The
    # dynamically imported realistic bodies still carry their namespaced
    # class / childclass references, so preserve the matching definitions in
    # the final family document explicitly.
    insertion = list(family.root).index(family.asset)
    for offset, default in enumerate(arena.root.findall("default")):
        family.root.insert(insertion + offset, copy.deepcopy(default))

    definitions = {
        element.attrib["class"]
        for element in family.root.iter("default")
        if "class" in element.attrib
    }
    references = {
        reference
        for element in family.root.iter()
        for attribute in ("class", "childclass")
        if element.tag != "default" or attribute != "class"
        if (reference := element.get(attribute)) is not None
    }
    missing = sorted(references - definitions)
    if missing:
        raise ValueError(
            "assembled robot MJCF has unresolved default classes: "
            + ", ".join(missing)
        )
    _ensure_sawyer_base_link0_exclusion(family.root, robot_model)
    return family, arena


def build_robot_model_xml(
    scene: Scene,
    *,
    robot: str = "Panda",
    camera_name: str = ROBOT_CAMERA,
    camera_dict: dict[str, Any] | None = None,
    trail_capacity: int = 0,
    robot_model_hook: Callable[[Any], None] | None = None,
) -> str:
    """Assemble execution backend-equivalent robot MJCF without constructing a simulator."""

    from robosuite.models.bases import robot_base_factory
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots import create_robot

    robot_model = create_robot(str(robot), idn=0)
    robot_model.add_base(robot_base_factory(robot_model.default_base, idn=0))
    robot_model.update_joints()
    robot_model.update_actuators()
    for arm in robot_model.arms:
        gripper = gripper_factory(
            robot_model.default_gripper[arm],
            idn=f"0_{arm}",
        )
        robot_model.add_gripper(gripper, robot_model.eef_name[arm])
    family, _arena = _assemble_robot_family(
        scene,
        robot_model,
        camera_name=camera_name,
        camera_dict=camera_dict,
        trail_capacity=trail_capacity,
        robot_model_hook=robot_model_hook,
    )
    return family.get_xml()


def _backend_class() -> type[Any]:
    """Create the robosuite subclass only when a simulator is constructed."""

    global _BACKEND_CLASS
    if _BACKEND_CLASS is not None:
        return _BACKEND_CLASS

    from robosuite.environments.manipulation.manipulation_env import ManipulationEnv

    class _RobotTabletopBackend(ManipulationEnv):
        def __init__(
            self,
            *,
            vif_scene: Scene,
            vif_camera_dict: dict[str, Any],
            vif_robot_model_hook: Callable[[Any], None] | None = None,
            vif_tip_site_name: str | None = None,
            vif_tip_geom_name: str | None = None,
            vif_trail_capacity: int = 0,
            **kwargs: Any,
        ):
            self.vif_scene = vif_scene
            self.vif_camera_dict = copy.deepcopy(vif_camera_dict)
            self.vif_robot_model_hook = vif_robot_model_hook
            self.vif_tip_site_name = vif_tip_site_name
            self.vif_tip_geom_name = vif_tip_geom_name
            self.vif_trail_capacity = int(vif_trail_capacity)
            self.vif_arena: Any | None = None
            super().__init__(**kwargs)

        def _load_model(self) -> None:
            super()._load_model()
            self.model, self.vif_arena = _assemble_robot_family(
                self.vif_scene,
                self.robots[0].robot_model,
                camera_name=ROBOT_CAMERA,
                camera_dict=self.vif_camera_dict,
                trail_capacity=self.vif_trail_capacity,
                robot_model_hook=self.vif_robot_model_hook,
            )

        def _setup_references(self) -> None:
            super()._setup_references()
            assert self.vif_arena is not None
            self.vif_part_geom_ids = {
                self.sim.model.geom_name2id(name): part_id
                for name, part_id in self.vif_arena._vif_geom_to_part.items()
            }
            self.vif_table_geom_id = self.sim.model.geom_name2id(
                self.vif_arena._vif_table_geom_name
            )
            self.vif_part_site_ids = {
                part_id: self.sim.model.site_name2id(name)
                for part_id, name in self.vif_arena._vif_part_site_names.items()
            }
            self.vif_button_joint_qpos = {}
            for part_id, name in self.vif_arena._vif_button_joint_names.items():
                joint_id = int(self.sim.model.joint_name2id(name))
                self.vif_button_joint_qpos[part_id] = int(
                    self.sim.model.jnt_qposadr[joint_id]
                )
            self.vif_trail_geom_ids = [
                self.sim.model.geom_name2id(name)
                for name in self.vif_arena._vif_trail_geom_names
            ]
            robot = self.robots[0]
            site_ids = robot.eef_site_id
            self.vif_eef_site_id = (
                int(site_ids["right"]) if isinstance(site_ids, dict) else int(site_ids)
            )
            gripper = robot.gripper
            if isinstance(gripper, dict):
                gripper = gripper.get("right", next(iter(gripper.values())))
            names: list[str] = []
            if gripper is not None:
                important = getattr(gripper, "important_geoms", {})
                for key, values in important.items():
                    if "finger" in str(key):
                        names.extend(str(value) for value in values)
                if not names:
                    names.extend(
                        str(value)
                        for value in getattr(gripper, "contact_geoms", [])
                        if "finger" in str(value)
                    )
            self.vif_fingertip_geom_ids = {
                self.sim.model.geom_name2id(name) for name in dict.fromkeys(names)
            }
            model = self.sim.model._model
            self.vif_robot_geom_ids = {
                geom for geom in range(int(model.ngeom))
                if str(self.sim.model.body_id2name(int(model.geom_bodyid[geom])) or "").startswith(("robot0_", "gripper0_"))
            }
            if not self.vif_fingertip_geom_ids:
                raise RuntimeError("robot gripper exposes no fingertip collision geoms")
            if self.vif_tip_site_name is not None:
                self.vif_tip_site_id = self.sim.model.site_name2id(
                    self.vif_tip_site_name
                )
            if self.vif_tip_geom_name is not None:
                self.vif_tip_geom_id = self.sim.model.geom_name2id(
                    self.vif_tip_geom_name
                )

        def reward(self, action: np.ndarray | None = None) -> float:
            del action
            return 0.0

        def _check_success(self) -> bool:
            return False

    _BACKEND_CLASS = _RobotTabletopBackend
    return _BACKEND_CLASS


def _min_jerk(alpha: float) -> float:
    value = float(np.clip(alpha, 0.0, 1.0))
    return value**3 * (10.0 - 15.0 * value + 6.0 * value**2)


class LazyFrame:
    """A camera frame rendered on first access and cached afterwards.

    ``np.asarray(frame)`` (or ``frame.array``) renders the camera at the
    simulator state that existed when the observation was produced, because
    the environment never steps between producing an observation and the
    policy deciding on it.  Copies and deep copies share the cache, and the
    object is never mutated by consumers.
    """

    __slots__ = ("_render", "_array")

    def __init__(self, render: Callable[[], np.ndarray]) -> None:
        self._render = render
        self._array: np.ndarray | None = None

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            frame = np.asarray(self._render())
            frame.setflags(write=False)
            self._array = frame
        return self._array

    @property
    def rendered(self) -> bool:
        return self._array is not None

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        frame = self.array
        return frame if dtype is None else frame.astype(dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    @property
    def ndim(self) -> int:
        return self.array.ndim

    @property
    def dtype(self) -> np.dtype:
        return self.array.dtype

    def __copy__(self) -> "LazyFrame":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "LazyFrame":
        return self


from .contact_mode import ContactGuard, ContactMode


class RobotTabletopEnv(ContactGuard):
    """Panda OSC execution skin with the exact SpecTabletopEnv public schema."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_contract = "physical_fingertip_contact_edges_v1"
    # touch-toy speeds (instance-overridable for probes; see TOUCH_MOTION_SPEED)
    touch_motion_speed = TOUCH_MOTION_SPEED
    touch_press_speed = TOUCH_PRESS_SPEED
    touch_osc_kp = TOUCH_OSC_KP
    touch_osc_kp_rot = TOUCH_OSC_KP_ROT
    touch_max_command_step = TOUCH_MAX_COMMAND_STEP
    touch_max_command_step_z = TOUCH_MAX_COMMAND_STEP_Z

    def __init__(
        self,
        *,
        seed: int = 0,
        robot: str = "Panda",
        camera_width: int | None = None,
        camera_height: int | None = None,
        control_freq: int = CONTROL_FREQ,
        motion_speed: float = 0.12,
        max_command_step: float = 0.030,
        max_ee_step: float = 0.030,
        position_tolerance: float = 0.004,
        translation_gain: float = 1.0,
        robot_model_hook: Callable[[Any], None] | None = None,
        tip_site_name: str | None = None,
        tip_geom_name: str | None = None,
        trail_capacity: int = 0,
        supersample: int = DEFAULT_SUPERSAMPLE,
        motion_solver: bool | None = None,
    ) -> None:
        if control_freq != CONTROL_FREQ:
            raise ValueError("RobotTabletopEnv fixes control_freq at 20 Hz")
        if motion_solver is True and robot != "Panda":
            raise ValueError("the shared motion solver currently supports Panda only")
        if min(motion_speed, max_command_step, max_ee_step, translation_gain) <= 0.0:
            raise ValueError("motion limits must be positive")
        if not isinstance(trail_capacity, int) or isinstance(trail_capacity, bool) or trail_capacity < 0:
            raise ValueError("trail_capacity must be a non-negative integer")
        if (
            isinstance(supersample, bool)
            or not isinstance(supersample, Integral)
            or supersample <= 0
        ):
            raise ValueError("supersample must be a positive integer")
        self.seed = int(seed)
        self.robot = str(robot)
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.control_freq = int(control_freq)
        self.dt = 1.0 / self.control_freq
        self.motion_speed = float(motion_speed)
        self.max_command_step = float(max_command_step)
        self.max_ee_step = float(max_ee_step)
        self._base_max_ee_step = float(max_ee_step)
        self._touch_setpoint: TouchSetpoint | None = None
        # None selects the new dynamics for touch; other families opt in with
        # an explicit env setting, also used by public-action replays.
        self.motion_solver = motion_solver
        self._motion_setpoint = None
        self._motion_plans: list[Any] = []
        self._motion_sim_step_originals: dict[str, Any] = {}
        self._motion_sim_step_instance_attributes: dict[str, tuple[bool, Any]] = {}
        self._motion_substep_active = False
        self.position_tolerance = float(position_tolerance)
        self.translation_gain = float(translation_gain)
        self._robot_model_hook = robot_model_hook
        self._tip_site_name = tip_site_name
        self._tip_geom_name = tip_geom_name
        self.trail_capacity = int(trail_capacity)
        self._supersample = int(supersample)
        self.scene: Scene | None = None
        self._backend: Any | None = None
        self._trajectory = Trajectory()
        self._touch_counts: Counter[str] = Counter()
        self._first_touch: dict[str, int] = {}
        self._tv_remote_state: dict[str, Any] | None = None
        self._tv_remote_display_ids: tuple[list[int], list[int]] = ([], [])
        self._tv_remote_public_osc = False
        self._tv_remote_latch = MechanicalPressLatch()
        self._tv_remote_recording_enabled = True
        self._tv_remote_touch_event_index: int | None = None
        self._osc_touch_contact_key: tuple[str, str | None] | None = None
        # touch toys: slide joint (qpos address, travel) per part id, and the
        # press that is still latched (see _after_public_osc_step)
        self._toy_slides: dict[str, tuple[int, float]] = {}
        self._osc_toy_press: tuple[str, float] | None = None
        self._tool_xy = np.zeros(2, dtype=float)
        self._commanded_tool_xy = np.zeros(2, dtype=float)
        self._translation_output_max = np.ones(3, dtype=float)
        self._orientation_output_max = np.ones(3, dtype=float)
        self._qpos_track: list[list[float]] = []
        self._capture_callback: Callable[[float, np.ndarray], None] | None = None
        self._capture_interval: float | None = None
        self._control_sample_callback: Callable[[dict[str, Any]], None] | None = None
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._sim_time = 0.0
        self._mj_renderer: SupersampledRenderer | None = None
        self._render_scene_option: Any | None = None
        self._metadata: dict[str, Any] = {}
        self.hover_z = TABLE_TOP_Z + 0.085
        self.press_z = TABLE_TOP_Z - 0.016

    def reset(self, scene: Scene) -> dict[str, Any]:
        if not isinstance(scene, Scene):
            raise TypeError("scene must be a Scene")
        self.close()
        self._policy_max_penetration_m = 0.
        self._policy_penetration_complete = True
        self.scene = Scene.from_dict(scene.to_dict())
        self._metadata = {"backdrop": backdrop_descriptor(self.scene.seed)}
        self._touch_counts = Counter()
        self._first_touch = {}
        self._tv_remote_state = tv_initial_state(self.scene.table)
        self._tv_remote_recording_enabled = False
        self._tv_remote_display_ids = ([], [])
        self._tv_remote_touch_active = False
        self._tv_remote_touch_applied = False
        self._tv_remote_public_osc = False
        self._tv_remote_touch_point = None
        self._tv_remote_touch_event_index = None
        self._tv_remote_latch = MechanicalPressLatch()
        self._tv_remote_press_payload: dict[str, Any] = {}
        self._osc_touch_contact_key = None
        self._osc_toy_press = None
        self._osc_touch_event_start_time = None
        self._osc_touch_event_index = None
        self._toy_slides = {}
        self._motion_setpoint = None
        self._motion_plans = []
        self._motion_failed_plans = []
        self._motion_failed_executions = []
        self._motion_disturbance_serial = 0
        self._motion_hold_diagnostics = []
        self._motion_contact_planning_seconds = 0.0
        self._motion_contact_ticks = Counter()
        self._motion_contact_seconds = Counter()
        self._motion_substep_samples: list[dict[str, Any]] = []
        self._motion_substep_consumed = True
        self._motion_substep_max_contact_depth_m = 0.0
        self._motion_substep_native_max_contact_depth_m = 0.0
        self._motion_substep_native_union_max_contact_depth_m = 0.0
        self._motion_substep_geometric_max_contact_depth_m = 0.0
        self._motion_depth_observations = 0
        self._motion_depth_observer = None
        self._motion_substep_observed_steps = 0
        self._motion_substep_diagnostics = {"physics_steps": 0, "contact_steps": 0,
                                            "maximum_all_contact_depth_m": 0.0}
        self._trajectory = Trajectory()
        self._capture_callback = None
        self._capture_interval = None
        self._control_sample_callback = None
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        # hover_margin lets tool-bearing subclasses (stylus, driver) raise
        # the travel plane by their tip offset before the very first move.
        receptacle_style = self.scene.table.get("receptacle_geometry_style")
        receptacle_clearance = (
            max(
                (
                    float(receptacle.get("z", 0.0)) + receptacle_release_height(receptacle_style)
                    for receptacle in self.scene.table.get("receptacles", [])
                ),
                default=0.0,
            )
            if receptacle_style is not None
            else 0.0
        )
        self.hover_z = (
            TABLE_TOP_Z
            + max(_part_height(spec) for spec, _ in self.scene.parts)
            + getattr(self, "hover_margin", 0.060)
            + receptacle_clearance
        )
        from .touch_toys import toys_applicable

        # touch_in_order scenes (toys; the travel plane above clears the
        # tallest toy, the press stops at first contact with the toy top)
        self._touch_toys = toys_applicable(self.scene)
        if self._touch_toys and type(self) is not RobotTabletopEnv:
            raise ValueError("touch_in_order toy scenes run on RobotTabletopEnv itself")
        self.press_z = TABLE_TOP_Z - 0.016
        self._reset_simulator()
        marker = np.asarray(
            self.scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
        )
        if self._pose_hold_active():
            # Start in the held posture family instead of dragging the arm
            # from robosuite's init_qpos with a translation-only servo (which
            # left the wrist twisted ~130 deg away from the null-space target).
            self._place_arm_at(np.asarray([marker[0], marker[1], self.hover_z]))
        # touch: the action is a setpoint delta (touch_robot.TouchSetpoint);
        # max_ee_step is the per-step setpoint clamp there, not a kill
        self._touch_setpoint = TouchSetpoint(self) if self._pose_hold_active() else None
        if self.robot == "Panda" and (
            self.motion_solver is True
            or (self.motion_solver is None and self._pose_hold_active())
        ):
            from .planned_setpoint import PlannedSetpoint

            self._motion_setpoint = PlannedSetpoint(self)
        self.max_ee_step = TOUCH_SETPOINT_STEP_MAX if self._pose_hold_active() else self._base_max_ee_step
        self._move_segment(
            np.asarray([marker[0], marker[1], self.hover_z]),
            record_samples=False,
            settle_steps=20,
        )
        # Dynamic caps settle for a fixed number of control steps. Do not use
        # an early-break tolerance here: identical seeds must consume the same
        # integration schedule before the public state is exposed.
        reset_target = self._eef_pos()
        for _ in range(BUTTON_RESET_SETTLE_STEPS):
            self._servo_once(reset_target, record_samples=False)
        self._commanded_tool_xy = marker.copy()
        self._tool_xy = self._eef_pos()[:2]
        self._sim_time = 0.0
        self._qpos_track = [self._qpos()]
        self._trajectory = Trajectory(tool_xy=[self._tool_xy.tolist()])
        self._motion_episode_native_epoch = float(self._backend.sim.data.time)
        self._tv_remote_recording_enabled = True
        self._install_motion_substep_observer()
        return self.state()

    def _install_motion_substep_observer(self) -> None:
        """Observe real touch contacts at the simulator's physics rate.

        A 2 ms impact can disappear before the 50 ms control tick ends. Keep
        that measured contact and its duration; no commanded target enters
        this sensor. Installing after reset avoids counting reset settling.
        """
        if self._motion_setpoint is None and self.contact_mode is ContactMode.STRICT:
            return
        assert self._backend is not None
        if self._motion_sim_step_originals:
            raise RuntimeError("touch physics observer already installed")
        sim = self._backend.sim
        for name in ("step", "step2"):
            original = getattr(sim, name)
            self._motion_sim_step_originals[name] = original
            attributes = getattr(sim, "__dict__", {})
            self._motion_sim_step_instance_attributes[name] = (name in attributes, attributes.get(name))

            def observed_step(*args: Any, _original=original, **kwargs: Any) -> Any:
                value = _original(*args, **kwargs)
                if self._motion_substep_active:
                    self._observe_motion_touch_substep()
                return value

            setattr(sim, name, observed_step)

    def _observe_motion_geometry(self,*,preflight=False) -> None:
        """Check cached collisions and freshly forwarded scratch geometry."""
        sim=self._backend.sim
        observer=getattr(self,'_motion_depth_observer',None)
        if observer is None:
            from vifbench.motion.contact_observer import ContactDepthObserver
            observer=self._motion_depth_observer=ContactDepthObserver(sim.model)
        self._check_policy_physics(sim.data)
        row=observer.observe_pair(sim.data)
        known = [value for observation in row['evaluations']
                 for key in ('native_known_depth_m','geometric_known_depth_m')
                 if (value := observation.get(key)) is not None]
        self._track_policy_penetration(max(known, default=0.), complete=row['geometry_complete'])
        if self.contact_mode is ContactMode.POLICY_EVALUATION:
            self._policy_partial_depth = self._known_policy_depth(row, data=sim.data, observer=self._motion_depth_observer)
        diagnostics=self._motion_substep_diagnostics
        self._motion_depth_observations=getattr(self,'_motion_depth_observations',0)+1
        for field,attribute,key in (
            ('native_depth_m','_motion_substep_native_union_max_contact_depth_m','maximum_native_union_contact_depth_m'),
            ('geometric_depth_m','_motion_substep_geometric_max_contact_depth_m','maximum_geometric_contact_depth_m'),
            ('depth_m','_motion_substep_max_contact_depth_m','maximum_conservative_contact_depth_m')):
            value=row[field]
            if self.contact_mode is ContactMode.POLICY_EVALUATION and field == 'depth_m' and value is None:
                value = self._policy_partial_depth
            previous=getattr(self,attribute,0.)
            setattr(self,attribute,max(previous,value) if value is not None and math.isfinite(previous) else float('nan'))
            if value is not None:
                diagnostics[key]=max(diagnostics.get(key,0.),value)
        if not preflight:
            # Preserve V15's native stream: cached raw-step contacts only.
            value=row['evaluations'][0]['native_depth_m']
            previous=getattr(self,'_motion_substep_native_max_contact_depth_m',0.)
            self._motion_substep_native_max_contact_depth_m=(max(previous,value)
                if value is not None and math.isfinite(previous) else float('nan'))
            if value is not None:
                diagnostics['maximum_all_contact_depth_m']=max(diagnostics.get('maximum_all_contact_depth_m',0.),value)
        diagnostics['geometry_complete']=diagnostics.get('geometry_complete',True) and row['geometry_complete']
        diagnostics['geometry_evaluations']=diagnostics.get('geometry_evaluations',0)+len(row['evaluations'])
        diagnostics['checked_contacts']=diagnostics.get('checked_contacts',0)+row['checked_contacts']
        diagnostics['unchecked_contacts']=diagnostics.get('unchecked_contacts',0)+row['unchecked_contacts']
        if not row['geometry_complete']:
            diagnostics['unavailable_geometry_observations']=diagnostics.get('unavailable_geometry_observations',0)+1
        if row['evaluations'][0]['native_depth_m'] is None:
            diagnostics['nonfinite_contact_observations']=diagnostics.get('nonfinite_contact_observations',0)+1

    def _observe_motion_touch_substep(self) -> None:
        assert self._backend is not None
        data = self._backend.sim.data
        self._check_policy_physics(data)
        now = float(data.time)
        elapsed = now - self._motion_substep_last_time
        if elapsed <= 1e-12:
            return  # A nested step wrapper must not count the same step twice.
        started = self._motion_substep_last_time
        self._motion_substep_last_time = now
        self._observe_motion_geometry()
        if self.contact_mode is ContactMode.POLICY_EVALUATION:
            depth = self._motion_substep_max_contact_depth_m
            if not math.isfinite(depth) or depth > self.contact_limit_m + 1e-9:
                raise self._osc_physical_error(f'policy contact depth {depth} m exceeds 20 mm or is unavailable')
        diagnostics = self._motion_substep_diagnostics
        self._motion_substep_observed_steps += 1
        diagnostics["physics_steps"] += 1
        if not self._pose_hold_active():
            return  # Other planned Panda families retain the depth sensor.
        contacts = self._relevant_contacts()
        pid = self._resolve_touch_contacts(contacts)[0] if contacts else None
        self._motion_substep_samples.append({"part_id": pid, "contacts": contacts,
            "seconds": elapsed, "physics_time": started, "observed_native_time": now,
            "tool_position": self._eef_pos()})
        if contacts:
            self._motion_contact_seconds[pid] += elapsed
            diagnostics["contact_steps"] += 1

    def _fold_motion_touch_substeps(self) -> None:
        if self._motion_substep_consumed:
            return
        self._motion_substep_consumed = True
        for sample in self._motion_substep_samples:
            if not sample["contacts"]:
                self._osc_touch_contact_key = None
                continue
            pid = sample["part_id"]
            key = ("contact", pid)
            if key != self._osc_touch_contact_key and not self._toy_press_latched(pid):
                self._record_touch(sample["contacts"])
                event = self._trajectory.events[-1]
                event["tool_tip_xy"] = np.asarray(sample["tool_position"])[:2].tolist()
                event.update(t=float(sample['observed_native_time']-self._motion_episode_native_epoch),
                    native_time=float(sample['observed_native_time']),
                    native_time_epoch=float(self._motion_episode_native_epoch),
                    tool_position=np.asarray(sample['tool_position']).tolist(),
                    event_index=len(self._trajectory.events)-1)
                self._latch_toy_press(pid)
                if pid in self._toy_slides:
                    self._osc_toy_press = (pid, float(sample["tool_position"][2]))
                self._osc_touch_event_start_time = sample["physics_time"]
                self._osc_touch_event_index = len(self._trajectory.events) - 1
            index = self._osc_touch_event_index
            if index is not None and 0 <= index < len(self._trajectory.events):
                event = self._trajectory.events[index]
                if event.get("part_id") == pid:
                    event["hold"] = float(event.get("hold", 0.0)) + sample["seconds"]
            self._osc_touch_contact_key = key
        for pid in {sample["part_id"] for sample in self._motion_substep_samples if sample["contacts"]}:
            self._motion_contact_ticks[pid] += 1
        contacts = self._relevant_contacts()
        key = ("contact", self._resolve_touch_contacts(contacts)[0]) if contacts else None
        self._osc_touch_contact_key = key
        self._release_toy_press(key)
        if self._osc_toy_press is None and key is None:
            self._osc_touch_event_start_time = None
            self._osc_touch_event_index = None

    def _touch_control_contacts(self) -> list[dict[str, Any]]:
        """The first real contact in the current tick, including brief impacts."""
        if self._motion_sim_step_originals and self._pose_hold_active():
            return next((sample["contacts"] for sample in self._motion_substep_samples
                         if sample["contacts"]), [])
        return self._relevant_contacts()

    def _reset_simulator(self) -> None:
        assert self.scene is not None
        from robosuite.controllers import load_composite_controller_config

        width, height = self.scene.camera["resolution"]
        width = int(self.camera_width or width)
        height = int(self.camera_height or height)
        self._render_size = (width, height)
        render_camera_dict = copy.deepcopy(self.scene.camera)
        render_camera_dict["resolution"] = [width, height]
        backend_cls = _backend_class()
        controller_configs = load_composite_controller_config(robot=self.robot)
        if self._pose_hold_active():
            configure_touch_controller(controller_configs["body_parts"]["right"], self)
        elif self.motion_solver is True:
            controller_configs["body_parts"]["right"]["kp"] = [300.0] * 6
        if self.robot == "Panda" and (self.motion_solver is True
                or (self.motion_solver is None and self._pose_hold_active())):
            # A single six-axis operational inertia avoids translation /
            # orientation cross-coupling while following the shared plan.
            controller_configs["body_parts"]["right"]["uncouple_pos_ori"] = False
        self._backend = backend_cls(
            vif_scene=self.scene,
            vif_camera_dict=render_camera_dict,
            vif_robot_model_hook=self._robot_model_hook,
            vif_tip_site_name=self._tip_site_name,
            vif_tip_geom_name=self._tip_geom_name,
            vif_trail_capacity=self.trail_capacity,
            robots=self.robot,
            controller_configs=controller_configs,
            initialization_noise=(
                self.scene.table.get("block_robot_initialization_noise")
                if self.scene.table.get("block_build_large") is True else None
            ),
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=self.control_freq,
            lite_physics=True,
            horizon=10_000,
            ignore_done=True,
            hard_reset=False,
            camera_names=ROBOT_CAMERA,
            camera_heights=height,
            camera_widths=width,
            seed=self.seed,
        )
        self._backend.reset()
        # Shared cozy tabletop artwork.
        from .render_style import apply_render_style

        apply_render_style(getattr(self._backend.sim.model, "_model", self._backend.sim.model))
        self._toy_sync = None
        if getattr(self, "_touch_toys", False):
            from .touch_toys import ToyPressSync

            self._toy_sync = ToyPressSync(
                getattr(self._backend.sim.model, "_model", self._backend.sim.model)
            )
            self._toy_slides = {
                pid: (int(item["qadr"]), float(item["travel"]))
                for pid, item in self._toy_sync.toys.items()
                if item["qadr"] is not None and item["travel"]
            }
        if self._tv_remote_state is not None:
            self._tv_remote_display_ids = tv_display_ids(
                self._backend.sim.model._model, self._tv_remote_state, robot=True
            )
            tv_update_display(self._backend.sim.model._model, self._tv_remote_state, self._tv_remote_display_ids)
        controller = self._backend.robots[0].part_controllers.get("right")
        if controller is None or getattr(controller, "name", None) != "OSC_POSE":
            raise RuntimeError("RobotTabletopEnv requires robosuite 1.5 OSC_POSE")
        output_max = np.asarray(
            getattr(controller, "output_max", np.ones(6)), dtype=float
        )
        self._translation_output_max = np.maximum(np.abs(output_max[:3]), 1e-6)
        self._osc_translation_output_max = self._translation_output_max.copy()
        if self._pose_hold_active() or self.motion_solver is True:
            # touch actions are setpoint deltas in metres (TouchSetpoint)
            self._translation_output_max = np.ones(3, dtype=float)
        orientation_output = (
            output_max[3:6] if output_max.size >= 6 else np.ones(3, dtype=float)
        )
        self._orientation_output_max = np.maximum(np.abs(orientation_output), 1e-6)

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        self._require_reset()
        if isinstance(action, dict) and set(action) == {"osc"}:
            return self._step_osc(action["osc"])
        if not isinstance(action, dict) or set(action) not in (
            {"goto"},
            {"touch"},
            {"touch", "hold"},
        ):
            raise ValueError(
                "action must be {'goto': [x,y]}, {'touch': True}, or "
                "{'touch': True, 'hold': seconds}"
            )
        clean = canonicalize(action, "action")
        info: dict[str, Any] = {}
        hold_seconds: float | None = None
        if "goto" in clean:
            point = clean["goto"]
            if not isinstance(point, list) or len(point) != 2 or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in point
            ):
                raise ValueError("goto must contain two numbers")
            target = np.asarray(point, dtype=float)
            hover = np.asarray([target[0], target[1], self.hover_z])
            self._move_segment(hover, record_samples=True)
            if self._pose_hold_active():
                for _ in range(TOUCH_GOTO_SETTLE_MAX):
                    error = hover - self._eef_pos()
                    if (
                        float(np.linalg.norm(error[:2])) <= TOUCH_PRESS_XY_TOLERANCE
                        and abs(float(error[2])) <= self.position_tolerance
                    ):
                        break
                    self._servo_once(hover, record_samples=True)
            self._commanded_tool_xy = target.copy()
        else:
            if clean["touch"] is not True:
                raise ValueError("touch action value must be true")
            if "hold" in clean:
                hold = clean["hold"]
                if not isinstance(hold, (int, float)) or isinstance(hold, bool):
                    raise ValueError("touch hold must be a number of seconds")
                hold_seconds = float(hold)
                if not math.isfinite(hold_seconds) or hold_seconds < 0.0:
                    raise ValueError("touch hold must be finite and nonnegative")
                info["hold"] = hold_seconds
            info["part_id"] = self._touch(hold_seconds=hold_seconds)
        self._tool_xy = self._eef_pos()[:2]
        self._trajectory.actions.append(clean)
        self._trajectory.tool_xy.append(self._tool_xy.tolist())
        return self.state(), False, info

    def _step_osc(
        self, raw_action: Any
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        """Execute one public, control-rate OSC tick.

        This deliberately goes through the same actuator and recording path as
        ``_servo_once``.  It is public through ``step`` so policy-side callers
        never need a private simulator hook.
        """

        if not isinstance(raw_action, (list, tuple, np.ndarray)):
            raise TypeError("osc must contain seven numbers")
        if len(raw_action) != OSC_ACTION_DIM:
            raise ValueError("osc must contain exactly seven numbers")
        if not all(
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
            for value in raw_action
        ):
            raise TypeError("osc must contain seven numbers")
        command = np.asarray(raw_action, dtype=np.float32)
        if not np.isfinite(command).all():
            raise ValueError("osc values must be finite")
        self._before_public_osc_step(command)
        self._tv_remote_public_osc = True
        self._apply_osc_action(command, record_samples=True)
        self._tv_remote_public_osc = False
        self._tool_xy = self._eef_pos()[:2]
        self._after_public_osc_step(command)
        self._trajectory.actions.append(
            {"osc": [float(value) for value in command]}
        )
        return self.policy_observation(), False, {}

    def _before_public_osc_step(self, command: np.ndarray) -> None:
        """Subclass hook for command edges that must affect this physics tick."""

        del command

    def _after_public_osc_step(self, command: np.ndarray) -> None:
        """Synthesize one touch event per physical OSC contact episode."""

        del command
        if self._tv_remote_state is not None:
            # TV contact and release semantics are serviced before frame
            # capture for both public OSC and scripted control commands.
            return
        if self._motion_sim_step_originals and self._pose_hold_active():
            self._fold_motion_touch_substeps()
            return
        contacts = self._relevant_contacts()
        if contacts:
            part_id, _point = self._resolve_touch_contacts(contacts)
            contact_key: tuple[str, str | None] | None = ("contact", part_id)
        else:
            contact_key = None
        if contact_key is not None and contact_key != self._osc_touch_contact_key:
            if not self._toy_press_latched(contact_key[1]):
                self._record_touch(contacts)
                self._latch_toy_press(contact_key[1])
                self._osc_touch_event_start_time = float(self._sim_time)
                self._osc_touch_event_index = len(self._trajectory.events) - 1 if self._trajectory.events else None
        event_index = getattr(self, "_osc_touch_event_index", None)
        if (contact_key is not None and event_index is not None
                and 0 <= event_index < len(self._trajectory.events)):
            event = self._trajectory.events[event_index]
            if event.get("part_id") == contact_key[1]:
                event["hold"] = float(event.get("hold", 0.0)) + self.dt
        self._osc_touch_contact_key = contact_key
        self._release_toy_press(contact_key)
        if self._osc_toy_press is None and contact_key is None:
            self._osc_touch_event_start_time = None
            self._osc_touch_event_index = None

    # Spring-mounted touch toys: one press = one touch.  The fingertip hits a
    # light slide that is kicked away faster than the finger follows (contact
    # lost for 1-4 ticks on the way down) and whose spring rebound catches the
    # retreating finger (re-contact on the way up).  Those contact edges
    # belong to the same press, so a toy that was just touched re-arms only
    # once, out of contact, its slide is back near rest AND the fingertip is
    # back above the height of the press's first contact.  A different part
    # is always a new touch; non-toy parts keep the plain contact edge.
    TOY_REARM_SLIDE_FRAC = 0.1

    def _toy_press_latched(self, part_id: str | None) -> bool:
        return self._osc_toy_press is not None and self._osc_toy_press[0] == part_id

    def _latch_toy_press(self, part_id: str | None) -> None:
        if part_id is not None and part_id in self._toy_slides:
            self._osc_toy_press = (part_id, float(self._eef_pos()[2]))
        else:
            self._osc_toy_press = None

    def _release_toy_press(self, contact_key: tuple[str, str | None] | None) -> None:
        if self._osc_toy_press is None:
            return
        part_id, first_contact_z = self._osc_toy_press
        if contact_key is not None and contact_key[1] == part_id:
            return
        qadr, travel = self._toy_slides[part_id]
        assert self._backend is not None
        displacement = float(self._backend.sim.data.qpos[qadr])
        if (
            displacement >= -self.TOY_REARM_SLIDE_FRAC * travel
            and float(self._eef_pos()[2]) >= first_contact_z
        ):
            if self._motion_setpoint is None:
                self._osc_toy_press = None
                return
            import mujoco

            model = self._backend.sim.model._model
            data = self._backend.sim.data._data
            target_geoms = [g for g, pid in self._backend.vif_part_geom_ids.items()
                            if pid == part_id and (model.geom_contype[g] or model.geom_conaffinity[g])]
            clearance = min((float(mujoco.mj_geomDistance(model, data, a, b, .006, None))
                             for a in self._backend.vif_fingertip_geom_ids for b in target_geoms),
                            default=.006)
            if clearance >= .005:
                self._osc_toy_press = None

    def _touch(
        self,
        *,
        control_steps: tuple[int, int, int] | None = None,
        hold_seconds: float | None = None,
    ) -> str | None:
        contact_ticks_before = getattr(self, "_motion_contact_ticks", Counter()).copy()
        event_holds_before = [float(event.get("hold", 0.0)) for event in self._trajectory.events]
        if self._tv_remote_state is not None:
            self._tv_remote_touch_active = True
            self._tv_remote_touch_applied = False
            self._tv_remote_press_payload = {}
            self._tv_remote_touch_point = None
            self._tv_remote_touch_event_index = None
        start = self._eef_pos()
        if self._pose_hold_active():
            # descend straight down over the commanded part (the servo
            # removes any residual hover offset) instead of a diagonal
            # reference from wherever the hover ended
            start = np.asarray(
                [self._commanded_tool_xy[0], self._commanded_tool_xy[1], start[2]],
                dtype=float,
            )
        target = np.asarray(
            [self._commanded_tool_xy[0], self._commanded_tool_xy[1], self.press_z],
            dtype=float,
        )
        contacts: list[dict[str, Any]] = []
        extra_hold_steps = (
            0
            if hold_seconds is None
            else int(math.ceil(float(hold_seconds) / self.dt))
        )
        if control_steps is None:
            distance = float(np.linalg.norm(target - start))
            press_speed = (
                float(self.touch_press_speed) if self._pose_hold_active() else 0.11
            )
            steps = max(6, int(math.ceil(distance / (press_speed * self.dt))))
            for index in range(1, steps + 1):
                desired = start + _min_jerk(index / steps) * (target - start)
                self._servo_once(desired, record_samples=True)
                current = self._touch_control_contacts()
                if current:
                    contacts = current
                    # Sustained loading is what makes the articulated cap move;
                    # do not stop when the second fingertip first registers.
                    for _ in range(BUTTON_PRESS_HOLD_STEPS + extra_hold_steps):
                        self._servo_once(
                            self._press_hold_target(target), record_samples=True
                        )
                        current = self._touch_control_contacts()
                        if current:
                            contacts = current
                    break
            if not contacts:
                for _ in range(12):
                    self._servo_once(target, record_samples=True)
                    contacts = self._touch_control_contacts()
                    if contacts:
                        break
                for _ in range(extra_hold_steps):
                    self._servo_once(target, record_samples=True)
                    current = self._touch_control_contacts()
                    if current:
                        contacts = current
        else:
            travel_steps, hold_steps, retract_steps = control_steps
            if travel_steps <= 0 or retract_steps <= 0 or hold_steps < 0:
                raise ValueError("timed touch requires positive travel/retract steps")
            for index in range(1, travel_steps + 1):
                desired = start + _min_jerk(index / travel_steps) * (target - start)
                if contacts and self._pose_hold_active():
                    desired[2] = max(
                        float(desired[2]), float(self._press_hold_target(target)[2])
                    )
                self._servo_once(desired, record_samples=True)
                current = self._touch_control_contacts()
                if current:
                    contacts = current
            # Hold at the press target so the laggy OSC end effector physically
            # arrives; without this the commanded pose reaches press depth only
            # on the final travel step and the fingertip never makes contact.
            for _ in range(hold_steps):
                self._servo_once(
                    self._press_hold_target(target) if contacts else target,
                    record_samples=True,
                )
                current = self._touch_control_contacts()
                if current:
                    contacts = current
            if not contacts and self._pose_hold_active():
                # Timed (demo-clip) press that has not reached the toy within
                # its budget: keep descending until first contact, bounded,
                # then hold briefly -- as the untimed oracle press does.  The
                # clip grows by these steps (_robot_demo extends its duration).
                for _ in range(TOUCH_GOTO_SETTLE_MAX):
                    self._servo_once(target, record_samples=True)
                    current = self._touch_control_contacts()
                    if current:
                        contacts = current
                        break
                if contacts:
                    for _ in range(PRESS_CONTACT_HOLD_STEPS):
                        self._servo_once(self._press_hold_target(target), record_samples=True)
                        current = self._touch_control_contacts()
                        if current:
                            contacts = current

        if self._motion_sim_step_originals and self._pose_hold_active():
            observed_events = [event for index, event in enumerate(self._trajectory.events)
                if event.get("kind") == "touch" and (index >= len(event_holds_before)
                    or float(event.get("hold", 0.0)) > event_holds_before[index] + 1e-12)]
            if not observed_events:
                raise PhysicalActionIncompletableError("touch made no measured physics-step contact")
            part_id = observed_events[0].get("part_id")
        else:
            part_id = self._record_touch(contacts, hold_seconds=hold_seconds)
        self._tv_remote_touch_active = False
        retract = np.asarray(
            [self._commanded_tool_xy[0], self._commanded_tool_xy[1], self.hover_z],
            dtype=float,
        )
        if control_steps is None:
            self._move_segment(retract, record_samples=True)
            # Let the cap return against its upper stop on a fixed schedule.
            # Touch semantics are event-based, so this only adds a physical
            # settling diagnostic to the ordinary robot execution path.
            for _ in range(BUTTON_RETURN_SETTLE_STEPS):
                self._servo_once(retract, record_samples=True)
        else:
            self._move_segment(
                retract,
                record_samples=True,
                settle_steps=0,
                control_steps=retract_steps,
            )
        if self._motion_setpoint is not None and hold_seconds is not None and not self._motion_sim_step_originals:
            for event in reversed(self._trajectory.events):
                if event.get("kind") == "touch" and event.get("part_id") == part_id:
                    event["hold"] = self.dt * (self._motion_contact_ticks[part_id] - contact_ticks_before[part_id])
                    break
        return part_id

    def _record_touch(
        self,
        contacts: list[dict[str, Any]],
        *,
        hold_seconds: float | None = None,
        tv_press_payload: dict[str, Any] | None = None,
    ) -> str | None:
        if (self._tv_remote_state is not None and self._tv_remote_touch_active
                and tv_press_payload is None and hold_seconds is not None
                and self._tv_remote_touch_event_index is not None):
            self._trajectory.events[self._tv_remote_touch_event_index]["hold"] = float(hold_seconds)
        if (self._tv_remote_state is not None and self._tv_remote_touch_active
                and self._tv_remote_touch_applied and tv_press_payload is None):
            return self._tv_remote_press_payload["tv_remote_press"]["id"]
        part_id, point = self._resolve_touch_contacts(contacts)
        if self._tv_remote_state is not None and tv_press_payload is None:
            # TV keys and non-key diagnostics are recorded only at actual
            # control-tick contact. A summary, including an airborne attempt,
            # must not manufacture a second contact or an invalid press.
            return part_id
        tool_tip_xy = self._eef_pos()[:2]
        event = {
            "kind": "touch",
            "part_id": part_id,
            "xy": point.tolist(),
            "tool_tip_xy": tool_tip_xy.tolist(),
            "index": len(self._trajectory.events),
        }
        if hold_seconds is not None:
            event["hold"] = float(hold_seconds)
        if self._tv_remote_state is not None:
            if tv_press_payload is not None:
                event.update(tv_press_payload)
            else:
                event.update(tv_record_press(self._tv_remote_state, part_id))
            tv_update_display(self._backend.sim.model._model, self._tv_remote_state, self._tv_remote_display_ids)
        self._trajectory.events.append(event)
        if part_id is not None:
            self._touch_counts[part_id] += 1
            if getattr(self, "_toy_sync", None) is not None:
                self._toy_sync.accept_touch(part_id, self._backend.sim.data._data.time)
            if part_id not in self._first_touch:
                self._first_touch[part_id] = len(self._first_touch)
        return part_id

    def _service_tv_remote_contacts(self) -> None:
        """Use the same mechanical first-contact rule for every control path."""
        assert self.scene is not None and self._tv_remote_state is not None
        if not self._tv_remote_recording_enabled:
            return
        contacts = self._relevant_contacts()
        part_id, point = self._resolve_touch_contacts(contacts) if contacts else (None, None)
        eef_z = float(self._eef_pos()[2])
        self._tv_remote_latch.observe(eef_z, part_id)
        key = next((key for key in self._tv_remote_state["keys"] if key["id"] == part_id), None)
        if key is not None:
            spec, pose = next((spec, pose) for spec, pose in self.scene.parts if spec["id"] == part_id)
            top = TABLE_TOP_Z + float(pose.get("z", 0.0)) + _part_height(spec)
            if self._tv_remote_latch.consume(part_id, top, eef_z):
                payload = tv_record_press(self._tv_remote_state, part_id)
                self._record_touch(contacts, tv_press_payload=payload)
                if self._tv_remote_touch_active and not self._tv_remote_touch_applied:
                    self._tv_remote_press_payload = payload
                    self._tv_remote_touch_point = point
                    self._tv_remote_touch_event_index = len(self._trajectory.events) - 1
                    self._tv_remote_touch_applied = True
        else:
            contact_key = ("contact", part_id) if contacts else None
            if contact_key is not None and contact_key != self._osc_touch_contact_key:
                self._record_touch(contacts, tv_press_payload=tv_record_press(self._tv_remote_state, part_id))
                if self._tv_remote_touch_active and self._tv_remote_touch_event_index is None:
                    self._tv_remote_touch_event_index = len(self._trajectory.events) - 1
        self._osc_touch_contact_key = ("contact", part_id) if contacts else None

    def _resolve_touch_contacts(
        self,
        contacts: list[dict[str, Any]],
    ) -> tuple[str | None, np.ndarray]:
        """Resolve the exact identity/point used by both edge gating and events."""

        assert self.scene is not None
        part_contacts = [entry for entry in contacts if entry.get("part_id")]
        if part_contacts:
            # The fingertip physically touched a part geom: label from that
            # contact directly rather than inferring from geometry.
            counts = Counter(str(entry["part_id"]) for entry in part_contacts)
            part_id = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            point = np.mean(
                np.asarray(
                    [
                        entry["xy"]
                        for entry in part_contacts
                        if str(entry["part_id"]) == part_id
                    ],
                    dtype=float,
                ),
                axis=0,
            )
        elif contacts:
            # Table-only contact: fall back to footprint containment of the
            # contact centroid (a press beside a part inside its footprint
            # still counts, exactly like the spec env's predicate).
            point = self._contact_centroid(contacts)
            candidates: list[tuple[float, str]] = []
            for spec, pose in self.scene.parts:
                if self._tv_remote_state is not None and spec.get("collision") is False:
                    continue
                distance = float(
                    np.linalg.norm(point - np.asarray(pose["xy"], dtype=float))
                )
                if distance <= footprint_radius(spec):
                    candidates.append((distance, str(spec["id"])))
            part_id = min(
                candidates,
                default=(math.inf, None),
                key=lambda value: (value[0], value[1]),
            )[1]
        else:
            # No physical contact at all (fingertip airborne): an explicit
            # miss.  Labeling from the commanded coordinates here would
            # fabricate a touch that never happened.
            point = self._commanded_tool_xy.copy()
            part_id = None
        return part_id, np.asarray(point, dtype=float)

    @staticmethod
    def _contact_centroid(entries: list[dict[str, Any]]) -> np.ndarray:
        by_finger: dict[str, list[np.ndarray]] = {}
        for entry in entries:
            by_finger.setdefault(entry["finger_side"], []).append(entry["xy"])
        return np.mean(
            [np.mean(points, axis=0) for points in by_finger.values()], axis=0
        )

    def _relevant_contacts(self) -> list[dict[str, Any]]:
        self._require_backend()
        import mujoco

        assert self._backend is not None
        sim = self._backend.sim
        fingertip_ids = self._backend.vif_fingertip_geom_ids
        part_ids = self._backend.vif_part_geom_ids
        table_id = self._backend.vif_table_geom_id
        result: list[dict[str, Any]] = []
        for contact_index in range(int(sim.data.ncon)):
            contact = sim.data.contact[contact_index]
            first, second = int(contact.geom1), int(contact.geom2)
            if first in fingertip_ids:
                finger_id, other = first, second
            elif second in fingertip_ids:
                finger_id, other = second, first
            elif not self._toy_slides:
                continue
            elif first in part_ids and second in self._backend.vif_robot_geom_ids:
                # A toy pressed by the palm or an arm link is still touched.
                finger_id, other = second, first
            elif second in part_ids and first in self._backend.vif_robot_geom_ids:
                finger_id, other = first, second
            else:
                continue
            if other not in part_ids and other != table_id:
                continue
            force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(
                sim.model._model, sim.data._data, contact_index, force
            )
            penetration = max(0.0, -float(contact.dist))
            if float(force[0]) < 0.01 and penetration < 1e-6:
                continue
            finger_name = str(sim.model.geom_id2name(finger_id))
            lowered_finger_name = finger_name.lower()
            if "finger1" in lowered_finger_name or "l_finger" in lowered_finger_name:
                finger_side = "1"
            elif "finger2" in lowered_finger_name or "r_finger" in lowered_finger_name:
                finger_side = "2"
            elif finger_id not in fingertip_ids:
                finger_side = "body"
            else:
                raise RuntimeError(
                    f"cannot classify parallel-jaw contact geom {finger_name!r}"
                )
            result.append(
                {
                    "part_id": part_ids.get(other),
                    "xy": np.asarray(contact.pos[:2], dtype=float).copy(),
                    "xyz": np.asarray(contact.pos, dtype=float).copy(),
                    "finger_side": finger_side,
                    "finger_geom_name": finger_name,
                    "other_geom_name": str(
                        sim.model.geom_id2name(other) or ""
                    ),
                    "normal_force_n": float(force[0]),
                    "penetration_m": penetration,
                }
            )
        return result

    def _move_planned(self, keys: Any, *, record_samples: bool = True) -> Any:
        """Plan and execute key poses through the shared solver.

        Set ``motion_solver=True`` on non-touch envs and on their replay envs.
        The legacy ``_move_segment`` stays available during family migrations.
        """
        from vifbench.motion import MotionSolver

        if self._motion_setpoint is None:
            raise ValueError("planned motion requires motion_solver=True at env construction")
        solver = MotionSolver()
        plan = solver.plan(self, keys)
        self._motion_plans.append(plan)
        solver.execute(self, plan, record_samples=record_samples)
        return plan

    def _move_segment(
        self,
        target: np.ndarray,
        *,
        record_samples: bool,
        settle_steps: int = 12,
        control_steps: int | None = None,
        motion_speed: float | None = None,
        linear_blend: float = 0.0,
        abort_if: Callable[[], bool] | None = None,
    ) -> None:
        start = self._eef_pos()
        distance = float(np.linalg.norm(np.asarray(target, dtype=float) - start))
        if control_steps is not None and control_steps <= 0:
            raise ValueError("control_steps must be positive")
        if motion_speed is not None:
            selected_speed = float(motion_speed)
        elif self._pose_hold_active():
            selected_speed = float(self.touch_motion_speed)
        else:
            selected_speed = self.motion_speed
        if not math.isfinite(selected_speed) or selected_speed <= 0.0:
            raise ValueError("motion_speed must be finite and positive")
        if not math.isfinite(linear_blend) or not 0.0 <= linear_blend <= 1.0:
            raise ValueError("linear_blend must lie in [0, 1]")
        steps = (
            max(1, int(math.ceil(distance / (selected_speed * self.dt))))
            if control_steps is None
            else int(control_steps)
        )
        for index in range(1, steps + 1):
            alpha = index / steps
            reference = (1.0 - linear_blend) * _min_jerk(alpha) + linear_blend * alpha
            desired = start + reference * (
                np.asarray(target, dtype=float) - start
            )
            self._servo_once(desired, record_samples=record_samples)
            if abort_if is not None and bool(abort_if()):
                return
        for _ in range(settle_steps):
            if float(np.linalg.norm(np.asarray(target) - self._eef_pos())) <= self.position_tolerance:
                break
            self._servo_once(np.asarray(target), record_samples=record_samples)
            if abort_if is not None and bool(abort_if()):
                return

    def _servo_once(
        self,
        target: np.ndarray,
        *,
        record_samples: bool,
        tool_roll_radians: float = 0.0,
    ) -> None:
        self._require_backend()
        assert self._backend is not None
        if self._motion_setpoint is not None:
            if float(tool_roll_radians) != 0.0:
                raise ValueError("planned setpoints need a complete orientation target")
            action = self._motion_setpoint.oracle_action(
                target, self._tool_target_matrix if self._pose_hold_active()
                else self._motion_setpoint.rot,
            )
            self._set_scripted_aux_action(action)
            self._apply_osc_action(action, record_samples=record_samples)
            return
        hold = self._pose_hold_active() and float(tool_roll_radians) == 0.0
        if hold and self._touch_setpoint is not None:
            # touch: move the setpoint onto the reference (the recorded action)
            self._apply_osc_action(
                self._touch_setpoint.oracle_action(target, self._tool_target_matrix),
                record_samples=record_samples,
            )
            return
        before = self._eef_pos()
        delta = np.asarray(target, dtype=float) - before
        norm = float(np.linalg.norm(delta))
        if hold:
            # the 3 cm step cap applies to the horizontal and the vertical
            # error separately: a long transport no longer scales the height
            # correction away (the arm sagged >2 cm), and a press (whose z
            # reference sits below the contact) keeps full lateral stiffness
            # instead of letting the fingertip slide on the toy
            step_cap = float(self.touch_max_command_step)
            xy_norm = float(np.linalg.norm(delta[:2]))
            if xy_norm > step_cap:
                delta[:2] *= step_cap / xy_norm
            z_cap = float(self.touch_max_command_step_z)
            delta[2] = float(np.clip(delta[2], -z_cap, z_cap))
        elif norm > self.max_command_step:
            delta *= self.max_command_step / norm
        action = np.zeros(self._backend.action_dim, dtype=np.float32)
        action[:3] = np.clip(
            self.translation_gain * delta / self._translation_output_max,
            -1.0,
            1.0,
        )
        if hold:
            action[3:6] = np.clip(
                TOUCH_ORIENTATION_GAIN
                * _rotation_error_vector(self._tool_target_matrix, self._eef_matrix())
                / self._orientation_output_max,
                -1.0,
                1.0,
            )
            # (the null-space posture target follows the achieved fingertip
            # position in _apply_osc_action, shared with the public OSC step)
        if float(tool_roll_radians) != 0.0:
            action[3:6] = _tool_frame_roll_action(
                self._eef_matrix(),
                float(tool_roll_radians),
                self._orientation_output_max,
            )
        self._set_scripted_aux_action(action)
        self._apply_osc_action(action, record_samples=record_samples)

    def _pose_hold_active(self) -> bool:
        # Panda only: the posture seed / tool yaw are Panda-specific (the a2
        # Sawyer demo demonstrator keeps the historical servo).
        return bool(getattr(self, "_touch_toys", False)) and self.robot == "Panda"

    def _press_hold_target(self, target: np.ndarray) -> np.ndarray:
        """Press goal once the fingertips touched (see TOUCH_PRESS_LEAD)."""

        if not self._pose_hold_active():
            return np.asarray(target, dtype=float)
        hold = np.asarray(target, dtype=float).copy()
        hold[2] = max(float(hold[2]), float(self._eef_pos()[2]) - TOUCH_PRESS_LEAD)
        return hold

    @property
    def _tool_target_matrix(self) -> np.ndarray:
        return _tool_down_matrix(TOUCH_TOOL_YAW)

    def _arm_kinematics(self) -> tuple[Any, Any, np.ndarray, np.ndarray, np.ndarray, int]:
        """Scratch MuJoCo data for posture IK (never touches the live state)."""

        import mujoco

        assert self._backend is not None
        cached = getattr(self, "_arm_ik_cache", None)
        if cached is not None and cached[0] is self._backend:
            return cached[1]
        robot = self._backend.robots[0]
        model = getattr(self._backend.sim.model, "_model", self._backend.sim.model)
        data = mujoco.MjData(model)
        qpos_index = np.asarray(robot._ref_joint_pos_indexes, dtype=int)
        qvel_index = np.asarray(robot._ref_joint_vel_indexes, dtype=int)
        limits = np.asarray(model.jnt_range, dtype=float)[
            np.asarray(robot._ref_joint_indexes, dtype=int)
        ].copy()
        site_id = int(
            getattr(self._backend, "vif_tip_site_id", self._backend.vif_eef_site_id)
        )
        value = (model, data, qpos_index, qvel_index, limits, site_id)
        self._arm_ik_cache = (self._backend, value)
        return value

    def _posture_ik(
        self, position: np.ndarray, seed: np.ndarray, iterations: int
    ) -> tuple[np.ndarray, float, float]:
        """Damped least-squares IK onto (position, held tool orientation).

        The secondary (null-space) term pushes every joint away from its
        limits; warm-started from the previous posture it continues one
        posture family across the table.  Returns (q, pos_err, rot_err).
        """

        import mujoco

        model, data, qpos_index, qvel_index, limits, site_id = self._arm_kinematics()
        live = np.asarray(self._backend.sim.data.qpos)
        data.qpos[:] = live
        lower, upper = limits[:, 0], limits[:, 1]
        span = upper - lower
        rotation = self._tool_target_matrix
        q = np.clip(np.asarray(seed, dtype=float).copy(), lower, upper)
        jac_pos = np.zeros((3, model.nv))
        jac_rot = np.zeros((3, model.nv))
        eye = np.eye(7)
        error = np.zeros(6)
        for iteration in range(int(iterations) + 1):
            data.qpos[qpos_index] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            error[:3] = np.asarray(position, dtype=float) - data.site_xpos[site_id]
            error[3:] = _rotation_error_vector(
                rotation, data.site_xmat[site_id].reshape(3, 3)
            )
            if iteration == int(iterations):
                break
            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
            jac = np.vstack([jac_pos[:, qvel_index], jac_rot[:, qvel_index]])
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-4 * np.eye(6))
            near_lower = np.maximum((q - lower) / span, 1e-3)
            near_upper = np.maximum((upper - q) / span, 1e-3)
            push = 0.05 * 0.01 * (1.0 / near_lower - 1.0 / near_upper) / span
            step = pinv @ error + (eye - pinv @ jac) @ push
            q = np.clip(q + np.clip(step, -0.2, 0.2), lower, upper)
        return (
            q,
            float(np.linalg.norm(error[:3])),
            float(np.linalg.norm(error[3:])),
        )

    def _place_arm_at(self, position: np.ndarray) -> None:
        """Teleport the arm (unrecorded reset only) into the held posture."""

        assert self._backend is not None
        q, pos_err, rot_err = self._posture_ik(
            position, np.asarray(TOUCH_POSTURE_SEED, dtype=float), 400
        )
        if pos_err > 2e-3 or rot_err > math.radians(1.0):
            raise RuntimeError(
                f"touch start posture IK failed ({pos_err:.4f} m, "
                f"{math.degrees(rot_err):.2f} deg)"
            )
        robot = self._backend.robots[0]
        sim = self._backend.sim
        qpos_index = np.asarray(robot._ref_joint_pos_indexes, dtype=int)
        qvel_index = np.asarray(robot._ref_joint_vel_indexes, dtype=int)
        sim.data.qpos[qpos_index] = q
        sim.data.qvel[qvel_index] = 0.0
        sim.forward()
        controller = robot.part_controllers["right"]
        controller.update(force=True)
        controller.update_initial_joints(q.copy())
        self._posture_q = q.copy()

    def _update_posture_target(self, reference: np.ndarray) -> None:
        """Point the OSC null-space target at the IK posture of ``reference``
        (warm-started from the previous posture, so one family is kept)."""

        assert self._backend is not None
        seed = getattr(self, "_posture_q", None)
        if seed is None:
            return
        q, pos_err, _rot_err = self._posture_ik(reference, seed, 6)
        if pos_err > 0.05:
            # reference momentarily outside the IK basin (should not happen
            # on the table); keep the last posture rather than jump branches
            return
        self._posture_q = q
        controller = self._backend.robots[0].part_controllers["right"]
        controller.initial_joint = np.asarray(q, dtype=float).copy()

    def _set_scripted_aux_action(self, action: np.ndarray) -> None:
        """Populate non-arm channels for high-level scripted motion.

        Public ``osc`` actions bypass this hook and retain their policy-provided
        gripper channel. Tool subclasses override it when their scripted
        actuation differs from the historical closed-finger default.
        """

        if action.size > 6:
            action[6:] = 1.0

    def _apply_osc_action(
        self, action: np.ndarray, *, record_samples: bool
    ) -> None:
        """Apply a normalized OSC command and service control-rate hooks."""

        self._require_backend()
        assert self._backend is not None
        command = np.asarray(action, dtype=np.float32)
        if command.shape != (self._backend.action_dim,):
            raise ValueError(
                f"OSC command shape {command.shape} does not match execution_backend "
                f"action_dim {self._backend.action_dim}"
            )
        if not np.isfinite(command).all():
            raise ValueError("OSC command must be finite")
        if self.contact_mode is ContactMode.POLICY_EVALUATION:
            self._check_policy_physics(self._backend.sim.data)
        before = self._eef_pos()
        if self._motion_sim_step_originals:
            self._motion_substep_samples = []
            self._motion_substep_consumed = False
            self._motion_substep_max_contact_depth_m = 0.0
            self._motion_substep_native_max_contact_depth_m = 0.0
            self._motion_substep_native_union_max_contact_depth_m = 0.0
            self._motion_substep_geometric_max_contact_depth_m = 0.0
            self._motion_depth_observations = 0
            self._motion_substep_observed_steps = 0
            self._motion_substep_last_time = float(self._backend.sim.data.time)
            self._observe_motion_geometry(preflight=True)
            depth=float(self._motion_substep_max_contact_depth_m)
            if not math.isfinite(depth) or depth>self.contact_limit_m+1e-9:
                raise self._osc_physical_error(f'OSC preflight conservative contact depth {depth:.9f} m exceeds {self.contact_limit_m * 1000:g} mm cap or is unavailable')
        osc_command = command
        if self._motion_setpoint is not None:
            osc_command = self._motion_setpoint.command(command, self._backend.action_dim)
        elif self._pose_hold_active() and self._touch_setpoint is not None:
            # touch: ``command`` is a setpoint action (recorded as is)
            osc_command = self._touch_setpoint.command(command, self._backend.action_dim)
        if self._pose_hold_active() and self._motion_setpoint is None:
            # Touch toys (Panda): the OSC null-space posture target follows the
            # IK posture of the ACHIEVED fingertip position (a press reference
            # below the contact must not drag the null space toward a pose the
            # arm cannot reach -- that counter-rotated q5/q7).  It is part of
            # the env dynamics on every tick, oracle servo and public OSC step
            # alike, so recorded actions replay exactly through step({"osc"}).
            self._update_posture_target(before)
        if self._motion_sim_step_originals:
            self._motion_substep_active = True
        try:
            self._backend.step(osc_command)
        finally:
            self._motion_substep_active = False
        if self._motion_sim_step_originals and self._pose_hold_active():
            self._fold_motion_touch_substeps()
        elif self._motion_setpoint is not None and self._pose_hold_active():
            measured_contacts = self._relevant_contacts()
            if measured_contacts:
                pid, _point = self._resolve_touch_contacts(measured_contacts)
                self._motion_contact_ticks[pid] += 1
        if self._tv_remote_state is not None:
            self._service_tv_remote_contacts()
            tv_update_display(self._backend.sim.model._model, self._tv_remote_state, self._tv_remote_display_ids)
        if getattr(self, "_toy_sync", None) is not None:
            self._toy_sync(self._backend.sim.model._model, self._touch_counts,
                           self._backend.sim.data._data)
        after = self._eef_pos()
        displacement = float(np.linalg.norm(after - before))
        limit = .05 if self.contact_mode is ContactMode.POLICY_EVALUATION else self.max_ee_step
        if displacement > limit + 1e-9 and (
            self.contact_mode is ContactMode.POLICY_EVALUATION or self._motion_setpoint is not None or self._touch_setpoint is None
        ):
            raise self._osc_physical_error(
                f"OSC step moved EE {displacement:.5f} m, above "
                f"{limit:.5f} m limit "
                f"(before={np.round(before, 4).tolist()}, "
                f"after={np.round(after, 4).tolist()}, "
                f"command={np.round(np.asarray(command, dtype=float), 3).tolist()})"
            )
        observed = int(getattr(self, "_motion_substep_observed_steps", 0))
        if observed > 0 and (self._motion_setpoint is not None or self.contact_mode is ContactMode.POLICY_EVALUATION):
            depth = float(self._motion_substep_max_contact_depth_m)
            if not math.isfinite(depth) or depth > self.contact_limit_m + 1e-9:
                error = self._osc_physical_error(
                    f"OSC conservative contact depth {depth:.9f} m exceeds {self.contact_limit_m * 1000:g} mm cap or is unavailable "
                    f"(observed native steps={observed})"
                )
                raise error
        if record_samples:
            if self._control_sample_callback is None:
                self._record_control_sample()
            else:
                self._record_control_sample(commanded_action=command)
        self._after_osc_step()

    def _osc_physical_error(self, message: str) -> PhysicalActionIncompletableError:
        error = PhysicalActionIncompletableError(message)
        observed = int(getattr(self, "_motion_substep_observed_steps", 0))
        if self._motion_setpoint is not None:
            measured=bool(getattr(self,'_motion_depth_observations',0))
            native_field=('_motion_substep_native_max_contact_depth_m' if observed else
                '_motion_substep_native_union_max_contact_depth_m')
            native=float(getattr(self,native_field,float('nan'))) if measured else float('nan')
            error.native_contact_depth_m = native if math.isfinite(native) else None
            error.native_contact_depth_complete=math.isfinite(native)
            error.native_observed_steps = observed
            conservative=float(getattr(self,'_motion_substep_max_contact_depth_m',float('nan'))) if measured else float('nan')
            geometric=float(getattr(self,'_motion_substep_geometric_max_contact_depth_m',float('nan'))) if measured else float('nan')
            error.conservative_contact_depth_m=conservative if math.isfinite(conservative) else None
            error.geometric_contact_depth_m=geometric if math.isfinite(geometric) else None
            error.geometry_complete=math.isfinite(conservative)
            if self.contact_mode is ContactMode.POLICY_EVALUATION:
                error.geometry_complete = error.geometry_complete and self._policy_penetration_complete
            error.contact_depth_phase=('control' if observed else 'preflight') if measured else 'unobserved'
            error.native_contact_depth_source=('raw_step_cached' if observed else 'preflight_cached_and_fresh') if measured else 'unobserved'
            native_union=float(getattr(self,'_motion_substep_native_union_max_contact_depth_m',float('nan'))) if measured else float('nan')
            error.native_union_contact_depth_m=native_union if math.isfinite(native_union) else None
        return self._contact_failure(error)

    def _after_osc_step(self) -> None:
        """Subclass hook run after every dialect or public OSC control tick."""

    def _record_control_sample(
        self,
        *,
        commanded_action: np.ndarray | None = None,
    ) -> None:
        """Record one realized control-rate sample and service frame capture."""

        control_callback = self._control_sample_callback
        if control_callback is None:
            self._sim_time += self.dt
            self._qpos_track.append(self._qpos())
            self._append_control_trajectory_sample()
            if self._capture_callback is not None and (
                self._capture_interval is None
                or self._sim_time + 1e-12 >= self._next_capture_time
            ):
                self._capture_callback(self._sim_time, self.render())
                if self._capture_interval is not None:
                    while self._next_capture_time <= self._sim_time + 1e-12:
                        self._next_capture_time += self._capture_interval
            return

        self._sim_time += self.dt
        self._qpos_track.append(self._qpos())
        self._append_control_trajectory_sample()
        captured_frame_index: int | None = None
        if self._capture_callback is not None and (
            self._capture_interval is None
            or self._sim_time + 1e-12 >= self._next_capture_time
        ):
            captured_frame_index = self._capture_frame_index + 1
            self._capture_callback(self._sim_time, self.render())
            self._capture_frame_index = captured_frame_index
            if self._capture_interval is not None:
                while self._next_capture_time <= self._sim_time + 1e-12:
                    self._next_capture_time += self._capture_interval
        if commanded_action is None:
            raise RuntimeError("control sample hook requires the commanded action")
        action = np.asarray(commanded_action, dtype=np.float32)
        if action.ndim != 1 or action.size < 7:
            raise RuntimeError("control sample hook requires a 7-dim action")
        control_callback(
            {
                "timestamp": float(self._sim_time),
                "action": action[:7].copy(),
                "state": self._control_state_vector(),
                "frame_index": captured_frame_index,
            }
        )

    def _append_control_trajectory_sample(self) -> None:
        """Substrate hook; touch trajectories are action/event sampled."""

    def _goto_travel_z(self) -> float:
        """Return the family-specific horizontal travel plane for a goto."""

        return float(self.hover_z)

    def _demo_goto(self, target: np.ndarray, control_steps: int) -> None:
        point = np.asarray(target, dtype=float)
        hover = np.asarray([point[0], point[1], self._goto_travel_z()])
        # Reserve the budget's slack (everything above the kinematic travel
        # minimum, capped) as a settle at the hover target: the OSC end
        # effector lags the min-jerk reference, and a press that starts
        # laterally off-target gets pinned there by table friction.  No early
        # break — the step count must consume the budget exactly so demo
        # timing and frame parity are preserved.
        distance = float(np.linalg.norm(hover - self._eef_pos()))
        min_travel = max(1, int(math.ceil(distance / (DEMO_MAX_EE_SPEED * self.dt))))
        travel = max(min(min_travel, control_steps), control_steps - DEMO_GOTO_SETTLE_MAX)
        settle = control_steps - travel
        self._move_segment(
            hover,
            record_samples=True,
            settle_steps=0,
            control_steps=travel,
        )
        for _ in range(settle):
            self._servo_once(hover, record_samples=True)
        if self._pose_hold_active():
            # Same bounded settle as the oracle's goto (TOUCH_PRESS_XY_TOLERANCE):
            # near the reach-region edge the timed budget can end ~1 cm off the
            # toy and the demo press then misses it.  The extra steps lengthen
            # the clip; _robot_demo extends its effective duration to match.
            for _ in range(TOUCH_GOTO_SETTLE_MAX):
                error = hover - self._eef_pos()
                if (
                    float(np.linalg.norm(error[:2])) <= TOUCH_PRESS_XY_TOLERANCE
                    and abs(float(error[2])) <= self.position_tolerance
                ):
                    break
                self._servo_once(hover, record_samples=True)
        self._commanded_tool_xy = point.copy()
        self._tool_xy = self._eef_pos()[:2]

    def _demo_hold(self, control_steps: int) -> None:
        if control_steps < 0:
            raise ValueError("control_steps must be non-negative")
        target = self._eef_pos()
        for _ in range(control_steps):
            self._servo_once(target, record_samples=True)

    def _demo_touch(
        self, travel_steps: int, hold_steps: int, retract_steps: int
    ) -> str | None:
        return self._touch(control_steps=(travel_steps, hold_steps, retract_steps))

    def set_frame_callback(
        self,
        callback: Callable[[float, np.ndarray], None] | None,
        *,
        interval: float | None = None,
    ) -> None:
        if interval is not None and interval <= 0.0:
            raise ValueError("capture interval must be positive")
        self._capture_callback = callback
        self._capture_interval = interval
        self._next_capture_time = self._sim_time + (interval or 0.0)
        self._capture_frame_index = -1

    def set_control_sample_callback(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        self._control_sample_callback = callback

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    @property
    def qpos_track(self) -> np.ndarray:
        return np.asarray(self._qpos_track, dtype=float)

    @property
    def button_qpos_track(self) -> dict[str, np.ndarray]:
        self._require_backend()
        assert self._backend is not None
        track = self.qpos_track
        return {
            part_id: track[:, qpos_index].copy()
            for part_id, qpos_index in self._backend.vif_button_joint_qpos.items()
        }

    def button_joint_positions(self) -> dict[str, float]:
        self._require_backend()
        assert self._backend is not None
        qpos = np.asarray(self._backend.sim.data.qpos, dtype=float)
        return {
            part_id: float(qpos[qpos_index])
            for part_id, qpos_index in self._backend.vif_button_joint_qpos.items()
        }

    @property
    def sim(self) -> Any:
        self._require_backend()
        assert self._backend is not None
        return self._backend.sim

    def part_site_positions(self) -> dict[str, list[float]]:
        self._require_backend()
        assert self._backend is not None
        return {
            part_id: np.asarray(
                self._backend.sim.data.site_xpos[site_id], dtype=float
            ).tolist()
            for part_id, site_id in self._backend.vif_part_site_ids.items()
        }

    def render_camera(self, camera_name: str) -> np.ndarray:
        self._require_backend()
        assert self._backend is not None
        import mujoco

        width, height = self._render_size
        raw_model = getattr(self._backend.sim.model, "_model", self._backend.sim.model)
        raw_data = getattr(self._backend.sim.data, "_data", self._backend.sim.data)
        if self._mj_renderer is None:
            self._mj_renderer = SupersampledRenderer(
                raw_model,
                height=height,
                width=width,
                supersample=self.supersample,
                mujoco_module=mujoco,
            )
        toy_sync = getattr(self, "_toy_sync", None)
        if toy_sync is not None:
            # render-only: deform the toy visuals from their slide displacement
            toy_sync(raw_model, self._touch_counts, raw_data)
        if self._render_scene_option is None:
            self._render_scene_option = mujoco.MjvOption()
            self._render_scene_option.geomgroup[0] = 0
            self._render_scene_option.geomgroup[1] = 1
        render_kwargs = {"scene_transform": toy_sync.deform_scene} if toy_sync is not None else {}
        return self._mj_renderer.render(
            raw_data,
            camera=str(camera_name),
            scene_option=self._render_scene_option,
            **render_kwargs,
        )

    @property
    def supersample(self) -> int:
        """Immutable render scale captured by the cached renderer."""

        return self._supersample

    def render(self) -> np.ndarray:
        return self.render_camera(ROBOT_CAMERA)

    # When True, policy observations carry a LazyFrame that renders the camera
    # only if the policy reads the image.  A chunked policy consumes one frame
    # per chunk, so this removes ~50x software renders per episode.  Off by
    # default so recorders and evaluators keep eager frames.
    lazy_policy_frames: bool = False

    def action_contract(self):
        """Only the explicit planned Panda path uses this world-setpoint dialect."""
        if self._motion_setpoint is None:
            return None
        from vifbench.action_contract import panda_contract
        from .setpoint_guard import SETPOINT_WINDUP_M,SETPOINT_WINDUP_RAD
        if (float(self._motion_setpoint.translation_step)!=.05 or float(self._motion_setpoint.rotation_step)!=.25
                or SETPOINT_WINDUP_M!=.1 or SETPOINT_WINDUP_RAD!=.5 or float(self.dt)!=.05
                or float(self._backend.sim.model.opt.timestep)!=.002):
            raise ValueError('active planned Panda pose settings differ from the supported descriptor')
        fingers=not self._pose_hold_active()
        if fingers:
            model=getattr(self,'_gripper_model',None)
            if model is None or type(model).__name__!='PandaGripper' or float(model.speed)!=.2:
                raise ValueError('unsupported planned Panda auxiliary model')
        return panda_contract(fingers=fingers)

    def command_memory(self):
        from vifbench.action_contract import PANDA_MEMORY_ID,validate_command_memory,PANDA_GRIPPER_ID
        c=self.action_contract()
        if c is None:return None
        result={'schema':PANDA_MEMORY_ID,'position':self._motion_setpoint.pos.tolist(),
            'rotation':self._motion_setpoint.rot.tolist()}
        if c['id']==PANDA_GRIPPER_ID:
            result['gripper_current_action']=np.asarray(self._gripper_model.current_action,dtype=float).tolist()
        return validate_command_memory(result,c)

    def physical_events(self):
        return copy.deepcopy(self._trajectory.events)

    def replay_admission_state(self):
        if self.action_contract() is None:return None
        return {'state':np.asarray(self._control_state_vector(),np.float32).tolist(),
            'command_memory':self.command_memory(),'native_time':float(self._backend.sim.data.time),
            'episode_time':float(self._sim_time)}

    def policy_observation(self) -> dict[str, Any]:
        """Return the front RGB frame and recorder-identical proprioception."""

        self._require_reset()
        state = np.asarray(self._control_state_vector(), dtype=np.float32)
        if state.shape != (CONTROL_STATE_DIM,):
            raise RuntimeError(
                "pi0.5 observation requires the recorder's 9-dim control state, "
                f"got {state.shape}"
            )
        image: Any = LazyFrame(self.render) if self.lazy_policy_frames else self.render()
        result = {
            "image": image,
            "state": state.copy(),
        }
        contract=self.action_contract()
        if contract is not None:
            result.update(action_contract=contract,command_memory=self.command_memory(),
                physical_events=self.physical_events(),episode_time=float(self._sim_time))
        return result

    @property
    def metadata(self) -> dict[str, Any]:
        """Visual provenance excluded from Scene identity and policy state."""

        self._require_reset()
        return copy.deepcopy(self._metadata)

    def state(self) -> dict[str, Any]:
        self._require_reset()
        assert self.scene is not None
        parts = []
        for spec, pose in self.scene.parts:
            part_id = str(spec["id"])
            parts.append(
                {
                    "id": part_id,
                    "spec": copy.deepcopy(spec),
                    "pose": copy.deepcopy(pose),
                    "touch_count": int(self._touch_counts[part_id]),
                    "first_touch_order": self._first_touch.get(part_id),
                }
            )
        terminal = [
            {"id": str(spec["id"]), "pose": copy.deepcopy(pose)}
            for spec, pose in self.scene.parts
        ]
        return {
            "parts": parts,
            "tool_xy": self._tool_xy.tolist(),
            "stylus": {"xy": self._tool_xy.tolist(), "pen": "up"},
            "trace": [],
            "forbidden_regions": copy.deepcopy(
                self.scene.table.get("forbidden_regions", [])
            ),
            "obstacles": [
                {
                    "id": str(spec["id"]),
                    "spec": copy.deepcopy(spec),
                    "pose": copy.deepcopy(pose),
                }
                for spec, pose in self.scene.parts
                if spec["kind"] == "LatchedPanel"
            ],
            "touch_events": copy.deepcopy(self._trajectory.events),
            "physical_state": copy.deepcopy(terminal),
            "terminal_state": terminal,
            **({"tv_remote": copy.deepcopy(self._tv_remote_state)} if self._tv_remote_state is not None else {}),
        }

    def _eef_pos(self) -> np.ndarray:
        self._require_backend()
        assert self._backend is not None
        site_id = getattr(
            self._backend,
            "vif_tip_site_id",
            self._backend.vif_eef_site_id,
        )
        return np.asarray(
            self._backend.sim.data.site_xpos[site_id],
            dtype=float,
        ).copy()

    def _eef_quat(self) -> np.ndarray:
        self._require_backend()
        assert self._backend is not None
        return _quat_from_matrix(self._eef_matrix())

    def _eef_matrix(self) -> np.ndarray:
        self._require_backend()
        assert self._backend is not None
        site_id = getattr(
            self._backend,
            "vif_tip_site_id",
            self._backend.vif_eef_site_id,
        )
        return np.asarray(
            self._backend.sim.data.site_xmat[site_id],
            dtype=float,
        ).reshape(3, 3)

    def _gripper_qpos(self) -> np.ndarray:
        self._require_backend()
        assert self._backend is not None
        sim = self._backend.sim
        robot = self._backend.robots[0]
        gripper = robot.gripper
        if isinstance(gripper, dict):
            gripper = gripper.get("right", next(iter(gripper.values())))
        names: list[str] = []
        if gripper is not None:
            for attr in ("joints", "joint_names"):
                values = getattr(gripper, attr, None)
                if values is not None:
                    names.extend(str(value) for value in values)
        if not names:
            for joint_id in range(int(getattr(sim.model, "njnt", 0))):
                name = sim.model.joint_id2name(joint_id)
                if name and ("finger" in name or "gripper" in name):
                    names.append(str(name))
        values: list[float] = []
        for name in dict.fromkeys(names):
            try:
                joint_id = int(sim.model.joint_name2id(name))
            except Exception:
                continue
            qpos_index = int(sim.model.jnt_qposadr[joint_id])
            values.append(float(np.asarray(sim.data.qpos)[qpos_index]))
        return np.asarray(values, dtype=float)

    def _control_state_vector(self) -> np.ndarray:
        return control_state_vector(
            self._eef_pos(),
            self._eef_quat(),
            self._gripper_qpos(),
        )

    def _qpos(self) -> list[float]:
        self._require_backend()
        assert self._backend is not None
        return [float(value) for value in np.asarray(self._backend.sim.data.qpos)]

    def _require_reset(self) -> None:
        if self.scene is None or self._backend is None:
            raise RuntimeError("reset(scene) must be called before using the environment")

    def _require_backend(self) -> None:
        if self._backend is None:
            raise RuntimeError("simulator execution_backend is not initialized")

    def close(self) -> None:
        setpoint=getattr(self,"_motion_setpoint",None)
        close = getattr(setpoint, "close", None)
        if callable(close):
            close()
        originals = getattr(self, "_motion_sim_step_originals", {})
        if getattr(self, "_backend", None) is not None:
            for name, original in originals.items():
                had_attribute, value = getattr(self, "_motion_sim_step_instance_attributes", {}).get(
                    name, (True, original))
                if had_attribute:
                    setattr(self._backend.sim, name, value)
                else:
                    delattr(self._backend.sim, name)
        self._motion_sim_step_originals = {}
        self._motion_sim_step_instance_attributes = {}
        self._motion_substep_active = False
        renderer = getattr(self, "_mj_renderer", None)
        self._mj_renderer = None
        self._render_scene_option = None
        if renderer is not None:
            renderer.close()
        execution_backend = self._backend
        self._backend = None
        if execution_backend is not None:
            execution_backend.close()

    def __enter__(self) -> RobotTabletopEnv:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "CONTROL_FREQ",
    "CONTROL_STATE_DIM",
    "OSC_ACTION_DIM",
    "ROBOT_CAMERA",
    "RobotTabletopEnv",
    "TABLE_TOP_Z",
    "build_robot_arena",
    "build_robot_model_xml",
    "part_body_name",
    "part_geom_name",
    "part_joint_name",
    "part_site_name",
    "part_weld_name",
]

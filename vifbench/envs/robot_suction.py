"""Free-joint object pick-and-place execution for the suction contract."""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.core.scene import Scene

from .robot import TABLE_TOP_Z, RobotTabletopEnv, _min_jerk, _part_height
from .robot_pick_place import (
    nearest_open_receptacle,
    nearest_pick_obj,
    pick_place_event,
    pick_place_state,
    validate_pick_place_action,
)
from .rendering import DEFAULT_SUPERSAMPLE
from .receptacle_geometry import receptacle_release_height, receptacle_rest_height
from .tabletop import SpecTabletopEnv, Trajectory


SUCTION_ANCHOR_BODY = "vif_suction_anchor"
SUCTION_CUP_GEOM_NAMES = (
    "vif_suction_cup_stem",
    "vif_suction_cup_upper_bellows",
    "vif_suction_cup_lower_bellows",
    "vif_suction_cup_lip",
)
DEFAULT_CARRY_OFFSET = 0.040
DEFAULT_DROP_HEIGHT = 0.003
OSC_SUCTION_ENGAGE_THRESHOLD = 0.5
OSC_SUCTION_RELEASE_THRESHOLD = 0.3
OSC_SUCTION_TIP_OFFSET = 0.050
OSC_SUCTION_HEIGHT_TOLERANCE = 0.015
# A loaded pick is not complete until the realized end effector is effectively
# on its carry plane. Timestamp budgets remain useful for the reference
# trajectory, but they cannot be a safety boundary for OSC tracking under a
# welded payload or a realized-structure-dependent carry plane.
# Completion tolerance matches the guard: the carry-plane margin is 25 mm,
# so a <=5 mm asymptotic servo shortfall is safe. A 1 mm completion target
# made the demo-path retract (slow terminal convergence, 1.6 mm short after
# 32 extra ticks) a false failure. The b22 Sawyer render sweep then measured a
# 14.5 mm residual shortfall at that old 32-tick cap, so keep completion
# bounded but allow the slower arm three times that budget.
LOADED_RETRACT_Z_TOLERANCE = 0.005
LOADED_RETRACT_GUARD_SHORTFALL = 0.005
LOADED_RETRACT_MAX_EXTRA_STEPS = 96
# Scripted suction transitions finish against realized body state rather than
# assuming that the OSC reference has already been reached.  The old sequence
# rewrote the free joint at both edges to cover 17--40+ mm of controller lag.
# Keep the physical completion comfortably inside the 5 mm audit boundary and
# require two consecutive in-tolerance ticks so a still-moving anchor cannot
# hand a solver impulse to the newly welded / newly free body.
SUCTION_TRANSITION_POSITION_TOLERANCE = 0.0010
# Leave headroom below the 5 mm physicality threshold for the first loaded
# control tick. The weld reference removes this bounded residual exactly while
# retaining the established arm configuration for far-edge asset releases.
SUCTION_PICK_POSITION_TOLERANCE = 0.0030
SUCTION_REALISTIC_RELEASE_TOLERANCE = 0.0020
SUCTION_TRANSITION_CONTACT_XY_GUARD = 0.050
SUCTION_PRIMITIVE_CONTACT_XY_GUARD = 0.004
SUCTION_TRANSITION_STABILITY_TOLERANCE = 0.00025
SUCTION_TRANSITION_MAX_EXTRA_STEPS = 96
SUCTION_TRANSITION_STABLE_TICKS = 2
SUCTION_DEMO_DOWN_STEPS = 20
SUCTION_DEMO_RETRACT_STEPS = 20
SUCTION_DEMO_TERMINAL_SLACK_STEPS = 32
# Use a sub-millimetre near-contact release (inside the physical gripper's
# 2 mm approach) without changing the public suction scene/default contract,
# whose 3 mm value is embedded in authored timing and generation metadata.
SUCTION_RELEASE_APPROACH_HEIGHT = 0.0005
# V1 keeps physical block releases within 14 cm above the tabletop. That is
# below the conservative hover envelope used by the Panda/Sawyer OSC skin while
# still allowing four to six ordinary 24-35 mm blocks before templates must be
# rejected by generation rather than discovered mid-rollout.
BLOCK_STACK_HEIGHT_CAP = 0.140
BLOCK_SETTLED_POSITION_TOLERANCE = 0.012
BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD = 0.22
# Support validity follows the robot settle contract for current 3-D position
# and uprightness, plus block_build's tighter product-yaw tolerance.
# Historical topple flags remain recorded separately; they do not describe the
# current pose.
BLOCK_SEMANTIC_YAW_TOLERANCE_RAD = 0.05
RECEPTACLE_RELEASE_SNAP_POSITION_TOLERANCE = 0.010
RECEPTACLE_RELEASE_SNAP_UPRIGHT_TOLERANCE_RAD = 0.050


def _next_suction_release_lead(
    lead: np.ndarray,
    error: np.ndarray,
    stationary_ticks: int,
    *,
    position_change: float,
    needs_correction: bool,
    has_support_contact: bool,
    limit: float,
) -> tuple[np.ndarray, int, bool]:
    """One shared bounded compensator for both physical release stages."""
    if has_support_contact:
        return np.zeros(3, dtype=float), 0, False
    stationary_ticks = (
        stationary_ticks + 1
        if needs_correction and position_change <= SUCTION_TRANSITION_STABILITY_TOLERANCE
        else 0
    )
    if stationary_ticks < SUCTION_TRANSITION_STABLE_TICKS:
        return lead, stationary_ticks, False
    lead = lead + error
    lead_norm = float(np.linalg.norm(lead))
    if lead_norm > limit:
        lead *= limit / lead_norm
    return lead, 0, True


def _unwind_opposed_suction_lead(
    lead: np.ndarray, error: np.ndarray, *, tolerance: float,
) -> tuple[np.ndarray, bool]:
    """Remove stale compensation beyond the arrival band; never add bias."""
    lead = np.asarray(lead, dtype=float)
    error = np.asarray(error, dtype=float)
    if (lead.shape != (3,) or error.shape != (3,)
            or not np.isfinite(lead).all() or not np.isfinite(error).all()
            or not math.isfinite(tolerance) or tolerance < 0.0):
        raise ValueError("anti-windup requires finite xyz vectors and nonnegative tolerance")
    result = lead.copy()
    opposed = (lead * error < 0.0) & (np.abs(error) > tolerance)
    result[opposed] = np.sign(lead[opposed]) * np.maximum(
        0.0, np.abs(lead[opposed]) - (np.abs(error[opposed]) - tolerance),
    )
    return result, bool(np.any(result != lead))


def suction_place_target_z(
    spec: dict[str, Any],
    *,
    carry_offset: float = DEFAULT_CARRY_OFFSET,
    drop_height: float = DEFAULT_DROP_HEIGHT,
) -> float:
    """Return a world-z release target that leaves the suction tip clear."""

    baseline = TABLE_TOP_Z + float(carry_offset) + float(drop_height)
    if not spec.get("asset_ref"):
        return baseline
    return max(
        baseline,
        TABLE_TOP_Z
        + float(drop_height)
        + _part_height(spec)
        + OSC_SUCTION_TIP_OFFSET,
    )


def _receptacle_release_snap_target(
    actual_pose: np.ndarray | list[float],
    release_xy: np.ndarray | list[float],
    *,
    drop_height: float = DEFAULT_DROP_HEIGHT,
    support_height: float = 0.0,
) -> np.ndarray | None:
    """Return a grounded small-nuisance correction, or None for real errors."""

    pose = np.asarray(actual_pose, dtype=float)
    xy = np.asarray(release_xy, dtype=float)
    if pose.shape != (7,) or xy.shape != (2,) or not (
        np.isfinite(pose).all() and np.isfinite(xy).all()
    ):
        raise ValueError("receptacle release snap requires finite xyz-wxyz and xy")
    expected = np.asarray(
        [
            xy[0],
            xy[1],
            TABLE_TOP_Z + float(support_height) + float(drop_height),
        ],
        dtype=float,
    )
    position_error = float(np.linalg.norm(pose[:3] - expected))
    upright_error = _upright_error_from_wxyz(pose[3:7])
    if (
        position_error > RECEPTACLE_RELEASE_SNAP_POSITION_TOLERANCE
        or upright_error > RECEPTACLE_RELEASE_SNAP_UPRIGHT_TOLERANCE_RAD
    ):
        return None
    # Preserve the settled physical z instead of teleporting back to drop z.
    return np.asarray([xy[0], xy[1], pose[2]], dtype=float)


def suction_command_transition(
    active: bool,
    command: float,
    *,
    engage_threshold: float = OSC_SUCTION_ENGAGE_THRESHOLD,
    release_threshold: float = OSC_SUCTION_RELEASE_THRESHOLD,
) -> tuple[bool, str | None]:
    """Advance the raw-OSC suction latch with explicit hysteresis."""

    if not isinstance(active, (bool, np.bool_)):
        raise TypeError("active must be boolean")
    values = (float(command), float(engage_threshold), float(release_threshold))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("suction command and thresholds must be finite")
    if release_threshold >= engage_threshold:
        raise ValueError("release_threshold must be below engage_threshold")
    if not bool(active) and command > engage_threshold:
        return True, "engage"
    if bool(active) and command < release_threshold:
        return False, "release"
    return bool(active), None


def _yaw_from_wxyz(quaternion: np.ndarray | list[float]) -> float:
    """Return world-frame yaw from a MuJoCo wxyz quaternion."""

    quat = np.asarray(quaternion, dtype=float)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("quaternion must contain four finite wxyz values")
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0:
        raise ValueError("quaternion norm must be positive")
    w, x, y, z = quat / norm
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _upright_error_from_wxyz(quaternion: np.ndarray | list[float]) -> float:
    """Return body-Z tilt from world Z, independent of table-plane yaw."""

    quat = np.asarray(quaternion, dtype=float)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("quaternion must contain four finite wxyz values")
    norm = float(np.linalg.norm(quat))
    if norm <= 0.0:
        return math.inf
    _w, x, y, _mission = quat / norm
    body_z_dot_world_z = 1.0 - 2.0 * (x * x + y * y)
    return math.acos(float(np.clip(body_z_dot_world_z, -1.0, 1.0)))


def _wrapped_yaw_error(left: float, right: float) -> float:
    return abs((float(left) - float(right) + math.pi) % (2.0 * math.pi) - math.pi)


def _physical_block_payload(
    semantic_state: dict[str, Any],
    actual_by_id: dict[str, dict[str, Any]],
    *,
    held_obj: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Overlay physical poses and conservatively invalidate stale supports."""

    block_states = copy.deepcopy(semantic_state.get("block_states", []))
    currently_deviated: set[str] = set()
    for block_state in block_states:
        block_id = str(block_state["id"])
        actual = actual_by_id.get(block_id)
        if actual is None:
            continue
        semantic_pose = block_state["pose"]
        physical_pose = actual["pose"]
        position_error = float(
            np.linalg.norm(
                np.asarray(
                    [*physical_pose["xy"], physical_pose.get("z", 0.0)],
                    dtype=float,
                )
                - np.asarray(
                    [*semantic_pose["xy"], semantic_pose.get("z", 0.0)],
                    dtype=float,
                )
            )
        )
        upright_error = float(actual.get("upright_error_rad", 0.0))
        yaw_error = _wrapped_yaw_error(
            float(physical_pose.get("yaw", 0.0)),
            float(semantic_pose.get("yaw", 0.0)),
        )
        currently_toppled = (
            position_error > BLOCK_SETTLED_POSITION_TOLERANCE
            or upright_error > BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD
        )
        held = block_id == held_obj
        if (
            currently_toppled
            or yaw_error > BLOCK_SEMANTIC_YAW_TOLERANCE_RAD
            or held
        ):
            currently_deviated.add(block_id)
        block_state["pose"] = copy.deepcopy(physical_pose)
        block_state["held"] = held
        block_state["toppled"] = currently_toppled
        block_state["top_z"] = float(
            physical_pose.get("z", 0.0) + _part_height(actual["spec"])
        )

    # A relation is trustworthy only while both its child and every semantic
    # parent remain within the mirror envelope. We cannot re-derive contact
    # polygons from this layer without inventing MuJoCo contact semantics, so
    # invalidate the complete relation (including stability) conservatively.
    for block_state in block_states:
        block_id = str(block_state["id"])
        support_set = [str(value) for value in block_state.get("support_set", [])]
        relation_deviated = block_id in currently_deviated or any(
            parent_id in currently_deviated for parent_id in support_set
        )
        if relation_deviated:
            block_state["support_set"] = []
            block_state["support_polygon"] = []
            block_state["support_margin"] = -math.inf
            block_state["stable"] = False

    by_child = {
        str(block_state["id"]): copy.deepcopy(block_state["support_set"])
        for block_state in block_states
        if block_state.get("support_set")
        and not bool(block_state.get("held", False))
        and not bool(block_state.get("toppled", False))
        and bool(block_state.get("stable", False))
    }
    support_graph = {
        "rests_on": [
            {"child": child, "parents": copy.deepcopy(parents)}
            for child, parents in sorted(by_child.items())
        ],
        "by_child": by_child,
    }
    return block_states, support_graph


def append_suction_anchor(robot_model: Any) -> None:
    """Add a suction-only weld anchor and contactless rubber cup visual."""

    if (
        robot_model.worldbody.find(
            f".//body[@name='{SUCTION_ANCHOR_BODY}']"
        )
        is not None
    ):
        return
    for body in robot_model.worldbody.iter("body"):
        for site in body.findall("site"):
            if not str(site.get("name", "")).endswith("grip_site"):
                continue
            attributes = {
                "name": SUCTION_ANCHOR_BODY,
                "pos": site.get("pos", "0 0 0"),
            }
            if site.get("quat") is not None:
                attributes["quat"] = str(site.get("quat"))
            anchor = ET.SubElement(body, "body", **attributes)
            ET.SubElement(
                anchor,
                "inertial",
                pos="0 0 0",
                mass="0.001",
                diaginertia="0.000001 0.000001 0.000001",
            )
            # The supported Panda and Sawyer grip frames both point local +Z
            # down the tool axis.  Four stepped, overlapping cylinders read as
            # a short rubber bellows while keeping the final lip plane exactly
            # at OSC_SUCTION_TIP_OFFSET.  These are render-layer geoms only:
            # suction physics continues to be represented by the weld.
            cup_sections = (
                (SUCTION_CUP_GEOM_NAMES[0], 0.0045, 0.0165, 0.0255),
                (SUCTION_CUP_GEOM_NAMES[1], 0.0062, 0.0020, 0.0430),
                (SUCTION_CUP_GEOM_NAMES[2], 0.0082, 0.0020, 0.0465),
                (SUCTION_CUP_GEOM_NAMES[3], 0.0100, 0.00075, 0.04925),
            )
            for name, radius, half_height, z in cup_sections:
                ET.SubElement(
                    anchor,
                    "geom",
                    name=name,
                    type="cylinder",
                    size=f"{radius:.9g} {half_height:.9g}",
                    pos=f"0 0 {z:.9g}",
                    rgba="0.11 0.12 0.13 1",
                    contype="0",
                    conaffinity="0",
                    group="1",
                    mass="0",
                )
            return
    raise RuntimeError("robot gripper exposes no named grip_site for suction")


LEGACY_SUCTION_TOOL = "legacy"
BLOCK_BUILD_LARGE_SUCTION_TOOL_V1 = "block_build_large_suction_v1"
SUCTION_TOOL_PROFILES = (LEGACY_SUCTION_TOOL, BLOCK_BUILD_LARGE_SUCTION_TOOL_V1)


def _suction_xml_frame(element: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    if any(key in element.attrib for key in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("furniture suction requires the supported quaternion grip-frame schema")
    position = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    quat = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    if (position.shape != (3,) or quat.shape != (4,)
            or not np.isfinite(position).all() or not np.isfinite(quat).all()
            or np.linalg.norm(quat) == 0):
        raise ValueError("invalid furniture suction grip-frame transform")
    w, x, y, z = quat / np.linalg.norm(quat)
    rotation = np.asarray([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])
    return rotation, position


def append_block_large_suction_anchor(robot_model: Any) -> dict[str, Any]:
    """Furniture-style rod/cup on the existing dynamic suction anchor.

    Unlike the collaborator's rendering rig, retain finger bodies, geoms,
    joints, actuators and inertials for robosuite name/ID compatibility.
    Their visuals AND contacts are disabled. Reusing the four existing cup
    geoms preserves geom ordering; no kinematic rig or new collision cup is
    introduced. Finger-contact removal still requires physical requalification.
    """
    append_suction_anchor(robot_model)
    world = robot_model.worldbody
    parents = {child: parent for parent in world.iter() for child in parent}
    anchor = world.find(f".//body[@name='{SUCTION_ANCHOR_BODY}']")
    if anchor is None or anchor not in parents:
        raise ValueError("furniture suction anchor is missing")
    eef = parents[anchor]
    housing = parents.get(eef)
    if housing is None or housing.tag != "body":
        raise ValueError("furniture suction requires a grip-frame housing")
    matches = []
    for schema in (("leftfinger", "rightfinger"), ("l_finger", "r_finger")):
        selected = []
        for suffix in schema:
            found = [body for body in housing.findall("body")
                     if body.get("name", "") == suffix
                     or body.get("name", "").endswith("_" + suffix)]
            if len(found) != 1:
                break
            selected.append(found[0])
        if len(selected) == 2:
            matches.append(selected)
    if len(matches) != 1:
        raise ValueError("furniture suction requires Panda or Rethink paired finger subtrees")
    fingers = matches[0]
    disabled = []
    for finger in fingers:
        if not list(finger.iter("joint")):
            raise ValueError("furniture suction finger subtree has no compatibility joint")
        for geom in finger.iter("geom"):
            name = geom.get("name")
            if not name:
                raise ValueError("furniture suction requires named finger geoms")
            disabled.append(name)
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("rgba", "0 0 0 0")
            geom.attrib.pop("material", None)
    if not disabled:
        raise ValueError("furniture suction found no finger geoms")
    # Explicit contact pairs override geom masks, so remove only such pairs
    # involving the designated disabled fingers; retain every geom and body.
    removed_pairs = []
    root = getattr(robot_model, "root", None)
    if root is not None:
        for contact in root.iter("contact"):
            for pair in list(contact):
                if pair.tag == "pair" and ({pair.get("geom1"), pair.get("geom2")}
                                           & (set(disabled) | set(SUCTION_CUP_GEOM_NAMES))):
                    removed_pairs.append([pair.get("geom1"), pair.get("geom2")])
                    contact.remove(pair)
    eef_rotation, eef_position = _suction_xml_frame(eef)
    anchor_rotation, anchor_position = _suction_xml_frame(anchor)
    rotation = eef_rotation @ anchor_rotation
    position = eef_position + eef_rotation @ anchor_position
    housing_origin = -rotation.T @ position
    stem = anchor.find(f"geom[@name='{SUCTION_CUP_GEOM_NAMES[0]}']")
    if stem is None:
        raise ValueError("furniture suction legacy stem geom is missing")
    for key in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"):
        stem.attrib.pop(key, None)
    stem.set("size", "0.006")
    stem.set("fromto", " ".join(f"{v:.12g}" for v in [*housing_origin, 0., 0., .043]))
    stem.set("rgba", "0.25 0.26 0.30 1")
    # Original 10mm-radius lip fits 28mm blocks and ends at the original5cm
    # tip. The colleague's24mm-radius cup would be too large for this inventory.
    for name in SUCTION_CUP_GEOM_NAMES:
        geom = anchor.find(f"geom[@name='{name}']")
        if geom is None:
            raise ValueError("furniture suction legacy cup geom is missing")
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
        if name != SUCTION_CUP_GEOM_NAMES[0]:
            geom.set("rgba", "0.85 0.60 0.20 1")
    return {
        "profile": BLOCK_BUILD_LARGE_SUCTION_TOOL_V1,
        "reference": "bookcase_shelves.render._panda_suction_xml rod/cup style",
        "disabled_finger_bodies": [body.get("name") for body in fingers],
        "disabled_geom_names": sorted(disabled), "removed_contact_pairs": removed_pairs,
        "housing_origin_in_anchor": housing_origin.tolist(),
        "tip_offset_m": OSC_SUCTION_TIP_OFFSET, "cup_radius_m": .010,
        "internal_joints_actuators_inertials_retained": True,
        "contact_model": "contactless_rod_and_cup_with_existing_dynamic_weld",
        "qualification": "finger_contacts_changed_requires_requalification",
    }


def equality_id(sim: Any, name: str) -> int:
    """Resolve an equality name against robosuite's MuJoCo wrapper."""

    import mujoco

    result = int(
        mujoco.mj_name2id(
            sim.model._model,
            mujoco.mjtObj.mjOBJ_EQUALITY,
            name,
        )
    )
    if result < 0:
        raise ValueError(f"no equality constraint named {name!r}")
    return result


def configure_weld_relpose(
    sim: Any,
    equality_index: int,
    body1_id: int,
    body2_id: int,
    *,
    body2_world_position: np.ndarray | None = None,
) -> None:
    """Set a weld reference, optionally targeting a translated body-2 origin."""

    import mujoco

    inverse = np.empty(4, dtype=float)
    relative_quat = np.empty(4, dtype=float)
    relative_pos = np.empty(3, dtype=float)
    mujoco.mju_negQuat(inverse, np.asarray(sim.data.xquat[body1_id], dtype=float))
    mujoco.mju_mulQuat(
        relative_quat,
        inverse,
        np.asarray(sim.data.xquat[body2_id], dtype=float),
    )
    body2_position = (
        np.asarray(sim.data.xpos[body2_id], dtype=float)
        if body2_world_position is None
        else np.asarray(body2_world_position, dtype=float)
    )
    if body2_position.shape != (3,) or not np.isfinite(body2_position).all():
        raise ValueError("body2_world_position must contain three finite values")
    mujoco.mju_rotVecQuat(
        relative_pos,
        body2_position - np.asarray(sim.data.xpos[body1_id], dtype=float),
        inverse,
    )
    sim.model.eq_data[equality_index, 3:6] = relative_pos
    sim.model.eq_data[equality_index, 6:10] = relative_quat


def set_weld_active(sim: Any, equality_index: int, active: bool) -> None:
    sim.data.eq_active[equality_index] = 1 if active else 0
    sim.forward()


def nearest_top_surface_point(
    env: Any,
    obj_id: str,
    xy: Any,
    *,
    radius: float = 0.030,
    spacing: float = 0.003,
    top_band: float = 0.010,
    max_step: float = 0.001,
) -> np.ndarray:
    """Nearest XY to ``xy`` where a suction cup can seat on the part's top.

    Candidates lie on a 3 mm grid within ``radius`` (inside the 34 mm suction
    pick radius, so the pick still resolves to the same part), have their
    surface within ``top_band`` of the part's highest point, and are locally
    flat: no 4-neighbour surface differs by more than ``max_step``, so a few
    millimetres of cup misalignment cannot open a gap on a curved part.
    """

    center = np.asarray(xy, dtype=float)
    steps = int(radius / spacing)
    tops: dict[tuple[int, int], float] = {}
    for i in range(-steps - 1, steps + 2):
        for j in range(-steps - 1, steps + 2):
            point = center + np.asarray([i * spacing, j * spacing], dtype=float)
            try:
                tops[(i, j)] = env._collision_top_z(obj_id, point)
            except PhysicalActionIncompletableError:
                continue
    candidates = [
        (float(np.hypot(i, j)) * spacing, i, j, top)
        for (i, j), top in tops.items()
        if np.hypot(i, j) * spacing <= radius + 1e-12
    ]
    if not candidates:
        raise PhysicalActionIncompletableError(
            f"suction found no surface on {obj_id!r} within {radius:.3f} m of {center.tolist()}"
        )
    highest = max(candidate[3] for candidate in candidates)
    top_band_hits = [candidate for candidate in candidates if candidate[3] >= highest - top_band]

    def flat(candidate: tuple[float, int, int, float]) -> bool:
        _, i, j, top = candidate
        neighbours = [tops.get((i + di, j + dj)) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        return all(value is not None and abs(value - top) <= max_step for value in neighbours)

    flat_hits = [candidate for candidate in top_band_hits if flat(candidate)]
    _, i, j, _ = min(flat_hits or top_band_hits)
    return center + np.asarray([i * spacing, j * spacing], dtype=float)


class RobotSuctionEnv(RobotTabletopEnv):
    """Panda/Sawyer execution with the exact Stage-1 suction state dialect."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_contract = "channel7_suction_hysteresis_v1"

    def __init__(
        self,
        *,
        seed: int = 0,
        robot: str = "Panda",
        camera_width: int | None = None,
        camera_height: int | None = None,
        control_freq: int = 20,
        rest_settle_steps: int = 48,
        drop_settle_steps: int = 24,
        carry_offset: float = DEFAULT_CARRY_OFFSET,
        drop_height: float = DEFAULT_DROP_HEIGHT,
        supersample: int = DEFAULT_SUPERSAMPLE,
        release_support_memory_ticks: int = 0,
        pick_surface_points: bool = False,
        base_offset_x: float = 0.0,
        obj_carry_clearance_m: float | None = None,
    ) -> None:
        if (
            not isinstance(rest_settle_steps, int)
            or isinstance(rest_settle_steps, bool)
            or rest_settle_steps <= 0
            or not isinstance(drop_settle_steps, int)
            or isinstance(drop_settle_steps, bool)
            or drop_settle_steps <= 0
        ):
            raise ValueError("settle step counts must be positive integers")
        if not math.isfinite(carry_offset) or carry_offset <= 0.0:
            raise ValueError("carry_offset must be finite and positive")
        if not math.isfinite(drop_height) or drop_height < 0.0:
            raise ValueError("drop_height must be finite and non-negative")
        super().__init__(
            seed=seed,
            robot=robot,
            camera_width=camera_width,
            camera_height=camera_height,
            control_freq=control_freq,
            motion_speed=0.16,
            max_command_step=0.030,
            max_ee_step=0.030,
            position_tolerance=0.004,
            translation_gain=1.0,
            robot_model_hook=append_suction_anchor,
            supersample=supersample,
        )
        self.rest_settle_steps = rest_settle_steps
        self.drop_settle_steps = drop_settle_steps
        self.carry_offset = float(carry_offset)
        self.drop_height = float(drop_height)
        # Demo recorder option (WP3c-D11): a loaded release counts support
        # contact seen within this many ticks. A long part laid across a receptacle
        # rim touches it on alternate ticks and never had two consecutive
        # contact ticks to settle on. 0 keeps the strict rule.
        self.release_support_memory_ticks = int(release_support_memory_ticks)
        # Demo recorder option (WP3c-D14): the cup takes hold at the nearest
        # point on the part's top surface instead of its body origin, which on
        # a curved or hollow part (banana, mug) has no surface under it.
        self.pick_surface_points = bool(pick_surface_points)
        self._pick_surface_offsets: dict[str, np.ndarray] = {}
        # Demo recorder option (WP3c-D15): move the arm's base this far along
        # x (negative = away from the table). The stock Sawyer folds into its
        # own base reaching the object column 0.24 m in front of it.
        self.base_offset_x = float(base_offset_x)
        self._large_scene_motion_overrides: dict[str, float] = {}
        self._suction_alignment_velocity_damping = 0.0
        # Demo recorder option (WP3c-D17): a held object's bottom clears every
        # resting part's top by this much during carries. The default plane
        # is the hover height of the grip site, under which a part hanging
        # below the cup can sweep through a placed mug. None keeps it.
        self.obj_carry_clearance_m = (
            None if obj_carry_clearance_m is None else float(obj_carry_clearance_m)
        )
        if self.base_offset_x:
            self._robot_model_hook = self._shifted_base_model_hook
        self.pick_place_z = TABLE_TOP_Z + self.carry_offset + self.drop_height
        self._objects: list[dict[str, Any]] = []
        self._receptacles: list[dict[str, Any]] = []
        self._occupancy: dict[str, str | None] = {}
        self._held_obj: str | None = None
        self._pick_place_events: list[dict[str, Any]] = []
        self._suction_radius = 0.034
        self._obj_body_ids: dict[str, int] = {}
        self._obj_joint_qpos: dict[str, tuple[int, int]] = {}
        self._obj_joint_dof: dict[str, tuple[int, int]] = {}
        self._obj_weld_ids: dict[str, int] = {}
        self._suction_anchor_body_id = -1
        self._suction_robot_geom_ids: set[int] = set()
        self._initial_settled_obj_qpos: dict[str, list[float]] = {}
        self._has_blocks = False
        self._semantic_blocks: SpecTabletopEnv | None = None
        self._topple_events: list[dict[str, Any]] = []
        self._osc_suction_command_active = False
        self._osc_suction_height_tolerance = OSC_SUCTION_HEIGHT_TOLERANCE
        self._pending_osc_block_releases: list[dict[str, Any]] = []
        self._suction_hold_rotation: np.ndarray | None = None
        self._block_build_large = False
        self.tool_profile = LEGACY_SUCTION_TOOL
        self._suction_tool_model_diagnostics: dict[str, Any] | None = None

    def _append_block_large_tool(self, robot_model: Any) -> None:
        self._suction_tool_model_diagnostics = append_block_large_suction_anchor(robot_model)
        if self.base_offset_x:
            assert self.scene is not None
            table_width = 2.0 * float(self.scene.table["size"][0])
            base = np.asarray(robot_model.base_xpos_offset["table"](table_width), dtype=float)
            robot_model.set_base_xpos(base + np.asarray([self.base_offset_x, 0.0, 0.0]))

    def _select_suction_tool(self, scene: Scene) -> None:
        large = scene.table.get("block_build_large") is True
        options = {}
        alignment_velocity_damping = 0.0
        if large:
            if scene.table.get("suction_tool_profile") != BLOCK_BUILD_LARGE_SUCTION_TOOL_V1:
                raise ValueError("large Block scenes require block_build_large_suction_v1")
            if self.robot not in ("Panda", "Sawyer"):
                raise ValueError("large Block suction supports Panda and Sawyer schemas")
            for field, name in (
                ("block_suction_base_offset_x_m", "base_offset_x"),
                ("block_suction_motion_speed_m_s", "motion_speed"),
                ("block_suction_translation_gain", "translation_gain"),
            ):
                if field not in scene.table:
                    continue
                value = scene.table[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{field} must be a finite number")
                value = float(value)
                if not math.isfinite(value) or (name == "motion_speed" and value <= 0):
                    raise ValueError(f"{field} must be finite and motion speed positive")
                if name == "translation_gain" and not 0 < value <= 1:
                    raise ValueError(f"{field} must be in (0, 1]")
                options[name] = value
            field = "block_suction_alignment_velocity_damping"
            value = scene.table.get(field, 0.0)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or not 0 <= float(value) <= 1):
                raise ValueError(f"{field} must be a finite number in [0, 1]")
            alignment_velocity_damping = float(value)
        # Scene overrides and in-episode adjustments are temporary. Validate
        # first, then restore the settings that preceded the previous scene.
        for name, previous in self._large_scene_motion_overrides.items():
            setattr(self, name, previous)
        self._large_scene_motion_overrides = (
            {name: getattr(self, name)
             for name in ("base_offset_x", "motion_speed", "translation_gain")}
            if large else {}
        )
        for name, value in options.items():
            setattr(self, name, value)
        self._suction_alignment_velocity_damping = alignment_velocity_damping
        self._block_build_large = large
        self.tool_profile = LEGACY_SUCTION_TOOL
        self._suction_tool_model_diagnostics = None
        self._robot_model_hook = (self._shifted_base_model_hook if self.base_offset_x
                                  else append_suction_anchor)
        if getattr(self, "_block_build_large", False):
            if scene.table.get("suction_tool_profile") != BLOCK_BUILD_LARGE_SUCTION_TOOL_V1:
                raise ValueError("large Block scenes require block_build_large_suction_v1")
            if self.robot not in ("Panda", "Sawyer"):
                raise ValueError("large Block suction supports Panda and Sawyer schemas")
            self.tool_profile = BLOCK_BUILD_LARGE_SUCTION_TOOL_V1
            self._robot_model_hook = self._append_block_large_tool

    def reset(self, scene: Scene) -> dict[str, Any]:
        if not isinstance(scene, Scene):
            raise TypeError("scene must be a Scene")
        if str(scene.table.get("mode", "touch")) != "suction":
            raise ValueError("RobotSuctionEnv requires scene.table.mode='suction'")

        self._select_suction_tool(scene)

        semantic = SpecTabletopEnv(mode="suction")
        initial = semantic.reset(scene)
        self._objects = copy.deepcopy(initial["objects"])
        self._receptacles = copy.deepcopy(initial["receptacles"])
        self._occupancy = copy.deepcopy(initial["occupancy"])
        self._held_obj = None
        self._pick_place_events = []
        self._topple_events = []
        self._osc_suction_command_active = False
        self._pending_osc_block_releases = []
        self._suction_hold_rotation = None
        self._pick_surface_offsets = {}
        self._has_blocks = any(obj["spec"]["kind"] == "Block" for obj in self._objects)
        self._semantic_blocks = semantic if self._has_blocks else None
        self._suction_radius = float(scene.table.get("suction_radius", 0.034))

        super().reset(scene)
        target = self._eef_pos()
        for _ in range(self.rest_settle_steps):
            self._servo_once(target, record_samples=False)
        self._sync_physics_state()
        self._initial_settled_obj_qpos = self._obj_qpos_snapshot()

        marker = np.asarray(
            scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
        )
        self._commanded_tool_xy = marker.copy()
        self._tool_xy = self._eef_pos()[:2]
        self._sim_time = 0.0
        self._qpos_track = [self._qpos()]
        self._trajectory = Trajectory(
            times=[0.0],
            tool_xy=[self._tool_xy.tolist()],
            tool_extra={
                "held_obj": [None],
                "ee_z": [float(self._eef_pos()[2])],
                "qpos": [self._qpos()],
                "token_qpos": [self._obj_qpos_snapshot()],
            },
        )
        return self.state()

    def _reset_simulator(self) -> None:
        super()._reset_simulator()
        self._setup_suction_references()
        if getattr(self, "_block_build_large", False):
            self._validate_block_large_tool_contacts()

    def _validate_block_large_tool_contacts(self) -> None:
        info = self._suction_tool_model_diagnostics
        if info is None or self._backend is None:
            raise RuntimeError("furniture suction model hook did not provide its schema receipt")
        model = self._backend.sim.model
        ids = {int(model.geom_name2id(name)) for name in info["disabled_geom_names"]}
        if any(i < 0 for i in ids):
            raise RuntimeError("furniture suction finger geom ID was not preserved")
        if any(model.geom_contype[i] != 0 or model.geom_conaffinity[i] != 0
               or model.geom_rgba[i, 3] != 0 or model.geom_matid[i] >= 0 for i in ids):
            raise RuntimeError("furniture suction finger visual/contact masks were not disabled")
        cup_ids = {int(model.geom_name2id(name)) for name in SUCTION_CUP_GEOM_NAMES}
        if any(i < 0 or model.geom_contype[i] != 0 or model.geom_conaffinity[i] != 0 for i in cup_ids):
            raise RuntimeError("furniture suction rod/cup must remain contactless")
        blocked = ids | cup_ids
        if any(int(a) in blocked or int(b) in blocked for a, b in zip(model.pair_geom1, model.pair_geom2)):
            raise RuntimeError("explicit contact pair re-enabled a furniture suction finger geom")
        info["compiled_finger_masks_validated"] = True

    def _setup_suction_references(self) -> None:
        self._require_backend()
        assert self._backend is not None
        assert self._backend.vif_arena is not None
        sim = self._backend.sim
        arena = self._backend.vif_arena
        self._obj_body_ids = {
            obj_id: int(sim.model.body_name2id(name))
            for obj_id, name in arena._vif_obj_body_names.items()
        }
        self._obj_joint_qpos = {}
        self._obj_joint_dof = {}
        for obj_id, joint_name in arena._vif_obj_joint_names.items():
            joint_id = int(sim.model.joint_name2id(joint_name))
            qpos_start = int(sim.model.jnt_qposadr[joint_id])
            dof_start = int(sim.model.jnt_dofadr[joint_id])
            self._obj_joint_qpos[obj_id] = (qpos_start, qpos_start + 7)
            self._obj_joint_dof[obj_id] = (dof_start, dof_start + 6)
        self._obj_weld_ids = {
            obj_id: equality_id(sim, weld_name)
            for obj_id, weld_name in arena._vif_obj_weld_names.items()
        }
        self._suction_anchor_body_id = int(
            sim.model.body_name2id(arena._vif_suction_anchor_body)
        )
        robot_root = self._suction_anchor_body_id
        while int(sim.model.body_parentid[robot_root]) > 0:
            robot_root = int(sim.model.body_parentid[robot_root])

        def belongs_to_robot(body_id: int) -> bool:
            current = int(body_id)
            while current > 0 and current != robot_root:
                current = int(sim.model.body_parentid[current])
            return current == robot_root

        self._suction_robot_geom_ids = {
            int(geom_id)
            for geom_id in range(int(sim.model.ngeom))
            if belongs_to_robot(int(sim.model.geom_bodyid[geom_id]))
        }
        if set(self._obj_body_ids) != {str(obj["id"]) for obj in self._objects}:
            raise RuntimeError("suction arena object references do not match the scene")
        if any(bool(sim.data.eq_active[index]) for index in self._obj_weld_ids.values()):
            raise RuntimeError("object suction welds must start inactive")

    def _carry_travel_z(self) -> float:
        # An unloaded object / desk scene uses its reset-time hover plane.  Once
        # loaded, account for the realized anchor-to-root lever: a tilted mug
        # can hang much farther below the grip site than its nominal height and
        # otherwise sweep through already placed objects.  Nominal resting
        # tops avoid the old ratchet where an airborne released desk asset was
        # repeatedly treated as an ever-taller structure.
        if not self._has_blocks:
            if self._held_obj is None:
                return float(self.hover_z)
            anchor_body_offset = float(
                self._suction_anchor_position()[2]
                - self._obj_body_position(self._held_obj)[2]
            )
            if (
                self.obj_carry_clearance_m is None
                and anchor_body_offset <= 2.0 * OSC_SUCTION_TIP_OFFSET
            ):
                return float(self.hover_z)
            resting_top = max(
                (
                    TABLE_TOP_Z + _part_height(obj["spec"])
                    for obj in self._objects
                    if obj["id"] != self._held_obj
                ),
                default=TABLE_TOP_Z,
            )
            clearance = (
                0.060 if self.obj_carry_clearance_m is None else self.obj_carry_clearance_m
            )
            return max(
                float(self.hover_z),
                resting_top + anchor_body_offset + clearance,
            )
        # The carried bottom must clear the tallest structure; d9 measured only 4 mm.
        self._sync_physics_state()
        assert self._backend is not None
        resting_top = max(
            (
                float(
                    self._backend.sim.data.xpos[
                        self._obj_body_ids[str(obj["id"])]
                    ][2]
                )
                + _part_height(obj["spec"])
                for obj in self._objects
                if obj["id"] != self._held_obj
            ),
            default=TABLE_TOP_Z,
        )
        attachment_offset = (
            self.carry_offset
            if self._held_obj is None
            else self._suction_attachment_offset(self._held_obj)
        )
        return max(self.hover_z, resting_top + attachment_offset + 0.025)

    def _set_scripted_aux_action(self, action: np.ndarray) -> None:
        """Encode the dialect suction state in the recorded seventh channel."""

        if action.size > 6:
            action[6:] = 1.0 if self._held_obj is not None else -1.0

    def _servo_once(
        self,
        target: np.ndarray,
        *,
        record_samples: bool,
        tool_roll_radians: float = 0.0,
    ) -> None:
        """Hold the attachment orientation during scripted loaded motion."""

        if (
            self._held_obj is None
            or self._suction_hold_rotation is None
            or float(tool_roll_radians) != 0.0
        ):
            super()._servo_once(
                target,
                record_samples=record_samples,
                tool_roll_radians=tool_roll_radians,
            )
            return

        from robosuite.utils.control_utils import orientation_error

        self._require_backend()
        assert self._backend is not None
        delta = np.asarray(target, dtype=float) - self._eef_pos()
        norm = float(np.linalg.norm(delta))
        if norm > self.max_command_step:
            delta *= self.max_command_step / norm
        action = np.zeros(self._backend.action_dim, dtype=np.float32)
        action[:3] = np.clip(
            self.translation_gain * delta / self._translation_output_max,
            -1.0,
            1.0,
        )
        rotation_error = np.asarray(
            orientation_error(
                self._suction_hold_rotation,
                self._eef_matrix(),
            ),
            dtype=float,
        )
        action[3:6] = np.clip(
            rotation_error / self._orientation_output_max,
            -1.0,
            1.0,
        )
        self._set_scripted_aux_action(action)
        self._apply_osc_action(action, record_samples=record_samples)

    def _before_public_osc_step(self, command: np.ndarray) -> None:
        """Apply channel-7 suction edges at the control-tick boundary."""

        active, transition = suction_command_transition(
            self._osc_suction_command_active,
            float(command[6]),
        )
        self._osc_suction_command_active = active
        if transition == "engage":
            self._osc_pick_at_physical_pose()
        elif transition == "release":
            self._osc_place_at_physical_pose()

    def _after_osc_step(self) -> None:
        """Finalize raw block release diagnostics after physical settling."""

        if not self._pending_osc_block_releases:
            return
        ready: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        for item in self._pending_osc_block_releases:
            updated = dict(item)
            updated["remaining_steps"] = int(updated["remaining_steps"]) - 1
            if updated["remaining_steps"] <= 0:
                ready.append(updated)
            else:
                pending.append(updated)
        self._pending_osc_block_releases = pending
        for item in ready:
            obj_id = str(item["obj_id"])
            deviation = self._block_settle_deviation(
                obj_id,
                np.asarray(item["expected_position"], dtype=float),
            )
            diagnostics = {
                "physical_position_error": float(deviation["position_error"]),
                "physical_upright_error_rad": float(
                    deviation["upright_error_rad"]
                ),
            }
            observed_unstable = False
            if item.get("observed_reference"):
                block = next(value for value in self.state()["block_states"] if value["id"] == obj_id)
                observed_unstable = not bool(block["stable"])
                diagnostics.update(
                    observed_release_pending_settle=False,
                    observed_support_stable=bool(block["stable"]),
                    support_set=copy.deepcopy(block["support_set"]),
                    support_polygon=copy.deepcopy(block["support_polygon"]),
                    support_margin=float(block["support_margin"]),
                    stable=bool(block["stable"]),
                )
            for events in (self._pick_place_events, self._trajectory.events):
                for event in events:
                    if (
                        event.get("kind") == "place"
                        and event.get("obj_id") == obj_id
                        and event.get("index") == item["event_index"]
                    ):
                        event.update(copy.deepcopy(diagnostics))
            if bool(deviation["toppled"]) or observed_unstable:
                if observed_unstable:
                    deviation = {**deviation, "observed_support_stable": False}
                self._record_topple_event(
                    obj_id,
                    trigger="physics_settle",
                    trigger_event_index=int(item["event_index"]),
                    deviation=deviation,
                )

    def finalize_osc_events(self) -> None:
        """Boundedly settle deferred raw block releases before evaluation."""

        if not self._pending_osc_block_releases:
            return
        target = self._eef_pos().copy()
        maximum_steps = max(
            int(item["remaining_steps"])
            for item in self._pending_osc_block_releases
        )
        for _ in range(maximum_steps):
            if not self._pending_osc_block_releases:
                break
            self._servo_once(target, record_samples=False)
        if self._pending_osc_block_releases:
            raise PhysicalActionIncompletableError(
                "raw block releases did not settle within their bound"
            )

    def _osc_pick_candidate(self) -> str | None:
        """Return a object whose realized top face is under the suction point."""

        self._sync_physics_state()
        if self._held_obj is not None:
            return None
        assert self._backend is not None
        suction_anchor = self._suction_anchor_position()
        suction_tip = self._suction_tip_position()
        candidates: list[tuple[float, float, int, str]] = []
        for index, obj in enumerate(self._objects):
            obj_id = str(obj["id"])
            body_position = np.asarray(
                self._backend.sim.data.xpos[self._obj_body_ids[obj_id]],
                dtype=float,
            )
            xy_distance = float(
                np.linalg.norm(suction_anchor[:2] - body_position[:2])
            )
            try:
                height_error = abs(
                    float(suction_tip[2])
                    - self._collision_top_z(obj_id, suction_anchor[:2])
                )
            except PhysicalActionIncompletableError:
                continue
            if (
                xy_distance <= self._suction_radius
                and height_error
                <= min(
                    self._osc_suction_height_tolerance,
                    SUCTION_PICK_POSITION_TOLERANCE,
                )
            ):
                candidates.append((xy_distance, height_error, index, obj_id))
        if not candidates:
            return None
        return min(candidates, key=lambda value: (value[0], value[1], value[2]))[3]

    def _suction_anchor_position(self) -> np.ndarray:
        """Return the suction mount origin in world coordinates."""

        assert self._backend is not None
        return np.asarray(
            self._backend.sim.data.xpos[self._suction_anchor_body_id],
            dtype=float,
        ).copy()

    def _suction_tip_position(self) -> np.ndarray:
        """Return the rigid cup-tip center in world coordinates."""

        assert self._backend is not None
        sim = self._backend.sim
        anchor_position = self._suction_anchor_position()
        anchor_rotation = np.asarray(
            sim.data.xmat[self._suction_anchor_body_id], dtype=float
        ).reshape(3, 3)
        return anchor_position + anchor_rotation @ np.asarray(
            [0.0, 0.0, OSC_SUCTION_TIP_OFFSET], dtype=float
        )

    def _collision_top_z(self, obj_id: str, xy: np.ndarray) -> float:
        """Return the highest object-collider surface under one world XY point."""

        import mujoco

        assert self._backend is not None
        sim = self._backend.sim
        point = np.asarray(xy, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("collision-top xy must contain two finite values")
        geom_ids = [
            int(geom_id)
            for geom_id, part_id in self._backend.vif_part_geom_ids.items()
            if str(part_id) == obj_id
        ]
        if not geom_ids:
            raise RuntimeError(f"object {obj_id!r} exposes no collision geometry")
        origin_z = max(
            float(sim.data.geom_xpos[geom_id][2])
            + float(sim.model.geom_rbound[geom_id])
            for geom_id in geom_ids
        ) + 0.001
        origin = np.asarray([point[0], point[1], origin_z], dtype=float)
        down = np.asarray([0.0, 0.0, -1.0], dtype=float)
        raw_model = getattr(sim.model, "_model", sim.model)
        raw_data = getattr(sim.data, "_data", sim.data)
        hits: list[float] = []
        for geom_id in geom_ids:
            geom_type = int(sim.model.geom_type[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
                distance = float(
                    mujoco.mj_rayMesh(
                        raw_model,
                        raw_data,
                        geom_id,
                        origin,
                        down,
                    )
                )
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_HFIELD):
                distance = float(
                    mujoco.mj_rayHfield(
                        raw_model,
                        raw_data,
                        geom_id,
                        origin,
                        down,
                    )
                )
            else:
                distance = float(
                    mujoco.mju_rayGeom(
                        np.asarray(sim.data.geom_xpos[geom_id], dtype=float),
                        np.asarray(sim.data.geom_xmat[geom_id], dtype=float),
                        np.asarray(sim.model.geom_size[geom_id], dtype=float),
                        origin,
                        down,
                        geom_type,
                    )
                )
            if distance >= 0.0:
                hits.append(origin_z - distance)
        if not hits:
            raise PhysicalActionIncompletableError(
                "suction point has no collision surface below it: "
                f"obj_id={obj_id!r}, xy={point.tolist()}"
            )
        return max(hits)

    def suction_contact_gap(self, obj_id: str | None = None) -> float:
        """Return signed cup-tip clearance above the held collision surface."""

        selected = self._held_obj if obj_id is None else str(obj_id)
        if selected is None:
            raise ValueError("suction contact gap requires a object id or held object")
        anchor = self._suction_anchor_position()
        tip = self._suction_tip_position()
        return float(tip[2] - self._collision_top_z(selected, anchor[:2]))

    def _set_suction_weld(self, obj_id: str, active: bool) -> None:
        assert self._backend is not None
        if active:
            anchor = self._suction_anchor_position()
            tip = self._suction_tip_position()
            gap = float(tip[2] - self._collision_top_z(obj_id, anchor[:2]))
            if abs(gap) > SUCTION_PICK_POSITION_TOLERANCE + 1e-12:
                raise PhysicalActionIncompletableError(
                    "suction weld contact correction exceeds its physical bound: "
                    f"obj_id={obj_id!r}, gap={gap:.6f}"
                )
            desired_body_position = self._obj_body_position(obj_id)
            # Holding the anchor fixed, this world-Z body translation moves
            # the ray-derived surface by exactly `gap`, placing it at the tip.
            desired_body_position[2] += gap
            configure_weld_relpose(
                self._backend.sim,
                self._obj_weld_ids[obj_id],
                self._suction_anchor_body_id,
                self._obj_body_ids[obj_id],
                body2_world_position=desired_body_position,
            )
        set_weld_active(
            self._backend.sim,
            self._obj_weld_ids[obj_id],
            active,
        )

    def _obj_body_position(self, obj_id: str) -> np.ndarray:
        assert self._backend is not None
        return np.asarray(
            self._backend.sim.data.xpos[self._obj_body_ids[obj_id]],
            dtype=float,
        ).copy()

    def _zero_obj_transition_velocity(self, obj_id: str) -> None:
        """Remove residual relative motion at one suction state transition."""

        assert self._backend is not None
        dof_start, dof_end = self._obj_joint_dof[obj_id]
        sim = self._backend.sim
        sim.data.qvel[dof_start:dof_end] = 0.0
        # A just-disabled equality must not inherit its previous acceleration
        # warm start. This changes no pose and does not keep the body fixed;
        # gravity and contacts act normally on the next integration step. Do
        # not call forward here: it would immediately repopulate the warmstart.
        sim.data.qacc_warmstart[dof_start:dof_end] = 0.0

    def _obj_has_support_contact(self, obj_id: str) -> bool:
        """Return whether a object has a physical non-tool contact."""

        import mujoco

        assert self._backend is not None
        sim = self._backend.sim
        obj_geoms = {
            int(geom_id)
            for geom_id, part_id in self._backend.vif_part_geom_ids.items()
            if str(part_id) == obj_id
        }
        for index in range(int(sim.data.ncon)):
            contact = sim.data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            if first in obj_geoms:
                other = second
            elif second in obj_geoms:
                other = first
            else:
                continue
            if other in obj_geoms or other in self._suction_robot_geom_ids:
                continue
            force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(
                sim.model._model,
                sim.data._data,
                index,
                force,
            )
            if float(force[0]) >= 0.01 or float(contact.dist) <= -1e-6:
                return True
        return False

    def _settle_unloaded_pick_approach(
        self,
        obj_id: str,
        *,
        align_xy: bool,
    ) -> None:
        """Servo the rigid cup tip to the realized collision surface."""

        stable_ticks = 0
        error = np.full(3, math.inf, dtype=float)
        for step in range(SUCTION_TRANSITION_MAX_EXTRA_STEPS + 1):
            anchor = self._suction_anchor_position()
            tip = self._suction_tip_position()
            contact_xy = self.suction_pick_point(obj_id) if align_xy else anchor[:2]
            error = np.asarray(
                [
                    contact_xy[0] - anchor[0] if align_xy else 0.0,
                    contact_xy[1] - anchor[1] if align_xy else 0.0,
                    self._collision_top_z(obj_id, contact_xy) - tip[2],
                ],
                dtype=float,
            )
            if float(np.linalg.norm(error)) <= SUCTION_PICK_POSITION_TOLERANCE:
                stable_ticks += 1
                if stable_ticks >= SUCTION_TRANSITION_STABLE_TICKS:
                    return
            else:
                stable_ticks = 0
            if step == SUCTION_TRANSITION_MAX_EXTRA_STEPS:
                break
            # The cup is rigidly mounted to the EEF, so the measured world
            # correction is also the next EEF translation target.
            target = self._eef_pos() + error
            self._servo_once(target, record_samples=True)
        raise PhysicalActionIncompletableError(
            "suction pick approach did not settle within its physical bound: "
            f"obj_id={obj_id!r}, error={float(np.linalg.norm(error)):.6f}"
        )

    def _shifted_base_model_hook(self, robot_model: Any) -> None:
        append_suction_anchor(robot_model)
        assert self.scene is not None
        table_width = 2.0 * float(self.scene.table["size"][0])
        base = np.asarray(robot_model.base_xpos_offset["table"](table_width), dtype=float)
        robot_model.set_base_xpos(base + np.asarray([self.base_offset_x, 0.0, 0.0]))

    def _obj_yaw(self, obj_id: str) -> float:
        assert self._backend is not None
        rotation = np.asarray(
            self._backend.sim.data.xmat[self._obj_body_ids[obj_id]], dtype=float
        ).reshape(3, 3)
        return float(math.atan2(rotation[1, 0], rotation[0, 0]))

    def suction_pick_point(self, obj_id: str) -> np.ndarray:
        """World XY where the cup takes hold of a object (WP3c-D14)."""

        body_xy = self._obj_body_position(obj_id)[:2]
        if not self.pick_surface_points:
            return body_xy.copy()
        yaw = self._obj_yaw(obj_id)
        c, s = math.cos(yaw), math.sin(yaw)
        local = self._pick_surface_offsets.get(obj_id)
        if local is None:
            world = nearest_top_surface_point(self, obj_id, body_xy)
            offset = world - body_xy
            local = np.asarray(
                [c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]],
                dtype=float,
            )
            self._pick_surface_offsets[obj_id] = local
        return body_xy + np.asarray(
            [c * local[0] - s * local[1], s * local[0] + c * local[1]], dtype=float
        )

    def _suction_attachment_offset(self, obj_id: str) -> float:
        obj = next(value for value in self._objects if value["id"] == obj_id)
        baseline = self.carry_offset + self.drop_height
        # The stock grip site sits above the physical suction point.  Keep the
        # coarse approach clear; the final surface-feedback loop resolves
        # collision geometry rather than encoding visual compression here.
        return max(
            baseline,
            _part_height(obj["spec"]) + OSC_SUCTION_TIP_OFFSET,
        )

    def _table_release_body_z(
        self,
        obj_id: str,
        target_receptacle: dict[str, Any] | None = None,
    ) -> float:
        """Return a near-contact root z using the body's settled convention."""

        obj = next(value for value in self._objects if value["id"] == obj_id)
        support_z = TABLE_TOP_Z
        if obj["spec"].get("asset_ref"):
            initial = self._initial_settled_obj_qpos.get(obj_id)
            if initial is None or len(initial) != 7:
                raise RuntimeError(
                    f"realistic object {obj_id!r} has no settled free-joint pose"
                )
            # Asset free-joint roots need not be at the collision-hull bottom;
            # the reset-settled z is the reproducible table-contact reference.
            support_z = float(initial[2])
        if target_receptacle is not None and self.scene is not None:
            style = self.scene.table.get("receptacle_geometry_style")
            if style is not None:
                support_z += float(target_receptacle.get("z", 0.0)) + receptacle_release_height(style)
        return support_z + min(
            self.drop_height, SUCTION_RELEASE_APPROACH_HEIGHT
        )

    def _move_loaded_body_to_release(
        self,
        obj_id: str,
        desired_body_position: np.ndarray,
        *,
        control_steps: int | None,
    ) -> None:
        """Move a welded body to a near-contact pose before releasing it."""

        self._last_suction_release_diagnostics = None
        desired = np.asarray(desired_body_position, dtype=float)
        if desired.shape != (3,) or not np.isfinite(desired).all():
            raise ValueError("release body target must contain three finite values")
        obj = next(value for value in self._objects if value["id"] == obj_id)
        tolerance = (
            SUCTION_REALISTIC_RELEASE_TOLERANCE
            if obj["spec"].get("asset_ref")
            else SUCTION_TRANSITION_POSITION_TOLERANCE
        )
        # Anti-windup follows the actual actuator-command displacement bound,
        # independently of the much smaller body-arrival scoring tolerance.
        # _servo_once still clips the combined error+lead command to this same
        # configured bound; no actuator, displacement or arrival limit changes.
        lead_limit = float(self.max_command_step)
        alignment_diagnostics = None
        # Explicit experimental Block profiles may finish loaded XY motion
        # before descending, using the existing primitive bounds throughout.
        primitive_alignment = (
            getattr(self, "_block_build_large", False)
            and obj["spec"].get("kind") == "Block"
            and obj["spec"].get("suction_release_xy_alignment") is True
        )
        alignment_guard = (
            SUCTION_TRANSITION_CONTACT_XY_GUARD
            if obj["spec"].get("asset_ref")
            else SUCTION_PRIMITIVE_CONTACT_XY_GUARD
        )
        precise_alignment = (
            control_steps is None
            and primitive_alignment
            and not obj["spec"].get("asset_ref")
            and obj["spec"].get("suction_release_precise_xy_alignment") is True
        )
        if precise_alignment:
            # Start the existing alignment routine at its own arrival bound.
            # The separate support-contact guard below remains unchanged.
            alignment_guard = SUCTION_TRANSITION_POSITION_TOLERANCE
        alignment_antiwindup = (
            control_steps is None and primitive_alignment
            and not obj["spec"].get("asset_ref")
            and obj["spec"].get("suction_alignment_antiwindup") is True
        )
        if (obj["spec"].get("asset_ref") or primitive_alignment) and float(
            np.linalg.norm(desired[:2] - self._obj_body_position(obj_id)[:2])
        ) > alignment_guard:
            # Finish exceptional loaded-goto lag at the carry height. A
            # diagonal correction can touch the support early, after which
            # friction pins a long asset short of its release XY.
            hold_z = float(self._obj_body_position(obj_id)[2])
            stable_ticks = 0
            stationary_residual_ticks = 0
            reference_lead = np.zeros(3, dtype=float)
            previous_position = None
            alignment_diagnostics = {
                "stage": "xy_alignment", "obj_id": obj_id,
                "body_target_xyz": [float(desired[0]), float(desired[1]), hold_z],
                "reference_lead_limit_m": float(lead_limit),
                "reference_lead_xyz": reference_lead.tolist(),
                "max_reference_lead_norm_m": 0.0, "compensation_triggers": 0,
                "completion_ticks": 0, "status": "running",
            }
            self._last_suction_release_diagnostics = alignment_diagnostics
            velocity_damping = (
                getattr(self, "_suction_alignment_velocity_damping", 0.0)
                if primitive_alignment and not obj["spec"].get("asset_ref") else 0.0
            )
            if velocity_damping:
                alignment_diagnostics["velocity_damping"] = {
                    "gain": float(velocity_damping), "active_ticks": 0,
                    "max_correction_norm_m": 0.0,
                }
            if alignment_antiwindup:
                alignment_diagnostics["antiwindup"] = {
                    "mode": "remove_opposed_lead_beyond_arrival_band",
                    "unwind_ticks": 0, "removed_absolute_xyz": [0.0, 0.0, 0.0],
                }
            xy_error = np.full(2, math.inf, dtype=float)
            for step in range(SUCTION_TRANSITION_MAX_EXTRA_STEPS + 1):
                alignment_diagnostics["completion_ticks"] = step
                body_position = self._obj_body_position(obj_id)
                xy_error = desired[:2] - body_position[:2]
                z_error = hold_z - float(body_position[2])
                position_change = (
                    math.inf if previous_position is None
                    else float(np.linalg.norm(body_position - previous_position))
                )
                has_support_contact = self._obj_has_support_contact(obj_id)
                if has_support_contact:
                    stationary_residual_ticks = 0
                    reference_lead = np.zeros(3, dtype=float)
                    alignment_diagnostics["reference_lead_xyz"] = reference_lead.tolist()
                aligned = (
                    float(np.linalg.norm(xy_error))
                    <= tolerance
                    and abs(z_error) <= tolerance
                )
                if aligned:
                    stable_ticks += 1
                    if stable_ticks >= SUCTION_TRANSITION_STABLE_TICKS:
                        alignment_diagnostics["status"] = "settled"
                        break
                else:
                    stable_ticks = 0
                if step == SUCTION_TRANSITION_MAX_EXTRA_STEPS:
                    alignment_diagnostics["status"] = "incompletable"
                    raise PhysicalActionIncompletableError(
                        "loaded suction release XY alignment did not settle "
                        "within its physical bound: "
                        f"obj_id={obj_id!r}, "
                        f"error_xy={float(np.linalg.norm(xy_error)):.6f}"
                    )
                error = np.asarray([xy_error[0], xy_error[1], z_error], dtype=float)
                unwound = False
                if alignment_antiwindup and not has_support_contact:
                    previous_lead = reference_lead.copy()
                    reference_lead, unwound = _unwind_opposed_suction_lead(
                        reference_lead, error, tolerance=tolerance,
                    )
                    if unwound:
                        diagnostic = alignment_diagnostics["antiwindup"]
                        diagnostic["unwind_ticks"] += 1
                        diagnostic["removed_absolute_xyz"] = (
                            np.asarray(diagnostic["removed_absolute_xyz"])
                            + np.abs(previous_lead-reference_lead)
                        ).tolist()
                if unwound:
                    # A reversal is not a new equilibrium sample. Do not undo
                    # this withdrawal with a full-error update in the same tick.
                    stationary_residual_ticks, triggered = 0, False
                else:
                    reference_lead, stationary_residual_ticks, triggered = _next_suction_release_lead(
                        reference_lead, error, stationary_residual_ticks,
                        position_change=position_change, needs_correction=not aligned,
                        has_support_contact=has_support_contact, limit=lead_limit,
                    )
                alignment_diagnostics["compensation_triggers"] += int(triggered)
                alignment_diagnostics["reference_lead_xyz"] = reference_lead.tolist()
                alignment_diagnostics["max_reference_lead_norm_m"] = max(
                    alignment_diagnostics["max_reference_lead_norm_m"],
                    float(np.linalg.norm(reference_lead)),
                )
                target = self._eef_pos() + error + reference_lead
                if velocity_damping and previous_position is not None and not has_support_contact:
                    correction = velocity_damping * (body_position - previous_position)
                    target -= correction
                    diagnostic = alignment_diagnostics["velocity_damping"]
                    diagnostic["active_ticks"] += 1
                    diagnostic["max_correction_norm_m"] = max(
                        diagnostic["max_correction_norm_m"], float(np.linalg.norm(correction)),
                    )
                previous_position = body_position
                self._servo_once(target, record_samples=True)

        # Alignment and descent have different body targets. Start a new
        # compensator at the stage boundary; never add a carry-height lead
        # again to the final-release target. Keep prior stage telemetry only.
        reference_lead = np.zeros(3, dtype=float)
        release_diagnostics = {
            "stage": "release", "obj_id": obj_id,
            "body_target_xyz": desired.tolist(),
            "reference_lead_limit_m": float(lead_limit),
            "reference_lead_xyz": reference_lead.tolist(),
            "max_reference_lead_norm_m": 0.0, "compensation_triggers": 0,
            "completion_ticks": 0, "status": "running",
            "xy_alignment": alignment_diagnostics,
        }
        self._last_suction_release_diagnostics = release_diagnostics
        initial_error = desired - self._obj_body_position(obj_id)
        initial_target = self._eef_pos() + initial_error
        travel_steps = control_steps
        if travel_steps is not None and travel_steps > 1:
            # The completion loop intentionally consumes one stable hold tick.
            # Reserve it inside timed-demo descent budgets so ordinary
            # in-tolerance transitions do not lengthen the authored action.
            travel_steps -= 1
        measured_descent = (
            getattr(self, "_block_build_large", False)
            and travel_steps is None
            and obj["spec"].get("kind") == "Block"
            and not obj["spec"].get("asset_ref")
            and obj["spec"].get("suction_release_measured_descent") is True
        )
        if measured_descent:
            # Same minimum-jerk body displacement and duration as the original
            # segment, but observe the changing welded body-to-EEF transform
            # each tick. All commands still pass through _servo_once limits.
            selected_speed = self.motion_speed
            if not math.isfinite(selected_speed) or selected_speed <= 0.0:
                raise ValueError("motion_speed must be finite and positive")
            body_start = self._obj_body_position(obj_id).copy()
            displacement = desired - body_start
            descent_steps = max(1, int(math.ceil(
                float(np.linalg.norm(initial_target - self._eef_pos())) / (selected_speed * self.dt)
            )))
            release_diagnostics["descent_mode"] = "measured_body_minimum_jerk"
            release_diagnostics["descent_steps"] = descent_steps
            for index in range(1, descent_steps + 1):
                reference_body = body_start + _min_jerk(index / descent_steps) * displacement
                body_position = self._obj_body_position(obj_id)
                target = self._eef_pos() + reference_body - body_position
                self._servo_once(target, record_samples=True)
        elif travel_steps is None:
            self._move_segment(
                initial_target,
                record_samples=True,
                settle_steps=0,
            )
        else:
            # Timed demos reserve a physical transition budget. Recompute the
            # EEF reference from the measured body transform on every tick:
            # tilt/compliance under load changes the body-to-EEF offset during
            # descent, so the entry reference can become several mm stale.
            for _ in range(travel_steps):
                target = self._eef_pos() + desired - self._obj_body_position(obj_id)
                self._servo_once(target, record_samples=True)

        support_xy_guard = (
            SUCTION_TRANSITION_CONTACT_XY_GUARD
            if obj["spec"].get("asset_ref")
            else SUCTION_PRIMITIVE_CONTACT_XY_GUARD
        )
        stable_ticks = 0
        stationary_residual_ticks = 0
        error = np.full(3, math.inf, dtype=float)
        previous_position: np.ndarray | None = None
        last_support_step = -math.inf
        for step in range(SUCTION_TRANSITION_MAX_EXTRA_STEPS + 1):
            release_diagnostics["completion_ticks"] = step
            body_position = self._obj_body_position(obj_id)
            error = desired - body_position
            error_norm = float(np.linalg.norm(error))
            position_change = (
                math.inf
                if previous_position is None
                else float(np.linalg.norm(body_position - previous_position))
            )
            # A collider can reach stable support at a different root z because
            # asset roots, hull bottoms, and tilted stable orientations are not
            # identical. That is already a safe near-contact release; do not
            # keep driving it through the support merely to reduce a coordinate
            # residual. Require bounded xy and consecutive stationary ticks.
            has_support_contact = self._obj_has_support_contact(obj_id)
            if has_support_contact:
                last_support_step = step
            support_limited = (
                float(np.linalg.norm(error[:2])) <= support_xy_guard
                # getattr: synthetic plants in tests/test_suction_release_control.py
                # reuse this loop without the WP3c attribute (default 0, as in __init__)
                and step - last_support_step <= getattr(self, "release_support_memory_ticks", 0)
            )
            if has_support_contact:
                # Even contact outside the XY admission guard must not cause
                # the free-payload compensator to integrate against support.
                stationary_residual_ticks = 0
                reference_lead = np.zeros(3, dtype=float)
                release_diagnostics["reference_lead_xyz"] = reference_lead.tolist()
            contact_settled = (
                support_limited
                and position_change <= SUCTION_TRANSITION_STABILITY_TOLERANCE
            )
            if error_norm <= tolerance or contact_settled:
                stable_ticks += 1
                if stable_ticks >= SUCTION_TRANSITION_STABLE_TICKS:
                    release_diagnostics["status"] = "settled"
                    return
            else:
                stable_ticks = 0
            if step == SUCTION_TRANSITION_MAX_EXTRA_STEPS:
                break
            previous_position = body_position
            # Once the payload reaches real support, hold the anchor still and
            # let contact settle. Continuing to chase an unreachable root/receptacle
            # coordinate would scrape the body across that support.
            if support_limited:
                stationary_residual_ticks = 0
                reference_lead = np.zeros(3, dtype=float)
                target = self._eef_pos()
            else:
                # Repeating eef + body_error can retain a loaded impedance
                # equilibrium outside tolerance. Learn a bounded reference
                # lead only once the free body has stopped making progress;
                # use the existing stationary threshold and consecutive count.
                reference_lead, stationary_residual_ticks, triggered = _next_suction_release_lead(
                    reference_lead, error, stationary_residual_ticks,
                    position_change=position_change, needs_correction=error_norm > tolerance,
                    has_support_contact=has_support_contact, limit=lead_limit,
                )
                release_diagnostics["compensation_triggers"] += int(triggered)
                target = self._eef_pos() + error + reference_lead
            release_diagnostics["reference_lead_xyz"] = reference_lead.tolist()
            release_diagnostics["max_reference_lead_norm_m"] = max(
                release_diagnostics["max_reference_lead_norm_m"],
                float(np.linalg.norm(reference_lead)),
            )
            self._servo_once(target, record_samples=True)
        release_diagnostics["status"] = "incompletable"
        raise PhysicalActionIncompletableError(
            "loaded suction release did not settle within its physical bound: "
            f"obj_id={obj_id!r}, error={float(np.linalg.norm(error)):.6f}, "
            f"error_xyz={[round(float(value), 6) for value in error]}"
        )

    def _semantic_pick_at(
        self,
        obj_id: str,
        xy: np.ndarray,
        observed_support_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if self._semantic_blocks is None:
            return None
        if observed_support_context is None:
            self._semantic_blocks.step({"goto": [float(xy[0]), float(xy[1])]})
            _state, _done, semantic_info = self._semantic_blocks.step({"pick": True})
        else:
            _state, _done, semantic_info = self._semantic_blocks._robot_observed_pick(
                obj_id, support_context=observed_support_context)
        semantic_event = semantic_info["picked"]
        if semantic_event.get("obj_id") != obj_id:
            raise RuntimeError(
                "physical and semantic suction picks selected different blocks: "
                f"{obj_id!r} != {semantic_event.get('obj_id')!r}"
            )
        return {
            key: copy.deepcopy(value)
            for key, value in semantic_event.items()
            if key
            not in {
                "kind",
                "obj_id",
                "receptacle_id",
                "success",
                "xy",
                "index",
            }
        }

    def _engage_obj(
        self,
        obj_id: str,
        *,
        event_xy: np.ndarray,
        align_physical_to_tool: bool,
        observed_support_context: dict[str, Any] | None = None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        # A mixed raw-release / dialect-pick path also reaches this boundary.
        # Complete its old observed release while the object is still unheld;
        # never erase an unstable-release finding merely because it is re-picked.
        if (getattr(self, "_block_build_large", False)
                and self._pending_osc_block_releases):
            self.finalize_osc_events()
        previous_receptacle = next(
            (
                receptacle_id
                for receptacle_id, occupant in self._occupancy.items()
                if occupant == obj_id
            ),
            None,
        )
        if previous_receptacle is not None:
            self._occupancy[previous_receptacle] = None
        if align_physical_to_tool:
            self._settle_unloaded_pick_approach(obj_id, align_xy=True)
        self._zero_obj_transition_velocity(obj_id)
        self._set_suction_weld(obj_id, True)
        self._zero_obj_transition_velocity(obj_id)
        anchor_body_offset = float(
            self._suction_anchor_position()[2]
            - self._obj_body_position(obj_id)[2]
        )
        self._suction_hold_rotation = (
            self._eef_matrix().copy()
            if (anchor_body_offset > 2.0 * OSC_SUCTION_TIP_OFFSET
                or (getattr(self, "_block_build_large", False)
                    and self.scene.table.get("block_suction_hold_orientation") is True))
            else None
        )
        self._held_obj = obj_id
        self._replace_last_diagnostics()
        extra = (self._semantic_pick_at(obj_id, event_xy)
                 if observed_support_context is None else self._semantic_pick_at(
                     obj_id, event_xy, observed_support_context=observed_support_context))
        if extra is not None:
            obj = next(value for value in self._objects if value["id"] == obj_id)
            if obj["spec"]["kind"] == "Block":
                obj["toppled"] = False
        return previous_receptacle, extra

    def _release_obj(self, obj_id: str) -> None:
        self._zero_obj_transition_velocity(obj_id)
        self._set_suction_weld(obj_id, False)
        self._zero_obj_transition_velocity(obj_id)
        self._held_obj = None
        self._suction_hold_rotation = None
        self._replace_last_diagnostics()

    def _osc_pick_at_physical_pose(self) -> dict[str, Any]:
        # The dialect settles every release synchronously. Match that boundary
        # before a raw re-pick so an old pending check cannot later mark the
        # newly held/reworked block as toppled.
        self.finalize_osc_events()
        event_xy = self._eef_pos()[:2].copy()
        obj_id = self._osc_pick_candidate()
        previous_receptacle: str | None = None
        extra: dict[str, Any] | None = None
        if obj_id is not None:
            context = (self._native_block_observation().support_context()
                       if getattr(self, "_block_build_large", False) else None)
            previous_receptacle, extra = self._engage_obj(
                obj_id,
                event_xy=event_xy,
                align_physical_to_tool=False,
                **({"observed_support_context": context} if context is not None else {}),
            )
        return self._record_pick_place_event(
            "pick",
            obj_id,
            previous_receptacle,
            obj_id is not None,
            extra,
            xy=event_xy,
        )

    def _osc_place_at_physical_pose(self) -> dict[str, Any]:
        self._sync_physics_state()
        event_xy = self._eef_pos()[:2].copy()
        obj_id = self._held_obj
        if obj_id is None:
            return self._record_pick_place_event(
                "place", None, None, False, xy=event_xy
            )
        obj = next(value for value in self._objects if value["id"] == obj_id)
        if obj["spec"]["kind"] == "Block":
            return self._osc_place_block(obj_id, event_xy)

        target_receptacle = nearest_open_receptacle(
            self._receptacles,
            self._occupancy,
            event_xy,
        )
        self._release_obj(obj_id)
        self._sync_physics_state()
        receptacle_id: str | None = None
        if target_receptacle is not None:
            actual = next(value for value in self._objects if value["id"] == obj_id)
            distance = float(
                np.linalg.norm(
                    np.asarray(actual["xy"], dtype=float)
                    - np.asarray(target_receptacle["xy"], dtype=float)
                )
            )
            if distance <= float(target_receptacle["radius"]):
                receptacle_id = str(target_receptacle["id"])
                self._occupancy[receptacle_id] = obj_id
        return self._record_pick_place_event(
            "place",
            obj_id,
            receptacle_id,
            receptacle_id is not None,
            xy=event_xy,
        )

    def _osc_place_block(
        self,
        obj_id: str,
        event_xy: np.ndarray,
    ) -> dict[str, Any]:
        if self._semantic_blocks is None:
            raise RuntimeError("block placement requires the semantic block mirror")
        observed_release = getattr(self, "_block_build_large", False)
        if observed_release:
            observation = self._native_block_observation()
            release = observation.release_context(obj_id)
            support_context = observation.support_context()
            support_context[obj_id] = {
                "valid": True, "xy": observation.com_xy[obj_id].tolist(),
                "supports": release["supports"],
            }
            _state, _done, semantic_info = self._semantic_blocks._robot_observed_release(
                obj_id, release, support_context=support_context)
        else:
            self._semantic_blocks.step(
                {"goto": [float(event_xy[0]), float(event_xy[1])]}
            )
            _state, _done, semantic_info = self._semantic_blocks.step({"place": True})
        semantic_event = semantic_info["placed"]
        if semantic_event.get("obj_id") != obj_id:
            raise RuntimeError(
                "physical and semantic suction releases selected different blocks: "
                f"{obj_id!r} != {semantic_event.get('obj_id')!r}"
            )
        extra = {
            key: copy.deepcopy(value)
            for key, value in semantic_event.items()
            if key
            not in {
                "kind",
                "obj_id",
                "receptacle_id",
                "success",
                "xy",
                "index",
            }
        }
        if observed_release:
            extra["observed_release_scope"] = release["scope"]
            extra["observed_allowed_parents"] = list(release["allowed_parent_ids"])
        self._release_obj(obj_id)
        self._sync_physics_state()
        self._occupancy = copy.deepcopy(self._semantic_blocks.state()["occupancy"])
        event = self._record_pick_place_event(
            "place",
            obj_id,
            semantic_event.get("receptacle_id"),
            bool(semantic_event.get("success")),
            extra,
            xy=event_xy,
        )
        release_pose = semantic_event.get("release_pose")
        if isinstance(release_pose, dict):
            self._pending_osc_block_releases.append(
                {
                    "obj_id": obj_id,
                    "event_index": int(event["index"]),
                    "remaining_steps": self.drop_settle_steps,
                    **({"observed_reference": True} if observed_release else {}),
                    "expected_position": [
                        float(release_pose["xy"][0]),
                        float(release_pose["xy"][1]),
                        TABLE_TOP_Z + float(release_pose["z"]),
                    ],
                }
            )
        return event

    def _goto_travel_z(self) -> float:
        """Share the loaded carry plane between public and timed-demo gotos."""

        return (
            self._carry_travel_z()
            if self._held_obj is not None
            else float(self.hover_z)
        )

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if isinstance(action, dict) and set(action) == {"osc"}:
            return super().step(action)
        self._require_reset()
        clean = validate_pick_place_action(action, tool_name="suction")
        info: dict[str, Any] = {}
        if "goto" in clean:
            point = clean["goto"]
            target = np.asarray(point, dtype=float)
            # A loaded goto is the carry traverse itself, so it must ride
            # the carry plane: the d9 shore crossed the finished bridge at
            # hover_z with 2 mm of interference and dragged the beam off
            # its columns over ~3 s.
            self._move_segment(
                np.asarray([target[0], target[1], self._goto_travel_z()]),
                record_samples=True,
            )
            self._commanded_tool_xy = target.copy()
            if self._semantic_blocks is not None:
                self._semantic_blocks.step(clean)
        elif "pick" in clean:
            info["picked"] = copy.deepcopy(self._pick())
        else:
            info["placed"] = copy.deepcopy(self._place(clean["place"]))
        self._tool_xy = self._eef_pos()[:2]
        self._trajectory.actions.append(clean)
        return self.state(), False, info

    def _pick(
        self, *, control_steps: tuple[int, int] | None = None
    ) -> dict[str, Any]:
        self._sync_physics_state()
        previous_receptacle: str | None = None
        obj_id = nearest_pick_obj(
            self._objects,
            self._commanded_tool_xy,
            held_obj=self._held_obj,
            radius=self._suction_radius,
        )

        down_steps, retract_steps = control_steps or (None, None)
        target = np.asarray(
            [
                self._commanded_tool_xy[0],
                self._commanded_tool_xy[1],
                (
                    self._obj_body_position(obj_id)[2]
                    + self._suction_attachment_offset(obj_id)
                    if obj_id is not None and self._backend is not None
                    else self.pick_place_z
                ),
            ],
            dtype=float,
        )
        travel_steps = down_steps
        if travel_steps is not None and travel_steps > 1:
            # Reserve the helper's required stable hold inside timed demos.
            travel_steps -= 1
        if travel_steps is None:
            self._move_segment(
                target,
                record_samples=True,
                settle_steps=0,
            )
        else:
            for _ in range(travel_steps):
                self._servo_once(target, record_samples=True)
        extra: dict[str, Any] | None = None
        if obj_id is not None:
            previous_receptacle, extra = self._engage_obj(
                obj_id,
                event_xy=self._commanded_tool_xy,
                align_physical_to_tool=True,
            )

        retract_z = (
            self._carry_travel_z()
            if self._held_obj is not None
            else self.hover_z
        )
        retract = np.asarray(
            [
                self._commanded_tool_xy[0],
                self._commanded_tool_xy[1],
                retract_z,
            ],
            dtype=float,
        )
        if self._held_obj is None:
            self._move_segment(
                retract,
                record_samples=True,
                settle_steps=0,
                control_steps=retract_steps,
            )
        else:
            self._move_loaded_retract(
                retract,
                control_steps=retract_steps,
            )
        self._sync_physics_state()
        return self._record_pick_place_event(
            "pick", obj_id, previous_receptacle, obj_id is not None, extra
        )

    def _move_loaded_retract(
        self,
        target: np.ndarray,
        *,
        control_steps: int | None,
    ) -> dict[str, Any]:
        """Finish a loaded pick on its carry plane before horizontal travel.

        Timed demos allocate a fixed pick interval, and
        ``_move_segment(control_steps=...)`` deliberately stops when that tick
        budget is consumed even if the realized OSC pose still lags its final
        reference. A welded payload must not inherit that truncation: use the
        original budget first, then add bounded position-conditioned ticks.
        """

        if self._held_obj is None:
            raise RuntimeError("loaded retract requires a held object")
        point = np.asarray(target, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("loaded retract target must contain three finite values")

        if control_steps is None:
            self._move_segment(
                point,
                record_samples=True,
                settle_steps=0,
            )
        else:
            for _ in range(control_steps):
                self._servo_once(point, record_samples=True)
        budget_end_z = float(self._eef_pos()[2])
        extra_steps = 0
        while (
            float(point[2] - self._eef_pos()[2])
            > LOADED_RETRACT_Z_TOLERANCE
            and extra_steps < LOADED_RETRACT_MAX_EXTRA_STEPS
        ):
            self._servo_once(point, record_samples=True)
            extra_steps += 1

        final_z = float(self._eef_pos()[2])
        final_shortfall = max(0.0, float(point[2] - final_z))
        diagnostic = {
            "commanded_z": float(point[2]),
            "budget_end_z": budget_end_z,
            "final_z": final_z,
            "budget_shortfall_m": max(0.0, float(point[2] - budget_end_z)),
            "final_shortfall_m": final_shortfall,
            "extra_control_steps": extra_steps,
        }
        if final_shortfall > LOADED_RETRACT_GUARD_SHORTFALL:
            raise PhysicalActionIncompletableError(
                "loaded pick retract ended more than 5 mm below its carry plane: "
                f"target_z={point[2]:.6f}, actual_z={final_z:.6f}, "
                f"shortfall={final_shortfall:.6f}"
            )
        if final_shortfall > LOADED_RETRACT_Z_TOLERANCE:
            raise PhysicalActionIncompletableError(
                "loaded pick retract did not reach its carry plane within "
                f"{LOADED_RETRACT_MAX_EXTRA_STEPS} completion ticks: "
                f"target_z={point[2]:.6f}, actual_z={final_z:.6f}"
            )
        return diagnostic

    def _place(
        self,
        place_value: Any = True,
        *,
        control_steps: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        obj_id = self._held_obj
        if obj_id is not None:
            obj = next(value for value in self._objects if value["id"] == obj_id)
            if obj["spec"]["kind"] == "Block":
                return self._place_block(obj_id, place_value, control_steps=control_steps)
            if place_value is not True:
                raise ValueError("Block placement object requires a held Block")
        elif place_value is not True:
            raise ValueError("Block placement object requires a held Block")
        target_receptacle: dict[str, Any] | None = None
        if obj_id is not None:
            target_receptacle = nearest_open_receptacle(
                self._receptacles,
                self._occupancy,
                self._commanded_tool_xy,
            )

        down_steps, retract_steps = control_steps or (None, None)
        intended_receptacle_id: str | None = None
        if obj_id is not None:
            release_xy = (
                np.asarray(target_receptacle["xy"], dtype=float)
                if target_receptacle is not None
                else self._commanded_tool_xy
            )
            if target_receptacle is not None:
                intended_receptacle_id = str(target_receptacle["id"])
            self._move_loaded_body_to_release(
                obj_id,
                np.asarray(
                    [
                        release_xy[0],
                        release_xy[1],
                        self._table_release_body_z(obj_id, target_receptacle),
                    ],
                    dtype=float,
                ),
                control_steps=down_steps,
            )
            self._release_obj(obj_id)
        else:
            target = np.asarray(
                [
                    self._commanded_tool_xy[0],
                    self._commanded_tool_xy[1],
                    self.pick_place_z,
                ],
                dtype=float,
            )
            self._move_segment(
                target,
                record_samples=True,
                settle_steps=0,
                control_steps=down_steps,
            )
        retract = np.asarray(
            [
                self._commanded_tool_xy[0],
                self._commanded_tool_xy[1],
                self.hover_z,
            ],
            dtype=float,
        )
        self._move_segment(
            retract,
            record_samples=True,
            settle_steps=0,
            control_steps=retract_steps,
        )
        if control_steps is None:
            for _ in range(self.drop_settle_steps):
                self._servo_once(retract, record_samples=True)
        if (
            obj_id is not None
            and target_receptacle is not None
            and self.scene is not None
            and bool(self.scene.table.get("snap_slot_release_after_settle", False))
        ):
            qpos_start, qpos_end = self._obj_joint_qpos[obj_id]
            assert self._backend is not None
            actual_pose = np.asarray(
                self._backend.sim.data.qpos[qpos_start:qpos_end], dtype=float
            )
            snap_target = _receptacle_release_snap_target(
                actual_pose,
                release_xy,
                drop_height=self.drop_height,
                support_height=(
                    float(target_receptacle.get("z", 0.0))
                    + receptacle_rest_height(self.scene.table["receptacle_geometry_style"])
                    if self.scene.table.get("receptacle_geometry_style") is not None
                    else 0.0
                ),
            )
            if snap_target is not None:
                # Desk relations score exact organizer centers. Correct only a
                # measured small settle nuisance; real slides/topples remain in
                # the physical state and cannot receive an exact oracle score.
                self._set_obj_pose(obj_id, snap_target, upright=True)
                self._replace_last_diagnostics()
        self._sync_physics_state()

        receptacle_id: str | None = None
        if obj_id is not None and intended_receptacle_id is not None:
            receptacle = next(
                value for value in self._receptacles if value["id"] == intended_receptacle_id
            )
            obj = next(value for value in self._objects if value["id"] == obj_id)
            distance = float(
                np.linalg.norm(
                    np.asarray(obj["xy"], dtype=float)
                    - np.asarray(receptacle["xy"], dtype=float)
                )
            )
            if distance <= float(receptacle["radius"]):
                receptacle_id = intended_receptacle_id
                self._occupancy[receptacle_id] = obj_id
        return self._record_pick_place_event(
            "place", obj_id, receptacle_id, receptacle_id is not None
        )

    def _place_block(
        self,
        obj_id: str,
        place_value: Any,
        *,
        control_steps: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        if self._semantic_blocks is None:
            raise RuntimeError("block placement requires the semantic block mirror")
        semantic_probe = copy.deepcopy(self._semantic_blocks)
        _semantic_state, _done, semantic_info = semantic_probe.step(
            {"place": place_value}
        )
        semantic_event = semantic_info["placed"]
        extra = {
            key: copy.deepcopy(value)
            for key, value in semantic_event.items()
            if key
            not in {
                "kind",
                "obj_id",
                "receptacle_id",
                "success",
                "xy",
                "index",
            }
        }
        release_pose = semantic_event.get("release_pose")
        if not isinstance(release_pose, dict):
            extra["failure_channel"] = "unreachable"
            extra["stack_height_cap"] = BLOCK_STACK_HEIGHT_CAP
            return self._record_pick_place_event(
                "place", obj_id, None, False, extra
            )
        release_xy = np.asarray(release_pose["xy"], dtype=float)
        release_z = float(release_pose["z"])
        extra["stack_height_cap"] = BLOCK_STACK_HEIGHT_CAP
        if release_z > BLOCK_STACK_HEIGHT_CAP:
            extra["failure_channel"] = "unreachable"
            extra["requested_release_z"] = release_z
            return self._record_pick_place_event(
                "place", obj_id, semantic_event.get("receptacle_id"), False, extra
            )
        self._semantic_blocks = semantic_probe

        down_steps, retract_steps = control_steps or (None, None)
        desired_body_z = (
            TABLE_TOP_Z
            + release_z
            + min(self.drop_height, SUCTION_RELEASE_APPROACH_HEIGHT)
        )
        release_anchor_z = (
            desired_body_z + self._suction_attachment_offset(obj_id)
        )
        approach_z = max(self.hover_z, release_anchor_z + 0.035)
        carry_z = max(self._carry_travel_z(), approach_z)
        carry = np.asarray([release_xy[0], release_xy[1], carry_z], dtype=float)
        self._move_segment(carry, record_samples=True, settle_steps=0)
        approach = np.asarray([release_xy[0], release_xy[1], approach_z], dtype=float)
        self._move_segment(approach, record_samples=True, settle_steps=0)
        self._move_loaded_body_to_release(
            obj_id,
            np.asarray(
                [
                    release_xy[0],
                    release_xy[1],
                    desired_body_z,
                ],
                dtype=float,
            ),
            control_steps=down_steps,
        )

        self._release_obj(obj_id)

        self._move_segment(
            approach,
            record_samples=True,
            settle_steps=0,
            control_steps=retract_steps,
        )
        if control_steps is None:
            for _ in range(self.drop_settle_steps):
                self._servo_once(approach, record_samples=True)
        self._sync_physics_state()
        self._occupancy = copy.deepcopy(self._semantic_blocks.state()["occupancy"])

        expected = np.asarray(
            [release_xy[0], release_xy[1], TABLE_TOP_Z + release_z], dtype=float
        )
        deviation = self._block_settle_deviation(obj_id, expected)
        extra["physical_position_error"] = float(deviation["position_error"])
        extra["physical_upright_error_rad"] = float(deviation["upright_error_rad"])
        event = self._record_pick_place_event(
            "place",
            obj_id,
            semantic_event.get("receptacle_id"),
            True,
            extra,
        )
        if bool(deviation["toppled"]):
            self._record_topple_event(
                obj_id,
                trigger="physics_settle",
                trigger_event_index=int(event["index"]),
                deviation=deviation,
            )
        return event

    def _block_settle_deviation(
        self,
        obj_id: str,
        expected_position: np.ndarray,
    ) -> dict[str, Any]:
        qpos_start, qpos_end = self._obj_joint_qpos[obj_id]
        assert self._backend is not None
        pose = np.asarray(
            self._backend.sim.data.qpos[qpos_start:qpos_end], dtype=float
        )
        actual_position = pose[:3]
        upright_error = _upright_error_from_wxyz(pose[3:7])
        position_error = float(np.linalg.norm(actual_position - expected_position))
        toppled = (
            position_error > BLOCK_SETTLED_POSITION_TOLERANCE
            or upright_error > BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD
        )
        return {
            "actual_position": [float(value) for value in actual_position],
            "expected_position": [float(value) for value in expected_position],
            "position_error": position_error,
            "upright_error_rad": upright_error,
            "toppled": toppled,
        }

    def _record_topple_event(
        self,
        obj_id: str,
        *,
        trigger: str,
        trigger_event_index: int | None,
        deviation: dict[str, Any],
    ) -> dict[str, Any]:
        obj = next(value for value in self._objects if value["id"] == obj_id)
        obj["toppled"] = True
        event = {
            "kind": "topple",
            "obj_id": obj_id,
            "block_id": obj_id,
            "trigger": trigger,
            "trigger_event_index": trigger_event_index,
            "position_error": float(deviation["position_error"]),
            "upright_error_rad": float(deviation["upright_error_rad"]),
            "actual_position": copy.deepcopy(deviation["actual_position"]),
            "expected_position": copy.deepcopy(deviation["expected_position"]),
            "index": len(self._trajectory.events),
        }
        if "observed_support_stable" in deviation:
            event["observed_support_stable"] = bool(deviation["observed_support_stable"])
        self._topple_events.append(copy.deepcopy(event))
        self._trajectory.events.append(copy.deepcopy(event))
        return event

    def _record_pick_place_event(
        self,
        kind: str,
        obj_id: str | None,
        receptacle_id: str | None,
        success: bool,
        extra: dict[str, Any] | None = None,
        *,
        xy: np.ndarray | list[float] | None = None,
    ) -> dict[str, Any]:
        event = pick_place_event(
            kind,
            obj_id,
            receptacle_id,
            success,
            xy=self._commanded_tool_xy if xy is None else xy,
            index=len(self._pick_place_events),
            extra=extra,
        )
        self._pick_place_events.append(copy.deepcopy(event))
        self._trajectory.events.append(copy.deepcopy(event))
        return event

    def _set_obj_pose(
        self,
        obj_id: str,
        position: list[float] | np.ndarray,
        *,
        upright: bool,
    ) -> None:
        assert self._backend is not None
        qpos_start, qpos_end = self._obj_joint_qpos[obj_id]
        dof_start, dof_end = self._obj_joint_dof[obj_id]
        pose = np.asarray(
            self._backend.sim.data.qpos[qpos_start:qpos_end], dtype=float
        ).copy()
        pose[:3] = np.asarray(position, dtype=float)
        if upright:
            pose[3:] = [1.0, 0.0, 0.0, 0.0]
        self._backend.sim.data.qpos[qpos_start:qpos_end] = pose
        self._backend.sim.data.qvel[dof_start:dof_end] = 0.0
        self._backend.sim.forward()

    def _replace_last_diagnostics(self) -> None:
        if not self._trajectory.times:
            return
        self._trajectory.tool_extra["held_obj"][-1] = self._held_obj
        self._trajectory.tool_extra["token_qpos"][-1] = self._obj_qpos_snapshot()
        self._trajectory.tool_extra["qpos"][-1] = self._qpos()

    def _append_control_trajectory_sample(self) -> None:
        position = self._eef_pos()
        self._tool_xy = position[:2].copy()
        self._sync_physics_state()
        self._trajectory.times.append(float(self._sim_time))
        self._trajectory.tool_xy.append(self._tool_xy.tolist())
        self._trajectory.tool_extra.setdefault("held_obj", []).append(
            self._held_obj
        )
        self._trajectory.tool_extra.setdefault("ee_z", []).append(
            float(position[2])
        )
        self._trajectory.tool_extra.setdefault("qpos", []).append(self._qpos())
        self._trajectory.tool_extra.setdefault("token_qpos", []).append(
            self._obj_qpos_snapshot()
        )

    def _demo_pick(self, down_steps: int, retract_steps: int) -> dict[str, Any]:
        return self._pick(control_steps=(down_steps, retract_steps))

    def _demo_place(self, down_steps: int, retract_steps: int) -> dict[str, Any]:
        return self._place(control_steps=(down_steps, retract_steps))

    def _sync_physics_state(self) -> None:
        if self._backend is None or not self._obj_body_ids:
            return
        for obj in self._objects:
            obj_id = str(obj["id"])
            position = np.asarray(
                self._backend.sim.data.xpos[self._obj_body_ids[obj_id]],
                dtype=float,
            )
            yaw = _yaw_from_wxyz(
                self._backend.sim.data.xquat[self._obj_body_ids[obj_id]]
            )
            obj["xy"] = [float(position[0]), float(position[1])]
            obj["pose"]["xy"] = copy.deepcopy(obj["xy"])
            obj["pose"]["yaw"] = float(yaw)
            if obj["spec"]["kind"] == "Block":
                upright_error = _upright_error_from_wxyz(
                    self._backend.sim.data.xquat[self._obj_body_ids[obj_id]]
                )
                obj["upright_error_rad"] = float(upright_error)
                obj["pose"]["z"] = float(position[2] - TABLE_TOP_Z)
            obj["held"] = obj_id == self._held_obj

    def _obj_qpos_snapshot(self) -> dict[str, list[float]]:
        self._require_backend()
        assert self._backend is not None
        return {
            obj_id: [
                float(value)
                for value in np.asarray(
                    self._backend.sim.data.qpos[start:end], dtype=float
                )
            ]
            for obj_id, (start, end) in self._obj_joint_qpos.items()
        }

    @property
    def obj_qpos(self) -> dict[str, list[float]]:
        return copy.deepcopy(self._obj_qpos_snapshot())

    @property
    def initial_settled_obj_qpos(self) -> dict[str, list[float]]:
        return copy.deepcopy(self._initial_settled_obj_qpos)

    def weld_active(self, obj_id: str) -> bool:
        self._require_backend()
        if obj_id not in self._obj_weld_ids:
            raise KeyError(obj_id)
        assert self._backend is not None
        return bool(
            self._backend.sim.data.eq_active[self._obj_weld_ids[obj_id]]
        )

    def _native_block_observation(self, semantic_state=None, actual_by_id=None):
        if not getattr(self, "_block_build_large", False):
            raise RuntimeError("native large Block observation requires the scene mode")
        from .observed_block_state import NativeBlockObservation
        if self._semantic_blocks is None:
            raise RuntimeError("observed Block geometry requires a semantic reference")
        if semantic_state is None:
            self._sync_physics_state()
            semantic_state = self._semantic_blocks.state()
        if actual_by_id is None:
            actual_by_id = {str(obj["id"]): obj for obj in self._objects}
        return NativeBlockObservation(
            self, semantic_state, actual_by_id, held_obj=self._held_obj,
            position_tolerance=BLOCK_SETTLED_POSITION_TOLERANCE,
            upright_tolerance=BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD,
            yaw_tolerance=BLOCK_SEMANTIC_YAW_TOLERANCE_RAD,
        )

    def state(self) -> dict[str, Any]:
        self._require_reset()
        self._sync_physics_state()
        state = pick_place_state(
            objects=self._objects,
            receptacles=self._receptacles,
            occupancy=self._occupancy,
            held_obj=self._held_obj,
            events=self._pick_place_events,
            tool_xy=self._tool_xy,
        )
        objects = state["objects"]
        terminal = state["terminal_state"]
        if getattr(self, "_block_build_large", False):
            tool_info = copy.deepcopy(self._suction_tool_model_diagnostics or {})
            state["suction_tool_profile"] = self.tool_profile
            state["suction_tool_diagnostics"] = tool_info
            terminal["suction_tool_profile"] = self.tool_profile
            terminal["suction_tool_diagnostics"] = copy.deepcopy(tool_info)
        if self._has_blocks and self._semantic_blocks is not None:
            semantic_state = self._semantic_blocks.state()
            actual_by_id = {str(obj["id"]): obj for obj in objects}
            block_states, support_graph = _physical_block_payload(
                semantic_state,
                actual_by_id,
                held_obj=self._held_obj,
            )
            if getattr(self, "_block_build_large", False):
                from .observed_block_state import apply_observed_supports
                observed = self._native_block_observation(semantic_state, actual_by_id)
                block_states, support_graph = apply_observed_supports(
                    block_states, observed.support_context())
            release_events = [
                copy.deepcopy(event)
                for event in self._pick_place_events
                if event.get("kind") == "place" and event.get("block_id") is not None
            ]
            state.update(
                {
                    "support_graph": support_graph,
                    "block_states": block_states,
                    "release_events": release_events,
                    "topple_events": copy.deepcopy(self._topple_events),
                    "stack_height_cap": BLOCK_STACK_HEIGHT_CAP,
                }
            )
            terminal.update(
                {
                    "support_graph": copy.deepcopy(state["support_graph"]),
                    "block_states": copy.deepcopy(block_states),
                    "topple_events": copy.deepcopy(self._topple_events),
                    "stack_height_cap": BLOCK_STACK_HEIGHT_CAP,
                }
            )
            state["physical_state"] = copy.deepcopy(terminal)
        return state


__all__ = [
    "BLOCK_STACK_HEIGHT_CAP",
    "BLOCK_SETTLED_POSITION_TOLERANCE",
    "BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD",
    "BLOCK_SEMANTIC_YAW_TOLERANCE_RAD",
    "DEFAULT_CARRY_OFFSET",
    "DEFAULT_DROP_HEIGHT",
    "LOADED_RETRACT_GUARD_SHORTFALL",
    "LOADED_RETRACT_MAX_EXTRA_STEPS",
    "LOADED_RETRACT_Z_TOLERANCE",
    "OSC_SUCTION_ENGAGE_THRESHOLD",
    "OSC_SUCTION_HEIGHT_TOLERANCE",
    "OSC_SUCTION_RELEASE_THRESHOLD",
    "OSC_SUCTION_TIP_OFFSET",
    "LEGACY_SUCTION_TOOL",
    "BLOCK_BUILD_LARGE_SUCTION_TOOL_V1",
    "RobotSuctionEnv",
    'RECEPTACLE_RELEASE_SNAP_POSITION_TOLERANCE',
    'RECEPTACLE_RELEASE_SNAP_UPRIGHT_TOLERANCE_RAD',
    "SUCTION_ANCHOR_BODY",
    "SUCTION_CUP_GEOM_NAMES",
    "append_suction_anchor",
    "append_block_large_suction_anchor",
    "configure_weld_relpose",
    "equality_id",
    "set_weld_active",
    "suction_command_transition",
    "suction_place_target_z",
]

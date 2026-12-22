"""Force-limited, friction-held parallel-jaw pick/place prototype."""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping

import numpy as np

from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.core.scene import Scene

from .asset_objects import asset_object_dimensions, grasp_gated_asset_refs
from .robot import (
    OSC_ACTION_DIM,
    TABLE_TOP_Z,
    RobotTabletopEnv,
    _part_height,
    _tool_axis_world_from_site_matrix,
)
from .robot_pick_place import (
    DEFAULT_GRASP_SPAN_MARGIN_M,
    DEFAULT_GRIPPER_FINGER_SPAN_M,
    DEFAULT_PICK_FINGER_WIDTH_M,
    DEFAULT_PICK_SWEEP_CLEARANCE_M,
    DEFAULT_PREGRASP_WIDTH_SLACK_M,
    GripperOscEventDetector,
    PoseRestTracker,
    antipodal_yaw_error,
    block_pregrasp_sweep_clearance,
    carry_eef_height,
    grasp_pose_for_object,
    measure_released_receptacle_assignment,
    nearest_open_receptacle,
    nearest_pick_obj,
    pick_place_event,
    pick_place_state,
    pregrasp_closure_geometry,
    pregrasp_width_acceptance,
    validate_pick_place_action,
)
from .rendering import DEFAULT_SUPERSAMPLE
from .receptacle_geometry import receptacle_release_height
from .robot_suction import (
    BLOCK_SEMANTIC_YAW_TOLERANCE_RAD,
    BLOCK_SETTLED_POSITION_TOLERANCE,
    BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD,
    BLOCK_STACK_HEIGHT_CAP,
    _physical_block_payload,
    _upright_error_from_wxyz,
    _wrapped_yaw_error,
    _yaw_from_wxyz,
)
from .tabletop import SpecTabletopEnv, Trajectory, block_dimensions


GRIPPER_OPEN = -1.0
GRIPPER_HOLD = 0.0
GRIPPER_CLOSE = 1.0
DEFAULT_GRASP_FORCE = 20.0
# Largest in-hand offset a demo object place corrects (WP3c-D13).
OBJECT_PLACE_MAX_XY_COMPENSATION_M = 0.06
DEFAULT_CLOSE_STEPS = 120
DEFAULT_OPEN_STEPS = 10
DEFAULT_REST_SETTLE_STEPS = 48
DEFAULT_DROP_SETTLE_STEPS = 24
DEFAULT_GRASP_INSERTION_MARGIN = 0.0005
DEFAULT_GRASP_ALIGNMENT_TOLERANCE = 0.00075
DEFAULT_GRASP_SETTLE_STEPS = 20
DEFAULT_APPROACH_CLEARANCE = 0.045
DEFAULT_CARRY_CLEARANCE = 0.025
DEFAULT_DROP_HEIGHT = 0.002
BLOCK_FINAL_DROP_HEIGHT = 0.0005
DEFAULT_LIFT_SPEED = 0.040
DEFAULT_LIFT_THRESHOLD = 0.015
DEFAULT_STALL_DEBOUNCE_STEPS = 3
DEFAULT_STALL_TOLERANCE = 2.0e-5
DEFAULT_SLIP_DEBOUNCE_STEPS = 4
DEFAULT_SLIP_DISTANCE = 0.012
DEFAULT_YAW_TOLERANCE = 0.06
DEFAULT_MAX_YAW_STEP = 0.12
DEFAULT_MAX_YAW_STEPS = 32
DEFAULT_YAW_SERVO_TICKS_PER_COMMAND = 8
DEFAULT_YAW_SERVO_SETTLE_STEPS = 8
BLOCK_PICK_MAX_YAW_STEPS = 128
BLOCK_PICK_MAX_OBLIQUE_YAW_STEPS = 192
OBJECT_PICK_MAX_YAW_STEPS = 128
BLOCK_PLACE_MAX_YAW_STEPS = 128
BLOCK_PICK_ATTEMPT_LIMIT = 5
BLOCK_PICK_MAX_OBLIQUE_YAW_ROUNDS = 3
BLOCK_PLACE_YAW_TOLERANCE_RAD = 0.03
# Block_build's narrowest admitted aperture retains 5 mm of total fit margin.
# At 0.02 rad, even its worst 40 x 130 mm target projects only 2.592 mm of
# extra width onto the closing axis, leaving 2.408 mm of that margin.
BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD = 0.02
BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD = 0.01
BLOCK_SHORE_PARKING_RELEASE_OFFSET_X_M = 0.0055
BLOCK_SHORE_PARKING_RELEASE_LIFT_PER_STEP_M = 0.0025
BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD = (
    BLOCK_PLACE_YAW_TOLERANCE_RAD / 3.0
)
BLOCK_BAD_GRASP_YAW_THRESHOLD_RAD = 0.30
MAX_BLOCK_GRASP_MIDPOINT_OFFSET_M = 0.019
BLOCK_GRASP_MIN_TANGENT_OVERLAP_M = 0.0055
BLOCK_GRASP_MAX_TANGENT_OFFSET_M = 0.0175
BLOCK_FINGER_BODY_CLEARANCE_M = 0.00025
BLOCK_GRASP_OFFSET_STEP_M = 0.001
BLOCK_FINGER_BODY_THICKNESS_M = 0.0165
BLOCK_FINGER_BODY_WIDTH_M = 0.027
BLOCK_PREGRASP_MARGIN_RESERVE_M = 0.0015
BLOCK_CAP_GRASP_HEIGHT_BIAS_M = 0.009
MAX_RELEASE_YAW_CORRECTION_ITERATIONS = 3
MAX_RELEASE_XY_CORRECTION_ITERATIONS = 3
BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M = 0.001
BLOCK_RELEASE_XY_MAX_INITIAL_ERROR_M = 0.025
BLOCK_RELEASE_XY_MAX_STEP_M = 0.012
MAX_RELEASE_Z_CORRECTION_ITERATIONS = 3
BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M = 0.0005
BLOCK_RELEASE_Z_MAX_INITIAL_ERROR_M = 0.010
BLOCK_RELEASE_Z_MAX_STEP_M = 0.004
MAX_RELEASE_POSITION_CORRECTION_ITERATIONS = 6
BLOCK_RELEASE_POSITION_SETTLE_STEPS = 6
BLOCK_RELEASE_MAX_GRASP_MIDPOINT_OFFSET_M = 0.019
MAX_GRASP_ALIGNMENT_CORRECTION_ITERATIONS = 26
GRASP_ALIGNMENT_INTEGRAL_GAIN = 1.0
MAX_GRASP_ALIGNMENT_TOTAL_OFFSET_M = 0.100
SUPPORTED_GRIPPER_ROBOTS = ("Panda", "Sawyer")


def tool_axis_tilt_rad(
    tool_axis_world: list[float] | tuple[float, float, float] | np.ndarray,
) -> float:
    """Return the unsigned angle between a tool axis and world vertical."""

    axis = np.asarray(tool_axis_world, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError("tool axis must contain three finite numbers")
    norm = float(np.linalg.norm(axis))
    if norm <= 1.0e-12:
        raise ValueError("tool axis must have positive length")
    vertical_component = abs(float(axis[2] / norm))
    return math.acos(float(np.clip(vertical_component, 0.0, 1.0)))


def tool_axis_descent_xy_shift(
    tool_axis_world: list[float] | tuple[float, float, float] | np.ndarray,
    vertical_depth_m: float,
) -> np.ndarray:
    """Project a downward world-Z depth along a measured tool axis."""

    axis = np.asarray(tool_axis_world, dtype=float)
    depth = float(vertical_depth_m)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError("tool axis must contain three finite numbers")
    if not math.isfinite(depth) or depth < 0.0:
        raise ValueError("vertical descent depth must be finite and non-negative")
    norm = float(np.linalg.norm(axis))
    if norm <= 1.0e-12:
        raise ValueError("tool axis must have positive length")
    unit = axis / norm
    if abs(float(unit[2])) <= 1.0e-6:
        raise ValueError("tool axis is too horizontal to project a vertical depth")
    return -depth * unit[:2] / float(unit[2])


def vertical_tool_orientation(
    current_orientation: np.ndarray,
    closing_axis_world: list[float] | tuple[float, float, float] | np.ndarray,
    desired_closing_yaw: float,
    *,
    preserve_direction: bool = False,
) -> np.ndarray:
    """Compose an upright tool pose while preserving the jaw-axis convention."""

    current = np.asarray(current_orientation, dtype=float)
    closing = np.asarray(closing_axis_world, dtype=float)
    desired_yaw = float(desired_closing_yaw)
    if current.shape != (3, 3) or not np.isfinite(current).all():
        raise ValueError("current orientation must be a finite 3x3 matrix")
    if closing.shape != (3,) or not np.isfinite(closing).all():
        raise ValueError("closing axis must contain three finite numbers")
    if not math.isfinite(desired_yaw):
        raise ValueError("desired closing yaw must be finite")
    if not np.allclose(current.T @ current, np.eye(3), atol=1.0e-6):
        raise ValueError("current orientation must be orthonormal")
    if float(np.linalg.det(current)) <= 0.0:
        raise ValueError("current orientation must be right-handed")

    closing_norm = float(np.linalg.norm(closing))
    if closing_norm <= 1.0e-12:
        raise ValueError("closing axis must have positive length")
    closing /= closing_norm
    local_tool = np.asarray([0.0, 0.0, 1.0], dtype=float)
    local_closing = current.T @ closing
    local_closing -= float(np.dot(local_closing, local_tool)) * local_tool
    local_closing_norm = float(np.linalg.norm(local_closing))
    if local_closing_norm <= 1.0e-9:
        raise ValueError("closing axis must not be parallel to the tool axis")
    local_closing /= local_closing_norm
    local_cross = np.cross(local_tool, local_closing)
    local_cross /= float(np.linalg.norm(local_cross))

    tool_axis = current @ local_tool
    target_tool = np.asarray(
        [0.0, 0.0, 1.0 if float(tool_axis[2]) >= 0.0 else -1.0],
        dtype=float,
    )
    current_yaw = math.atan2(float(closing[1]), float(closing[0]))
    target_yaw = current_yaw + (
        (desired_yaw - current_yaw + math.pi) % (2.0 * math.pi) - math.pi
        if preserve_direction
        else antipodal_yaw_error(current_yaw, desired_yaw)
    )
    target_closing = np.asarray(
        [math.cos(target_yaw), math.sin(target_yaw), 0.0],
        dtype=float,
    )
    target_cross = np.cross(target_tool, target_closing)
    target_cross /= float(np.linalg.norm(target_cross))

    local_basis = np.column_stack((local_closing, local_cross, local_tool))
    target_basis = np.column_stack(
        (target_closing, target_cross, target_tool)
    )
    result = target_basis @ local_basis.T
    if not np.allclose(result.T @ result, np.eye(3), atol=1.0e-6):
        raise RuntimeError("composed vertical tool orientation is not orthonormal")
    if float(np.linalg.det(result)) <= 0.0:
        raise RuntimeError("composed vertical tool orientation is not right-handed")
    return result


def orientation_target_action(
    current_orientation: np.ndarray,
    target_orientation: np.ndarray,
    orientation_output_max: np.ndarray,
    *,
    max_rotation_step_rad: float,
) -> np.ndarray:
    """Encode a full world-frame orientation target for delta OSC_POSE."""

    current = np.asarray(current_orientation, dtype=float)
    target = np.asarray(target_orientation, dtype=float)
    output_max = np.asarray(orientation_output_max, dtype=float)
    step = float(max_rotation_step_rad)
    if (
        current.shape != (3, 3)
        or target.shape != (3, 3)
        or output_max.shape != (3,)
        or not np.isfinite(current).all()
        or not np.isfinite(target).all()
        or not np.isfinite(output_max).all()
        or not math.isfinite(step)
    ):
        raise ValueError("orientation target/action inputs must be finite")
    if np.any(np.abs(output_max) <= 1.0e-12) or step <= 0.0:
        raise ValueError("orientation output scales and step must be positive")
    delta = target @ current.T
    angle = math.acos(
        float(np.clip((float(np.trace(delta)) - 1.0) / 2.0, -1.0, 1.0))
    )
    if angle <= 1.0e-9:
        rotation_vector = np.zeros(3, dtype=float)
    elif math.pi - angle <= 1.0e-6:
        eigenvalues, eigenvectors = np.linalg.eig(delta)
        axis = np.real(
            eigenvectors[:, int(np.argmin(np.abs(eigenvalues - 1.0)))]
        )
        axis /= float(np.linalg.norm(axis))
        rotation_vector = axis * angle
    else:
        axis = np.asarray(
            [
                delta[2, 1] - delta[1, 2],
                delta[0, 2] - delta[2, 0],
                delta[1, 0] - delta[0, 1],
            ],
            dtype=float,
        ) / (2.0 * math.sin(angle))
        rotation_vector = axis * angle
    magnitude = float(np.linalg.norm(rotation_vector))
    if magnitude > step:
        rotation_vector *= step / magnitude
    return np.clip(
        rotation_vector / np.abs(output_max),
        -1.0,
        1.0,
    ).astype(
        np.float32
    )


def post_descent_grasp_admission(
    grasp_alignment: dict[str, Any],
    tool_orientation: dict[str, Any],
    *,
    measured_axis_fallback: bool,
) -> dict[str, Any]:
    """Gate closure on measured contact-depth alignment and tool orientation."""

    alignment_converged = bool(grasp_alignment.get("converged", False))
    yaw_converged = bool(tool_orientation.get("yaw_converged", False))
    tilt_converged = bool(tool_orientation.get("tilt_converged", False))
    residual_tilt_compensated = bool(
        measured_axis_fallback and alignment_converged
    )
    closure_allowed = bool(
        alignment_converged
        and yaw_converged
        and (tilt_converged or residual_tilt_compensated)
    )
    failure_channel: str | None = None
    if not alignment_converged:
        failure_channel = "grasp_alignment"
    elif not yaw_converged:
        failure_channel = "pick_yaw_alignment"
    elif not tilt_converged and not residual_tilt_compensated:
        failure_channel = "tool_axis_alignment"
    return {
        "closure_allowed": closure_allowed,
        "alignment_converged": alignment_converged,
        "yaw_converged": yaw_converged,
        "tilt_converged": tilt_converged,
        "measured_axis_fallback": bool(measured_axis_fallback),
        "residual_tilt_compensated_at_contact_depth": (
            residual_tilt_compensated
        ),
        "failure_channel": failure_channel,
    }


def pick_closure_admission(
    grasp_alignment: dict[str, Any],
    *,
    block_pick: bool,
    tool_orientation: dict[str, Any] | None = None,
    measured_axis_fallback: bool = False,
) -> dict[str, Any]:
    """Apply the Block closure interlock without gating asset grasp points."""

    if block_pick:
        if tool_orientation is None:
            raise ValueError("Block closure admission requires tool orientation")
        return post_descent_grasp_admission(
            grasp_alignment,
            tool_orientation,
            measured_axis_fallback=measured_axis_fallback,
        )
    return {
        "closure_allowed": True,
        "alignment_converged": bool(
            grasp_alignment.get("converged", False)
        ),
        "measurement_only": True,
        "failure_channel": None,
    }


def grasp_planning_finger_span(
    spec: dict[str, Any],
    measured_finger_span_m: float,
) -> float:
    """Select the aperture model used by each family that uses a gripper.

    Block plans and ungated objects use the loaded jaw aperture. Realistic
    object assets explicitly admitted by ``GRASP_GATE.json`` retain the nominal
    80 mm planning contract used by those physical trials; substituting the
    shorter reset-time settled measurement creates false rejections near that
    calibrated boundary.
    """

    measured = float(measured_finger_span_m)
    if not math.isfinite(measured) or measured <= 0.0:
        raise ValueError("measured finger span must be finite and positive")
    asset_ref = spec.get("asset_ref")
    empirically_gated_asset = bool(
        str(spec.get("kind")) in ("Token", "BezelButton")
        and isinstance(asset_ref, str)
        and asset_ref in grasp_gated_asset_refs(spec.get("asset_root"))
    )
    return DEFAULT_GRIPPER_FINGER_SPAN_M if empirically_gated_asset else measured


def yaw_alignment_step_budget(
    rotation_rad: float,
    *,
    tolerance_rad: float,
    max_yaw_step_rad: float = DEFAULT_MAX_YAW_STEP,
    servo_ticks_per_command: int = DEFAULT_YAW_SERVO_TICKS_PER_COMMAND,
    settle_steps: int = DEFAULT_YAW_SERVO_SETTLE_STEPS,
    maximum_steps: int = BLOCK_PICK_MAX_YAW_STEPS,
) -> int:
    """Budget closed-loop yaw ticks from the measured rotation magnitude.

    ``max_yaw_step_rad`` is an OSC orientation request, not guaranteed wrist
    travel in one control tick.  Consecutive R5.1 cap attempts reduced the
    symmetry-aware error by about 0.73 rad over 32 ticks (roughly 5.2 ticks per
    0.12-rad request).  Eight servo ticks per request plus a short settle
    allowance is conservative for that measured response.  ``maximum_steps``
    is a fail-closed hard cap.
    """

    rotation = abs(float(rotation_rad))
    tolerance = float(tolerance_rad)
    max_step = float(max_yaw_step_rad)
    if not all(math.isfinite(value) for value in (rotation, tolerance, max_step)):
        raise ValueError("yaw budget angles must be finite")
    if tolerance <= 0.0 or max_step <= 0.0:
        raise ValueError("yaw budget tolerance and max step must be positive")
    integer_values = {
        "servo_ticks_per_command": servo_ticks_per_command,
        "settle_steps": settle_steps,
        "maximum_steps": maximum_steps,
    }
    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in integer_values.values()
    ):
        raise ValueError(f"yaw budget step counts must be integers: {integer_values}")
    if servo_ticks_per_command <= 0 or settle_steps < 0 or maximum_steps <= 0:
        raise ValueError(
            "yaw budget servo/cap steps must be positive and settle non-negative"
        )
    travel = max(0.0, rotation - tolerance)
    if travel <= 0.0:
        return 0
    command_chunks = int(math.ceil(travel / max_step - 1.0e-12))
    requested = command_chunks * servo_ticks_per_command + settle_steps
    return min(maximum_steps, requested)


def pregrasp_command_settle_model(
    requested_span_m: float,
    *,
    full_span_m: float,
    control_step_m: float,
    max_close_steps: int,
    settling_slack_m: float = DEFAULT_PREGRASP_WIDTH_SLACK_M,
    numerical_tolerance_m: float = 1.0e-6,
) -> dict[str, float | int | bool]:
    """Map a reachable aperture to fixed binary CLOSE ticks then HOLD.

    Robosuite integrates a parallel-gripper command target once per policy
    tick. Physical qpos can lag that target, so it must never decide whether
    another close command is issued. ``settled_target_span_m`` is the actuator
    position target retained by a zero HOLD command; the later measured span
    remains authoritative for descent.
    """

    requested = float(requested_span_m)
    full_span = float(full_span_m)
    control_step = float(control_step_m)
    settling_slack = float(settling_slack_m)
    tolerance = float(numerical_tolerance_m)
    if not all(
        math.isfinite(value)
        for value in (
            requested,
            full_span,
            control_step,
            settling_slack,
            tolerance,
        )
    ):
        raise ValueError("pregrasp command-settle values must be finite")
    if (
        requested <= 0.0
        or full_span <= 0.0
        or control_step <= 0.0
        or settling_slack < 0.0
        or tolerance < 0.0
    ):
        raise ValueError(
            "pregrasp command-settle spans must be positive and settling "
            "allowances non-negative"
        )
    if (
        not isinstance(max_close_steps, int)
        or isinstance(max_close_steps, bool)
        or max_close_steps <= 0
    ):
        raise ValueError("max_close_steps must be a positive integer")

    raw_ticks = max(0.0, (full_span - requested) / control_step)
    close_ticks = int(round(raw_ticks))
    settled_target = max(0.0, full_span - close_ticks * control_step)
    reachable = (
        requested <= full_span + tolerance
        and abs(settled_target - requested) <= tolerance
    )
    return {
        "requested_span_m": requested,
        "full_span_m": full_span,
        "control_step_m": control_step,
        "raw_close_ticks": raw_ticks,
        "close_command_ticks": close_ticks,
        "max_close_steps": max_close_steps,
        "settled_target_span_m": settled_target,
        "settling_slack_m": settling_slack,
        "predicted_settled_span_min_m": settled_target,
        "predicted_settled_span_max_m": min(
            full_span, settled_target + settling_slack
        ),
        "requested_span_reachable": reachable,
        "within_command_budget": close_ticks <= max_close_steps,
        "hold_preserves_command_target": True,
    }


def parallel_jaw_midpoint_shift_model(
    actuator_targets_m: list[float] | tuple[float, float] | np.ndarray,
    joint_positions_m: list[float] | tuple[float, float] | np.ndarray,
    *,
    actuator_kp_n_per_m: list[float] | tuple[float, float] | np.ndarray,
    joint_frictionloss_n: list[float] | tuple[float, float] | np.ndarray,
) -> dict[str, Any]:
    """Resolve Panda-style slide errors into aperture and midpoint errors.

    The two loaded Panda finger joints translate along the same local axis;
    their target positions have opposite signs. The aperture therefore
    depends on ``q1 - q2``, while the pad-center midpoint depends on
    ``(q1 + q2) / 2``. Width measurement alone cannot observe that common-mode
    midpoint term.
    """

    targets = np.asarray(actuator_targets_m, dtype=float)
    positions = np.asarray(joint_positions_m, dtype=float)
    kp = np.asarray(actuator_kp_n_per_m, dtype=float)
    friction = np.asarray(joint_frictionloss_n, dtype=float)
    values = {
        "actuator_targets_m": targets,
        "joint_positions_m": positions,
        "actuator_kp_n_per_m": kp,
        "joint_frictionloss_n": friction,
    }
    if any(value.shape != (2,) for value in values.values()):
        raise ValueError("parallel-jaw midpoint model requires two values per field")
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("parallel-jaw midpoint model values must be finite")
    if np.any(kp <= 0.0) or np.any(friction < 0.0):
        raise ValueError("actuator kp must be positive and friction non-negative")

    joint_errors = positions - targets
    actuator_forces = kp * (targets - positions)
    static_error_bounds = friction / kp
    return {
        "actuator_targets_m": targets.tolist(),
        "joint_positions_m": positions.tolist(),
        "joint_position_errors_m": joint_errors.tolist(),
        "target_aperture_coordinate_m": float(targets[0] - targets[1]),
        "actual_aperture_coordinate_m": float(positions[0] - positions[1]),
        "aperture_error_m": float(
            (positions[0] - positions[1]) - (targets[0] - targets[1])
        ),
        "midpoint_shift_along_slide_axis_m": float(np.mean(joint_errors)),
        "actuator_force_n": actuator_forces.tolist(),
        "static_position_error_bounds_m": static_error_bounds.tolist(),
        "static_midpoint_shift_bound_m": float(np.mean(static_error_bounds)),
        "within_static_friction_band": bool(
            np.all(np.abs(actuator_forces) <= friction + 1.0e-12)
        ),
    }


def measured_fingertip_eef_target(
    eef_position: list[float] | tuple[float, float, float] | np.ndarray,
    measured_fingertip_reference: (
        list[float] | tuple[float, float, float] | np.ndarray
    ),
    desired_fingertip_reference: (
        list[float] | tuple[float, float, float] | np.ndarray
    ),
    *,
    xy_only: bool = False,
) -> np.ndarray:
    """Apply measured fingertip error as a feed-forward EEF correction."""

    eef = np.asarray(eef_position, dtype=float)
    measured = np.asarray(measured_fingertip_reference, dtype=float)
    desired = np.asarray(desired_fingertip_reference, dtype=float)
    if any(value.shape != (3,) for value in (eef, measured, desired)):
        raise ValueError("EEF and fingertip references must be xyz vectors")
    if not all(np.isfinite(value).all() for value in (eef, measured, desired)):
        raise ValueError("EEF and fingertip references must be finite")
    correction = desired - measured
    if xy_only:
        correction[2] = 0.0
    return eef + correction


def measured_block_pregrasp_admission(
    parts: list[dict[str, Any]],
    target_id: str,
    closing_yaw: float,
    grasp_extent_m: float,
    measured_span_m: float,
    *,
    nominal_pregrasp_span_m: float,
    clearance_m: float = DEFAULT_PICK_SWEEP_CLEARANCE_M,
    rotation_yaw_segments: list[dict[str, Any] | list[float]] | None = None,
    finger_midpoint_xy: list[float] | tuple[float, float] | None = None,
    grasp_midpoint_xy: list[float] | tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Admit a settled Block aperture and sweep using one measured span."""

    acceptance = pregrasp_width_acceptance(
        grasp_extent_m,
        measured_span_m,
        nominal_pregrasp_span_m=nominal_pregrasp_span_m,
    )
    clearance: dict[str, Any] | None = None
    if bool(acceptance["accepted"]):
        try:
            clearance = block_pregrasp_sweep_clearance(
                parts,
                target_id,
                closing_yaw,
                grasp_extent_m,
                measured_span_m,
                clearance_m=clearance_m,
                rotation_yaw_segments=rotation_yaw_segments,
                finger_midpoint_xy=finger_midpoint_xy,
                grasp_midpoint_xy=grasp_midpoint_xy,
            )
        except ValueError as exc:
            if "off-center grasp leaves no bilateral closure travel" not in str(
                exc
            ):
                raise
            clearance = {
                "clear": False,
                "failure_reason": "no_bilateral_closure_travel",
                "target_id": str(target_id),
                "grasp_extent_m": float(grasp_extent_m),
                "pregrasp_span_m": float(measured_span_m),
                "colliding_neighbor_ids": [],
                "minimum_neighbor_separation_m": None,
            }
    return {
        "measured_span_m": float(measured_span_m),
        "width_acceptance": acceptance,
        "sweep_clearance": clearance,
        "width_safe": bool(acceptance["accepted"]),
        "sweep_safe": bool(clearance is not None and clearance["clear"]),
        "safe_for_descent": bool(
            acceptance["accepted"]
            and clearance is not None
            and clearance["clear"]
        ),
    }


def _signed_wrapped_yaw_delta(current: float, target: float) -> float:
    """Return the shortest signed full-yaw rotation from current to target."""

    values = (float(current), float(target))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("yaw values must be finite")
    return (values[1] - values[0] + math.pi) % (2.0 * math.pi) - math.pi


def _place_yaw_compensation(
    measured_block_yaw: float,
    target_block_yaw: float,
    measured_closing_yaw: float,
) -> dict[str, Any]:
    """Map measured held-Block yaw error to a compensated jaw azimuth.

    The Block and closed jaws rotate together.  Applying the Block's measured
    target delta to the *current* jaw axis therefore cancels closure torque,
    unlike returning the jaws to the nominal target grasp azimuth.  The
    antipodal check catches rotations that an undirected jaw axis cannot select
    unambiguously from the current grasp.
    """

    block_yaw = float(measured_block_yaw)
    target_yaw = float(target_block_yaw)
    closing_yaw = float(measured_closing_yaw)
    if not all(
        math.isfinite(value) for value in (block_yaw, target_yaw, closing_yaw)
    ):
        raise ValueError("place yaw compensation values must be finite")
    required = _signed_wrapped_yaw_delta(block_yaw, target_yaw)
    commanded = closing_yaw + required
    expressible_axis_rotation = antipodal_yaw_error(closing_yaw, commanded)
    expected_release = block_yaw + expressible_axis_rotation
    expected_error = abs(_signed_wrapped_yaw_delta(expected_release, target_yaw))
    return {
        "measured_block_yaw_rad": block_yaw,
        "target_block_yaw_rad": target_yaw,
        "measured_closing_yaw_rad": closing_yaw,
        "required_rotation_rad": required,
        "commanded_closing_yaw_rad": commanded,
        "axis_rotation_rad": expressible_axis_rotation,
        "expected_release_yaw_rad": (
            (expected_release + math.pi) % (2.0 * math.pi) - math.pi
        ),
        "expected_release_yaw_error_rad": expected_error,
        "grasp_azimuth_expressible": expected_error <= 1e-9,
    }


def _wrist_yaw_compensation_plan(
    required_rotation_rad: float,
    *,
    current_wrist_angle_rad: float,
    wrist_lower_rad: float,
    wrist_upper_rad: float,
    tool_axis_z: float,
    max_yaw_step: float,
    max_yaw_steps: int,
) -> dict[str, Any]:
    """Project a conservative jaw rotation onto the last arm joint.

    OSC may distribute tool roll across multiple arm joints, so this hard-limit
    projection is a preflight bound.  The measured pad alignment and Block-yaw
    interlocks remain authoritative after a command is attempted.
    """

    required = float(required_rotation_rad)
    current = float(current_wrist_angle_rad)
    lower = float(wrist_lower_rad)
    upper = float(wrist_upper_rad)
    axis_z = float(tool_axis_z)
    step = float(max_yaw_step)
    if not all(
        math.isfinite(value)
        for value in (required, current, lower, upper, axis_z, step)
    ):
        raise ValueError("wrist compensation inputs must be finite")
    if lower >= upper or step <= 0.0:
        raise ValueError("wrist limits and yaw step must define a positive range")
    if not isinstance(max_yaw_steps, int) or isinstance(max_yaw_steps, bool):
        raise ValueError("max_yaw_steps must be an integer")
    if max_yaw_steps <= 0:
        raise ValueError("max_yaw_steps must be positive")
    sign = 1.0 if axis_z >= 0.0 else -1.0
    wrist_rotation = sign * required
    target = current + wrist_rotation
    controller_capacity = step * max_yaw_steps
    within_joint_limits = lower - 1e-12 <= target <= upper + 1e-12
    within_controller_budget = abs(required) <= controller_capacity + 1e-12
    return {
        "model": "last_joint_projection",
        "current_wrist_angle_rad": current,
        "wrist_lower_rad": lower,
        "wrist_upper_rad": upper,
        "tool_axis_z": axis_z,
        "required_wrist_rotation_rad": wrist_rotation,
        "target_wrist_angle_rad": target,
        "controller_capacity_rad": controller_capacity,
        "within_joint_limits": within_joint_limits,
        "within_controller_budget": within_controller_budget,
        "expressible": within_joint_limits and within_controller_budget,
    }


class RobotGripperEnv(RobotTabletopEnv):
    """Parallel-jaw OSC execution using friction and no attachment weld."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("organize",)
    osc_event_synthesis_contract = "physical_bilateral_grasp_settle_v1"

    def __init__(
        self,
        *,
        seed: int = 0,
        robot: str = "Panda",
        camera_width: int | None = None,
        camera_height: int | None = None,
        control_freq: int = 20,
        grasp_force: float = DEFAULT_GRASP_FORCE,
        close_steps: int = DEFAULT_CLOSE_STEPS,
        open_steps: int = DEFAULT_OPEN_STEPS,
        rest_settle_steps: int = DEFAULT_REST_SETTLE_STEPS,
        drop_settle_steps: int = DEFAULT_DROP_SETTLE_STEPS,
        grasp_insertion_margin: float = DEFAULT_GRASP_INSERTION_MARGIN,
        approach_clearance: float = DEFAULT_APPROACH_CLEARANCE,
        carry_clearance: float = DEFAULT_CARRY_CLEARANCE,
        drop_height: float = DEFAULT_DROP_HEIGHT,
        lift_speed: float = DEFAULT_LIFT_SPEED,
        lift_threshold: float = DEFAULT_LIFT_THRESHOLD,
        stall_debounce_steps: int = DEFAULT_STALL_DEBOUNCE_STEPS,
        stall_tolerance: float = DEFAULT_STALL_TOLERANCE,
        slip_debounce_steps: int = DEFAULT_SLIP_DEBOUNCE_STEPS,
        slip_distance: float = DEFAULT_SLIP_DISTANCE,
        yaw_tolerance: float = DEFAULT_YAW_TOLERANCE,
        max_yaw_step: float = DEFAULT_MAX_YAW_STEP,
        max_yaw_steps: int = DEFAULT_MAX_YAW_STEPS,
        supersample: int = DEFAULT_SUPERSAMPLE,
        held_pad_torsion: bool = False,
        obj_grasp_height_bias_m: Mapping[str, float] | None = None,
        obj_place_xy_compensation: bool = False,
        motion_solver: bool | None = None,
    ) -> None:
        if robot not in SUPPORTED_GRIPPER_ROBOTS:
            raise ValueError(
                "RobotGripperEnv supports only Panda and Sawyer parallel jaws"
            )
        positive_ints = {
            "close_steps": close_steps,
            "open_steps": open_steps,
            "rest_settle_steps": rest_settle_steps,
            "drop_settle_steps": drop_settle_steps,
            "stall_debounce_steps": stall_debounce_steps,
            "slip_debounce_steps": slip_debounce_steps,
            "max_yaw_steps": max_yaw_steps,
        }
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in positive_ints.values()
        ):
            raise ValueError(
                "gripper step counts must be positive integers: "
                f"{positive_ints}"
            )
        positive_floats = {
            "grasp_force": grasp_force,
            "approach_clearance": approach_clearance,
            "carry_clearance": carry_clearance,
            "lift_speed": lift_speed,
            "lift_threshold": lift_threshold,
            "stall_tolerance": stall_tolerance,
            "slip_distance": slip_distance,
            "yaw_tolerance": yaw_tolerance,
            "max_yaw_step": max_yaw_step,
        }
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
            for value in positive_floats.values()
        ):
            raise ValueError(
                "gripper force, clearances, and thresholds must be finite and "
                f"positive: {positive_floats}"
            )
        if float(grasp_force) > DEFAULT_GRASP_FORCE:
            raise ValueError(
                "Stage-1 grasp_force may lower but not exceed Panda's stock "
                f"{DEFAULT_GRASP_FORCE:.0f} N actuator limit"
            )
        nonnegative = {
            "grasp_insertion_margin": grasp_insertion_margin,
            "drop_height": drop_height,
        }
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0.0
            for value in nonnegative.values()
        ):
            raise ValueError(
                "grasp_insertion_margin and drop_height must be finite and "
                "non-negative"
            )
        super().__init__(
            seed=seed,
            robot=robot,
            camera_width=camera_width,
            camera_height=camera_height,
            control_freq=control_freq,
            motion_speed=0.12,
            max_command_step=0.025,
            max_ee_step=0.030,
            position_tolerance=0.004,
            translation_gain=1.0,
            supersample=supersample,
            motion_solver=motion_solver,
        )
        self.grasp_force = float(grasp_force)
        self.close_steps = int(close_steps)
        self.open_steps = int(open_steps)
        self.rest_settle_steps = int(rest_settle_steps)
        self.drop_settle_steps = int(drop_settle_steps)
        self.grasp_insertion_margin = float(grasp_insertion_margin)
        self.approach_clearance = float(approach_clearance)
        self.carry_clearance = float(carry_clearance)
        self.drop_height = float(drop_height)
        self.lift_speed = float(lift_speed)
        self.lift_threshold = float(lift_threshold)
        self.stall_debounce_steps = int(stall_debounce_steps)
        self.stall_tolerance = float(stall_tolerance)
        self.slip_debounce_steps = int(slip_debounce_steps)
        self.slip_distance = float(slip_distance)
        self.yaw_tolerance = float(yaw_tolerance)
        self.max_yaw_step = float(max_yaw_step)
        self.max_yaw_steps = int(max_yaw_steps)
        # Demo recorder option (WP3c-D3): while a part is held, the finger
        # pads also resist twisting about the closing axis. Robosuite's pads
        # use MuJoCo's default 3-D (slip-only) contacts, so a long, light
        # asset pinched across its width swings round the jaw axis during
        # the lift and its hanging end strikes the receptacle on the way down.
        # Off by default: evaluation and oracle physics are unchanged.
        self.held_pad_torsion = bool(held_pad_torsion)
        # Demo recorder option (WP3c-D12): per-asset vertical offset of the
        # grasp point from the part's mid-height, keyed by asset_ref. Empty by
        # default, so oracle and evaluation grasps are unchanged.
        # Demo recorder option (WP3c-D13): a object place aims the held part's
        # measured position, not the hand, at the commanded point, so a part
        # that slid along the jaws during the carry still lands centred. Off by
        # default.
        self.obj_place_xy_compensation = bool(obj_place_xy_compensation)
        self.obj_grasp_height_bias_m = {
            str(key): float(value)
            for key, value in (obj_grasp_height_bias_m or {}).items()
        }
        self._constructor_execution_options = {
            "held_pad_torsion": self.held_pad_torsion,
            "obj_place_xy_compensation": self.obj_place_xy_compensation,
            "obj_grasp_height_bias_m": dict(self.obj_grasp_height_bias_m),
        }
        self._case_place_motion_speed: float | None = None
        self._case_grasp_center_y_m: dict[str, float] = {}
        self._case_obj_grasp_axis_direction = "nearest"
        self._case_obj_release_yaw_feedback = False
        self._case_obj_orientation_aspect_min: float | None = None
        self._case_obj_yaw_tolerance: float | None = None
        self._organize_rest_trackers: dict[str, PoseRestTracker] = {}
        self._objects: list[dict[str, Any]] = []
        self._receptacles: list[dict[str, Any]] = []
        self._occupancy: dict[str, str | None] = {}
        self._held_obj: str | None = None
        self._pick_place_events: list[dict[str, Any]] = []
        self._slip_events: list[dict[str, Any]] = []
        self._grasp_radius = 0.034
        self._obj_body_ids: dict[str, int] = {}
        self._obj_joint_qpos: dict[str, tuple[int, int]] = {}
        self._obj_joint_dof: dict[str, tuple[int, int]] = {}
        self._gripper_action_slice = (6, 7)
        self._gripper_actuator_ids: tuple[int, ...] = ()
        self._fingerpad_geom_ids: dict[str, tuple[int, ...]] = {}
        self._gripper_model: Any | None = None
        self._fingertip_reference_eef_offset = np.zeros(3, dtype=float)
        self._finger_offset_measured = False
        self._minimum_close_steps = 1
        self._maximum_finger_span_m = DEFAULT_GRIPPER_FINGER_SPAN_M
        self._pregrasp_control_step_m = 0.008
        self._gripper_command = GRIPPER_OPEN
        self._missing_contact_steps = 0
        self._held_relative_z: float | None = None
        self._held_grasp_offset_norm_m: float | None = None
        self._held_eef_offset_xy: np.ndarray | None = None
        self._preserve_held_block_orientation = False
        self._last_dropped_obj_id: str | None = None
        self._releasing = False
        self._initial_settled_obj_qpos: dict[str, list[float]] = {}
        self._has_blocks = False
        self._semantic_blocks: SpecTabletopEnv | None = None
        self._topple_events: list[dict[str, Any]] = []
        self._keyframe_callback: Callable[[str, np.ndarray], None] | None = None
        self._close_geometry_callback: (
            Callable[[dict[str, Any]], None] | None
        ) = None
        self._api_diagnostics: dict[str, Any] = {}
        self._last_close_geometry: dict[str, Any] | None = None
        self._last_close_stall: dict[str, Any] | None = None
        self._last_grasp_alignment: dict[str, Any] | None = None
        self._scripted_orientation_target: np.ndarray | None = None
        self._osc_event_detector = GripperOscEventDetector(
            settle_min_steps=self.drop_settle_steps,
            lift_threshold_m=self.lift_threshold,
            slip_distance_m=self.slip_distance,
        )
        self._osc_public_step = False
        self._osc_grasp_context: dict[str, Any] | None = None
        self._osc_pending_release: dict[str, Any] | None = None

    def reset(self, scene: Scene) -> dict[str, Any]:
        if not isinstance(scene, Scene):
            raise TypeError("scene must be a Scene")
        if str(scene.table.get("mode", "touch")) != "gripper":
            raise ValueError("RobotGripperEnv requires scene.table.mode='gripper'")
        self._apply_case_execution_options(scene)

        semantic = SpecTabletopEnv(mode="gripper")
        initial = semantic.reset(scene)
        self._objects = copy.deepcopy(initial["objects"])
        self._receptacles = copy.deepcopy(initial["receptacles"])
        self._occupancy = copy.deepcopy(initial["occupancy"])
        self._held_obj = None
        self._pick_place_events = []
        self._slip_events = []
        self._topple_events = []
        self._has_blocks = any(
            obj["spec"]["kind"] == "Block" for obj in self._objects
        )
        self._semantic_blocks = semantic if self._has_blocks else None
        self._grasp_radius = float(
            scene.table.get(
                "grasp_radius",
                scene.table.get("suction_radius", 0.034),
            )
        )
        self._gripper_command = GRIPPER_OPEN
        self._missing_contact_steps = 0
        self._held_relative_z = None
        self._held_grasp_offset_norm_m = None
        self._held_eef_offset_xy = None
        self._preserve_held_block_orientation = False
        self._last_dropped_obj_id = None
        self._releasing = False
        self._keyframe_callback = None
        self._close_geometry_callback = None
        self._last_close_geometry = None
        self._last_close_stall = None
        self._last_grasp_alignment = None
        self._scripted_orientation_target = None
        self._osc_event_detector.reset()
        self._panda_physical_detector = None
        self._panda_physical_events = []
        self._osc_public_step = False
        self._osc_grasp_context = None
        self._osc_pending_release = None
        self._organize_rest_trackers.clear()

        super().reset(scene)
        self._measure_fingertip_reference_offset()
        rest_target = self._eef_pos()
        for _ in range(self.rest_settle_steps):
            self._servo_once(rest_target, record_samples=False)
        self._maximum_finger_span_m = self._fingerpad_inner_span()
        if self._maximum_finger_span_m <= 0.0:
            raise RuntimeError(
                "REMOTE_PROBE: gripper exposes no positive open finger span"
            )
        self._api_diagnostics.update(
            {
                "maximum_finger_inner_span_m": self._maximum_finger_span_m,
                "pregrasp_control_step_m": self._pregrasp_control_step_m,
            }
        )
        self._sync_physics_state()
        self._initial_settled_obj_qpos = self._obj_qpos_snapshot()

        marker = np.asarray(
            scene.table.get("start_marker", [-0.20, -0.15]), dtype=float
        )
        self._commanded_tool_xy = marker.copy()
        self._tool_xy = self._eef_pos()[:2]
        self._sim_time = 0.0
        self._qpos_track = [self._qpos()]
        self._motion_episode_native_epoch = float(self._backend.sim.data.time)
        self._trajectory = Trajectory(
            times=[0.0],
            tool_xy=[self._tool_xy.tolist()],
            tool_extra={
                "held_obj": [None],
                "ee_z": [float(self._eef_pos()[2])],
                "gripper_command": [float(self._gripper_command)],
                "gripper_qpos": [self._gripper_qpos().tolist()],
                "qpos": [self._qpos()],
                "token_qpos": [self._obj_qpos_snapshot()],
            },
        )
        if self._motion_setpoint is not None:
            self._panda_physical_detector = copy.deepcopy(self._osc_event_detector)
            self._panda_physical_detector.reset()
            self._trajectory.physical_events = self._panda_physical_events
        if "gripper_execution" in scene.table:
            self._metadata["gripper_execution"] = {
                "robot": self.robot,
                "held_pad_torsion": self.held_pad_torsion,
                "obj_place_xy_compensation": self.obj_place_xy_compensation,
                "obj_grasp_height_bias_m": dict(self.obj_grasp_height_bias_m),
                "obj_grasp_center_y_m": dict(self._case_grasp_center_y_m),
                "obj_grasp_axis_direction": self._case_obj_grasp_axis_direction,
                "token_release_yaw_controller": {
                    "enabled": self._case_obj_release_yaw_feedback,
                    "goal_source": "slot.token_release_yaw_rad",
                    "orientation_aspect_min": self._case_obj_orientation_aspect_min,
                    "family_yaw_tolerance_rad": self._case_obj_yaw_tolerance,
                    "iteration_limit": MAX_RELEASE_YAW_CORRECTION_ITERATIONS,
                    "maximum_yaw_steps": BLOCK_PLACE_MAX_YAW_STEPS,
                    "control_tolerance_rad": BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD,
                    "helper_diagnostic_threshold_rad": BLOCK_PLACE_YAW_TOLERANCE_RAD,
                },
                "place_motion_speed_mps": self._case_place_motion_speed,
            }
        return self.state()

    def _apply_case_execution_options(self, scene: Scene) -> None:
        """Use recorded native grasp options for both video instructions and tests."""
        options = scene.table.get("gripper_execution", {})
        if not isinstance(options, Mapping):
            raise ValueError("scene gripper_execution must be a mapping")
        known = {*self._constructor_execution_options, "place_motion_speed_mps", "held_pad_torsion_by_robot",
                 "obj_grasp_height_bias_m_by_robot", "obj_grasp_center_y_m_by_robot",
                 "obj_grasp_axis_direction_by_robot", "obj_release_yaw_feedback"}
        if set(options) - known:
            raise ValueError("unknown scene gripper_execution option")
        resolved = {**self._constructor_execution_options, **options}
        torsion_by_robot = resolved.get("held_pad_torsion_by_robot")
        if torsion_by_robot is not None:
            if not isinstance(torsion_by_robot, Mapping) or set(torsion_by_robot) != set(SUPPORTED_GRIPPER_ROBOTS) or any(
                not isinstance(value, bool) for value in torsion_by_robot.values()
            ):
                raise ValueError("scene pad torsion must specify a boolean for each supported robot")
            resolved["held_pad_torsion"] = torsion_by_robot[self.robot]
        for key in ("obj_grasp_height_bias_m_by_robot", "obj_grasp_center_y_m_by_robot"):
            values = resolved.get(key)
            if values is None:
                continue
            if not isinstance(values, Mapping) or set(values) != set(SUPPORTED_GRIPPER_ROBOTS):
                raise ValueError(f"scene {key} must specify each supported robot")
            for entries in values.values():
                if not isinstance(entries, Mapping) or any(
                    not isinstance(ref, str) or isinstance(value, bool)
                    or not isinstance(value, (int, float)) or not math.isfinite(float(value))
                    for ref, value in entries.items()
                ):
                    raise ValueError(f"scene {key} requires asset refs and finite metres")
            resolved[key.removesuffix("_by_robot")] = values[self.robot]
        for key in ("held_pad_torsion", "obj_place_xy_compensation"):
            if not isinstance(resolved[key], bool):
                raise ValueError(f"scene gripper_execution.{key} must be boolean")
        biases = resolved["obj_grasp_height_bias_m"]
        if not isinstance(biases, Mapping) or any(
            not isinstance(key, str) or isinstance(value, bool)
            or not isinstance(value, (int, float)) or not math.isfinite(float(value))
            for key, value in biases.items()
        ):
            raise ValueError("scene grasp height biases require asset refs and finite metres")
        speed = resolved.get("place_motion_speed_mps")
        if speed is not None and (
            isinstance(speed, bool) or not isinstance(speed, (int, float))
            or not math.isfinite(float(speed)) or not 0.0 < float(speed) <= self.motion_speed
        ):
            raise ValueError("scene place motion speed must be positive and no faster than travel")
        self.held_pad_torsion = resolved["held_pad_torsion"]
        self.obj_place_xy_compensation = resolved["obj_place_xy_compensation"]
        self.obj_grasp_height_bias_m = {key: float(value) for key, value in biases.items()}
        self._case_place_motion_speed = None if speed is None else float(speed)
        self._case_grasp_center_y_m = {
            key: float(value) for key, value in resolved.get("obj_grasp_center_y_m", {}).items()
        }
        directions = options.get("obj_grasp_axis_direction_by_robot")
        if directions is not None and (
            not isinstance(directions, Mapping) or set(directions) != set(SUPPORTED_GRIPPER_ROBOTS)
            or any(value not in ("nearest", "canonical") for value in directions.values())
        ):
            raise ValueError("scene object grasp directions must specify nearest/canonical for each robot")
        feedback = options.get("obj_release_yaw_feedback", False)
        if not isinstance(feedback, bool):
            raise ValueError("scene obj_release_yaw_feedback must be boolean")
        direction = "nearest" if directions is None else directions[self.robot]
        aspect = tolerance = None
        if feedback or direction == "canonical":
            precision = scene.table.get("arrangement_precision", {})
            aspect = precision.get("orientation_aspect_min")
            tolerance = precision.get("elongated_yaw_tolerance_rad")
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(float(value)) for value in (aspect, tolerance)) or not (
                float(aspect) > 1.0 and 0.0 < float(tolerance) < math.pi
            ):
                raise ValueError("scene yaw feedback requires an authored arrangement precision")
        self._case_obj_grasp_axis_direction = direction
        self._case_obj_release_yaw_feedback = feedback
        self._case_obj_orientation_aspect_min = None if aspect is None else float(aspect)
        self._case_obj_yaw_tolerance = None if tolerance is None else float(tolerance)

    def _obj_needs_authored_yaw(self, obj) -> bool:
        aspect_min = getattr(self, '_case_obj_orientation_aspect_min', None)
        if aspect_min is None or obj["spec"].get("kind") != "Token":
            return False
        width, depth, _height = asset_object_dimensions(obj["spec"])
        return max(width, depth) / min(width, depth) >= aspect_min

    def _obj_release_yaw_goal(self, obj, receptacle) -> float | None:
        if not getattr(self, '_case_obj_release_yaw_feedback', False) or not self._obj_needs_authored_yaw(obj):
            return None
        if receptacle is None:
            return None
        if "token_release_yaw_rad" not in receptacle:
            raise ValueError("authored object yaw feedback requires a target receptacle yaw")
        yaw = receptacle["token_release_yaw_rad"]
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(float(yaw)):
            raise ValueError("receptacle object release yaw must be finite")
        return float(yaw)

    def _apply_case_grasp_center(self, spec, pose, plan):
        """Use the scene's measured local handle point in native grasp control."""
        ref = str(spec.get("asset_ref", ""))
        overrides = getattr(self, "_case_grasp_center_y_m", {})
        if ref not in overrides:
            return plan
        if not spec.get("asset_ref") or not isinstance(spec.get("asset_bbox_m"), Mapping) or "center_offset_m" not in plan:
            raise ValueError("authored grasp-center override requires actual asset geometry")
        offset = list(plan["center_offset_m"])
        offset[1] = overrides[ref]
        scale = float(spec.get("asset_scale", 1.0))
        bbox = spec["asset_bbox_m"]
        if not float(bbox["min"][1]) * scale <= offset[1] <= float(bbox["max"][1]) * scale:
            raise ValueError("authored grasp center lies outside the asset")
        yaw = float(pose.get("yaw", 0.0))
        plan["center_offset_m"] = offset
        plan["xy"] = [float(pose["xy"][0]) + math.cos(yaw) * offset[0] - math.sin(yaw) * offset[1],
                      float(pose["xy"][1]) + math.sin(yaw) * offset[0] + math.cos(yaw) * offset[1]]
        plan["scene_grasp_center_y_m"] = offset[1]
        return plan

    def _reset_simulator(self) -> None:
        super()._reset_simulator()
        self._setup_gripper_references()

    def _setup_gripper_references(self) -> None:
        """Resolve and validate pinned robosuite / MuJoCo integration sites."""

        self._require_backend()
        assert self._backend is not None
        assert self._backend.vif_arena is not None
        sim = self._backend.sim
        arena = self._backend.vif_arena
        if arena._vif_suction_anchor_body is not None:
            raise RuntimeError("gripper mode must not compile a suction anchor")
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
        expected = {str(obj["id"]) for obj in self._objects}
        if set(self._obj_body_ids) != expected:
            raise RuntimeError("gripper arena object references do not match the scene")

        robot = self._backend.robots[0]
        composite = getattr(robot, "composite_controller", None)
        splits = getattr(composite, "_action_split_indexes", None)
        gripper_name = (
            robot.get_gripper_name("right")
            if hasattr(robot, "get_gripper_name")
            else "right_gripper"
        )
        if not isinstance(splits, dict) or gripper_name not in splits:
            raise RuntimeError(
                "REMOTE_PROBE: robosuite exposes no right-gripper action slice"
            )
        start, end = (int(value) for value in splits[gripper_name])
        if end - start != 1 or int(self._backend.action_dim) != OSC_ACTION_DIM:
            raise RuntimeError(
                "REMOTE_PROBE: expected Panda OSC(6)+gripper(1), got "
                f"action_dim={self._backend.action_dim}, slice={(start, end)}"
            )
        self._gripper_action_slice = (start, end)

        gripper = robot.gripper
        if isinstance(gripper, dict):
            gripper = gripper.get("right", next(iter(gripper.values())))
        pad_ids: dict[str, list[int]] = {"left": [], "right": []}
        for geom_id in sorted(self._backend.vif_fingertip_geom_ids):
            name = str(sim.model.geom_id2name(geom_id) or "").lower()
            if "pad" not in name:
                continue
            if "finger1" in name or "l_finger" in name:
                pad_ids["left"].append(int(geom_id))
            elif "finger2" in name or "r_finger" in name:
                pad_ids["right"].append(int(geom_id))
        if not pad_ids["left"] or not pad_ids["right"]:
            raise RuntimeError(
                "REMOTE_PROBE: bilateral finger-pad collision geoms were not found"
            )
        self._fingerpad_geom_ids = {
            side: tuple(values) for side, values in pad_ids.items()
        }
        self._gripper_model = gripper
        disabled_finger_shell_geoms: list[str] = []
        if self._objects and all(
            obj["spec"].get("kind") == "Block" for obj in self._objects
        ):
            for geom_id in sorted(self._backend.vif_fingertip_geom_ids):
                name = str(sim.model.geom_id2name(geom_id) or "")
                if "pad" in name.lower():
                    continue
                sim.model.geom_contype[geom_id] = 0
                sim.model.geom_conaffinity[geom_id] = 0
                disabled_finger_shell_geoms.append(name)
        # Robosuite's Rethink pad XML ships with zero friction, unlike Panda's
        # rubber pads. Give both parallel-jaw demonstrators the same explicit
        # rubber contact law; the hold remains force-limited and weld-free.
        pad_geom_ids = [
            geom_id
            for values in self._fingerpad_geom_ids.values()
            for geom_id in values
        ]
        sim.model.geom_friction[pad_geom_ids] = np.asarray(
            [2.0, 0.05, 0.0001], dtype=float
        )
        self._pad_geom_ids_flat = tuple(int(value) for value in pad_geom_ids)
        self._pad_stock_condim = np.asarray(
            sim.model.geom_condim[pad_geom_ids], dtype=int
        ).copy()

        actuator_ids: list[int] = []
        private_indexes = getattr(
            robot, "_ref_joint_gripper_actuator_indexes", None
        )
        if isinstance(private_indexes, dict):
            actuator_ids.extend(
                int(value) for value in private_indexes.get("right", [])
            )
        if not actuator_ids and gripper is not None:
            for name in getattr(gripper, "actuators", []):
                actuator_ids.append(int(sim.model.actuator_name2id(str(name))))
        actuator_ids = list(dict.fromkeys(actuator_ids))
        if len(actuator_ids) != 2:
            raise RuntimeError(
                "REMOTE_PROBE: expected two parallel-jaw finger actuators, got "
                f"{actuator_ids}"
            )
        limited = np.asarray(sim.model.actuator_forcelimited)[actuator_ids]
        if not np.all(limited):
            raise RuntimeError(
                "REMOTE_PROBE: Panda gripper actuators are not force limited"
            )
        # REMOTE_PROBE: verify these writable views under MuJoCo 3.3.2.
        sim.model.actuator_forcerange[actuator_ids, 0] = -self.grasp_force
        sim.model.actuator_forcerange[actuator_ids, 1] = self.grasp_force
        self._gripper_actuator_ids = tuple(actuator_ids)
        gripper_speed = float(getattr(gripper, "speed", 1.0))
        if not math.isfinite(gripper_speed) or gripper_speed <= 0.0:
            raise RuntimeError(
                "REMOTE_PROBE: parallel gripper exposes no positive action speed"
            )
        # Both pinned one-DOF parallel grippers integrate from fully open
        # (-1 command) to fully closed (+1) across a normalized span of two.
        self._minimum_close_steps = max(
            1, int(math.ceil(2.0 / gripper_speed - 1e-12))
        )
        actuator_control_ranges = np.asarray(
            sim.model.actuator_ctrlrange[list(self._gripper_actuator_ids)],
            dtype=float,
        )
        self._pregrasp_control_step_m = float(
            np.sum(
                actuator_control_ranges[:, 1]
                - actuator_control_ranges[:, 0]
            )
            * gripper_speed
            / 2.0
        )
        if (
            not math.isfinite(self._pregrasp_control_step_m)
            or self._pregrasp_control_step_m <= 0.0
        ):
            raise RuntimeError(
                "REMOTE_PROBE: gripper exposes no positive span control step"
            )
        self._api_diagnostics = {
            "action_dim": int(self._backend.action_dim),
            "gripper_action_name": str(gripper_name),
            "gripper_action_slice": [start, end],
            "gripper_actuator_ids": list(self._gripper_actuator_ids),
            "gripper_actuator_names": [
                str(sim.model.actuator_id2name(index))
                for index in self._gripper_actuator_ids
            ],
            "gripper_force_limited": [
                bool(value)
                for value in np.asarray(sim.model.actuator_forcelimited)[
                    list(self._gripper_actuator_ids)
                ]
            ],
            "gripper_force_ranges": np.asarray(
                sim.model.actuator_forcerange[
                    list(self._gripper_actuator_ids)
                ],
                dtype=float,
            ).tolist(),
            "gripper_action_speed": gripper_speed,
            "minimum_full_close_command_steps": self._minimum_close_steps,
            "pregrasp_control_step_m": self._pregrasp_control_step_m,
            "fingerpad_geom_ids": {
                side: list(values)
                for side, values in self._fingerpad_geom_ids.items()
            },
            "fingerpad_geom_names": {
                side: [str(sim.model.geom_id2name(index)) for index in values]
                for side, values in self._fingerpad_geom_ids.items()
            },
            "disabled_block_finger_shell_geoms": (
                disabled_finger_shell_geoms
            ),
            "gripper_model": type(gripper).__name__ if gripper is not None else None,
            "robot": str(self.robot),
            "fingerpad_friction": np.asarray(
                sim.model.geom_friction[pad_geom_ids], dtype=float
            ).tolist(),
            "uses_attachment_weld": False,
        }

    def _fingerpad_side_centers(self) -> dict[str, np.ndarray]:
        """Return each loaded finger pad's current world-space center."""

        self._require_backend()
        assert self._backend is not None
        sim = self._backend.sim
        centers: dict[str, np.ndarray] = {}
        for side, geom_ids in self._fingerpad_geom_ids.items():
            if not geom_ids:
                raise RuntimeError(
                    f"REMOTE_PROBE: no loaded finger-pad geoms for {side}"
                )
            centers[side] = np.mean(
                [
                    np.asarray(sim.data.geom_xpos[index], dtype=float)
                    for index in geom_ids
                ],
                axis=0,
            )
        if set(centers) != {"left", "right"}:
            raise RuntimeError(
                "REMOTE_PROBE: bilateral finger-pad centers are unavailable"
            )
        return centers

    def _actual_finger_midpoint(self) -> np.ndarray:
        centers = self._fingerpad_side_centers()
        return 0.5 * (centers["left"] + centers["right"])

    def _fingerpad_closing_axis_world(self) -> np.ndarray:
        """Return the directed left-to-right pad-center axis in world space."""

        centers = self._fingerpad_side_centers()
        axis = centers["right"] - centers["left"]
        norm = float(np.linalg.norm(axis))
        if norm <= 1.0e-9 or not math.isfinite(norm):
            raise RuntimeError("REMOTE_PROBE: finger-pad closing axis collapsed")
        return axis / norm

    def _tool_orientation_measurement(
        self,
        desired_closing_yaw: float,
        *,
        tilt_tolerance: float = BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD,
        yaw_tolerance: float = BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
        preserve_direction: bool = False,
    ) -> dict[str, Any]:
        """Measure tool-axis verticality and pad yaw from loaded geometry."""

        desired_yaw = float(desired_closing_yaw)
        selected_tilt_tolerance = float(tilt_tolerance)
        selected_yaw_tolerance = float(yaw_tolerance)
        if not all(
            math.isfinite(value)
            for value in (
                desired_yaw,
                selected_tilt_tolerance,
                selected_yaw_tolerance,
            )
        ):
            raise ValueError("tool orientation measurement values must be finite")
        if selected_tilt_tolerance <= 0.0 or selected_yaw_tolerance <= 0.0:
            raise ValueError("tool orientation tolerances must be positive")

        tool_axis = _tool_axis_world_from_site_matrix(self._eef_matrix())
        closing_axis = self._fingerpad_closing_axis_world()
        closing_yaw = math.atan2(
            float(closing_axis[1]), float(closing_axis[0])
        )
        yaw_error = (
            (desired_yaw - closing_yaw + math.pi) % (2.0 * math.pi)
            - math.pi
            if preserve_direction
            else antipodal_yaw_error(closing_yaw, desired_yaw)
        )
        tilt = tool_axis_tilt_rad(tool_axis)
        return {
            "desired_closing_yaw_rad": desired_yaw,
            "measured_closing_yaw_rad": closing_yaw,
            "closing_yaw_error_rad": float(yaw_error),
            "yaw_tolerance_rad": selected_yaw_tolerance,
            "yaw_converged": abs(yaw_error) <= selected_yaw_tolerance,
            "tool_axis_world": tool_axis.tolist(),
            "tool_axis_tilt_rad": tilt,
            "tool_axis_tilt_deg": math.degrees(tilt),
            "tilt_tolerance_rad": selected_tilt_tolerance,
            "tilt_converged": tilt <= selected_tilt_tolerance,
        }

    def _vertical_tool_orientation_target(
        self,
        desired_closing_yaw: float,
        *,
        preserve_direction: bool = False,
    ) -> np.ndarray:
        return vertical_tool_orientation(
            self._eef_matrix(),
            self._fingerpad_closing_axis_world(),
            desired_closing_yaw,
            preserve_direction=preserve_direction,
        )

    def _block_pick_orientation_measurement(
        self,
        desired_closing_yaw: float,
        orientation_target: np.ndarray | None,
    ) -> dict[str, Any]:
        """Measure production orientation, with a simulator-free test fallback."""

        if orientation_target is not None:
            return self._tool_orientation_measurement(desired_closing_yaw)
        measured_yaw = self._pad_closing_yaw()
        yaw_error = antipodal_yaw_error(
            measured_yaw, desired_closing_yaw
        )
        return {
            "desired_closing_yaw_rad": float(desired_closing_yaw),
            "measured_closing_yaw_rad": float(measured_yaw),
            "closing_yaw_error_rad": float(yaw_error),
            "yaw_tolerance_rad": BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
            "yaw_converged": (
                abs(yaw_error) <= BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD
            ),
            "tool_axis_world": [0.0, 0.0, -1.0],
            "tool_axis_tilt_rad": 0.0,
            "tool_axis_tilt_deg": 0.0,
            "tilt_tolerance_rad": BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD,
            "tilt_converged": True,
            "measurement_source": "simulator_free_test_fallback",
        }

    def _block_orientation_hold_target(
        self,
        desired_closing_yaw: float,
        alignment: dict[str, Any],
    ) -> np.ndarray | None:
        """Hold an exact upright target, or freeze an unreachable residual."""

        orientation = alignment.get("tool_orientation")
        if not isinstance(orientation, dict):
            return None
        if bool(orientation.get("tilt_converged", False)):
            return self._vertical_tool_orientation_target(
                desired_closing_yaw
            )
        return self._eef_matrix().copy()

    def _fingerpad_inner_span(self) -> float:
        """Measure the current free span between the loaded pad inner faces."""

        centers = self._fingerpad_side_centers()
        axis = centers["right"] - centers["left"]
        center_span = float(np.linalg.norm(axis))
        if center_span <= 1e-9:
            raise RuntimeError("REMOTE_PROBE: finger-pad span collapsed")
        unit = axis / center_span
        assert self._backend is not None
        sim = self._backend.sim
        side_half_extents: dict[str, float] = {}
        for side, geom_ids in self._fingerpad_geom_ids.items():
            projections = []
            for geom_id in geom_ids:
                rotation = np.asarray(
                    sim.data.geom_xmat[geom_id], dtype=float
                ).reshape(3, 3)
                half_size = np.asarray(
                    sim.model.geom_size[geom_id][:3], dtype=float
                )
                projections.append(
                    float(np.sum(np.abs(unit @ rotation) * half_size))
                )
            side_half_extents[side] = max(projections)
        inner_span = (
            center_span
            - side_half_extents["left"]
            - side_half_extents["right"]
        )
        if not math.isfinite(inner_span):
            raise RuntimeError("REMOTE_PROBE: finger-pad span is non-finite")
        return max(0.0, inner_span)

    def _geom_world_corners(self, geom_id: int) -> np.ndarray:
        """Return one loaded geom's collision vertices in world coordinates."""

        self._require_backend()
        assert self._backend is not None
        sim = self._backend.sim
        selected_id = int(geom_id)
        local_aabb = np.asarray(sim.model.geom_aabb[selected_id], dtype=float)
        if local_aabb.shape != (6,) or not np.isfinite(local_aabb).all():
            raise RuntimeError("loaded geom AABB is unavailable or non-finite")
        rotation = np.asarray(
            sim.data.geom_xmat[selected_id], dtype=float
        ).reshape(3, 3)
        position = np.asarray(
            sim.data.geom_xpos[selected_id], dtype=float
        )
        if int(sim.model.geom_type[selected_id]) == 7:
            mesh_id = int(sim.model.geom_dataid[selected_id])
            start = int(sim.model.mesh_vertadr[mesh_id])
            count = int(sim.model.mesh_vertnum[mesh_id])
            local_vertices = np.asarray(
                sim.model.mesh_vert[start : start + count],
                dtype=float,
            )
            if (
                local_vertices.ndim != 2
                or local_vertices.shape[1] != 3
                or not np.isfinite(local_vertices).all()
            ):
                raise RuntimeError("loaded collision mesh vertices are invalid")
            return position + local_vertices @ rotation.T

        center = position + rotation @ local_aabb[:3]
        half_extents = local_aabb[3:]
        return np.asarray(
            [
                center
                + rotation
                @ np.asarray([x, y, z], dtype=float)
                for x in (-half_extents[0], half_extents[0])
                for y in (-half_extents[1], half_extents[1])
                for z in (-half_extents[2], half_extents[2])
            ],
            dtype=float,
        )

    def _geom_world_collision_elements(
        self,
        geom_id: int,
    ) -> list[np.ndarray]:
        """Return mesh triangles or one primitive box for collision sweeps."""

        self._require_backend()
        assert self._backend is not None
        sim = self._backend.sim
        selected_id = int(geom_id)
        corners = self._geom_world_corners(selected_id)
        if int(sim.model.geom_type[selected_id]) != 7:
            return [corners]
        mesh_id = int(sim.model.geom_dataid[selected_id])
        face_start = int(sim.model.mesh_faceadr[mesh_id])
        face_count = int(sim.model.mesh_facenum[mesh_id])
        faces = np.asarray(
            sim.model.mesh_face[face_start : face_start + face_count],
            dtype=int,
        )
        vertex_start = int(sim.model.mesh_vertadr[mesh_id])
        vertex_count = int(sim.model.mesh_vertnum[mesh_id])
        if faces.size and int(np.max(faces)) >= vertex_count:
            faces = faces - vertex_start
        return [corners[face] for face in faces]

    @staticmethod
    def _convex_hull_xy(points: np.ndarray) -> list[np.ndarray]:
        values = sorted(
            {
                (round(float(point[0]), 12), round(float(point[1]), 12))
                for point in np.asarray(points, dtype=float)
            }
        )
        if len(values) < 3:
            raise RuntimeError("collision geometry has a collapsed XY hull")

        def cross(
            origin: tuple[float, float],
            first: tuple[float, float],
            second: tuple[float, float],
        ) -> float:
            return (
                (first[0] - origin[0]) * (second[1] - origin[1])
                - (first[1] - origin[1]) * (second[0] - origin[0])
            )

        lower: list[tuple[float, float]] = []
        for point in values:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
                lower.pop()
            lower.append(point)
        upper: list[tuple[float, float]] = []
        for point in reversed(values):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
                upper.pop()
            upper.append(point)
        return [
            np.asarray(point, dtype=float)
            for point in lower[:-1] + upper[:-1]
        ]

    @staticmethod
    def _polygon_separation(
        first: list[np.ndarray],
        second: list[np.ndarray],
    ) -> float:
        axes: list[np.ndarray] = []
        for polygon in (first, second):
            for index, point in enumerate(polygon):
                edge = polygon[(index + 1) % len(polygon)] - point
                normal = np.asarray([-edge[1], edge[0]], dtype=float)
                norm = float(np.linalg.norm(normal))
                if norm > 1.0e-12:
                    axes.append(normal / norm)
        separations = []
        for axis in axes:
            first_projection = [float(point @ axis) for point in first]
            second_projection = [float(point @ axis) for point in second]
            separations.append(
                max(
                    min(second_projection) - max(first_projection),
                    min(first_projection) - max(second_projection),
                    0.0,
                )
            )
        return max(separations, default=0.0)

    def _block_full_finger_clearance(
        self,
        obj_id: str,
        grasp_midpoint_xy: np.ndarray,
        closing_yaw: float,
        grasp_extent_m: float,
        pregrasp_span_m: float,
        desired_fingertip_z: float,
    ) -> dict[str, Any]:
        """Check loaded finger bodies over vertical descent and closure."""

        self._require_backend()
        assert self._backend is not None
        midpoint = np.asarray(grasp_midpoint_xy, dtype=float)
        if midpoint.shape != (2,) or not np.isfinite(midpoint).all():
            raise ValueError("full-finger grasp midpoint must be finite XY")
        yaw = float(closing_yaw)
        extent = float(grasp_extent_m)
        span = float(pregrasp_span_m)
        desired_z = float(desired_fingertip_z)
        if not all(
            math.isfinite(value) for value in (yaw, extent, span, desired_z)
        ):
            raise ValueError("full-finger clearance inputs must be finite")

        closing_axis = np.asarray(
            [math.cos(yaw), math.sin(yaw)], dtype=float
        )
        current_midpoint = self._actual_finger_midpoint()
        target_center = self._obj_center_position(
            obj_id,
            float(
                next(
                    obj["spec"]["height"]
                    for obj in self._objects
                    if str(obj["id"]) == str(obj_id)
                )
            ),
        )
        midpoint_offset = midpoint - target_center[:2]
        closing_offset = float(midpoint_offset @ closing_axis)
        half_travel = (span - extent) / 2.0
        closure_travel = {
            "negative": half_travel - closing_offset,
            "positive": half_travel + closing_offset,
        }
        if min(closure_travel.values()) <= 0.0:
            return {
                "clear": False,
                "reason": "no_bilateral_closure_travel",
                "grasp_midpoint_xy": midpoint.tolist(),
                "closing_offset_m": closing_offset,
                "closure_travel_m": closure_travel,
                "colliding_neighbor_ids": [],
                "minimum_neighbor_separation_m": None,
            }

        side_centers = self._fingerpad_side_centers()
        side_sign = {
            side: (
                "negative"
                if float((center[:2] - current_midpoint[:2]) @ closing_axis)
                < 0.0
                else "positive"
            )
            for side, center in side_centers.items()
        }
        translation_xy = midpoint - current_midpoint[:2]
        descent_z = desired_z - float(
            self._actual_fingertip_reference()[2]
        )
        finger_sweeps: list[dict[str, Any]] = []
        for geom_id in sorted(self._backend.vif_fingertip_geom_ids):
            name = str(
                self._backend.sim.model.geom_id2name(geom_id) or ""
            ).lower()
            if "finger1" in name or "l_finger" in name:
                logical_side = side_sign["left"]
            elif "finger2" in name or "r_finger" in name:
                logical_side = side_sign["right"]
            else:
                continue
            direction = 1.0 if logical_side == "negative" else -1.0
            closure_xy = (
                direction * closure_travel[logical_side] * closing_axis
            )
            for element_index, current_corners in enumerate(
                self._geom_world_collision_elements(int(geom_id))
            ):
                start_corners = current_corners.copy()
                start_corners[:, :2] += translation_xy
                final_corners = start_corners.copy()
                final_corners[:, 2] += descent_z
                closed_corners = final_corners.copy()
                closed_corners[:, :2] += closure_xy
                try:
                    polygon = self._convex_hull_xy(
                        np.vstack((start_corners, closed_corners))
                    )
                except RuntimeError:
                    continue
                finger_sweeps.append(
                    {
                        "geom_id": int(geom_id),
                        "geom_name": str(
                            self._backend.sim.model.geom_id2name(geom_id)
                            or ""
                        ),
                        "element_index": element_index,
                        "side": logical_side,
                        "polygon": polygon,
                        "z_low": float(
                            min(
                                np.min(start_corners[:, 2]),
                                np.min(closed_corners[:, 2]),
                            )
                        ),
                        "z_high": float(
                            max(
                                np.max(start_corners[:, 2]),
                                np.max(closed_corners[:, 2]),
                            )
                        ),
                    }
                )

        collisions: set[str] = set()
        separations: list[float] = []
        for geom_id, part_id in sorted(
            self._backend.vif_part_geom_ids.items(),
            key=lambda value: (str(value[1]), int(value[0])),
        ):
            if str(part_id) == str(obj_id):
                continue
            neighbor_corners = self._geom_world_corners(int(geom_id))
            neighbor_polygon = self._convex_hull_xy(neighbor_corners)
            neighbor_z_low = float(np.min(neighbor_corners[:, 2]))
            neighbor_z_high = float(np.max(neighbor_corners[:, 2]))
            for sweep in finger_sweeps:
                xy_separation = self._polygon_separation(
                    sweep["polygon"],
                    neighbor_polygon,
                )
                z_separation = max(
                    neighbor_z_low - float(sweep["z_high"]),
                    float(sweep["z_low"]) - neighbor_z_high,
                    0.0,
                )
                separation = max(xy_separation, z_separation)
                separations.append(separation)
                if separation <= BLOCK_FINGER_BODY_CLEARANCE_M:
                    collisions.add(str(part_id))
        minimum = min(separations, default=math.inf)
        return {
            "clear": not collisions,
            "grasp_midpoint_xy": midpoint.tolist(),
            "target_center_xy": target_center[:2].tolist(),
            "closing_offset_m": closing_offset,
            "closure_travel_m": closure_travel,
            "descent_z_m": descent_z,
            "colliding_neighbor_ids": sorted(collisions),
            "minimum_neighbor_separation_m": (
                None if not math.isfinite(minimum) else minimum
            ),
            "finger_sweeps": [
                {
                    **{
                        key: value
                        for key, value in sweep.items()
                        if key not in ("low", "high")
                    },
                    "polygon_xy": [
                        point.tolist() for point in sweep["polygon"]
                    ],
                    "z_interval_m": [
                        float(sweep["z_low"]),
                        float(sweep["z_high"]),
                    ],
                }
                for sweep in finger_sweeps
            ],
        }

    def _select_block_grasp_midpoint(
        self,
        obj_id: str,
        closing_yaw: float,
        grasp_extent_m: float,
        pregrasp_span_m: float,
        desired_fingertip_z: float,
        requested_midpoint_xy: np.ndarray,
        tangent_extent_m: float,
        *,
        trust_requested: bool = False,
    ) -> dict[str, Any]:
        """Choose a bounded midpoint using the loaded finger-body footprint."""

        target_center = self._obj_center_position(
            obj_id,
            float(
                next(
                    obj["spec"]["height"]
                    for obj in self._objects
                    if str(obj["id"]) == str(obj_id)
                )
            ),
        )[:2]
        del desired_fingertip_z

        def clearance_for(midpoint: np.ndarray) -> dict[str, Any]:
            return block_pregrasp_sweep_clearance(
                self._objects,
                obj_id,
                closing_yaw,
                grasp_extent_m,
                pregrasp_span_m,
                clearance_m=(
                    DEFAULT_PICK_SWEEP_CLEARANCE_M
                    + BLOCK_FINGER_BODY_CLEARANCE_M
                ),
                finger_midpoint_xy=midpoint.tolist(),
                grasp_midpoint_xy=midpoint.tolist(),
                finger_thickness_m=BLOCK_FINGER_BODY_THICKNESS_M,
                finger_width_m=BLOCK_FINGER_BODY_WIDTH_M,
            )

        requested = np.asarray(requested_midpoint_xy, dtype=float)
        pad_clearance = block_pregrasp_sweep_clearance(
            self._objects,
            obj_id,
            closing_yaw,
            grasp_extent_m,
            pregrasp_span_m,
            clearance_m=DEFAULT_PICK_SWEEP_CLEARANCE_M,
            finger_midpoint_xy=requested.tolist(),
            grasp_midpoint_xy=requested.tolist(),
        )
        return {
            "selected": True,
            "grasp_midpoint_xy": requested.tolist(),
            "grasp_midpoint_offset_xy": (
                requested - target_center
            ).tolist(),
            "clearance": pad_clearance,
            "pad_model_clear": bool(pad_clearance["clear"]),
            "candidates_checked": 1,
        }

        if (
            trust_requested
            or float(np.linalg.norm(requested - target_center)) > 1.0e-9
        ):
            clearance = clearance_for(requested)
            return {
                "selected": True,
                "grasp_midpoint_xy": requested.tolist(),
                "grasp_midpoint_offset_xy": (
                    requested - target_center
                ).tolist(),
                "clearance": clearance,
                "coarse_body_model_clear": bool(clearance["clear"]),
                "candidates_checked": 1,
            }

        centered = clearance_for(target_center)
        if bool(centered["clear"]):
            return {
                "selected": True,
                "grasp_midpoint_xy": target_center.tolist(),
                "grasp_midpoint_offset_xy": [0.0, 0.0],
                "clearance": centered,
                "candidates_checked": 1,
            }
        closing_axis = np.asarray(
            [math.cos(closing_yaw), math.sin(closing_yaw)],
            dtype=float,
        )
        tangent_axis = np.asarray(
            [-closing_axis[1], closing_axis[0]],
            dtype=float,
        )
        maximum_closing = (
            DEFAULT_GRASP_SPAN_MARGIN_M / 2.0
            - DEFAULT_PICK_SWEEP_CLEARANCE_M
        )
        maximum_tangent = max(
            0.0,
            min(
                BLOCK_GRASP_MAX_TANGENT_OFFSET_M,
                (
                    float(tangent_extent_m)
                    + DEFAULT_PICK_FINGER_WIDTH_M
                )
                / 2.0
                - BLOCK_GRASP_MIN_TANGENT_OVERLAP_M,
            ),
        )
        closing_steps = int(
            math.floor(maximum_closing / BLOCK_GRASP_OFFSET_STEP_M + 1.0e-9)
        )
        colliding_centers = [
            np.asarray(obj["pose"]["xy"], dtype=float)
            for obj in self._objects
            if str(obj["id"]) in set(centered["colliding_neighbor_ids"])
        ]
        collision_projection = (
            float(
                (
                    np.mean(colliding_centers, axis=0) - target_center
                )
                @ closing_axis
            )
            if colliding_centers
            else 0.0
        )
        if abs(collision_projection) > 1.0e-9:
            away_sign = -1 if collision_projection > 0.0 else 1
            closing_indices = [
                away_sign * index
                for index in range(1, closing_steps + 1)
            ]
        else:
            closing_indices = [
                index
                for magnitude in range(1, closing_steps + 1)
                for index in (-magnitude, magnitude)
            ]
        inner_tangent = max(
            0.0,
            maximum_tangent - 2.0 * BLOCK_GRASP_OFFSET_STEP_M,
        )
        tangent_offsets = sorted({0.0, -inner_tangent, inner_tangent})
        candidates: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
        checked = 1
        for closing_index in closing_indices:
            for tangent_offset in tangent_offsets:
                offset = (
                    closing_index
                    * BLOCK_GRASP_OFFSET_STEP_M
                    * closing_axis
                    + tangent_offset * tangent_axis
                )
                if (
                    float(np.linalg.norm(offset))
                    > MAX_BLOCK_GRASP_MIDPOINT_OFFSET_M + 1.0e-12
                ):
                    continue
                midpoint = target_center + offset
                clearance = clearance_for(midpoint)
                checked += 1
                if not bool(clearance["clear"]):
                    continue
                separation = clearance["minimum_neighbor_separation_m"]
                total_separation = float(
                    clearance["total_neighbor_separation_m"]
                )
                score = (
                    total_separation,
                    (
                        math.inf
                        if separation is None
                        else float(separation)
                    ),
                    -float(np.linalg.norm(offset)),
                    -abs(float(offset @ closing_axis)),
                )
                candidates.append(
                    (
                        score,
                        {
                            "selected": True,
                            "grasp_midpoint_xy": midpoint.tolist(),
                            "grasp_midpoint_offset_xy": offset.tolist(),
                            "clearance": clearance,
                            "candidates_checked": checked,
                        },
                    )
                )
        if not candidates:
            return {
                "selected": False,
                "grasp_midpoint_xy": target_center.tolist(),
                "grasp_midpoint_offset_xy": [0.0, 0.0],
                "clearance": centered,
                "candidates_checked": checked,
            }
        selected = max(candidates, key=lambda value: value[0])[1]
        selected["candidates_checked"] = checked
        return selected

    def _actual_fingertip_reference(self) -> np.ndarray:
        """Return pad-center XY with the loaded distal collision-face Z."""

        assert self._backend is not None
        sim = self._backend.sim
        reference = self._actual_finger_midpoint()
        distal_z: list[float] = []
        for geom_ids in self._fingerpad_geom_ids.values():
            for geom_id in geom_ids:
                rotation = np.asarray(
                    sim.data.geom_xmat[geom_id], dtype=float
                ).reshape(3, 3)
                half_size = np.asarray(
                    sim.model.geom_size[geom_id][:3], dtype=float
                )
                vertical_half_extent = float(
                    np.sum(np.abs(rotation[2, :]) * half_size)
                )
                distal_z.append(
                    float(sim.data.geom_xpos[geom_id][2])
                    - vertical_half_extent
                )
        if not distal_z:
            raise RuntimeError(
                "REMOTE_PROBE: no loaded pad collision face for fingertip Z"
            )
        reference[2] = float(np.mean(distal_z))
        return reference

    def _measure_fingertip_reference_offset(self) -> None:
        """Store distal-tip Z and bilateral pad-center XY in the EEF frame."""

        eef_position = self._eef_pos()
        eef_rotation = self._eef_matrix()
        reference = self._actual_fingertip_reference()
        world_offset = reference - eef_position
        self._fingertip_reference_eef_offset = eef_rotation.T @ world_offset
        if not np.isfinite(self._fingertip_reference_eef_offset).all():
            raise RuntimeError(
                "REMOTE_PROBE: measured finger-to-EEF offset is not finite"
            )
        self._finger_offset_measured = True
        self._api_diagnostics.update(
            {
                "fingertip_reference_eef_offset": (
                    self._fingertip_reference_eef_offset.tolist()
                ),
                "fingertip_reference_minus_eef_world_at_reset": (
                    world_offset.tolist()
                ),
                "fingertip_reference_world_at_reset": reference.tolist(),
                "eef_world_at_finger_measurement": eef_position.tolist(),
            }
        )

    def _computed_fingertip_reference(self) -> np.ndarray:
        """Project the reset-measured offset through the current EEF pose."""

        if not self._finger_offset_measured:
            raise RuntimeError(
                "REMOTE_PROBE: finger-to-EEF offset was not measured at reset"
            )
        return (
            self._eef_pos()
            + self._eef_matrix() @ self._fingertip_reference_eef_offset
        )

    def _eef_target_for_fingertip_reference(
        self, desired_reference: np.ndarray
    ) -> np.ndarray:
        """Solve the EEF target for distal-tip Z and pad-center-line XY."""

        desired = np.asarray(desired_reference, dtype=float)
        if desired.shape != (3,) or not np.isfinite(desired).all():
            raise ValueError(
                "desired fingertip reference must be a finite xyz point"
            )
        if not self._finger_offset_measured:
            raise RuntimeError(
                "REMOTE_PROBE: finger-to-EEF offset was not measured at reset"
            )
        world_offset = (
            self._eef_matrix() @ self._fingertip_reference_eef_offset
        )
        return desired - world_offset

    def _servo_once(
        self,
        target: np.ndarray,
        *,
        record_samples: bool,
        tool_roll_radians: float = 0.0,
    ) -> None:
        """Optionally hold a complete OSC orientation target during motion."""

        orientation_target = self._scripted_orientation_target
        if orientation_target is None:
            super()._servo_once(
                target,
                record_samples=record_samples,
                tool_roll_radians=tool_roll_radians,
            )
            return
        if float(tool_roll_radians) != 0.0:
            raise ValueError(
                "tool roll and a full scripted orientation target are exclusive"
            )

        if self._motion_setpoint is not None:
            action = self._motion_setpoint.oracle_action(target, orientation_target)
            self._set_scripted_aux_action(action)
            self._apply_osc_action(action, record_samples=record_samples)
            return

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
        action[3:6] = orientation_target_action(
            self._eef_matrix(),
            orientation_target,
            self._orientation_output_max,
            max_rotation_step_rad=self.max_yaw_step,
        )
        self._set_scripted_aux_action(action)
        self._apply_osc_action(action, record_samples=record_samples)

    def _move_segment_with_orientation(
        self,
        target: np.ndarray,
        orientation_target: np.ndarray | None,
        **kwargs: Any,
    ) -> None:
        previous = self._scripted_orientation_target
        self._scripted_orientation_target = (
            None
            if orientation_target is None
            else np.asarray(orientation_target, dtype=float).copy()
        )
        try:
            self._move_segment(np.asarray(target, dtype=float), **kwargs)
        finally:
            self._scripted_orientation_target = previous

    def _hold_gripper_with_orientation(
        self,
        steps: int,
        target: np.ndarray,
        orientation_target: np.ndarray | None,
    ) -> None:
        previous = self._scripted_orientation_target
        self._scripted_orientation_target = (
            None
            if orientation_target is None
            else np.asarray(orientation_target, dtype=float).copy()
        )
        try:
            self._hold_gripper(steps, target)
        finally:
            self._scripted_orientation_target = previous

    def _narrow_gripper_with_orientation(
        self,
        requested_span_m: float,
        grasp_extent_m: float,
        target: np.ndarray,
        orientation_target: np.ndarray | None,
    ) -> dict[str, Any]:
        previous = self._scripted_orientation_target
        self._scripted_orientation_target = (
            None
            if orientation_target is None
            else np.asarray(orientation_target, dtype=float).copy()
        )
        try:
            return self._narrow_gripper_to_span(
                requested_span_m,
                grasp_extent_m,
                target,
            )
        finally:
            self._scripted_orientation_target = previous

    def _close_until_stalled_with_orientation(
        self,
        target: np.ndarray,
        orientation_target: np.ndarray | None,
        abort_if: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        previous = self._scripted_orientation_target
        self._scripted_orientation_target = (
            None
            if orientation_target is None
            else np.asarray(orientation_target, dtype=float).copy()
        )
        try:
            return self._close_until_stalled(target, abort_if)
        finally:
            self._scripted_orientation_target = previous

    def _set_scripted_aux_action(self, action: np.ndarray) -> None:
        start, end = self._gripper_action_slice
        if action.shape != (OSC_ACTION_DIM,) or end - start != 1:
            raise RuntimeError(
                "REMOTE_PROBE: scripted Panda action is not OSC(6)+gripper(1)"
            )
        action[start:end] = self._gripper_command

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if isinstance(action, dict) and set(action) == {"osc"}:
            raw_value = action["osc"]
            raw = (
                np.asarray(raw_value, dtype=float)
                if isinstance(raw_value, (list, tuple, np.ndarray))
                else np.asarray([], dtype=float)
            )
            start, end = self._gripper_action_slice
            if raw.shape == (OSC_ACTION_DIM,) and np.isfinite(raw).all():
                self._gripper_command = float(raw[start:end][0])
            self._osc_public_step = True
            try:
                return super().step(action)
            finally:
                self._osc_public_step = False
        self._require_reset()
        clean = validate_pick_place_action(
            action,
            tool_name="gripper",
            allow_pick_plan=self._has_blocks,
            allow_stage=self._has_blocks,
            allow_yaw_reorientation=self._has_blocks,
        )
        info: dict[str, Any] = {}
        if "goto" in clean:
            point = np.asarray(clean["goto"], dtype=float)
            held_before = self._held_obj
            held_is_block = bool(
                held_before is not None
                and next(
                    value
                    for value in self._objects
                    if str(value["id"]) == str(held_before)
                )["spec"].get("kind")
                == "Block"
            )
            travel_z = (
                self._carry_travel_z()
                if self._held_obj is not None
                else self.hover_z
            )
            target = np.asarray(
                [
                    point[0]
                    + (
                        float(self._held_eef_offset_xy[0])
                        if held_is_block
                        and self._preserve_held_block_orientation
                        and self._held_eef_offset_xy is not None
                        else 0.0
                    ),
                    point[1]
                    + (
                        float(self._held_eef_offset_xy[1])
                        if held_is_block
                        and self._preserve_held_block_orientation
                        and self._held_eef_offset_xy is not None
                        else 0.0
                    ),
                    travel_z,
                ],
                dtype=float,
            )
            abort_if = (
                lambda: self._held_obj != held_before
                if held_is_block
                else None
            )
            if (
                held_is_block
                and self._preserve_held_block_orientation
                and self._backend is not None
            ):
                self._move_segment_with_orientation(
                    target,
                    self._eef_matrix().copy(),
                    record_samples=True,
                    abort_if=abort_if,
                )
            else:
                self._move_segment(
                    target,
                    record_samples=True,
                    abort_if=abort_if,
                )
            carry_interrupted = (
                held_is_block
                and held_before is not None
                and self._held_obj != held_before
            )
            self._commanded_tool_xy = (
                self._eef_pos()[:2].copy() if carry_interrupted else point.copy()
            )
            if self._semantic_blocks is not None and not carry_interrupted:
                self._semantic_blocks.step(clean)
            if self._held_obj is not None:
                self._capture_keyframe("carry")
            if carry_interrupted:
                assert held_before is not None
                self._open_after_carry_slip()
                self._settle_dropped_block(
                    held_before,
                    trigger="carry_slip_settle",
                )
                info.setdefault("motion", {}).update(
                    {
                        "success": False,
                        "failure_channel": "slip",
                        "requested_xy": point.tolist(),
                        "stopped_xy": self._commanded_tool_xy.tolist(),
                    }
                )
        elif "pick" in clean:
            info["picked"] = copy.deepcopy(self._pick(clean["pick"]))
        elif "accept_reoriented_yaw" in clean:
            info["accepted_yaw"] = copy.deepcopy(
                self._accept_reoriented_yaw(clean["accept_reoriented_yaw"])
            )
        elif "stage" in clean:
            info["staged"] = copy.deepcopy(self._stage())
        else:
            info["placed"] = copy.deepcopy(self._place(clean["place"]))
        self._tool_xy = self._eef_pos()[:2]
        self._trajectory.actions.append(clean)
        return self.state(), False, info

    def _open_after_carry_slip(self) -> None:
        """Open in place before any recovery traverse toward a dropped part."""

        if self._held_obj is not None:
            raise RuntimeError("carry-slip opening requires an empty gripper")
        current = self._eef_pos()
        self._gripper_command = GRIPPER_OPEN
        self._releasing = True
        try:
            self._hold_gripper(self.open_steps, current)
        finally:
            self._releasing = False

    def _pick(self, pick_value: Any = True) -> dict[str, Any]:
        self._sync_physics_state()
        self._last_close_geometry = None
        self._last_close_stall = None
        self._last_grasp_alignment = None
        target_xy = (
            np.asarray(pick_value["target_xy"], dtype=float)
            if isinstance(pick_value, dict)
            else self._commanded_tool_xy.copy()
        )
        preapproach_xy = (
            np.asarray(pick_value["preapproach_xy"], dtype=float)
            if isinstance(pick_value, dict)
            else target_xy.copy()
        )
        obj_id = nearest_pick_obj(
            self._objects,
            target_xy,
            held_obj=self._held_obj,
            radius=self._grasp_radius,
        )
        if self._held_obj is not None:
            return self._record_pick_place_event(
                "pick",
                None,
                None,
                False,
                {"failure_channel": "already_holding"},
            )

        obj = (
            next(value for value in self._objects if value["id"] == obj_id)
            if obj_id is not None
            else None
        )
        block_pick = bool(
            obj is not None and obj["spec"].get("kind") == "Block"
        )
        plan = (
            grasp_pose_for_object(
                obj["spec"],
                obj["pose"],
                finger_span_m=grasp_planning_finger_span(
                    obj["spec"],
                    self._maximum_finger_span_m,
                ),
            )
            if obj is not None
            else None
        )
        if plan is not None and obj is not None:
            plan = self._apply_case_grasp_center(obj["spec"], obj["pose"], plan)
        ingress_value = (
            copy.deepcopy(pick_value)
            if isinstance(pick_value, dict)
            and "closing_yaw" in pick_value
            else None
        )
        if ingress_value is not None and obj is None:
            return self._record_pick_place_event(
                "pick",
                None,
                None,
                False,
                {
                    "failure_channel": "miss",
                    "safe_ingress_rejected_before_descent": True,
                },
            )
        ingress_geometry: dict[str, Any] | None = None
        ingress_tangent_extent: float | None = None
        if ingress_value is not None and obj is not None:
            if obj["spec"].get("kind") != "Block" or plan is None:
                raise ValueError("safe pick ingress requires a Block target")
            requested_yaw = float(ingress_value["closing_yaw"])
            requested_extent = float(ingress_value["grasp_extent_m"])
            requested_span = float(ingress_value["pregrasp_span_m"])
            requested_midpoint = np.asarray(
                ingress_value.get(
                    "grasp_midpoint_xy",
                    obj["pose"]["xy"],
                ),
                dtype=float,
            )
            obj_xy = np.asarray(obj["pose"]["xy"], dtype=float)
            midpoint_offset = requested_midpoint - obj_xy
            if (
                requested_midpoint.shape != (2,)
                or not np.isfinite(requested_midpoint).all()
                or float(np.linalg.norm(midpoint_offset))
                > MAX_BLOCK_GRASP_MIDPOINT_OFFSET_M + 1.0e-12
            ):
                raise ValueError(
                    "safe pick ingress grasp midpoint exceeds its bounded "
                    "Block-center offset"
                )
            width, depth, _height = block_dimensions(obj["spec"])
            block_yaw = float(obj["pose"].get("yaw", 0.0))
            relative_yaw = antipodal_yaw_error(
                block_yaw,
                requested_yaw,
            )
            projected_extent = (
                abs(math.cos(relative_yaw)) * width
                + abs(math.sin(relative_yaw)) * depth
            )
            tangent_extent = (
                abs(math.sin(relative_yaw)) * width
                + abs(math.cos(relative_yaw)) * depth
            )
            if abs(requested_extent - projected_extent) > 1.0e-9:
                raise ValueError(
                    "safe pick ingress extent is stale for the current Block "
                    "pose and requested jaw axis"
                )
            ingress_tangent_extent = tangent_extent
            closing_axis = np.asarray(
                [math.cos(requested_yaw), math.sin(requested_yaw)],
                dtype=float,
            )
            tangent_axis = np.asarray(
                [-closing_axis[1], closing_axis[0]],
                dtype=float,
            )
            closing_offset = float(midpoint_offset @ closing_axis)
            tangent_offset = float(midpoint_offset @ tangent_axis)
            maximum_closing_offset = max(
                0.0,
                (
                    requested_span - requested_extent
                )
                / 2.0
                - DEFAULT_PICK_SWEEP_CLEARANCE_M,
            )
            maximum_tangent_offset = max(
                0.0,
                min(
                    BLOCK_GRASP_MAX_TANGENT_OFFSET_M,
                    (
                        tangent_extent
                        + DEFAULT_PICK_FINGER_WIDTH_M
                    )
                    / 2.0
                    - BLOCK_GRASP_MIN_TANGENT_OVERLAP_M,
                ),
            )
            if (
                abs(closing_offset) > maximum_closing_offset + 1.0e-12
                or abs(tangent_offset)
                > maximum_tangent_offset + 1.0e-12
            ):
                raise ValueError(
                    "safe pick ingress grasp midpoint leaves insufficient "
                    "bilateral travel or tangent overlap"
                )
            ingress_geometry = pregrasp_closure_geometry(
                requested_extent,
                pregrasp_span_m=requested_span,
                finger_span_m=self._maximum_finger_span_m,
                control_step_m=self._pregrasp_control_step_m,
            )
            if not bool(ingress_geometry["bilateral_contact_feasible"]):
                raise ValueError(
                    "safe pick ingress span cannot achieve bilateral contact"
                )
            plan["nominal_closing_yaw"] = float(plan["closing_yaw"])
            plan["nominal_minor_extent"] = float(plan["minor_extent"])
            plan["closing_yaw"] = requested_yaw
            plan["minor_extent"] = requested_extent
            plan["oblique_ingress"] = bool(
                min(
                    abs(antipodal_yaw_error(requested_yaw, block_yaw)),
                    abs(
                        antipodal_yaw_error(
                            requested_yaw,
                            block_yaw + math.pi / 2.0,
                        )
                    ),
                )
                > 1.0e-6
            )
            plan["xy"] = requested_midpoint.tolist()
            plan["grasp_midpoint_offset_xy"] = midpoint_offset.tolist()
            requested_height_bias = ingress_value.get(
                "grasp_height_bias_m"
            )
            grasp_height_bias = (
                float(requested_height_bias)
                if requested_height_bias is not None
                else (
                    BLOCK_CAP_GRASP_HEIGHT_BIAS_M
                    if obj["spec"].get("role") == "tower_cap"
                    and float(np.linalg.norm(midpoint_offset)) > 1.0e-9
                    else 0.0
                )
            )
            plan["pick_ingress"] = {
                "closing_yaw": requested_yaw,
                "grasp_extent_m": requested_extent,
                "pregrasp_span_m": requested_span,
                "grasp_midpoint_xy": requested_midpoint.tolist(),
                "grasp_midpoint_offset_xy": midpoint_offset.tolist(),
                "grasp_height_bias_m": grasp_height_bias,
                "closure_geometry": copy.deepcopy(ingress_geometry),
            }
        block_closing_yaw_offset = (
            antipodal_yaw_error(
                float(obj["pose"].get("yaw", 0.0)),
                float(plan["closing_yaw"]),
            )
            if block_pick and obj is not None and plan is not None
            else 0.0
        )
        finger_swap = bool(
            ingress_value is not None
            and ingress_value.get("finger_swap", False)
        )
        if plan is not None:
            plan["finger_swap"] = finger_swap
            if isinstance(plan.get("pick_ingress"), dict):
                plan["pick_ingress"]["finger_swap"] = finger_swap
        initial_control_yaw = (
            float(plan["closing_yaw"]) if plan is not None else 0.0
        )
        canonical_obj_direction = bool(
            obj is not None and plan is not None
            and getattr(self, '_case_obj_grasp_axis_direction', "nearest") == "canonical"
            and self._obj_needs_authored_yaw(obj)
        )
        if canonical_obj_direction:
            width, depth, _height = asset_object_dimensions(obj["spec"])
            initial_control_yaw = float(obj["pose"].get("yaw", 0.0)) + (math.pi / 2.0 if width > depth else 0.0)
            plan["closing_yaw"] = initial_control_yaw
            plan["scene_grasp_axis_direction"] = "canonical"
        initial_body_z = (
            self._obj_body_position(obj_id)[2]
            if obj_id is not None
            else TABLE_TOP_Z
        )
        previous_receptacle = (
            next(
                (
                    receptacle_id
                    for receptacle_id, occupant in self._occupancy.items()
                    if occupant == obj_id
                ),
                None,
            )
            if obj_id is not None
            else None
        )
        if plan is not None and not bool(plan.get("graspable", True)):
            return self._record_pick_place_event(
                "pick",
                obj_id,
                previous_receptacle,
                False,
                {
                    "failure_channel": "ungraspable",
                    "grasp_pose": copy.deepcopy(plan),
                },
            )

        self._gripper_command = GRIPPER_OPEN
        hover_xy = preapproach_xy
        hover_target = np.asarray(
            [
                float(hover_xy[0]),
                float(hover_xy[1]),
                self.hover_z,
            ],
            dtype=float,
        )
        self._hold_gripper(self.open_steps, hover_target)
        pregrasp_opening: dict[str, Any] | None = None
        if self._backend is not None and ingress_value is not None:
            required_open_span = float(ingress_value["pregrasp_span_m"])
            measured_open_span = self._fingerpad_inner_span()
            extra_open_steps = 0
            maximum_extra_open_steps = self.open_steps * 4
            while (
                measured_open_span + 1.0e-6 < required_open_span
                and extra_open_steps < maximum_extra_open_steps
            ):
                self._hold_gripper(1, hover_target)
                extra_open_steps += 1
                measured_open_span = self._fingerpad_inner_span()
            pregrasp_opening = {
                "required_span_m": required_open_span,
                "measured_span_m": measured_open_span,
                "base_open_steps": self.open_steps,
                "extra_open_steps": extra_open_steps,
                "maximum_extra_open_steps": maximum_extra_open_steps,
                "reached": bool(
                    measured_open_span + 1.0e-6 >= required_open_span
                ),
            }
        yaw_result: dict[str, Any] | None = None
        preapproach_yaw_result: dict[str, Any] | None = None
        pregrasp_result: dict[str, Any] | None = None
        block_orientation_target: np.ndarray | None = None
        hover_axis_projection: dict[str, Any] | None = None
        measured_axis_fallback = False
        target_hover_rotation_segments: list[
            dict[str, Any] | list[float]
        ] = []
        if plan is not None:
            yaw_kwargs: dict[str, Any] = {
                "angle_proportional_budget": False,
                "maximum_steps": (
                    (
                        BLOCK_PLACE_MAX_YAW_STEPS
                        if finger_swap
                        else BLOCK_PICK_MAX_OBLIQUE_YAW_STEPS
                    )
                    if block_pick
                    else OBJECT_PICK_MAX_YAW_STEPS
                ),
                "tolerance": (
                    min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    )
                    if block_pick
                    else None
                ),
            }
            yaw_kwargs["vertical_tool_axis"] = True
            if canonical_obj_direction:
                # Native opening/hover above the tallest object has already
                # completed; choose the directed empty-jaw branch here, before
                # descent, rather than winding the held object's wrist later.
                yaw_kwargs["preserve_direction"] = True
            yaw_round_results: list[dict[str, Any]] = []
            if block_pick and finger_swap:
                upright_before_swap = self._rotate_to_closing_yaw(
                    self._pad_closing_yaw(),
                    maximum_steps=BLOCK_PLACE_MAX_YAW_STEPS,
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    ),
                    vertical_tool_axis=True,
                )
                directed_swap = self._rotate_tool_yaw_delta(
                    -math.pi,
                    maximum_steps=BLOCK_PLACE_MAX_YAW_STEPS,
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    ),
                )
                yaw_result = self._rotate_to_closing_yaw(
                    initial_control_yaw,
                    maximum_steps=BLOCK_PICK_MAX_YAW_STEPS,
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    ),
                    vertical_tool_axis=True,
                )
                yaw_round_results.extend(
                    (
                        copy.deepcopy(upright_before_swap),
                        copy.deepcopy(directed_swap),
                        copy.deepcopy(yaw_result),
                    )
                )
                yaw_result["finger_swap_phases"] = {
                    "upright_before_swap": copy.deepcopy(
                        upright_before_swap
                    ),
                    "directed_swap": copy.deepcopy(directed_swap),
                }
            else:
                for _ in range(
                    BLOCK_PICK_MAX_OBLIQUE_YAW_ROUNDS
                    if block_pick and plan.get("oblique_ingress", False)
                    else 1
                ):
                    yaw_result = self._rotate_to_closing_yaw(
                        initial_control_yaw,
                        **yaw_kwargs,
                    )
                    yaw_round_results.append(copy.deepcopy(yaw_result))
                    if bool(
                        yaw_result.get(
                            "yaw_converged",
                            yaw_result.get("converged", False),
                        )
                    ):
                        break
            assert yaw_result is not None
            yaw_result["alignment_rounds"] = len(yaw_round_results)
            yaw_result["round_results"] = yaw_round_results
            if (
                (canonical_obj_direction and not bool(yaw_result.get("converged", False)))
                or (block_pick and not bool(yaw_result.get("yaw_converged", yaw_result.get("converged", False))))
            ):
                retreat = self._retreat_failed_pick_before_open()
                return self._record_pick_place_event(
                    "pick",
                    obj_id,
                    previous_receptacle,
                    False,
                    {
                        "failure_channel": "pick_yaw_alignment",
                        "alignment_phase": "preapproach",
                        **({"scene_grasp_axis_direction": "canonical"} if canonical_obj_direction else {}),
                        "grasp_force": self.grasp_force,
                        "grasp_pose": copy.deepcopy(plan),
                        "yaw_alignment": copy.deepcopy(yaw_result),
                        "failed_pick_retreat": retreat,
                    },
                )
            if block_pick:
                block_orientation_target = self._block_orientation_hold_target(
                    initial_control_yaw,
                    yaw_result,
                )
            if ingress_value is not None:
                pregrasp_result = self._narrow_gripper_with_orientation(
                    float(ingress_value["pregrasp_span_m"]),
                    float(ingress_value["grasp_extent_m"]),
                    hover_target,
                    block_orientation_target,
                )
                if pregrasp_opening is not None:
                    pregrasp_result["pregrasp_opening"] = copy.deepcopy(
                        pregrasp_opening
                    )
                if not bool(pregrasp_result["safe_for_descent"]):
                    retreat = self._retreat_failed_pick_before_open()
                    return self._record_pick_place_event(
                        "pick",
                        obj_id,
                        previous_receptacle,
                        False,
                        {
                            "failure_channel": "pregrasp_width",
                            "grasp_force": self.grasp_force,
                            "grasp_pose": copy.deepcopy(plan),
                            "yaw_alignment": copy.deepcopy(yaw_result),
                            "pregrasp": copy.deepcopy(pregrasp_result),
                            "failed_pick_retreat": retreat,
                        },
                    )
                assert obj_id is not None
                assert plan is not None
                assert ingress_tangent_extent is not None
                physical_center = self._obj_center_position(
                    obj_id,
                    float(plan["height"]),
                    local_center=plan.get("center_offset_m"),
                )
                full_finger_selection = self._select_block_grasp_midpoint(
                    obj_id,
                    float(ingress_value["closing_yaw"]),
                    float(ingress_value["grasp_extent_m"]),
                    float(pregrasp_result["achieved_span_m"]),
                    float(
                        physical_center[2]
                        - self.grasp_insertion_margin
                        + (
                            BLOCK_CAP_GRASP_HEIGHT_BIAS_M
                            if ingress_value is None
                            else 0.0
                        )
                    ),
                    np.asarray(plan["xy"], dtype=float),
                    ingress_tangent_extent,
                    trust_requested=bool(
                        plan.get("oblique_ingress", False)
                    ),
                )
                pregrasp_result["full_finger_clearance"] = copy.deepcopy(
                    full_finger_selection
                )
                if not bool(full_finger_selection["selected"]):
                    retreat = self._retreat_failed_pick_before_open()
                    return self._record_pick_place_event(
                        "pick",
                        obj_id,
                        previous_receptacle,
                        False,
                        {
                            "failure_channel": "pregrasp_clearance",
                            "alignment_phase": (
                                "full_finger_pre_descent_preflight"
                            ),
                            "grasp_force": self.grasp_force,
                            "grasp_pose": copy.deepcopy(plan),
                            "yaw_alignment": copy.deepcopy(yaw_result),
                            "pregrasp": copy.deepcopy(pregrasp_result),
                            "failed_pick_retreat": retreat,
                        },
                    )
                plan["xy"] = copy.deepcopy(
                    full_finger_selection["grasp_midpoint_xy"]
                )
                plan["grasp_midpoint_offset_xy"] = copy.deepcopy(
                    full_finger_selection["grasp_midpoint_offset_xy"]
                )
                plan["pick_ingress"]["grasp_midpoint_xy"] = copy.deepcopy(
                    full_finger_selection["grasp_midpoint_xy"]
                )
                plan["pick_ingress"]["grasp_midpoint_offset_xy"] = copy.deepcopy(
                    full_finger_selection["grasp_midpoint_offset_xy"]
                )
            target_hover = np.asarray(
                [float(plan["xy"][0]), float(plan["xy"][1]), self.hover_z],
                dtype=float,
            )
            moved_from_preapproach = (
                float(np.linalg.norm(target_hover - self._eef_pos())) > 1e-9
            )
            hover_position_target = target_hover.copy()
            if moved_from_preapproach:
                self._move_segment_with_orientation(
                    target_hover,
                    block_orientation_target,
                    record_samples=True,
                    settle_steps=0,
                )
            if (
                moved_from_preapproach
                and obj is not None
                and obj["spec"]["kind"] == "Block"
            ):
                # R2's clutter-aware ingress rotates at the open preapproach,
                # then translates to target hover. Cartesian translation can
                # perturb tool roll; on a narrow minor extent, finite-depth
                # pads then pass a corner or make only unilateral contact.
                # Re-measure at target hover, restoring R1's last alignment
                # immediately before the vertical approach.
                preapproach_yaw_result = copy.deepcopy(yaw_result)
                target_hover_tolerance = min(
                    self.yaw_tolerance,
                    BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                )
                target_hover_rotation_position_target = (
                    self._eef_pos().copy()
                )
                target_hover_pivot_xy = (
                    target_hover_rotation_position_target[:2].tolist()
                )
                target_hover_midpoint_xy = (
                    self._actual_finger_midpoint()[:2].tolist()
                )
                if (
                    ingress_value is not None
                    and not bool(plan.get("oblique_ingress", False))
                    and float(
                        np.linalg.norm(
                            np.asarray(
                                plan.get(
                                    "grasp_midpoint_offset_xy",
                                    [0.0, 0.0],
                                ),
                                dtype=float,
                            )
                        )
                    )
                    <= 1.0e-9
                ):
                    assert pregrasp_result is not None
                    target_hover_start_yaw = self._pad_closing_yaw()
                    target_hover_error = antipodal_yaw_error(
                        target_hover_start_yaw,
                        float(plan["closing_yaw"]),
                    )
                    if abs(target_hover_error) > target_hover_tolerance:
                        target_hover_span = self._fingerpad_inner_span()
                        target_hover_nominal_span = float(
                            pregrasp_result["width_acceptance"][
                                "nominal_pregrasp_span_m"
                            ]
                        )
                        self._sync_physics_state()
                        target_hover_preflight = (
                            measured_block_pregrasp_admission(
                                self._objects,
                                str(obj_id),
                                float(plan["closing_yaw"]),
                                float(ingress_value["grasp_extent_m"]),
                                target_hover_span,
                                nominal_pregrasp_span_m=(
                                    target_hover_nominal_span
                                ),
                                rotation_yaw_segments=[
                                    {
                                        "start_yaw": target_hover_start_yaw,
                                        "end_yaw": float(plan["closing_yaw"]),
                                        "rotation_pivot_xy": (
                                            target_hover_pivot_xy
                                        ),
                                        "start_finger_midpoint_xy": (
                                            target_hover_midpoint_xy
                                        ),
                                    }
                                ],
                                finger_midpoint_xy=plan["xy"],
                                grasp_midpoint_xy=plan["xy"],
                            )
                        )
                        pregrasp_result["target_hover_rotation_preflight"] = (
                            copy.deepcopy(target_hover_preflight)
                        )
                        if not bool(target_hover_preflight["safe_for_descent"]):
                            channel = (
                                "pregrasp_width"
                                if not bool(target_hover_preflight["width_safe"])
                                else "pregrasp_clearance"
                            )
                            retreat = self._retreat_failed_pick_before_open()
                            return self._record_pick_place_event(
                                "pick",
                                obj_id,
                                previous_receptacle,
                                False,
                                {
                                    "failure_channel": channel,
                                    "alignment_phase": (
                                        "target_hover_rotation_preflight"
                                    ),
                                    "grasp_force": self.grasp_force,
                                    "grasp_pose": copy.deepcopy(plan),
                                    "yaw_alignment": copy.deepcopy(yaw_result),
                                    "preapproach_yaw_alignment": copy.deepcopy(
                                        preapproach_yaw_result
                                    ),
                                    "pregrasp": copy.deepcopy(pregrasp_result),
                                    "failed_pick_retreat": retreat,
                                },
                            )
                yaw_result = self._rotate_to_closing_yaw(
                    float(plan["closing_yaw"]),
                    angle_proportional_budget=not bool(
                        plan.get("oblique_ingress", False)
                    ),
                    maximum_steps=(
                        BLOCK_PICK_MAX_OBLIQUE_YAW_STEPS
                        if plan.get("oblique_ingress", False)
                        else BLOCK_PICK_MAX_YAW_STEPS
                    ),
                    tolerance=target_hover_tolerance,
                    vertical_tool_axis=True,
                )
                if int(yaw_result.get("steps", 0)) > 0:
                    hover_position_target = (
                        target_hover_rotation_position_target
                    )
                if int(yaw_result.get("steps", 0)) > 0 and all(
                    name in yaw_result for name in ("initial_yaw", "actual_yaw")
                ):
                    target_hover_rotation_segments.append(
                        {
                            "start_yaw": float(yaw_result["initial_yaw"]),
                            "end_yaw": float(yaw_result["actual_yaw"]),
                            "rotation_pivot_xy": target_hover_pivot_xy,
                            "start_finger_midpoint_xy": (
                                target_hover_midpoint_xy
                            ),
                        }
                    )
                if not bool(
                    yaw_result.get(
                        "yaw_converged",
                        yaw_result.get("converged", False),
                    )
                ):
                    retreat = self._retreat_failed_pick_before_open()
                    return self._record_pick_place_event(
                        "pick",
                        obj_id,
                        previous_receptacle,
                        False,
                        {
                            "failure_channel": "pick_yaw_alignment",
                            "alignment_phase": "target_hover",
                            "grasp_force": self.grasp_force,
                            "grasp_pose": copy.deepcopy(plan),
                            "yaw_alignment": copy.deepcopy(yaw_result),
                            "preapproach_yaw_alignment": copy.deepcopy(
                                preapproach_yaw_result
                            ),
                            "pregrasp": copy.deepcopy(pregrasp_result),
                            "failed_pick_retreat": retreat,
                        },
                    )
                block_orientation_target = self._block_orientation_hold_target(
                    float(plan["closing_yaw"]),
                    yaw_result,
                )
            self._commanded_tool_xy = np.asarray(plan["xy"], dtype=float)
        else:
            self._commanded_tool_xy = target_xy.copy()

        obj_center = (
            self._obj_center_position(
                obj_id,
                float(plan["height"]),
                local_center=plan.get("center_offset_m"),
            )
            if obj_id is not None and plan is not None
            else np.asarray(
                [
                    self._commanded_tool_xy[0],
                    self._commanded_tool_xy[1],
                    TABLE_TOP_Z,
                ],
                dtype=float,
            )
        )
        desired_fingertip_reference = obj_center.copy()
        grasp_midpoint_offset_xy = np.asarray(
            plan.get("grasp_midpoint_offset_xy", [0.0, 0.0])
            if plan is not None
            else [0.0, 0.0],
            dtype=float,
        )
        grasp_height_bias = float(
            plan.get("pick_ingress", {}).get("grasp_height_bias_m", 0.0)
            if plan is not None
            else 0.0
        )
        if obj is not None and not block_pick:
            grasp_height_bias += self.obj_grasp_height_bias_m.get(
                str(obj["spec"].get("asset_ref", "")), 0.0
            )
        desired_fingertip_reference[:2] += grasp_midpoint_offset_xy
        desired_fingertip_reference[2] += (
            -self.grasp_insertion_margin + grasp_height_bias
        )
        hover_grasp_alignment: dict[str, Any] | None = None
        pre_descent_yaw_alignment: dict[str, Any] | None = None
        pre_descent_orientation: dict[str, Any] | None = None
        grasp_height_orientation: dict[str, Any] | None = None
        closure_admission: dict[str, Any] | None = None
        if ingress_value is not None:
            assert pregrasp_result is not None
            hover_reference = self._actual_fingertip_reference()
            hover_orientation = self._block_pick_orientation_measurement(
                float(ingress_value["closing_yaw"]),
                block_orientation_target,
            )
            vertical_depth = max(
                0.0,
                float(
                    hover_reference[2] - desired_fingertip_reference[2]
                ),
            )
            projected_descent_shift = tool_axis_descent_xy_shift(
                hover_orientation["tool_axis_world"],
                vertical_depth,
            )
            measured_axis_fallback = not bool(
                hover_orientation["tilt_converged"]
            )
            desired_hover_reference = hover_reference.copy()
            desired_hover_reference[:2] = (
                obj_center[:2]
                + grasp_midpoint_offset_xy
                - projected_descent_shift
                if measured_axis_fallback
                else obj_center[:2] + grasp_midpoint_offset_xy
            )
            hover_axis_projection = {
                "measured_axis_fallback": measured_axis_fallback,
                "tool_axis_world": copy.deepcopy(
                    hover_orientation["tool_axis_world"]
                ),
                "tool_axis_tilt_rad": float(
                    hover_orientation["tool_axis_tilt_rad"]
                ),
                "tool_axis_tilt_deg": float(
                    hover_orientation["tool_axis_tilt_deg"]
                ),
                "vertical_depth_m": vertical_depth,
                "descent_xy_shift_m": projected_descent_shift.tolist(),
                "desired_contact_xy": obj_center[:2].tolist(),
                "projected_hover_midpoint_xy": (
                    desired_hover_reference[:2].tolist()
                ),
            }
            hover_grasp_alignment = self._settle_fingertip_reference(
                desired_hover_reference,
                hover_position_target,
                use_measured_reference=True,
                xy_only=True,
                orientation_target=block_orientation_target,
            )
            pre_descent_orientation = self._block_pick_orientation_measurement(
                float(ingress_value["closing_yaw"]),
                block_orientation_target,
            )
            measured_yaw = float(
                pre_descent_orientation["measured_closing_yaw_rad"]
            )
            yaw_error = abs(
                float(pre_descent_orientation["closing_yaw_error_rad"])
            )
            if (
                yaw_error > BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD
                or not bool(pre_descent_orientation["tilt_converged"])
            ):
                # The XY fingertip settle follows the target-hover roll
                # correction and can perturb orientation. Give this final
                # high-pose phase one bounded full-pose correction while HOLD
                # keeps the accumulated partial-width actuator target.
                pre_descent_span = self._fingerpad_inner_span()
                pre_descent_position_target = self._eef_pos().copy()
                pre_descent_pivot_xy = (
                    pre_descent_position_target[:2].tolist()
                )
                pre_descent_midpoint_xy = (
                    self._actual_finger_midpoint()[:2].tolist()
                )
                pre_descent_nominal_span = float(
                    pregrasp_result["width_acceptance"][
                        "nominal_pregrasp_span_m"
                    ]
                )
                if (
                    not bool(plan.get("oblique_ingress", False))
                    and float(
                        np.linalg.norm(
                            np.asarray(
                                plan.get(
                                    "grasp_midpoint_offset_xy",
                                    [0.0, 0.0],
                                ),
                                dtype=float,
                            )
                        )
                    )
                    <= 1.0e-9
                ):
                    self._sync_physics_state()
                    pre_descent_rotation_preflight = (
                        measured_block_pregrasp_admission(
                            self._objects,
                            str(obj_id),
                            float(ingress_value["closing_yaw"]),
                            float(ingress_value["grasp_extent_m"]),
                            pre_descent_span,
                            nominal_pregrasp_span_m=pre_descent_nominal_span,
                            rotation_yaw_segments=[
                                {
                                    "start_yaw": measured_yaw,
                                    "end_yaw": float(
                                        ingress_value["closing_yaw"]
                                    ),
                                    "rotation_pivot_xy": pre_descent_pivot_xy,
                                    "start_finger_midpoint_xy": (
                                        pre_descent_midpoint_xy
                                    ),
                                }
                            ],
                            finger_midpoint_xy=plan["xy"],
                            grasp_midpoint_xy=plan["xy"],
                        )
                    )
                    pregrasp_result["pre_descent_rotation_preflight"] = (
                        copy.deepcopy(pre_descent_rotation_preflight)
                    )
                    if not bool(
                        pre_descent_rotation_preflight["safe_for_descent"]
                    ):
                        channel = (
                            "pregrasp_width"
                            if not bool(
                                pre_descent_rotation_preflight["width_safe"]
                            )
                            else "pregrasp_clearance"
                        )
                        retreat = self._retreat_failed_pick_before_open()
                        return self._record_pick_place_event(
                            "pick",
                            obj_id,
                            previous_receptacle,
                            False,
                            {
                                "failure_channel": channel,
                                "alignment_phase": (
                                    "pre_descent_rotation_preflight"
                                ),
                                "grasp_force": self.grasp_force,
                                "grasp_pose": copy.deepcopy(plan),
                                "yaw_alignment": copy.deepcopy(yaw_result),
                                "preapproach_yaw_alignment": copy.deepcopy(
                                    preapproach_yaw_result
                                ),
                                "pregrasp": copy.deepcopy(pregrasp_result),
                                "grasp_alignment": copy.deepcopy(
                                    hover_grasp_alignment
                                ),
                                "failed_pick_retreat": retreat,
                            },
                        )
                pre_descent_yaw_alignment = self._rotate_to_closing_yaw(
                    float(ingress_value["closing_yaw"]),
                    angle_proportional_budget=not bool(
                        plan.get("oblique_ingress", False)
                    ),
                    maximum_steps=(
                        BLOCK_PICK_MAX_OBLIQUE_YAW_STEPS
                        if plan.get("oblique_ingress", False)
                        else BLOCK_PICK_MAX_YAW_STEPS
                    ),
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    ),
                    vertical_tool_axis=True,
                )
                if int(pre_descent_yaw_alignment.get("steps", 0)) > 0 and all(
                    name in pre_descent_yaw_alignment
                    for name in ("initial_yaw", "actual_yaw")
                ):
                    target_hover_rotation_segments.append(
                        {
                            "start_yaw": float(
                                pre_descent_yaw_alignment["initial_yaw"]
                            ),
                            "end_yaw": float(
                                pre_descent_yaw_alignment["actual_yaw"]
                            ),
                            "rotation_pivot_xy": pre_descent_pivot_xy,
                            "start_finger_midpoint_xy": (
                                pre_descent_midpoint_xy
                            ),
                        }
                    )
                if not bool(
                    pre_descent_yaw_alignment.get(
                        "yaw_converged",
                        pre_descent_yaw_alignment.get("converged", False),
                    )
                ):
                    retreat = self._retreat_failed_pick_before_open()
                    return self._record_pick_place_event(
                        "pick",
                        obj_id,
                        previous_receptacle,
                        False,
                        {
                            "failure_channel": "pick_yaw_alignment",
                            "alignment_phase": "pre_descent_orientation",
                            "grasp_force": self.grasp_force,
                            "grasp_pose": copy.deepcopy(plan),
                            "yaw_alignment": copy.deepcopy(yaw_result),
                            "preapproach_yaw_alignment": copy.deepcopy(
                                preapproach_yaw_result
                            ),
                            "pregrasp": copy.deepcopy(pregrasp_result),
                            "grasp_alignment": copy.deepcopy(
                                hover_grasp_alignment
                            ),
                            "tool_axis_alignment": copy.deepcopy(
                                pre_descent_yaw_alignment
                            ),
                            "failed_pick_retreat": retreat,
                        },
                    )
                block_orientation_target = self._block_orientation_hold_target(
                    float(ingress_value["closing_yaw"]),
                    pre_descent_yaw_alignment,
                )
                before_final_yaw_alignment = copy.deepcopy(
                    hover_grasp_alignment
                )
                current_reference = self._actual_fingertip_reference()
                pre_descent_orientation = (
                    self._block_pick_orientation_measurement(
                        float(ingress_value["closing_yaw"]),
                        block_orientation_target,
                    )
                )
                vertical_depth = max(
                    0.0,
                    float(
                        current_reference[2]
                        - desired_fingertip_reference[2]
                    ),
                )
                projected_descent_shift = tool_axis_descent_xy_shift(
                    pre_descent_orientation["tool_axis_world"],
                    vertical_depth,
                )
                measured_axis_fallback = not bool(
                    pre_descent_orientation["tilt_converged"]
                )
                desired_hover_reference = current_reference.copy()
                desired_hover_reference[:2] = (
                    obj_center[:2]
                    + grasp_midpoint_offset_xy
                    - projected_descent_shift
                    if measured_axis_fallback
                    else obj_center[:2] + grasp_midpoint_offset_xy
                )
                hover_axis_projection = {
                    "measured_axis_fallback": measured_axis_fallback,
                    "tool_axis_world": copy.deepcopy(
                        pre_descent_orientation["tool_axis_world"]
                    ),
                    "tool_axis_tilt_rad": float(
                        pre_descent_orientation["tool_axis_tilt_rad"]
                    ),
                    "tool_axis_tilt_deg": float(
                        pre_descent_orientation["tool_axis_tilt_deg"]
                    ),
                    "vertical_depth_m": vertical_depth,
                    "descent_xy_shift_m": projected_descent_shift.tolist(),
                    "desired_contact_xy": obj_center[:2].tolist(),
                    "projected_hover_midpoint_xy": (
                        desired_hover_reference[:2].tolist()
                    ),
                }
                hover_grasp_alignment = self._settle_fingertip_reference(
                    desired_hover_reference,
                    pre_descent_position_target,
                    use_measured_reference=True,
                    xy_only=True,
                    orientation_target=block_orientation_target,
                )
                hover_grasp_alignment.update(
                    {
                        "remeasured_after_final_yaw_alignment": True,
                        "before_final_yaw_alignment": (
                            before_final_yaw_alignment
                        ),
                    }
                )
                pre_descent_orientation = (
                    self._block_pick_orientation_measurement(
                        float(ingress_value["closing_yaw"]),
                        block_orientation_target,
                    )
                )
                measured_yaw = float(
                    pre_descent_orientation["measured_closing_yaw_rad"]
                )
                yaw_error = abs(
                    float(pre_descent_orientation["closing_yaw_error_rad"])
                )

            measured_span = self._fingerpad_inner_span()
            measured_midpoint_xy = (
                self._actual_finger_midpoint()[:2].tolist()
            )
            nominal_span = float(
                pregrasp_result["width_acceptance"][
                    "nominal_pregrasp_span_m"
                ]
            )
            self._sync_physics_state()
            measured_admission = measured_block_pregrasp_admission(
                self._objects,
                str(obj_id),
                measured_yaw,
                float(ingress_value["grasp_extent_m"]),
                measured_span,
                nominal_pregrasp_span_m=nominal_span,
                finger_midpoint_xy=measured_midpoint_xy,
                grasp_midpoint_xy=measured_midpoint_xy,
            )
            width_acceptance = measured_admission["width_acceptance"]
            measured_sweep = measured_admission["sweep_clearance"]
            span_safe = bool(measured_admission["width_safe"])
            sweep_safe = bool(measured_admission["sweep_safe"])
            pregrasp_result.update(
                {
                    "pre_descent_span_m": measured_span,
                    "pre_descent_finger_midpoint_xy": measured_midpoint_xy,
                    "pre_descent_span_safe": span_safe,
                    "pre_descent_width_acceptance": width_acceptance,
                    "pre_descent_closing_yaw": measured_yaw,
                    "pre_descent_yaw_error": yaw_error,
                    "pre_descent_yaw_alignment": copy.deepcopy(
                        pre_descent_yaw_alignment
                    ),
                    "pre_descent_tool_orientation": copy.deepcopy(
                        pre_descent_orientation
                    ),
                    "tool_axis_projection": copy.deepcopy(
                        hover_axis_projection
                    ),
                    "measured_sweep_clearance": copy.deepcopy(
                        measured_sweep
                    ),
                    "measured_sweep_safe": sweep_safe,
                    "executed_hover_rotation_segments": copy.deepcopy(
                        target_hover_rotation_segments
                    ),
                    "hover_grasp_alignment": copy.deepcopy(
                        hover_grasp_alignment
                    ),
                }
            )
            hover_safe = bool(hover_grasp_alignment.get("converged", False))
            if (
                not hover_safe
                or not span_safe
                or yaw_error > BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD
            ):
                channel = (
                    "grasp_alignment"
                    if not hover_safe
                    else (
                        "pregrasp_width"
                        if not span_safe
                        else "pick_yaw_alignment"
                    )
                )
                retreat = self._retreat_failed_pick_before_open()
                return self._record_pick_place_event(
                    "pick",
                    obj_id,
                    previous_receptacle,
                    False,
                    {
                        "failure_channel": channel,
                        "alignment_phase": "pre_descent_recheck",
                        "grasp_force": self.grasp_force,
                        "grasp_pose": copy.deepcopy(plan),
                        "yaw_alignment": copy.deepcopy(yaw_result),
                        "preapproach_yaw_alignment": copy.deepcopy(
                            preapproach_yaw_result
                        ),
                        "pregrasp": copy.deepcopy(pregrasp_result),
                        "grasp_alignment": copy.deepcopy(
                            hover_grasp_alignment
                        ),
                        "tool_axis_alignment": copy.deepcopy(
                            pre_descent_orientation
                        ),
                        "failed_pick_retreat": retreat,
                    },
                )
        def current_block_grasp_reference() -> np.ndarray:
            if obj_id is None or plan is None:
                raise RuntimeError("Block grasp reference requires a target plan")
            self._sync_physics_state()
            current_center = self._obj_center_position(
                obj_id,
                float(plan["height"]),
                local_center=plan.get("center_offset_m"),
            )
            current_center[:2] += grasp_midpoint_offset_xy
            current_center[2] += (
                -self.grasp_insertion_margin + grasp_height_bias
            )
            return current_center

        def current_block_closing_yaw() -> float:
            if obj is None:
                raise RuntimeError("Block closing yaw requires a target")
            self._sync_physics_state()
            return (
                float(obj["pose"].get("yaw", 0.0))
                + block_closing_yaw_offset
            )

        if block_pick:
            desired_fingertip_reference = current_block_grasp_reference()
        grasp_target = (
            measured_fingertip_eef_target(
                self._eef_pos(),
                self._actual_fingertip_reference(),
                desired_fingertip_reference,
            )
            if block_pick
            else self._eef_target_for_fingertip_reference(
                desired_fingertip_reference
            )
        )
        foreign_contact_ids: set[str] = set()
        direct_finger_contact_ids: set[str] = set()
        indirect_target_contact_ids: set[str] = set()
        first_foreign_contact_geometry: dict[str, Any] | None = None

        def foreign_contact_abort() -> bool:
            nonlocal first_foreign_contact_geometry
            if not block_pick:
                return False
            direct_finger_contact_ids.update(
                self._foreign_fingertip_contact_ids(obj_id)
            )
            indirect_target_contact_ids.update(
                self._target_neighbor_contact_ids(obj_id)
            )
            foreign_contact_ids.update(direct_finger_contact_ids)
            foreign_contact_ids.update(indirect_target_contact_ids)
            if foreign_contact_ids and first_foreign_contact_geometry is None:
                relevant_contacts = (
                    self._relevant_contacts()
                    if self._backend is not None
                    else []
                )
                direct_contacts = [
                    entry
                    for entry in relevant_contacts
                    if entry.get("part_id") is not None
                    and str(entry["part_id"]) != str(obj_id)
                ]
                first_foreign_contact_geometry = {
                    "eef_xyz": self._eef_pos().tolist(),
                    "finger_midpoint_xyz": (
                        self._actual_finger_midpoint().tolist()
                    ),
                    "finger_span_m": self._fingerpad_inner_span(),
                    "closing_yaw_rad": self._pad_closing_yaw(),
                    "desired_fingertip_reference_xyz": (
                        np.asarray(
                            desired_fingertip_reference,
                            dtype=float,
                        ).tolist()
                    ),
                    "target_center_xyz": (
                        self._obj_center_position(
                            obj_id,
                            float(plan["height"]),
                            local_center=plan.get("center_offset_m"),
                        ).tolist()
                        if obj_id is not None and plan is not None
                        else None
                    ),
                    "direct_contacts": copy.deepcopy(direct_contacts),
                    "indirect_target_contact_ids": sorted(
                        indirect_target_contact_ids
                    ),
                }
            return bool(foreign_contact_ids)

        def finish_foreign_contact_abort(phase: str) -> dict[str, Any]:
            self._gripper_command = GRIPPER_HOLD
            retreat = self._retreat_failed_pick_before_open()
            self._sync_physics_state()
            final_z = (
                self._obj_body_position(obj_id)[2]
                if obj_id is not None
                else initial_body_z
            )
            if obj is not None:
                obj["held"] = False
            self._restore_receptacle_if_contained(obj_id, previous_receptacle)
            if obj_id is not None and obj is not None:
                self._settle_dropped_block(
                    obj_id,
                    trigger="pick_contact_abort_settle",
                )
                self._sync_physics_state()
            distractor_ids = sorted(
                contact_id
                for contact_id in foreign_contact_ids
                if contact_id.startswith("distractor_")
                or bool(
                    next(
                        (
                            candidate["spec"].get("role") == "distractor"
                            for candidate in self._objects
                            if str(candidate["id"]) == contact_id
                        ),
                        False,
                    )
                )
            )
            return self._record_pick_place_event(
                "pick",
                obj_id,
                previous_receptacle,
                False,
                {
                    "failure_channel": "neighbor_contact",
                    "ingress_aborted": True,
                    "ingress_abort_phase": str(phase),
                    "contacted_block_ids": sorted(foreign_contact_ids),
                    "contacted_distractor_ids": distractor_ids,
                    "direct_finger_contact_ids": sorted(
                        direct_finger_contact_ids
                    ),
                    "indirect_target_contact_ids": sorted(
                        indirect_target_contact_ids
                    ),
                    "first_foreign_contact_geometry": copy.deepcopy(
                        first_foreign_contact_geometry
                    ),
                    "bounded_attempt_limit": BLOCK_PICK_ATTEMPT_LIMIT,
                    "lift_delta": float(final_z - initial_body_z),
                    "grasp_force": self.grasp_force,
                    "grasp_pose": copy.deepcopy(plan),
                    "yaw_alignment": copy.deepcopy(yaw_result),
                    "preapproach_yaw_alignment": copy.deepcopy(
                        preapproach_yaw_result
                    ),
                    "pregrasp": copy.deepcopy(pregrasp_result),
                    "close_stall": copy.deepcopy(self._last_close_stall),
                    "close_geometry": copy.deepcopy(
                        self._last_close_geometry
                    ),
                    "grasp_alignment": copy.deepcopy(
                        self._last_grasp_alignment
                    ),
                    "tool_axis_alignment": copy.deepcopy(
                        grasp_height_orientation
                        if grasp_height_orientation is not None
                        else pre_descent_orientation
                    ),
                    "failed_pick_retreat": retreat,
                },
            )

        approach = grasp_target.copy()
        approach[2] += self.approach_clearance
        if (
            ingress_value is not None
            and measured_axis_fallback
            and hover_axis_projection is not None
        ):
            approach_shift = tool_axis_descent_xy_shift(
                hover_axis_projection["tool_axis_world"],
                self.approach_clearance,
            )
            approach[:2] -= approach_shift
            hover_axis_projection["approach_clearance_m"] = (
                self.approach_clearance
            )
            hover_axis_projection["approach_xy_shift_m"] = (
                approach_shift.tolist()
            )
            hover_axis_projection["projected_approach_eef_xy"] = (
                approach[:2].tolist()
            )
        if foreign_contact_abort():
            return finish_foreign_contact_abort("pre_descent")
        self._move_segment_with_orientation(
            approach,
            block_orientation_target,
            record_samples=True,
            settle_steps=0,
            abort_if=foreign_contact_abort,
        )
        if foreign_contact_ids:
            return finish_foreign_contact_abort("approach")
        target = grasp_target
        if block_pick:
            self._move_segment_with_orientation(
                target,
                block_orientation_target,
                record_samples=True,
                settle_steps=DEFAULT_GRASP_SETTLE_STEPS,
                motion_speed=self.lift_speed,
                abort_if=foreign_contact_abort,
            )
        else:
            self._move_segment(
                target,
                record_samples=True,
                settle_steps=0,
            )
        if foreign_contact_ids:
            return finish_foreign_contact_abort("descent")
        self._last_grasp_alignment = self._settle_fingertip_reference(
            desired_fingertip_reference,
            target,
            foreign_contact_abort,
            use_measured_reference=plan is not None,
            orientation_target=block_orientation_target,
            desired_reference_supplier=(
                current_block_grasp_reference if block_pick else None
            ),
        )
        desired_fingertip_reference = np.asarray(
            self._last_grasp_alignment.get(
                "desired_fingertip_reference_xyz",
                desired_fingertip_reference,
            ),
            dtype=float,
        )
        if foreign_contact_ids:
            return finish_foreign_contact_abort("descent_settle")
        if block_pick:
            assert plan is not None
            grasp_height_closing_yaw = current_block_closing_yaw()
            grasp_height_orientation = self._block_pick_orientation_measurement(
                grasp_height_closing_yaw,
                block_orientation_target,
            )
            if (
                not bool(grasp_height_orientation["tilt_converged"])
                or not bool(grasp_height_orientation["yaw_converged"])
            ):
                grasp_height_position_target = self._eef_pos().copy()
                grasp_height_realignment = self._rotate_to_closing_yaw(
                    grasp_height_closing_yaw,
                    angle_proportional_budget=not bool(
                        plan.get("oblique_ingress", False)
                    ),
                    maximum_steps=BLOCK_PICK_MAX_YAW_STEPS,
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    ),
                    vertical_tool_axis=True,
                    abort_if=foreign_contact_abort,
                )
                if foreign_contact_ids:
                    return finish_foreign_contact_abort(
                        "grasp_height_orientation"
                    )
                block_orientation_target = self._block_orientation_hold_target(
                    grasp_height_closing_yaw,
                    grasp_height_realignment,
                )
                before_grasp_height_realignment = copy.deepcopy(
                    self._last_grasp_alignment
                )
                desired_fingertip_reference = (
                    current_block_grasp_reference()
                )
                self._last_grasp_alignment = self._settle_fingertip_reference(
                    desired_fingertip_reference,
                    grasp_height_position_target,
                    foreign_contact_abort,
                    use_measured_reference=True,
                    orientation_target=block_orientation_target,
                    desired_reference_supplier=current_block_grasp_reference,
                )
                desired_fingertip_reference = np.asarray(
                    self._last_grasp_alignment[
                        "desired_fingertip_reference_xyz"
                    ],
                    dtype=float,
                )
                self._last_grasp_alignment.update(
                    {
                        "remeasured_after_grasp_height_orientation": True,
                        "before_grasp_height_orientation": (
                            before_grasp_height_realignment
                        ),
                    }
                )
                if foreign_contact_ids:
                    return finish_foreign_contact_abort(
                        "grasp_height_alignment"
                    )
                grasp_height_orientation = (
                    self._block_pick_orientation_measurement(
                        current_block_closing_yaw(),
                        block_orientation_target,
                    )
                )
                grasp_height_orientation["grasp_height_realignment"] = (
                    copy.deepcopy(grasp_height_realignment)
                )
            measured_axis_fallback = bool(
                ingress_value is not None
                and (
                    measured_axis_fallback
                    or not grasp_height_orientation["tilt_converged"]
                )
            )
            closure_admission = pick_closure_admission(
                self._last_grasp_alignment,
                block_pick=True,
                tool_orientation=grasp_height_orientation,
                measured_axis_fallback=measured_axis_fallback,
            )
            self._last_grasp_alignment.update(
                {
                    "tool_orientation": copy.deepcopy(
                        grasp_height_orientation
                    ),
                    "tool_axis_projection": copy.deepcopy(
                        hover_axis_projection
                    ),
                    "post_descent_closure_admission": copy.deepcopy(
                        closure_admission
                    ),
                }
            )
        else:
            closure_admission = pick_closure_admission(
                self._last_grasp_alignment,
                block_pick=False,
            )
        if not bool(closure_admission["closure_allowed"]):
            retreat = self._retreat_failed_pick_before_open()
            self._sync_physics_state()
            final_z = (
                self._obj_body_position(obj_id)[2]
                if obj_id is not None
                else initial_body_z
            )
            self._restore_receptacle_if_contained(obj_id, previous_receptacle)
            if obj_id is not None and obj is not None:
                self._settle_dropped_block(
                    obj_id,
                    trigger="pick_alignment_abort_settle",
                )
                self._sync_physics_state()
            return self._record_pick_place_event(
                "pick",
                obj_id,
                previous_receptacle,
                False,
                {
                    "failure_channel": str(
                        closure_admission["failure_channel"]
                    ),
                    "alignment_phase": "descent_settle",
                    "lift_delta": float(final_z - initial_body_z),
                    "grasp_force": self.grasp_force,
                    "grasp_pose": copy.deepcopy(plan),
                    "yaw_alignment": copy.deepcopy(yaw_result),
                    "preapproach_yaw_alignment": copy.deepcopy(
                        preapproach_yaw_result
                    ),
                    "pregrasp": copy.deepcopy(pregrasp_result),
                    "grasp_alignment": copy.deepcopy(
                        self._last_grasp_alignment
                    ),
                    "tool_axis_alignment": copy.deepcopy(
                        grasp_height_orientation
                    ),
                    "post_descent_closure_admission": copy.deepcopy(
                        closure_admission
                    ),
                    "failed_pick_retreat": retreat,
                },
            )
        self._capture_keyframe("approach")

        close_target = (
            self._eef_pos().copy()
            if block_pick
            else target
        )
        if block_pick:
            self._last_grasp_alignment["closure_hold_target_xyz"] = (
                close_target.tolist()
            )
        self._gripper_command = GRIPPER_CLOSE
        close_stall = self._close_until_stalled_with_orientation(
            close_target,
            block_orientation_target,
            foreign_contact_abort,
        )
        self._last_close_stall = copy.deepcopy(close_stall)
        if foreign_contact_ids:
            return finish_foreign_contact_abort("closure")
        contact_sides = self._contact_sides(obj_id)
        bilateral = contact_sides == {"1", "2"}
        if obj_id is not None and close_stall["stalled"] and bilateral:
            if previous_receptacle is not None:
                self._occupancy[previous_receptacle] = None
            self._held_obj = obj_id
            self._sync_held_pad_torsion()
            self._missing_contact_steps = 0
            self._held_relative_z = float(
                self._eef_pos()[2] - self._obj_body_position(obj_id)[2]
            )
            self._held_grasp_offset_norm_m = float(
                np.linalg.norm(
                    np.asarray(
                        (
                            plan.get("grasp_midpoint_offset_xy", [0.0, 0.0])
                            if plan is not None
                            else [0.0, 0.0]
                        ),
                        dtype=float,
                    )
                )
            )
            obj["held"] = True
            self._replace_last_diagnostics()
        self._last_close_geometry = self._close_geometry(
            obj_id,
            float(plan["height"]) if plan is not None else None,
            desired_fingertip_reference,
            local_center=(
                plan.get("center_offset_m") if plan is not None else None
            ),
        )
        if self._close_geometry_callback is not None:
            self._close_geometry_callback(
                copy.deepcopy(self._last_close_geometry)
            )
        self._capture_keyframe("close")

        failed_pick_retreat: dict[str, Any] | None = None
        obj_opened_before_retract = False
        if block_pick:
            if self._held_obj is not None:
                lift_start = self._eef_pos().copy()
                retract = lift_start.copy()
                retract[2] = max(
                    float(lift_start[2]), self._carry_travel_z()
                )
                held_before_lift = self._held_obj
                self._move_segment_with_orientation(
                    retract,
                    block_orientation_target,
                    record_samples=True,
                    settle_steps=0,
                    motion_speed=self.lift_speed,
                    abort_if=lambda: self._held_obj != held_before_lift,
                )
                if self._held_obj != held_before_lift:
                    failed_pick_retreat = (
                        self._retreat_failed_pick_before_open()
                    )
            else:
                # Block clutter safety requires a straight-up HOLD retreat
                # before reopening, including finger-stall and unilateral
                # contact failures.
                failed_pick_retreat = self._retreat_failed_pick_before_open()
        else:
            # Asset picks have no Block ingress proof. If a close command does
            # not stall, lifting while still closed can hook an irregular mesh
            # and drag it far from its calibrated grasp point. Preserve the
            # pre-R5 behavior: reopen at contact depth before retracting.
            retract_z = (
                self._carry_travel_z()
                if self._held_obj is not None
                else self.hover_z
            )
            retract = np.asarray(
                [obj_center[0], obj_center[1], retract_z],
                dtype=float,
            )
            if not close_stall["stalled"]:
                self._gripper_command = GRIPPER_OPEN
                self._releasing = True
                try:
                    self._hold_gripper(self.open_steps, target)
                finally:
                    self._releasing = False
                obj_opened_before_retract = True
            self._move_segment(
                retract,
                record_samples=True,
                settle_steps=0,
                motion_speed=self.lift_speed,
            )
        self._sync_physics_state()
        final_body_z = (
            self._obj_body_position(obj_id)[2]
            if obj_id is not None
            else initial_body_z
        )
        lift_delta = float(final_body_z - initial_body_z)
        success = (
            obj_id is not None
            and self._held_obj == obj_id
            and lift_delta >= self.lift_threshold
        )
        if success and obj_id is not None:
            self._held_eef_offset_xy = (
                self._eef_pos()[:2]
                - self._obj_body_position(obj_id)[:2]
            )
        if not success:
            if block_pick and failed_pick_retreat is None:
                failed_pick_retreat = self._retreat_failed_pick_before_open()
            if self._held_obj == obj_id:
                self._held_obj = None
                self._held_relative_z = None
            if not block_pick and not obj_opened_before_retract:
                self._gripper_command = GRIPPER_OPEN
                self._releasing = True
                try:
                    self._hold_gripper(self.open_steps, retract)
                finally:
                    self._releasing = False
            self._sync_physics_state()
            if obj is not None:
                obj["held"] = False
            self._restore_receptacle_if_contained(obj_id, previous_receptacle)
            if obj_id is not None and obj is not None:
                self._settle_dropped_block(
                    obj_id,
                    trigger="failed_pick_settle",
                )
                self._sync_physics_state()
        self._capture_keyframe("lift")

        failure_channel: str | None = None
        if obj_id is None:
            failure_channel = "miss"
        elif not close_stall["stalled"]:
            failure_channel = "finger_stall"
        elif not bilateral:
            failure_channel = "bilateral_contact"
        elif self._held_obj != obj_id:
            failure_channel = "slip"
        elif lift_delta < self.lift_threshold:
            failure_channel = "lift"
        extra: dict[str, Any] = {
            "bilateral_contact": bilateral,
            "contact_sides": sorted(contact_sides),
            "lift_delta": lift_delta,
            "grasp_force": self.grasp_force,
            "grasp_pose": copy.deepcopy(plan),
            "yaw_alignment": copy.deepcopy(yaw_result),
            "preapproach_yaw_alignment": copy.deepcopy(
                preapproach_yaw_result
            ),
            "close_stall": copy.deepcopy(close_stall),
            "close_geometry": copy.deepcopy(self._last_close_geometry),
            "grasp_alignment": copy.deepcopy(self._last_grasp_alignment),
            "tool_axis_alignment": copy.deepcopy(grasp_height_orientation),
            "post_descent_closure_admission": copy.deepcopy(
                closure_admission
            ),
            "pregrasp": copy.deepcopy(pregrasp_result),
            "failed_pick_retreat": copy.deepcopy(failed_pick_retreat),
        }
        if success and obj_id is not None and self._semantic_blocks is not None:
            semantic_extra = self._semantic_pick_at(obj_id)
            if semantic_extra is not None:
                extra.update(semantic_extra)
        if success:
            self._last_dropped_obj_id = None
        if failure_channel is not None:
            extra["failure_channel"] = failure_channel
        return self._record_pick_place_event(
            "pick", obj_id, previous_receptacle, success, extra
        )

    def _semantic_pick_at(
        self,
        obj_id: str,
    ) -> dict[str, Any] | None:
        if self._semantic_blocks is None:
            return None
        # The real bilateral-contact event has already proved the identity.
        # Select that same ID at its logical mirror pose; using the post-shove
        # physical XY for nearest-neighbor semantic selection could pick a
        # distractor in a 20--40 Block scene.
        semantic_state = self._semantic_blocks.state()
        semantic_part = next(
            (
                value
                for value in semantic_state["parts"]
                if str(value["id"]) == obj_id
            ),
            None,
        )
        if semantic_part is None:
            raise RuntimeError(
                f"semantic gripper mirror is missing block {obj_id!r}"
            )
        self._semantic_blocks.step(
            {"goto": list(semantic_part["pose"]["xy"])}
        )
        _state, _done, semantic_info = self._semantic_blocks.step(
            {"pick": True}
        )
        semantic_event = semantic_info["picked"]
        if semantic_event.get("obj_id") != obj_id:
            raise RuntimeError(
                "physical and semantic gripper picks selected different blocks: "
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

    def _accept_reoriented_yaw(self, value: Any) -> dict[str, Any]:
        obj_id, yaw = SpecTabletopEnv._parse_yaw_reorientation_action(value)
        self._sync_physics_state()
        obj = next(
            (entry for entry in self._objects if str(entry["id"]) == obj_id),
            None,
        )
        result: dict[str, Any] = {
            "kind": "accept_reoriented_yaw",
            "obj_id": obj_id,
            "block_id": obj_id,
            "success": False,
            "counts_toward_family": False,
            "yaw": float(yaw),
        }
        if obj is None or obj["spec"].get("kind") != "Block":
            result["failure_channel"] = "missing_block"
            return result
        if self._held_obj != obj_id:
            result["failure_channel"] = "not_holding_target"
            return result
        if self._backend is None:
            obj["pose"]["yaw"] = float(yaw)
        result["actual_yaw_rad"] = float(obj["pose"].get("yaw", yaw))
        if self._semantic_blocks is not None:
            _state, _done, semantic_info = self._semantic_blocks.step(
                {
                    "accept_reoriented_yaw": {
                        "block_id": obj_id,
                        "yaw": float(yaw),
                    }
                }
            )
            result["semantic"] = copy.deepcopy(semantic_info.get("accepted_yaw"))
        result["success"] = True
        return result

    def _release_semantic_block_at(
        self,
        obj_id: str,
        xy: np.ndarray,
    ) -> None:
        """Reconcile the semantic mirror after a real friction-held drop."""

        if self._semantic_blocks is None:
            return
        semantic_state = self._semantic_blocks.state()
        if semantic_state.get("held_obj") != obj_id:
            return
        point = [float(xy[0]), float(xy[1])]
        self._semantic_blocks.step({"goto": point})
        self._semantic_blocks.step({"place": True})

    def _place(self, place_value: Any = True) -> dict[str, Any]:
        obj_id = self._held_obj
        if obj_id is None:
            if place_value is not True:
                raise ValueError("Block placement object requires a held Block")
            dropped_id = self._last_dropped_obj_id
            dropped = (
                next(
                    (
                        value
                        for value in self._objects
                        if str(value["id"]) == dropped_id
                    ),
                    None,
                )
                if dropped_id is not None
                else None
            )
            extra = {"failure_channel": "empty_gripper"}
            if dropped is not None and dropped["spec"]["kind"] == "Block":
                extra["block_id"] = dropped_id
            return self._record_pick_place_event(
                "place", dropped_id, None, False, extra
            )
        obj = next(value for value in self._objects if value["id"] == obj_id)
        if obj["spec"]["kind"] == "Block":
            return self._place_block(obj_id, place_value)
        if place_value is not True:
            raise ValueError("Block placement object requires a held Block")
        target_receptacle = nearest_open_receptacle(
            self._receptacles,
            self._occupancy,
            self._commanded_tool_xy,
        )
        intended_receptacle_id = (
            str(target_receptacle["id"]) if target_receptacle is not None else None
        )
        yaw_goal = self._obj_release_yaw_goal(obj, target_receptacle)
        yaw_feedback: dict[str, Any] = {}
        if yaw_goal is not None:
            yaw_feedback["target_yaw_rad"] = yaw_goal
            yaw_feedback["pre_descent"] = self._correct_release_height_block_yaw(obj_id, yaw_goal)
            if self._held_obj != obj_id:
                return self._record_pick_place_event("place", obj_id, None, False, {
                    "failure_channel": "empty_gripper", "intended_slot_id": intended_receptacle_id,
                    "obj_release_yaw_feedback": yaw_feedback,
                })
        body_position = self._obj_body_position(obj_id)
        relative_z = float(self._eef_pos()[2] - body_position[2])
        support_height = 0.0
        if target_receptacle is not None and self.scene is not None:
            style = self.scene.table.get("receptacle_geometry_style")
            if style is not None:
                support_height = float(target_receptacle.get("z", 0.0)) + receptacle_release_height(style)
        target_eef_z = TABLE_TOP_Z + support_height + self.drop_height + relative_z
        place_xy = self._commanded_tool_xy.copy()
        if self.obj_place_xy_compensation:
            in_hand = self._eef_pos()[:2] - body_position[:2]
            norm = float(np.linalg.norm(in_hand))
            if norm > OBJECT_PLACE_MAX_XY_COMPENSATION_M:
                in_hand *= OBJECT_PLACE_MAX_XY_COMPENSATION_M / norm
            place_xy = place_xy + in_hand
        target = np.asarray(
            [
                place_xy[0],
                place_xy[1],
                target_eef_z,
            ],
            dtype=float,
        )
        retract = np.asarray(
            [
                place_xy[0],
                place_xy[1],
                self.hover_z,
            ],
            dtype=float,
        )
        place_motion_speed = getattr(self, "_case_place_motion_speed", None)
        place_motion_options = {} if place_motion_speed is None else {"motion_speed": place_motion_speed}
        self._move_segment(target, record_samples=True, settle_steps=0,
                           **place_motion_options)
        if yaw_goal is not None and self._held_obj == obj_id:
            yaw_feedback["release_height"] = self._correct_release_height_block_yaw(obj_id, yaw_goal)
        # _after_osc_step may clear _held_obj on contact loss during descent.
        if self._held_obj != obj_id:
            self._capture_keyframe("place")
            self._gripper_command = GRIPPER_OPEN
            self._releasing = False
            self._held_relative_z = None
            self._missing_contact_steps = 0
            obj["held"] = False
            self._move_segment(retract, record_samples=True, settle_steps=0,
                               **place_motion_options)
            self._sync_physics_state()
            self._capture_keyframe("retract")
            return self._record_pick_place_event(
                "place",
                obj_id,
                None,
                False,
                {
                    "failure_channel": "empty_gripper",
                    "intended_slot_id": intended_receptacle_id,
                    "slipped_during_descent": True,
                    **({"obj_release_yaw_feedback": yaw_feedback} if yaw_goal is not None else {}),
                },
            )
        self._capture_keyframe("place")

        self._releasing = True
        self._sync_held_pad_torsion()
        self._gripper_command = GRIPPER_OPEN
        self._hold_gripper(self.open_steps, target)
        self._held_obj = None
        self._held_relative_z = None
        self._missing_contact_steps = 0
        obj["held"] = False
        self._last_dropped_obj_id = None
        self._replace_last_diagnostics()
        self._releasing = False

        self._move_segment(retract, record_samples=True, settle_steps=0,
                           **place_motion_options)
        for _ in range(self.drop_settle_steps):
            self._servo_once(retract, record_samples=True)
        rest_completion = self._settle_organize_rest(retract)
        self._sync_physics_state()
        self._capture_keyframe("retract")

        measurement = measure_released_receptacle_assignment(
            receptacles=self._receptacles,
            occupancy=self._occupancy,
            release_xy=self._commanded_tool_xy,
            actual_xy=obj["xy"],
            target_receptacle=target_receptacle,
        )
        receptacle_id = measurement.pop("receptacle_id")
        success = bool(measurement.pop("success"))
        if rest_completion is not None:
            measurement["organize_rest_completion"] = rest_completion
        if yaw_goal is not None:
            actual_yaw = float(obj["pose"].get("yaw", 0.0))
            error = _wrapped_yaw_error(actual_yaw, yaw_goal)
            yaw_feedback["settled_yaw_rad"] = actual_yaw
            yaw_feedback["settled_yaw_error_rad"] = error
            yaw_feedback["family_yaw_tolerance_rad"] = self._case_obj_yaw_tolerance
            measurement["obj_release_yaw_feedback"] = yaw_feedback
            if error > self._case_obj_yaw_tolerance:
                success = False
                measurement["failure_channel"] = "yaw_misaligned"
        if receptacle_id is not None:
            self._occupancy[str(receptacle_id)] = obj_id
        return self._record_pick_place_event(
            "place", obj_id, receptacle_id, success, measurement
        )

    def _settle_organize_rest(self, target: np.ndarray) -> dict[str, Any] | None:
        """Complete scripted organize release with the shared terminal rest rule.

        Every extra tick is real recorded control. Exhausting the fixed budget
        preserves the failing state and receipt; it never changes scoring or
        retries a grasp. Raw OSC and other families retain their own paths.
        """
        if self.scene is None or self.scene.table.get("family") != "organize":
            return None
        from vifbench.envs.robot_pick_place import legacy_token_resting_on_table as resting_on_table

        start_time = float(self._sim_time)
        maximum_steps = int(math.ceil(2.0 / self.dt))
        steps = 0
        while True:
            self._sync_physics_state()
            unrested = [str(obj["id"]) for obj in self._objects
                        if not resting_on_table(obj, self._held_obj)]
            if not unrested or steps >= maximum_steps:
                return {
                    "control_steps": steps,
                    "elapsed_s": float(self._sim_time) - start_time,
                    "budget_s": 2.0,
                    "max_control_steps": maximum_steps,
                    "rested": not unrested,
                    "unrested_tokens": unrested,
                }
            self._servo_once(target, record_samples=True)
            steps += 1

    def _stage(self) -> dict[str, Any]:
        """Set a held Block down as observable rework, not a family release."""

        obj_id = self._held_obj
        if obj_id is None:
            return self._record_pick_place_event(
                "stage",
                None,
                None,
                False,
                {"failure_channel": "empty_gripper"},
            )
        obj = next(value for value in self._objects if value["id"] == obj_id)
        if obj["spec"]["kind"] != "Block":
            raise ValueError("stage action requires a held Block")
        return self._place_block(
            obj_id,
            True,
            event_kind="stage",
        )

    def _place_block(
        self,
        obj_id: str,
        place_value: Any,
        *,
        event_kind: str = "place",
    ) -> dict[str, Any]:
        """Place a friction-held prism using the shared semantic block mirror."""

        if event_kind not in ("place", "stage"):
            raise ValueError("block release event must be place or stage")
        if self._semantic_blocks is None:
            raise RuntimeError("block placement requires the semantic block mirror")
        semantic_probe = copy.deepcopy(self._semantic_blocks)
        _semantic_state, _done, semantic_info = semantic_probe.step(
            (
                {"stage": True}
                if event_kind == "stage"
                else {"place": place_value}
            )
        )
        semantic_event = semantic_info[
            "staged" if event_kind == "stage" else "placed"
        ]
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
            extra.update(
                {
                    "failure_channel": "unreachable",
                    "stack_height_cap": BLOCK_STACK_HEIGHT_CAP,
                }
            )
            return self._record_pick_place_event(
                event_kind, obj_id, None, False, extra
            )
        release_xy = np.asarray(release_pose["xy"], dtype=float)
        release_z = float(release_pose["z"])
        release_yaw = float(release_pose.get("yaw", 0.0))
        if (
            release_xy.shape != (2,)
            or not np.isfinite(release_xy).all()
            or not math.isfinite(release_z)
            or not math.isfinite(release_yaw)
        ):
            raise RuntimeError("semantic block release pose must be finite")
        if semantic_event.get("receptacle_id") is not None:
            extra["semantic_slot_release_xy"] = release_xy.tolist()
            if (
                obj_id == "shore"
                and str(semantic_event.get("receptacle_id")) == "shore_parking"
            ):
                release_xy[0] += BLOCK_SHORE_PARKING_RELEASE_OFFSET_X_M
                extra["physical_shore_parking_release_offset_x_m"] = (
                    BLOCK_SHORE_PARKING_RELEASE_OFFSET_X_M
                )
            else:
                release_xy = self._commanded_tool_xy.copy()
                extra["physical_slot_release_uses_commanded_xy"] = True
        extra["stack_height_cap"] = BLOCK_STACK_HEIGHT_CAP
        if release_z > BLOCK_STACK_HEIGHT_CAP:
            extra.update(
                {
                    "failure_channel": "unreachable",
                    "requested_release_z": release_z,
                }
            )
            return self._record_pick_place_event(
                event_kind,
                obj_id,
                semantic_event.get("receptacle_id"),
                False,
                extra,
            )

        obj = next(value for value in self._objects if value["id"] == obj_id)
        release_plan = grasp_pose_for_object(obj["spec"], release_pose)
        preserve_shore_parking_orientation = bool(
            event_kind == "place"
            and obj["spec"].get("role") == "temporary_shore"
            and str(semantic_event.get("receptacle_id")) == "shore_parking"
        )
        place_tilt_tolerance = BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD
        extra["place_tool_axis_tilt_tolerance_rad"] = place_tilt_tolerance
        place_orientation_target: np.ndarray | None = None
        place_tool_axis_alignment: dict[str, Any] | None = None
        if event_kind == "stage" or preserve_shore_parking_orientation:
            # A stage is the escape path for an unstable rotational grasp.
            # Preserve the realized orientation for the table set-down; do
            # not apply the target-yaw rotation that just failed its interlock.
            yaw_result = {
                "skipped": True,
                "reason": (
                    "staged_set_down"
                    if event_kind == "stage"
                    else "shore_parking_set_down"
                ),
            }
            if self._backend is not None:
                place_orientation_target = self._eef_matrix().copy()
            extra[
                (
                    "stage_orientation_preserved"
                    if event_kind == "stage"
                    else "shore_parking_orientation_preserved"
                )
            ] = True
        else:
            self._sync_physics_state()
            measured_block_yaw = float(obj["pose"].get("yaw", 0.0))
            compensation = self._place_yaw_compensation_plan(
                measured_block_yaw,
                release_yaw,
            )
            compensation["nominal_target_closing_yaw_rad"] = float(
                release_plan["closing_yaw"]
            )
            extra["place_yaw_compensation"] = copy.deepcopy(compensation)
            if not bool(compensation["expressible"]):
                measured_error = _wrapped_yaw_error(
                    measured_block_yaw,
                    release_yaw,
                )
                # The coarse rotation is only a clearance aid. Descent changes
                # the measured joint state, so a high-pose wrist projection
                # cannot preempt the authoritative fresh release-height plan.
                yaw_result = {
                    "skipped": True,
                    "reason": "coarse_compensation_unreachable",
                    "converged": False,
                    "physical_yaw_error_rad": measured_error,
                }
                place_tool_axis_alignment = self._rotate_to_closing_yaw(
                    self._pad_closing_yaw(),
                    maximum_steps=BLOCK_PLACE_MAX_YAW_STEPS,
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                    ),
                    tilt_tolerance=place_tilt_tolerance,
                    vertical_tool_axis=True,
                )
            else:
                yaw_result = self._rotate_to_closing_yaw(
                    float(compensation["commanded_closing_yaw_rad"]),
                    maximum_steps=BLOCK_PLACE_MAX_YAW_STEPS,
                    tolerance=min(
                        self.yaw_tolerance,
                        BLOCK_SEMANTIC_YAW_TOLERANCE_RAD / 3.0,
                    ),
                    tilt_tolerance=place_tilt_tolerance,
                    vertical_tool_axis=True,
                )
                place_tool_axis_alignment = copy.deepcopy(yaw_result)
            if (
                place_tool_axis_alignment is not None
                and "tool_orientation" in place_tool_axis_alignment
            ):
                place_orientation_target = self._eef_matrix().copy()
        extra["place_yaw_alignment"] = copy.deepcopy(yaw_result)
        extra["place_tool_axis_alignment"] = copy.deepcopy(
            place_tool_axis_alignment
        )
        if self._held_obj != obj_id:
            return self._finish_dropped_block_place(
                obj_id,
                extra,
                event_kind=event_kind,
            )
        if (
            event_kind == "place"
            and place_tool_axis_alignment is not None
            and not bool(
                place_tool_axis_alignment.get("tilt_converged", False)
            )
        ):
            measured_orientation = place_tool_axis_alignment.get(
                "tool_orientation", {}
            )
            extra.update(
                {
                    "failure_channel": "tool_axis_alignment",
                    "still_holding": True,
                    "alignment_phase": "pre_descent",
                    "tool_axis_tilt_rad": measured_orientation.get(
                        "tool_axis_tilt_rad"
                    ),
                    "tool_axis_tilt_threshold_rad": (
                        BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD
                    ),
                }
            )
            return self._record_pick_place_event(
                "place",
                obj_id,
                semantic_event.get("receptacle_id"),
                False,
                extra,
            )
        if preserve_shore_parking_orientation:
            self._sync_physics_state()
            elevated_body_position = self._obj_body_position(obj_id)
            elevated_target = elevated_body_position.copy()
            elevated_target[:2] = release_xy
            extra["shore_parking_elevated_position_correction"] = (
                self._correct_release_height_block_position(
                    obj_id,
                    elevated_target,
                    place_orientation_target,
                )
            )
            if self._held_obj != obj_id:
                return self._finish_dropped_block_place(
                    obj_id,
                    extra,
                    event_kind=event_kind,
                )
        self._sync_physics_state()
        actual_yaw = float(obj["pose"].get("yaw", 0.0))
        pre_descent_yaw_error = _wrapped_yaw_error(actual_yaw, release_yaw)
        extra.update(
            {
                "pre_descent_physical_yaw_rad": actual_yaw,
                "pre_descent_yaw_error_rad": pre_descent_yaw_error,
            }
        )

        body_position = self._obj_body_position(obj_id)
        eef_offset = self._eef_pos() - body_position
        desired_body_position = np.asarray(
            [
                release_xy[0],
                release_xy[1],
                TABLE_TOP_Z
                + release_z
                + (
                    0.004
                    if preserve_shore_parking_orientation
                    else min(self.drop_height, BLOCK_FINAL_DROP_HEIGHT)
                ),
            ],
            dtype=float,
        )
        target = desired_body_position + eef_offset
        approach = target.copy()
        approach[2] += self.approach_clearance
        carry = approach.copy()
        carry[2] = max(float(carry[2]), self._carry_travel_z())
        for waypoint_index, waypoint in enumerate((carry, approach, target)):
            self._move_segment_with_orientation(
                waypoint,
                place_orientation_target,
                record_samples=True,
                settle_steps=0,
                motion_speed=(self.lift_speed if waypoint_index == 2 else None),
                abort_if=lambda: self._held_obj != obj_id,
            )
            if self._held_obj != obj_id:
                return self._finish_dropped_block_place(
                    obj_id,
                    extra,
                    event_kind=event_kind,
                )
        correction: dict[str, Any] | None = None
        if event_kind == "place" and not preserve_shore_parking_orientation:
            release_height_tool_alignment = self._rotate_to_closing_yaw(
                self._pad_closing_yaw(),
                maximum_steps=BLOCK_PLACE_MAX_YAW_STEPS,
                tolerance=min(
                    self.yaw_tolerance,
                    BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                ),
                tilt_tolerance=place_tilt_tolerance,
                vertical_tool_axis=True,
                abort_if=lambda: self._held_obj != obj_id,
            )
            extra["release_height_tool_axis_alignment"] = copy.deepcopy(
                release_height_tool_alignment
            )
            if self._held_obj != obj_id:
                return self._finish_dropped_block_place(
                    obj_id,
                    extra,
                    event_kind=event_kind,
                )
            correction = self._correct_release_height_block_yaw(
                obj_id,
                release_yaw,
            )
            extra.update(
                {
                    "release_height_yaw_correction": copy.deepcopy(
                        correction
                    ),
                    "release_height_yaw_correction_iterations": int(
                        correction["iteration_count"]
                    ),
                    "release_height_yaw_correction_commands": int(
                        correction["command_count"]
                    ),
                }
            )
            if self._held_obj != obj_id:
                return self._finish_dropped_block_place(
                    obj_id,
                    extra,
                    event_kind=event_kind,
                )
            if (
                "tool_orientation" in release_height_tool_alignment
                or correction.get("tool_orientation") is not None
            ):
                place_orientation_target = self._eef_matrix().copy()
            extra["pre_open_tool_orientation"] = (
                copy.deepcopy(correction["tool_orientation"])
                if correction.get("tool_orientation") is not None
                else self._tool_orientation_measurement(
                    self._pad_closing_yaw(),
                    tilt_tolerance=place_tilt_tolerance,
                    yaw_tolerance=BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD,
                )
            )
        elif preserve_shore_parking_orientation:
            correction = {
                "failure_channel": "yaw_misaligned",
                "iteration_count": 0,
                "command_count": 0,
                "skipped": True,
                "reason": "shore_parking_set_down",
            }
        pre_open_tool_orientation = extra.get("pre_open_tool_orientation")
        if (
            event_kind == "place"
            and isinstance(pre_open_tool_orientation, dict)
            and not bool(pre_open_tool_orientation.get("tilt_converged", False))
        ):
            extra.update(
                {
                    "failure_channel": "tool_axis_alignment",
                    "still_holding": True,
                    "tool_axis_tilt_rad": float(
                        pre_open_tool_orientation["tool_axis_tilt_rad"]
                    ),
                    "tool_axis_tilt_threshold_rad": (
                        place_tilt_tolerance
                    ),
                }
            )
            self._move_segment_with_orientation(
                approach,
                place_orientation_target,
                record_samples=True,
                settle_steps=0,
                abort_if=lambda: self._held_obj != obj_id,
            )
            if self._held_obj != obj_id:
                return self._finish_dropped_block_place(
                    obj_id,
                    extra,
                    event_kind=event_kind,
                )
            extra["retracted_after_pre_open_tool_axis_interlock"] = True
            return self._record_pick_place_event(
                "place",
                obj_id,
                semantic_event.get("receptacle_id"),
                False,
                extra,
            )
        release_position_correction = (
            {
                "iteration_limit": 0,
                "iteration_count": 0,
                "command_count": 0,
                "iterations": [],
                "status": "shore_parking_corrected_aloft",
                "interrupted": False,
            }
            if preserve_shore_parking_orientation
            else self._correct_release_height_block_position(
                obj_id,
                desired_body_position,
                place_orientation_target,
            )
        )
        extra.update(
            {
                "release_height_position_correction": copy.deepcopy(
                    release_position_correction
                ),
                "release_height_position_correction_iterations": int(
                    release_position_correction["iteration_count"]
                ),
                "release_height_position_correction_commands": int(
                    release_position_correction["command_count"]
                ),
            }
        )
        if self._held_obj != obj_id:
            return self._finish_dropped_block_place(
                obj_id,
                extra,
                event_kind=event_kind,
            )
        target = self._eef_pos().copy()
        approach[:2] = target[:2]
        self._sync_physics_state()
        pre_open_yaw = float(obj["pose"].get("yaw", 0.0))
        pre_open_yaw_error = _wrapped_yaw_error(
            pre_open_yaw,
            release_yaw,
        )
        extra.update(
            {
                "pre_open_physical_yaw_rad": pre_open_yaw,
                "pre_open_yaw_error_rad": pre_open_yaw_error,
                "pre_open_yaw_threshold_rad": (
                    BLOCK_PLACE_YAW_TOLERANCE_RAD
                ),
            }
        )
        if (
            event_kind == "place"
            and pre_open_yaw_error > BLOCK_PLACE_YAW_TOLERANCE_RAD
        ):
            assert correction is not None
            extra.update(
                {
                    "failure_channel": str(correction["failure_channel"]),
                    "still_holding": True,
                    "expected_yaw_rad": release_yaw,
                    "physical_yaw_error_rad": pre_open_yaw_error,
                }
            )
            self._move_segment_with_orientation(
                approach,
                place_orientation_target,
                record_samples=True,
                settle_steps=0,
                abort_if=lambda: self._held_obj != obj_id,
            )
            if self._held_obj != obj_id:
                return self._finish_dropped_block_place(
                    obj_id,
                    extra,
                    event_kind=event_kind,
                )
            extra["retracted_after_pre_open_yaw_interlock"] = True
            return self._record_pick_place_event(
                "place",
                obj_id,
                semantic_event.get("receptacle_id"),
                False,
                extra,
            )
        self._capture_keyframe("place")

        self._releasing = True
        self._gripper_command = GRIPPER_OPEN
        release_opening = self._open_block_release_until_clear(
            obj_id,
            target,
            place_orientation_target,
            retract_per_step_m=(
                BLOCK_SHORE_PARKING_RELEASE_LIFT_PER_STEP_M
                if preserve_shore_parking_orientation
                else (
                    0.003
                    if obj["spec"].get("role") == "tower_base"
                    and float(release_z) <= 1.0e-9
                    else 0.0
                )
            ),
        )
        extra["release_opening"] = copy.deepcopy(release_opening)
        self._held_obj = None
        self._held_relative_z = None
        self._preserve_held_block_orientation = False
        self._missing_contact_steps = 0
        obj["held"] = False
        self._semantic_blocks = semantic_probe
        self._occupancy = copy.deepcopy(
            self._semantic_blocks.state()["occupancy"]
        )
        self._replace_last_diagnostics()
        self._releasing = False

        self._move_segment_with_orientation(
            approach,
            place_orientation_target,
            record_samples=True,
            settle_steps=0,
        )
        previous_orientation_target = self._scripted_orientation_target
        self._scripted_orientation_target = place_orientation_target
        try:
            for _ in range(self.drop_settle_steps):
                self._servo_once(approach, record_samples=True)
        finally:
            self._scripted_orientation_target = previous_orientation_target
        self._sync_physics_state()
        self._capture_keyframe("retract")

        expected = np.asarray(
            [release_xy[0], release_xy[1], TABLE_TOP_Z + release_z],
            dtype=float,
        )
        deviation = self._block_settle_deviation(
            obj_id,
            expected,
            expected_yaw=release_yaw,
        )
        release_poses = self._physical_block_release_poses(
            extra.get("release_pose"), deviation
        )
        if (
            event_kind == "stage"
            and obj["spec"].get("role") == "temporary_shore"
            and self._semantic_blocks is not None
        ):
            staged_position = deviation["actual_position"]
            semantic_obj = next(
                value
                for value in self._semantic_blocks._objects
                if str(value["id"]) == obj_id
            )
            semantic_obj["pose"]["xy"] = [
                float(staged_position[0]),
                float(staged_position[1]),
            ]
            semantic_obj["pose"]["z"] = float(
                staged_position[2] - TABLE_TOP_Z
            )
            semantic_obj["pose"]["yaw"] = float(
                deviation["actual_yaw_rad"]
            )
            extra["semantic_stage_pose_synced"] = True
        extra.update(
            {
                **release_poses,
                "released": True,
                "physical_position_error": float(
                    deviation["position_error"]
                ),
                "physical_upright_error_rad": float(
                    deviation["upright_error_rad"]
                ),
                "physical_yaw_error_rad": float(deviation["yaw_error_rad"]),
                "physical_yaw_rad": float(deviation["actual_yaw_rad"]),
                "expected_yaw_rad": release_yaw,
                "physical_yaw_within_support_tolerance": bool(
                    deviation["yaw_error_rad"]
                    <= BLOCK_SEMANTIC_YAW_TOLERANCE_RAD
                ),
            }
        )
        release_yaw_misaligned = (
            event_kind == "place"
            and float(deviation["yaw_error_rad"])
            > BLOCK_PLACE_YAW_TOLERANCE_RAD
        )
        if release_yaw_misaligned:
            extra.update(
                {
                    "failure_channel": "yaw_after_release",
                    "still_holding": False,
                }
            )
        event = self._record_pick_place_event(
            event_kind,
            obj_id,
            semantic_event.get("receptacle_id"),
            not release_yaw_misaligned,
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

    @staticmethod
    def _physical_block_release_poses(
        intended_release_pose: Any,
        deviation: dict[str, Any],
    ) -> dict[str, Any]:
        """Keep intent separately while making public release_pose measured."""

        actual_position = deviation["actual_position"]
        if not isinstance(actual_position, (list, tuple)) or len(actual_position) != 3:
            raise ValueError("actual block release position must contain xyz")
        physical = {
            "xy": [float(actual_position[0]), float(actual_position[1])],
            "z": float(actual_position[2] - TABLE_TOP_Z),
            "yaw": float(deviation["actual_yaw_rad"]),
        }
        return {
            "intended_release_pose": copy.deepcopy(intended_release_pose),
            "release_pose": copy.deepcopy(physical),
            "physical_release_pose": copy.deepcopy(physical),
        }

    def _finish_dropped_block_place(
        self,
        obj_id: str,
        extra: dict[str, Any],
        *,
        event_kind: str = "place",
    ) -> dict[str, Any]:
        """Finish a detected carry/descent slip without hiding the failed event."""

        self._sync_physics_state()
        obj = next(value for value in self._objects if value["id"] == obj_id)
        self._release_semantic_block_at(
            obj_id, np.asarray(obj["pose"]["xy"], dtype=float)
        )
        self._capture_keyframe("place")
        self._gripper_command = GRIPPER_OPEN
        self._releasing = True
        current = self._eef_pos()
        self._hold_gripper(self.open_steps, current)
        self._releasing = False
        self._held_obj = None
        self._held_relative_z = None
        self._preserve_held_block_orientation = False
        self._missing_contact_steps = 0
        obj["held"] = False
        retract = current.copy()
        retract[2] = max(float(retract[2]), float(self.hover_z))
        self._move_segment(retract, record_samples=True, settle_steps=0)
        self._sync_physics_state()
        self._settle_dropped_block(
            obj_id,
            trigger="descent_slip_settle",
        )
        self._capture_keyframe("retract")
        failure = copy.deepcopy(extra)
        failure.update(
            {
                "failure_channel": "empty_gripper",
                "slipped_before_release": True,
                "still_holding": False,
            }
        )
        return self._record_pick_place_event(
            event_kind, obj_id, None, False, failure
        )

    def _settle_dropped_block(self, obj_id: str, *, trigger: str) -> None:
        """Preserve a real drop/topple historically before oracle recovery."""

        obj = next(value for value in self._objects if value["id"] == obj_id)
        if obj["spec"]["kind"] != "Block":
            return
        if any(
            str(event.get("block_id", event.get("obj_id"))) == obj_id
            for event in self._topple_events
        ):
            return
        settle_target = self._eef_pos()
        for _ in range(self.drop_settle_steps):
            self._servo_once(settle_target, record_samples=True)
        self._sync_physics_state()
        actual_position = self._obj_body_position(obj_id)
        actual_yaw = float(obj["pose"].get("yaw", 0.0))
        deviation = self._block_settle_deviation(
            obj_id,
            actual_position,
            expected_yaw=actual_yaw,
        )
        if bool(deviation["toppled"]):
            self._record_topple_event(
                obj_id,
                trigger=trigger,
                trigger_event_index=None,
                deviation=deviation,
            )

    def _block_settle_deviation(
        self,
        obj_id: str,
        expected_position: np.ndarray,
        *,
        expected_yaw: float,
    ) -> dict[str, Any]:
        start, end = self._obj_joint_qpos[obj_id]
        assert self._backend is not None
        pose = np.asarray(
            self._backend.sim.data.qpos[start:end], dtype=float
        )
        actual_position = pose[:3]
        upright_error = _upright_error_from_wxyz(pose[3:7])
        actual_yaw = _yaw_from_wxyz(pose[3:7])
        yaw_error = _wrapped_yaw_error(actual_yaw, expected_yaw)
        position_error = float(
            np.linalg.norm(actual_position - expected_position)
        )
        toppled = (
            position_error > BLOCK_SETTLED_POSITION_TOLERANCE
            or upright_error > BLOCK_SETTLED_UPRIGHT_TOLERANCE_RAD
        )
        return {
            "actual_position": [float(value) for value in actual_position],
            "expected_position": [
                float(value) for value in expected_position
            ],
            "position_error": position_error,
            "upright_error_rad": upright_error,
            "actual_yaw_rad": actual_yaw,
            "expected_yaw_rad": float(expected_yaw),
            "yaw_error_rad": yaw_error,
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
            "yaw_error_rad": float(deviation["yaw_error_rad"]),
            "actual_position": copy.deepcopy(deviation["actual_position"]),
            "expected_position": copy.deepcopy(
                deviation["expected_position"]
            ),
            "index": len(self._trajectory.events),
        }
        self._topple_events.append(copy.deepcopy(event))
        self._trajectory.events.append(copy.deepcopy(event))
        return event

    def _hold_gripper(self, steps: int, target: np.ndarray) -> None:
        for _ in range(int(steps)):
            self._servo_once(np.asarray(target, dtype=float), record_samples=True)

    def _open_block_release_until_clear(
        self,
        obj_id: str,
        target: np.ndarray,
        orientation_target: np.ndarray | None,
        *,
        retract_per_step_m: float = 0.0,
    ) -> dict[str, Any]:
        """Open at release height until both pads physically clear the block."""

        if self._backend is None:
            self._hold_gripper_with_orientation(
                self.open_steps,
                target,
                orientation_target,
            )
            return {
                "steps": self.open_steps,
                "maximum_steps": self.open_steps,
                "measurement_source": "simulator_free_test_fallback",
            }
        obj = next(value for value in self._objects if value["id"] == obj_id)
        width, depth, _height = block_dimensions(obj["spec"])
        block_yaw = float(obj["pose"].get("yaw", 0.0))
        pad_yaw = self._pad_closing_yaw()
        relative_yaw = antipodal_yaw_error(block_yaw, pad_yaw)
        block_extent = (
            abs(math.cos(relative_yaw)) * width
            + abs(math.sin(relative_yaw)) * depth
        )
        required_span = min(
            self._maximum_finger_span_m,
            block_extent + DEFAULT_GRASP_SPAN_MARGIN_M,
        )
        initial_span = self._fingerpad_inner_span()
        initial_contacts = sorted(self._contact_sides(obj_id))
        initial_block_position = self._obj_body_position(obj_id)
        maximum_steps = max(self.open_steps, self.open_steps * 3)
        steps = 0
        final_span = initial_span
        final_contacts = initial_contacts
        for steps in range(1, maximum_steps + 1):
            opening_target = np.asarray(target, dtype=float).copy()
            opening_target[2] += float(retract_per_step_m) * steps
            self._hold_gripper_with_orientation(
                1,
                opening_target,
                orientation_target,
            )
            final_span = self._fingerpad_inner_span()
            final_contacts = sorted(self._contact_sides(obj_id))
            if final_span >= required_span and not final_contacts:
                break
        final_block_position = self._obj_body_position(obj_id)
        return {
            "steps": steps,
            "minimum_steps": 1,
            "maximum_steps": maximum_steps,
            "block_extent_m": block_extent,
            "required_clear_span_m": required_span,
            "initial_span_m": initial_span,
            "final_span_m": final_span,
            "initial_contact_sides": initial_contacts,
            "final_contact_sides": final_contacts,
            "retract_per_step_m": float(retract_per_step_m),
            "initial_block_position": initial_block_position.tolist(),
            "final_block_position": final_block_position.tolist(),
            "block_displacement_during_open_m": float(
                np.linalg.norm(
                    final_block_position - initial_block_position
                )
            ),
            "cleared": bool(
                final_span >= required_span and not final_contacts
            ),
        }

    def _narrow_gripper_to_span(
        self,
        requested_span_m: float,
        grasp_extent_m: float,
        target: np.ndarray,
    ) -> dict[str, Any]:
        """Issue fixed target ticks, HOLD to settle, then measure admission."""

        requested = float(requested_span_m)
        extent = float(grasp_extent_m)
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (requested, extent)
        ):
            raise ValueError("pregrasp span and extent must be finite and positive")
        initial = self._fingerpad_inner_span()
        command_model = pregrasp_command_settle_model(
            requested,
            full_span_m=self._maximum_finger_span_m,
            control_step_m=self._pregrasp_control_step_m,
            max_close_steps=self.close_steps,
        )
        command_ready = bool(command_model["requested_span_reachable"]) and bool(
            command_model["within_command_budget"]
        )
        steps = 0
        if command_ready:
            self._gripper_command = GRIPPER_CLOSE
        for _ in range(
            int(command_model["close_command_ticks"]) if command_ready else 0
        ):
            self._servo_once(np.asarray(target, dtype=float), record_samples=True)
            steps += 1
        self._gripper_command = GRIPPER_HOLD
        # HOLD is a zero binary input: it preserves the accumulated actuator
        # target while the force-limited joints converge toward it.
        self._hold_gripper(DEFAULT_GRASP_SETTLE_STEPS, target)
        achieved = self._fingerpad_inner_span()
        adaptive_close_ticks = 0
        minimum_span = extent + DEFAULT_GRASP_SPAN_MARGIN_M
        fractional_close_fraction = 0.0
        desired_settled_span = (
            extent
            + DEFAULT_GRASP_SPAN_MARGIN_M
            + BLOCK_PREGRASP_MARGIN_RESERVE_M
        )
        remaining_close = achieved - desired_settled_span
        if (
            self._backend is not None
            and self._gripper_model is not None
            and steps < self.close_steps
            and remaining_close > 1.0e-6
        ):
            current_action = np.asarray(
                self._gripper_model.current_action,
                dtype=float,
            ).copy()
            full_step_action = np.asarray(
                self._gripper_model.format_action(
                    np.asarray([GRIPPER_CLOSE], dtype=float)
                ),
                dtype=float,
            ).copy()
            self._gripper_model.current_action = current_action.copy()
            fractional_close_fraction = float(
                np.clip(
                    remaining_close / self._pregrasp_control_step_m,
                    0.0,
                    1.0,
                )
            )
            self._gripper_model.current_action = (
                current_action
                + fractional_close_fraction
                * (full_step_action - current_action)
            )
            self._gripper_command = GRIPPER_HOLD
            self._hold_gripper(DEFAULT_GRASP_SETTLE_STEPS, target)
            achieved = self._fingerpad_inner_span()
            adaptive_close_ticks = int(
                fractional_close_fraction >= 1.0 - 1.0e-12
            )
        planned_geometry = pregrasp_closure_geometry(
            extent,
            finger_span_m=self._maximum_finger_span_m,
            control_step_m=self._pregrasp_control_step_m,
        )
        acceptance = pregrasp_width_acceptance(
            extent,
            achieved,
            nominal_pregrasp_span_m=float(
                planned_geometry["nominal_pregrasp_span_m"]
            ),
        )
        geometry = pregrasp_closure_geometry(
            extent,
            pregrasp_span_m=max(
                min(achieved, self._maximum_finger_span_m),
                1.0e-12,
            ),
            finger_span_m=self._maximum_finger_span_m,
            control_step_m=self._pregrasp_control_step_m,
        )
        reached = command_ready and steps == int(
            command_model["close_command_ticks"]
        )
        safe = (
            reached
            and bool(acceptance["accepted"])
            and bool(geometry["bilateral_contact_feasible"])
        )
        return {
            "requested_span_m": requested,
            "initial_span_m": initial,
            "achieved_span_m": achieved,
            "steps": steps,
            "max_steps": self.close_steps,
            "settle_steps": DEFAULT_GRASP_SETTLE_STEPS,
            "adaptive_close_ticks": adaptive_close_ticks,
            "adaptive_close_minimum_span_m": minimum_span,
            "fractional_close_fraction": fractional_close_fraction,
            "desired_settled_span_m": desired_settled_span,
            "reached": reached,
            "safe_for_descent": safe,
            "command_settle_model": command_model,
            "width_acceptance": acceptance,
            "closure_geometry": geometry,
        }

    def _pick_retreat_z(self) -> float:
        """Return an empty-jaw EEF height with fingertips above current clutter."""

        self._sync_physics_state()
        eef = self._eef_pos()
        fingertip = self._computed_fingertip_reference()
        eef_to_tip = max(0.0, float(eef[2] - fingertip[2]))
        clutter_top = max(
            (
                self._obj_world_top_z(str(obj["id"]))
                for obj in self._objects
            ),
            default=TABLE_TOP_Z,
        )
        return max(
            float(self.hover_z),
            clutter_top + eef_to_tip + self.carry_clearance,
        )

    def _obj_world_top_z(self, obj_id: str) -> float:
        """Return the realized collision-geometry top, including body tilt."""

        if self._backend is None:
            obj = next(value for value in self._objects if value["id"] == obj_id)
            return float(self._obj_body_position(obj_id)[2]) + _part_height(
                obj["spec"]
            )
        sim = self._backend.sim
        geom_ids = [
            int(geom_id)
            for geom_id, part_id in self._backend.vif_part_geom_ids.items()
            if str(part_id) == str(obj_id)
        ]
        if not geom_ids:
            raise RuntimeError(
                f"REMOTE_PROBE: no collision geometry for object {obj_id!r}"
            )
        return max(
            float(sim.data.geom_xpos[geom_id][2])
            + float(
                np.sum(
                    np.abs(
                        np.asarray(
                            sim.data.geom_xmat[geom_id], dtype=float
                        ).reshape(3, 3)[2, :]
                    )
                    * np.asarray(sim.model.geom_size[geom_id][:3], dtype=float)
                )
            )
            for geom_id in geom_ids
        )

    def _retreat_failed_pick_before_open(self) -> dict[str, Any]:
        """Lift at the realized XY above clutter, then and only then reopen."""

        start = self._eef_pos().copy()
        retreat = start.copy()
        retreat[2] = max(float(start[2]), self._pick_retreat_z())
        self._gripper_command = GRIPPER_HOLD
        self._move_segment(
            retreat,
            record_samples=True,
            settle_steps=12,
            motion_speed=self.lift_speed,
        )
        before_open = self._eef_pos().copy()
        correction_steps = 0
        while correction_steps < DEFAULT_GRASP_SETTLE_STEPS and (
            before_open[2] < retreat[2] - self.position_tolerance
            or float(np.linalg.norm(before_open[:2] - start[:2]))
            > self.position_tolerance
        ):
            self._servo_once(retreat, record_samples=True)
            correction_steps += 1
            before_open = self._eef_pos().copy()
        clearance_reached = bool(
            before_open[2] >= retreat[2] - self.position_tolerance
            and float(np.linalg.norm(before_open[:2] - start[:2]))
            <= self.position_tolerance
        )
        if not clearance_reached:
            raise PhysicalActionIncompletableError(
                "failed pick retreat did not reach a straight-up, "
                "clutter-clear pose before reopen"
            )
        self._gripper_command = GRIPPER_OPEN
        self._releasing = True
        try:
            self._hold_gripper(self.open_steps, before_open)
        finally:
            self._releasing = False
        return {
            "start_xyz": start.tolist(),
            "retreat_target_xyz": retreat.tolist(),
            "before_open_xyz": before_open.tolist(),
            "clearance_correction_steps": correction_steps,
            "clearance_reached_before_open": clearance_reached,
            "straight_up_before_open": bool(
                float(np.linalg.norm(before_open[:2] - start[:2]))
                <= self.position_tolerance
                and before_open[2]
                >= retreat[2] - self.position_tolerance
            ),
        }

    def _settle_fingertip_reference(
        self,
        desired_reference: np.ndarray,
        previous_eef_target: np.ndarray,
        abort_if: Callable[[], bool] | None = None,
        *,
        use_measured_reference: bool = False,
        xy_only: bool = False,
        orientation_target: np.ndarray | None = None,
        desired_reference_supplier: Callable[[], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Accumulate measured pad error onto a settled commanded EEF target."""

        desired = np.asarray(desired_reference, dtype=float)
        nominal_target = np.asarray(previous_eef_target, dtype=float)
        if any(value.shape != (3,) for value in (desired, nominal_target)):
            raise ValueError("fingertip settle targets must be xyz vectors")
        if not all(
            np.isfinite(value).all() for value in (desired, nominal_target)
        ):
            raise ValueError("fingertip settle targets must be finite")
        if not use_measured_reference:
            steps = 0
            for steps in range(DEFAULT_GRASP_SETTLE_STEPS + 1):
                error = desired - self._computed_fingertip_reference()
                if (
                    float(np.linalg.norm(error))
                    <= DEFAULT_GRASP_ALIGNMENT_TOLERANCE
                ):
                    break
                if steps == DEFAULT_GRASP_SETTLE_STEPS:
                    break
                self._servo_once(nominal_target, record_samples=True)
                if abort_if is not None and bool(abort_if()):
                    break
            error = desired - self._computed_fingertip_reference()
            return {
                "converged": (
                    float(np.linalg.norm(error))
                    <= DEFAULT_GRASP_ALIGNMENT_TOLERANCE
                ),
                "steps": int(steps),
                "tolerance": DEFAULT_GRASP_ALIGNMENT_TOLERANCE,
                "error_xyz": error.tolist(),
                "error_norm": float(np.linalg.norm(error)),
                "measurement_source": "reset_projected_fingertip_reference",
                "convergence_metric": "projected_fingertip_reference_xyz",
                "aborted": bool(abort_if is not None and abort_if()),
            }

        iterations: list[dict[str, Any]] = []
        aborted = False
        target = nominal_target.copy()
        integral_offset = np.zeros(3, dtype=float)
        previous_error: np.ndarray | None = None
        previous_desired = desired.copy()
        while len(iterations) < MAX_GRASP_ALIGNMENT_CORRECTION_ITERATIONS:
            if desired_reference_supplier is not None:
                desired = np.asarray(
                    desired_reference_supplier(), dtype=float
                )
                if desired.shape != (3,) or not np.isfinite(desired).all():
                    raise ValueError(
                        "supplied fingertip reference must be finite xyz"
                    )
            measured = self._actual_fingertip_reference()
            error = desired - measured
            metric_error = error[:2] if xy_only else error
            if (
                float(np.linalg.norm(metric_error))
                <= DEFAULT_GRASP_ALIGNMENT_TOLERANCE
            ):
                break
            direct_target = measured_fingertip_eef_target(
                self._eef_pos(),
                measured,
                desired,
                xy_only=xy_only,
            )
            correction = error.copy()
            if xy_only:
                correction[2] = 0.0
            else:
                correction[2] = 0.0
            reference_moved = bool(
                np.linalg.norm(desired - previous_desired)
                > DEFAULT_GRASP_ALIGNMENT_TOLERANCE
            )
            if iterations and not reference_moved:
                assert previous_error is not None
                for axis in range(2):
                    if error[axis] * previous_error[axis] < 0.0:
                        integral_offset[axis] = 0.0
                    else:
                        integral_offset[axis] += (
                            GRASP_ALIGNMENT_INTEGRAL_GAIN
                            * correction[axis]
                        )
            unbounded_target = direct_target + integral_offset
            cumulative_offset = unbounded_target - nominal_target
            cumulative_offset_norm = float(np.linalg.norm(cumulative_offset))
            offset_clipped = (
                cumulative_offset_norm
                > MAX_GRASP_ALIGNMENT_TOTAL_OFFSET_M
            )
            if offset_clipped:
                cumulative_offset *= (
                    MAX_GRASP_ALIGNMENT_TOTAL_OFFSET_M
                    / cumulative_offset_norm
                )
            target = nominal_target + cumulative_offset
            if offset_clipped:
                integral_offset = target - direct_target
            iteration = {
                "iteration": len(iterations) + 1,
                "measured_fingertip_reference_xyz": measured.tolist(),
                "error_xyz": error.tolist(),
                "error_norm": float(np.linalg.norm(metric_error)),
                "integral_gain": GRASP_ALIGNMENT_INTEGRAL_GAIN,
                "desired_reference_moved": reference_moved,
                "direct_eef_target_xyz": direct_target.tolist(),
                "integral_offset_xyz": integral_offset.tolist(),
                "unbounded_eef_target_xyz": unbounded_target.tolist(),
                "eef_target_xyz": target.tolist(),
                "cumulative_offset_xyz": cumulative_offset.tolist(),
                "cumulative_offset_norm": float(
                    np.linalg.norm(cumulative_offset)
                ),
                "total_offset_limit_m": (
                    MAX_GRASP_ALIGNMENT_TOTAL_OFFSET_M
                ),
                "total_offset_clipped": offset_clipped,
            }
            iterations.append(iteration)
            previous_error = error.copy()
            previous_desired = desired.copy()
            self._move_segment_with_orientation(
                target,
                orientation_target,
                record_samples=True,
                settle_steps=DEFAULT_GRASP_SETTLE_STEPS,
                abort_if=abort_if,
            )
            if abort_if is not None and bool(abort_if()):
                aborted = True
                break

        if desired_reference_supplier is not None:
            desired = np.asarray(desired_reference_supplier(), dtype=float)
            if desired.shape != (3,) or not np.isfinite(desired).all():
                raise ValueError("supplied fingertip reference must be finite xyz")
        measured = self._actual_fingertip_reference()
        error = desired - measured
        metric_error = error[:2] if xy_only else error
        midpoint_error = desired[:2] - measured[:2]
        nominal_projection = self._computed_fingertip_reference()
        nominal_projection_error = desired - nominal_projection
        return {
            "converged": bool(
                not aborted
                and float(np.linalg.norm(metric_error))
                <= DEFAULT_GRASP_ALIGNMENT_TOLERANCE
            ),
            "steps": len(iterations),
            "iteration_count": len(iterations),
            "iteration_limit": MAX_GRASP_ALIGNMENT_CORRECTION_ITERATIONS,
            "correction_settle_steps": DEFAULT_GRASP_SETTLE_STEPS,
            "integral_gain": GRASP_ALIGNMENT_INTEGRAL_GAIN,
            "iterations": iterations,
            "tolerance": DEFAULT_GRASP_ALIGNMENT_TOLERANCE,
            "error_xyz": error.tolist(),
            "error_norm": float(np.linalg.norm(metric_error)),
            "midpoint_error_xy": midpoint_error.tolist(),
            "midpoint_error_norm": float(np.linalg.norm(midpoint_error)),
            "measured_fingertip_reference_xyz": measured.tolist(),
            "desired_fingertip_reference_xyz": desired.tolist(),
            "nominal_eef_target_xyz": nominal_target.tolist(),
            "final_eef_target_xyz": target.tolist(),
            "total_offset_limit_m": MAX_GRASP_ALIGNMENT_TOTAL_OFFSET_M,
            "total_offset_clipped": any(
                bool(iteration["total_offset_clipped"])
                for iteration in iterations
            ),
            "nominal_projection_error_xyz": (
                nominal_projection_error.tolist()
            ),
            "measurement_source": (
                "actual_fingerpad_midpoint_xy_and_distal_face_z"
            ),
            "convergence_metric": (
                "measured_finger_midpoint_xy"
                if xy_only
                else "measured_fingertip_reference_xyz"
            ),
            "orientation_target_commanded": orientation_target is not None,
            "aborted": aborted,
        }

    def _close_until_stalled(
        self,
        target: np.ndarray,
        abort_if: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Hold Panda's +1 close command until both finger joints stop."""

        previous = self._gripper_qpos()
        if previous.size != 2 or not np.isfinite(previous).all():
            raise RuntimeError(
                "REMOTE_PROBE: expected two finite Panda finger joint positions"
            )
        consecutive = 0
        stalled = False
        joint_delta = math.inf
        steps_taken = 0
        for steps_taken in range(1, self.close_steps + 1):
            self._servo_once(
                np.asarray(target, dtype=float), record_samples=True
            )
            if abort_if is not None and bool(abort_if()):
                break
            current = self._gripper_qpos()
            if current.shape != previous.shape or not np.isfinite(current).all():
                raise RuntimeError(
                    "REMOTE_PROBE: Panda finger qpos changed shape while closing"
                )
            joint_delta = float(np.max(np.abs(current - previous)))
            previous = current
            if (
                steps_taken >= self._minimum_close_steps
                and joint_delta <= self.stall_tolerance
            ):
                consecutive += 1
            else:
                consecutive = 0
            if consecutive >= self.stall_debounce_steps:
                stalled = True
                break
        return {
            "stalled": stalled,
            "steps": int(steps_taken),
            "max_steps": self.close_steps,
            "minimum_command_steps": self._minimum_close_steps,
            "stall_debounce_steps": self.stall_debounce_steps,
            "stall_tolerance": self.stall_tolerance,
            "final_joint_delta": float(joint_delta),
            "final_qpos": previous.tolist(),
            "aborted": bool(abort_if is not None and abort_if()),
        }

    def _obj_center_position(
        self,
        obj_id: str,
        obj_height: float,
        *,
        local_center: list[float] | tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Return the physical object center, including any body tilt."""

        height = float(obj_height)
        if not math.isfinite(height) or height <= 0.0:
            raise ValueError("object height must be finite and positive")
        assert self._backend is not None
        sim = self._backend.sim
        body_id = self._obj_body_ids[obj_id]
        body_position = np.asarray(sim.data.xpos[body_id], dtype=float)
        body_rotation = np.asarray(
            sim.data.xmat[body_id], dtype=float
        ).reshape(3, 3)
        offset = np.asarray(
            [0.0, 0.0, height / 2.0]
            if local_center is None
            else local_center,
            dtype=float,
        )
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("local grasp center must contain three finite numbers")
        return body_position + body_rotation @ offset

    def _close_geometry(
        self,
        obj_id: str | None,
        obj_height: float | None,
        desired_fingertip_reference: np.ndarray,
        *,
        local_center: list[float] | tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Snapshot model-derived alignment before any lift motion."""

        eef = self._eef_pos()
        computed_fingertip = self._computed_fingertip_reference()
        actual_fingertip = self._actual_fingertip_reference()
        actual_midpoint = self._actual_finger_midpoint()
        obj_center = (
            self._obj_center_position(
                obj_id, obj_height, local_center=local_center
            )
            if obj_id is not None and obj_height is not None
            else None
        )
        xy_distance = (
            float(np.linalg.norm(actual_midpoint[:2] - obj_center[:2]))
            if obj_center is not None
            else None
        )
        finger_qpos = self._gripper_qpos()
        return {
            "eef_z": float(eef[2]),
            "computed_fingertip_z": float(computed_fingertip[2]),
            "actual_fingertip_z": float(actual_fingertip[2]),
            "token_center_z": (
                float(obj_center[2]) if obj_center is not None else None
            ),
            "finger_midpoint_token_xy_distance": xy_distance,
            # Panda's two slide joints use opposite signs, so their physical
            # aperture is the joint-position range rather than their sum.
            "finger_gap": float(np.max(finger_qpos) - np.min(finger_qpos)),
            "finger_qpos": finger_qpos.tolist(),
            "computed_fingertip_reference_xyz": computed_fingertip.tolist(),
            "actual_fingertip_reference_xyz": actual_fingertip.tolist(),
            "actual_finger_midpoint_xyz": actual_midpoint.tolist(),
            "token_center_xyz": (
                obj_center.tolist() if obj_center is not None else None
            ),
            "desired_fingertip_reference_xyz": np.asarray(
                desired_fingertip_reference, dtype=float
            ).tolist(),
            "model_projection_error": float(
                np.linalg.norm(computed_fingertip - actual_fingertip)
            ),
            "grasp_insertion_margin": self.grasp_insertion_margin,
        }

    def _pad_closing_yaw(self) -> float:
        assert self._backend is not None
        sim = self._backend.sim
        centers = {
            side: np.mean(
                [
                    np.asarray(sim.data.geom_xpos[index][:2], dtype=float)
                    for index in geom_ids
                ],
                axis=0,
            )
            for side, geom_ids in self._fingerpad_geom_ids.items()
        }
        axis = centers["right"] - centers["left"]
        if float(np.linalg.norm(axis)) <= 1e-6:
            raise RuntimeError("REMOTE_PROBE: finger-pad closing axis collapsed")
        return math.atan2(float(axis[1]), float(axis[0]))

    def _wrist_joint_state(self) -> tuple[float, float, float]:
        """Return measured last-arm-joint angle and hard limits."""

        self._require_backend()
        assert self._backend is not None
        robot = self._backend.robots[0]
        joint_name: str | None = None
        for owner in (robot, getattr(robot, "robot_model", None)):
            if owner is None:
                continue
            for attribute in ("robot_joints", "joint_names", "joints"):
                names = getattr(owner, attribute, None)
                if names:
                    joint_name = str(list(names)[-1])
                    break
            if joint_name is not None:
                break
        if joint_name is None:
            raise RuntimeError("active gripper robot exposes no wrist joint name")
        sim = self._backend.sim
        joint_id = int(sim.model.joint_name2id(joint_name))
        qpos_index = int(sim.model.jnt_qposadr[joint_id])
        current = float(np.asarray(sim.data.qpos, dtype=float)[qpos_index])
        lower, upper = (
            float(value)
            for value in np.asarray(sim.model.jnt_range[joint_id], dtype=float)
        )
        if not all(math.isfinite(value) for value in (current, lower, upper)):
            raise RuntimeError("active gripper wrist state is non-finite")
        if lower >= upper:
            raise RuntimeError("active gripper wrist joint has no finite hard range")
        return current, lower, upper

    def _place_yaw_compensation_plan(
        self,
        measured_block_yaw: float,
        target_block_yaw: float,
    ) -> dict[str, Any]:
        """Combine held-pair geometry with measured active-wrist capacity."""

        closing_yaw = self._pad_closing_yaw()
        result = _place_yaw_compensation(
            measured_block_yaw,
            target_block_yaw,
            closing_yaw,
        )
        current, lower, upper = self._wrist_joint_state()
        tool_axis = _tool_axis_world_from_site_matrix(self._eef_matrix())
        wrist = _wrist_yaw_compensation_plan(
            float(result["axis_rotation_rad"]),
            current_wrist_angle_rad=current,
            wrist_lower_rad=lower,
            wrist_upper_rad=upper,
            tool_axis_z=float(tool_axis[2]),
            max_yaw_step=self.max_yaw_step,
            max_yaw_steps=self.max_yaw_steps,
        )
        result["wrist"] = wrist
        result["expressible"] = bool(
            result["grasp_azimuth_expressible"] and wrist["expressible"]
        )
        if not bool(result["grasp_azimuth_expressible"]):
            result["fallback_reason"] = "grasp_azimuth"
        elif not bool(wrist["within_joint_limits"]):
            result["fallback_reason"] = "wrist_limit"
        elif not bool(wrist["within_controller_budget"]):
            result["fallback_reason"] = "controller_budget"
        else:
            result["fallback_reason"] = None
        return result

    def _release_grasp_alignment(self, obj_id: str) -> dict[str, Any]:
        """Measure whether the held block remains centered enough to release."""

        if self._backend is None:
            return {
                "admitted": True,
                "offset_xy_m": [0.0, 0.0],
                "offset_norm_m": 0.0,
                "maximum_offset_m": (
                    BLOCK_RELEASE_MAX_GRASP_MIDPOINT_OFFSET_M
                ),
                "measurement_source": "simulator_free_test_fallback",
            }
        block_xy = self._obj_body_position(obj_id)[:2]
        midpoint_xy = self._actual_finger_midpoint()[:2]
        offset_xy = midpoint_xy - block_xy
        offset_norm = float(np.linalg.norm(offset_xy))
        return {
            "admitted": bool(
                offset_norm <= BLOCK_RELEASE_MAX_GRASP_MIDPOINT_OFFSET_M
            ),
            "block_xy": block_xy.tolist(),
            "finger_midpoint_xy": midpoint_xy.tolist(),
            "offset_xy_m": offset_xy.tolist(),
            "offset_norm_m": offset_norm,
            "maximum_offset_m": BLOCK_RELEASE_MAX_GRASP_MIDPOINT_OFFSET_M,
            "measurement_source": "loaded_fingerpad_geometries",
        }

    def _correct_release_height_block_position(
        self,
        obj_id: str,
        target_position: np.ndarray,
        orientation_target: np.ndarray | None,
    ) -> dict[str, Any]:
        """Close the coupled XYZ error after release-height rotations."""

        desired = np.asarray(target_position, dtype=float)
        if desired.shape != (3,) or not np.isfinite(desired).all():
            raise ValueError(
                "release target position must contain three finite numbers"
            )
        iterations: list[dict[str, Any]] = []
        command_count = 0
        status = "iteration_limit"
        interrupted = False
        initial_error_xyz: np.ndarray | None = None
        for iteration_index in range(
            MAX_RELEASE_POSITION_CORRECTION_ITERATIONS
        ):
            self._sync_physics_state()
            actual = self._obj_body_position(obj_id)
            error_xyz = desired - actual
            xy_error = float(np.linalg.norm(error_xyz[:2]))
            z_error = abs(float(error_xyz[2]))
            if initial_error_xyz is None:
                initial_error_xyz = error_xyz.copy()
            if (
                xy_error <= BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M
                and z_error <= BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M
            ):
                status = "control_target_reached"
                break
            if (
                iteration_index == 0
                and (
                    xy_error > BLOCK_RELEASE_XY_MAX_INITIAL_ERROR_M
                    or z_error > BLOCK_RELEASE_Z_MAX_INITIAL_ERROR_M
                )
            ):
                status = "outside_correction_budget"
                break
            step_xyz = error_xyz.copy()
            if xy_error > BLOCK_RELEASE_XY_MAX_STEP_M:
                step_xyz[:2] *= BLOCK_RELEASE_XY_MAX_STEP_M / xy_error
            step_xyz[2] = float(
                np.clip(
                    step_xyz[2],
                    -BLOCK_RELEASE_Z_MAX_STEP_M,
                    BLOCK_RELEASE_Z_MAX_STEP_M,
                )
            )
            command_target = self._eef_pos().copy() + step_xyz
            self._move_segment_with_orientation(
                command_target,
                orientation_target,
                record_samples=True,
                settle_steps=0,
                motion_speed=self.lift_speed,
                abort_if=lambda: self._held_obj != obj_id,
            )
            command_count += 1
            if self._held_obj == obj_id:
                self._hold_gripper_with_orientation(
                    BLOCK_RELEASE_POSITION_SETTLE_STEPS,
                    command_target,
                    orientation_target,
                )
            self._sync_physics_state()
            after = self._obj_body_position(obj_id)
            after_error_xyz = desired - after
            iterations.append(
                {
                    "iteration": iteration_index + 1,
                    "before_block_position": actual.tolist(),
                    "before_error_xyz_m": error_xyz.tolist(),
                    "before_xy_error_m": xy_error,
                    "before_z_error_m": float(error_xyz[2]),
                    "command_delta_xyz_m": step_xyz.tolist(),
                    "command_target_xyz": command_target.tolist(),
                    "after_block_position": after.tolist(),
                    "after_error_xyz_m": after_error_xyz.tolist(),
                    "after_xy_error_m": float(
                        np.linalg.norm(after_error_xyz[:2])
                    ),
                    "after_z_error_m": float(after_error_xyz[2]),
                }
            )
            if self._held_obj != obj_id:
                status = "interrupted"
                interrupted = True
                break
        self._sync_physics_state()
        final_position = self._obj_body_position(obj_id)
        final_error_xyz = desired - final_position
        final_xy_error = float(np.linalg.norm(final_error_xyz[:2]))
        final_z_error = float(final_error_xyz[2])
        within_tolerance = bool(
            final_xy_error <= BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M
            and abs(final_z_error) <= BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M
        )
        if within_tolerance:
            status = "control_target_reached"
        if initial_error_xyz is None:
            initial_error_xyz = final_error_xyz.copy()
        return {
            "iteration_limit": MAX_RELEASE_POSITION_CORRECTION_ITERATIONS,
            "iteration_count": len(iterations),
            "command_count": command_count,
            "settle_steps_per_command": BLOCK_RELEASE_POSITION_SETTLE_STEPS,
            "iterations": iterations,
            "status": status,
            "interrupted": interrupted,
            "target_position": desired.tolist(),
            "initial_error_xyz_m": initial_error_xyz.tolist(),
            "initial_xy_error_m": float(
                np.linalg.norm(initial_error_xyz[:2])
            ),
            "initial_z_error_m": float(initial_error_xyz[2]),
            "final_block_position": final_position.tolist(),
            "final_error_xyz_m": final_error_xyz.tolist(),
            "final_xy_error_m": final_xy_error,
            "final_z_error_m": final_z_error,
            "xy_control_tolerance_m": (
                BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M
            ),
            "z_control_tolerance_m": BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M,
            "maximum_initial_xy_error_m": (
                BLOCK_RELEASE_XY_MAX_INITIAL_ERROR_M
            ),
            "maximum_initial_z_error_m": (
                BLOCK_RELEASE_Z_MAX_INITIAL_ERROR_M
            ),
            "maximum_xy_step_m": BLOCK_RELEASE_XY_MAX_STEP_M,
            "maximum_z_step_m": BLOCK_RELEASE_Z_MAX_STEP_M,
            "within_control_tolerance": within_tolerance,
        }

    def _correct_release_height_block_xy(
        self,
        obj_id: str,
        target_xy: np.ndarray,
        orientation_target: np.ndarray | None,
    ) -> dict[str, Any]:
        """Re-center a held block after release-height orientation settling."""

        desired = np.asarray(target_xy, dtype=float)
        if desired.shape != (2,) or not np.isfinite(desired).all():
            raise ValueError("release target xy must contain two finite numbers")
        iterations: list[dict[str, Any]] = []
        command_count = 0
        status = "iteration_limit"
        interrupted = False
        initial_error: float | None = None
        for iteration_index in range(MAX_RELEASE_XY_CORRECTION_ITERATIONS):
            self._sync_physics_state()
            actual = self._obj_body_position(obj_id)[:2]
            error_xy = desired - actual
            error = float(np.linalg.norm(error_xy))
            if initial_error is None:
                initial_error = error
            if error <= BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M:
                status = "control_target_reached"
                break
            if (
                iteration_index == 0
                and error > BLOCK_RELEASE_XY_MAX_INITIAL_ERROR_M
            ):
                status = "outside_correction_budget"
                break
            step_xy = error_xy.copy()
            if error > BLOCK_RELEASE_XY_MAX_STEP_M:
                step_xy *= BLOCK_RELEASE_XY_MAX_STEP_M / error
            command_target = self._eef_pos().copy()
            command_target[:2] += step_xy
            self._move_segment_with_orientation(
                command_target,
                orientation_target,
                record_samples=True,
                settle_steps=0,
                motion_speed=self.lift_speed,
                abort_if=lambda: self._held_obj != obj_id,
            )
            command_count += 1
            self._sync_physics_state()
            after_xy = self._obj_body_position(obj_id)[:2]
            after_error = float(np.linalg.norm(desired - after_xy))
            iterations.append(
                {
                    "iteration": iteration_index + 1,
                    "before_block_xy": actual.tolist(),
                    "before_error_xy_m": error_xy.tolist(),
                    "before_error_m": error,
                    "command_delta_xy_m": step_xy.tolist(),
                    "command_target_xyz": command_target.tolist(),
                    "after_block_xy": after_xy.tolist(),
                    "after_error_m": after_error,
                }
            )
            if self._held_obj != obj_id:
                status = "interrupted"
                interrupted = True
                break
        self._sync_physics_state()
        final_xy = self._obj_body_position(obj_id)[:2]
        final_error_xy = desired - final_xy
        final_error = float(np.linalg.norm(final_error_xy))
        if final_error <= BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M:
            status = "control_target_reached"
        return {
            "iteration_limit": MAX_RELEASE_XY_CORRECTION_ITERATIONS,
            "iteration_count": len(iterations),
            "command_count": command_count,
            "iterations": iterations,
            "status": status,
            "interrupted": interrupted,
            "target_xy": desired.tolist(),
            "initial_error_m": (
                final_error if initial_error is None else initial_error
            ),
            "final_block_xy": final_xy.tolist(),
            "final_error_xy_m": final_error_xy.tolist(),
            "final_error_m": final_error,
            "control_tolerance_m": BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M,
            "maximum_initial_error_m": (
                BLOCK_RELEASE_XY_MAX_INITIAL_ERROR_M
            ),
            "maximum_step_m": BLOCK_RELEASE_XY_MAX_STEP_M,
            "within_control_tolerance": bool(
                final_error <= BLOCK_RELEASE_XY_CONTROL_TOLERANCE_M
            ),
        }

    def _correct_release_height_block_z(
        self,
        obj_id: str,
        target_z: float,
        orientation_target: np.ndarray | None,
    ) -> dict[str, Any]:
        """Restore the intended drop height after low-pose rotations."""

        desired = float(target_z)
        if not math.isfinite(desired):
            raise ValueError("release target z must be finite")
        iterations: list[dict[str, Any]] = []
        command_count = 0
        status = "iteration_limit"
        interrupted = False
        initial_error: float | None = None
        for iteration_index in range(MAX_RELEASE_Z_CORRECTION_ITERATIONS):
            self._sync_physics_state()
            actual = float(self._obj_body_position(obj_id)[2])
            error = desired - actual
            absolute_error = abs(error)
            if initial_error is None:
                initial_error = absolute_error
            if absolute_error <= BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M:
                status = "control_target_reached"
                break
            if (
                iteration_index == 0
                and absolute_error > BLOCK_RELEASE_Z_MAX_INITIAL_ERROR_M
            ):
                status = "outside_correction_budget"
                break
            step = float(
                np.clip(
                    error,
                    -BLOCK_RELEASE_Z_MAX_STEP_M,
                    BLOCK_RELEASE_Z_MAX_STEP_M,
                )
            )
            command_target = self._eef_pos().copy()
            command_target[2] += step
            self._move_segment_with_orientation(
                command_target,
                orientation_target,
                record_samples=True,
                settle_steps=0,
                motion_speed=self.lift_speed,
                abort_if=lambda: self._held_obj != obj_id,
            )
            command_count += 1
            self._sync_physics_state()
            after = float(self._obj_body_position(obj_id)[2])
            iterations.append(
                {
                    "iteration": iteration_index + 1,
                    "before_block_z": actual,
                    "before_error_m": error,
                    "command_delta_z_m": step,
                    "command_target_xyz": command_target.tolist(),
                    "after_block_z": after,
                    "after_error_m": desired - after,
                }
            )
            if self._held_obj != obj_id:
                status = "interrupted"
                interrupted = True
                break
        self._sync_physics_state()
        final_z = float(self._obj_body_position(obj_id)[2])
        final_error = desired - final_z
        if abs(final_error) <= BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M:
            status = "control_target_reached"
        return {
            "iteration_limit": MAX_RELEASE_Z_CORRECTION_ITERATIONS,
            "iteration_count": len(iterations),
            "command_count": command_count,
            "iterations": iterations,
            "status": status,
            "interrupted": interrupted,
            "target_z": desired,
            "initial_error_m": (
                abs(final_error) if initial_error is None else initial_error
            ),
            "final_block_z": final_z,
            "final_error_m": final_error,
            "control_tolerance_m": BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M,
            "maximum_initial_error_m": BLOCK_RELEASE_Z_MAX_INITIAL_ERROR_M,
            "maximum_step_m": BLOCK_RELEASE_Z_MAX_STEP_M,
            "within_control_tolerance": bool(
                abs(final_error) <= BLOCK_RELEASE_Z_CONTROL_TOLERANCE_M
            ),
        }

    def _correct_release_height_block_yaw(
        self,
        obj_id: str,
        target_block_yaw: float,
    ) -> dict[str, Any]:
        """Iteratively remove held-Block yaw residual at release height.

        The coarse compensation before descent is useful for clearance, but
        descent can torsionally slip a friction-held Block.  Every iteration
        here therefore starts from fresh Block, pad-axis, and wrist
        measurements at the low pose.  The tighter control target leaves
        margin for jaw-opening torque; the 0.03 rad release interlock remains
        authoritative.
        """

        obj = next(value for value in self._objects if value["id"] == obj_id)
        iterations: list[dict[str, Any]] = []
        command_count = 0
        controller_failed = False
        unexpressible = False
        status = "iteration_limit"
        final_tool_orientation: dict[str, Any] | None = None
        final_yaw = float(obj["pose"].get("yaw", 0.0))
        final_error = _wrapped_yaw_error(final_yaw, target_block_yaw)

        while len(iterations) < MAX_RELEASE_YAW_CORRECTION_ITERATIONS:
            if self._held_obj != obj_id:
                status = "dropped"
                break
            self._sync_physics_state()
            before_yaw = float(obj["pose"].get("yaw", 0.0))
            before_error = _wrapped_yaw_error(before_yaw, target_block_yaw)
            final_yaw = before_yaw
            final_error = before_error
            if before_error <= BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD:
                status = "control_target_reached"
                break

            compensation = self._place_yaw_compensation_plan(
                before_yaw,
                target_block_yaw,
            )
            iteration: dict[str, Any] = {
                "iteration": len(iterations) + 1,
                "before_block_yaw_rad": before_yaw,
                "before_yaw_error_rad": before_error,
                "compensation": copy.deepcopy(compensation),
                "command_issued": False,
            }
            iterations.append(iteration)
            if not bool(compensation["expressible"]):
                unexpressible = True
                status = "compensation_unreachable"
                break

            alignment = self._rotate_to_closing_yaw(
                float(compensation["commanded_closing_yaw_rad"]),
                maximum_steps=BLOCK_PLACE_MAX_YAW_STEPS,
                tolerance=min(
                    self.yaw_tolerance,
                    BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD,
                ),
                vertical_tool_axis=True,
            )
            command_count += 1
            iteration["command_issued"] = True
            iteration["pad_alignment"] = copy.deepcopy(alignment)
            if "tool_orientation" in alignment:
                final_tool_orientation = copy.deepcopy(
                    alignment["tool_orientation"]
                )
            controller_failed = controller_failed or not bool(
                alignment.get("converged", False)
            )
            if self._held_obj != obj_id:
                status = "dropped"
                break

            self._sync_physics_state()
            after_yaw = float(obj["pose"].get("yaw", 0.0))
            after_error = _wrapped_yaw_error(after_yaw, target_block_yaw)
            iteration.update(
                {
                    "after_block_yaw_rad": after_yaw,
                    "after_yaw_error_rad": after_error,
                }
            )
            final_yaw = after_yaw
            final_error = after_error
            if after_error <= BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD:
                status = "control_target_reached"
                break

        if self._held_obj == obj_id:
            # Always finish with a fresh authoritative measurement, including
            # the zero-iteration and iteration-limit paths.
            self._sync_physics_state()
            final_yaw = float(obj["pose"].get("yaw", 0.0))
            final_error = _wrapped_yaw_error(final_yaw, target_block_yaw)
            if (
                final_error <= BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD
                and status == "iteration_limit"
            ):
                status = "control_target_reached"

        within_release_interlock = (
            final_error <= BLOCK_PLACE_YAW_TOLERANCE_RAD
        )
        failure_channel: str | None = None
        if self._held_obj == obj_id and not within_release_interlock:
            failure_channel = (
                "yaw_compensation_unreachable"
                if unexpressible or controller_failed
                else "yaw_misaligned"
            )
        return {
            "iteration_limit": MAX_RELEASE_YAW_CORRECTION_ITERATIONS,
            "iteration_count": len(iterations),
            "command_count": command_count,
            "control_tolerance_rad": (
                BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD
            ),
            "release_interlock_tolerance_rad": (
                BLOCK_PLACE_YAW_TOLERANCE_RAD
            ),
            "iterations": iterations,
            "status": status,
            "final_block_yaw_rad": final_yaw,
            "final_yaw_error_rad": final_error,
            "within_release_interlock": within_release_interlock,
            "failure_channel": failure_channel,
            "tool_orientation": copy.deepcopy(final_tool_orientation),
        }

    def _rotate_tool_yaw_delta(
        self,
        rotation_rad: float,
        *,
        maximum_steps: int,
        tolerance: float,
    ) -> dict[str, Any]:
        """Apply a directed accumulated tool-roll rotation at fixed position."""

        requested = float(rotation_rad)
        selected_tolerance = float(tolerance)
        if not math.isfinite(requested) or not math.isfinite(selected_tolerance):
            raise ValueError("directed yaw rotation values must be finite")
        if selected_tolerance <= 0.0:
            raise ValueError("directed yaw tolerance must be positive")
        if (
            not isinstance(maximum_steps, int)
            or isinstance(maximum_steps, bool)
            or maximum_steps <= 0
        ):
            raise ValueError("directed yaw maximum steps must be positive")
        position_target = self._eef_pos().copy()
        initial_yaw = self._pad_closing_yaw()
        previous_yaw = initial_yaw
        accumulated = 0.0
        held_before = self._held_obj
        interrupted = False
        steps = 0
        for steps in range(maximum_steps + 1):
            remaining = requested - accumulated
            if abs(remaining) <= selected_tolerance:
                break
            if steps == maximum_steps:
                break
            tool_axis = _tool_axis_world_from_site_matrix(
                self._eef_matrix()
            )
            sign = 1.0 if float(tool_axis[2]) >= 0.0 else -1.0
            roll = float(
                np.clip(
                    sign * remaining,
                    -self.max_yaw_step,
                    self.max_yaw_step,
                )
            )
            self._servo_once(
                position_target,
                record_samples=True,
                tool_roll_radians=roll,
            )
            current_yaw = self._pad_closing_yaw()
            accumulated += (
                current_yaw - previous_yaw + math.pi
            ) % (2.0 * math.pi) - math.pi
            previous_yaw = current_yaw
            if held_before is not None and self._held_obj != held_before:
                interrupted = True
                break
        final_yaw = self._pad_closing_yaw()
        final_error = requested - accumulated
        return {
            "requested_rotation_rad": requested,
            "accumulated_rotation_rad": accumulated,
            "rotation_error_rad": final_error,
            "initial_yaw": initial_yaw,
            "actual_yaw": final_yaw,
            "steps": steps,
            "step_budget": maximum_steps,
            "tolerance": selected_tolerance,
            "converged": bool(
                not interrupted and abs(final_error) <= selected_tolerance
            ),
            "interrupted": interrupted,
        }

    def _rotate_to_closing_yaw(
        self,
        desired_yaw: float,
        *,
        tolerance: float | None = None,
        tilt_tolerance: float = BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD,
        angle_proportional_budget: bool = False,
        maximum_steps: int | None = None,
        vertical_tool_axis: bool = False,
        preserve_direction: bool = False,
        abort_if: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        yaw_tolerance = (
            self.yaw_tolerance if tolerance is None else float(tolerance)
        )
        if not math.isfinite(yaw_tolerance) or yaw_tolerance <= 0.0:
            raise ValueError("yaw tolerance must be finite and positive")
        selected_tilt_tolerance = float(tilt_tolerance)
        if (
            not math.isfinite(selected_tilt_tolerance)
            or selected_tilt_tolerance <= 0.0
        ):
            raise ValueError("tilt tolerance must be finite and positive")
        initial_orientation = (
            self._tool_orientation_measurement(
                desired_yaw,
                tilt_tolerance=selected_tilt_tolerance,
                yaw_tolerance=yaw_tolerance,
                preserve_direction=preserve_direction,
            )
            if vertical_tool_axis
            else None
        )
        initial_yaw = (
            float(initial_orientation["measured_closing_yaw_rad"])
            if initial_orientation is not None
            else self._pad_closing_yaw()
        )
        initial_error = (
            (desired_yaw - initial_yaw + math.pi) % (2.0 * math.pi)
            - math.pi
            if preserve_direction
            else antipodal_yaw_error(initial_yaw, desired_yaw)
        )
        initial_tilt = (
            float(initial_orientation["tool_axis_tilt_rad"])
            if initial_orientation is not None
            else 0.0
        )
        step_cap = self.max_yaw_steps if maximum_steps is None else maximum_steps
        if (
            not isinstance(step_cap, int)
            or isinstance(step_cap, bool)
            or step_cap <= 0
        ):
            raise ValueError("yaw maximum steps must be a positive integer")
        step_budget = (
            yaw_alignment_step_budget(
                max(abs(initial_error), initial_tilt),
                tolerance_rad=min(
                    yaw_tolerance,
                    selected_tilt_tolerance,
                ),
                max_yaw_step_rad=self.max_yaw_step,
                maximum_steps=step_cap,
            )
            if angle_proportional_budget
            else step_cap
        )
        position_target = self._eef_pos().copy()
        steps = 0
        held_before = self._held_obj
        interrupted = False
        for steps in range(step_budget + 1):
            orientation = (
                self._tool_orientation_measurement(
                    desired_yaw,
                    tilt_tolerance=selected_tilt_tolerance,
                    yaw_tolerance=yaw_tolerance,
                    preserve_direction=preserve_direction,
                )
                if vertical_tool_axis
                else None
            )
            actual = (
                float(orientation["measured_closing_yaw_rad"])
                if orientation is not None
                else self._pad_closing_yaw()
            )
            error = (
                (desired_yaw - actual + math.pi) % (2.0 * math.pi)
                - math.pi
                if preserve_direction
                else antipodal_yaw_error(actual, desired_yaw)
            )
            orientation_converged = bool(
                orientation is None or orientation["tilt_converged"]
            )
            if abs(error) <= yaw_tolerance and orientation_converged:
                break
            if steps == step_budget:
                break
            if vertical_tool_axis:
                previous_target = self._scripted_orientation_target
                self._scripted_orientation_target = (
                    self._vertical_tool_orientation_target(
                        desired_yaw,
                        preserve_direction=preserve_direction,
                    )
                )
                try:
                    self._servo_once(position_target, record_samples=True)
                finally:
                    self._scripted_orientation_target = previous_target
            else:
                tool_axis = _tool_axis_world_from_site_matrix(
                    self._eef_matrix()
                )
                sign = 1.0 if float(tool_axis[2]) >= 0.0 else -1.0
                roll = float(
                    np.clip(sign * error, -self.max_yaw_step, self.max_yaw_step)
                )
                self._servo_once(
                    position_target,
                    record_samples=True,
                    tool_roll_radians=roll,
                )
            if abort_if is not None and bool(abort_if()):
                interrupted = True
                break
            if held_before is not None and self._held_obj != held_before:
                interrupted = True
                break
        final_orientation = (
            self._tool_orientation_measurement(
                desired_yaw,
                tilt_tolerance=selected_tilt_tolerance,
                yaw_tolerance=yaw_tolerance,
                preserve_direction=preserve_direction,
            )
            if vertical_tool_axis
            else None
        )
        actual = (
            float(final_orientation["measured_closing_yaw_rad"])
            if final_orientation is not None
            else self._pad_closing_yaw()
        )
        error = (
            (desired_yaw - actual + math.pi) % (2.0 * math.pi) - math.pi
            if preserve_direction
            else antipodal_yaw_error(actual, desired_yaw)
        )
        result = {
            "desired_yaw": float(desired_yaw),
            "initial_yaw": float(initial_yaw),
            "initial_error": float(initial_error),
            "actual_yaw": float(actual),
            "error": float(error),
            "steps": int(steps),
            "step_budget": int(step_budget),
            "angle_proportional_budget": bool(angle_proportional_budget),
            "tolerance": yaw_tolerance,
            "yaw_converged": not interrupted and abs(error) <= yaw_tolerance,
            "tilt_converged": bool(
                not interrupted
                and (
                    final_orientation is None
                    or final_orientation["tilt_converged"]
                )
            ),
            "converged": bool(
                not interrupted
                and abs(error) <= yaw_tolerance
                and (
                    final_orientation is None
                    or final_orientation["tilt_converged"]
                )
            ),
            "interrupted": interrupted,
            "vertical_tool_axis_commanded": bool(vertical_tool_axis),
            "directional_yaw_commanded": bool(preserve_direction),
        }
        if initial_orientation is not None:
            result["initial_tool_orientation"] = copy.deepcopy(
                initial_orientation
            )
        if final_orientation is not None:
            result["tool_orientation"] = copy.deepcopy(final_orientation)
        return result

    def _contact_sides(self, obj_id: str | None) -> set[str]:
        if obj_id is None:
            return set()
        return {
            str(entry["finger_side"])
            for entry in self._relevant_contacts()
            if entry.get("part_id") == obj_id
        }

    def _foreign_fingertip_contact_ids(self, obj_id: str | None) -> set[str]:
        """Return non-target part contacts; table contacts remain irrelevant."""

        if self._backend is None:
            return set()
        return {
            str(entry["part_id"])
            for entry in self._relevant_contacts()
            if entry.get("part_id") is not None
            and str(entry["part_id"]) != str(obj_id)
        }

    def _target_neighbor_contact_ids(self, obj_id: str | None) -> set[str]:
        """Detect a grasped target transmitting closure into another part."""

        if obj_id is None or self._backend is None:
            return set()
        sim = self._backend.sim
        part_ids = self._backend.vif_part_geom_ids
        result: set[str] = set()
        for contact_index in range(int(sim.data.ncon)):
            contact = sim.data.contact[contact_index]
            first = part_ids.get(int(contact.geom1))
            second = part_ids.get(int(contact.geom2))
            if first is None or second is None or first == second:
                continue
            if float(contact.dist) > 1e-6:
                continue
            if str(first) == str(obj_id):
                result.add(str(second))
            elif str(second) == str(obj_id):
                result.add(str(first))
        return result

    def _osc_contact_sides_by_obj(self) -> dict[str, set[str]]:
        contacts: dict[str, set[str]] = {}
        for entry in self._relevant_contacts():
            obj_id = entry.get("part_id")
            side = entry.get("finger_side")
            if obj_id is None or side is None:
                continue
            contacts.setdefault(str(obj_id), set()).add(str(side))
        return contacts

    def _osc_actuator_forces(self) -> np.ndarray:
        if self._backend is None or not self._gripper_actuator_ids:
            return np.zeros(0, dtype=float)
        return np.asarray(
            self._backend.sim.data.actuator_force[
                list(self._gripper_actuator_ids)
            ],
            dtype=float,
        ).copy()

    def _osc_obj_motion(
        self,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, float],
        dict[str, float],
    ]:
        if self._backend is None:
            return {}, {}, {}, {}, {}
        positions: dict[str, np.ndarray] = {}
        orientations: dict[str, np.ndarray] = {}
        relative_z: dict[str, float] = {}
        linear_speeds: dict[str, float] = {}
        angular_speeds: dict[str, float] = {}
        eef_z = float(self._eef_pos()[2])
        for obj_id, (start, end) in self._obj_joint_dof.items():
            velocity = np.asarray(
                self._backend.sim.data.qvel[start:end],
                dtype=float,
            )
            positions[obj_id] = self._obj_body_position(obj_id)
            orientations[obj_id] = np.asarray(
                self._backend.sim.data.xquat[
                    self._obj_body_ids[obj_id]
                ],
                dtype=float,
            ).copy()
            relative_z[obj_id] = float(
                eef_z - positions[obj_id][2]
            )
            linear_speeds[obj_id] = float(np.linalg.norm(velocity[:3]))
            angular_speeds[obj_id] = float(np.linalg.norm(velocity[3:6]))
        return (
            positions,
            orientations,
            relative_z,
            linear_speeds,
            angular_speeds,
        )

    def _begin_osc_grasp(self, transition: dict[str, Any]) -> None:
        obj_id = str(transition["obj_id"])
        if self._held_obj is not None or self._osc_grasp_context is not None:
            raise RuntimeError("raw OSC grasp acquisition overlapped an active grasp")
        previous_receptacle = next(
            (
                str(receptacle_id)
                for receptacle_id, occupant in self._occupancy.items()
                if occupant == obj_id
            ),
            None,
        )
        if previous_receptacle is not None:
            self._occupancy[previous_receptacle] = None
        self._held_obj = obj_id
        self._missing_contact_steps = 0
        self._held_relative_z = float(
            self._eef_pos()[2] - self._obj_body_position(obj_id)[2]
        )
        obj = next(value for value in self._objects if value["id"] == obj_id)
        obj["held"] = True
        self._osc_grasp_context = {
            "obj_id": obj_id,
            "previous_receptacle": previous_receptacle,
            "event_xy": self._eef_pos()[:2].tolist(),
            "acquisition": copy.deepcopy(transition),
            "pick_emitted": False,
        }
        self._replace_last_diagnostics()

    def _confirm_osc_carry(self, transition: dict[str, Any]) -> None:
        context = self._osc_grasp_context
        obj_id = str(transition["obj_id"])
        if (
            context is None
            or str(context["obj_id"]) != obj_id
            or self._held_obj != obj_id
        ):
            raise RuntimeError("raw OSC carry has no matching grasp acquisition")
        obj = next(value for value in self._objects if value["id"] == obj_id)
        extra: dict[str, Any] = {
            "bilateral_contact": True,
            "contact_sides": copy.deepcopy(transition["contact_sides"]),
            "lift_delta": float(transition["lift_delta"]),
            "grasp_force": self.grasp_force,
            "closure_force_n": copy.deepcopy(
                transition["closure_force_n"]
            ),
            "closure_force_min_abs_n": float(
                transition["closure_force_min_abs_n"]
            ),
            "osc_synthesis": {
                "contract": self.osc_event_synthesis_contract,
                "acquire_contact_steps": int(
                    context["acquisition"]["contact_steps"]
                ),
                "carry_confirm_steps": int(transition["carry_steps"]),
                "acquisition_position": copy.deepcopy(
                    transition["acquisition_position"]
                ),
                "carry_position": copy.deepcopy(
                    transition["carry_position"]
                ),
            },
        }
        if obj["spec"].get("kind") == "Block":
            extra["block_id"] = obj_id
            semantic_extra = self._semantic_pick_at(obj_id)
            if semantic_extra is not None:
                extra.update(semantic_extra)
        self._record_pick_place_event(
            "pick",
            obj_id,
            context["previous_receptacle"],
            True,
            extra,
            xy=context["event_xy"],
        )
        context["pick_emitted"] = True
        self._last_dropped_obj_id = None

    def _abandon_osc_grasp(self, transition: dict[str, Any]) -> None:
        context = self._osc_grasp_context
        obj_id = str(transition["obj_id"])
        if context is None or str(context["obj_id"]) != obj_id:
            return
        self._held_obj = None
        self._held_relative_z = None
        self._missing_contact_steps = 0
        obj = next(value for value in self._objects if value["id"] == obj_id)
        obj["held"] = False
        self._sync_physics_state()
        self._restore_receptacle_if_contained(
            obj_id,
            context.get("previous_receptacle"),
        )
        self._osc_grasp_context = None
        self._replace_last_diagnostics()

    def _begin_osc_release(self, transition: dict[str, Any]) -> None:
        context = self._osc_grasp_context
        obj_id = str(transition["obj_id"])
        if (
            context is None
            or str(context["obj_id"]) != obj_id
            or not bool(context.get("pick_emitted"))
        ):
            raise RuntimeError("raw OSC release has no confirmed carry")
        release_position = np.asarray(
            transition["release_tool_position"],
            dtype=float,
        )
        release_xy = release_position[:2].copy()
        target_receptacle = nearest_open_receptacle(
            self._receptacles,
            self._occupancy,
            release_xy,
        )
        relative_z = float(
            self._eef_pos()[2] - self._obj_body_position(obj_id)[2]
        )
        if transition.get("trigger") in ("contact_loss", "vertical_creep"):
            self._record_slip_event(
                obj_id,
                str(transition["trigger"]),
                self._contact_sides(obj_id),
                relative_z,
            )
            self._last_dropped_obj_id = obj_id
        obj = next(value for value in self._objects if value["id"] == obj_id)
        if obj["spec"].get("kind") == "Block":
            self._release_semantic_block_at(
                obj_id,
                self._obj_body_position(obj_id)[:2],
            )
        self._held_obj = None
        self._held_relative_z = None
        self._preserve_held_block_orientation = False
        self._missing_contact_steps = 0
        obj["held"] = False
        self._osc_pending_release = {
            "obj_id": obj_id,
            "release_xy": release_xy.tolist(),
            "target_slot": copy.deepcopy(target_receptacle),
            "release": copy.deepcopy(transition),
        }
        self._replace_last_diagnostics()

    def _reacquire_osc_release(self, transition: dict[str, Any]) -> None:
        pending = self._osc_pending_release
        obj_id = str(transition["obj_id"])
        if pending is None or str(pending["obj_id"]) != obj_id:
            raise RuntimeError("raw OSC re-grasp has no matching release")
        self._held_obj = obj_id
        self._held_relative_z = float(
            self._eef_pos()[2] - self._obj_body_position(obj_id)[2]
        )
        self._missing_contact_steps = 0
        obj = next(value for value in self._objects if value["id"] == obj_id)
        obj["held"] = True
        self._osc_pending_release = None
        self._last_dropped_obj_id = None
        self._replace_last_diagnostics()

    def _finish_osc_placement(self, transition: dict[str, Any]) -> None:
        pending = self._osc_pending_release
        obj_id = str(transition["obj_id"])
        if pending is None or str(pending["obj_id"]) != obj_id:
            raise RuntimeError("raw OSC placement has no matching release")
        self._sync_physics_state()
        obj = next(value for value in self._objects if value["id"] == obj_id)
        measurement = measure_released_receptacle_assignment(
            receptacles=self._receptacles,
            occupancy=self._occupancy,
            release_xy=pending["release_xy"],
            actual_xy=obj["xy"],
            target_receptacle=pending["target_slot"],
        )
        receptacle_id = measurement.pop("receptacle_id")
        success = bool(measurement.pop("success"))
        if receptacle_id is not None:
            self._occupancy[str(receptacle_id)] = obj_id
        position = self._obj_body_position(obj_id)
        extra: dict[str, Any] = {
            **measurement,
            "released": True,
            "physical_position": position.tolist(),
            "physical_xy": position[:2].tolist(),
            "release_trigger": str(pending["release"]["trigger"]),
            "osc_synthesis": {
                "contract": self.osc_event_synthesis_contract,
                "release_contact_loss_steps": int(
                    pending["release"]["missing_contact_steps"]
                ),
                "settle_steps": int(transition["settle_steps"]),
                "settle_stable_steps": int(transition["stable_steps"]),
                "settled_linear_speed_m_s": float(
                    transition["linear_speed_m_s"]
                ),
                "settled_angular_speed_rad_s": float(
                    transition["angular_speed_rad_s"]
                ),
                "settled_position_delta_m": float(
                    transition["position_delta_m"]
                ),
                "settled_orientation_delta_rad": float(
                    transition["orientation_delta_rad"]
                ),
            },
        }
        if obj["spec"].get("kind") == "Block":
            extra["block_id"] = obj_id
            qpos_start, qpos_end = self._obj_joint_qpos[obj_id]
            assert self._backend is not None
            pose = np.asarray(
                self._backend.sim.data.qpos[qpos_start:qpos_end],
                dtype=float,
            )
            deviation = self._block_settle_deviation(
                obj_id,
                position,
                expected_yaw=_yaw_from_wxyz(pose[3:7]),
            )
            extra.update(
                self._physical_block_release_poses(None, deviation)
            )
        self._record_pick_place_event(
            "place",
            obj_id,
            receptacle_id,
            success,
            extra,
            xy=pending["release_xy"],
        )
        self._osc_pending_release = None
        self._osc_grasp_context = None
        self._last_dropped_obj_id = None

    def _update_osc_event_synthesis(self) -> None:
        (
            positions,
            orientations,
            relative_z,
            linear_speeds,
            angular_speeds,
        ) = self._osc_obj_motion()
        transitions = self._osc_event_detector.update(
            command=self._gripper_command,
            contact_sides=self._osc_contact_sides_by_obj(),
            closure_forces_n=self._osc_actuator_forces(),
            tool_position=self._eef_pos(),
            obj_positions=positions,
            obj_orientations=orientations,
            relative_z_by_obj=relative_z,
            linear_speeds_m_s=linear_speeds,
            angular_speeds_rad_s=angular_speeds,
        )
        for transition in transitions:
            kind = str(transition["kind"])
            if kind == "grasp_acquired":
                self._begin_osc_grasp(transition)
            elif kind == "carry":
                self._confirm_osc_carry(transition)
            elif kind == "grasp_abandoned":
                self._abandon_osc_grasp(transition)
            elif kind == "release":
                self._begin_osc_release(transition)
            elif kind == "release_reacquired":
                self._reacquire_osc_release(transition)
            elif kind == "placement":
                self._finish_osc_placement(transition)
            else:
                raise RuntimeError(
                    f"unknown raw OSC gripper transition {kind!r}"
                )

    def _after_public_osc_step(self, command: np.ndarray) -> None:
        del command
        self._update_osc_event_synthesis()

    def finalize_osc_events(self) -> None:
        """Boundedly settle a released raw-policy asset before evaluation."""

        if not self._osc_event_detector.release_in_progress:
            return
        target = self._eef_pos().copy()
        maximum_steps = max(
            self.drop_settle_steps * 5
            + self._osc_event_detector.release_steps,
            self.drop_settle_steps
            + self._osc_event_detector.settle_stable_steps,
        )
        for _ in range(maximum_steps):
            if not self._osc_event_detector.release_in_progress:
                break
            self._osc_public_step = True
            try:
                self._servo_once(target, record_samples=False)
            finally:
                self._osc_public_step = False
            self._update_osc_event_synthesis()
        if self._osc_event_detector.release_in_progress:
            raise PhysicalActionIncompletableError(
                "raw gripper release did not settle within its OSC event bound"
            )

    def _sync_held_pad_torsion(self) -> None:
        """Pads resist twist only while a part is held (held_pad_torsion)."""

        if not self.held_pad_torsion or self._backend is None:
            return
        ids = list(getattr(self, "_pad_geom_ids_flat", ()))
        if not ids:
            return
        holding = self._held_obj is not None and not self._releasing
        self._backend.sim.model.geom_condim[ids] = (
            np.maximum(self._pad_stock_condim, 4)
            if holding
            else self._pad_stock_condim
        )

    def _after_osc_step(self) -> None:
        self._observe_panda_ownership()
        # Unrecorded reset/warmup ticks also supply real rest observations.
        self._update_organize_rest_state()
        self._sync_held_pad_torsion()
        if self._osc_public_step:
            return
        if self._held_obj is None or self._releasing:
            return
        obj_id = self._held_obj
        contact_sides = self._contact_sides(obj_id)
        if contact_sides == {"1", "2"}:
            self._missing_contact_steps = 0
        else:
            self._missing_contact_steps += 1
        relative_z = float(
            self._eef_pos()[2] - self._obj_body_position(obj_id)[2]
        )
        creep = (
            self._held_relative_z is not None
            and relative_z - self._held_relative_z > self.slip_distance
        )
        if self._missing_contact_steps < self.slip_debounce_steps and not creep:
            return
        trigger = "vertical_creep" if creep else "contact_loss"
        self._record_slip_event(obj_id, trigger, contact_sides, relative_z)
        self._last_dropped_obj_id = obj_id
        if self._semantic_blocks is not None:
            self._release_semantic_block_at(
                obj_id, self._obj_body_position(obj_id)[:2]
            )
        self._held_obj = None
        self._held_relative_z = None
        self._preserve_held_block_orientation = False
        self._missing_contact_steps = 0
        for obj in self._objects:
            obj["held"] = False
        self._replace_last_diagnostics()

    def _record_slip_event(
        self,
        obj_id: str,
        trigger: str,
        contact_sides: set[str],
        relative_z: float,
    ) -> None:
        event = {
            "kind": "slip",
            "obj_id": obj_id,
            "trigger": str(trigger),
            "contact_sides": sorted(contact_sides),
            "relative_z": float(relative_z),
            "xy": self._eef_pos()[:2].tolist(),
            "index": len(self._slip_events),
            "trajectory_index": len(self._trajectory.events),
        }
        self._slip_events.append(copy.deepcopy(event))
        self._trajectory.events.append(copy.deepcopy(event))

    def _carry_travel_z(self) -> float:
        self._sync_physics_state()
        if self._held_obj is None:
            return self.hover_z
        scene = getattr(self, "scene", None)
        organize = scene is not None and scene.table.get("mission_type") in ("d0", "d7", "d8")
        resting_top = max(
            (
                self._obj_world_top_z(str(obj["id"])) if organize else float(
                    self._obj_body_position(str(obj["id"]))[2] + _part_height(obj["spec"])
                )
                for obj in self._objects
                if str(obj["id"]) != self._held_obj
            ),
            default=TABLE_TOP_Z,
        )
        held_bottom = (self._obj_world_bottom_z(self._held_obj) if organize
                       else float(self._obj_body_position(self._held_obj)[2]))
        hang_distance = max(0.0, float(self._eef_pos()[2] - held_bottom))
        return carry_eef_height(
            hover_z=self.hover_z,
            resting_top_z=resting_top,
            hang_distance=hang_distance,
            clearance=self.carry_clearance,
        )

    def _obj_world_bottom_z(self, obj_id: str) -> float:
        """Actual lowest collision point of a tilted, friction-held object."""
        if self._backend is None:
            return float(self._obj_body_position(obj_id)[2])
        geom_ids = [int(geom_id)
                    for geom_id, part_id in self._backend.vif_part_geom_ids.items()
                    if str(part_id) == str(obj_id)]
        if not geom_ids:
            raise RuntimeError(f"no collision geometry for held object {obj_id!r}")
        return min(float(np.min(self._geom_world_corners(geom_id)[:, 2]))
                   for geom_id in geom_ids)

    def _restore_receptacle_if_contained(
        self, obj_id: str | None, previous_receptacle: str | None
    ) -> None:
        if obj_id is None or previous_receptacle is None:
            return
        receptacle = next(value for value in self._receptacles if value["id"] == previous_receptacle)
        obj = next(value for value in self._objects if value["id"] == obj_id)
        if float(
            np.linalg.norm(
                np.asarray(obj["xy"], dtype=float)
                - np.asarray(receptacle["xy"], dtype=float)
            )
        ) <= float(receptacle["radius"]):
            self._occupancy[previous_receptacle] = obj_id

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

    def physical_events(self):
        return copy.deepcopy(getattr(self,'_panda_physical_events',[]))

    def _observe_panda_ownership(self):
        """Independent sensor ledger; never changes held labels, bodies or controls."""
        detector=getattr(self,'_panda_physical_detector',None)
        if detector is None or getattr(self, '_motion_setpoint', None) is None:return
        positions,orientations,relative_z,linear,angular=self._osc_obj_motion()
        # The detector accepts an open/close intent, whereas Panda's public
        # input increments a target on any nonzero sign and HOLD retains it.
        # This memory is observational and requires real bilateral force.
        intent=1. if self._motion_setpoint._grip_closing else -1.
        transitions=detector.update(command=intent,
            contact_sides=self._osc_contact_sides_by_obj(),closure_forces_n=self._osc_actuator_forces(),
            tool_position=self._eef_pos(),obj_positions=positions,obj_orientations=orientations,
            relative_z_by_obj=relative_z,linear_speeds_m_s=linear,angular_speeds_rad_s=angular)
        for transition in transitions:
            kind=transition['kind']
            if kind in ('grasp_acquired','release_reacquired'):event_kind='pick'
            elif kind in ('release','grasp_abandoned'):event_kind='place'
            else:continue
            now=float(self._backend.sim.data.time)
            self._panda_physical_events.append(dict(kind=event_kind,obj_id=str(transition['obj_id']),
                t=now-self._motion_episode_native_epoch,native_time=now,
                native_time_epoch=float(self._motion_episode_native_epoch),tool_position=self._eef_pos().tolist(),
                event_index=len(self._panda_physical_events),transition=copy.deepcopy(transition)))

    def _obj_body_position(self, obj_id: str) -> np.ndarray:
        assert self._backend is not None
        return np.asarray(
            self._backend.sim.data.xpos[self._obj_body_ids[obj_id]],
            dtype=float,
        ).copy()

    def _obj_rendered_bbox_xy(self, obj_id: str, spec: Mapping[str, Any]) -> dict[str, list[float]]:
        """Project the actual rendered 3D asset bbox through its native body pose."""
        assert self._backend is not None
        body_id = self._obj_body_ids[obj_id]
        rotation = np.asarray(self._backend.sim.data.xmat[body_id], dtype=float).reshape(3, 3)
        position = np.asarray(self._backend.sim.data.xpos[body_id], dtype=float)
        scale = float(spec["asset_scale"])
        low = np.asarray(spec["asset_bbox_m"]["min"], dtype=float) * scale
        high = np.asarray(spec["asset_bbox_m"]["max"], dtype=float) * scale
        # emit_asset_object_mjcf places the canonical visual frame at -low_z,
        # making this dynamic body the asset's bottom-origin frame.
        high[2] -= low[2]
        low[2] = 0.0
        corners = np.asarray([[x, y, z] for x in (low[0], high[0])
                              for y in (low[1], high[1]) for z in (low[2], high[2])])
        world = position + corners @ rotation.T
        if not np.isfinite(world).all():
            raise ValueError("rendered native asset bounds must be finite")
        return {"min": world[:, :2].min(axis=0).tolist(), "max": world[:, :2].max(axis=0).tolist()}

    def _update_organize_rest_state(self) -> None:
        if (self._backend is None or self.scene is None
                or self.scene.table.get("family") != "organize"):
            return
        timestamp = float(self._backend.sim.data.time)
        for obj in self._objects:
            obj_id = str(obj["id"])
            start, end = self._obj_joint_dof[obj_id]
            velocity = np.asarray(self._backend.sim.data.qvel[start:end], dtype=float)
            linear_speed = float(np.linalg.norm(velocity[:3]))
            angular_speed = float(np.linalg.norm(velocity[3:6]))
            obj["linear_speed_m_s"] = linear_speed
            obj["angular_speed_rad_s"] = angular_speed
            if obj_id not in self._organize_rest_trackers:
                self._organize_rest_trackers[obj_id] = PoseRestTracker(self.dt)
            obj.update(self._organize_rest_trackers[obj_id].update(
                timestamp=timestamp,
                position=self._obj_body_position(obj_id),
                orientation_wxyz=self._backend.sim.data.xquat[self._obj_body_ids[obj_id]],
                linear_speed_m_s=linear_speed,
                angular_speed_rad_s=angular_speed,
                blocked=obj_id == self._held_obj or self._releasing,
            ))

    def _sync_physics_state(self) -> None:
        if self._backend is None or not self._obj_body_ids:
            return
        # This runs before recorded callbacks; a second read at the same native
        # time is idempotent, including the post-step hook above.
        self._update_organize_rest_state()
        for obj in self._objects:
            obj_id = str(obj["id"])
            position = self._obj_body_position(obj_id)
            obj["xy"] = [float(position[0]), float(position[1])]
            obj["pose"]["xy"] = copy.deepcopy(obj["xy"])
            if obj["spec"]["kind"] == "Block" or (self.scene is not None and self.scene.table.get("mission_type") in ("d0", "d7", "d8")):
                assert self._backend is not None
                quaternion = np.asarray(
                    self._backend.sim.data.xquat[
                        self._obj_body_ids[obj_id]
                    ],
                    dtype=float,
                )
                obj["pose"]["yaw"] = float(
                    _yaw_from_wxyz(quaternion)
                )
                obj["pose"]["z"] = float(position[2] - TABLE_TOP_Z)
                obj["upright_error_rad"] = float(
                    _upright_error_from_wxyz(quaternion)
                )
                if obj["spec"].get("asset_ref") and self.scene.table.get("family") == "organize":
                    obj["rendered_bbox_xy_m"] = self._obj_rendered_bbox_xy(obj_id, obj["spec"])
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

    def _replace_last_diagnostics(self) -> None:
        if not self._trajectory.times:
            return
        for key, value in (
            ("held_obj", self._held_obj),
            ("gripper_command", float(self._gripper_command)),
            ("gripper_qpos", self._gripper_qpos().tolist()),
            ("token_qpos", self._obj_qpos_snapshot()),
            ("qpos", self._qpos()),
        ):
            values = self._trajectory.tool_extra.get(key)
            if values:
                values[-1] = copy.deepcopy(value)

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
        self._trajectory.tool_extra.setdefault("gripper_command", []).append(
            float(self._gripper_command)
        )
        self._trajectory.tool_extra.setdefault("gripper_qpos", []).append(
            self._gripper_qpos().tolist()
        )
        self._trajectory.tool_extra.setdefault("qpos", []).append(self._qpos())
        self._trajectory.tool_extra.setdefault("token_qpos", []).append(
            self._obj_qpos_snapshot()
        )

    def set_keyframe_callback(
        self, callback: Callable[[str, np.ndarray], None] | None
    ) -> None:
        self._keyframe_callback = callback

    def set_close_geometry_callback(
        self,
        callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        """Register probe telemetry emitted after close and before lift."""

        self._close_geometry_callback = callback

    def _capture_keyframe(self, label: str) -> None:
        if self._keyframe_callback is not None:
            self._keyframe_callback(str(label), self.render())

    @property
    def gripper_diagnostics(self) -> dict[str, Any]:
        self._require_reset()
        result = copy.deepcopy(self._api_diagnostics)
        result.update(
            {
                "command": float(self._gripper_command),
                "qpos": self._gripper_qpos().tolist(),
                "grasp_force": self.grasp_force,
                "close_steps": self.close_steps,
                "open_steps": self.open_steps,
                "grasp_insertion_margin": self.grasp_insertion_margin,
                "maximum_finger_inner_span_m": self._maximum_finger_span_m,
                "pregrasp_control_step_m": self._pregrasp_control_step_m,
                "lift_speed": self.lift_speed,
                "stall_debounce_steps": self.stall_debounce_steps,
                "stall_tolerance": self.stall_tolerance,
                "last_close_geometry": copy.deepcopy(
                    self._last_close_geometry
                ),
                "last_close_stall": copy.deepcopy(self._last_close_stall),
                "last_grasp_alignment": copy.deepcopy(
                    self._last_grasp_alignment
                ),
            }
        )
        return result

    @property
    def obj_qpos(self) -> dict[str, list[float]]:
        return copy.deepcopy(self._obj_qpos_snapshot())

    @property
    def initial_settled_obj_qpos(self) -> dict[str, list[float]]:
        return copy.deepcopy(self._initial_settled_obj_qpos)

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
        terminal = state["terminal_state"]
        if self._has_blocks and self._semantic_blocks is not None:
            semantic_state = self._semantic_blocks.state()
            actual_by_id = {
                str(obj["id"]): obj for obj in state["objects"]
            }
            block_states, support_graph = _physical_block_payload(
                semantic_state,
                actual_by_id,
                held_obj=self._held_obj,
            )
            release_events = [
                copy.deepcopy(event)
                for event in self._pick_place_events
                if event.get("kind") == "place"
                and event.get("block_id") is not None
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
                    "support_graph": copy.deepcopy(support_graph),
                    "block_states": copy.deepcopy(block_states),
                    "topple_events": copy.deepcopy(self._topple_events),
                    "stack_height_cap": BLOCK_STACK_HEIGHT_CAP,
                }
            )
        state["slip_events"] = copy.deepcopy(self._slip_events)
        state["gripper"] = {
            "command": float(self._gripper_command),
            "qpos": self._gripper_qpos().tolist(),
            "force_limit": self.grasp_force,
            "finger_span_m": self._maximum_finger_span_m,
            "pregrasp_control_step_m": self._pregrasp_control_step_m,
            "last_close_geometry": copy.deepcopy(self._last_close_geometry),
            "last_close_stall": copy.deepcopy(self._last_close_stall),
            "last_grasp_alignment": copy.deepcopy(
                self._last_grasp_alignment
            ),
            "uses_attachment_weld": False,
        }
        state["tool"]["gripper_command"] = float(self._gripper_command)
        terminal["slip_events"] = copy.deepcopy(self._slip_events)
        state["physical_state"] = copy.deepcopy(terminal)
        return state


__all__ = [
    "BLOCK_BAD_GRASP_YAW_THRESHOLD_RAD",
    "BLOCK_FINAL_DROP_HEIGHT",
    "BLOCK_PICK_MAX_YAW_STEPS",
    "BLOCK_PICK_YAW_CONTROL_TOLERANCE_RAD",
    "BLOCK_PLACE_YAW_TOLERANCE_RAD",
    "BLOCK_RELEASE_YAW_CONTROL_TOLERANCE_RAD",
    "BLOCK_TOOL_AXIS_TILT_TOLERANCE_RAD",
    "DEFAULT_APPROACH_CLEARANCE",
    "DEFAULT_CARRY_CLEARANCE",
    "DEFAULT_CLOSE_STEPS",
    "DEFAULT_DROP_HEIGHT",
    "DEFAULT_DROP_SETTLE_STEPS",
    "DEFAULT_GRASP_ALIGNMENT_TOLERANCE",
    "DEFAULT_GRASP_FORCE",
    "DEFAULT_GRASP_INSERTION_MARGIN",
    "DEFAULT_GRASP_SETTLE_STEPS",
    "DEFAULT_LIFT_SPEED",
    "DEFAULT_LIFT_THRESHOLD",
    "DEFAULT_MAX_YAW_STEP",
    "DEFAULT_MAX_YAW_STEPS",
    "DEFAULT_OPEN_STEPS",
    "DEFAULT_REST_SETTLE_STEPS",
    "DEFAULT_STALL_DEBOUNCE_STEPS",
    "DEFAULT_STALL_TOLERANCE",
    "DEFAULT_SLIP_DEBOUNCE_STEPS",
    "DEFAULT_SLIP_DISTANCE",
    "DEFAULT_YAW_TOLERANCE",
    "GRIPPER_CLOSE",
    "GRIPPER_HOLD",
    "GRIPPER_OPEN",
    "MAX_GRASP_ALIGNMENT_CORRECTION_ITERATIONS",
    "MAX_GRASP_ALIGNMENT_TOTAL_OFFSET_M",
    "MAX_RELEASE_YAW_CORRECTION_ITERATIONS",
    "RobotGripperEnv",
    'OBJECT_PICK_MAX_YAW_STEPS',
    "measured_fingertip_eef_target",
    "measured_block_pregrasp_admission",
    "grasp_planning_finger_span",
    "orientation_target_action",
    "parallel_jaw_midpoint_shift_model",
    "pick_closure_admission",
    "post_descent_grasp_admission",
    "pregrasp_command_settle_model",
    "tool_axis_descent_xy_shift",
    "tool_axis_tilt_rad",
    "vertical_tool_orientation",
    "yaw_alignment_step_budget",
]

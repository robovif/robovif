"""Deterministic settled-final-state evaluator over trusted simulator samples.

Real contacts (including both beam/lintel ends), uprightness, velocities,
release, and every unused object are checked for the last half second.
Earlier mistakes can be repaired. Fulfilled then undone fails.
"""

from __future__ import annotations
from vifbench.core.progress import report_progress
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.test_case import Task
from vifbench.envs.contact_mode import ContactMode
from . import design as d

XY_TOL = 0.003
Z_TOL = 0.001
UPRIGHT_RAD = math.radians(5)
MAX_LINEAR = 0.01
MAX_ANGULAR = 0.1
SETTLE_SECONDS = 0.5
MAX_PENETRATION = 0.001
SUPPORT_PLANE_TOL = 0.001
CUBE_ROTATIONS = Rotation.create_group("O").as_matrix()
FLAT_ROTATIONS = np.array(
    [np.diag(v) for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
)


def _cube_nearest_rotation(R):
    return CUBE_ROTATIONS[int(np.argmax(np.einsum("nij,ij->n", CUBE_ROTATIONS, R)))]


def _cube_center(p):
    q = p["quat"]
    R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    return np.asarray(p["xyz"]) + R @ np.array([0.0, 0.0, d.CUBE / 2])


def _flat_nearest_rotation(R):
    return FLAT_ROTATIONS[int(np.argmax(np.einsum("nij,ij->n", FLAT_ROTATIONS, R)))]


def _box_center(p, height):
    q = p["quat"]
    R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    return np.asarray(p["xyz"]) + R @ np.array([0.0, 0.0, height / 2])


@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict = field(default_factory=dict)
    violations: dict = field(default_factory=dict)
    notes: str = ""
    progress: float | None = None

    @property
    def metrics(self):
        return self.factor_metrics


def _pose_close(
    p,
    target,
    *,
    yaw=True,
    target_yaw=0.0,
    cube=False,
    flat_height=None,
    xy_tol=XY_TOL,
    z_tol=Z_TOL,
    angle_tol=UPRIGHT_RAD,
    per_axis_tilt=False,
):
    xyz = np.asarray(p["xyz"], float)
    q = np.asarray(p["quat"], float)
    if (
        xyz.shape != (3,)
        or q.shape != (4,)
        or not np.isfinite(np.r_[xyz, q]).all()
        or abs(np.linalg.norm(q) - 1) > 0.0001
    ):
        return False
    R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    if cube:
        xyz = xyz + R @ np.array([0.0, 0.0, d.CUBE / 2])
        target = np.asarray(target) + [0, 0, d.CUBE / 2]
        R = R @ _cube_nearest_rotation(R).T
    elif flat_height is not None:
        xyz = xyz + R @ np.array([0.0, 0.0, flat_height / 2])
        target = np.asarray(target) + [0, 0, flat_height / 2]
        R = R @ _flat_nearest_rotation(R).T
    angle = math.acos(float(np.clip(R[2, 2], -1, 1)))
    if per_axis_tilt:
        euler = Rotation.from_matrix(R).as_euler("xyz")
        angle = max(abs(euler[0]), abs(euler[1]))
    period = math.pi / 2 if cube else math.pi
    yaw_error = abs(math.atan2(R[1, 0], R[0, 0]) - target_yaw) % period
    yaw_error = min(yaw_error, period - yaw_error)
    return bool(
        np.linalg.norm(xyz[:2] - target[:2]) <= xy_tol
        and abs(xyz[2] - target[2]) <= z_tol
        and angle <= angle_tol
        and (not yaw or yaw_error <= angle_tol)
    )


def _required_rows(scene, mission, poses):
    """The construction centre is inferred from its colours, as in the mockup."""
    mt, p = mission["mission_type"], mission["parameters"]
    if mt == "train_cargo":
        return d.placements(mt, p, scene.table["build_frame"]["origin"]), 0.0
    colors = p["decks"] if mt == "bridge" else p["caps"]
    centres = [
        (
            _box_center(poses[c], d.BEAM[2])
            if mt == "bridge"
            else np.asarray(poses[c]["xyz"])
        )[:2]
        for c in colors
    ]
    origin = np.mean(centres, axis=0)
    headings = []
    for pid in colors if mt == "bridge" else ["lintel"]:
        q = poses[pid]["quat"]
        R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        headings.append(math.remainder(math.atan2(R[1, 0], R[0, 0]), math.pi))
    heading = float(np.mean(headings))
    rotation = np.array(
        [
            [math.cos(heading), -math.sin(heading)],
            [math.sin(heading), math.cos(heading)],
        ]
    )
    rows = d.placements(mt, p, [0, 0])
    for row in rows:
        row["xyz"][:2] = (origin + rotation @ np.asarray(row["xyz"][:2])).tolist()
    return rows, heading


def _placement_count(
    scene,
    mission,
    frame,
    rows,
    heading,
    *,
    max_penetration=MAX_PENETRATION,
    penetration_tol=0.0,
):
    """Map required rows to pieces within tolerance, on the mat and resting on their supports."""
    poses = frame["poses"]
    tolerance = dict(xy_tol=0.006, z_tol=0.004, angle_tol=math.radians(8),
                     target_yaw=heading, per_axis_tilt=True)
    specs = {s["id"]: s for s, _ in scene.parts}
    mat_half = np.array((0.395 / 2, 0.056 / 2) if mission["mission_type"] == "bridge"
                        else (0.290 / 2, 0.080 / 2))
    mapping = {}
    for row in rows:
        pid = row["id"]
        candidates = ([p for p in poses if p.startswith("cube") and p not in mapping.values()]
                      if pid.startswith("cube") else [pid])
        for actual in candidates:
            height = specs[actual]["size"][2]
            if not _pose_close(poses[actual], row["xyz"], cube=pid.startswith("cube"),
                               flat_height=height if specs[actual]["size"][0] > 0.1 else None,
                               **tolerance):
                continue
            center = _box_center(poses[actual], height)
            bottom = center[2] - height / 2
            q = poses[actual]["quat"]
            rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            half = np.abs(rotation) @ (np.asarray(specs[actual]["size"]) / 2)
            if np.any(np.abs(center[:2] - scene.table["build_frame"]["origin"]) + half[:2] > mat_half + 1e-9):
                continue
            if all((lower == "table" or lower in mapping)
                   and _supported(
                       frame,
                       actual,
                       mapping.get(lower, lower),
                       bottom,
                       max_penetration=max_penetration,
                       penetration_tol=penetration_tol,
                   )
                   for lower in row["supports"]):
                mapping[pid] = actual
                break
    return mapping


def placement_mapping(
    scene,
    mission,
    frame,
    *,
    max_penetration=MAX_PENETRATION,
    penetration_tol=0.0,
):
    """Best bridge/castle placement mapping over the two accepted assembly frames.

    The scene's build frame is always accepted; the frame inferred from the coloured
    top pieces is accepted when its heading is within 15 degrees. Progress counts the
    mapped rows; success requires every row mapped. Returns (mapping, rows).
    """
    poses = frame["poses"]
    inferred, heading = _required_rows(scene, mission, poses)
    canonical = d.placements(mission["mission_type"], mission["parameters"],
                             scene.table["build_frame"]["origin"])
    candidates = [(canonical, 0.0)]
    if abs(heading) <= math.radians(15):
        candidates.append((inferred, heading))
    best = None
    for rows, angle in candidates:
        mapping = _placement_count(
            scene,
            mission,
            frame,
            rows,
            angle,
            max_penetration=max_penetration,
            penetration_tol=penetration_tol,
        )
        if best is None or len(mapping) > len(best[0]):
            best = (mapping, rows)
    return best


def _supported(frame, upper, lower, bottom, *, max_penetration=MAX_PENETRATION, penetration_tol=0.0):
    """Positive normal force at the bottom face, against the named support.

    Counting two different support bodies also proves that a beam is supported
    at both ends: the cube-pier footprints are disjoint and checked separately.
    """
    for c in frame["interval_contacts"]:
        if {c["a"], c["b"]} != {upper, lower}:
            continue
        if (
            c["force"] > 0.005
            and abs(c["normal"][2]) > 0.7
            and abs(c["xyz"][2] - bottom) <= SUPPORT_PLANE_TOL
            and c["distance"] >= -(max_penetration + penetration_tol)
        ):
            return True
    return False


def _support_patch(upper, lower, upper_size, lower_size, heading):
    """Original construction minimum: 10 x 22 mm and 220 square mm overlap."""

    def corners(pose, size):
        q = pose["quat"]
        R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        if size[0] == size[1] == d.CUBE:
            R = R @ _cube_nearest_rotation(R).T
        elif size[0] > 0.1:
            R = R @ _flat_nearest_rotation(R).T
        centre = _box_center(pose, size[2])[:2]
        yaw = math.atan2(R[1, 0], R[0, 0])
        rot = np.array(
            [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        )
        return [
            centre + rot @ (np.array(v) * np.asarray(size[:2]) / 2)
            for v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]

    polygon = corners(upper, upper_size)
    clip = corners(lower, lower_size)

    def side(p, a, b):
        return float(np.cross(b - a, p - a))

    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not polygon:
            return False
        output = []
        previous = polygon[-1]
        old = side(previous, a, b)
        for point in polygon:
            current = side(point, a, b)
            if (current >= 0) != (old >= 0):
                output.append(previous + old / (old - current) * (point - previous))
            if current >= 0:
                output.append(point)
            previous, old = point, current
        polygon = output
    if not polygon:
        return False
    area = (
        abs(
            sum(
                float(np.cross(a, b))
                for a, b in zip(polygon, polygon[1:] + polygon[:1])
            )
        )
        / 2
    )
    rot = np.array(
        [
            [math.cos(heading), math.sin(heading)],
            [-math.sin(heading), math.cos(heading)],
        ]
    )
    widths = np.ptp(np.asarray(polygon) @ rot.T, axis=0)
    return bool(
        widths[0] >= 0.010 - 1e-9
        and widths[1] >= 0.022 - 1e-9
        and area >= 0.000220 - 1e-12
    )


def _footprints_apart(a, b, size_a, size_b, gap=0.001):
    """Exact projected convex footprints, including corner-to-edge clearance."""

    def footprint(pose, size):
        q = pose["quat"]
        rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        centre = _box_center(pose, size[2])
        vertices = np.array(
            [(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
        )
        points = sorted(
            set(map(tuple, (centre + (vertices * size) @ rotation.T)[:, :2]))
        )

        def cross(o, p, q):
            return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

        lower, upper = [], []
        for point in points:
            while len(lower) > 1 and cross(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        for point in reversed(points):
            while len(upper) > 1 and cross(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        return np.asarray(lower[:-1] + upper[:-1])

    polygons = [footprint(a, np.asarray(size_a)), footprint(b, np.asarray(size_b))]
    separated = False
    for polygon in polygons:
        for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
            axis = np.array([q[1] - p[1], p[0] - q[0]])
            projections = [shape @ axis for shape in polygons]
            if (
                max(
                    projections[0].min() - projections[1].max(),
                    projections[1].min() - projections[0].max(),
                )
                > 0
            ):
                separated = True
    if not separated:
        return False
    distance = float("inf")
    for first, second in (polygons, polygons[::-1]):
        for point in first:
            for p, q in zip(second, np.roll(second, -1, axis=0)):
                edge = q - p
                t = float(np.clip(np.dot(point - p, edge) / np.dot(edge, edge), 0, 1))
                distance = min(distance, float(np.linalg.norm(point - p - t * edge)))
    return distance >= gap - 1e-12


def _check_frame(frame, scene, mission, max_penetration=MAX_PENETRATION, penetration_tol=0.0):
    mt, p = mission["mission_type"], mission["parameters"]
    origin = scene.table["build_frame"]["origin"]
    poses = frame["poses"]
    ids = set(scene.part_ids())
    if set(poses) != ids or set(frame["velocities"]) != ids:
        return "object inventory"
    rows, heading = _required_rows(scene, mission, poses)
    tolerance = (
        dict(
            xy_tol=0.006,
            z_tol=0.004,
            angle_tol=math.radians(8),
            target_yaw=heading,
            per_axis_tilt=True,
        )
        if mt != "train_cargo"
        else {}
    )
    if frame["held"] or any(
        "gripper" in (c["a"], c["b"])
        for c in frame["interval_contacts"] + frame["contacts"]
    ):
        return "not released"
    for pid, v in frame["velocities"].items():
        if not np.isfinite(v["linear"] + v["angular"]).all():
            return "non-finite velocity"
        motion = frame["interval_motion"][pid]
        if (
            not np.isfinite([motion["translation"], motion["rotation"]]).all()
            or min(motion.values()) < 0
        ):
            return "invalid motion bounds"
        if (
            motion["translation"] >= MAX_LINEAR * 0.05
            or motion["rotation"] >= MAX_ANGULAR * 0.05
        ):
            return "not settled"
    if not np.isfinite(frame["penetration"]) or frame["penetration"] > max_penetration + penetration_tol:
        return f"interpenetration above {max_penetration * 1000:g} mm"
    if mt != "train_cargo":
        # Bridge and castle success uses progress's placement rule: every
        # required row within tolerance of the build frame or of the frame inferred
        # from the coloured top pieces, on the mat and resting on its supports.
        mapping, _ = placement_mapping(
            scene, mission, frame, max_penetration=max_penetration, penetration_tol=penetration_tol
        )
        if len(mapping) != len(rows):
            return "pier or tower geometry"
        used = set(mapping.values())
    else:
        mapping = {}
        for row in rows:
            pid = row["id"]
            if not _pose_close(poses[pid], row["xyz"], **tolerance):
                return f"ordered piece pose {pid}: {poses[pid]}"
            mapping[pid] = pid
        used = set(mapping.values())
        for row in rows:
            for lower in row["supports"]:
                if not _supported(
                    frame,
                    row["id"],
                    mapping.get(lower, lower),
                    row["xyz"][2],
                    max_penetration=max_penetration,
                    penetration_tol=penetration_tol,
                ):
                    return "missing load-bearing contact"
    specs = {spec["id"]: spec for spec, _ in scene.parts}
    starts = {spec["id"]: [*pose["xy"], pose.get("z", 0)] for spec, pose in scene.parts}
    unused = ids - used
    if mt == "train_cargo":
        start_yaw = {spec["id"]: pose["yaw"] for spec, pose in scene.parts}
        if any(
            not _pose_close(poses[pid], starts[pid], target_yaw=start_yaw[pid])
            for pid in unused
        ):
            return "unused container moved"
        if any(
            not _supported(frame, pid, "table", 0, max_penetration=max_penetration, penetration_tol=penetration_tol)
            for pid in unused
        ):
            return "unused container unsupported"
    else:
        sizes = {}
        flat_heights = {
            spec["id"]: spec["size"][2]
            for spec, _ in scene.parts
            if spec["size"][0] > 0.1
        }
        for spec, _ in scene.parts:
            q = poses[spec["id"]]["quat"]
            R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            sizes[spec["id"]] = np.abs(R) @ np.asarray(spec["size"])
        for pid in unused:
            pos = (
                _cube_center(poses[pid]) - [0, 0, d.CUBE / 2]
                if pid.startswith("cube")
                else (
                    _box_center(poses[pid], flat_heights[pid])
                    - [0, 0, flat_heights[pid] / 2]
                    if pid in flat_heights
                    else poses[pid]["xyz"]
                )
            )
            # Unused pieces may be rearranged but must be separate, upright,
            # resting on the table, in the free supply area off the mat.
            if not _pose_close(
                poses[pid],
                [pos[0], pos[1], 0],
                yaw=False,
                cube=pid.startswith("cube"),
                flat_height=flat_heights.get(pid),
            ):
                return "unused piece not on table"
            half = sizes[pid] / 2
            mat_half = (
                (0.395 / 2, 0.056 / 2) if mt == "bridge" else (0.290 / 2, 0.080 / 2)
            )
            outside = (
                abs(pos[0] - origin[0]) - half[0] > mat_half[0] + 0.003
                or abs(pos[1] - origin[1]) - half[1] > mat_half[1] + 0.003
            )
            if not outside:
                return "extra piece in build area"
            table_half = scene.table["size"]
            if abs(pos[0]) + half[0] > table_half[0] or abs(pos[1]) + half[1] > table_half[1]:
                return "unused piece off table"
            if not _supported(
                frame, pid, "table", 0, max_penetration=max_penetration, penetration_tol=penetration_tol
            ):
                return "unused piece unsupported"
        for a in unused:
            for b in ids - {a}:
                pa = (
                    _cube_center(poses[a])
                    if a.startswith("cube")
                    else (
                        _box_center(poses[a], flat_heights[a])
                        if a in flat_heights
                        else poses[a]["xyz"]
                    )
                )
                pb = (
                    _cube_center(poses[b])
                    if b.startswith("cube")
                    else (
                        _box_center(poses[b], flat_heights[b])
                        if b in flat_heights
                        else poses[b]["xyz"]
                    )
                )
                # AABB separation is a cheap sufficient condition. Overlap
                # requires the true footprint distance, not a rejection.
                if (
                    abs(pa[0] - pb[0]) < (sizes[a][0] + sizes[b][0]) / 2 + 0.001
                    and abs(pa[1] - pb[1]) < (sizes[a][1] + sizes[b][1]) / 2 + 0.001
                ):
                    if not _footprints_apart(
                        poses[a], poses[b], specs[a]["size"], specs[b]["size"]
                    ):
                        return "unused pieces not apart"
    return None


class BlockBuildEvaluator:
    supports_contact_mode = True

    def __init__(self, *, require_budget=True, contact_mode=ContactMode.STRICT):
        if not isinstance(contact_mode, ContactMode):
            raise TypeError("contact mode must be a ContactMode enum")
        self.contact_mode = contact_mode
        self.require_budget = require_budget

    @report_progress("block_build")
    def score(self, trajectory, final_state, task):
        mission = task.mission if isinstance(task, Task) else task
        from vifbench.core.scene import Scene

        try:
            scene = Scene.from_dict(final_state["scene"])
        except (ValueError, TypeError, KeyError):
            return Evaluation(False, 0.0, notes="invalid scene identity")
        if (
            isinstance(task, Task)
            and task.test_scene is not None
            and task.test_scene.canonical_json() != scene.canonical_json()
        ):
            return Evaluation(False, 0.0, notes="rollout scene differs from task scene")
        frames = trajectory.tool_extra.get("block_frames", [])

        def fail(reason):
            return Evaluation(False, 0.0, violations={reason: 1}, notes=reason)

        if not frames:
            return fail("missing simulator samples")
        try:
            pen_limit = self.contact_mode.penetration_limit_m
            pen_tol = 0.0 if self.contact_mode is ContactMode.STRICT else 1e-9
            maximum = 0.0
            for frame in frames:
                penetration = float(frame["penetration"])
                reported = float(frame["max_penetration"])
                if (
                    not np.isfinite([penetration, reported]).all()
                    or min(penetration, reported) < 0
                    or reported + 1e-12 < maximum
                    or reported + 1e-12 < penetration
                ):
                    return fail("inconsistent penetration history")
                maximum = reported
                if max(penetration, reported) > pen_limit + pen_tol:
                    return fail(
                        f"invalid physics: penetration above {pen_limit * 1000:g} mm during rollout"
                    )
            if len(frames) != final_state["step_count"] or not np.allclose(
                [f["t"] for f in frames],
                np.arange(1, len(frames) + 1) * 0.05,
                rtol=0,
                atol=1e-8,
            ):
                return fail("incomplete simulator log")
            if frames[-1] != final_state["frame"]:
                return fail("terminal state mismatch")
            expected = final_state.get("judgement_step")
            if self.require_budget:
                from .budget import step_budget

                if mission["mission_type"] in ("bridge", "castle"):
                    from .construction_budget import step_budget as construction_step_budget
                    published = construction_step_budget(mission["mission_type"], required=False)
                else:
                    published = step_budget(required=False)
                if published is None:
                    return fail("unmeasured judgement step budget")
                if type(expected) is not int or expected != published:
                    return fail("judgement budget differs from measured receipt")
            if expected is not None and len(frames) != expected:
                return fail("incomplete rollout")
            end = frames[-1]["t"]
            tail = [f for f in frames if f["t"] > end - SETTLE_SECONDS + 1e-9]
            if len(tail) < 10:
                return fail("short settle interval")
            for f in tail:
                if "interval_contacts" not in f:
                    return fail("missing interval evidence")
                for c in f["interval_contacts"]:
                    if len(c["xyz"]) != 3 or len(c["normal"]) != 3:
                        return fail("invalid interval contact shape")
                    if (
                        not np.isfinite(
                            [c["force"], c["distance"], *c["xyz"], *c["normal"]]
                        ).all()
                        or c["force"] < 0
                    ):
                        return fail("invalid interval contact")
                reason = (
                    _check_frame(f, scene, mission, pen_limit)
                    if pen_tol == 0.0
                    else _check_frame(f, scene, mission, pen_limit, pen_tol)
                )
                if reason:
                    return fail(reason)
        except (ValueError, TypeError, KeyError, IndexError):
            return fail("invalid simulator state")
        return Evaluation(
            True,
            1.0,
            factor_metrics=dict(settled=1.0, physical_support=1.0),
            notes="released and settled with physical supports",
        )

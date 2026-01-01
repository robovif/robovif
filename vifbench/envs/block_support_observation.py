"""Pure observed BOX-face support geometry; no family targets or simulator writes.

Eligibility (including the existing upright policy) belongs to the caller.
Projection is a release-plane hypothesis, never proof of physical contact.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class BoxObservation:
    """Native collision geom centre/rotation, not a body-root pose.

    semantic_reference_top_z is in the caller's local semantic frame and
    is only compared/grouped; this helper never adds a world table offset.
    """
    id: str
    geom_id: int
    center: Sequence[float]
    rotation: Sequence[Sequence[float]]
    half_sizes: Sequence[float]
    semantic_reference_top_z: float
    eligible: bool = True
    held: bool = False
    valid: bool = True


@dataclass(frozen=True)
class TableObservation:
    """Actual rectangular top plane: center is ON the surface in world XYZ."""
    geom_id: int
    center: Sequence[float]
    rotation: Sequence[Sequence[float]]
    half_sizes_xy: Sequence[float]
    semantic_reference_top_z: float
    id: str = "__table__"
    eligible: bool = True


@dataclass(frozen=True)
class ContactObservation:
    """Native contact geometry and compressive scalar normal force."""
    geom1: int
    geom2: int
    point: Sequence[float]
    normal_from_geom1_to_geom2: Sequence[float]
    distance: float
    normal_force: float


def _transform(center, rotation, epsilon):
    c, r = np.asarray(center, dtype=float), np.asarray(rotation, dtype=float)
    if c.shape != (3,) or r.shape != (3, 3) or not np.isfinite(c).all() or not np.isfinite(r).all():
        raise ValueError("invalid world BOX transform")
    # Rotation validity is numerical, not an additional upright admission.
    if not np.allclose(r.T @ r, np.eye(3), atol=max(epsilon, 1e-8), rtol=0) or np.linalg.det(r) <= 0:
        raise ValueError("BOX rotation must be a proper orthonormal transform")
    return c, r


def _face(center, rotation, half_xy, reference_z, epsilon):
    c, r = _transform(center, rotation, epsilon)
    h = np.asarray(half_xy, dtype=float)
    if h.shape != (2,) or not np.isfinite(h).all() or np.any(h <= 0) or not np.isfinite(reference_z):
        raise ValueError("invalid support face dimensions/reference")
    n = r[:, 2]
    if n[2] <= epsilon:
        raise ValueError("support top must face upward for downward projection")
    vertices = np.array([c + r[:, 0]*x + r[:, 1]*y for x, y in
                         ((-h[0], -h[1]), (h[0], -h[1]), (h[0], h[1]), (-h[0], h[1]))])
    return {"center": c, "normal": n, "vertices": vertices,
            "reference_z": float(reference_z)}


def _box_face(box, top, epsilon):
    c, r = _transform(box.center, box.rotation, epsilon)
    h = np.asarray(box.half_sizes, dtype=float)
    if h.shape != (3,) or not np.isfinite(h).all() or np.any(h <= 0):
        raise ValueError("invalid BOX half sizes")
    return _face(c + (1 if top else -1)*r[:, 2]*h[2], r, h[:2],
                 box.semantic_reference_top_z, epsilon)


def _cross(a, b):
    return float(a[0]*b[1] - a[1]*b[0])


def _clip(subject, clip, epsilon):
    """Convex CCW polygon intersection, expressed in world XY."""
    output = [np.asarray(p).copy() for p in subject]
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        source, output = output, []
        if not source:
            break
        edge = b-a
        previous = source[-1]
        dp = _cross(edge, previous-a)
        for current in source:
            dc = _cross(edge, current-a)
            if (dc >= -epsilon) != (dp >= -epsilon):
                denominator = dp-dc
                if abs(denominator) > epsilon:
                    output.append(previous + (dp/denominator)*(current-previous))
            if dc >= -epsilon:
                output.append(current)
            previous, dp = current, dc
    return np.asarray(output, dtype=float).reshape(-1, 2)


def _area(poly):
    if len(poly) < 3:
        return 0.
    return abs(sum(_cross(a, b) for a, b in zip(poly, np.roll(poly, -1, axis=0))))/2


def _height(face, xy):
    n, c = face["normal"], face["center"]
    points = np.asarray(xy)
    return c[2] - ((points[..., 0]-c[0])*n[0] + (points[..., 1]-c[1])*n[1])/n[2]


def _inside(face, xy, epsilon):
    polygon = face["vertices"][:, :2]
    return all(_cross(b-a, xy-a) >= -epsilon for a, b in zip(polygon, np.roll(polygon, -1, axis=0)))


def observe_block_support(
    child: BoxObservation,
    parents: Sequence[BoxObservation],
    table: TableObservation | None,
    contacts: Sequence[ContactObservation],
    *,
    geometry_epsilon: float,
    vertical_tolerance: float,
) -> dict:
    """Return observed single/multiple-parent release context or fail closed.

    Contact normals must be MuJoCo's geom1-to-geom2 direction. The normal
    force therefore acts on geom2 in that direction and on geom1 opposite.
    Face-point checks include the reported contact separation/penetration
    and caller's numerical tolerance, never a settled-position allowance.
    Native BOX manifolds can report half the geometric penetration at their
    midpoint. Do not equate that scalar with the distance between face planes.
    In projection mode every overlap
    vertex of a parent top must be below the child's measured bottom.
    """
    eps, tol = float(geometry_epsilon), float(vertical_tolerance)
    if not np.isfinite([eps, tol]).all() or eps < 0 or tol < 0:
        raise ValueError("geometry epsilon and vertical tolerance must be finite/nonnegative")
    result = {"scope": "none", "allowed_parent_ids": [], "supports": [],
              "semantic_reference_top_z": None, "reason": None,
              "projection_is_contact_evidence": False,
              "actual_geometry_frame": "world",
              "semantic_reference_frame": "caller_semantic_local_z"}
    if not child.eligible or not child.valid:
        return {**result, "reason": "ineligible_child"}
    try:
        bottom = _box_face(child, False, eps)
    except ValueError:
        return {**result, "reason": "invalid_child_geometry"}
    entries = []
    seen_ids, seen_geoms = {child.id}, {child.geom_id}
    for parent in parents:
        if parent.id == child.id or parent.geom_id == child.geom_id:
            continue
        if not parent.eligible or not parent.valid or parent.held:
            continue
        if parent.id in seen_ids or parent.geom_id in seen_geoms:
            return {**result, "scope": "ambiguous", "reason": "duplicate_parent_identity"}
        seen_ids.add(parent.id)
        seen_geoms.add(parent.geom_id)
        try:
            top = _box_face(parent, True, eps)
        except ValueError:
            return {**result, "scope": "ambiguous", "reason": "invalid_eligible_parent_geometry"}
        entries.append((parent.id, parent.geom_id, top))
    if table is not None and table.eligible:
        if table.id in seen_ids or table.geom_id in seen_geoms:
            return {**result, "scope": "ambiguous", "reason": "duplicate_table_identity"}
        try:
            top = _face(table.center, table.rotation, table.half_sizes_xy,
                        table.semantic_reference_top_z, eps)
            entries.append((table.id, table.geom_id, top))
        except ValueError:
            return {**result, "scope": "ambiguous", "reason": "invalid_eligible_table_geometry"}
    candidates = []
    for parent_id, geom_id, top in entries:
        overlap = _clip(bottom["vertices"][:, :2], top["vertices"][:, :2], eps)
        if _area(overlap) <= eps*eps:
            continue
        parent_z, child_z = _height(top, overlap), _height(bottom, overlap)
        support = {"parent_id": parent_id, "geom_id": geom_id,
                   "overlap_xy": overlap.tolist(), "overlap_area_m2": _area(overlap),
                   "parent_top_vertices_world": top["vertices"].tolist(),
                   "parent_top_normal_world": top["normal"].tolist(),
                   "parent_top_z_at_overlap": parent_z.tolist(),
                   "child_bottom_z_at_overlap": child_z.tolist(),
                   "semantic_reference_top_z": top["reference_z"],
                   "contact_indices": [], "contact_points_xy": [], "minimum_vertical_gap_m": float(np.min(child_z-parent_z))}
        for index, contact in enumerate(contacts):
            if (contact.geom1, contact.geom2) == (geom_id, child.geom_id):
                sign = 1
            elif (contact.geom1, contact.geom2) == (child.geom_id, geom_id):
                sign = -1
            else:
                continue
            point = np.asarray(contact.point, dtype=float)
            normal = np.asarray(contact.normal_from_geom1_to_geom2, dtype=float)*sign
            if (point.shape != (3,) or normal.shape != (3,) or
                    not np.isfinite(point).all() or not np.isfinite(normal).all() or
                    not np.isfinite([contact.distance, contact.normal_force]).all()):
                continue
            if normal[2] <= 0 or not (contact.normal_force >= .01 or contact.distance <= -1e-6):
                continue
            # Native contact points can be midpoints between penetrating
            # surfaces. Intersect the native contact-normal line with each
            # actual face before testing its footprint. Orthogonal projection
            # along a different face normal can move a real edge contact out
            # of that face; a world-Z projection fails for tilted contacts.
            parent_offset = float(np.dot(point-top["center"], top["normal"]))
            child_offset = float(np.dot(point-bottom["center"], bottom["normal"]))
            parent_direction = float(np.dot(normal, top["normal"]))
            child_direction = float(np.dot(normal, bottom["normal"]))
            if parent_direction <= eps or child_direction <= eps:
                continue
            parent_point = point - normal*(parent_offset/parent_direction)
            child_point = point - normal*(child_offset/child_direction)
            if not _inside(top, parent_point[:2], eps) or not _inside(bottom, child_point[:2], eps):
                continue
            face_tolerance = abs(float(contact.distance)) + tol + eps
            if abs(parent_offset) > face_tolerance:
                continue
            if abs(child_offset) > face_tolerance:
                continue
            # Keep the point on the geometrically appropriate sides of both
            # faces. A bogus negative distance cannot turn separated faces
            # into support, but its magnitude is not a native plane-gap oracle.
            distance = float(contact.distance)
            if distance < 0 and (parent_offset > tol+eps or child_offset < -tol-eps):
                continue
            if distance > 0 and (parent_offset < -tol-eps or child_offset > tol+eps):
                continue
            if distance == 0 and (abs(parent_offset) > tol+eps or abs(child_offset) > tol+eps):
                continue
            support["contact_indices"].append(index)
            # The full projected overlap remains a release-plane hypothesis.
            # Current stability uses only force-bearing native contact points,
            # so one tilted edge cannot become a full-face support polygon.
            support["contact_points_xy"].append(point[:2].tolist())
        support["strictly_below_child_bottom"] = bool(np.all(parent_z <= child_z+eps))
        candidates.append(support)
    contacting = [s for s in candidates if s["contact_indices"]]
    if contacting:
        selected, scope = contacting, "contact"
    else:
        below = [s for s in candidates if s["strictly_below_child_bottom"]]
        if not below:
            return {**result, "reason": "no_contact_or_below_overlap"}
        by_id = {parent_id: top for parent_id, _, top in entries}
        for i, first in enumerate(below):
            for second in below[i+1:]:
                common = _clip(np.asarray(first["overlap_xy"]), np.asarray(second["overlap_xy"]), eps)
                if _area(common) <= eps*eps:
                    continue
                difference = _height(by_id[first["parent_id"]], common)-_height(by_id[second["parent_id"]], common)
                if np.min(difference) < -eps and np.max(difference) > eps:
                    return {**result, "scope": "ambiguous", "reason": "crossing_projected_support_planes"}
        nearest = min(below, key=lambda s: s["minimum_vertical_gap_m"])
        # All physically highest/tied candidates must name the same semantic
        # plane. Lower table/floor planes are not co-supports of a raised beam.
        tied = [s for s in below if abs(s["minimum_vertical_gap_m"] - nearest["minimum_vertical_gap_m"]) <= tol]
        references = [s["semantic_reference_top_z"] for s in tied]
        if max(references)-min(references) > tol:
            return {**result, "scope": "ambiguous", "reason": "inconsistent_projected_reference_planes"}
        selected = [s for s in below if abs(s["semantic_reference_top_z"]-nearest["semantic_reference_top_z"]) <= tol]
        scope = "projection"
    references = [s["semantic_reference_top_z"] for s in selected]
    if max(references)-min(references) > tol:
        return {**result, "scope": "ambiguous", "reason": "inconsistent_contact_reference_planes"}
    selected.sort(key=lambda s: s["parent_id"])
    return {**result, "scope": scope, "supports": selected,
            "allowed_parent_ids": [s["parent_id"] for s in selected],
            "semantic_reference_top_z": references[0],
            "child_bottom_vertices_world": bottom["vertices"].tolist()}

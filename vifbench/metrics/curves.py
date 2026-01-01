"""Metrics and utilities for sampled planar curves.

Paths are finite floating-point arrays of shape ``(N, 2)``. Timestamp arrays
have shape ``(N,)`` and are strictly increasing.
"""

from __future__ import annotations

import numpy as np


def _as_path(path: np.ndarray, name: str = "path") -> np.ndarray:
    array = np.asarray(path, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_times(times: np.ndarray, n: int) -> np.ndarray:
    array = np.asarray(times, dtype=float)
    if array.ndim != 1 or len(array) != n:
        raise ValueError("times must have shape (N,) matching the path")
    if not np.all(np.isfinite(array)):
        raise ValueError("times must contain only finite values")
    if len(array) > 1 and np.any(np.diff(array) <= 0.0):
        raise ValueError("times must be strictly increasing")
    return array


def resample_polyline(path: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline at uniformly spaced arc-length positions."""

    points = _as_path(path)
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be a positive integer")
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if len(points) == 0:
        raise ValueError("path must contain at least one point")
    if len(points) == 1:
        return np.repeat(points, n, axis=0)

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total_length = float(cumulative[-1])
    if total_length == 0.0:
        return np.repeat(points[:1], n, axis=0)
    keep = np.concatenate(([True], segment_lengths > 0.0))
    distances = cumulative[keep]
    vertices = points[keep]
    targets = np.linspace(0.0, total_length, n)
    result = np.empty((n, 2), dtype=float)
    result[:, 0] = np.interp(targets, distances, vertices[:, 0])
    result[:, 1] = np.interp(targets, distances, vertices[:, 1])
    return result


def path_length(path: np.ndarray) -> float:
    points = _as_path(path)
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def discrete_frechet(p: np.ndarray, q: np.ndarray) -> float:
    """Return the standard discrete Fréchet distance."""

    first = _as_path(p, "p")
    second = _as_path(q, "q")
    if len(first) == 0 or len(second) == 0:
        raise ValueError("p and q must each contain at least one point")
    previous = np.empty(len(second), dtype=float)
    for i, point_p in enumerate(first):
        current = np.empty(len(second), dtype=float)
        for j, point_q in enumerate(second):
            distance = float(np.linalg.norm(point_p - point_q))
            if i == 0 and j == 0:
                current[j] = distance
            elif i == 0:
                current[j] = max(current[j - 1], distance)
            elif j == 0:
                current[j] = max(previous[j], distance)
            else:
                current[j] = max(
                    min(previous[j], previous[j - 1], current[j - 1]), distance
                )
        previous = current
    return float(previous[-1])


def dtw_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Return Euclidean dynamic-time-warping cost per alignment step."""

    first = _as_path(p, "p")
    second = _as_path(q, "q")
    if len(first) == 0 or len(second) == 0:
        raise ValueError("p and q must each contain at least one point")
    costs = np.full((len(first), len(second)), np.inf, dtype=float)
    lengths = np.zeros((len(first), len(second)), dtype=np.int64)
    for i, point_p in enumerate(first):
        for j, point_q in enumerate(second):
            local = float(np.linalg.norm(point_p - point_q))
            if i == 0 and j == 0:
                costs[i, j] = local
                lengths[i, j] = 1
                continue
            predecessors: list[tuple[float, int]] = []
            if i > 0 and j > 0:
                predecessors.append((costs[i - 1, j - 1], lengths[i - 1, j - 1]))
            if i > 0:
                predecessors.append((costs[i - 1, j], lengths[i - 1, j]))
            if j > 0:
                predecessors.append((costs[i, j - 1], lengths[i, j - 1]))
            cost, length = min(predecessors, key=lambda item: (item[0], item[1]))
            costs[i, j] = cost + local
            lengths[i, j] = length + 1
    return float(costs[-1, -1] / lengths[-1, -1])


def winding_number(path: np.ndarray, point: np.ndarray) -> float:
    """Return signed accumulated winding around a point, in turns."""

    points = _as_path(path)
    center = np.asarray(point, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("point must be a finite array of shape (2,)")
    if len(points) < 2:
        return 0.0
    relative = points - center
    if np.any(np.all(relative == 0.0, axis=1)):
        raise ValueError("winding is undefined when the path touches point")
    starts = relative[:-1]
    ends = relative[1:]
    cross = starts[:, 0] * ends[:, 1] - starts[:, 1] * ends[:, 0]
    dot = np.einsum("ij,ij->i", starts, ends)
    return float(np.arctan2(cross, dot).sum() / (2.0 * np.pi))


def landmark_visitation(
    path: np.ndarray, landmarks: np.ndarray, radius: float
) -> list[int]:
    """Return landmark indices in the order their neighborhoods are entered."""

    points = _as_path(path)
    sites = _as_path(landmarks, "landmarks")
    if not np.isscalar(radius) or not np.isfinite(radius) or radius < 0.0:
        raise ValueError("radius must be a finite non-negative scalar")
    if len(points) == 0 or len(sites) == 0:
        return []
    previous_inside = np.zeros(len(sites), dtype=bool)
    visited: list[int] = []
    for point in points:
        inside = np.linalg.norm(sites - point, axis=1) <= radius
        visited.extend(int(index) for index in np.flatnonzero(inside & ~previous_inside))
        previous_inside = inside
    return visited


def visitation_order_score(visited: list[int], target_order: list[int]) -> float:
    """Return normalized LCS, reserving 1.0 for an exact match."""

    actual = list(visited)
    target = list(target_order)
    if actual == target:
        return 1.0
    if not target:
        return 0.0
    previous = np.zeros(len(target) + 1, dtype=np.int64)
    for actual_item in actual:
        current = np.zeros(len(target) + 1, dtype=np.int64)
        for j, target_item in enumerate(target, start=1):
            current[j] = (
                previous[j - 1] + 1
                if actual_item == target_item
                else max(previous[j], current[j - 1])
            )
        previous = current
    score = float(previous[-1] / len(target))
    return float(np.nextafter(1.0, 0.0)) if score == 1.0 else score


def speed_profile(path: np.ndarray, times: np.ndarray) -> np.ndarray:
    points = _as_path(path)
    timestamps = _as_times(times, len(points))
    if len(points) < 2:
        return np.empty(0, dtype=float)
    return np.linalg.norm(np.diff(points, axis=0), axis=1) / np.diff(timestamps)


def dwell_segments(
    path: np.ndarray,
    times: np.ndarray,
    speed_thresh: float,
    min_duration: float,
) -> list[tuple[float, float, np.ndarray]]:
    """Return contiguous low-speed intervals meeting a duration threshold."""

    points = _as_path(path)
    timestamps = _as_times(times, len(points))
    if not np.isscalar(speed_thresh) or not np.isfinite(speed_thresh) or speed_thresh < 0.0:
        raise ValueError("speed_thresh must be a finite non-negative scalar")
    if not np.isscalar(min_duration) or not np.isfinite(min_duration) or min_duration < 0.0:
        raise ValueError("min_duration must be a finite non-negative scalar")
    if len(points) < 2:
        return []
    is_dwell = speed_profile(points, timestamps) < speed_thresh
    segments: list[tuple[float, float, np.ndarray]] = []
    start: int | None = None
    for interval, low_speed in enumerate(is_dwell):
        if low_speed and start is None:
            start = interval
        at_end = interval == len(is_dwell) - 1
        if start is not None and (not low_speed or at_end):
            end = interval if low_speed and at_end else interval - 1
            t_start = float(timestamps[start])
            t_end = float(timestamps[end + 1])
            if t_end - t_start >= min_duration:
                segments.append((t_start, t_end, points[start : end + 2].mean(axis=0)))
            start = None
    return segments


def _points_in_polygon(points: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    inside = np.zeros(len(points), dtype=bool)
    on_boundary = np.zeros(len(points), dtype=bool)
    scale = max(1.0, float(np.max(np.abs(vertices))))
    tolerance = np.finfo(float).eps * scale * 16.0
    for index in range(len(vertices)):
        start = vertices[index]
        end = vertices[(index + 1) % len(vertices)]
        edge = end - start
        relative = points - start
        cross = edge[0] * relative[:, 1] - edge[1] * relative[:, 0]
        projection = relative @ edge
        squared_length = float(edge @ edge)
        if squared_length == 0.0:
            on_boundary |= np.linalg.norm(relative, axis=1) <= tolerance
            continue
        on_boundary |= (
            (np.abs(cross) <= tolerance)
            & (projection >= -tolerance)
            & (projection <= squared_length + tolerance)
        )
        crosses_y = (start[1] > points[:, 1]) != (end[1] > points[:, 1])
        if start[1] != end[1]:
            intersection_x = (
                (end[0] - start[0])
                * (points[:, 1] - start[1])
                / (end[1] - start[1])
                + start[0]
            )
            inside ^= crosses_y & (points[:, 0] < intersection_x)
    return inside | on_boundary


def region_violations(
    path: np.ndarray, times: np.ndarray, regions: list[dict]
) -> dict[str, int | float]:
    """Count entries and estimate time spent in the union of regions."""

    points = _as_path(path)
    timestamps = _as_times(times, len(points))
    inside_any = np.zeros(len(points), dtype=bool)
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError("each region must be a dictionary")
        if region.get("kind") == "disc":
            center = np.asarray(region.get("center"), dtype=float)
            radius = region.get("radius")
            if center.shape != (2,) or not np.all(np.isfinite(center)):
                raise ValueError("disc center must be a finite array of shape (2,)")
            if not np.isscalar(radius) or not np.isfinite(radius) or radius < 0.0:
                raise ValueError("disc radius must be a finite non-negative scalar")
            inside_any |= np.linalg.norm(points - center, axis=1) <= radius
        elif region.get("kind") == "polygon":
            vertices = _as_path(region.get("vertices"), "polygon vertices")
            if len(vertices) < 3:
                raise ValueError("a polygon must have at least three vertices")
            inside_any |= _points_in_polygon(points, vertices)
        else:
            raise ValueError("region kind must be 'disc' or 'polygon'")
    if len(points) == 0:
        return {"count": 0, "time_in_region": 0.0}
    entries = int(inside_any[0]) + int(np.count_nonzero(~inside_any[:-1] & inside_any[1:]))
    occupancy = 0.5 * (inside_any[:-1].astype(float) + inside_any[1:].astype(float))
    return {
        "count": entries,
        "time_in_region": float(np.sum(np.diff(timestamps) * occupancy)),
    }


def direction_agreement(p: np.ndarray, q: np.ndarray) -> float:
    """Return mean tangent-direction agreement in ``[-1, 1]``."""

    first = _as_path(p, "p")
    second = _as_path(q, "q")
    if len(first) == 0 or len(second) == 0:
        raise ValueError("p and q must each contain at least one point")
    first_samples = resample_polyline(first, 64)
    second_samples = resample_polyline(second, 64)
    first_tangents = np.diff(first_samples, axis=0)
    second_tangents = np.diff(second_samples, axis=0)
    forward_error = float(np.sum((first_samples - second_samples) ** 2))
    reverse_error = float(np.sum((first_samples - second_samples[::-1]) ** 2))
    if reverse_error < forward_error:
        second_tangents = second_tangents[::-1]
    first_norms = np.linalg.norm(first_tangents, axis=1)
    second_norms = np.linalg.norm(second_tangents, axis=1)
    valid = (first_norms > 0.0) & (second_norms > 0.0)
    if not np.any(valid):
        return 0.0
    cosines = np.einsum(
        "ij,ij->i", first_tangents[valid], second_tangents[valid]
    ) / (first_norms[valid] * second_norms[valid])
    return float(np.clip(np.mean(cosines), -1.0, 1.0))

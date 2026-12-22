"""NumPy-only trajectory metrics shared by family evaluators."""

from .curves import (
    direction_agreement,
    discrete_frechet,
    dtw_distance,
    dwell_segments,
    landmark_visitation,
    path_length,
    region_violations,
    resample_polyline,
    speed_profile,
    visitation_order_score,
    winding_number,
)

__all__ = [
    "direction_agreement",
    "discrete_frechet",
    "dtw_distance",
    "dwell_segments",
    "landmark_visitation",
    "path_length",
    "region_violations",
    "resample_polyline",
    "speed_profile",
    "visitation_order_score",
    "winding_number",
]

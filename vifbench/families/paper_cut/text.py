from __future__ import annotations

from typing import Any

from vifbench.core.axes import c2_video, c4c_corrective

from .common import cutouts_for_ids


# The physical pane is 960 mm wide by 480 mm high. The centre of a
# cutout, not its bounding-box edge, is described; pane thirds remain fixed
# under kit jitter. Bins are left-closed, with boundary ties going upward.
HORIZONTAL_BOUNDS_M = (-0.30, -0.16, -0.04, 0.04, 0.16, 0.30)
HORIZONTAL_WORDS = (
    "near the left edge", "in the left third",
    "left of center",
    "centered horizontally",
    "right of center",
    "in the right third", "near the right edge",
)
VERTICAL_BOUNDS_M = (-0.08, -0.02, 0.02, 0.08)
VERTICAL_WORDS = (
    "in the lower third", "below midheight",
    "at midheight",
    "above midheight", "in the upper third",
)
# Representatives for the PUBLISHED placement region (about +/- .35, .11),
# used only to audit precision loss, never supplied to an ordinary policy.
HORIZONTAL_CENTERS_M = (-0.325, -0.23, -0.10, 0.0, 0.10, 0.23, 0.325)
VERTICAL_CENTERS_M = (-0.10, -0.05, 0.0, 0.05, 0.10)


def ordinary_placement_bins(xy: list[float]) -> tuple[int, int]:
    from bisect import bisect_right

    x, y = xy
    return bisect_right(HORIZONTAL_BOUNDS_M, x), bisect_right(VERTICAL_BOUNDS_M, y)


def ordinary_placement_text(placements: dict[str, list[float]]) -> str:
    """Each named motif's centre, upright and released on the glass.

    Left/right of centre specialize the middle horizontal third;
    below/above midheight specialize the middle vertical third. No sibling index,
    dict iteration order, scene jitter or random synonym affects the words.
    """
    clauses = []
    for part_id, _motif, name in cutouts_for_ids(placements):
        across, up = ordinary_placement_bins(placements[part_id])
        clauses.append(
            f"the {name} {HORIZONTAL_WORDS[across]}, {VERTICAL_WORDS[up]}"
        )
    return "On the window, stick " + "; ".join(clauses) + ", all upright and released."


def _clause(shape_name: str, xy: list[float]) -> str:
    x_cm = xy[0] * 100.0
    y_cm = xy[1] * 100.0
    x_word = "right" if x_cm >= 0 else "left"
    y_word = "up" if y_cm >= 0 else "down"
    return (
        f"the {shape_name} cutout {abs(x_cm):.1f} cm {x_word} and "
        f"{abs(y_cm):.1f} cm {y_word} from the window center"
    )


def placement_text(placements: dict[str, list[float]]) -> str:
    """Coordinates spelled out in words: the honest cost of describing a
    continuous 2-D arrangement in language (C4). The roster comes from the
    placements themselves, so an easy two-cutout episode names two."""
    clauses = [
        _clause(shape_name, list(placements[part_id]))
        for part_id, _sides, shape_name in cutouts_for_ids(placements)
    ]
    return "Stick " + "; ".join(clauses) + "."


def corrective_text(placements: dict[str, list[float]]) -> str:
    body = placement_text(placements)
    return (
        "The video is only a default arrangement. Instead, "
        + body[0].lower()
        + body[1:]
    )


def compile_text(cell: Any, placements: dict[str, list[float]]) -> str | None:
    if cell.c == c2_video:
        return None
    if cell.c == c4c_corrective:
        return "Instead of the video's arrangement, " + ordinary_placement_text(placements).lower()
    return ordinary_placement_text(placements)


__all__ = ["compile_text", "corrective_text", "placement_text", "ordinary_placement_text"]

from __future__ import annotations

from typing import Any

from vifbench.core.axes import Cell, c1_text, c3_redundant


# Heights refer to the lamp head's scored pivot.
# In the fully straightened reference lamp, the base hinge is 60 mm above
# the desk, the lower arm is 200 mm long and the upper arm is 170 mm long.
# This is a fixed reference, not the elbow's height in the requested pose.
DESK_HEIGHT_MM = 720.0
HEIGHT_CENTERS_MM = (110.0, 160.0, 210.0, 260.0, 302.5, 345.0, 387.5, 430.0)
HEIGHT_BOUNDS_MM = tuple((a + b) / 2 for a, b in zip(HEIGHT_CENTERS_MM, HEIGHT_CENTERS_MM[1:]))
HEIGHT_WORDS = (
    "one quarter", "three eighths", "one half", "three fifths",
    "seven tenths", "four fifths", "nine tenths", "all",
)
# Azimuth increases from room right toward room back. Each word has a
# circular sector of width 22.5 degrees, centred on the indicated bearing.
TURN_STEP_DEG = 22.5
TURN_WORDS = (
    "straight right", "right and slightly toward the back",
    "diagonally back and right", "back and slightly to the right",
    "straight back", "back and slightly to the left",
    "diagonally back and left", "left and slightly toward the back",
    "straight left", "left and slightly toward the front",
    "diagonally forward and left", "forward and slightly to the left",
    "straight forward", "forward and slightly to the right",
    "diagonally forward and right", "right and slightly toward the front",
)
TILT_CENTERS_DEG = (-90.0, -67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5, 90.0)
TILT_BOUNDS_DEG = tuple((a + b) / 2 for a, b in zip(TILT_CENTERS_DEG, TILT_CENTERS_DEG[1:]))
TILT_WORDS = (
    "nearly straight down", "steeply down", "diagonally down", "slightly down",
    "level", "slightly up", "diagonally up", "steeply up", "nearly straight up",
)


def ordinary_head_bins(goal_head: dict[str, Any]) -> tuple[int, int, int]:
    """Stable height / horizontal turn / vertical tilt bins; upper ties win.

    Keep the horizontal turn even near vertical: a steeply tilted beam
    still has a horizontal bearing. Only an EXACT pole has no bearing;
    canonicalise that irrelevant angle rather than invent distinctions.
    """
    from bisect import bisect_right

    height = bisect_right(HEIGHT_BOUNDS_MM, float(goal_head["height_mm"]) - DESK_HEIGHT_MM)
    elevation = float(goal_head["elevation_deg"])
    turn = int((float(goal_head["azimuth_deg"]) % 360.0 + TURN_STEP_DEG / 2) // TURN_STEP_DEG) % len(TURN_WORDS)
    if abs(elevation) == 90.0:
        turn = 0
    return height, turn, bisect_right(TILT_BOUNDS_DEG, elevation)


def ordinary_head_text(goal_head: dict[str, Any]) -> str:
    """describe every scored head freedom in a fixed everyday vocabulary.

    The fully straightened lamp defines its highest reach above the desk
    (430 mm). Height bin boundaries are unchanged; their labels give simple
    fractions of that full height. Front/back/left/right are room-relative
    as seen standing at the front of the desk, never camera-relative. Word
    precision and remaining ambiguity are measured in language_all_REPORT.md.
    """
    height, turn, tilt = ordinary_head_bins(goal_head)
    elevation = float(goal_head["elevation_deg"])
    # The pole bin also includes steep nonvertical beams. State their turn
    # separately so "straight up/down" cannot discard the horizontal freedom.
    aim = f"turn its beam {TURN_WORDS[turn]} and tilt it {TILT_WORDS[tilt]}"
    if abs(elevation) == 90.0:
        aim = "point its beam straight " + ("up" if elevation > 0 else "down")
    return (
        f"Facing the desk from the front, raise the lamp head to about {HEIGHT_WORDS[height]} "
        f"of its full height above the desk, then {aim}."
    )


def head_text(goal_head: dict[str, Any]) -> str:
    """d7_head wording: the goal is the lamp HEAD, stated on the grids
    the goal bank quantised it onto, so the sentence is always exactly
    as precise as the scored goal is. The grids are the ROW's
    (common.HEAD_PARAMS): 5 cm / 15 deg / 10 deg on the five-joint row,
    2.5 cm / 15 deg / 5 deg on the planar easy row, whose coarser
    inherited grid had collapsed its goal vocabulary. Nothing here
    needs the grid -- the goal already arrives quantised, and %g prints
    whatever precision it carries."""

    height_cm = float(goal_head["height_mm"]) / 10.0
    azimuth = float(goal_head["azimuth_deg"])
    elevation = float(goal_head["elevation_deg"])
    return (
        f"Nudge the desk lamp, joint by joint, until its head sits "
        f"{height_cm:g} cm above the floor and its beam aims at azimuth "
        f"{azimuth:g} deg, elevation {elevation:g} deg. Azimuth is measured "
        "in the table plane from the +x axis and elevation above the "
        "horizontal; which joints get you there is up to you, and the "
        "lamp only moves where it is pushed."
    )


def compile_head_text(cell: Cell, goal_head: dict[str, Any]) -> str | None:
    if cell.c == c1_text or cell.c == c3_redundant:
        return ordinary_head_text(goal_head)
    return None


__all__ = ["compile_head_text", "head_text", "ordinary_head_text"]

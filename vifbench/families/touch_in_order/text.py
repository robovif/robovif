from __future__ import annotations

from typing import Any


CORRECTION_FORMS = (
    "skip",
    "swap_last_two",
    "touch_twice_instead",
    "do_first",
)

# d7 relations, worded in the robot's frame (the Panda stands at -x facing +x,
# visible in every view): the generator's "right" (+x) is the side away from
# the robot, its "above" (+y) the robot's left.  "Directly" = within the
# row / column tolerance (relation_touch.ROW_TOLERANCE_M, 25 mm; the toys are
# 4-6 cm wide).  ``{anchor}`` is the anchor toy's description.
RELATION_PHRASES = {
    "nearest-right-same-row": "the nearest toy directly beyond {anchor}, on the side away from the robot",
    "nearest-above-same-column": "the nearest toy directly to the robot's left of {anchor}",
    "nearest-euclidean": "the toy nearest to {anchor}",
}


# Toy descriptions as rendered (vifbench/envs/toys.py body colours under the
# cozy scene).  Nouns are unique, so no two toys of a scene can share a
# description; colour words follow the dominant body colour.
TOY_DESCRIPTIONS = {
    "duck": "yellow duck",
    "ladybug": "red ladybug",
    "frog": "green frog",
    "whale": "blue whale",
    "mushroom": "red mushroom",
    "hedgehog": "brown hedgehog",
    "bee": "yellow bee",
    "cat": "teal cat",
    "penguin": "dark blue penguin",
    "chick": "orange chick",
    "bear": "pink bear",
    "turtle": "green turtle",
    "mouse": "purple mouse",
    "fish": "cyan fish",
    "snail": "purple snail",
    "robot": "magenta robot",
}


def toy_names(scene: Any) -> dict[str, str]:
    """Part id -> "the <toy description>" for a touch_in_order scene, as the
    robot execution backend renders it.

    The mapping is the scene's own toy designs (``toy_assignment``), the
    ones the renderer draws, so text and pixels cannot disagree.  Raises if the scene does not render
    as toys, if two parts would share a description, or if a toy carries a
    colour override the text cannot name."""

    from vifbench.envs.touch_toys import toy_assignment, toys_applicable

    if not toys_applicable(scene):
        raise ValueError("toy text needs a touch_in_order scene (one that renders as toys)")
    for spec, _pose in scene.parts:
        if spec.get("toy_color") is not None or spec.get("toy_mono"):
            raise ValueError("toy text cannot describe colour-overridden or mono toys")
    assignment = toy_assignment(scene)
    names = {part_id: f"the {TOY_DESCRIPTIONS[toy]}" for part_id, toy in assignment.items()}
    if len(set(names.values())) != len(names):
        raise ValueError("two toys of one scene share a description")
    return names


def _sequence(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", then ".join(names)


def order_text(order: list[str], toys: dict[str, str]) -> str:
    """"Touch the yellow duck, then the red ladybug, in exactly that order. Do
    not touch any other toy." (``toys`` from :func:`toy_names`)."""

    return (
        f"Touch {_sequence([toys[part_id] for part_id in order])}, in exactly that order. "
        "Do not touch any other toy."
    )


def subset_text(selection: list[str], toys: dict[str, str]) -> str:
    """d1: the selected toys, listed alphabetically (no order is implied)."""
    names = sorted(toys[part_id] for part_id in selection)
    if len(names) == 1:
        listing = names[0]
    elif len(names) == 2:
        listing = " and ".join(names)
    else:
        listing = ", ".join(names[:-1]) + f" and {names[-1]}"
    return (
        f"Touch exactly these toys, in any order: {listing}. "
        "Do not touch any other toy."
    )


def subset_correction_text(correction: dict[str, Any], toys: dict[str, str]) -> str:
    return (
        "Follow the video instruction, but also touch "
        f"{toys[str(correction['add'])]}, and skip "
        f"{toys[str(correction['remove'])]}."
    )


def relation_phrase(relation: str, anchor: str) -> str:
    try:
        return RELATION_PHRASES[relation].format(anchor=anchor)
    except KeyError as exc:
        raise ValueError(f"unknown public relation: {relation!r}") from exc


def relation_text(relation: str, anchor: str) -> str:
    return f"Touch {relation_phrase(relation, anchor)}. Touch exactly one toy."


def relation_correction_text(relation: str, anchor: str) -> str:
    return (
        "Follow the video instruction, but instead touch "
        f"{relation_phrase(relation, anchor)}."
    )


def timed_press_text(order: list[str], long_index: int, toys: dict[str, str]) -> str:
    """d6: the fixed order by toy, and which press is held long."""
    return (
        f"Touch {_sequence([toys[part_id] for part_id in order])}, in that order. "
        f"Hold the press on {toys[order[long_index]]} for 2.0 seconds and keep the other "
        "presses short. Do not touch any other toy."
    )


def timed_press_correction_text(order: list[str], long_index: int, toys: dict[str, str]) -> str:
    return (
        "Ignore the demonstrated press durations; make only the press on "
        f"{toys[order[long_index]]} long."
    )


def correction_text(correction: dict[str, Any], toys: dict[str, str]) -> str:
    kind = correction["type"]
    if kind == "skip":
        return f"Follow the demonstrated order, but skip {toys[correction['x']]}."
    if kind == "swap_last_two":
        return "Follow the demonstrated order, but swap the last two touches."
    if kind == "touch_twice_instead":
        return (
            f"Follow the demonstrated order, but instead of touching {toys[correction['x']]}, "
            f"touch {toys[correction['y']]} twice at that step."
        )
    if kind == "do_first":
        return f"Follow the demonstrated order, but do {toys[correction['z']]} first."
    raise ValueError(f"unknown correction form: {kind!r}")


# ---------------------------------------------------------------- hard level (press by position)
# Best-effort ordinary language: the toys are identical, so a
# toy is named by where it stands, in the robot's frame (the Panda stands at
# -x facing +x; +y is the robot's left), with the 3 x 3 zones of
# ``split.hard_zone``.  Inside a zone holding several toys the toy is named by
# its rank from the robot's left.  The sentence names each toy uniquely in the
# test scene (asserted by the generator), but a zone is a coarse region: it is
# the best-effort sentence, the coordinate sentence is ``position_technical_text``.
_HARD_ROWS = ("near", "middle", "far")
_HARD_COLS = ("right", "centre", "left")
_ORDINALS = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th")


def position_names(scene: Any) -> dict[str, str]:
    """Part id -> best-effort ordinary description of where the toy stands."""
    from .split import hard_zone

    points = {str(spec["id"]): [float(v) for v in pose["xy"]] for spec, pose in scene.parts}
    zones = {pid: hard_zone(xy) for pid, xy in points.items()}
    names = {}
    for pid, zone in zones.items():
        row, col = divmod(zone, 3)
        area = f"{_HARD_ROWS[row]}-{_HARD_COLS[col]} area"
        peers = sorted((p for p in zones if zones[p] == zone), key=lambda p: -points[p][1])
        if len(peers) == 1:
            names[pid] = f"the toy in the {area}"
        else:
            names[pid] = (f"the {_ORDINALS[peers.index(pid)]} of the {len(peers)} toys in the {area} "
                          "counting from the robot's left")
    if len(set(names.values())) != len(names):
        raise ValueError("two toys of one hard scene share a position description")
    return names


def position_order_text(order: list[str], scene: Any) -> str:
    names = position_names(scene)
    return (
        "All the toys look the same. Seen from the robot, the table is split into near, middle and far rows "
        "and right, centre and left columns. "
        f"Press {_sequence([names[p] for p in order])}, in exactly that order. Do not touch any other toy."
    )


def position_technical_text(order: list[str], scene: Any) -> str:
    points = {str(spec["id"]): pose["xy"] for spec, pose in scene.parts}
    return (
        "Press the toys at these table (x, y) positions in metres, in this order: "
        + ", then ".join(f"({points[p][0]:.3f}, {points[p][1]:.3f})" for p in order)
        + ". Do not touch any other toy. The origin is the table centre; +x points away from the robot "
        "and +y to the robot's left."
    )

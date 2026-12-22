"""The 22 families of the benchmark (in 12 family groups, the rows of the paper's results tables) and how each selects its environments.

A key names a family group and a family, e.g. ``bookcase_shelves/advanced``. Internally a family is chosen by one of: a
level variable (``VIF_TOUCH_LEVEL``, ``VIF_COLORING_LEVEL``, ``VIF_JUMP_START_LEVEL``, ``VIF_ORGANIZE_MISSION_TYPE``,
``VIF_WANDWORK_MISSION_TYPE``), a mission type passed to the generator (organize, block_build, train_cargo, wandwork) or
a difficulty profile (the four furniture family groups and jump_start). Public names follow the paper: basic and advanced
difficulty levels; Touch Object and Touch Spatial.
"""
from __future__ import annotations

from contextlib import contextmanager
import os


def _family(family, cell, *, mission_type=None, profile=None, env=None, frame_level=None, identity, frozen_name, k=3):
    return dict(family=family, cell=cell, mission_type=mission_type, profile=profile, env=dict(env or {}),
                frame_level=frame_level, identity=identity, frozen_name=frozen_name, k=k)


D2, D3, D5, D7, D10 = "a1.b1.c2.d2", "a1.b1.c2.d3", "a1.b1.c2.d5", "a1.b1.c2.d7", "a1.b1.c2.d10"

# identity: (mission field, expected value) checked on every sibling of a generated or frozen case; None means the
# field is absent (Touch Object missions carry no level field).
# k: siblings per test case. Jump Start basic has two cars, so only two orders of the clamps exist and K = 2.
FAMILIES = {
    "touch_in_order/object": _family("touch_in_order", D2, env={"VIF_TOUCH_LEVEL": "easy"},
                                     identity=("level", None), frozen_name="touch_object"),
    "touch_in_order/spatial": _family("touch_in_order", D2, env={"VIF_TOUCH_LEVEL": "hard"},
                                      identity=("level", "hard"), frozen_name="touch_spatial"),
    "organize/copy_placement": _family("organize", D7, mission_type="copy_placement",
                                       env={"VIF_ORGANIZE_MISSION_TYPE": "copy_placement"},
                                       identity=("mission_type", "copy_placement"), frozen_name="organize_copy"),
    "organize/desk_zones": _family("organize", D7, mission_type="desk_zones",
                                   env={"VIF_ORGANIZE_MISSION_TYPE": "desk_zones"},
                                   identity=("mission_type", "desk_zones"), frozen_name="organize_desk"),
    "pour_manner/pour_tea": _family("pour_manner", D2, identity=("mission_type", "pour_tea"), frozen_name="pour_manner"),
    "coloring/basic": _family("coloring", D10, env={"VIF_COLORING_LEVEL": "easy"}, frame_level="easy",
                              identity=("mission_type", "color_regions"), frozen_name="coloring_basic"),
    "coloring/advanced": _family("coloring", D10, env={"VIF_COLORING_LEVEL": "hard"}, frame_level="hard",
                                 identity=("mission_type", "color_regions"), frozen_name="coloring"),
    "block_build/bridge": _family("block_build", D7, mission_type="bridge", identity=("mission_type", "bridge"),
                                  frozen_name="bridge"),
    "block_build/castle": _family("block_build", D7, mission_type="castle", identity=("mission_type", "castle"),
                                  frozen_name="castle"),
    "train_cargo/load": _family("train_cargo", D7, mission_type="load", identity=("mission_type", "load"),
                                frozen_name="train_cargo"),
    "wandwork/route": _family("wandwork", D5, mission_type="route", env={"VIF_WANDWORK_MISSION_TYPE": "route"},
                              identity=("mission_type", "route"), frozen_name="wandwork_route"),
    "wandwork/circling": _family("wandwork", D5, mission_type="circling", env={"VIF_WANDWORK_MISSION_TYPE": "circling"},
                                 identity=("mission_type", "circling"), frozen_name="wandwork_circling"),
    "jump_start/basic": _family("jump_start", D7, profile="easy", env={"VIF_JUMP_START_LEVEL": "easy"},
                                identity=("mission_type", "easy"), frozen_name="jump_start_basic", k=2),
    "jump_start/advanced": _family("jump_start", D7, profile="hard", env={"VIF_JUMP_START_LEVEL": "hard"},
                                   identity=("mission_type", "hard"), frozen_name="jump_start_advanced"),
    "bookcase_shelves/basic": _family("bookcase_shelves", D7, profile="easy", identity=("mission_type", "d7_slots"),
                                      frozen_name="bookcase_basic"),
    "bookcase_shelves/advanced": _family("bookcase_shelves", D7, profile="hard", identity=("mission_type", "d7_pins"),
                                         frozen_name="bookcase_advanced"),
    "box_modules/basic": _family("box_modules", D7, profile="easy", identity=("mission_type", "d7_shape"),
                                 frozen_name="box_basic"),
    "box_modules/advanced": _family("box_modules", D7, profile="hard", identity=("mission_type", "d7_shape"),
                                    frozen_name="box_advanced"),
    "desk_lamp/basic": _family("desk_lamp", D7, profile="easy", identity=("mission_type", "d7_head"),
                               frozen_name="desk_lamp_basic"),
    "desk_lamp/advanced": _family("desk_lamp", D7, profile="base", identity=("mission_type", "d7_head"),
                                  frozen_name="desk_lamp_advanced"),
    "paper_cut/basic": _family("paper_cut", D3, profile="easy", identity=("mission_type", "d3_placement"),
                               frozen_name="paper_cut_basic"),
    "paper_cut/advanced": _family("paper_cut", D3, profile="hard", identity=("mission_type", "d3_placement"),
                                  frozen_name="paper_cut_advanced"),
}

_FURNITURE_GROUPS = frozenset({"bookcase_shelves", "box_modules", "desk_lamp", "paper_cut"})
_PROCESS_GROUPS = frozenset({"touch_in_order", "pour_manner", "train_cargo", "wandwork", "jump_start"})
RESULT_FAMILIES: tuple[str, ...] = tuple(
    key for key, entry in FAMILIES.items() if entry["family"] not in _PROCESS_GROUPS
)
PROCESS_FAMILIES: tuple[str, ...] = tuple(
    key for key, entry in FAMILIES.items() if entry["family"] in _PROCESS_GROUPS
)
SUITES: dict[str, tuple[str, ...]] = {
    "all": tuple(FAMILIES),
    "result": RESULT_FAMILIES,
    "process": PROCESS_FAMILIES,
}
# Backward-compatible alias for pre-terminology-sync imports.
SUBFAMILIES = FAMILIES

# Family groups whose two families share a mission type: the difficulty level is read from the case itself (coloring
# missions carry ``level: "easy"`` at the basic level; the furniture family groups' level follows from the environment,
# as for their published step budgets).
_LEVEL_FROM_CASE = ("coloring", "bookcase_shelves", "box_modules", "desk_lamp", "paper_cut")


def _expected_level(key):
    family, name = key.split("/")
    return ("easy" if name == "basic" else "hard") if family in _LEVEL_FROM_CASE else None


def case_level(case, family):
    """``easy`` (basic) or ``hard`` (advanced) for a family in ``_LEVEL_FROM_CASE``."""
    if family == "coloring":
        levels = {str(task.mission.get("level", "hard")) for task in case.tasks}
        if len(levels) != 1:
            raise ValueError("coloring siblings disagree on their difficulty level")
        return levels.pop()
    from vifbench.eval.budgets import budget_key

    return budget_key(case)[2]


_LEVEL_VARIABLES = sorted({name for entry in FAMILIES.values() for name in entry["env"]})


def _entry(key):
    try:
        return FAMILIES[key]
    except (KeyError, TypeError):
        raise ValueError(f"unknown family {key!r}; valid keys: {', '.join(FAMILIES)}") from None


def frame_family(key):
    """(family_group, level) for ``vifbench.eval.policy_frames``: which 224 x 224 view the family's training data used."""
    entry = _entry(key)
    return entry["family"], entry["frame_level"]


def policy_view(key):
    """How the evaluator's frame becomes the 224 x 224 policy frame: center_crop, full_frame_area or full_frame_box."""
    from vifbench.eval.policy_frames import training_frame_transform

    family, level = frame_family(key)
    return training_frame_transform(family, level)


def renders_policy_size(key):
    """True when the family's policy frame is a native 224 x 224 render (the center_crop view)."""
    from vifbench.eval.policy_frames import CENTER_CROP

    return policy_view(key) == CENTER_CROP


def to_policy_frame(key, frame):
    """One native RGB frame of this family as the 224 x 224 frame its training data used."""
    from vifbench.eval.policy_frames import policy_frame_224

    family, level = frame_family(key)
    return policy_frame_224(family, frame, level)


def siblings(key):
    return _entry(key)["k"]


@contextmanager
def environment(key):
    """Set exactly this family's level variables (and clear every other level variable) for the duration."""
    entry = _entry(key)
    previous = {name: os.environ.get(name) for name in _LEVEL_VARIABLES}
    for name in _LEVEL_VARIABLES:
        os.environ.pop(name, None)
    os.environ.update(entry["env"])
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def published_seeds(key, split):
    entry = _entry(key)
    from vifbench.eval.splits import normalize_split, seed_ranges

    split = normalize_split(split)
    with environment(key):
        spans = seed_ranges(entry["family"], split, mission_type=entry["mission_type"], profile=entry["profile"])
    return [seed for lo, hi in spans for seed in range(lo, hi)]


def generate_case(key, split, seed, condition="video"):
    entry = _entry(key)
    if condition not in ("video", "text"):
        raise ValueError("condition must be video or text")
    from vifbench.eval.splits import generate_test_case

    cell = entry["cell"].replace(".c2.", ".c1.") if condition == "text" else entry["cell"]
    options = {"mission_type": entry["mission_type"]} if entry["mission_type"] else {}
    with environment(key):
        case = generate_test_case(entry["family"], seed, cell, split=split, profile=entry["profile"], **options)
    check_identity(case, key)
    return case


def check_identity(case, key):
    entry = _entry(key)
    field, value = entry["identity"]
    if case.k != entry["k"] or len(case.tasks) != entry["k"]:
        raise ValueError(f"family {key} has K={entry['k']} siblings per test case, got {case.k}")
    for task in case.tasks:
        mission = task.mission
        family = mission.get("family", "touch_in_order")
        if family != entry["family"] or mission.get(field) != value:
            raise ValueError(f"test case does not match family {key}: {family}, {field}={mission.get(field)!r}")
    expected = _expected_level(key)
    if expected is not None:
        level = case_level(case, entry["family"])
        if level != expected:
            raise ValueError(f"test case does not match family {key}: its difficulty level is "
                             f"{'basic' if level == 'easy' else 'advanced'}")

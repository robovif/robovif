"""The 22 subfamilies of the benchmark (the rows of the paper's results tables) and how each selects its environments.

A key names a family and a subfamily, e.g. ``bookcase_shelves/advanced``. Internally a subfamily is chosen by one of: a
level variable (``VIF_TOUCH_LEVEL``, ``VIF_COLORING_LEVEL``, ``VIF_JUMP_START_LEVEL``, ``VIF_ORGANIZE_MISSION_TYPE``,
``VIF_WANDWORK_MISSION_TYPE``), a mission type passed to the generator (organize, block_build, train_cargo, wandwork) or
a difficulty profile (the four furniture families and jump_start). Public names follow the paper: basic and advanced
difficulty levels; Touch Object and Touch Spatial.
"""
from __future__ import annotations

from contextlib import contextmanager
import os


def _subfamily(family, cell, *, mission_type=None, profile=None, env=None, frame_level=None, identity, frozen_name, k=3):
    return dict(family=family, cell=cell, mission_type=mission_type, profile=profile, env=dict(env or {}),
                frame_level=frame_level, identity=identity, frozen_name=frozen_name, k=k)


D2, D3, D5, D7, D10 = "a1.b1.c2.d2", "a1.b1.c2.d3", "a1.b1.c2.d5", "a1.b1.c2.d7", "a1.b1.c2.d10"

# identity: (mission field, expected value) checked on every sibling of a generated or frozen case; None means the
# field is absent (Touch Object missions carry no level field).
# k: siblings per test case. Jump Start basic has two cars, so only two orders of the clamps exist and K = 2.
SUBFAMILIES = {
    "touch_in_order/object": _subfamily("touch_in_order", D2, env={"VIF_TOUCH_LEVEL": "easy"},
                                    identity=("level", None), frozen_name="touch_object"),
    "touch_in_order/spatial": _subfamily("touch_in_order", D2, env={"VIF_TOUCH_LEVEL": "hard"},
                                     identity=("level", "hard"), frozen_name="touch_spatial"),
    "organize/copy_placement": _subfamily("organize", D7, mission_type="copy_placement",
                                      env={"VIF_ORGANIZE_MISSION_TYPE": "copy_placement"},
                                      identity=("mission_type", "copy_placement"), frozen_name="organize_copy"),
    "organize/desk_zones": _subfamily("organize", D7, mission_type="desk_zones",
                                  env={"VIF_ORGANIZE_MISSION_TYPE": "desk_zones"},
                                  identity=("mission_type", "desk_zones"), frozen_name="organize_desk"),
    "pour_manner/pour_tea": _subfamily("pour_manner", D2, identity=("mission_type", "pour_tea"), frozen_name="pour_manner"),
    "coloring/basic": _subfamily("coloring", D10, env={"VIF_COLORING_LEVEL": "easy"}, frame_level="easy",
                             identity=("mission_type", "color_regions"), frozen_name="coloring_basic"),
    "coloring/advanced": _subfamily("coloring", D10, env={"VIF_COLORING_LEVEL": "hard"}, frame_level="hard",
                                identity=("mission_type", "color_regions"), frozen_name="coloring"),
    "block_build/bridge": _subfamily("block_build", D7, mission_type="bridge", identity=("mission_type", "bridge"),
                                 frozen_name="bridge"),
    "block_build/castle": _subfamily("block_build", D7, mission_type="castle", identity=("mission_type", "castle"),
                                 frozen_name="castle"),
    "train_cargo/load": _subfamily("train_cargo", D7, mission_type="load", identity=("mission_type", "load"),
                               frozen_name="train_cargo"),
    "wandwork/route": _subfamily("wandwork", D5, mission_type="route", env={"VIF_WANDWORK_MISSION_TYPE": "route"},
                             identity=("mission_type", "route"), frozen_name="wandwork_route"),
    "wandwork/circling": _subfamily("wandwork", D5, mission_type="circling", env={"VIF_WANDWORK_MISSION_TYPE": "circling"},
                                identity=("mission_type", "circling"), frozen_name="wandwork_circling"),
    "jump_start/basic": _subfamily("jump_start", D7, profile="easy", env={"VIF_JUMP_START_LEVEL": "easy"},
                               identity=("mission_type", "easy"), frozen_name="jump_start_basic", k=2),
    "jump_start/advanced": _subfamily("jump_start", D7, profile="hard", env={"VIF_JUMP_START_LEVEL": "hard"},
                                  identity=("mission_type", "hard"), frozen_name="jump_start_advanced"),
    "bookcase_shelves/basic": _subfamily("bookcase_shelves", D7, profile="easy", identity=("mission_type", "d7_slots"),
                                     frozen_name="bookcase_basic"),
    "bookcase_shelves/advanced": _subfamily("bookcase_shelves", D7, profile="hard", identity=("mission_type", "d7_pins"),
                                        frozen_name="bookcase_advanced"),
    "box_modules/basic": _subfamily("box_modules", D7, profile="easy", identity=("mission_type", "d7_shape"),
                                frozen_name="box_basic"),
    "box_modules/advanced": _subfamily("box_modules", D7, profile="hard", identity=("mission_type", "d7_shape"),
                                   frozen_name="box_advanced"),
    "desk_lamp/basic": _subfamily("desk_lamp", D7, profile="easy", identity=("mission_type", "d7_head"),
                              frozen_name="desk_lamp_basic"),
    "desk_lamp/advanced": _subfamily("desk_lamp", D7, profile="base", identity=("mission_type", "d7_head"),
                                 frozen_name="desk_lamp_advanced"),
    "paper_cut/basic": _subfamily("paper_cut", D3, profile="easy", identity=("mission_type", "d3_placement"),
                              frozen_name="paper_cut_basic"),
    "paper_cut/advanced": _subfamily("paper_cut", D3, profile="hard", identity=("mission_type", "d3_placement"),
                                 frozen_name="paper_cut_advanced"),
}

_FURNITURE_FAMILIES = frozenset({"bookcase_shelves", "box_modules", "desk_lamp", "paper_cut"})
TABLETOP_SUBFAMILIES: tuple[str, ...] = tuple(
    key for key, entry in SUBFAMILIES.items() if entry["family"] not in _FURNITURE_FAMILIES
)
FURNITURE_SUBFAMILIES: tuple[str, ...] = tuple(
    key for key, entry in SUBFAMILIES.items() if entry["family"] in _FURNITURE_FAMILIES
)
# RoboVIF-Lite: 6 representative subfamilies spanning Tabletop/Furniture and process/result missions.
LITE_SUBFAMILIES: tuple[str, ...] = (
    "touch_in_order/object",
    "organize/copy_placement",
    "pour_manner/pour_tea",
    "wandwork/route",
    "bookcase_shelves/basic",
    "paper_cut/basic",
)
SUITES: dict[str, tuple[str, ...]] = {
    "all": tuple(SUBFAMILIES),
    "tabletop": TABLETOP_SUBFAMILIES,
    "furniture": FURNITURE_SUBFAMILIES,
    "lite": LITE_SUBFAMILIES,
}

# Families whose two subfamilies share a mission type: the difficulty level is read from the case itself (coloring
# missions carry ``level: "easy"`` at the basic level; the furniture families' level follows from the environment,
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


_LEVEL_VARIABLES = sorted({name for entry in SUBFAMILIES.values() for name in entry["env"]})


def _entry(key):
    try:
        return SUBFAMILIES[key]
    except (KeyError, TypeError):
        raise ValueError(f"unknown subfamily {key!r}; valid keys: {', '.join(SUBFAMILIES)}") from None


def frame_family(key):
    """(family, level) for ``vifbench.eval.policy_frames``: which 224 x 224 view the subfamily's training data used."""
    entry = _entry(key)
    return entry["family"], entry["frame_level"]


def policy_view(key):
    """How the evaluator's frame becomes the 224 x 224 policy frame: center_crop, full_frame_area or full_frame_box."""
    from vifbench.eval.policy_frames import training_frame_transform

    family, level = frame_family(key)
    return training_frame_transform(family, level)


def renders_policy_size(key):
    """True when the subfamily's policy frame is a native 224 x 224 render (the center_crop view)."""
    from vifbench.eval.policy_frames import CENTER_CROP

    return policy_view(key) == CENTER_CROP


def to_policy_frame(key, frame):
    """One native RGB frame of this subfamily as the 224 x 224 frame its training data used."""
    from vifbench.eval.policy_frames import policy_frame_224

    family, level = frame_family(key)
    return policy_frame_224(family, frame, level)


def siblings(key):
    return _entry(key)["k"]


@contextmanager
def environment(key):
    """Set exactly this subfamily's level variables (and clear every other level variable) for the duration."""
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
        raise ValueError(f"subfamily {key} has K={entry['k']} siblings per test case, got {case.k}")
    for task in case.tasks:
        mission = task.mission
        family = mission.get("family", "touch_in_order")
        if family != entry["family"] or mission.get(field) != value:
            raise ValueError(f"test case does not match subfamily {key}: {family}, {field}={mission.get(field)!r}")
    expected = _expected_level(key)
    if expected is not None:
        level = case_level(case, entry["family"])
        if level != expected:
            raise ValueError(f"test case does not match subfamily {key}: its difficulty level is "
                             f"{'basic' if level == 'easy' else 'advanced'}")

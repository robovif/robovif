"""Published control-step budgets, independent of the instructed sibling.

The measurement population and source receipt live beside the published values
in ``step_budgets.json``. Lookup never runs an oracle or inspects its per-task
length. Native furniture scenes carry their difficulty without a new mission
label; the mappings below follow those existing scene formats.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from vifbench.core.axes import d2_order
from vifbench.core.test_case import TestCase


MANIFEST = Path(__file__).with_name("step_budgets.json")
SCHEMA = "vifbench.step_budgets.v1"
UNIT = "20Hz_control_steps"
POPULATION_PROTOCOL = "whole_admitted_cases_v1"


def _budget_key(test_case: TestCase, task: Any) -> tuple[str, str, str]:
    mission = task.mission
    family = str(mission.get("family", "touch_in_order"))
    table = test_case.test_scene.table
    mission_type = str(mission.get("mission_type", ""))
    if family == "touch_in_order":
        # Native touch predates the family/mission_type fields. Only press in
        # order has the published calibration requested by .
        if task.cell.d != d2_order or mission_type not in ("", d2_order):
            raise RuntimeError("no published step budget for this touch mission type")
        mission_type = d2_order
        level = str(mission.get("level", "easy"))
    elif family == "bookcase_shelves":
        level = str(table.get("bookcase_profile", "easy"))
        expected = "d7_pins" if level == "hard" else "d7_slots"
        if mission_type != expected:
            raise ValueError("bookcase mission type disagrees with its scene difficulty")
    elif family == "box_modules":
        heights = table.get("initial_heights", ())
        grid = (len(heights), sum(heights))
        levels = {(3, 6): "easy", (5, 10): "hard"}
        if grid not in levels:
            raise RuntimeError("no published step budget for this box grid")
        level = levels[grid]
        if mission_type != "d7_shape":
            raise RuntimeError("no published step budget for this box mission type")
    elif family == "desk_lamp":
        profile = str(table.get("lamp", {}).get("profile", "base"))
        if profile not in ("base", "easy"):
            raise RuntimeError("no published step budget for this lamp profile")
        if str(mission.get("profile", "base")) != profile:
            raise ValueError("lamp mission profile disagrees with its scene difficulty")
        level = "hard" if profile == "base" else "easy"
        if mission_type != "d7_head":
            raise RuntimeError("no published step budget for this lamp mission type")
    elif family == "paper_cut":
        count = len(test_case.test_scene.parts)
        if count not in (2, 4):
            raise RuntimeError("no published step budget for this paper-cut roster")
        level = "easy" if count == 2 else "hard"
        if mission_type != "d3_placement":
            raise RuntimeError("no published step budget for this paper-cut mission type")
    else:
        raise RuntimeError(f"no published step budget for family {family!r}")
    if level not in ("easy", "hard"):
        raise RuntimeError(f"no published step budget for {family}/{mission_type}/{level}")
    if "level" in mission and str(mission["level"]) != level:
        raise ValueError("mission level disagrees with its scene difficulty")
    return family, mission_type, level


def budget_key(test_case: TestCase) -> tuple[str, str, str]:
    """Return the one family/type/level shared by every sibling, or reject."""
    if not test_case.tasks:
        raise ValueError("step budget requires a nonempty test case")
    keys = {_budget_key(test_case, task) for task in test_case.tasks}
    if len(keys) != 1:
        raise ValueError("siblings must share a family, mission type and difficulty level")
    if any(task.test_scene is not None and task.test_scene.uid != test_case.test_scene.uid
           for task in test_case.tasks):
        raise ValueError("siblings must share the budget's test scene")
    return keys.pop()


def _load_published_budgets() -> dict[str, Any]:
    try:
        manifest = json.loads(MANIFEST.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("no readable published step-budget manifest") from exc
    if (not isinstance(manifest, dict)
            or manifest.get("schema") != SCHEMA or manifest.get("unit") != UNIT):
        raise RuntimeError("published step budgets have an unsupported schema or unit")
    if manifest.get("population_protocol") != POPULATION_PROTOCOL:
        raise RuntimeError("published step budgets lack qualified whole-case admission")
    if (not isinstance(manifest.get("budgets"), list)
            or any(not isinstance(row, dict) for row in manifest["budgets"])):
        raise RuntimeError("published step budgets lack their mission-type rows")
    return manifest


def published_step_budget(test_case: TestCase) -> tuple[int, str]:
    """Read the measured fixed budget; absent or invalid publication raises."""
    key = budget_key(test_case)
    manifest = _load_published_budgets()
    rows = [row for row in manifest["budgets"]
            if (row.get("family"), row.get("mission_type"), row.get("level")) == key]
    if not rows:
        raise RuntimeError("no published step budget for " + "/".join(key))
    if len(rows) != 1:
        raise RuntimeError("duplicate published step budget for " + "/".join(key))
    row = rows[0]
    value, p95 = row.get("step_budget"), row.get("p95_control_steps")
    completed, attempted = row.get("n_completed"), row.get("n_attempted")
    admitted, rejected, unknown = (row.get(name) for name in
                                 ("n_admitted_cases", "n_rejected_cases", "n_unknown_cases"))
    if (row.get("qualification") != "qualified" or row.get("exclusivity_verified") is not True
            or type(admitted) is not int or admitted <= 0
            or type(rejected) is not int or rejected < 0
            or type(unknown) is not int or unknown != 0
            or type(completed) is not int or completed != 3 * admitted
            or type(attempted) is not int or attempted != 3 * (admitted + rejected)):
        raise RuntimeError("invalid whole-case step budget for " + "/".join(key))
    if (type(value) is not int or value < 300
            or type(p95) not in (int, float) or not math.isfinite(p95) or p95 <= 0
            or value != max(300, math.ceil(3 * p95))
            or type(completed) is not int or type(attempted) is not int
            or not 0 < completed <= attempted):
        raise RuntimeError("invalid published step budget for " + "/".join(key))
    return value, "published_" + "/".join(key) + "_3xp95_controls"

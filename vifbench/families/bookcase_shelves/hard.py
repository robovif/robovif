"""``bookcase_hard`` difficulty row of bookcase_shelves: a shelf-PIN
bookcase. Same family package, oracle, materializer contract and arm execution backend
as the easy row (``bookcase_shelves``); the scene profile rides on the
abstract Scene (``table["bookcase_profile"] == "hard"``), the box_modules /
desk_lamp difficulty-row precedent.

- Case: 3 columns x 10 pin holes at 3.5 cm pitch, the columns' hole rows
  staggered by a third of a pitch (no height shared across columns).
- Target: 4-5 identical boards on distinct holes, boards in one column
  >= 4 holes apart (no crowding), drawn from 22797 admissible targets.
- Scoring (hole_metrics, documented in docs/tasks/bookcase_hard.md):
  per target hole, an exact board = 1, a board one hole off in the same
  column = NEAR_CREDIT (0.5); every other seated board subtracts 1;
  score = clip((credit - extra) / n_targets, 0, 1), 0 if a board is held
  at the end. Success = every target hole exact (the pitch is > 2 cm, so
  +-1 is NOT a success -- owner rule 2026-10-07), nothing extra, nothing
  held.
- Split (VIF_BOOKCASE_SPLIT): a salted hash of the full target holds out
  150 permille of the target space ("heldout_mission" samples only those, "train"
  excludes them); "heldout_scene" samples only the targets of the recorded training
  test cases (pinned in hard_seen_targets.json) -- split (B).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from assetgen.parts import Token
from vifbench.core.axes import Cell, c2_video, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene

from . import hard_layout as L
from .common import SHELF_RADIUS, SHELF_THICKNESS, SUCTION_RADIUS_M, camera, pose

PROFILE = "hard"
ROW = "bookcase_hard"
MISSION_TYPE = "d7_pins"
ABS_COLUMN_GAP = 0.20
ABS_PITCH = 0.030
ABS_SLOT_RADIUS = 0.012
SEEN_TARGETS_FILE = Path(__file__).with_name("hard_seen_targets.json")


def is_hard_scene(scene_value: Any) -> bool:
    table = getattr(scene_value, "table", None)
    if table is None and isinstance(scene_value, dict):
        table = scene_value.get("table", scene_value)
    return isinstance(table, dict) and table.get("bookcase_profile") == PROFILE


def shelf_specs() -> list[dict[str, Any]]:
    specs = []
    for index in range(L.PILE_BOARDS):
        spec = Token(sides=4, radius=SHELF_RADIUS, thickness=SHELF_THICKNESS,
                     material="powder_sand").spec()
        spec.update({"id": f"shelf_{index}"})
        specs.append(spec)
    return specs


def kit_poses(video_instruction: bool) -> dict[str, dict[str, Any]]:
    order = [f"shelf_{i}" for i in range(L.PILE_BOARDS)]
    xs = np.linspace(-0.17, 0.17, L.PILE_BOARDS)
    if video_instruction:
        return {sid: pose(x, -0.26) for sid, x in zip(reversed(order), xs)}
    return {sid: pose(x, 0.26) for sid, x in zip(order, xs)}


def hole_slots() -> list[dict[str, Any]]:
    """Abstract xy layout (never rendered): one column of holes per case
    column, staggered by a third of a pitch like the real case."""
    n = len(L.COLUMNS)
    entries = []
    for ci, c in enumerate(L.COLUMNS):
        x = (ci - (n - 1) / 2.0) * ABS_COLUMN_GAP
        for k in range(L.HOLES_PER_COLUMN):
            y = (k - (L.HOLES_PER_COLUMN - 1) / 2.0) * ABS_PITCH + ci * ABS_PITCH / n
            entries.append({"id": L.hole_id(c, k), "xy": [round(x, 6), round(y, 6)],
                            "radius": ABS_SLOT_RADIUS})
    return entries


def scene(rng: np.random.Generator, video_instruction: bool) -> Scene:
    specs = shelf_specs()
    sources = kit_poses(video_instruction)
    table: dict[str, Any] = {
        "size": [ABS_COLUMN_GAP + 0.14, 0.34, 0.010],
        "material": "oak",
        "mode": "suction",
        "start_marker": [0.0, -0.32],
        "start_marker_visible": False,
        "suction_radius": SUCTION_RADIUS_M,
        "receptacles": hole_slots(),
        "bookcase_profile": PROFILE,
    }
    if not video_instruction and split_mode() == 'heldout_scene':
        # Preserve the native shifted layout instead of rounding it onto a
        # training scene's 0.1 mm marker grid. Training XML stays unchanged.
        table['bookcase_hole_decimals'] = 8
    return Scene(
        parts=[(copy.deepcopy(spec), copy.deepcopy(sources[str(spec["id"])])) for spec in specs],
        table=table,
        camera=camera(rng),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


# ------------------------------------------------------------- scoring

def _placed_holes(final_state: dict[str, Any]) -> list[str]:
    occupancy = final_state.get("occupancy")
    if not isinstance(occupancy, dict):
        raise TypeError("bookcase_hard final_state.occupancy must be a dictionary")
    return sorted(h for h, occ in occupancy.items() if occ is not None)


def hole_metrics(final_state: dict[str, Any], target: list[str],
                 picked: int | None = None) -> dict[str, Any]:
    """Match seated boards to target holes (boards are interchangeable):
    exact matches first, then a board one hole off in the target's column.
    Targets in one column are >= 4 holes apart, so a board is within one
    hole of at most one target and the greedy match is the optimum. The
    per-target ``outcome`` labels every target hole: exact / off1 /
    off_gt1 (a leftover board in the same column) / wrong_column (a
    leftover board elsewhere) / unplaced (picked but not seated) /
    not_picked."""
    targets = sorted(target)
    remaining = list(_placed_holes(final_state))
    outcome: dict[str, str] = {}
    for t in targets:
        if t in remaining:
            outcome[t] = "exact"
            remaining.remove(t)
    for t in targets:
        if t in outcome:
            continue
        c, k = L.parse_hole(t)
        for d in (-1, 1):
            if 0 <= k + d < L.HOLES_PER_COLUMN and L.hole_id(c, k + d) in remaining:
                outcome[t] = "off1"
                remaining.remove(L.hole_id(c, k + d))
                break
    n_extra = len(remaining)
    exact = sum(1 for v in outcome.values() if v == "exact")
    near = sum(1 for v in outcome.values() if v == "off1")
    credit = exact + L.NEAR_CREDIT * near
    # diagnostic breakdown of the unmatched targets (does not change score)
    leftover = list(remaining)
    for t in targets:
        if t in outcome:
            continue
        c, k = L.parse_hole(t)
        same = [h for h in leftover if L.parse_hole(h)[0] == c]
        if same:
            same.sort(key=lambda h: abs(L.parse_hole(h)[1] - k))
            outcome[t] = "off_gt1"
            leftover.remove(same[0])
        elif leftover:
            outcome[t] = "wrong_column"
            leftover.pop(0)
    seated = len(_placed_holes(final_state))
    held = 1 if final_state.get("held_obj") is not None else 0
    if picked is None:
        pile = final_state.get("pile")
        picked = (L.PILE_BOARDS - len(pile)) if isinstance(pile, list) else seated + held
    unplaced_budget = max(int(picked) - seated, 0)
    for t in targets:
        if t in outcome:
            continue
        if unplaced_budget > 0:
            outcome[t] = "unplaced"
            unplaced_budget -= 1
        else:
            outcome[t] = "not_picked"
    tol_ok = exact + (near if L.SUCCESS_TOL_HOLES >= 1 else 0)
    score = max(credit - n_extra, 0.0) / max(len(targets), 1)
    return {
        "expected": len(targets),
        "exact": int(exact),
        "near": int(near),
        "extra_occupied": int(n_extra),
        "seated": int(seated),
        "held_at_end": int(held),
        "within_tolerance": int(tol_ok),
        "score": float(min(max(score, 0.0), 1.0)),
        "outcome": outcome,
    }


def evaluate_hard(trajectory: Any, final_state: dict[str, Any], mission: dict[str, Any]):
    from vifbench.families.touch_in_order.evaluator import Evaluation

    from .common import failed_picks, place_attempts

    picks_ok = sum(
        1 for e in trajectory.events
        if e.get("kind") == "pick" and bool(e.get("success", False))
    )
    target = list(mission["occupied_slots"])
    m = hole_metrics(final_state, target, picked=picks_ok if trajectory.events else None)
    attempts = place_attempts(trajectory)
    pick_failures = failed_picks(trajectory)
    score = 0.0 if m["held_at_end"] else float(m["score"])
    success = (
        m["within_tolerance"] == m["expected"]
        and m["extra_occupied"] == 0
        and m["held_at_end"] == 0
    )
    counts = {k: sum(1 for v in m["outcome"].values() if v == k)
              for k in ("exact", "off1", "off_gt1", "wrong_column", "unplaced", "not_picked")}
    notes = ""
    if not success:
        notes = (f"exact={m['exact']}/{m['expected']} off1={m['near']} "
                 f"extra={m['extra_occupied']} held={m['held_at_end']} "
                 f"outcome={json.dumps(m['outcome'], sort_keys=True)}")
    return Evaluation(
        success=bool(success),
        score=score,
        factor_metrics={
            "slot_credit": float(m["score"]),
            "occupied_target": float(m["exact"]),
            "near_target": float(m["near"]),
            "expected": float(m["expected"]),
            "extra_occupied": float(m["extra_occupied"]),
            "extra_places": float(max(len(attempts) - m["expected"], 0)),
            "failed_picks": float(len(pick_failures)),
            "held_at_end": float(m["held_at_end"]),
            **{f"boards_{k}": float(v) for k, v in counts.items()},
        },
        violations={
            "missing_slots": int(m["expected"] - m["exact"]),
            "extra_occupied": int(m["extra_occupied"]),
            "failed_picks": int(len(pick_failures)),
            "held_at_end": int(m["held_at_end"]),
        },
        notes=notes,
    )


# ------------------------------------------------------------- text

def _holes_phrase(ks: list[int]) -> str:
    nums = [str(k + 1) for k in sorted(ks)]
    if len(nums) == 1:
        return f"hole {nums[0]}"
    return "holes " + ", ".join(nums[:-1]) + f" and {nums[-1]}"


def pins_text(target: list[str]) -> str:
    """Column + hole number from the bottom. Kept short: the policy's text
    encoder reads at most 77 CLIP tokens (asserted in the tests)."""
    by_col: dict[str, list[int]] = {}
    for h in target:
        c, k = L.parse_hole(h)
        by_col.setdefault(c, []).append(k)
    parts = [f"{L.COLUMN_NAMES[c]} column {_holes_phrase(by_col[c])}"
             for c in L.COLUMNS if c in by_col]
    return (
        f"Install {len(target)} shelf boards on these pin holes: " + "; ".join(parts) +
        f". Holes count from the bottom, 1 to {L.HOLES_PER_COLUMN} per column; "
        "the columns' holes are staggered."
    )


def compile_text(cell: Any, target: list[str]) -> str | None:
    if cell.c == c2_video:
        return None
    body = pins_text(target)
    if cell.c == c4c_corrective:
        return "The video is only a default arrangement. Instead, " + body[0].lower() + body[1:]
    return body


# ------------------------------------------------------------- split

def split_mode() -> str:
    mode = os.environ.get("VIF_BOOKCASE_SPLIT", "").strip().lower()
    if mode not in ("", "train", "heldout_mission", "heldout_scene"):
        raise ValueError(
            f"VIF_BOOKCASE_SPLIT must be '', 'train', 'heldout_mission' or 'heldout_scene', got {mode!r}")
    return mode


def seen_targets() -> list[tuple[str, ...]]:
    if not SEEN_TARGETS_FILE.exists():
        raise FileNotFoundError(
            f"{SEEN_TARGETS_FILE.name} is missing: split 'heldout_scene' needs the recorded "
            "training targets (scripts/bookcase_hard_seen_targets.py)")
    data = json.loads(SEEN_TARGETS_FILE.read_text())
    return [tuple(sorted(t.split("+"))) for t in data["targets"]]


def _sample_target(rng: np.random.Generator) -> tuple[str, ...]:
    names = L.all_hole_ids()
    while True:
        n = int(rng.integers(L.MIN_BOARDS, L.MAX_BOARDS + 1))
        picks = rng.permutation(len(names))[:n]
        target = tuple(sorted(names[int(i)] for i in picks))
        if L.admissible(target):
            return target


def sample_targets(rng: np.random.Generator, k: int = 3) -> list[tuple[str, ...]]:
    mode = split_mode()
    pool = None
    if mode == 'heldout_scene':
        from vifbench.families.recorded_goals import goals
        pool = [tuple(goal) for goal in goals('bookcase_shelves', 'hard')]
    chosen: list[tuple[str, ...]] = []
    keys: set[str] = set()
    while len(chosen) < k:
        if pool is not None:
            target = pool[int(rng.integers(0, len(pool)))]
        else:
            target = _sample_target(rng)
            if mode == "train" and L.is_held_out(target):
                continue
            if mode == "heldout_mission" and not L.is_held_out(target):
                continue
        key = L.target_key(target)
        if key in keys:
            continue
        keys.add(key)
        chosen.append(target)
    return chosen


# ------------------------------------------------------------- test cases

def _instruction(video_instruction: Scene, script, text, demonstrated) -> dict[str, Any]:
    return {
        "instruction_scenes": [video_instruction.to_dict()],
        "scripts": [copy.deepcopy(script)],
        "text": text,
        "demonstrated_slots": list(demonstrated),
        "difficulty": {
            "mission_type": MISSION_TYPE,
            "row": ROW,
            "shelf_count": len(demonstrated),
            "holes_per_column": L.HOLES_PER_COLUMN,
            "hole_pitch_m": L.HOLE_PITCH,
            "goal_image_solvable": True,
        },
    }


def sample_test_case(cell: Cell, rng: np.random.Generator) -> TestCase:
    from .common import script_for_slots
    from .slots import calibrate_test_case, slots_gate, verify_slot_scripts

    test = scene(rng, video_instruction=False)
    video_instruction = scene(rng, video_instruction=True)
    targets = sample_targets(rng)
    default = list(targets[0])
    default_script = script_for_slots(video_instruction, L.install_order(default), ordered=True)
    tasks: list[Task] = []
    for target in targets:
        target_slots = list(target)
        corrective = cell.c == c4c_corrective
        demonstrated = default if corrective else target_slots
        script = (default_script if corrective else
                  script_for_slots(video_instruction, L.install_order(target_slots), ordered=True))
        mission: dict[str, Any] = {
            "family": "bookcase_shelves",
            "mission_type": MISSION_TYPE,
            "row": ROW,
            "selection": sorted(test.part_ids()),
            "contact_rule": "suction_pick_place",
            "occupied_slots": copy.deepcopy(target_slots),
        }
        if corrective:
            mission.update({
                "default_occupied_slots": copy.deepcopy(default),
                "correction": {"type": "replace_occupied_slots",
                               "occupied_slots": copy.deepcopy(target_slots)},
            })
        tasks.append(Task(
            mission=mission, cell=cell,
            instruction_spec=_instruction(video_instruction, script, compile_text(cell, target_slots),
                                          demonstrated),
            test_scene=test,
        ))
    varying_mission_keys = (("correction", "occupied_slots") if cell.c == c4c_corrective
              else ("occupied_slots",))
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], varying_mission_keys)
    verify_slot_scripts(test_case)
    test_case.validate()
    test_case = calibrate_test_case(test_case)
    gate = slots_gate(test_case)
    if not gate["pass"]:
        raise RuntimeError(f"bookcase_hard test_case failed admission: {gate}")
    return test_case


def split_provenance() -> dict[str, Any]:
    targets = L.all_targets()
    return {
        "row": ROW,
        "rule": "sha256(salt + sorted target key) % 1000 < permille",
        "salt": L.SPLIT_SALT.decode(),
        "permille": L.HELD_OUT_PERMILLE,
        "universe": len(targets),
        "held_out": int(sum(L.is_held_out(t) for t in targets)),
        "seen_file_present": SEEN_TARGETS_FILE.exists(),
    }


__all__ = [
    "ABS_PITCH", "MISSION_TYPE", "PROFILE", "ROW", "compile_text", "evaluate_hard",
    "hole_metrics", "hole_slots", "is_hard_scene", "pins_text", "sample_test_case",
    "sample_targets", "scene", "seen_targets", "split_mode", "split_provenance",
]

"""Progress 100 holds exactly when a rollout succeeds.

The family evaluator keeps its own verdict. This module turns that verdict and the
evaluator's own progress into the protocol outcome reported in the tables:

- every required unit done, no wrong action, not invalid  -> success, progress 1;
- otherwise                                               -> failure,
  progress = completed / (required + wrong actions + invalid).

A failed check is one of four kinds:

- end state: a final-state or tolerance check (release, settle, return to the holder or
  mat). It never counts, so a rollout that did every
  required unit and failed only these checks succeeds;
- incomplete: a check that fails because units are missing. It never counts either; the
  missing units already lower progress. Checks marked ``complete`` count as one wrong
  action when every unit is done (the mismatch cannot then come from a missing unit) and
  as incomplete otherwise;
- invalid: missing or broken records, penetration beyond the contact mode's limit, or a
  rollout the runner ended as physically or action invalid. One unit, never a success;
- wrong action: anything the mission forbids. One unit each, or the evaluator's own count
  where it records one (Touch extra touches). Reasons not listed below are wrong actions,
  so an unknown failure can never become a success.

The same function scores live rollouts (runner) and stored case files (rescoring), from the
fields both have: success, progress, violations, notes and the evaluator's reason list.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

END = "end_state"
INCOMPLETE = "incomplete"
INVALID = "invalid"
WRONG = "wrong_action"
COMPLETE_ONLY = "wrong_if_complete"

ALMOST_ONE = math.nextafter(1.0, 0.0)

# Runner notes for rollouts it ended itself (vifbench.eval.runner._failure_note).
RUNNER_INVALID = (
    "rollout terminated by invalid physical state",
    "rollout terminated by invalid action",
    "model identity invalid",
)

_INFRA = {
    "missing_scene", "malformed", "malformed_contacts", "malformed_route_pose",
    "incompatible_native_schema", "malformed path", "malformed time samples",
    "invalid cut system", "invalid side word", "invalid mission", "invalid route mission",
    "missing terminal simulator history", "invalid scene identity",
    "rollout scene differs from task scene", "missing simulator samples",
    "inconsistent penetration history", "incomplete simulator log", "terminal state mismatch",
    "unmeasured judgement step budget", "judgement budget differs from measured receipt",
    "incomplete rollout", "short settle interval", "missing interval evidence",
    "invalid interval contact shape", "invalid interval contact", "invalid simulator state",
    "object inventory", "non-finite velocity", "invalid motion bounds",
    "wrong family or mission type", "invalid scene inventory", "failed or partial native tick",
    "incomplete native interval", "invalid motion evidence", "invalid object pose",
    "invalid contact evidence", "evaluation contract", "native physics fault",
    "geometry coverage", "step budget", "invalid sensors", "tea outside initial reservoir",
    "missing_physics_sample", "incomplete_geometry", "invalid_physics",
}

KINDS: dict[str, dict[str, str]] = {
    "touch_in_order": {
        "extra_touches": WRONG, "wrong_target": WRONG,
        # A wrong hold or the uncorrected default order stops the counted prefix.
        "wrong_hold_duration": INCOMPLETE, "followed_uncorrected_default": INCOMPLETE,
    },
    "coloring": {
        # Painting a blank region, or a region outside the picture, with every required
        # region right; otherwise the mismatch is the missing regions.
        "wrong_final_result": COMPLETE_ONLY,
        "unreleased_or_on_page": END, "unsettled": END,
    },
    "jump_start": {
        "contact_depth_over_1mm": INVALID,
        "wrong_order": WRONG, "wrong_terminal_contact": WRONG, "clamp_changed_terminal": WRONG,
        "opposite_leads_touch": WRONG, "conductor_bridges_posts": WRONG,
        "removed_after_contact": WRONG, "simultaneous_first_contacts": WRONG,
    },
    "wandwork": {
        # wrong_route is resolved from the evaluator's route reason (_wandwork_route).
        "unsettled": END, "invalid_final_state": END, "unseated": END,
        "dropped": WRONG, "moved_stone": WRONG,
        "stone intersection": WRONG, "loop around stone": WRONG,
        "turn round a stone not in the mission": WRONG, "turn the wrong way round": WRONG,
        "wrong turn order": WRONG,
        "wrong topology": COMPLETE_ONLY, "wrong turn count": COMPLETE_ONLY,
        "wrong holder endpoint": END,
    },
    "pour_manner": {
        "pot off mat": END, "pot not upright": END, "gripper not released": END,
        "tea not settled": END, "pot not settled": END, "pot rotating": END,
        "pot unsupported at judgement": END, "pot never set down": END, "penetration": INVALID,
        "unreleased supply": END,
        "unserved cup": INCOMPLETE, "pot never lifted": INCOMPLETE,
        "fill quantity": COMPLETE_ONLY, "cup inventory": COMPLETE_ONLY,
        "cup order": COMPLETE_ONLY, "cup sides": COMPLETE_ONLY,
        # Everything else in the manner contract (grasp, carry, pour geometry, spills,
        # joint limits and speed) is a wrong action by default.
    },
    "organize": {},
    "train_cargo": {
        "not released": END, "not settled": END,
        "wrong car or level": INCOMPLETE, "missing direct support": INCOMPLETE,
    },
    "block_build": {
        "not released": END, "not settled": END,
        # A row unmapped in a frame of the final 0.5 s while the final frame maps
        # every row is a settle failure; an unmapped final row is a missing unit.
        "pier or tower geometry": END,
        "ordered piece pose": INCOMPLETE, "missing load-bearing contact": INCOMPLETE,
    },
}
FAMILIES = frozenset(KINDS)

_PENETRATION = re.compile(r"^(invalid physics: penetration above|interpenetration above) ")
_ROUTE_REASON = re.compile(r"""['"]reason['"]\s*:\s*['"]([^'"]+)['"]""")


def final_state_fault(family: str, final_state: Any, penetration_limit_m: float | None) -> bool:
    """Physical faults hidden inside a combined end-state flag, read from the live final state.

    Wandwork's ``invalid_final_state`` joins release, holder and settle checks (end state) with
    the physics flag and the contact mode's penetration limit (invalid). Stored case files keep
    only the joined flag, so rescoring treats it as end state; live scoring separates it here.
    """
    if family != "wandwork" or not isinstance(final_state, Mapping) or penetration_limit_m is None:
        return False
    depth = final_state.get("native_contact_peak_m", float("inf"))
    try:
        depth = float(depth)
    except (TypeError, ValueError):
        return True
    return (final_state.get("physics_valid") is not True or not math.isfinite(depth)
            or not 0.0 <= depth <= float(penetration_limit_m) + 1e-9)


def required_units(family: str, task: Any) -> int:
    """The denominator the evaluator's progress uses for this task."""
    mission = task.mission if hasattr(task, "mission") else task
    if family == "touch_in_order":
        return len(mission["order"])
    if family == "coloring":
        return sum(value is not None for value in mission["assignments"].values())
    if family == "jump_start":
        return 4
    if family == "wandwork":
        return len(mission["route"])
    if family == "pour_manner":
        return len(mission["order"])
    if family == "organize":
        from vifbench.core.progress import organize_units
        return organize_units(task)
    if family == "train_cargo":
        from vifbench.families.train_cargo import design
        return len(design.placements(mission["parameters"], (0.0, 0.0)))
    if family == "block_build":
        from vifbench.families.block_build import design
        return len(design.placements(mission["mission_type"], mission["parameters"], (0.0, 0.0)))
    raise KeyError(family)


def completed_units(progress: float | None, required: int) -> int:
    """Invert the evaluator's progress; the capped float means every unit is done."""
    if progress is None or not math.isfinite(float(progress)) or required <= 0:
        return 0
    value = float(progress)
    if value >= ALMOST_ONE:
        return required
    return max(0, min(required, int(round(value * required))))


def _get(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def reasons(record: Any) -> dict[str, int]:
    """Failed checks as recorded by the evaluator: name -> count (>= 1)."""
    found: dict[str, int] = {}
    for name, value in (_get(record, "violations") or {}).items():
        count = 1 if value is True else int(value) if isinstance(value, (int, float)) else int(bool(value))
        if count > 0:
            found[str(name)] = found.get(str(name), 0) + count
    details = _get(record, "details")
    if not isinstance(details, Mapping):
        details = {}
    for name in details.get("reasons", []) or []:
        found[str(name)] = 1
    notes = str(_get(record, "notes") or "")
    for note in RUNNER_INVALID:
        if note in notes:
            found[note] = 1
    # Notes alone name a fault only when the evaluator stopped on a broken record; any
    # other unexplained failure (an unsettled Jump Start, a short Touch sequence) is an
    # end-state or missing-unit failure and adds no unit.
    if not found and notes in _INFRA:
        found[notes] = 1
    return found


def _kind(family: str, name: str, complete: bool) -> str:
    if name in RUNNER_INVALID or name in _INFRA:
        return INVALID
    if _PENETRATION.match(name):
        return INVALID  # the contact mode's penetration limit is physical invalidity
    table = KINDS.get(family, {})
    kind = table.get(name)
    if kind is None:
        kind = next((k for prefix, k in table.items() if name.startswith(prefix + ":")), WRONG)
    if kind == COMPLETE_ONLY:
        return WRONG if complete else INCOMPLETE
    return kind


def _expand(family: str, found: dict[str, int], record: Any) -> dict[str, int]:
    if family == "wandwork" and "wrong_route" in found:
        found = dict(found)
        found.pop("wrong_route")
        match = _ROUTE_REASON.search(str(_get(record, "notes") or ""))
        found[match.group(1) if match else "wrong_route"] = 1
    return found


def classify(family: str, record: Any, *, complete: bool) -> dict[str, list[str] | int]:
    found = _expand(family, reasons(record), record)
    kinds: dict[str, list[str]] = {END: [], INCOMPLETE: [], INVALID: [], WRONG: []}
    wrong = 0
    for name, count in sorted(found.items()):
        kind = _kind(family, name, complete)
        kinds[kind].append(name)
        if kind == WRONG:
            wrong += count
    invalid_list = list(kinds[INVALID])
    return dict(kinds, wrong=wrong, invalid=int(bool(invalid_list)), invalid_reasons=invalid_list)


def protocol_outcome(family: str, task: Any, record: Any, *, required: int | None = None,
                     invalid: bool = False) -> tuple[bool, float, dict]:
    """(success, progress, evidence) for one judged (rollout, mission) pair."""
    progress = _get(record, "progress")
    if family not in FAMILIES:
        return bool(_get(record, "success")), progress, {}
    if _get(record, "success") and not invalid:
        return True, 1.0, dict(wrong=0, invalid=0)
    if progress is None:
        return False, None, {}  # no progress was reported (e.g. a runner-ended Jump Start rollout)
    if required is None:
        required = required_units(family, task)
    completed = completed_units(progress, required)
    kinds = classify(family, record, complete=completed == required)
    bad = kinds["wrong"] + max(kinds["invalid"], int(bool(invalid)))
    success = completed == required and bad == 0
    value = 1.0 if success else (completed / (required + bad) if required + bad else 0.0)
    value = value if success else min(value, ALMOST_ONE)
    evidence = dict(required=required, completed=completed, wrong=kinds["wrong"],
                    invalid=max(kinds["invalid"], int(bool(invalid))),
                    end_state=kinds[END], incomplete=kinds[INCOMPLETE],
                    invalid_reasons=kinds["invalid_reasons"], wrong_reasons=kinds[WRONG])
    return success, value, evidence

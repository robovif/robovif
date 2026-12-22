"""Mission-unit progress from the evaluator's existing private records.

This is reporting only: it never changes score, success or policy observations.
One is reserved for strict success; a completed mission with a failed ancillary
check is represented by the immediately preceding float.
"""
from __future__ import annotations

from dataclasses import replace
from functools import wraps
from inspect import signature
import math

# Furniture progress is the family's own evaluator score: bookcase slots or holes with half credit
# one hole off, box cells net of breakage, paper graded per cutout, lamp a continuous closeness.
SCORE_PROGRESS_FAMILIES = frozenset(("bookcase_shelves", "box_modules", "desk_lamp", "paper_cut"))
PROGRESS_FAMILIES = frozenset(("touch_in_order", "organize", "block_build", "train_cargo",
                              "pour_manner", "coloring", "jump_start", "wandwork")) | SCORE_PROGRESS_FAMILIES


def bounded_progress(success, completed, required):
    if success:
        return 1.0
    fraction = completed / required if required else 0.0
    return max(0.0, min(float(fraction), math.nextafter(1.0, 0.0)))


def prefix_length(observed, expected):
    count = 0
    for actual, wanted in zip(observed, expected):
        if actual != wanted:
            break
        count += 1
    return count


def report_progress(family):
    """Attach the additive field, including the evaluator's early failures."""
    def decorate(score):
        parameters = signature(score)
        @wraps(score)
        def wrapped(self, *args, **kwargs):
            bound = parameters.bind(self, *args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            trajectory = values["trajectory"]
            task = values.get("task")
            final_state_or_task = values.get("final_state", values.get("final_state_or_task"))
            result = score(self, *args, **kwargs)
            target = final_state_or_task if task is None else task
            state = None if task is None else final_state_or_task
            return replace(result, progress=mission_progress(
                family, trajectory, state, target, success=result.success,
                contact_mode=getattr(self, "contact_mode", None)))
        return wrapped
    return decorate


def report_score_progress(score):
    """Progress equals the evaluator's own score; the verdict and score are unchanged."""
    @wraps(score)
    def wrapped(self, *args, **kwargs):
        result = score(self, *args, **kwargs)
        return replace(result, progress=result.score)
    return wrapped


def mission_progress(family, trajectory, final_state, task, *, success=False, contact_mode=None):
    """Offline and live scoring share precisely the same unit predicates."""
    if success:
        return 1.0
    mission = task.mission if hasattr(task, "mission") else task
    extra = getattr(trajectory, "tool_extra", {})
    try:
        if family in SCORE_PROGRESS_FAMILIES:
            # Scored rollouts take progress from report_score_progress; the runner only asks here
            # for a physics-invalid rollout, which counts 0.
            return 0.0
        if family == "touch_in_order":
            events = [e for e in trajectory.events if e.get("kind") == "touch"]
            expected = mission["order"]
            count = prefix_length([e.get("part_id") for e in events], expected)
            if mission.get("hold_durations"):
                long = mission.get("long_hold_threshold_seconds", 1.4)
                short = mission.get("short_hold_max_seconds", 1.0)
                count = prefix_length([
                    (e.get("hold", 0) >= long if wanted >= long
                     else e.get("hold", 0) < short)
                    for e, wanted in zip(events[:count], mission["hold_durations"])
                ], [True] * count)
            return bounded_progress(False, count, len(expected))
        if family == "organize":
            scene = task.test_scene
            states = (trajectory if isinstance(trajectory, list)
                      else extra.get("simulator_states", []))
            state = final_state or (states[-1] if states else {})
            count = _organize_count(state, scene, mission)
            if mission["mission_type"] == "desk_zones":
                start_count = _organize_start_count(task)
                required = len(mission["assignment"]) - start_count
                completed = max(0, count - start_count)
                return bounded_progress(success, completed, required)
            return bounded_progress(False, count, len(mission["assignment"]))
        if family in ("block_build", "train_cargo"):
            return _pieces(family, extra, final_state, task, mission, contact_mode=contact_mode)
        if family == "coloring":
            states = extra.get("coloring_states", [])
            state = final_state or (states[-1] if states else {})
            # Blank regions are constraints, not completed painting actions.
            required = {r: s for r, s in mission["assignments"].items() if s is not None}
            count = sum(state.get("region_shades", {}).get(r) == s
                        for r, s in required.items())
            return bounded_progress(False, count, len(required))
        if family == "pour_manner":
            from vifbench.envs.contact_mode import ContactMode
            from vifbench.families.pour_manner.evaluator import evaluate
            mode = contact_mode if isinstance(contact_mode, ContactMode) else ContactMode.STRICT
            value = evaluate(trajectory, mission, contact_mode=mode).progress
            return min(value, math.nextafter(1.0, 0.0))
        if family == "jump_start":
            from vifbench.envs.contact_mode import ContactMode
            from vifbench.families.jump_start.evaluator import Evaluator
            mode = contact_mode if isinstance(contact_mode, ContactMode) else ContactMode.STRICT
            judge = Evaluator(mission["flat"], mission["donor"], contact_mode=mode)
            rows = extra.get("jump_start_physics", []) if hasattr(trajectory, "tool_extra") else trajectory
            for row in rows:
                judge.step(
                    row["t"],
                    row["contacts"],
                    {int(k): tuple(v) for k, v in row["seats"].items()},
                    row["held"],
                    at_rest=row["at_rest"],
                    geometry_complete=row["geometry_complete"],
                    depth=row["depth"],
                )
            prefix = prefix_length([tuple(e["target"]) for e in judge.events], judge.targets)
            return bounded_progress(False, prefix, 4)
        if family == "wandwork":
            return _wandwork(extra, task, mission)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        # Missing records mean no demonstrated completion, never a guessed score.
        return 0.0
    return 0.0


def _organize_count(state, scene, mission):
    from vifbench.families.organize.evaluator import geometry_success
    objects = state.get("objects", [])
    count = 0
    for pid, fixture in mission["assignment"].items():
        selected = [o for o in objects if o.get("id") == pid]
        one = {**state, "objects": selected}
        local = {**mission, "assignment": {pid: fixture}}
        if len(selected) == 1 and geometry_success(one, scene, local):
            count += 1
    return count


def _organize_start_count(task):
    import numpy as np
    scene, mission = task.test_scene, task.mission
    # Use the same nominal start poses as the generator's admission check.
    initial = dict(
        objects=[
            dict(id=s["id"], pos=[*p["xy"], p["z"]], rotation=np.eye(3).tolist())
            for s, p in scene.parts
        ],
        fixture_origin=scene.table["fixture_origin"],
    )
    start_count = _organize_count(initial, scene, mission)
    assert start_count < len(mission["assignment"]), "test scene already fulfills a sibling"
    return start_count


def organize_units(task):
    """Required units of an organize task: desk_zones counts only objects that must move."""
    mission = task.mission
    if mission["mission_type"] == "desk_zones":
        return len(mission["assignment"]) - _organize_start_count(task)
    return len(mission["assignment"])


def _pieces(family, extra, final_state, task, mission, *, contact_mode=None):
    import numpy as np
    from vifbench.core.scene import Scene
    from vifbench.envs.contact_mode import ContactMode
    mode = contact_mode if isinstance(contact_mode, ContactMode) else None
    pen_tol = 1e-9 if (mode is not None and mode is not ContactMode.STRICT) else 0.0
    if family == "train_cargo":
        from vifbench.families.train_cargo import design
        from vifbench.families.train_cargo.evaluator import MAX_PENETRATION, pose_close, supported
        frames = extra.get("cargo_frames", [])
    else:
        from vifbench.families.block_build import evaluator as ev
        MAX_PENETRATION = ev.MAX_PENETRATION
        frames = extra.get("block_frames", [])
    max_pen = mode.penetration_limit_m if mode is not None else MAX_PENETRATION
    frame = (final_state or {}).get("frame") or (frames[-1] if frames else {})
    scene = getattr(task, "test_scene", None)
    if scene is None:
        scene = Scene.from_dict(final_state["scene"])
    poses = frame["poses"]
    if family == "train_cargo":
        rows = design.placements(mission["parameters"], scene.table["build_frame"]["origin"])
        count = 0
        good = set()
        for row in rows:
            pid, lower = row["id"], row["supports"][0]
            if (pose_close(poses[pid], row["xyz"])
                    and supported(frame, pid, lower, row["xyz"][2],
                                  max_penetration=max_pen, penetration_tol=pen_tol)
                    and (lower not in poses or lower in good)):
                good.add(pid)
                count += 1
        return bounded_progress(False, count, len(rows))
    # Bridge and castle success uses the same placement mapping.
    mapping, rows = ev.placement_mapping(scene, mission, frame,
                                         max_penetration=max_pen, penetration_tol=pen_tol)
    return bounded_progress(False, len(mapping), len(rows))


def _wandwork(extra, task, mission):
    import numpy as np
    from vifbench.families.wandwork.path import to_board
    scene = task.test_scene
    centers = {s["id"]: p["xy"] for s, p in scene.parts}
    samples = extra.get("wandwork_native", [])
    points = to_board(np.asarray([s["tip_world"] for s in samples], float),
                      scene.table["board_angle_deg"])
    if len(points) < 2 or not np.isfinite(points).all():
        return 0.0
    route = mission["route"]
    if mission["mission_type"] == "route":
        # Stones in the order the path meets them, each passed on its side.
        sides = dict(map(tuple, route))
        count = 0
        for identity in sorted(sides, key=lambda i: -centers[i][0]):
            center = centers[identity]
            passed = np.flatnonzero((points[:-1, 0] > center[0]) & (points[1:, 0] <= center[0]))
            if not len(passed):
                break
            j = int(passed[0])
            t = (center[0] - points[j, 0]) / (points[j + 1, 0] - points[j, 0])
            above = points[j, 1] + t * (points[j + 1, 1] - points[j, 1]) > center[1]
            if ("U" if above else "D") != sides[identity]:
                break
            count += 1
    else:
        from vifbench.families.wandwork.circling_eval import LOOPS, turn_sequence
        pairs = tuple(map(tuple, route))
        found = turn_sequence(points, centers, pairs)
        matched = prefix_length(found, [i for i, m in pairs for _ in range(abs(LOOPS[m]))])
        count = 0
        for _, mode in pairs:
            if matched < abs(LOOPS[mode]):
                break
            matched -= abs(LOOPS[mode])
            count += 1
    return bounded_progress(False, count, len(route))

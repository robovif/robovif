from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from vifbench.core.axes import Cell
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json
from vifbench.envs.tabletop import Trajectory
from vifbench.eval.margins import calibrate_delta, task_margins

from .common import (HEAD_OWN_SCORE_FLOOR, INIT_DEG, JOINTS, PROFILE_BASE,
                     SCHEMES, demo_transform_mode, head_distinguishable,
                     head_goal_from_joints, head_pose,
                     locked_joints, scene, script_for_pose,
                     valid_achieved_pose, valid_goal, valid_head_goal)
from .evaluator import DeskLampEvaluator
from .text import compile_head_text, head_text, ordinary_head_text


MISSION_TYPE_HEAD = "d7_head"
# d7_head is the only desk_lamp family (owner ruling 2026-09-22; the joint-angle
# d7_pose family was removed: the pin-less plant often cannot reach a demanded pose).
MISSION_TYPES = (MISSION_TYPE_HEAD,)

# The d7_head goals are RECORDED, not demanded: build_lamp_goalbank.py
# runs the unpinned oracle on DeskLampBallEnv and stores what it reached.
# The generator must stay pure, so it only reads this file.
GOALBANK_PATH = Path(__file__).with_name("goalbank_head.json")
# one bank per difficulty row: the easy row's plant is a different
# machine, so its RECORDED goals cannot be shared with the 5-joint row
GOALBANK_PATHS = {
    PROFILE_BASE: GOALBANK_PATH,
    "easy": Path(__file__).with_name("goalbank_head_easy.json"),
}
# Historical instruction-split banks, retained only to audit old data:
# "train" = the in-distribution bank (original test cases whose every task goal
# bin is train-side, at their recorded seeds); "heldout_mission" = held-out goal bins
# regrouped within the held-out side. Built by an internal split-bank builder
# from the two banks above; the easy held-out bank is enlarged one (2026-10-03: the
# original 6 test cases + new held-out test cases at seeds 12006+). These are the
# banks of an earlier internal results table.
SPLIT_GOALBANK_PATHS = {
    (PROFILE_BASE, "train"): Path(__file__).with_name("goalbank_head.indist.json"),
    (PROFILE_BASE, "heldout_mission"): Path(__file__).with_name("goalbank_head.heldout_mission.json"),
    ("easy", "train"): Path(__file__).with_name("goalbank_head_easy.indist.json"),
    ("easy", "heldout_mission"): Path(__file__).with_name("goalbank_head_easy.heldout_mission.json"),
}
HEAD_VARYING_MISSION_KEYS = ("commanded_deg", "goal_deg", "goal_head")


# ------------------------------------------------------------ goal bank


@lru_cache(maxsize=4)
def _load_goalbank(path: str) -> dict[str, Any]:
    location = Path(path)
    if not location.exists():
        raise FileNotFoundError(
            f"desk_lamp {MISSION_TYPE_HEAD} needs the recorded goal bank at "
            f"{location}; build it with build_lamp_goalbank.py"
        )
    with open(location, "r", encoding="utf-8") as handle:
        bank = json.load(handle)
    if not isinstance(bank, dict) or "test_cases" not in bank:
        raise ValueError(f"malformed desk_lamp goal bank at {location}")
    return bank


def goalbank_path(profile: str = PROFILE_BASE) -> Path:
    key = str(profile)
    if key not in GOALBANK_PATHS:
        raise ValueError(f"unknown desk_lamp profile: {profile!r}")
    from .split import split_mode

    # Explicit splits now draw continuous goals or reuse manifest training
    # references. The full archive supplies physical reachability witnesses;
    # the historical hash-cell split banks are no longer selected.
    split_mode()  # validate configuration
    return GOALBANK_PATHS[key]


def load_goalbank(profile: str = PROFILE_BASE) -> dict[str, Any]:
    return _load_goalbank(str(goalbank_path(profile)))


def goalbank_seeds(profile: str = PROFILE_BASE) -> list[int]:
    """Published scene-seed cohort for the selected continuous split."""
    from .split import split_mode
    from .continuous import CASE_COUNTS, SEED_STARTS
    from . import initvar
    mode = split_mode()
    if initvar.enabled(profile):
        return initvar.cohort_seeds(mode)
    count = 600 if mode == "train" else CASE_COUNTS[mode]
    return list(range(SEED_STARTS[mode], SEED_STARTS[mode] + count))


# Eval-time admission rule ("lamp non-exclusive test cases skipped
# at eval", 2026-10-10). Success on a goal is u <= 1 on head height AND beam
# angle, so one head pose can satisfy two task goals iff BOTH goal-to-goal
# components are below 2 tau. The bank builders admitted test cases on
# achieved-pose-vs-sibling-goal separation, not goal-vs-goal, so a few test cases
# of the base default/train banks (24/1600, 22/1519) hold such a pair; strict
# ("every task succeeds on its own target") and the off-diagonal clause can
# then disagree. Rather than rebuilding the banks (training data stays as
# recorded), run_cells skips these test cases before generation and records them
# as excluded with reason NONEXCLUSIVE_REASON. A no-op on exclusive banks.
NONEXCLUSIVE_REASON = "non-exclusive targets"


def head_goals_overlap(
    goal_a: dict[str, float], goal_b: dict[str, float], profile: str = PROFILE_BASE
) -> bool:
    """True when the two closed success regions intersect, including 2 tau."""

    from .common import axis_from_azimuth_elevation, head_tau

    tau_h, tau_b = head_tau(profile)
    dh = abs(float(goal_a["height_mm"]) - float(goal_b["height_mm"])) / tau_h
    va = np.asarray(axis_from_azimuth_elevation(goal_a["azimuth_deg"], goal_a["elevation_deg"]), dtype=float)
    vb = np.asarray(axis_from_azimuth_elevation(goal_b["azimuth_deg"], goal_b["elevation_deg"]), dtype=float)
    db = float(np.degrees(np.arccos(np.clip(float(va @ vb), -1.0, 1.0)))) / tau_b
    return max(dh, db) <= 2.0 + 1e-9


@lru_cache(maxsize=8)
def _nonexclusive_seeds(path: str, profile: str) -> tuple[int, ...]:
    import itertools

    bank = _load_goalbank(path)
    return tuple(sorted(
        int(key)
        for key, test_case in bank["test_cases"].items()
        if any(
            head_goals_overlap(a["goal_head"], b["goal_head"], profile)
            for a, b in itertools.combinations(test_case["tasks"], 2)
        )
    ))


def nonexclusive_goalbank_seeds(profile: str = PROFILE_BASE) -> list[int]:
    """No current case is admitted with overlapping sibling success regions."""

    return []  # the sampler rejects goal-overlap before admission


def goalbank_tasks(
    seed: int, profile: str = PROFILE_BASE, *, attempt: int = 0
) -> list[dict[str, Any]]:
    from .split import split_mode
    from .continuous import sample_entries
    return sample_entries(seed, profile, split_mode(), attempt=attempt)


def _recorded_state(task: Task) -> dict[str, Any]:
    """The end state the goal bank recorded for this task -- the
    d7_head equivalent of replaying the script, except that replaying it
    on the ABSTRACT env would land on the commanded pose, which is
    exactly the pose the robot execution backend does not reach."""

    return {
        "family": "desk_lamp",
        "joints_deg": [float(v) for v in task.mission["goal_deg"]],
        "scheme": int(task.mission["schemes"]["test"]),
    }


def calibrate_head_test_case(test_case: TestCase) -> TestCase:
    """Measure the reference cross-score matrix from the RECORDED end
    states. No sim runs here: the bank already holds what the unpinned
    oracle reached on DeskLampBallEnv, and the oracle replays its
    commanded pose verbatim, so the recorded state IS the reference
    rollout's end state (deterministic plant, deterministic script)."""

    calibrated = copy.deepcopy(test_case)
    evaluator = DeskLampEvaluator()
    matrix: list[list[float]] = []
    for task in calibrated.tasks:
        final_state = _recorded_state(task)
        trajectory = Trajectory()
        matrix.append(
            [
                float(evaluator.score(trajectory, final_state, target).score)
                for target in calibrated.tasks
            ]
        )
    epsilon = max(
        1.0 - float(matrix[index][index]) for index in range(calibrated.k)
    )
    calibration = {
        "status": "bank_measured",
        "execution_backend": "DeskLampBallEnv(recorded)",
        "epsilon_score": float(epsilon),
        "delta_test_case": float(calibrate_delta([matrix], epsilon=epsilon)),
        "task_margins": [float(value) for value in task_margins(matrix)],
        "score_matrix": copy.deepcopy(matrix),
        "repeat_score_matrices": [copy.deepcopy(matrix)],
        "repeatability_byte_identical": True,
    }
    for task in calibrated.tasks:
        task.mission["score_calibration"] = copy.deepcopy(calibration)
    calibrated.validate()
    return calibrated


def head_gate(test_case: TestCase) -> dict[str, Any]:
    import itertools

    goals = [canonical_json(task.mission["goal_head"]) for task in test_case.tasks]
    calibration = test_case.tasks[0].mission.get("score_calibration", {})
    shared_calibration = (
        len(
            {
                canonical_json(task.mission.get("score_calibration", {}))
                for task in test_case.tasks
            }
        )
        == 1
    )
    matrix = calibration.get("score_matrix", [])
    measured = (
        calibration.get("status") == "bank_measured"
        and isinstance(matrix, list)
        and len(matrix) == test_case.k
        and shared_calibration
    )
    epsilon = float(calibration.get("epsilon_score", 0.0))
    delta_test_case = float(calibration.get("delta_test_case", 0.0))
    margins = task_margins(matrix) if measured else []
    diagonal_pass = measured and all(
        float(matrix[index][index]) >= HEAD_OWN_SCORE_FLOOR
        for index in range(test_case.k)
    )
    margin_pass = (
        measured
        and delta_test_case > 0.0
        and all(float(value) >= delta_test_case - 1e-12 for value in margins)
    )
    # the bank's construction constraint, re-checked at generation time
    separated = True
    for task in test_case.tasks:
        profile = task.mission.get("profile", PROFILE_BASE)
        height_mm, axis = head_pose(task.mission["goal_deg"])
        for sibling in test_case.tasks:
            if sibling is task:
                continue
            if not head_distinguishable(
                height_mm, axis, sibling.mission["goal_head"], profile
            ):
                separated = False
    exclusive = all(not head_goals_overlap(a.mission["goal_head"], b.mission["goal_head"],
                    a.mission.get("profile", PROFILE_BASE))
                    for a, b in itertools.combinations(test_case.tasks, 2))
    return {
        "k": test_case.k,
        "distinct_goals": len(set(goals)),
        "calibration_status": calibration.get("status", "uncalibrated"),
        "delta_test_case": round(delta_test_case, 6),
        "epsilon_score": round(epsilon, 6),
        "pairwise_distinguishable": bool(separated),
        "exclusive_goals": exclusive,
        "pass": (
            test_case.k == 3
            and len(set(goals)) == 3
            and diagonal_pass
            and margin_pass
            and separated
            and exclusive
        ),
    }


def verify_head_scripts(test_case: TestCase, profile: str = PROFILE_BASE) -> None:
    """The d7_head reference contract. The script is built from the
    COMMANDED pose (the oracle replays it verbatim); the goal is the
    quantised head pose the unpinned run actually reached. So the check
    is: the script is the canonical script of the commanded pose, the
    stated goal is exactly the quantisation of the recorded end state,
    and that end state scores its own goal and no sibling's."""

    evaluator = DeskLampEvaluator()
    for task in test_case.tasks:
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(test_case.instruction_scenes):
            raise ValueError("head scripts must match instruction scene count")
        commanded = task.mission["commanded_deg"]
        achieved = task.mission["goal_deg"]
        if not valid_goal(commanded, profile):
            raise ValueError(
                "desk_lamp head task commands an out-of-envelope pose"
            )
        if any(
            abs(float(achieved[k]) - float(INIT_DEG[k])) > 1e-6
            for k in locked_joints(profile)
        ):
            raise ValueError(
                "a locked desk_lamp joint moved: the weld is not holding"
            )
        if not valid_achieved_pose(achieved):
            raise ValueError(
                "desk_lamp head task records a pose outside the hard stops"
            )
        if not valid_head_goal(task.mission["goal_head"]):
            raise ValueError("desk_lamp head task carries a malformed goal")
        continuous = task.mission.get("goal_sampling") == "continuous_head_v1"
        from . import initvar
        start_varied = task.mission.get("goal_sampling") == initvar.GOAL_SAMPLING
        if start_varied:
            # The goal is the exact head pose the plant reached from this
            # test case's own start pose (initvar.py), not a grid value.
            if canonical_json(initvar.goal_from_joints(achieved)) != canonical_json(
                    task.mission["goal_head"]):
                raise ValueError("start-pose lamp goal is not the head pose it recorded")
            if initvar.region(task.mission["goal_head"]) != task.mission.get("goal_region"):
                raise ValueError("start-pose lamp goal lies outside its split's region")
            if initvar.init_satisfies(test_case.test_scene.table["lamp"]["init_deg"],
                                      task.mission["goal_head"]):
                raise ValueError("the lamp's start pose already satisfies its goal")
        elif not continuous and canonical_json(
            head_goal_from_joints(achieved, profile)
        ) != canonical_json(task.mission["goal_head"]):
            raise ValueError(
                "stated head goal is not the quantisation of the recorded "
                "end state: the goal bank and the metric disagree"
            )
        if continuous:
            from .continuous import outside_training
            if not outside_training(task.mission["goal_head"], profile):
                raise ValueError("continuous held-out lamp goal overlaps a trained mission")
        if "demo_transform" in task.mission:
            raise ValueError("desk_lamp base_v1 was withdrawn")
        for instruction_scene, script in zip(test_case.instruction_scenes, scripts):
            demo_lamp = instruction_scene.table["lamp"]
            test_lamp = test_case.test_scene.table["lamp"]
            if demo_lamp.get("base_transform") or test_lamp.get("base_transform"):
                raise ValueError("instruction and test lamps must stand directly on the desk")
            if demo_lamp["init_deg"] != test_lamp["init_deg"]:
                raise ValueError("instruction and test lamps must share the start pose")
            reference = script_for_pose(instruction_scene, commanded)
            if canonical_json(script) != canonical_json(reference):
                raise ValueError("head script does not match its commanded pose")
        shown = {
            "family": "desk_lamp",
            "joints_deg": task.instruction_spec["demonstrated_pose_deg"],
            "scheme": int(task.mission["schemes"]["demo"]),
        }
        if not evaluator.score(Trajectory(), shown, task).success:
            raise ValueError("video instruction does not realize its task's head goal")
        for sibling in test_case.tasks:
            if sibling is not task and evaluator.score(Trajectory(), shown, sibling).success:
                raise ValueError("video instruction satisfies a sibling goal")
        final_state = _recorded_state(task)
        own = evaluator.score(Trajectory(), final_state, task)
        if not own.success or own.score < HEAD_OWN_SCORE_FLOOR:
            raise ValueError(
                "recorded end state does not realize its declared head goal"
            )
        for sibling in test_case.tasks:
            if sibling is task:
                continue
            if evaluator.score(Trajectory(), final_state, sibling).success:
                raise ValueError(
                    "recorded end state satisfies a sibling goal: test_case is "
                    "degenerate"
                )


# Compatibility for historical runner reports. removed transform
# feasibility as an admission condition; every case uses the same base pose.
NO_DEMO_TRANSFORM_REASON = "no base_v1 video instruction placement (withdrawn)"


def untransformable_goalbank_seeds(profile: str = PROFILE_BASE) -> list[int]:
    locked_joints(profile)
    return []


def _head_instruction(
    video_instruction: Scene,
    script: list[dict[str, Any]],
    text: str | None,
    demonstrated: list[float],
    profile: str = PROFILE_BASE,
) -> dict[str, Any]:
    return {
        "instruction_scenes": [video_instruction.to_dict()],
        "scripts": [copy.deepcopy(script)],
        "text": text,
        "demonstrated_pose_deg": [float(v) for v in demonstrated],
        "difficulty": {
            "mission_type": MISSION_TYPE_HEAD,
            "stages": len(script),
            "goal_image_solvable": True,
            **({} if profile == PROFILE_BASE else {"profile": profile}),
        },
    }


def sample_head_test_case(
    cell: Cell,
    rng: np.random.Generator,
    seed: int,
    profile: str = PROFILE_BASE,
) -> TestCase:
    """Sample continuous held-out goals or exact source-trained goals."""

    from . import initvar

    init_deg = None
    if initvar.enabled(profile):
        # Hard row: this case's own start pose and goals, recorded offline
        # on the native plant. Validation IS the training case: draw its
        # scene from the training seed so every byte matches.
        from .split import split_mode

        mode = split_mode()
        cohort, source_seed = initvar.bank_key(seed, mode)
        if source_seed != int(seed):
            rng = np.random.default_rng(source_seed)
        case_entry = initvar.case_entry(seed, mode)
        init_deg = [float(v) for v in case_entry["init_deg"]]
        entries = case_entry["tasks"]
    scheme_pair = tuple(
        int(v) for v in rng.choice(len(SCHEMES), size=2, replace=False)
    )
    from .split import split_mode
    if split_mode() in ('validation', 'heldout_scene'):
        # reserved finishes. Hard validation and held-out scene reuse a
        # training case's start pose and goals and change only the finish.
        from .common import evaluation_scheme
        scheme_pair = (evaluation_scheme(seed), scheme_pair[1])
    test = scene(rng, video_instruction=False, schemes=scheme_pair, profile=profile,
                 init_deg=init_deg)
    video_instruction = scene(rng, video_instruction=True, schemes=scheme_pair, profile=profile,
                              init_deg=init_deg)
    demo_transform_mode()  # validate old settings; always uses an unmoved base
    if init_deg is None:
        entries = goalbank_tasks(seed, profile)
    tasks: list[Task] = []
    for index, entry in enumerate(entries):
        commanded = [float(v) for v in entry["commanded_deg"]]
        achieved = [float(v) for v in entry["achieved_deg"]]
        goal_head = {
            key: float(entry["goal_head"][key])
            for key in ("height_mm", "azimuth_deg", "elevation_deg")
        }
        assert valid_goal(commanded, profile) and valid_achieved_pose(achieved)
        script = script_for_pose(video_instruction, commanded)
        mission: dict[str, Any] = {
            "family": "desk_lamp",
            "mission_type": MISSION_TYPE_HEAD,
            "selection": sorted(test.part_ids()),
            "contact_rule": "pointer_nudge",
            "joints": list(JOINTS),
            "goal_deg": achieved,
            "commanded_deg": commanded,
            "goal_head": goal_head,
            "instruction_text_best_effort": True,
            "schemes": {"test": scheme_pair[0], "demo": scheme_pair[1]},
        }
        if entry.get("goal_sampling"):
            mission["goal_sampling"] = str(entry["goal_sampling"])
        if entry.get("goal_region"):
            mission["goal_region"] = str(entry["goal_region"])
        # the difficulty row is part of the task's identity from here
        # on: the evaluator reads it from the mission to pick the row's own head
        # grid / tau / d0. The key appears only for a non-default row, so
        # every base difficulty mission, bank and golden dump stays byte-identical.
        if str(profile) != PROFILE_BASE:
            mission["profile"] = str(profile)
        tasks.append(
            Task(
                mission=mission,
                cell=cell,
                instruction_spec=_head_instruction(
                    video_instruction,
                    script,
                    compile_head_text(cell, goal_head),
                    achieved,
                    profile,
                ),
                test_scene=test,
            )
        )
        # Keep the sentence available on video-only missions too, without
        # leaking text into the c2 policy input. Coordinate text is separate.
        tasks[-1].instruction_spec["ordinary_language_text"] = ordinary_head_text(goal_head)
        tasks[-1].instruction_spec["technical_language_text"] = head_text(goal_head)
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], HEAD_VARYING_MISSION_KEYS)
    verify_head_scripts(test_case, profile)
    test_case.validate()
    test_case = calibrate_head_test_case(test_case)
    gate = head_gate(test_case)
    if not gate["pass"]:
        raise RuntimeError(f"desk_lamp head test_case failed admission: {gate}")
    return test_case


def sample_test_case(
    cell: Cell,
    rng: np.random.Generator,
    *,
    mission_type: str = MISSION_TYPE_HEAD,
    seed: int | None = None,
    profile: str = PROFILE_BASE,
) -> TestCase:
    locked_joints(profile)              # validate
    if mission_type == MISSION_TYPE_HEAD:
        if seed is None:
            raise ValueError(
                "desk_lamp d7_head test_cases are keyed by seed into the "
                "recorded goal bank; pass the generation seed"
            )
        return sample_head_test_case(cell, rng, int(seed), profile)
    raise ValueError(f"unknown desk_lamp mission type: {mission_type!r}")


__all__ = [
    "NO_DEMO_TRANSFORM_REASON",
    "untransformable_goalbank_seeds",
    "MISSION_TYPES",
    "MISSION_TYPE_HEAD",
    "GOALBANK_PATH",
    "SPLIT_GOALBANK_PATHS",
    "GOALBANK_PATHS",
    "HEAD_VARYING_MISSION_KEYS",
    "calibrate_head_test_case",
    "goalbank_tasks",
    "goalbank_seeds",
    "goalbank_path",
    "head_gate",
    "load_goalbank",
    "sample_test_case",
    "sample_head_test_case",
    "verify_head_scripts",
]

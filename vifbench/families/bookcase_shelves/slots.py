from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from vifbench.core.axes import Cell, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.eval.margins import calibrate_delta, task_margins

from .common import (
    MAX_TARGET,
    MIN_TARGET,
    all_slot_ids,
    replay_script,
    scene,
    script_for_slots,
)
from .evaluator import BookcaseShelvesEvaluator
from .oracle import BookcaseShelvesOracle
from .text import compile_text


def _all_subsets() -> list[tuple[str, ...]]:
    import itertools

    names = all_slot_ids()
    out: list[tuple[str, ...]] = []
    for size in range(MIN_TARGET, MAX_TARGET + 1):
        out.extend(tuple(sorted(c)) for c in itertools.combinations(names, size))
    return out


def _held_out_subsets() -> frozenset[frozenset[str]]:
    """v3 instruction split: 14 of the 84 slot subsets (4 two-slot, 10
    three-slot) are reserved for held-out evaluation; a fixed draw so the
    split is the same in every process and every sweep."""
    subsets = _all_subsets()
    two = [s for s in subsets if len(s) == 2]
    three = [s for s in subsets if len(s) == 3]
    rng = np.random.default_rng(20260916)
    picked = [two[i] for i in rng.choice(len(two), 4, replace=False)]
    picked += [three[i] for i in rng.choice(len(three), 10, replace=False)]
    return frozenset(frozenset(s) for s in picked)


HELD_OUT_SUBSETS = _held_out_subsets()


def _split_mode() -> str:
    """"train" excludes the held-out subsets, "heldout_mission" samples only from
    them, "" (default) samples from all 84 -- selected by the
    VIF_BOOKCASE_SPLIT environment variable so the test case generator's seed
    contract is unchanged."""
    import os

    mode = os.environ.get("VIF_BOOKCASE_SPLIT", "").strip().lower()
    if mode not in ("", "train", "validation", "heldout_scene", "heldout_mission"):
        raise ValueError(f"VIF_BOOKCASE_SPLIT must be '', 'train' or 'heldout_mission', got {mode!r}")
    return mode


def _sample_slot_sets(rng: np.random.Generator, k: int = 3) -> list[tuple[str, ...]]:
    """K distinct 2-3 slot subsets of the 8 slots, sampled directly from
    the combinatorial space (84 possible targets) -- no curated bank.
    v3: restricted by the instruction split (see _split_mode)."""
    names = all_slot_ids()
    mode = _split_mode()
    pool = None
    if mode in ('validation', 'heldout_scene'):
        from vifbench.families.recorded_goals import goals
        pool = {frozenset(goal) for goal in goals('bookcase_shelves', 'easy')}
    chosen: list[tuple[str, ...]] = []
    seen: set[frozenset[str]] = set()
    while len(chosen) < k:
        size = int(rng.integers(MIN_TARGET, MAX_TARGET + 1))
        picks = rng.permutation(len(names))[:size]
        subset = tuple(sorted(names[int(index)] for index in picks))
        key = frozenset(subset)
        if key in seen:
            continue
        if pool is not None and key not in pool:
            continue
        if mode == "train" and key in HELD_OUT_SUBSETS:
            continue
        if mode == "heldout_mission" and key not in HELD_OUT_SUBSETS:
            continue
        seen.add(key)
        chosen.append(subset)
    return chosen


def calibrate_test_case(
    test_case: TestCase,
    *,
    env_factory: Callable[[], Any] = lambda: SpecTabletopEnv(mode="suction"),
    repeats: int = 2,
) -> TestCase:
    """Measure the reference cross-score matrix and store the delta
    (measured, as in box_modules and paper_cut)."""

    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 2:
        raise ValueError("bookcase_shelves calibration requires at least two repeats")
    calibrated = copy.deepcopy(test_case)
    evaluator = BookcaseShelvesEvaluator()
    matrices: list[list[list[float]]] = []
    replay_bytes: list[list[str]] = []
    backend_name = ""
    for _repeat in range(repeats):
        matrix: list[list[float]] = []
        byte_rows: list[str] = []
        for task in calibrated.tasks:
            env = env_factory()
            backend_name = type(env).__name__
            try:
                env.reset(calibrated.test_scene)
                trajectory = BookcaseShelvesOracle().run(env, task)
                final_state = copy.deepcopy(env.state())
                byte_rows.append(
                    canonical_json(
                        {
                            "trajectory": trajectory.to_dict(),
                            "final_state": final_state,
                        }
                    )
                )
                matrix.append(
                    [
                        float(evaluator.score(trajectory, final_state, target).score)
                        for target in calibrated.tasks
                    ]
                )
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
        matrices.append(matrix)
        replay_bytes.append(byte_rows)

    repeatability = max(
        abs(float(matrices[repeat][row][column]) - float(matrices[0][row][column]))
        for repeat in range(1, repeats)
        for row in range(calibrated.k)
        for column in range(calibrated.k)
    )
    diagonal_nuisance = max(
        1.0 - float(matrix[index][index])
        for matrix in matrices
        for index in range(calibrated.k)
    )
    epsilon = max(float(repeatability), float(diagonal_nuisance))
    canonical_matrix = matrices[0]
    margins = task_margins(canonical_matrix)
    calibration = {
        "status": "oracle_measured",
        "execution_backend": backend_name,
        "epsilon_score": epsilon,
        "delta_test_case": float(calibrate_delta(matrices, epsilon=epsilon)),
        "task_margins": [float(value) for value in margins],
        "score_matrix": copy.deepcopy(canonical_matrix),
        "repeat_score_matrices": copy.deepcopy(matrices),
        "repeatability_byte_identical": all(
            value == replay_bytes[0] for value in replay_bytes[1:]
        ),
    }
    for task in calibrated.tasks:
        task.mission["score_calibration"] = copy.deepcopy(calibration)
    calibrated.validate()
    return calibrated


def slots_gate(test_case: TestCase) -> dict[str, Any]:
    subsets = [frozenset(task.mission["occupied_slots"]) for task in test_case.tasks]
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
        calibration.get("status") == "oracle_measured"
        and isinstance(matrix, list)
        and len(matrix) == test_case.k
        and shared_calibration
    )
    epsilon = float(calibration.get("epsilon_score", 0.0))
    delta_test_case = float(calibration.get("delta_test_case", 0.0))
    margins = task_margins(matrix) if measured else []
    diagonal_pass = measured and all(
        float(matrix[index][index]) >= 1.0 - epsilon - 1e-12
        for index in range(test_case.k)
    )
    margin_pass = (
        measured
        and delta_test_case > 0.0
        and all(float(value) >= delta_test_case - 1e-12 for value in margins)
    )
    return {
        "k": test_case.k,
        "distinct_slot_sets": len(set(subsets)),
        "calibration_status": calibration.get("status", "uncalibrated"),
        "delta_test_case": round(delta_test_case, 6),
        "epsilon_score": round(epsilon, 6),
        "pass": (
            test_case.k == 3
            and len(set(subsets)) == 3
            and diagonal_pass
            and margin_pass
        ),
    }


def verify_slot_scripts(test_case: TestCase) -> None:
    """Every task's script must realize its own mission exactly (score 1.0) and
    fail every sibling's mission -- the reference-trajectory contract."""

    for task in test_case.tasks:
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(test_case.instruction_scenes):
            raise ValueError("slot scripts must match instruction scene count")
        expected = (
            task.mission["default_occupied_slots"]
            if task.cell.c == c4c_corrective
            else task.mission["occupied_slots"]
        )
        for instruction_scene, script in zip(test_case.instruction_scenes, scripts):
            _trajectory, final_state = replay_script(instruction_scene, script)
            evaluator = BookcaseShelvesEvaluator()
            own = evaluator.score(
                _trajectory, final_state, {**task.mission, "occupied_slots": expected}
            )
            if not own.success:
                raise ValueError("slot script does not realize its declared mission")
            if task.cell.c == c4c_corrective:
                continue
            for sibling in test_case.tasks:
                if sibling is task:
                    continue
                other = evaluator.score(_trajectory, final_state, sibling.mission)
                if other.success:
                    raise ValueError(
                        "slot script satisfies a sibling mission: test_case is degenerate"
                    )


def _instruction(
    video_instruction: Scene,
    script: list[dict[str, Any]],
    text: str | None,
    demonstrated: list[str],
) -> dict[str, Any]:
    return {
        "instruction_scenes": [video_instruction.to_dict()],
        "scripts": [copy.deepcopy(script)],
        "text": text,
        "demonstrated_slots": list(demonstrated),
        "difficulty": {
            "mission_type": "d7_slots",
            "shelf_count": len(demonstrated),
            "goal_image_solvable": True,
        },
    }


def sample_test_case(cell: Cell, rng: np.random.Generator) -> TestCase:
    test = scene(rng, video_instruction=False)
    video_instruction = scene(rng, video_instruction=True)
    slot_sets = _sample_slot_sets(rng)
    default_slots = list(slot_sets[0])
    default_script = script_for_slots(video_instruction, default_slots)
    tasks: list[Task] = []
    for subset in slot_sets:
        target_slots = list(subset)
        demonstrated = default_slots if cell.c == c4c_corrective else target_slots
        script = (
            default_script
            if cell.c == c4c_corrective
            else script_for_slots(video_instruction, target_slots)
        )
        mission: dict[str, Any] = {
            "family": "bookcase_shelves",
            "mission_type": "d7_slots",
            "selection": sorted(test.part_ids()),
            "contact_rule": "suction_pick_place",
            "occupied_slots": copy.deepcopy(target_slots),
        }
        if cell.c == c4c_corrective:
            mission.update(
                {
                    "default_occupied_slots": copy.deepcopy(default_slots),
                    "correction": {
                        "type": "replace_occupied_slots",
                        "occupied_slots": copy.deepcopy(target_slots),
                    },
                }
            )
        tasks.append(
            Task(
                mission=mission,
                cell=cell,
                instruction_spec=_instruction(
                    video_instruction,
                    script,
                    compile_text(cell, target_slots),
                    demonstrated,
                ),
                test_scene=test,
            )
        )
    varying_mission_keys = (
        ("correction", "occupied_slots")
        if cell.c == c4c_corrective
        else ("occupied_slots",)
    )
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], varying_mission_keys)
    verify_slot_scripts(test_case)
    test_case.validate()
    test_case = calibrate_test_case(test_case)
    gate = slots_gate(test_case)
    if not gate["pass"]:
        raise RuntimeError(f"bookcase_shelves test_case failed admission: {gate}")
    return test_case


__all__ = [
    "calibrate_test_case",
    "sample_test_case",
    "slots_gate",
    "verify_slot_scripts",
]

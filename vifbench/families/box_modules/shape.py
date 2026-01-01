from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from vifbench.core.axes import Cell, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.eval.margins import calibrate_delta, task_margins

from .common import (BOX_COUNT, COLS, HARD_GRID, MAX_LAYERS, Grid, Jitter,
                     grid_for_profile, grid_of_heights, heights_of, initial_occupied_cells,
                     jitter_for_profile, occupied_cells, rearrange_moves,
                     render_transform, replay_script, scene,
                     script_for_rearrange, valid_heights)
from .evaluator import BoxModulesEvaluator
from .split import held_out_profiles, split_mode, target_filter
from .oracle import BoxModulesOracle
from .text import compile_text


# Shared-start instruction. Copying
# the demonstrated column moves is the mission. Historical environment
# values remain accepted aliases; they cannot restore replay rejection.
DEMO_TRANSFORM_ENV = "VIF_BOX_DEMO_TRANSFORM"
DEMO_TRANSFORMS = ("", "same_start_v2", "replay_guard_v1", "replay_guard_v2")


def demo_transform_mode() -> str:
    import os

    mode = os.environ.get(DEMO_TRANSFORM_ENV, "").strip().lower()
    if mode not in DEMO_TRANSFORMS:
        raise ValueError(f"{DEMO_TRANSFORM_ENV} must be one of {DEMO_TRANSFORMS}, got {mode!r}")
    return "same_start_v2"


def replay_heights(test: Scene, script: list[dict[str, Any]], grid: Grid) -> tuple[tuple[int, ...], bool]:
    """(final column heights, box still held) of ``script`` replayed
    verbatim in ``test`` under the arm env's semantic dialect."""

    from vifbench.envs.box_arm import _slot_xy_to_cell

    transform = render_transform(test.table)
    heights = list(heights_of(initial_occupied_cells(test), grid.cols))
    cell = None
    held = False
    for row in script:
        if "goto" in row:
            try:
                cell = _slot_xy_to_cell(row["goto"], grid.cols, grid.max_layers, transform)
            except ValueError:
                cell = None
        elif row.get("pick"):
            if not held and cell is not None and heights[cell[0]] == cell[1] + 1:
                heights[cell[0]] -= 1
                held = True
        elif row.get("place"):
            if held and cell is not None and heights[cell[0]] == cell[1] and cell[1] < grid.max_layers:
                heights[cell[0]] += 1
                held = False
    return tuple(heights), held



def replay_column_moves(test: Scene, video_instruction: Scene, target: tuple[int, ...],
                        grid: Grid) -> tuple[tuple[int, ...], bool]:
    """Copy the ordered source/destination columns, always taking the top.

    This catches the more permissive shortcut that ignores the demonstrated
    layer and releases on the current stack top (as raw native release does).
    It is separate from absolute-coordinate semantic-script replay.
    """
    heights = list(heights_of(initial_occupied_cells(test), grid.cols))
    initial = heights_of(initial_occupied_cells(video_instruction), grid.cols)
    held = False
    for src, _sl, dst, _dl in rearrange_moves(initial, target, grid):
        if not held and heights[src] > 0:
            heights[src] -= 1
            held = True
        if held and heights[dst] < grid.max_layers:
            heights[dst] += 1
            held = False
    return tuple(heights), held

def replay_landings(test: Scene, video_instruction: Scene, targets: list[tuple[int, ...]], grid: Grid,
                    demonstrated: list[tuple[int, ...]] | None = None) -> list[int | None]:
    """Per task: the index of the task whose target the replayed
    video instruction produces in the target room (None: nobody).

    ``demonstrated[i]`` is the profile task i's video instruction script
    realizes -- its own target (the default, c1/c2/c3) or, for c4c, the
    ONE shared default profile every task is shown (guarding the
    per-target scripts there checked scripts nobody is shown)."""

    if demonstrated is None:
        demonstrated = targets
    if len(demonstrated) != len(targets):
        raise ValueError("one demonstrated profile per task")
    out: list[int | None] = []
    for heights in demonstrated:
        final, held = replay_heights(test, script_for_rearrange(video_instruction, occupied_cells(heights)), grid)
        out.append(None if held else next((j for j, t in enumerate(targets) if tuple(t) == final), None))
    return out


def _sample_heights(
    rng: np.random.Generator,
    k: int = 3,
    grid: Grid = HARD_GRID,
    accept: Callable[[tuple[int, ...]], bool] | None = None,
    exclude: frozenset[tuple[int, ...]] = frozenset(),
) -> list[tuple[int, ...]]:
    """K distinct column-height profiles drawn directly from the
    combinatorial space (compositions of grid.box_count into grid.cols
    columns, each height <= grid.max_layers; 101 profiles at the hard
    constants, 10 at the easy ones). Rejection sampling on the rng keeps
    generation byte-deterministic."""
    chosen: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    guard = 0
    while len(chosen) < k:
        guard += 1
        if guard > 10000:
            raise RuntimeError("box_modules height sampling did not converge")
        heights = tuple(
            int(v) for v in rng.integers(0, grid.max_layers + 1, grid.cols)
        )
        if sum(heights) != grid.box_count or heights in seen:
            continue
        if heights in exclude:
            continue
        if accept is not None and not accept(heights):
            continue
        seen.add(heights)
        chosen.append(heights)
    return chosen


def grid_is_row(grid: Grid, profile: str | None) -> str | None:
    """Map the grid actually in use back to a difficulty row name, so a
    caller that passed an explicit Grid still gets the right split pool (and
    an unrecognised grid gets no split at all)."""

    from .common import EASY_GRID, HARD_GRID

    if profile is not None:
        return str(profile)
    if grid == HARD_GRID:
        return "hard"
    if grid == EASY_GRID:
        return "easy"
    return None


def calibrate_test_case(
    test_case: TestCase,
    *,
    env_factory: Callable[[], Any] = lambda: SpecTabletopEnv(mode="suction"),
    repeats: int = 2,
) -> TestCase:
    """Measure the reference cross-score matrix and store the delta
    (measured, as in bookcase_shelves and paper_cut)."""

    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 2:
        raise ValueError("box_modules calibration requires at least two repeats")
    calibrated = copy.deepcopy(test_case)
    evaluator = BoxModulesEvaluator()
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
                trajectory = BoxModulesOracle().run(env, task)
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


def shape_gate(test_case: TestCase) -> dict[str, Any]:
    shapes = [frozenset(task.mission["occupied_cells"]) for task in test_case.tasks]
    initials = {tuple(task.mission["initial_heights"]) for task in test_case.tasks}
    # the column count is the episode's own, read off the profile in the mission
    rearranging = all(
        heights_of(
            task.mission["occupied_cells"], len(task.mission["initial_heights"])
        )
        != tuple(task.mission["initial_heights"])
        and heights_of(
            task.mission["occupied_cells"], len(task.mission["initial_heights"])
        )
        != tuple(task.mission["video_instruction_initial_heights"])
        for task in test_case.tasks
    )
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
    grid = grid_of_heights(tuple(test_case.test_scene.table["initial_heights"]))
    replay_landings = []
    for task in test_case.tasks:
        for script in task.instruction_spec.get("scripts", []):
            final, held = replay_heights(test_case.test_scene, script, grid)
            replay_landings.append(None if held else next(
                (j for j, target in enumerate(shapes)
                 if frozenset(occupied_cells(final)) == target), None))
    column_landings = []
    for task in test_case.tasks:
        shown = task.mission.get("default_occupied_cells", task.mission["occupied_cells"])
        instruction_scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
        final, held = replay_column_moves(test_case.test_scene, instruction_scene,
                                         heights_of(shown, grid.cols), grid)
        column_landings.append(None if held else next(
            (j for j, target in enumerate(shapes)
             if frozenset(occupied_cells(final)) == target), None))
    same_start = all(
        tuple(instruction.table["initial_heights"]) == tuple(test_case.test_scene.table["initial_heights"])
        and initial_occupied_cells(instruction) == initial_occupied_cells(test_case.test_scene)
        for instruction in test_case.instruction_scenes
    ) and all(
        tuple(task.mission["initial_heights"]) == tuple(test_case.test_scene.table["initial_heights"])
        and tuple(task.mission["video_instruction_initial_heights"]) == tuple(task.mission["initial_heights"])
        and task.instruction_spec["instruction_scenes"] == [s.to_dict() for s in test_case.instruction_scenes]
        for task in test_case.tasks
    )
    try:
        verify_shape_scripts(test_case)
        scripts_match = True
    except ValueError:
        scripts_match = False
    minimum_scripts = all(
        sum(row.get("pick") is True for row in script)
        == len(rearrange_moves(
            tuple(instruction.table["initial_heights"]),
            heights_of(task.instruction_spec["demonstrated_cells"], grid.cols), grid))
        for task in test_case.tasks
        for instruction, script in zip(test_case.instruction_scenes, task.instruction_spec["scripts"])
    )
    return {
        "k": test_case.k,
        "distinct_shapes": len(set(shapes)),
        "copied_script_landings": replay_landings,
        "copied_column_move_landings": column_landings,
        "instruction_test_same_start": bool(same_start),
        "scripts_match_mission": scripts_match,
        "minimum_move_scripts": minimum_scripts,
        "shared_initial": len(initials) == 1,
        "every_task_rearranges": bool(rearranging),
        "calibration_status": calibration.get("status", "uncalibrated"),
        "delta_test_case": round(delta_test_case, 6),
        "epsilon_score": round(epsilon, 6),
        "pass": (
            test_case.k == 3
            and len(set(shapes)) == 3
            and len(initials) == 1
            and rearranging
            and same_start
            and scripts_match
            and minimum_scripts
            and diagonal_pass
            and margin_pass
        ),
    }


def verify_shape_scripts(test_case: TestCase) -> None:
    """Every task's script must realize its own mission exactly (score 1.0) and
    fail every sibling's mission -- the reference-trajectory contract."""

    for task in test_case.tasks:
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(test_case.instruction_scenes):
            raise ValueError("shape scripts must match instruction scene count")
        expected = (
            task.mission["default_occupied_cells"]
            if task.cell.c == c4c_corrective
            else task.mission["occupied_cells"]
        )
        for instruction_scene, script in zip(test_case.instruction_scenes, scripts):
            _trajectory, final_state = replay_script(instruction_scene, script)
            evaluator = BoxModulesEvaluator()
            # Grade the script against its instruction scene occupancy.
            start = initial_occupied_cells(instruction_scene)
            own = evaluator.score(
                _trajectory,
                final_state,
                {**task.mission, "occupied_cells": expected},
                initial_occupancy=start,
            )
            if not own.success:
                raise ValueError("shape script does not realize its declared mission")
            if task.cell.c == c4c_corrective:
                continue
            for sibling in test_case.tasks:
                if sibling is task:
                    continue
                other = evaluator.score(
                    _trajectory, final_state, sibling.mission, initial_occupancy=start
                )
                if other.success:
                    raise ValueError(
                        "shape script satisfies a sibling mission: test_case is degenerate"
                    )


def _instruction(
    video_instruction: Scene,
    script: list[dict[str, Any]],
    text: str | None,
    demonstrated: list[str],
    move_count: int,
    grid: Grid = HARD_GRID,
) -> dict[str, Any]:
    return {
        "instruction_scenes": [video_instruction.to_dict()],
        "scripts": [copy.deepcopy(script)],
        "text": text,
        "demonstrated_cells": list(demonstrated),
        "difficulty": {
            "mission_type": "d7_shape",
            "box_count": grid.box_count,
            "move_count": int(move_count),
            "goal_image_solvable": True,
        },
    }


def _sample_test_case_once(
    cell: Cell,
    rng: np.random.Generator,
    grid: Grid | None = None,
    profile: str | None = None,
    jitter: Jitter | None = None,
) -> TestCase:
    # Three distinct targets and one shared start. Every target differs
    # from the start, so every episode requires at least one box move.
    if grid is None:
        grid = grid_for_profile(profile)
        if jitter is None:
            jitter = jitter_for_profile(profile)
    elif profile is not None:
        raise ValueError("pass either a grid or a profile name, not both")
    # Only TARGETS are split by whole profiles. The shared start remains
    # scene state and can be any other profile, including a held-out one.
    _row = grid_is_row(grid, profile)
    accept = None if _row is None else target_filter(_row)
    targets = _sample_heights(rng, 3, grid, accept=accept)
    if _row is not None and split_mode() == "train":
        assert all(h not in held_out_profiles(_row) for h in targets), "held-out training goal"
    test_initial = _sample_heights(rng, 1, grid, exclude=frozenset(targets))[0]
    video_instruction_initial = test_initial
    # Keep the existing independent camera and rigid-kit jitter draws.
    test = scene(rng, test_initial, grid, jitter)
    mode = demo_transform_mode()
    video_instruction = scene(rng, video_instruction_initial, grid, jitter)
    default_heights = targets[0]
    default_cells = occupied_cells(default_heights)
    default_script = script_for_rearrange(video_instruction, default_cells)
    default_moves = rearrange_moves(video_instruction_initial, default_heights, grid)
    tasks: list[Task] = []
    for heights in targets:
        assert valid_heights(heights, grid)
        target_cells = occupied_cells(heights)
        demonstrated = default_cells if cell.c == c4c_corrective else target_cells
        if cell.c == c4c_corrective:
            script = default_script
            move_count = len(default_moves)
        else:
            script = script_for_rearrange(video_instruction, target_cells)
            move_count = len(rearrange_moves(video_instruction_initial, heights, grid))
        mission: dict[str, Any] = {
            "family": "box_modules",
            "mission_type": "d7_shape",
            "selection": sorted(test.part_ids()),
            "contact_rule": "suction_pick_place",
            "occupied_cells": copy.deepcopy(target_cells),
            "initial_heights": list(test_initial),
            "video_instruction_initial_heights": list(video_instruction_initial),
        }
        mission["demo_transform"] = {"version": mode}
        if cell.c == c4c_corrective:
            mission.update(
                {
                    "default_heights": list(default_heights),
                    "default_occupied_cells": copy.deepcopy(default_cells),
                    "correction": {
                        "type": "replace_occupied_cells",
                        "occupied_cells": copy.deepcopy(target_cells),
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
                    compile_text(cell, heights),
                    demonstrated,
                    move_count,
                    grid,
                ),
                test_scene=test,
            )
        )
    varying_mission_keys = (
        ("correction", "occupied_cells")
        if cell.c == c4c_corrective
        else ("occupied_cells",)
    )
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], varying_mission_keys)
    verify_shape_scripts(test_case)
    test_case.validate()
    test_case = calibrate_test_case(test_case)
    gate = shape_gate(test_case)
    if not gate["pass"]:
        raise RuntimeError(f"box_modules test_case failed admission: {gate}")
    return test_case


def sample_test_case(
    cell: Cell,
    rng: np.random.Generator,
    grid: Grid | None = None,
    profile: str | None = None,
    jitter: Jitter | None = None,
) -> TestCase:
    """Sample a shared-start case; copying shown moves is allowed."""
    return _sample_test_case_once(cell, rng, grid, profile, jitter)


__all__ = [
    "DEMO_TRANSFORMS",
    "DEMO_TRANSFORM_ENV",
    "replay_heights",
    "replay_column_moves",
    "replay_landings",
    "calibrate_test_case",
    "sample_test_case",
    "shape_gate",
    "verify_shape_scripts",
]

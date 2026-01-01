from __future__ import annotations

import copy
import functools
import json
import os
import itertools
from typing import Any, Callable

import numpy as np

from vifbench.core.axes import Cell, c4c_corrective
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.core.scene import Scene, canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.eval.margins import calibrate_delta, task_margins

from .evaluator import JUDGE_V2_TOL_M, YAW_TOLERANCE_DEG, PaperCutEvaluator
from .oracle import PaperCutOracle

from .common import (
    CUTOUTS,
    Jitter,
    TASK_MIN_DISPLACEMENT_M,
    PARKING_CLEARANCE_M,
    PARKING_SLOT,
    arrangement_clear,
    cutouts_for_ids,
    cutouts_for_profile,
    kit_transform,
    jitter_for_profile,
    placement_region,
    placement_metrics,
    replay_script,
    sample_kit_order,
    scene,
    script_for_placements,
)
from .text import compile_text, corrective_text, ordinary_placement_text, placement_text

# ------------------------------------------------------------ instruction split
# VIF_PAPER_SPLIT (owner definition 2026-10-02; mirrors VIF_BOOKCASE_SPLIT /
# VIF_BOX_SPLIT).  The held-out factor is the TARGET arrangement (mission
# "placements", every cutout of the episode: 2 on easy, 4 on hard).
# An arrangement is SEEN iff some TRAINING episode of the same row has EVERY
# cutout's target within SEEN_RADIUS_M (Euclidean, pane xy) of the same
# cutout's target here; otherwise it is NOVEL.  The training arrangements ship
# in split_train_arrangements.json (row -> list of {cutout: [x, y]}), extracted
# from data_v4 clean_easy / clean_hard mission.placements (see its "source").
#   unset / ''  -> training-safe exact bank reuse
#   'heldout_mission'   -> every task arrangement is NOVEL   (split C)
#   'train' / 'validation' / 'heldout_scene' -> reuse a stored trained mission
# The held-out pool is continuous rejection sampling, never a grid
# or a finite list of units. All sampled targets retain canonical zero yaw,
# so yaw separation is zero; held-out membership is decided by xy distance.
SPLIT_ENV = "VIF_PAPER_SPLIT"
SEEN_RADIUS_M = JUDGE_V2_TOL_M
SEEN_YAW_TOLERANCE_DEG = YAW_TOLERANCE_DEG
SPLIT_DRAW_BUDGET = 2_000_000
TRAIN_ARRANGEMENTS_FILE = "split_train_arrangements.json"


def split_mode() -> str:
    mode = os.environ.get(SPLIT_ENV, "").strip().lower() or "train"
    if mode not in ("", "train", "validation", "heldout_scene", "heldout_mission"):
        raise ValueError(f"{SPLIT_ENV} must be empty, train, validation, heldout_scene or heldout_mission, got {mode!r}")
    return mode


@functools.lru_cache(maxsize=None)
def _train_bank(ids: tuple[str, ...]) -> np.ndarray:
    """(N, len(ids), 2) training targets of the row whose roster is ``ids``."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), TRAIN_ARRANGEMENTS_FILE)
    with open(path) as handle:
        rows = json.load(handle)["rows"]
    for arrangements in rows.values():
        if arrangements and tuple(sorted(arrangements[0])) == ids:
            return np.asarray(
                [[arr[i] for i in ids] for arr in arrangements], dtype=float
            )
    raise ValueError(f"no paper_cut training arrangements for roster {ids}")


def nearest_train_distance(placements: dict[str, Any]) -> float:
    """min over training episodes of the max per-cutout xy distance."""
    ids = tuple(sorted(placements))
    bank = _train_bank(ids)
    here = np.asarray([placements[i] for i in ids], dtype=float)
    return float(np.linalg.norm(bank - here, axis=2).max(axis=1).min())


def is_seen_arrangement(placements: dict[str, Any], radius: float = SEEN_RADIUS_M) -> bool:
    return nearest_train_distance(placements) <= radius


def is_heldout_arrangement(placements: dict[str, Any]) -> bool:
    return not is_seen_arrangement(placements)


def arrangement_filter(
    mode: str | None = None,
) -> Callable[[dict[str, Any]], bool] | None:
    """Acceptance predicate; empty mode is training-safe bank reuse."""
    mode = split_mode() if mode is None else mode
    if mode == "heldout_mission":
        from vifbench.families import furniture_reservation as reservation
        if reservation.enabled():
            # The new train guard proves separation from the entire reserved
            # slab, independently of how many training missions are recorded.
            return lambda candidate: reservation.paper_allowed(candidate, mode)
        return is_heldout_arrangement
    return is_seen_arrangement


def _sample_arrangement(
    rng: np.random.Generator,
    cutouts: tuple[tuple[str, str, str], ...] = CUTOUTS,
    scale: float = 1.0,
    accept: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, list[float]]:
    """``scale`` is the episode's cutout scale: both the region (a bigger
    cutout needs a bigger margin to stay on the glass) and the true-shape
    clearance are taken at it, so the arrangement is valid for THIS kit.
    ``scale=1.0`` reproduces the unjittered sampler draw for draw."""
    receptacle_xy = np.asarray(PARKING_SLOT["xy"], dtype=float)
    region_x, region_y = placement_region(scale)
    for _ in range(20000 if accept is None else SPLIT_DRAW_BUDGET):
        if accept is is_seen_arrangement:
            # Reuse a complete trained mission, rather than independently
            # resampling a tiny high-dimensional neighbourhood. Geometry is
            # still checked against both scenes' actual cutout scale below.
            ids = tuple(sorted(part_id for part_id, _, _ in cutouts))
            if split_mode() in ('validation', 'heldout_scene'):
                from vifbench.families.recorded_goals import goals
                profile = 'easy' if len(ids) == 2 else 'hard'
                bank = np.asarray([[goal[name] for name in ids]
                    for goal in goals('paper_cut', profile)], dtype=float)
            else:
                bank = _train_bank(ids)
            centre = bank[int(rng.integers(len(bank)))]
            by_id = dict(zip(ids, centre))
            points = np.asarray([by_id[part_id] for part_id, _, _ in cutouts])
            if np.any(np.abs(points) > [region_x, region_y]):
                continue
        else:
            points = rng.uniform(
                [-region_x, -region_y], [region_x, region_y], size=(len(cutouts), 2)
            )
        if any(
            float(np.linalg.norm(point - receptacle_xy)) < PARKING_CLEARANCE_M
            for point in points
        ):
            continue
        candidate = {
            part_id: [round(float(x), 4), round(float(y), 4)]
            for (part_id, _motif, _name), (x, y) in zip(cutouts, points)
        }
        from vifbench.families import furniture_reservation as reservation
        if (reservation.enabled() and accept is is_seen_arrangement
                and not reservation.paper_allowed(candidate, 'train')):
            continue
        # true-shape clearance (PANE_GAP between red areas), not a centre distance
        if accept is not None and not accept(candidate):
            continue
        if arrangement_clear(candidate, scale=scale):
            return candidate
    raise RuntimeError("paper_cut arrangement sampling exhausted")


def _task_displacements(
    left: dict[str, list[float]], right: dict[str, list[float]]
) -> list[float]:
    return [
        float(
            np.linalg.norm(
                np.asarray(left[part_id], dtype=float)
                - np.asarray(right[part_id], dtype=float)
            )
        )
        for part_id, _sides, _name in cutouts_for_ids(left)
    ]


def sample_arrangements(
    rng: np.random.Generator,
    k: int = 3,
    cutouts: tuple[tuple[str, str, str], ...] = CUTOUTS,
    scale: float = 1.0,
    accept: Callable[[dict[str, Any]], bool] | None = None,
) -> list[dict[str, list[float]]]:
    """K arrangements; every cutout moves >= TASK_MIN_DISPLACEMENT_M
    between any two tasks, so a single misread cutout is scoreable.
    ``scale`` is the episode's cutout scale (see _sample_arrangement)."""
    for _ in range(400):
        candidates = [_sample_arrangement(rng, cutouts, scale, accept) for _ in range(k)]
        separations = [
            min(_task_displacements(left, right))
            for left, right in itertools.combinations(candidates, 2)
        ]
        if min(separations) >= TASK_MIN_DISPLACEMENT_M:
            return candidates
    raise RuntimeError("paper_cut test_case sampling exhausted")


def calibrate_test_case(
    test_case: TestCase,
    *,
    env_factory: Callable[[], Any] = lambda: SpecTabletopEnv(mode="suction"),
    repeats: int = 2,
) -> TestCase:
    """Measure the reference cross-score matrix and store the delta.

    Geometry gives the admission its displacement floor, but the scalar
    threshold is measured, never derived: the oracle is replayed per task
    and cross-scored against every sibling."""

    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 2:
        raise ValueError("paper_cut calibration requires at least two repeats")
    calibrated = copy.deepcopy(test_case)
    evaluator = PaperCutEvaluator()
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
                trajectory = PaperCutOracle().run(env, task)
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


def placement_gate(test_case: TestCase) -> dict[str, Any]:
    arrangements = [task.mission["placements"] for task in test_case.tasks]
    separations = [
        min(_task_displacements(left, right))
        for left, right in itertools.combinations(arrangements, 2)
    ]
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
        "pairwise_min_displacements": [round(value, 4) for value in separations],
        "minimum_displacement": round(min(separations, default=0.0), 4),
        "calibration_status": calibration.get("status", "uncalibrated"),
        "delta_test_case": round(delta_test_case, 6),
        "epsilon_score": round(epsilon, 6),
        "task_margins": [round(float(value), 6) for value in margins],
        "pass": (
            test_case.k == 3
            and min(separations, default=0.0) >= TASK_MIN_DISPLACEMENT_M
            and diagonal_pass
            and margin_pass
        ),
    }


def verify_placement_scripts(test_case: TestCase) -> None:
    """Every task's script must realize its own mission exactly (score 1.0) and
    fail every sibling's mission -- the reference-trajectory contract."""
    for task in test_case.tasks:
        scripts = task.instruction_spec.get("scripts")
        if not isinstance(scripts, list) or len(scripts) != len(test_case.instruction_scenes):
            raise ValueError("placement scripts must match instruction scene count")
        expected = (
            task.mission["default_placements"]
            if task.cell.c == c4c_corrective
            else task.mission["placements"]
        )
        for instruction_scene, script in zip(test_case.instruction_scenes, scripts):
            _trajectory, final_state = replay_script(instruction_scene, script)
            own = placement_metrics(final_state, expected)
            if own["within_tolerance"] != own["expected"]:
                raise ValueError("placement script does not realize its declared mission")
            if task.cell.c == c4c_corrective:
                continue
            for sibling in test_case.tasks:
                if sibling is task:
                    continue
                other = placement_metrics(final_state, sibling.mission["placements"])
                if other["within_tolerance"] == other["expected"]:
                    raise ValueError(
                        "placement script satisfies a sibling mission: test_case is degenerate"
                    )


def _instruction(
    video_instruction: Scene,
    script: list[dict[str, Any]],
    text: str | None,
    demonstrated: dict[str, list[float]],
) -> dict[str, Any]:
    return {
        "instruction_scenes": [video_instruction.to_dict()],
        "scripts": [copy.deepcopy(script)],
        "text": text,
        "demonstrated_placements": copy.deepcopy(demonstrated),
        "difficulty": {
            "mission_type": "d3_placement",
            "cutout_count": len(demonstrated),
            "cutout_size_m": 0.22,
            "goal_image_solvable": True,
            "task_min_displacement_m": TASK_MIN_DISPLACEMENT_M,
            "position_tolerance_m": JUDGE_V2_TOL_M,
            "yaw_tolerance_deg": YAW_TOLERANCE_DEG,
        },
    }


def sample_test_case(
    cell: Cell,
    rng: np.random.Generator,
    cutouts: tuple[tuple[str, str, str], ...] | None = None,
    profile: str | None = None,
    jitter: Jitter | None = None,
) -> TestCase:
    """``cutouts`` (or the named ``profile``) is the episode roster: four
    cutouts on hard, two on easy. It is threaded explicitly -- never a
    module global -- so it survives demo recording's spawned workers, and
    so is ``jitter``, the row's per-episode rigid-kit amplitudes.

    The test and the video instruction draw their kit jitter INDEPENDENTLY (each off
    its own scene seed). That is deliberate and reinforces replay-zero:
    the demo's kit is not only permuted relative to the test's, it sits
    somewhere else, so no kit coordinate transfers from video instruction to test."""
    if cutouts is None:
        cutouts = cutouts_for_profile(profile)
    elif profile is not None:
        raise ValueError("pass either a cutout roster or a profile name, not both")
    if jitter is None and profile is not None:
        jitter = jitter_for_profile(profile)
    test_order = sample_kit_order(rng, cutouts=cutouts)
    test = scene(rng, test_order, jitter)
    video_instruction = scene(rng, sample_kit_order(rng, avoid=test_order, cutouts=cutouts), jitter)   # derangement: replay-zero
    # The arrangement has to clear at the size the cutouts actually are, and the
    # test and the video instruction draw their kit scale INDEPENDENTLY -- the pane render
    # runs on the test's cutouts and the demo render on the video instruction's -- so the
    # binding size is the larger of the two.
    arrangement_scale = max(kit_transform(test.table)[0], kit_transform(video_instruction.table)[0])
    arrangements = sample_arrangements(
        rng, 3, cutouts, arrangement_scale, arrangement_filter()
    )
    default_placements = arrangements[0]
    default_script = script_for_placements(video_instruction, default_placements)
    tasks: list[Task] = []
    for index, placements in enumerate(arrangements):
        demonstrated = (
            default_placements if cell.c == c4c_corrective else placements
        )
        script = (
            default_script
            if cell.c == c4c_corrective
            else script_for_placements(video_instruction, placements)
        )
        mission: dict[str, Any] = {
            "family": "paper_cut",
            "mission_type": "d3_placement",
            "selection": sorted(test.part_ids()),
            "contact_rule": "suction_pick_place",
            "placements": copy.deepcopy(placements),
            "instruction_text_best_effort": True,
        }
        if cell.c == c4c_corrective:
            mission.update(
                {
                    "default_placements": copy.deepcopy(default_placements),
                    "correction": {
                        "type": "replace_placements",
                        "placements": copy.deepcopy(placements),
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
                    compile_text(cell, placements),
                    demonstrated,
                ),
                test_scene=test,
            )
        )
        tasks[-1].instruction_spec["ordinary_language_text"] = ordinary_placement_text(placements)
        tasks[-1].instruction_spec["technical_language_text"] = (
            corrective_text(placements) if cell.c == c4c_corrective else placement_text(placements)
        )
    varying_mission_keys = (
        ("correction", "placements")
        if cell.c == c4c_corrective
        else ("placements",)
    )
    test_case = TestCase(test, shuffle_tasks(rng, tasks), [video_instruction], varying_mission_keys)
    verify_placement_scripts(test_case)
    test_case.validate()
    test_case = calibrate_test_case(test_case)
    gate = placement_gate(test_case)
    if not gate["pass"]:
        raise RuntimeError(f"paper_cut test_case failed admission: {gate}")
    return test_case


__all__ = [
    "SPLIT_ENV",
    "arrangement_filter",
    "SEEN_RADIUS_M",
    "is_heldout_arrangement",
    "is_seen_arrangement",
    "nearest_train_distance",
    "split_mode",
    "calibrate_test_case",
    "placement_gate",
    "sample_arrangements",
    "sample_test_case",
    "verify_placement_scripts",
]

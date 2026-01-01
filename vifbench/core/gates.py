from __future__ import annotations

import inspect
import time
from typing import Any, Callable

import numpy as np

from .test_case import TestCase, Task


def _new_env(env_factory: Callable[[], Any] | type) -> Any:
    return env_factory()


def _rollout(oracle: Any, env: Any, task: Task) -> Any:
    if isinstance(oracle, type):
        oracle = oracle()
    run = getattr(oracle, "run", oracle)
    return run(env, task)


def _score(evaluator: Any, trajectory: Any, final_state: dict[str, Any], task: Task) -> Any:
    if isinstance(evaluator, type):
        evaluator = evaluator()
    score = getattr(evaluator, "score", evaluator)
    parameter_count = len(inspect.signature(score).parameters)
    if parameter_count >= 3:
        return score(trajectory, final_state, task)
    return score(trajectory, task)


def run_test_case_gate(
    test_case: TestCase,
    env_factory: Callable[[], Any] | type,
    oracle: Any,
    evaluator: Any,
) -> dict[str, Any]:
    """Run K oracle episodes and cross-score the resulting K trajectories."""
    test_case.validate()
    trajectories = []
    final_states = []
    for task in test_case.tasks:
        env = _new_env(env_factory)
        try:
            env.reset(test_case.test_scene)
            trajectories.append(_rollout(oracle, env, task))
            final_states.append(env.state())
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
    matrix = [
        [
            _score(evaluator, trajectories[row], final_states[row], test_case.tasks[column])
            for column in range(test_case.k)
        ]
        for row in range(test_case.k)
    ]
    diagonal = [bool(matrix[index][index].success) for index in range(test_case.k)]
    offdiagonal = [
        not bool(matrix[row][column].success)
        for row in range(test_case.k)
        for column in range(test_case.k)
        if row != column
    ]
    success_rate = sum(diagonal) / len(diagonal)
    offdiag_fail = sum(offdiagonal) / len(offdiagonal)
    pair_divergences: list[int] = []
    for left in range(test_case.k):
        for right in range(left + 1, test_case.k):
            left_mission = test_case.tasks[left].mission
            right_mission = test_case.tasks[right].mission
            divergences = []
            for key in test_case.varying_mission_keys:
                left_value = left_mission[key]
                right_value = right_mission[key]
                if left_value == right_value:
                    continue
                if isinstance(left_value, list) and isinstance(right_value, list):
                    divergences.append(
                        next(
                        (
                            index
                            for index in range(max(len(left_value), len(right_value)))
                            if index >= len(left_value)
                            or index >= len(right_value)
                            or left_value[index] != right_value[index]
                        ),
                        0,
                    )
                    )
            if divergences:
                pair_divergences.append(min(divergences))
    return {
        "success_rate": success_rate,
        "offdiag_fail": offdiag_fail,
        "strict_pass": success_rate == 1.0 and offdiag_fail == 1.0,
        "matrix": matrix,
        "earliest_divergence": {
            "minimum": min(pair_divergences) if pair_divergences else None,
            "mean": (
                sum(pair_divergences) / len(pair_divergences)
                if pair_divergences
                else None
            ),
        },
    }


def run_test_case_gate_sim(
    test_case: TestCase,
    sim_env_factory: Callable[[], Any] | type,
    oracle: Any,
    evaluator: Any,
    spec_env_factory: Callable[[], Any] | type | None = None,
) -> dict[str, Any]:
    """Report frozen-evaluator results through spec and robot execution."""

    if spec_env_factory is None:
        from vifbench.envs.tabletop import SpecTabletopEnv

        spec_env_factory = SpecTabletopEnv
    spec_started = time.perf_counter()
    spec = run_test_case_gate(test_case, spec_env_factory, oracle, evaluator)
    spec_wall = time.perf_counter() - spec_started
    sim_started = time.perf_counter()
    sim = run_test_case_gate(test_case, sim_env_factory, oracle, evaluator)
    sim_wall = time.perf_counter() - sim_started
    return {
        "spec": spec,
        "sim": sim,
        "instruction_difficulty": {
            "success_rate": spec["success_rate"],
            "offdiag_fail": spec["offdiag_fail"],
        },
        "execution_difficulty": {
            "success_rate": sim["success_rate"],
            "offdiag_fail": sim["offdiag_fail"],
            "diagonal_gap_from_spec": spec["success_rate"] - sim["success_rate"],
        },
        "wall_seconds": {"spec": spec_wall, "sim": sim_wall},
        "sim_wall_seconds_per_rollout": sim_wall / test_case.k,
        "strict_pass": bool(spec["strict_pass"] and sim["strict_pass"]),
    }


def determinism_gate(generate_fn: Callable[..., TestCase], seed: int) -> bool:
    parameters = list(inspect.signature(generate_fn).parameters.values())
    takes_rng = bool(parameters and "rng" in parameters[0].name.lower())
    if takes_rng:
        left = generate_fn(np.random.default_rng(seed))
        right = generate_fn(np.random.default_rng(seed))
    else:
        left = generate_fn(seed)
        right = generate_fn(seed)
    return left.canonical_json().encode("utf-8") == right.canonical_json().encode("utf-8")


def instruction_blind_probe(
    test_case: TestCase,
    env_factory: Callable[[], Any] | type,
    oracle: Any,
    evaluator: Any,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute one task's plan for every instruction, without inspecting any instruction."""
    test_case.validate()
    fixed_index = int(np.random.default_rng(seed).integers(0, test_case.k))
    env = _new_env(env_factory)
    env.reset(test_case.test_scene)
    trajectory = _rollout(oracle, env, test_case.tasks[fixed_index])
    final_state = env.state()
    results = [
        _score(evaluator, trajectory, final_state, task) for task in test_case.tasks
    ]
    successes = [bool(result.success) for result in results]
    return {
        "fixed_task": fixed_index,
        "success_rate": sum(successes) / len(successes),
        "strict_pass": all(successes),
        "test_case_failure": not all(successes),
        "results": results,
    }


def _probe_summary(results: list[Any]) -> dict[str, Any]:
    successes = [bool(result.success) for result in results]
    return {
        "success_rate": sum(successes) / len(successes),
        "strict_pass": all(successes),
        "test_case_failure": not all(successes),
        "results": results,
    }


def screen_copy_probe(test_case: TestCase, env_factory: Callable[[], Any] | type, evaluator: Any) -> dict[str, Any]:
    """Replay video_instruction-frame coordinates unchanged in the re-laid-out test scene."""
    results = []
    for task in test_case.tasks:
        env = _new_env(env_factory)
        env.reset(test_case.test_scene)
        script = task.instruction_spec["scripts"][-1]
        for step in script:
            if "goto" in step:
                env.step({"goto": list(step["goto"])})
            elif step.get("touch") is True:
                env.step({"touch": True})
        results.append(_score(evaluator, env.trajectory, env.state(), task))
    return _probe_summary(results)


def goal_image_probe(test_case: TestCase, env_factory: Callable[[], Any] | type, evaluator: Any) -> dict[str, Any]:
    """Touch the selected terminal set in one canonical order, ignoring sequence evidence."""
    canonical_order = sorted(test_case.tasks[0].mission["selection"])
    results = []
    for task in test_case.tasks:
        env = _new_env(env_factory)
        env.reset(test_case.test_scene)
        positions = {part["id"]: part["pose"]["xy"] for part in env.state()["parts"]}
        for part_id in canonical_order:
            env.step({"goto": list(positions[part_id])})
            env.step({"touch": True})
        results.append(_score(evaluator, env.trajectory, env.state(), task))
    return _probe_summary(results)

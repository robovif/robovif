"""Short, geometry-derived departures for physically supported free cargo."""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np


def translated_gap_gradients(ik: Any, q: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Native signed-distance gradients under a rigid tool/cargo translation.

    Only scratch free-joint positions move for this numerical derivative.
    No attachment or change to the actual simulator is made.
    """
    import mujoco
    epsilon = 1e-5
    gradients = np.zeros((len(pairs), 3))
    try:
        for axis in range(3):
            distances = []
            for sign in (-1., 1.):
                ik.forward(q)
                for payload in ik.payloads:
                    ik.data.qpos[payload.qpos_address + axis] += sign*epsilon
                mujoco.mj_kinematics(ik.model, ik.data)
                distances.append(np.array([mujoco.mj_geomDistance(ik.model, ik.data, *pair,
                    max(.025, ik.margin+.001), None) for pair in pairs], dtype=float))
            gradients[:, axis] = (distances[1]-distances[0])/(2.*epsilon)
    finally:
        ik.forward(q)
    if not np.isfinite(gradients).all():
        raise ValueError("nonfinite native initial-escape distance gradient")
    return gradients


def escape_candidates(gradients: np.ndarray, required: np.ndarray, maximum: float) -> list[np.ndarray]:
    """Project raised departures through positive-gap half spaces.

    Linear predictions propose candidates. Exact IK and the independently
    sampled whole path decide whether any candidate is executable.
    """
    import quadprog
    candidates = []
    eye = np.eye(3)
    for gain in (np.maximum(required+.0005, .003), np.zeros(len(required))):
        for height in (.025, .015, .035):
            preferred = np.array([0., 0., min(height, maximum)])
            # g*d >= requested gap increase; also retain a short raised move.
            rows = np.vstack((gradients, eye, -eye, [0., 0., 1.]))
            bounds = np.r_[gain, np.full(6, -maximum), .008]
            try:
                candidate = quadprog.solve_qp(eye, preferred, rows.T, bounds)[0]
            except ValueError:
                continue
            if np.linalg.norm(candidate) > maximum+1e-9:
                continue
            if len(gradients) and np.min(gradients@candidate) < -1e-9:
                continue
            if not any(np.linalg.norm(candidate-old) <= 1e-7 for old in candidates):
                candidates.append(candidate)
    return candidates


def _search(solver: Any, env: Any, *, continuation: Sequence[Any] = (), complete: bool = False, exclude_geoms: Sequence[str | int] = (),
                       contact: bool = True, aux: float = 1., maximum_distance: float = .035,
                       diagnostics: dict[str, Any] | None = None) -> Any:
    """Return a non-stop departure and its verified complete motion plan.

    With no physically supported free cargo this returns (None, None) before creating
    an IK solver. All candidates preserve each initial positive gap, recover
    nominal margins within the existing40mm/.2rad escape budget, and pass the
    ordinary joint-spline/IK-line/joint-limit/collision/time checks. Nothing is
    executed here. Every candidate is checked together with its continuation.
    """
    from .payload import planning_payloads
    from .solver import KeyPose, MotionPlanningError

    if not math.isfinite(maximum_distance) or not .008 <= maximum_distance <= .035:
        raise ValueError("initial escape must fit inside the35mm departure limit")
    details = {} if diagnostics is None else diagnostics
    started = time.perf_counter()
    details.update(status="searching", attempts=[])
    snapshots = planning_payloads(env)
    if not snapshots:
        details.update(status="no_supported_cargo", planning_seconds=time.perf_counter()-started)
        return None, solver.plan(env, continuation) if complete else None
    ik = solver._ik(env, solver.collision_margin)
    ik.set_payloads(snapshots)
    q = ik.current_q()
    position, rotation = ik.forward(q)
    gaps = ik.initial_buffer_gaps(q, exclude_geoms, contact=contact)
    gaps = {pair: values for pair, values in gaps.items()
            if any(g in ik.payload_geoms for g in pair)
            and not any(g in ik.self_geoms for g in pair)}
    pairs = sorted(gaps)
    if pairs:
        gradients = translated_gap_gradients(ik, q, pairs)
        required = np.array([gaps[pair][1]-gaps[pair][0] for pair in pairs])
        candidates = escape_candidates(gradients, required, maximum_distance)
        details["initial_pairs"] = [{"pair": list(pair), "gap_m": gaps[pair][0],
            "nominal_m": gaps[pair][1], "translation_gradient": gradient.tolist()}
            for pair, gradient in zip(pairs, gradients)]
    else:
        candidates = [np.array([0., 0., min(.025, maximum_distance)])]
    for displacement in candidates:
        attempt = {"displacement_m": displacement.tolist()}
        details["attempts"].append(attempt)
        key = KeyPose(position+displacement, rotation, stop=False, approach="line",
                      aux=aux, exclude_geoms=exclude_geoms, contact=contact)
        try:
            verified = solver.plan(env, [key, *continuation], payloads=snapshots)
        except MotionPlanningError as error:
            attempt.update(success=False, error=str(error), diagnostics=error.diagnostics)
            continue
        attempt.update(success=True, diagnostics=verified.diagnostics.copy())
        details.update(status="verified", displacement_m=displacement.tolist(),
                       planning_seconds=time.perf_counter()-started)
        return key, verified
    details.update(status="no_verified_escape", planning_seconds=time.perf_counter()-started)
    raise MotionPlanningError("no bounded monotone cargo departure was found", diagnostics=details.copy())


def _initial_escape(solver: Any, env: Any, **kwargs: Any) -> tuple[Any, Any]:
    """Charge search overhead once without recharging failed inner plans."""
    started = time.perf_counter()
    from .solver import MotionPlanningError

    details = kwargs.get("diagnostics")
    if details is None:
        details = {}
        kwargs["diagnostics"] = details
    first_failure = len(getattr(env, "_motion_failed_plans", ()))

    def costs(selected: float = 0.) -> dict[str, float]:
        elapsed = time.perf_counter()-started
        failures = getattr(env, "_motion_failed_plans", ())[first_failure:]
        failed = sum(float(entry.get("planning_seconds", 0.)) for entry in failures)
        return {"initial_escape_search_total_seconds": elapsed,
                "initial_escape_inner_failed_planning_seconds": failed,
                "initial_escape_selected_planning_seconds": selected,
                "initial_escape_search_overhead_seconds": max(0., elapsed-failed-selected)}
    try:
        key, plan = _search(solver, env, **kwargs)
    except Exception as error:
        timing = costs()
        details.update(timing)
        details.setdefault("status", "search_error")
        if not hasattr(env, "_motion_failed_plans"):
            env._motion_failed_plans = []
        env._motion_failed_plans.append({**timing,
            "planning_seconds": timing["initial_escape_search_overhead_seconds"],
            "failed": True, "failure_type": type(error).__name__, "error": str(error),
            "initial_escape_overhead_marker": True})
        if isinstance(error, MotionPlanningError):
            error.diagnostics = details.copy()
        raise
    selected = 0. if plan is None else float(plan.diagnostics.get("planning_seconds", 0.))
    timing = costs(selected)
    details.update(timing)
    if plan is not None:
        # Failed attempts already exist in the environment's failed-plan
        # registry. Charge only this search's remaining setup/gradient/QP cost.
        plan.diagnostics.update(timing)
        plan.diagnostics["planning_seconds"] = selected+timing["initial_escape_search_overhead_seconds"]
    return key, plan


def initial_escape_key(solver: Any, env: Any, **kwargs: Any) -> Any:
    """A verified standalone key proposal; recheck any later continuation."""
    key, plan = _initial_escape(solver, env, **kwargs)
    if plan is not None:
        # This successful verification is discarded rather than executed.
        # Keep its cost in the existing heterogeneous diagnostics ledger;
        # failed inner candidates are already recorded separately.
        if not hasattr(env, "_motion_plans"):
            env._motion_plans = []
        env._motion_plans.append({**plan.diagnostics,
            "evidence_status": "verified_proposal", "proposal_only": True,
            "executed_steps": 0})
    return key


def plan_with_initial_escape(solver: Any, env: Any, key_poses: Sequence[Any], **kwargs: Any) -> Any:
    """Select a departure using the complete continuous carry as authority.

    This does not insert a stop: the returned plan blends through the escape
    key. If blending rejects one candidate, the next departure is considered.
    Without actual cargo, use ordinary planning with exactly the caller's keys.
    """
    _, plan = _initial_escape(solver, env, continuation=key_poses, complete=True, **kwargs)
    return plan

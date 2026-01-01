"""C2 joint splines, TOPP-RA timing, and public-action-only execution."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import copy
import math
import time
from typing import Any, Sequence

import numpy as np

from vifbench.core.oracle import OracleIncompletableError

from .ik import (IKError, IKSolver, NATURAL_READY, PANDA_ACCELERATION, PANDA_VELOCITY,
                 SELF_CLEARANCE, POSITIVE_PADDING_TOLERANCE)


class MotionPlanningError(OracleIncompletableError):
    """The requested path has no verified trajectory within the retry budget."""

    def __init__(self, message: str, *, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.diagnostics = {} if diagnostics is None else diagnostics


class _VisibleContinuationRetry(MotionPlanningError):
    """Internal witness on a retained, actually executed continuation."""
    def __init__(self, raw_state, edge, failure, floors, terminal_requirements=()):
        super().__init__("retained continuation needs a visible clearance via")
        self.raw_state, self.edge, self.failure, self.floors = raw_state, edge, failure, floors
        self.terminal_requirements = terminal_requirements


class _DisturbedExecution(Exception):
    """A completed, validated tick was explicitly substituted by the recorder."""
    def __init__(self, sample_index: int, remaining_key_index: int):
        self.sample_index, self.remaining_key_index = sample_index, remaining_key_index


@dataclass(frozen=True)
class KeyPose:
    """A task pose; ``contact`` scopes expected moving-object contact.

    With explicit ``exclude_geoms``, contact=True permits only declared
    fingertips against those selected movable bodies in static prediction.
    It trusts a bounded physical rollout to move a spring/object, while all
    actual contacts keep the runtime 1 mm cap. Fixed tables never qualify.
    """
    position: Any
    rotation: Any | None = None
    stop: bool = False
    approach: str | None = None
    aux: float = 1.
    exclude_geoms: tuple[str | int, ...] = ()
    contact: bool = False

    def __post_init__(self) -> None:
        position = np.asarray(self.position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("KeyPose.position must be finite xyz")
        if self.approach not in (None, "line"):
            raise ValueError("approach must be None or 'line'")
        if not math.isfinite(float(self.aux)):
            raise ValueError("aux must be finite")
        object.__setattr__(self, "position", position.copy())
        object.__setattr__(self, "exclude_geoms", tuple(self.exclude_geoms))


@dataclass(frozen=True)
class MotionSample:
    q: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    time: float
    aux: float
    restart_key_index: int | None = None


@dataclass
class MotionPlan:
    samples: list[MotionSample]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    start_q: np.ndarray | None = None
    payloads: tuple[Any, ...] = ()
    model_identity: int | None = None
    scene_state: dict[str, np.ndarray] | None = None
    key_poses: tuple[KeyPose, ...] = ()

    @property
    def duration(self) -> float:
        return self.samples[-1].time if self.samples else 0.


class MotionSolver:
    """Plan without modifying live state, execute through recorded OSC deltas.

    Non-stop keys share one spline and one TOPP-RA solve. A stop splits the
    trajectory only at a task event; the caller actuates the tool there.
    Collision exemptions name exact scene geoms and last only until that key.
    Selected moving objects may make intentional fingertip contact; static
    prediction then allows that pair to yield under real contact physics.
    Every actual arm/object contact still has the 1 mm penetration cap.
    """
    def __init__(self, *, control_frequency: float = 20., transit_speed: float = .40,
                 velocity_scale: float = .65, acceleration_scale: float = .45,
                 collision_margin: float = .01, max_replans: int = 10,
                 approach_speed: float = .15, time_stretch: float = 1.3,
                 transit_speed_ceiling: float | None = None, parameter_speed_limit: float | None = None,
                 projection_refinements: int = 5):
        self.dt = 1. / float(control_frequency)
        self.transit_speed = float(transit_speed)
        self.velocity_scale = float(velocity_scale)
        self.acceleration_scale = float(acceleration_scale)
        self.collision_margin = float(collision_margin)
        self.max_replans = int(max_replans)
        self.approach_speed = float(approach_speed)
        self.time_stretch = float(time_stretch)
        if type(projection_refinements) is not int or projection_refinements < 1:
            raise ValueError("projection refinements must be a positive integer")
        self.projection_refinements = projection_refinements
        self.parameter_speed_limit = parameter_speed_limit
        if parameter_speed_limit is not None and (not math.isfinite(parameter_speed_limit) or parameter_speed_limit <= 0. or not 0. < parameter_speed_limit*parameter_speed_limit < math.inf):
            raise ValueError("parameter speed limit must be finite and positive")
        self.transit_speed_ceiling = None if transit_speed_ceiling is None else float(transit_speed_ceiling)
        if self.transit_speed_ceiling is not None and (not math.isfinite(self.transit_speed_ceiling) or self.transit_speed_ceiling <= 0.):
            raise ValueError("transit speed ceiling must be finite and positive")
        if not math.isfinite(self.time_stretch) or self.time_stretch < 1.:
            raise ValueError("trajectory time stretch must be finite and at least1")
        if not all(math.isfinite(x) and x > 0 for x in (self.dt, self.transit_speed, self.velocity_scale, self.acceleration_scale, self.approach_speed)):
            raise ValueError("motion scales, speed, and frequency must be positive")
        if not math.isclose(self.dt, .05, rel_tol=0., abs_tol=1e-12):
            raise ValueError("shared Panda motion execution fixes control frequency at 20 Hz")

    @staticmethod
    def _ik(env: Any, margin: float) -> IKSolver:
        cached = getattr(env, "_motion_planner_ik", None)
        if cached is None or cached.model is not env._arm_kinematics()[0] or cached.margin != margin:
            previous = cached
            cached = IKSolver(env, margin=margin)
            configure = getattr(env, "_configure_motion_ik", None)
            if callable(configure):
                cached = configure(cached)
            if previous is not None and previous.model is cached.model:
                cached._runtime_payload_roots.update(previous._runtime_payload_roots)
            env._motion_planner_ik = cached
        return cached

    def initial_escape_key(self, env: Any, **kwargs: Any) -> KeyPose | None:
        """Propose a verified short departure from actual cargo/scene padding."""
        from .escape import initial_escape_key
        return initial_escape_key(self, env, **kwargs)

    def plan_with_initial_escape(self, env: Any, key_poses: Sequence[KeyPose], **kwargs: Any) -> MotionPlan:
        """Plan an actual cargo departure and continuation as one motion."""
        from .escape import plan_with_initial_escape
        return plan_with_initial_escape(self, env, key_poses, **kwargs)

    @staticmethod
    def _scene_state(ik: IKSolver) -> dict[str, np.ndarray]:
        live = ik.env._backend.sim.data
        omitted = set(int(i) for i in ik.qpos_ids)
        for payload in ik.payloads:
            omitted.update(range(payload.qpos_address, payload.qpos_address + 7))
        ids = np.array([i for i in range(ik.model.nq) if i not in omitted], dtype=int)
        return {"qpos_ids": ids, "qpos": np.asarray(live.qpos)[ids].copy(),
                "mocap_pos": np.asarray(live.mocap_pos).copy(),
                "mocap_quat": np.asarray(live.mocap_quat).copy()}

    def plan(self, env: Any, key_poses: Sequence[KeyPose], *, payloads: Sequence[Any] | None = None) -> MotionPlan:
        if any(not isinstance(key, KeyPose) for key in key_poses):
            raise TypeError("plan expects KeyPose values")
        started = time.perf_counter()
        diagnostics: dict[str, Any] = {"ik_calls": 0, "ik_failures": 0, "collision_checks": 0,
            "collision_failures": 0, "via_configurations": 0, "key_poses": len(key_poses),
            "intentional_contact_keys": sum(bool(getattr(key, "contact", False)) for key in key_poses)}
        try:
            from .payload import planning_payloads
            snapshots = planning_payloads(env, payloads)
            self._ik(env, self.collision_margin).set_payloads(snapshots)
            diagnostics["payloads"] = [{"object_id": payload.object_id, "body_id": payload.body_id,
                "geom_ids": list(payload.geom_ids),
                "tool_to_body_position": payload.tool_to_body_position.tolist(),
                "tool_to_body_rotation": payload.tool_to_body_rotation.tolist()} for payload in snapshots]
            return self._plan(env, key_poses, diagnostics, started)
        except Exception as error:
            diagnostics.update(planning_seconds=time.perf_counter() - started,
                               failed=True, error=str(error), failure_type=type(error).__name__)
            if not hasattr(env, "_motion_failed_plans"):
                env._motion_failed_plans = []
            env._motion_failed_plans.append(diagnostics.copy())
            if isinstance(error, MotionPlanningError):
                error.diagnostics = diagnostics.copy()
                raise
            if not isinstance(error, IKError):
                # Dependency, input-contract, and programming errors must not
                # become bounded oracle failures that a renderer may resample.
                raise
            raise MotionPlanningError(f"motion planning failed: {error}", diagnostics=diagnostics.copy()) from error

    def _plan(self, env: Any, key_poses: Sequence[KeyPose], diagnostics: dict[str, Any], started: float) -> MotionPlan:
        if not math.isclose(float(getattr(env, "dt", self.dt)), self.dt, rel_tol=0., abs_tol=1e-12):
            raise ValueError("environment and shared motion solver must both run at 20 Hz")
        ik = self._ik(env, self.collision_margin)
        start_q = ik.current_q()
        public = getattr(env, "_motion_setpoint", None)
        if public is None or getattr(public, "posture_q", None) is None:
            raise MotionPlanningError("canonical planning requires physically initialized public posture state")
        actual_metrics = ik.runtime_metrics()
        if max(actual_metrics.get("arm_scene_penetration_m", 0.),
               actual_metrics.get("arm_self_penetration_m", 0.),
               actual_metrics.get("payload_scene_penetration_m", 0.)) > .001+1e-9:
            raise MotionPlanningError("actual starting arm violates the physical1mm penetration cap")
        current_q = (public.posture_q.copy() if public is not None and public.posture_q is not None else start_q.copy())
        current_position, current_rotation = ik.forward(current_q)
        diagnostics["reference_start_q"] = current_q.tolist()
        diagnostics["actual_start_q"] = start_q.tolist()
        diagnostics["physical_start_time"] = float(env._backend.sim.data.time)
        diagnostics["physical_start_qvel"] = np.asarray(env._backend.sim.data.qvel)[ik.dof_ids].tolist()
        diagnostics["physical_start_qacc"] = np.asarray(env._backend.sim.data.qacc)[ik.dof_ids].tolist()
        if public is not None:
            diagnostics["public_start_state"] = {"pos": public.pos.tolist(), "rot": public.rot.tolist(),
                "posture_q": current_q.tolist(), "posture_velocity": public.posture_velocity.tolist(),
                "posture_target_velocity": getattr(public, "posture_target_velocity", np.zeros(7)).tolist(),
                "_posture_previous_valid_q": None if public._posture_previous_valid_q is None else public._posture_previous_valid_q.tolist(),
                "_posture_elapsed": public._posture_elapsed}
        diagnostics["_last_public_target_velocity"] = (getattr(public, "posture_target_velocity", np.zeros(7))).tolist()
        # Automatic endpoint padding is only for actual physically supported
        # cargo near scene geometry. Families without cargo keep nominal IK.
        payload_geoms = set(getattr(ik, "payload_geoms", ()))
        initial_gaps = (ik.initial_buffer_gaps(start_q, key_poses[0].exclude_geoms,
                            contact=key_poses[0].contact) if len(key_poses) and payload_geoms else {})
        robot_geoms = set(getattr(ik, "self_geoms", ()))
        initial_gaps = {pair: gaps for pair, gaps in initial_gaps.items()
                        if any(g in payload_geoms for g in pair)
                        and not any(g in robot_geoms for g in pair)}
        initial_floors = {pair: gap for pair, (gap, nominal) in initial_gaps.items()}
        if initial_floors:
            diagnostics["ik_initial_clearance_floors"] = [
                {"pair": list(pair), "floor_m": floor,
                 "nominal_gap_m": initial_gaps[pair][1]} for pair, floor in initial_floors.items()]
            if any(ik.geom_distance(current_q, pair) < floor-POSITIVE_PADDING_TOLERANCE for pair, floor in initial_floors.items()):
                current_q = self._cargo_canonical_origin(ik, start_q, current_q, key_poses[0],
                                                        initial_gaps, diagnostics)
                current_position, current_rotation = ik.forward(current_q)
                diagnostics["reference_start_q"] = start_q.tolist()
            # An already-safer public reference still omits the actual-to-
            # reference transition. Certify every measured cargo escape from
            # its physical q/v/a, not only references that worsen a floor.
            if not diagnostics.get("cargo_reference_bridge"):
                actual_position, _ = ik.forward(start_q)
                diagnostics["cargo_reference_bridge"] = {
                    "translation_m": (current_position-actual_position).tolist(),
                    "canonical_origin_q": current_q.tolist(),
                    "actual_origin_q": start_q.tolist(),
                    "reason": "measured cargo padding requires actual-origin certification",
                    "status": "origin_proposal_only"}
            diagnostics["reference_start_q"] = start_q.tolist()
        # Even a different physical geometric origin must use the OLD public
        # memory when verifying the first executable target's derivatives.
        diagnostics["_last_public_target_q"] = public.posture_q.tolist()
        samples: list[MotionSample] = []
        chunk_q = [current_q]
        chunk_keys: list[KeyPose] = []
        # Each interpolation knot carries the collision policy of its incoming
        # edge. Never union exclusions across different targets in a path.
        edge_exclusions: list[tuple[str | int, ...]] = []
        edge_lines: list[bool] = []
        edge_contacts: list[bool] = []
        edge_global_lines: list[tuple[np.ndarray, np.ndarray] | None] = []
        edge_rotations: list[np.ndarray | None] = []

        def solve(p: np.ndarray, r: np.ndarray, key: KeyPose, seed: np.ndarray) -> np.ndarray:
            key_caps = ik.collision_pair_caps(key.exclude_geoms, contact=key.contact) if initial_floors else {}
            key_floors = {pair: floor for pair, floor in initial_floors.items()
                          if key_caps.get(pair, 0.) > 0.}
            def attempt(position: np.ndarray, rotation: np.ndarray, initial: np.ndarray, *, collision: bool = True) -> np.ndarray:
                diagnostics["ik_calls"] += 1
                try:
                    result = self._scene_public_proposal(ik, position, rotation, initial,
                        diagnostics, exclude_geoms=key.exclude_geoms, contact=key.contact,
                        scene_barrier=collision, minimum_distances=key_floors or None)
                    if collision and not ik.clearance(result, key.exclude_geoms, contact=key.contact,
                            **({"minimum_distances": key_floors} if key_floors else {}))[0]:
                        raise IKError("public-profile endpoint violates scene clearance")
                    return result
                except IKError:
                    diagnostics["ik_failures"] += 1
                    raise
            try:
                return attempt(p, r, seed)
            except IKError as original_error:
                # A differential collision barrier can trap numerical IK on
                # the near side of an obstacle even when its endpoint is safe.
                # Propose from the SAME current seed without that numerical
                # barrier, then require exact endpoint clearance and the full
                # independently checked joint spline before any execution.
                diagnostics["ik_endpoint_proposal_attempts"] = diagnostics.get("ik_endpoint_proposal_attempts", 0) + 1
                try:
                    proposal = attempt(p, r, seed, collision=False)
                    # Barrier-free recovery only supplies a numerical seed.
                    # Acceptance must still pass the scene-aware inverse.
                    proposal = attempt(p, r, proposal)
                    if ik.clearance(proposal, key.exclude_geoms, contact=key.contact,
                                    **({"minimum_distances": key_floors} if key_floors else {}))[0]:
                        diagnostics["ik_endpoint_proposal_recoveries"] = diagnostics.get("ik_endpoint_proposal_recoveries", 0) + 1
                        return proposal
                    diagnostics["ik_endpoint_proposal_clearance_failures"] = diagnostics.get("ik_endpoint_proposal_clearance_failures", 0) + 1
                except IKError:
                    pass
                diagnostics["ik_ready_seed_attempts"] = diagnostics.get("ik_ready_seed_attempts", 0) + 1
                try:
                    result = attempt(p, r, NATURAL_READY.copy())
                    diagnostics["ik_ready_seed_recoveries"] = diagnostics.get("ik_ready_seed_recoveries", 0) + 1
                    return result
                except IKError:
                    pass
                # Numerical continuation only supplies another warm IK seed;
                # it is never executed as Cartesian servo waypoints. The
                # resulting joint spline is independently collision checked.
                from scipy.spatial.transform import Rotation, Slerp
                start_position, start_rotation = ik.forward(seed)
                rotations = Slerp([0., 1.], Rotation.from_matrix(np.array([start_rotation, r])))
                for lift in (0., .03):
                    continued = seed.copy()
                    diagnostics["ik_continuation_attempts"] = diagnostics.get("ik_continuation_attempts", 0) + 1
                    try:
                        for alpha in (.25, .5, .75, 1.):
                            intermediate = start_position + alpha * (p - start_position)
                            intermediate[2] += lift * math.sin(math.pi * alpha)
                            continued = attempt(intermediate, rotations(alpha).as_matrix(), continued)
                        diagnostics["ik_continuation_recoveries"] = diagnostics.get("ik_continuation_recoveries", 0) + 1
                        return continued
                    except IKError:
                        continue
                raise original_error

        resolved_keys = []
        for index, key in enumerate(key_poses):
            if not isinstance(key, KeyPose):
                raise TypeError("plan expects KeyPose values")
            if chunk_keys and float(chunk_keys[-1].aux) != float(key.aux):
                raise ValueError("tool actuation changes require a stop between trajectory chunks")
            rotation = current_rotation if key.rotation is None else np.asarray(key.rotation, dtype=float)
            resolved_keys.append(replace(key, rotation=rotation.copy()))
            try:
                if key.approach == "line":
                    distance = float(np.linalg.norm(key.position - current_position))
                    line_length = min(.04, distance)
                    preview_length = min(.06, distance)
                    direction = np.zeros(3) if distance < 1e-9 else (key.position - current_position) / distance
                    entry = key.position - direction * preview_length
                    checked_entry = key.position - direction * line_length
                    buffer_length = preview_length - line_length
                    # Orientation change overlaps the transit and is complete
                    # before the contact-sensitive last centimetres.
                    entry_q = solve(entry, rotation, key, current_q)
                    chunk_q.append(entry_q)
                    edge_exclusions.append(key.exclude_geoms)
                    edge_lines.append(False)
                    edge_contacts.append(key.contact)
                    edge_global_lines.append(None)
                    edge_rotations.append(None)
                    current_q = entry_q
                    distances = self._line_distances(preview_length, buffer_length)
                    previous_distance = 0.
                    for along in distances[1:]:
                        point = entry + along * direction
                        current_q = solve(point, rotation, key, current_q)
                        chunk_q.append(current_q)
                        edge_exclusions.append(key.exclude_geoms)
                        checked = previous_distance >= buffer_length - 1e-10
                        edge_lines.append(checked)
                        edge_contacts.append(key.contact)
                        edge_global_lines.append((checked_entry.copy(), key.position.copy()) if checked else None)
                        edge_rotations.append(rotation.copy() if checked else None)
                        previous_distance = float(along)
                else:
                    current_q = solve(key.position, rotation, key, current_q)
                    chunk_q.append(current_q)
                    edge_exclusions.append(key.exclude_geoms)
                    edge_lines.append(False)
                    edge_contacts.append(key.contact)
                    edge_global_lines.append(None)
                    edge_rotations.append(None)
            except IKError as error:
                raise MotionPlanningError(f"key pose {index} failed: {error}") from error
            current_position, current_rotation = key.position, rotation
            chunk_keys.append(key)
            if key.stop or index == len(key_poses) - 1:
                chunk_samples = self._trajectory(ik, chunk_q, edge_exclusions, edge_lines, diagnostics,
                    aux=float(key.aux), contacts=edge_contacts, global_lines=edge_global_lines,
                    global_rotations=edge_rotations, task_poses=chunk_keys)
                offset = samples[-1].time if samples else 0.
                chunk_offset = index-len(chunk_keys)+1
                samples.extend(replace(s, time=s.time+offset,
                    restart_key_index=chunk_offset+(s.restart_key_index or 0)) for s in chunk_samples)
                if chunk_samples:
                    diagnostics.setdefault("stop_sample_indices", []).append(len(samples) - 1)
                from scipy.spatial.transform import Rotation
                endpoint_p, endpoint_r = ik.forward(chunk_samples[-1].q)
                if (np.linalg.norm(endpoint_p-key.position) > .00015 or
                    Rotation.from_matrix(rotation@endpoint_r.T).magnitude() > .003):
                    raise MotionPlanningError("projected endpoint departs from its original task pose")
                current_q = np.asarray(diagnostics["_last_public_target_q"]).copy()
                current_position, current_rotation = ik.forward(current_q)
                chunk_q, chunk_keys, edge_exclusions, edge_lines, edge_contacts, edge_global_lines, edge_rotations = [current_q], [], [], [], [], [], []
        diagnostics["planning_seconds"] = time.perf_counter() - started
        diagnostics["steps"] = len(samples)
        diagnostics["duration_seconds"] = len(samples) * self.dt
        diagnostics["planned_tool_speed_p90"] = float(np.percentile(
            np.linalg.norm(np.diff(np.array([ik.forward(start_q)[0]] + [s.position for s in samples]), axis=0), axis=1) / self.dt, 90)) if samples else 0.
        return MotionPlan(samples, diagnostics, start_q, tuple(ik.payloads), id(ik.model), self._scene_state(ik), tuple(resolved_keys))

    @staticmethod
    def _cargo_canonical_origin(ik: IKSolver, actual_q: np.ndarray, public_q: np.ndarray,
                                key: KeyPose, gaps: dict, diagnostics: dict[str, Any]) -> np.ndarray:
        """Propose a microscopic outward origin; its first interval is replaced.

        This never moves the environment or changes its public reference. A
        complete physical-origin bridge is certified after time parametrizing
        the continuation, before any public action can be executed.
        """
        from .escape import translated_gap_gradients, escape_candidates
        position, rotation = ik.forward(actual_q)
        pairs = sorted(gaps)
        gradients = translated_gap_gradients(ik, actual_q, pairs)
        required = np.array([gaps[pair][1]-gaps[pair][0] for pair in pairs])
        directions = escape_candidates(gradients, required, .035)
        floors = {pair: gaps[pair][0] for pair in pairs}
        for direction in directions:
            delta = direction/np.linalg.norm(direction)*.0001
            diagnostics["ik_calls"] += 1
            try:
                origin = MotionSolver._scene_public_proposal(ik, position+delta, rotation,
                    public_q, diagnostics, exclude_geoms=key.exclude_geoms, contact=key.contact,
                    minimum_distances=floors)
            except IKError:
                diagnostics["ik_failures"] += 1
                continue
            diagnostics["cargo_reference_bridge"] = {"translation_m": delta.tolist(),
                "canonical_origin_q": origin.tolist(), "actual_origin_q": actual_q.tolist(),
                "status": "origin_proposal_only"}
            return origin
        raise MotionPlanningError("no bounded canonical cargo-origin proposal preserves actual clearance")

    @staticmethod
    def _scene_public_proposal(ik: IKSolver, position: np.ndarray, rotation: np.ndarray,
                               seed: np.ndarray, diagnostics: dict[str, Any], *,
                               exclude_geoms: tuple[str | int, ...] = (), contact: bool = False,
                               scene_barrier: bool = True,
                               minimum_distances: dict[tuple[int, int], float] | None = None) -> np.ndarray:
        """Find a scene-aware pose, then select its public natural posture.

        The scene QP is an endpoint proposal only. Projecting its redundant
        posture can change clearance, so exact full-scene acceptance and the
        independently checked C2 path remain mandatory after projection.
        """
        if minimum_distances:
            # Only measured, physically supported cargo may start in positive
            # scene padding. Ordinary arm/self margins remain nominal. The
            # native inverse validates each floor against the actual start;
            # the full path must escape monotonically within its existing bound.
            for pair in minimum_distances:
                if (not any(g in ik.payload_geoms for g in pair)
                        or any(g in ik.self_geoms for g in pair)):
                    raise ValueError("canonical endpoint floors require cargo/scene pairs")
        floors = {"minimum_distances": minimum_distances} if minimum_distances else {}
        if scene_barrier:
            diagnostics["scene_barrier_ik_calls"] = diagnostics.get("scene_barrier_ik_calls", 0) + 1
            seed = ik.solve(position, rotation, seed=seed, exclude_geoms=exclude_geoms,
                contact=contact, collision=True, position_tolerance=.00015,
                rotation_tolerance=.003, **floors).q
            diagnostics["scene_barrier_ik_successes"] = diagnostics.get("scene_barrier_ik_successes", 0) + 1
        result = ik.solve(position, rotation, seed=seed, collision=False,
            self_collision=True, converged_posture=True).q
        endpoint_clearance=ik.clearance(result, exclude_geoms, contact=contact, **floors)
        if not endpoint_clearance[0]:
            pair=endpoint_clearance[2]
            diagnostics['public_endpoint_failure']={'position':np.asarray(position).tolist(),
                'q':result.tolist(),'distance_m':float(endpoint_clearance[1]),
                'pair':None if pair is None else [ik.model.geom(g).name for g in pair]}
            raise IKError("public-profile endpoint violates scene clearance")
        return result

    def _trajectory(self, ik: IKSolver, knots: list[np.ndarray], exclusions: list[tuple[str | int, ...]],
                    lines: list[bool], diagnostics: dict[str, Any], *, aux: float,
                    contacts: list[bool] | None = None,
                    global_lines: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
                    global_rotations: list[np.ndarray | None] | None = None,
                    task_poses: Sequence[KeyPose] = ()) -> list[MotionSample]:
        # All retries start from coarse task/via keys, not projected knots.
        # One shared budget covers raw, projected and composite witnesses.
        state = (list(knots), list(exclusions), list(lines),
            list(contacts) if contacts is not None else [False]*len(exclusions),
            list(global_lines) if global_lines is not None else [None]*len(exclusions),
            list(global_rotations) if global_rotations is not None else [None]*len(exclusions))
        previous_budget = diagnostics.get("_visible_replan_limit_count")
        diagnostics["_visible_replan_limit_count"] = diagnostics.get("visible_clearance_vias", 0)+self.max_replans
        try:
            for _ in range(self.max_replans+1):
                try:
                    return self._trajectory_candidate(ik, state[0], state[1], state[2], diagnostics,
                        aux=aux, contacts=state[3], global_lines=state[4],
                        global_rotations=state[5], task_poses=task_poses)
                except _VisibleContinuationRetry as retry:
                    state = retry.raw_state
                    diagnostics["collision_failures"] += 1
                    diagnostics["composite_continuation_replans"] = diagnostics.get("composite_continuation_replans", 0)+1
                    diagnostics["last_collision"] = {"stage": "retained_composite",
                        "edge": retry.edge, "distance_m": float(retry.failure[1]),
                        "pair": [ik.model.geom(int(g)).name for g in retry.failure[2]]}
                    self._insert_visible_clearance_via(ik, state[0], state[1], state[2],
                        state[3], state[4], state[5], retry.edge, retry.floors, diagnostics)
                    # Recreate every original trailing duplicate requirement so
                    # the next candidate checks terminal targets AND held IK.
                    for policy, intended in retry.terminal_requirements:
                        state[0].append(state[0][-1].copy())
                        state[1].append(policy); state[2].append(False)
                        state[3].append(intended); state[4].append(None); state[5].append(None)
            raise MotionPlanningError("composite clearance exhausted its visible replan budget")
        finally:
            if previous_budget is None:
                diagnostics.pop("_visible_replan_limit_count", None)
            else:
                diagnostics["_visible_replan_limit_count"] = previous_budget

    def _trajectory_candidate(self, ik: IKSolver, knots: list[np.ndarray], exclusions: list[tuple[str | int, ...]],
                    lines: list[bool], diagnostics: dict[str, Any], *, aux: float,
                    contacts: list[bool] | None = None,
                    global_lines: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
                    global_rotations: list[np.ndarray | None] | None = None,
                    task_poses: Sequence[KeyPose] = ()) -> list[MotionSample]:
        import toppra as ta
        import toppra.algorithm as algo
        import toppra.constraint as constraint

        prior_limits = {key: float(diagnostics.get(key, 0.)) for key in (
            "planned_approach_speed_max_m_s", "joint_velocity_limit_ratio", "joint_acceleration_limit_ratio")}
        # Duplicate knots make a spline ill conditioned; carry collision policy
        # forward and retain the stricter policy when a repeated pose is removed.
        keep = [0]
        policies = []
        locked = []
        contact_policies = []
        line_policies = []
        rotation_policies = []
        contacts = [False] * len(exclusions) if contacts is None else contacts
        global_lines = [None] * len(exclusions) if global_lines is None else global_lines
        global_rotations = [None] * len(exclusions) if global_rotations is None else global_rotations
        pending_policies = []
        pending_contacts = []
        for i in range(1, len(knots)):
            pending_policies.append(set(exclusions[i - 1]))
            pending_contacts.append(contacts[i - 1])
            if np.linalg.norm(knots[i] - knots[keep[-1]]) > 1e-6:
                keep.append(i)
                # A repeated entry pose can be legal only under its initial
                # short escape allowance. Carry its stricter collision policy
                # into the following motion instead of erasing that promise.
                permitted = set.intersection(*pending_policies)
                policies.append(tuple(value for value in exclusions[i - 1] if value in permitted))
                locked.append(lines[i - 1])
                contact_policies.append(all(pending_contacts))
                if len(pending_policies) > 1:
                    diagnostics["duplicate_policy_merges"] = diagnostics.get("duplicate_policy_merges", 0) + len(pending_policies)-1
                pending_policies.clear()
                pending_contacts.clear()
                line_policies.append(global_lines[i - 1])
                rotation_policies.append(global_rotations[i - 1])
        if len(keep) == 1:
            if (getattr(ik, "payload_geoms", ()) and not diagnostics.get("stop_sample_indices")
                    and diagnostics.get("ik_initial_clearance_floors")):
                raise MotionPlanningError("stationary motion cannot certify actual cargo clearance escape")
            # A stationary command cannot use the short escape allowance:
            # there is no path on which nominal clearance can be recovered.
            for policy, intended in zip(exclusions or [()], contacts or [False]):
                diagnostics["collision_checks"] = diagnostics.get("collision_checks", 0) + 1
                valid, distance, pair = ik.clearance(knots[0], policy, contact=intended)
                if not valid:
                    diagnostics["stationary_clearance_failure"] = {"distance_m": distance, "pair": pair}
                    raise MotionPlanningError("stationary motion does not satisfy nominal clearance")
            position, rotation = ik.forward(knots[0])
            public = self._public_inverse(ik, position, rotation, knots[0], diagnostics)
            for policy, intended in zip(exclusions or [()], contacts or [False]):
                diagnostics["collision_checks"] += 1
                if not ik.clearance(public.q, policy, contact=intended)[0]:
                    raise MotionPlanningError("stationary public inverse violates its collision policy")
            following = self._public_inverse(ik, position, rotation, public.q, diagnostics)
            for policy, intended in zip(exclusions or [()], contacts or [False]):
                if not ik.clearance(following.q, policy, contact=intended)[0]:
                    raise MotionPlanningError("stationary following hold violates its collision policy")
            from scipy.spatial.transform import Rotation
            for inverse_q in (public.q, following.q):
                actual_p, actual_r = ik.forward(inverse_q)
                for key in task_poses:
                    if np.linalg.norm(actual_p-key.position) > .00015 or (key.rotation is not None and
                            Rotation.from_matrix(np.asarray(key.rotation)@actual_r.T).magnitude() > .003):
                        raise MotionPlanningError("stationary public inverse departs from its original task pose")
            error = float(np.max(np.abs(public.q-knots[0])))
            velocity = (public.q-knots[0])/self.dt
            acceleration = (velocity-np.asarray(diagnostics.get("_last_public_target_velocity", np.zeros(7))))/self.dt
            vr = float(np.max(np.abs(velocity)/(PANDA_VELOCITY*self.velocity_scale)))
            following_velocity = (following.q-public.q)/self.dt
            ar = max(float(np.max(np.abs(acceleration)/(PANDA_ACCELERATION*self.acceleration_scale))),
                     float(np.max(np.abs(following_velocity-velocity)/(self.dt*PANDA_ACCELERATION*self.acceleration_scale))))
            vr = max(vr, float(np.max(np.abs(following_velocity)/(PANDA_VELOCITY*self.velocity_scale))))
            if error > .0001 or max(vr, ar) > 1.+1e-6:
                raise MotionPlanningError("stationary command fails public inverse or target joint limits")
            diagnostics["_last_public_target_velocity"] = velocity.tolist()
            diagnostics["_last_public_target_q"] = public.q.tolist()
            diagnostics["public_reference_q_error_rad"] = max(diagnostics.get("public_reference_q_error_rad", 0.), error)
            diagnostics["public_target_joint_velocity_limit_ratio"] = max(diagnostics.get("public_target_joint_velocity_limit_ratio", 0.), vr)
            diagnostics["public_target_joint_acceleration_limit_ratio"] = max(diagnostics.get("public_target_joint_acceleration_limit_ratio", 0.), ar)
            return [MotionSample(knots[0].copy(), position, rotation, self.dt, aux, 0 if task_poses else None)]
        # Trailing repeated keys are still endpoint collision requirements.
        for policy, intended in zip(pending_policies, pending_contacts):
            valid, distance, pair = ik.clearance(knots[-1], tuple(policy), contact=intended)
            diagnostics["collision_checks"] = diagnostics.get("collision_checks", 0) + 1
            if not valid:
                raise MotionPlanningError("repeated endpoint does not satisfy nominal clearance")
        qs = [knots[i].copy() for i in keep]
        initial_gaps = self._initial_path_gaps(ik, qs[0], policies[0], contact_policies[0], diagnostics)
        initial_floors = {pair: gap for pair, (gap, cap) in initial_gaps.items()}
        if initial_gaps:
            diagnostics.setdefault("initial_buffer_escape_pairs", []).extend(
                {"pair": list(pair), "initial_gap_m": gap, "nominal_gap_m": cap}
                for pair, (gap, cap) in initial_gaps.items())
        for attempt in range(self.max_replans + 1):
            increments = np.maximum(np.linalg.norm(np.diff(qs, axis=0), axis=1), 1e-4)
            ss = np.r_[0., np.cumsum(increments)]
            ss /= ss[-1]
            path = ta.SplineInterpolator(ss, np.array(qs), bc_type="clamped")
            padded_ranges = np.asarray(ik.ranges) + np.array([.005, -.005])
            raw_violation = self._joint_limit_violation(path, padded_ranges)
            if raw_violation is not None:
                diagnostics["preprojection_configuration_limit_violation"] = raw_violation
                path = self._bounded_joint_path(ss, np.array(qs))
                diagnostics["bounded_preprojection_splines"] = diagnostics.get("bounded_preprojection_splines", 0)+1
            raw_failure = self._raw_path_failure(ik, path, ss, policies, contact_policies,
                                                 initial_floors, diagnostics)
            if raw_failure is not None:
                diagnostics["collision_failures"] += 1
                diagnostics["last_collision"] = {"stage": "raw_before_public_projection",
                    "edge": raw_failure[0], "distance_m": raw_failure[1],
                    "pair": [ik.model.geom(int(g)).name for g in raw_failure[2]]}
                if attempt == self.max_replans:
                    raise MotionPlanningError(f"raw collision after {attempt} visible replans: {raw_failure}")
                self._insert_visible_clearance_via(ik, qs, policies, locked, contact_policies,
                    line_policies, rotation_policies, raw_failure[0], initial_floors, diagnostics)
                continue
            coarse_ss = ss.copy()
            coarse_state = ([q.copy() for q in qs], list(policies), list(locked),
                list(contact_policies), list(line_policies), list(rotation_policies))
            qs, ss, path, policies, locked, contact_policies, line_policies, rotation_policies = self._project_public_path(
                ik, qs, ss, path, policies, locked, contact_policies, line_policies, rotation_policies, diagnostics)
            for policy, intended in zip(pending_policies, pending_contacts):
                diagnostics["collision_checks"] += 1
                if not ik.clearance(qs[-1], tuple(policy), contact=intended)[0]:
                    raise MotionPlanningError("projected repeated endpoint violates its collision policy")
            violation = self._joint_limit_violation(path, ik.ranges)
            if violation is not None:
                diagnostics["joint_limit_failures"] = diagnostics.get("joint_limit_failures", 0) + 1
                path = self._bounded_joint_path(ss, np.array(qs))
                diagnostics["bounded_spline_fallbacks"] = diagnostics.get("bounded_spline_fallbacks", 0) + 1
                violation = self._joint_limit_violation(path, ik.ranges)
                if violation is not None:
                    raise MotionPlanningError(f"bounded joint spline exceeds a hard joint limit: {violation}")
            from scipy.spatial.transform import Rotation
            self._verify_task_pose_vertices(ik, qs, ss, path, task_poses, diagnostics)
            # Dense IK knots alone do not prove the spline stays straight
            # between them. Check its FK against every final-approach chord.
            line_error = 0.
            perpendicular_error = 0.
            global_bound_error = 0.
            backtracking = 0.
            orientation_error = 0.
            for edge, is_line in enumerate(locked):
                if not is_line:
                    continue
                if line_policies[edge] is None:
                    a, _ = ik.forward(qs[edge])
                    b, _ = ik.forward(qs[edge + 1])
                else:
                    a, b = line_policies[edge]
                chord = b - a
                length2 = float(chord @ chord)
                length = math.sqrt(length2)
                previous_alpha = None
                for s in np.linspace(ss[edge], ss[edge + 1], 9):
                    point, point_rotation = ik.forward(path(s))
                    if rotation_policies[edge] is not None:
                        from scipy.spatial.transform import Rotation
                        orientation_error = max(orientation_error, float(Rotation.from_matrix(
                            rotation_policies[edge] @ point_rotation.T).magnitude()))
                    alpha = 0. if length2 < 1e-16 else float((point - a) @ chord / length2)
                    perpendicular_error = max(perpendicular_error, float(np.linalg.norm(point - (a + alpha * chord))))
                    global_bound_error = max(global_bound_error, max(0., -alpha, alpha - 1.) * length)
                    line_error = max(line_error, float(np.linalg.norm(point - (a + np.clip(alpha, 0., 1.) * chord))))
                    if previous_alpha is not None:
                        backtracking = max(backtracking, max(0., previous_alpha - alpha) * length)
                    previous_alpha = alpha
            diagnostics["approach_spline_deviation_m"] = max(float(diagnostics.get("approach_spline_deviation_m", 0.)), line_error)
            diagnostics["approach_spline_perpendicular_deviation_m"] = max(float(diagnostics.get("approach_spline_perpendicular_deviation_m", 0.)), perpendicular_error)
            diagnostics["approach_spline_global_bound_error_m"] = max(float(diagnostics.get("approach_spline_global_bound_error_m", 0.)), global_bound_error)
            diagnostics["approach_spline_backtracking_m"] = max(float(diagnostics.get("approach_spline_backtracking_m", 0.)), backtracking)
            diagnostics["approach_spline_orientation_deviation_rad"] = max(float(diagnostics.get("approach_spline_orientation_deviation_rad", 0.)), orientation_error)
            if line_error > .001:
                raise MotionPlanningError(f"final-approach spline deviates {line_error:.6f} m from its IK line")
            if orientation_error > .01:
                raise MotionPlanningError(f"final-approach spline orientation deviates {orientation_error:.6f} rad")
            # Joint spacing <= 0.025 rad, tool spacing <= 4 mm, evaluated
            # recursively below: inspection is independent of TOPP-RA's grid.
            origin = (np.asarray(diagnostics["actual_start_q"]) if getattr(ik, "payload_geoms", ())
                      and not diagnostics.get("stop_sample_indices") and initial_gaps else None)
            if diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"):
                # The virtual prefix is replaced after timing. Only the complete
                # actual-origin composite may certify clearance or escape.
                diagnostics["clearance_deferred_until_reference_bridge"] = True
                failure = None
            else:
                failure = self._check_path(ik, path, ss, policies, diagnostics, contact_policies, initial_gaps,
                                           initial_origin_q=origin)
            if failure is None:
                break
            diagnostics["collision_failures"] += 1
            diagnostics["last_collision"] = {"edge": int(failure[0]), "distance_m": float(failure[1]),
                "pair": [ik.model.geom(int(g)).name for g in failure[2]] if failure[2] is not None else None,
                "path_parameter": diagnostics.get("failed_path_parameter")}
            if attempt == self.max_replans:
                raise MotionPlanningError(f"collision after {attempt} clearance replans: {failure}")
            failed_parameter = float(diagnostics["failed_path_parameter"])
            edge = self._coarse_edge_for_interval(coarse_ss, ss[failure[0]], ss[failure[0]+1])
            qs, policies, locked, contact_policies, line_policies, rotation_policies = coarse_state
            self._insert_visible_clearance_via(ik, qs, policies, locked, contact_policies,
                line_policies, rotation_policies, edge, initial_floors, diagnostics)
        velocity = constraint.JointVelocityConstraint(PANDA_VELOCITY * self.velocity_scale)
        acceleration = constraint.JointAccelerationConstraint(PANDA_ACCELERATION * self.acceleration_scale)
        # Dense contact knots make the geometric parameter highly nonuniform.
        # Give EVERY cubic interval its own timing grid, including the final
        # clamped interval. A global uniform grid can leave that interval with
        # just its endpoints and produce a spurious many-second zero-speed tail.
        grid = self._timing_grid(ss)
        trajectory,approach_constraint=self._time_path(ik,path,ss,locked,grid,velocity,acceleration,diagnostics)
        if trajectory is None:
            approach_bounds=approach_constraint.compute_constraint_params(path,grid)[-1]
            diagnostics['toppra_failure']={
                'path_breaks':np.asarray(path.cspl.x).tolist(),'path_coefficients':np.asarray(path.cspl.c).tolist(),
                'grid':np.asarray(grid).tolist(),
                'approach_squared_speed_bounds':[[float(v) if np.isfinite(v) else None for v in row] for row in approach_bounds],
                'velocity_scale':self.velocity_scale,'acceleration_scale':self.acceleration_scale,
                'minimum_grid_spacing':float(np.min(np.diff(grid)))}
            raise MotionPlanningError("TOPP-RA could not time-parameterise the path")
        diagnostics["toppra_raw_duration_seconds"] = float(trajectory.duration)
        # Slow down only: TOPP-RA bounds are never relaxed to reach a requested
        # Cartesian speed. The p90 calibration includes the whole motion.
        times = np.linspace(0., trajectory.duration, max(100, int(trajectory.duration / .005)))
        positions = np.array([ik.forward(q)[0] for q in trajectory(times)])
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(times)
        # TOPP-RA constrains its discretisation grid. Check the resulting
        # trajectory densely as well, slowing down if interpolation overshoots
        # a bound. A time stretch reduces velocity by scale and acceleration
        # by scale squared, so no bound is relaxed.
        vmax_ratio = float(np.max(np.abs(trajectory(times, 1)) / (PANDA_VELOCITY * self.velocity_scale)))
        amax_ratio = float(np.max(np.abs(trajectory(times, 2)) / (PANDA_ACCELERATION * self.acceleration_scale)))
        parameters = trajectory._eval_params(times)[0]
        line_mask = self._line_mask(parameters, ss, locked)
        approach_samples = [(float(np.linalg.norm(ik.tool_velocity(q, dq))), self._checked_approach_speed(position))
            for q, dq, position, active in zip(trajectory(times), trajectory(times, 1), positions, line_mask) if active]
        approach_velocities = [speed for speed, _limit in approach_samples]
        maximum_approach_speed = max(approach_velocities, default=0.)
        approach_ratio = max((speed / limit for speed, limit in approach_samples), default=0.)
        transit_ratio = (0. if self.transit_speed_ceiling is None else
            max(float(np.linalg.norm(ik.tool_velocity(q, dq))) for q, dq in
                zip(trajectory(times), trajectory(times, 1))) / self.transit_speed_ceiling)
        scale = max(1., float(np.percentile(speeds, 90)) / self.transit_speed,
                    float(np.max(speeds)) / .50, vmax_ratio, math.sqrt(amax_ratio),
                    approach_ratio, transit_ratio)
        steps = max(1, int(math.ceil(trajectory.duration * scale * self.time_stretch / self.dt)))
        if diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"):
            from .bootstrap import retime_first_bridge
            steps = retime_first_bridge(self, trajectory, steps, diagnostics, ik=ik)
        diagnostics["requested_global_time_stretch"] = self.time_stretch
        # Stretch to an integer number of public control steps, preserving the
        # exact terminal pose instead of a shortened last step.
        sample_times = np.arange(1, steps + 1) * trajectory.duration / steps
        actual_scale = steps * self.dt / trajectory.duration
        diagnostics["trajectory_time_stretch"] = float(actual_scale)
        diagnostics["planned_approach_speed_limit_m_s"] = self.approach_speed
        diagnostics["planned_approach_speed_max_m_s"] = max(float(diagnostics.get("planned_approach_speed_max_m_s", 0.)), maximum_approach_speed / actual_scale)
        diagnostics["planned_approach_profile_ratio"] = max(float(diagnostics.get("planned_approach_profile_ratio", 0.)), approach_ratio / actual_scale)
        diagnostics["joint_velocity_limit_ratio"] = max(float(diagnostics.get("joint_velocity_limit_ratio", 0.)), vmax_ratio / actual_scale)
        diagnostics["joint_acceleration_limit_ratio"] = max(float(diagnostics.get("joint_acceleration_limit_ratio", 0.)), amax_ratio / actual_scale ** 2)
        # Verify the actual public inverse at the final20Hz sample sequence.
        # Keep the geometric spline q as the reference; never relabel it with
        # the public inverse result. Retiming only adds time, not limit slack.
        public_seed = np.asarray(diagnostics.get("_last_public_target_q", qs[0])).copy()
        for retiming in range(5):
            sampled_q = trajectory(sample_times)
            transition = bool(diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"))
            if transition:
                from .bootstrap import build_first_bridge
                bridge_data = build_first_bridge(self, trajectory, sample_times[1],
                    steps*self.dt/trajectory.duration, diagnostics)
                sampled_q[:2] = bridge_data[0](np.array([.5,1.]))
            public_q = []
            seed = public_seed.copy()
            projection_error = 0.
            sample_parameters = trajectory._eval_params(sample_times)[0]
            escaped_pairs = set()
            public_gaps = dict(initial_floors)
            for sample_index, q in enumerate(sampled_q):
                point, rotation = ik.forward(q)
                inverse = self._public_inverse(ik, point, rotation, seed, diagnostics)
                seed = inverse.q
                edge = min(len(policies)-1, max(0, int(np.searchsorted(ss, sample_parameters[sample_index], side="right")-1)))
                floors = {pair: gap for pair, gap in public_gaps.items() if pair not in escaped_pairs}
                sample_policy, sample_contact = policies[edge], contact_policies[edge]
                if transition and sample_index<2:
                    join_s = float(sample_parameters[1])
                    join_edge = min(len(policies)-1,max(0,int(np.searchsorted(ss,join_s,side="right")-1)))
                    permitted = set(policies[0])
                    for prior_policy in policies[1:join_edge+1]:permitted.intersection_update(prior_policy)
                    sample_policy = tuple(g for g in policies[0] if g in permitted)
                    sample_contact = all(contact_policies[:join_edge+1])
                sample_clearance = ik.clearance(seed, sample_policy, contact=sample_contact,
                                                minimum_distances=floors)
                if not sample_clearance[0]:
                    if diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"):
                        diagnostics["sampled_continuation_clearance_replans"] = diagnostics.get("sampled_continuation_clearance_replans", 0)+1
                        source_edge = self._coarse_edge_for_interval(coarse_ss, ss[edge], ss[edge+1])
                        terminal = [(tuple(exclusions[i]), bool(contacts[i]))
                                    for i in range(keep[-1], len(exclusions))]
                        raise _VisibleContinuationRetry(coarse_state, source_edge,
                            (edge, sample_clearance[1], sample_clearance[2]), initial_floors, terminal)
                    raise MotionPlanningError("sampled public inverse violates its scoped collision policy")
                active_caps = ik.collision_pair_caps(sample_policy, contact=sample_contact)
                for pair, (initial_gap, nominal) in initial_gaps.items():
                    gap = ik.geom_distance(seed, pair)
                    if pair not in escaped_pairs:
                        if gap < public_gaps[pair]-1e-6:
                            raise MotionPlanningError("sampled public inverse reverses initial clearance escape")
                        if gap >= nominal-1e-5:
                            escaped_pairs.add(pair)
                    elif pair in active_caps and gap < active_caps[pair]-1e-5:
                        raise MotionPlanningError("sampled public inverse reenters recovered clearance")
                    public_gaps[pair] = max(public_gaps[pair], gap)
                if locked[edge] and line_policies[edge] is not None:
                    from scipy.spatial.transform import Rotation
                    a, b = line_policies[edge]
                    chord = b-a
                    alpha = 0. if float(chord@chord) < 1e-16 else float((point-a)@chord/(chord@chord))
                    actual_point, actual_rotation = ik.forward(seed)
                    if np.linalg.norm(actual_point-(a+np.clip(alpha,0.,1.)*chord)) > .001:
                        raise MotionPlanningError("sampled public inverse departs from the locked approach line")
                    if rotation_policies[edge] is not None and Rotation.from_matrix(rotation_policies[edge]@actual_rotation.T).magnitude() > .01:
                        raise MotionPlanningError("sampled public inverse rotates away from the locked approach")
                public_q.append(seed.copy())
                error = float(np.max(np.abs(seed-q)))
                projection_error = max(projection_error,error)
                budget = .001 if transition and sample_index<2 else .0001
                metric = ("initial_transition_public_reference_q_error_rad" if transition and sample_index<2
                          else "post_transition_public_reference_q_error_rad")
                diagnostics[metric] = max(diagnostics.get(metric,0.),error)
                if error>budget:
                    raise MotionPlanningError(f"public inverse departs from its reference budget by {error:.6g} rad")
            diagnostics["public_reference_q_error_rad"] = max(diagnostics.get("public_reference_q_error_rad", 0.), projection_error)
            if len(escaped_pairs) != len(initial_gaps):
                raise MotionPlanningError("sampled public inverse never exits its initial clearance buffer")
            for policy, intended in zip(pending_policies, pending_contacts):
                if not ik.clearance(public_q[-1], tuple(policy), contact=intended)[0]:
                    raise MotionPlanningError("terminal public inverse violates a duplicate-key collision policy")
            velocities = np.diff(np.vstack((public_seed, public_q)), axis=0)/self.dt
            accelerations = np.diff(np.vstack((np.asarray(diagnostics.get("_last_public_target_velocity", np.zeros(7))), velocities)), axis=0)/self.dt
            vr = float(np.max(np.abs(velocities)/(PANDA_VELOCITY*self.velocity_scale)))
            ar = float(np.max(np.abs(accelerations)/(PANDA_ACCELERATION*self.acceleration_scale)))
            end_p, end_r = ik.forward(sampled_q[-1])
            held = self._public_inverse(ik, end_p, end_r, public_q[-1], diagnostics)
            if not ik.clearance(held.q, policies[-1], contact=contact_policies[-1])[0]:
                raise MotionPlanningError("terminal held inverse violates the retained collision policy")
            for policy, intended in zip(pending_policies, pending_contacts):
                if not ik.clearance(held.q, tuple(policy), contact=intended)[0]:
                    raise MotionPlanningError("terminal held inverse violates a duplicate-key collision policy")
            if task_poses:
                final_p, final_r = ik.forward(public_q[-1])
                final_key = task_poses[-1]
                if np.linalg.norm(final_p-final_key.position) > .00015 or (final_key.rotation is not None and
                        Rotation.from_matrix(np.asarray(final_key.rotation)@final_r.T).magnitude() > .003):
                    raise MotionPlanningError("terminal public inverse departs from its original task pose")
            hold_velocity = (held.q-public_q[-1])/self.dt
            vr = max(vr, float(np.max(np.abs(hold_velocity)/(PANDA_VELOCITY*self.velocity_scale))))
            hold_acceleration = (hold_velocity-velocities[-1])/self.dt
            ar = max(ar, float(np.max(np.abs(hold_acceleration)/(PANDA_ACCELERATION*self.acceleration_scale))))
            retime_vr, retime_ar = vr, ar
            if diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"):
                from .bootstrap import build_first_bridge
                bridge_data = build_first_bridge(self, trajectory, sample_times[1],
                                                  steps*self.dt/trajectory.duration, diagnostics)
                retime_vr, retime_ar = max(vr, bridge_data[-2]), max(ar, bridge_data[-1])
            if max(retime_vr, retime_ar) <= 1.+1e-6:
                diagnostics["public_target_joint_velocity_limit_ratio"] = max(diagnostics.get("public_target_joint_velocity_limit_ratio", 0.), vr)
                diagnostics["public_target_joint_acceleration_limit_ratio"] = max(diagnostics.get("public_target_joint_acceleration_limit_ratio", 0.), ar)
                break
            steps = max(steps+1, int(math.ceil(steps*max(retime_vr, math.sqrt(retime_ar)))))
            if diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"):
                from .bootstrap import retime_first_bridge
                steps = retime_first_bridge(self, trajectory, steps, diagnostics, ik=ik)
            sample_times = np.arange(1, steps+1)*trajectory.duration/steps
            diagnostics["public_reference_retimings"] = diagnostics.get("public_reference_retimings", 0)+1
        else:
            raise MotionPlanningError("public target joint limits did not converge under bounded retiming")
        actual_scale = steps*self.dt/trajectory.duration
        if diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices"):
            from .bootstrap import certify_first_physical_bridge
            try:
                certify_first_physical_bridge(self, ik, path, ss, policies, contact_policies, locked,
                    line_policies, rotation_policies, trajectory, sample_times[1], actual_scale,
                    diagnostics, qs, task_poses, public_prefix_q=np.asarray(public_q[:2]))
            except MotionPlanningError as error:
                if not hasattr(error, "continuation_path_parameter"):
                    raise
                edge = self._coarse_edge_for_interval(coarse_ss, *error.continuation_source_interval)
                terminal = [(tuple(exclusions[i]), bool(contacts[i]))
                            for i in range(keep[-1], len(exclusions))]
                raise _VisibleContinuationRetry(coarse_state, edge,
                    error.continuation_failure, initial_floors, terminal) from error
        diagnostics["_last_public_target_velocity"] = velocities[-1].tolist()
        diagnostics["_last_public_target_q"] = public_q[-1].tolist()
        diagnostics["trajectory_time_stretch"] = float(actual_scale)
        diagnostics["planned_approach_speed_max_m_s"] = max(prior_limits["planned_approach_speed_max_m_s"], maximum_approach_speed/actual_scale)
        diagnostics["joint_velocity_limit_ratio"] = max(prior_limits["joint_velocity_limit_ratio"], vmax_ratio/actual_scale)
        diagnostics["joint_acceleration_limit_ratio"] = max(prior_limits["joint_acceleration_limit_ratio"], amax_ratio/actual_scale**2)
        # Task progress follows certified geometric vertices, never nearest
        # pose guesses during a disturbed rollout. Keep the final event goal.
        task_parameters = []
        previous_vertex = 0
        from scipy.spatial.transform import Rotation
        for key in task_poses:
            for vertex in range(previous_vertex, len(qs)):
                point, orientation = ik.forward(qs[vertex])
                if (np.linalg.norm(point-key.position) <= .00015 and
                    (key.rotation is None or Rotation.from_matrix(np.asarray(key.rotation)@orientation.T).magnitude() <= .003)):
                    task_parameters.append(float(ss[vertex]))
                    previous_vertex = vertex
                    break
            else:
                raise MotionPlanningError("original task key has no certified progress vertex")
        result = []
        for i, q in enumerate(sampled_q):
            position, rotation = ik.forward(q)
            restart = (self._remaining_task_index(task_parameters,sample_parameters,i,float(ss[0]),transition)
                       if task_poses else None)
            result.append(MotionSample(q.copy(), position, rotation, (i + 1) * self.dt, aux, restart))
        return result

    @staticmethod
    def _remaining_task_index(task_parameters, sample_parameters, index, initial_parameter, transition=False):
        # The current action may be substituted: only earlier completed clean
        # samples establish progress. Retain a key crossed by the current tick.
        if transition and index<2:
            return 0
        previous = sample_parameters[index-1] if index else initial_parameter
        passed = int(np.searchsorted(task_parameters,previous,side="right" if index else "left"))
        return min(len(task_parameters)-1,passed)

    def _verify_task_pose_vertices(self, ik, qs, ss, path, task_poses, diagnostics):
        from scipy.spatial.transform import Rotation
        vertex_poses = [ik.forward(q) for q in qs]
        replaceable_end = self._possible_replaced_prefix_end(path, ss, diagnostics)
        for key in task_poses:
            matched, deferred = False, False
            for parameter, vertex_q, (position, rotation) in zip(ss, qs, vertex_poses):
                if np.linalg.norm(position-key.position) <= .00015 and (key.rotation is None or
                        Rotation.from_matrix(np.asarray(key.rotation)@rotation.T).magnitude() <= .003):
                    if parameter < replaceable_end-1e-12:
                        # Only final physical bridge certification can
                        # establish visitation of a possibly removed key.
                        deferred = True
                        continue
                    inverse = self._public_inverse(ik, position, rotation, vertex_q, diagnostics)
                    inverse_p, inverse_r = ik.forward(inverse.q)
                    if np.linalg.norm(inverse_p-key.position) <= .00015 and (key.rotation is None or
                            Rotation.from_matrix(np.asarray(key.rotation)@inverse_r.T).magnitude() <= .003):
                        matched = True
                        break
            if not matched and not deferred:
                raise MotionPlanningError("projected transit no longer passes its original task pose")
            if deferred and not matched:
                diagnostics["task_pose_visits_deferred_to_physical_bridge"] = diagnostics.get("task_pose_visits_deferred_to_physical_bridge", 0)+1

    @staticmethod
    def _coarse_edge_for_interval(coarse_ss, left, right):
        """Preserve incoming-edge policy when a witness is its right endpoint."""
        return min(len(coarse_ss)-2, max(0,
            int(np.searchsorted(coarse_ss, (float(left)+float(right))/2, side="right")-1)))

    def _possible_replaced_prefix_end(self, path, ss, diagnostics):
        """Exact first polynomial exit from a conservative100ms joint box.

        This only bounds advisory exemptions. Time parametrization determines
        the actual replaced interval, whose full composite is checked later.
        """
        if not (diagnostics.get("cargo_reference_bridge") and not diagnostics.get("stop_sample_indices")):
            return float(ss[0])
        origin = np.asarray(path(float(ss[0])))
        duration = self.dt*2
        actual = np.asarray(diagnostics.get("actual_start_q", origin))
        velocity = np.abs(np.asarray(diagnostics.get("physical_start_qvel", np.zeros(7))))
        offset = np.abs(actual-origin)
        bounds = offset+np.minimum(PANDA_VELOCITY*self.velocity_scale*duration,
            velocity*duration+.5*PANDA_ACCELERATION*self.acceleration_scale*duration**2)
        spline = getattr(path, "cspl", None)
        if spline is None:
            # An unknown interpolation type gets no advisory exemption.
            return float(ss[0])
        events = [float(ss[0]), float(ss[-1])]
        for interval, (left, right) in enumerate(zip(spline.x[:-1], spline.x[1:])):
            if right < ss[0] or left > ss[-1]:
                continue
            events.extend((max(float(left), float(ss[0])), min(float(right), float(ss[-1]))))
            for joint in range(7):
                for sign in (-1., 1.):
                    coefficients = np.asarray(spline.c[:, interval, joint]).copy()
                    coefficients[-1] -= origin[joint]+sign*bounds[joint]
                    coefficients = np.trim_zeros(coefficients, "f")
                    for root in np.roots(coefficients) if len(coefficients)>1 else ():
                        if abs(float(np.imag(root)))<1e-10 and 0. <= float(np.real(root)) <= right-left:
                            value = float(left+np.real(root))
                            if ss[0] <= value <= ss[-1]:
                                events.append(value)
        events = np.unique(events)
        for left, right in zip(events[:-1], events[1:]):
            if np.any(np.abs(np.asarray(path((left+right)/2))-origin)>bounds+1e-12):
                return float(left)
        return float(ss[-1])

    def _raw_path_failure(self, ik, path, ss, policies, contacts, floors, diagnostics):
        """Advisory collision screen before expensive public projection."""
        replaceable_end = self._possible_replaced_prefix_end(path, ss, diagnostics)
        for edge, (a, b) in enumerate(zip(ss[:-1], ss[1:])):
            count = max(17, int(math.ceil(np.linalg.norm(path(b)-path(a))/.01))+1)
            for parameter in np.linspace(a, b, count):
                q = np.asarray(path(float(parameter)))
                if parameter < replaceable_end-1e-12:
                    diagnostics["raw_possible_prefix_samples_skipped"] = diagnostics.get("raw_possible_prefix_samples_skipped", 0)+1
                    continue
                diagnostics["collision_checks"] += 1
                diagnostics["raw_collision_checks"] = diagnostics.get("raw_collision_checks", 0)+1
                valid, distance, pair = ik.clearance(q, policies[edge], contact=contacts[edge],
                                                    minimum_distances=floors or None)
                if not valid:
                    diagnostics["raw_failed_path_parameter"] = float(parameter)
                    diagnostics["raw_failed_configuration"] = q.tolist()
                    return edge, float(distance), pair
        return None

    def _raw_curve_deficit(self, ik, qs, policies, contacts, floors, diagnostics):
        """Rank proposals only; fine composite checking still certifies them."""
        import toppra
        increments = np.maximum(np.linalg.norm(np.diff(qs, axis=0), axis=1), 1e-4)
        ss = np.r_[0., np.cumsum(increments)]; ss /= ss[-1]
        path = toppra.SplineInterpolator(ss, np.asarray(qs), bc_type="clamped")
        if self._joint_limit_violation(path, np.asarray(ik.ranges)+np.array([.005, -.005])) is not None:
            path = self._bounded_joint_path(ss, np.asarray(qs))
        replaceable_end = self._possible_replaced_prefix_end(path, ss, diagnostics)
        maximum, total, invalid = 0., 0., 0
        for edge, (a, b) in enumerate(zip(ss[:-1], ss[1:])):
            caps = ik.collision_pair_caps(policies[edge], contact=contacts[edge])
            for value in np.linspace(a, b, 17):
                if value < replaceable_end-1e-12:
                    continue
                diagnostics["collision_checks"] += 1
                diagnostics["visible_via_pool_raw_checks"] = diagnostics.get("visible_via_pool_raw_checks", 0)+1
                valid, distance, pair = ik.clearance(path(float(value)), policies[edge],
                    contact=contacts[edge], minimum_distances=floors or None)
                if not valid:
                    nominal = caps[pair]
                    cap = min(nominal, floors.get(pair, nominal))
                    tolerance = (1e-9 if cap < 0. else POSITIVE_PADDING_TOLERANCE
                        if pair in floors else 1e-5)
                    deficit = max(0., cap-distance-tolerance)
                    maximum, total, invalid = max(maximum, deficit), total+deficit, invalid+1
        return maximum, invalid, total

    @staticmethod
    def _visible_via_positions(a, b):
        """A finite, task-independent visible tool-space proposal pool.

        Preserve raised proposals first. Hard reaches can fold more when
        raised again, so also try stronger inward and lateral routes at the
        existing endpoints' height. Full IK and curve checks admit each route.
        """
        a,b=np.asarray(a,float),np.asarray(b,float)
        midpoint=(a+b)/2
        candidates=[]
        for height in (.03,.05,.08):
            for scale in (1.,.75):
                via=midpoint.copy();via[:2]*=scale;via[2]=max(a[2],b[2])+height
                candidates.append(via)
        for height in (float(midpoint[2]),float(max(a[2],b[2]))):
            for scale in (.5,0.):
                via=midpoint.copy();via[:2]*=scale;via[2]=height
                candidates.append(via)
        chord=b[:2]-a[:2]
        tangent=np.array([-chord[1],chord[0]])
        length=float(np.linalg.norm(tangent))
        tangent=tangent/length if length>1e-9 else np.array([1.,0.])
        for lift in (0.,.03):
            for sign in (-1.,1.):
                via=midpoint.copy();via[:2]+=.05*sign*tangent;via[2]+=lift
                candidates.append(via)
        unique=[]
        for via in candidates:
            if not any(np.array_equal(via,previous) for previous in unique):
                unique.append(via)
        return unique

    def _insert_visible_clearance_via(self, ik, qs, policies, locked, contacts, lines,
                                      rotations, edge, initial_floors, diagnostics):
        if locked[edge]:
            raise MotionPlanningError(f"contact approach collision at edge {edge}")
        if diagnostics.get("visible_clearance_vias", 0) >= diagnostics.get("_visible_replan_limit_count", float("inf")):
            raise MotionPlanningError("shared visible clearance replan budget exhausted")
        a, _ = ik.forward(qs[edge])
        b, br = ik.forward(qs[edge+1])
        candidates, last_error = [], None
        for via in self._visible_via_positions(a,b):
            diagnostics["ik_calls"] += 1
            diagnostics["clearance_via_attempts"] = diagnostics.get("clearance_via_attempts", 0)+1
            try:
                caps = ik.collision_pair_caps(policies[edge], contact=contacts[edge])
                via_floors = {pair: floor for pair, floor in initial_floors.items()
                    if caps.get(pair, 0.) > 0. and any(g in ik.payload_geoms for g in pair)
                    and not any(g in ik.self_geoms for g in pair)}
                candidate = self._scene_public_proposal(ik, via, br, qs[edge], diagnostics,
                    exclude_geoms=policies[edge], contact=contacts[edge],
                    minimum_distances=via_floors or None)
                proposed = list(qs); proposed.insert(edge+1, candidate)
                proposed_policies = list(policies); proposed_policies.insert(edge, policies[edge])
                proposed_contacts = list(contacts); proposed_contacts.insert(edge, contacts[edge])
                score = self._raw_curve_deficit(ik, proposed, proposed_policies,
                    proposed_contacts, initial_floors, diagnostics)
                candidates.append((score, candidate))
                diagnostics.setdefault("visible_via_pool", []).append({"edge": edge,
                    "position": via.tolist(), "maximum_raw_clearance_deficit_m": score[0],
                    "raw_invalid_samples": score[1], "total_raw_clearance_deficit_m": score[2]})
                if score == (0., 0, 0.):
                    break
            except IKError as error:
                diagnostics["ik_failures"] += 1
                last_error = error
        if not candidates:
            raise MotionPlanningError(f"all bounded visible via IK candidates failed: {last_error}") from last_error
        score, q = min(candidates, key=lambda item: item[0])
        diagnostics["selected_visible_via_raw_score"] = list(score)
        qs.insert(edge+1, q)
        policies.insert(edge, policies[edge])
        locked.insert(edge, False)
        contacts.insert(edge, contacts[edge])
        lines.insert(edge, None)
        rotations.insert(edge, None)
        diagnostics["via_configurations"] += 1
        diagnostics["visible_clearance_vias"] = diagnostics.get("visible_clearance_vias", 0)+1

    @staticmethod
    def _public_inverse(ik, position, rotation, seed, diagnostics):
        diagnostics["ik_calls"] = diagnostics.get("ik_calls", 0)+1
        try:
            result = ik.solve(position, rotation, seed=seed, collision=False,
                              self_collision=True, converged_posture=True)
        except IKError as error:
            diagnostics["ik_failures"] = diagnostics.get("ik_failures", 0)+1
            diagnostics["public_inverse_failure"] = {"position": np.asarray(position).tolist(),
                "rotation": np.asarray(rotation).tolist(), "seed_q": np.asarray(seed).tolist(),
                "terminal_q": ik.configuration.q[ik.qpos_ids].tolist(), "error": str(error)}
            custom=getattr(ik,'_coloring_inverse_diagnostics',None)
            if custom is not None:
                diagnostics['public_inverse_failure'].update(terminal_q=custom['terminal_q'],canonical_diagnostics=custom)
            raise
        diagnostics["public_inverse_iterations"] = diagnostics.get("public_inverse_iterations", 0)+result.iterations
        return result

    def _project_public_path(self, ik, qs, ss, path, policies, locked, contacts, lines, rotations, diagnostics):
        """Refit a C2 spline on the same pose-defined inverse as public steps.

        No private q target is executed. Each fit is independently checked by
        the ordinary scene/line/position/timing pipeline below this method.
        """
        import toppra as ta
        locations = [0.]
        metadata = []
        budget = 2000
        for edge in range(len(qs)-1):
            count = max(2, int(math.ceil(np.linalg.norm(qs[edge+1]-qs[edge])/.03)))
            if len(locations)+count > budget:
                raise MotionPlanningError("public inverse projection exceeds its knot budget before IK")
            locations.extend(np.linspace(ss[edge], ss[edge+1], count+1)[1:])
            metadata.extend([edge]*count)
        locations = np.asarray(locations)
        source = path
        replaceable_end = self._possible_replaced_prefix_end(path, ss, diagnostics)
        tolerance = 2e-5
        anchors = {float(value): ik.forward(source(value)) for value in locations}
        anchor_q = {float(value): np.asarray(source(value)).copy() for value in locations}
        def inverse_at(position, rotation, seed, witness_q, parameter, edge, phase):
            try:
                return self._public_inverse(ik, position, rotation, seed, diagnostics)
            except IKError:
                if parameter < replaceable_end-1e-12:
                    # This is an advisory inverse of a possibly discarded pose,
                    # never an accepted public target. Actual20Hz inverses and
                    # the full physical bridge/retained curve must still pass.
                    diagnostics["replaceable_prefix_inverse_failures"] = diagnostics.get("replaceable_prefix_inverse_failures", 0)+1
                    return type("UnexecutedPrefixProposal", (), {"q": np.asarray(witness_q).copy()})()
                diagnostics["projection_source_witness"] = {"phase": phase,
                    "parameter": float(parameter), "configuration": np.asarray(witness_q).tolist(),
                    "self_clearance": ik.self_clearance(witness_q),
                    "full_clearance": ik.clearance(witness_q, policies[edge], contact=contacts[edge])}
                raise
        for refinement in range(self.projection_refinements):
            if len(locations) > budget:
                raise MotionPlanningError("public inverse projection exceeds its knot budget before IK")
            projected = [np.asarray(qs[0]).copy()]
            for node, value in enumerate(locations[1:], 1):
                if float(value) not in anchors:
                    anchors[float(value)] = ik.forward(source(value))
                    anchor_q[float(value)] = np.asarray(source(value)).copy()
                position, rotation = anchors[float(value)]
                solution = inverse_at(position, rotation, projected[-1], anchor_q[float(value)],
                                      value, metadata[node-1], "anchor")
                projected.append(solution.q)
                diagnostics["public_projection_ik_calls"] = diagnostics.get("public_projection_ik_calls", 0)+1
            fit = ta.SplineInterpolator(locations, np.asarray(projected), bc_type="clamped")
            additions = []
            maximum = 0.
            for edge in range(len(locations)-1):
                value = (locations[edge]+locations[edge+1])/2
                q = fit(value)
                position, rotation = ik.forward(q)
                inverse = inverse_at(position, rotation, projected[edge], q,
                                     value, metadata[edge], "midpoint")
                error = float(np.max(np.abs(inverse.q-q)))
                maximum = max(maximum, error)
                if error > tolerance:
                    additions.append((value, metadata[edge]))
            diagnostics["public_projection_refits"] = diagnostics.get("public_projection_refits", 0)+1
            diagnostics.setdefault("public_projection_refinement_history", []).append({
                "iteration": refinement, "knots": len(locations),
                "maximum_error_rad": maximum, "violating_intervals": len(additions)})
            if not additions:
                diagnostics["public_projection_midpoint_error_rad"] = max(diagnostics.get("public_projection_midpoint_error_rad", 0.), maximum)
                diagnostics["public_projection_knots"] = diagnostics.get("public_projection_knots", 0)+len(projected)
                return (projected, locations, fit,
                    [policies[e] for e in metadata], [locked[e] for e in metadata],
                    [contacts[e] for e in metadata], [lines[e] for e in metadata],
                    [rotations[e] for e in metadata])
            new_locations = []
            new_metadata = []
            add_by_interval = {int(np.searchsorted(locations, value)-1): value for value, _ in additions}
            for edge in range(len(metadata)):
                if edge in add_by_interval:
                    new_locations.append(add_by_interval[edge]); new_metadata.append(metadata[edge])
                new_locations.append(locations[edge+1]); new_metadata.append(metadata[edge])
            locations = np.r_[0., new_locations]
            metadata = new_metadata
            source = fit
            if len(locations) > budget:
                raise MotionPlanningError("public inverse projection exceeds its refinement knot budget")
        raise MotionPlanningError("public inverse projection did not converge within the C2 refinement budget")

    @staticmethod
    def _line_mask(parameters: np.ndarray, ss: np.ndarray, locked: list[bool]) -> np.ndarray:
        active = np.zeros(np.asarray(parameters).shape, dtype=bool)
        for index, is_line in enumerate(locked):
            if is_line:
                active |= (parameters >= ss[index] - 1e-12) & (parameters <= ss[index + 1] + 1e-12)
        return active

    def approach_speed_limit(self, position: np.ndarray) -> float:
        """Optional spatial approach cap; the default is the shared constant."""
        return self.approach_speed

    def _checked_approach_speed(self, position: np.ndarray) -> float:
        limit = float(self.approach_speed_limit(position))
        if not math.isfinite(limit) or not 0. < limit <= self.approach_speed:
            raise ValueError("an approach profile may only tighten the shared speed cap")
        return limit

    def _time_path(self,ik,path,ss,locked,grid,velocity,acceleration,diagnostics):
        """Retry numerical infeasibility by tightening only a path-rate bound."""
        import toppra.algorithm as algo
        nominal=1./(2.*self.dt)
        for divisor in (1.,np.sqrt(10.),10.):
            rate=nominal/divisor
            approach=(self._approach_velocity_constraint(ik,path,ss,locked) if divisor==1. else
                      self._approach_velocity_constraint(ik,path,ss,locked,path_rate_limit=rate))
            trajectory=algo.TOPPRA([velocity,acceleration,approach],path,
                gridpoints=grid,parametrizer='ParametrizeConstAccel').compute_trajectory(0.,0.)
            valid=trajectory is not None and np.isfinite(trajectory.duration) and trajectory.duration>0.
            diagnostics.setdefault('toppra_rate_attempts',[]).append({'squared_rate_cap':float(rate**2),'success':bool(valid)})
            if valid:return trajectory,approach
        return None,approach

    def _approach_velocity_constraint(self, ik: IKSolver, path: Any, ss: np.ndarray, locked: list[bool], *, path_rate_limit=None) -> Any:
        import toppra.constraint as constraint
        speed_limit = self._checked_approach_speed
        transit_limit = self.transit_speed_ceiling
        nominal=1./(2.*self.dt)
        path_rate_limit=nominal if path_rate_limit is None else float(path_rate_limit)
        if not np.isfinite(path_rate_limit) or not 0.<path_rate_limit<=nominal:
            raise ValueError('path-rate retries may only tighten the finite nominal bound')
        if self.parameter_speed_limit is not None:
            path_rate_limit = min(path_rate_limit, self.parameter_speed_limit)
        line_mask = self._line_mask
        class ToolVelocityConstraint(constraint.LinearConstraint):
            def __init__(self):
                super().__init__()
                self.dof = 7
            def compute_constraint_params(self, candidate_path, gridpoints):
                # Seidel loses feasibility on tiny clamped paths when the
                # endpoint path-speed bound reaches ~1e16. This additional
                # finite bound only slows motion and retains every knot.
                bound = np.column_stack((np.zeros(len(gridpoints)), np.full(len(gridpoints), path_rate_limit**2)))
                active = line_mask(np.asarray(gridpoints), ss, locked)
                # Opt-in Cartesian timing caps transit locally, so a short
                # fast part need not slow the entire contact/carry block.
                for row in (range(len(gridpoints)) if transit_limit is not None else np.flatnonzero(active)):
                    s = float(gridpoints[row])
                    derivative = ik.tool_velocity(candidate_path(s), candidate_path(s, 1))
                    norm = float(np.linalg.norm(derivative))
                    if norm > 1e-10:
                        position, _rotation = ik.forward(candidate_path(s))
                        limit = speed_limit(position) if active[row] else transit_limit
                        if transit_limit is not None:
                            limit = min(limit, transit_limit)
                        bound[row, 1] = min(bound[row,1],(limit / norm) ** 2)
                return None, None, None, None, None, None, bound
        return ToolVelocityConstraint()

    @staticmethod
    def _line_distances(preview_length: float, buffer_length: float) -> np.ndarray:
        """Keep exact metric anchors without nearly coincident IK targets.

        A uniform .02 m sample and .06-.04 can differ by one floating-point
        bit. Solving both can produce distinct numerical joint results and
        an artificial almost-stationary spline span. Coalesce only uniform
        interior samples within 1e-10 m of the required buffer anchor; do not
        round joint knots, move endpoints or discard an exact line boundary.
        """
        if (not math.isfinite(preview_length) or not math.isfinite(buffer_length)
                or not 0. <= buffer_length <= preview_length <= .06):
            raise ValueError("line distances need finite ordered metric anchors")
        if preview_length == 0.:
            return np.array([0.])
        grid = np.linspace(0., preview_length,
            max(2, int(math.ceil(preview_length / .002))) + 1)
        if 0. < buffer_length < preview_length:
            interior = grid[1:-1]
            interior = interior[np.abs(interior-buffer_length) > 1e-10]
            grid = np.sort(np.r_[0., interior, buffer_length, preview_length])
        # Replacing a nearly coincident regular node by the exact anchor can
        # slightly widen an adjacent interval. Subdivide that interval rather
        # than relax the 2 mm spacing. The 1e-12 relative allowance is only
        # rounding in the interval-count division (2e-15 m), not a motion floor.
        result = [float(grid[0])]
        for left, right in zip(grid[:-1], grid[1:]):
            count = max(1, int(math.ceil((right-left)/.002-1e-12)))
            result.extend(np.linspace(left, right, count+1)[1:])
        return np.asarray(result)

    @staticmethod
    def _timing_grid(ss: np.ndarray) -> np.ndarray:
        intervals = [np.linspace(a, b, 15) for a, b in zip(ss[:-1], ss[1:])]
        if np.any(np.diff(ss) <= 1e-10):
            raise MotionPlanningError("joint spline timing knots are numerically ill-conditioned")
        proposals = np.concatenate([np.linspace(0., 1., max(101, 20 * len(ss))), *intervals])
        # Keep every exact spline knot. Uniform grids can round beside one,
        # producing a near-zero timing span and a false TOPP-RA infeasibility.
        # TOPP-RA's LP becomes ill-conditioned even at a positive 6.6e-8
        # span (the retained coloring13012 refusal). Only redundant samples
        # may be coalesced: the polynomial and every exact knot stay intact.
        # Preserve interval-relative density even for genuinely close knots.
        tolerance = min(1e-7, float(np.min(np.diff(ss))) / 100.)
        extra = []
        for value in np.sort(proposals):
            if np.min(np.abs(ss-value)) > tolerance and (not extra or value-extra[-1] > tolerance):
                extra.append(value)
        return np.sort(np.r_[ss, extra])

    @staticmethod
    def _bounded_joint_path(ss: np.ndarray, qs: np.ndarray) -> Any:
        """C2 quintic fallback whose Bernstein controls stay inside each span.

        Shared first derivatives preserve motion through ordinary keys; all
        knot second derivatives are zero and therefore continuous. Limiting
        the first derivatives orders the six Bernstein controls between each
        pair of endpoints, which prevents joint-position overshoot.
        """
        import toppra
        from scipy.interpolate import BPoly, PPoly, PchipInterpolator
        slopes = PchipInterpolator(ss, qs).derivative()(ss)
        slopes[[0, -1]] = 0.
        widths = np.diff(ss)
        delta = np.abs(np.diff(qs, axis=0))
        denominator = 2. * widths[:, None] * (np.abs(slopes[:-1]) + np.abs(slopes[1:]))
        ratio = np.divide(5. * delta, denominator, out=np.ones_like(delta), where=denominator > 1e-15)
        slopes *= np.minimum(1., np.min(ratio, axis=0))[None, :]
        bernstein = BPoly.from_derivatives(ss, [[q, slope, np.zeros(qs.shape[1])] for q, slope in zip(qs, slopes)])
        path = toppra.SplineInterpolator(ss, qs, bc_type="clamped")
        path.cspl = PPoly.from_bernstein_basis(bernstein)
        path.cspld = path.cspl.derivative()
        path.cspldd = path.cspld.derivative()
        return path

    @staticmethod
    def _initial_path_gaps(ik: IKSolver, reference_q: np.ndarray, exclusions: tuple,
                           contact: bool, diagnostics: dict[str, Any]) -> dict:
        observed = (ik.initial_buffer_gaps(reference_q, exclusions, contact=contact)
                    if hasattr(ik, "initial_buffer_gaps") else {})
        if not getattr(ik, "payload_geoms", ()):
            return observed
        caps = ik.collision_pair_caps(exclusions, contact=contact)
        first_chunk = not diagnostics.get("stop_sample_indices")
        physical = {tuple(row["pair"]): float(row["floor_m"])
                    for row in diagnostics.get("ik_initial_clearance_floors", ())} if first_chunk else {}
        for pair in observed:
            if any(g in ik.payload_geoms for g in pair) and pair not in physical:
                raise MotionPlanningError("public reference enters unobserved cargo clearance padding")
        for pair, floor in physical.items():
            nominal = caps.get(pair, 0.)
            if nominal <= 0.:
                continue
            if ik.geom_distance(reference_q, pair) < floor-POSITIVE_PADDING_TOLERANCE:
                raise MotionPlanningError("public reference weakens measured initial cargo clearance")
            observed[pair] = (floor, nominal)
        return observed

    def _check_path(self, ik: IKSolver, path: Any, ss: np.ndarray,
                    policies: list[tuple[str | int, ...]], diagnostics: dict[str, Any],
                    contacts: list[bool] | None = None,
                    initial_gaps: dict[tuple[int, int], tuple[float, float]] | None = None,
                    *, initial_origin_q: np.ndarray | None = None) -> tuple[int, float, Any] | None:
        initial_gaps = {} if initial_gaps is None else initial_gaps
        floors = {pair: values[0] for pair, values in initial_gaps.items()}
        checked_parameters: set[tuple[float, int]] = set()
        def check(s: float, edge: int) -> tuple[bool, float, Any]:
            diagnostics["collision_checks"] += 1
            checked_parameters.add((float(s), edge))
            kwargs = {"contact": True} if contacts is not None and contacts[edge] else {}
            if floors:
                kwargs["minimum_distances"] = floors
            result = ik.clearance(np.asarray(path(s)), policies[edge], **kwargs)
            if not result[0]:
                diagnostics["failed_path_parameter"] = float(s)
                diagnostics["failed_configuration"] = np.asarray(path(s)).tolist()
            return result
        for edge, (left, right) in enumerate(zip(ss[:-1], ss[1:])):
            # A small fixed parameter grid plus adaptive bisection avoids
            # missing a curved excursion whose endpoints happen to be close.
            grid = np.linspace(left, right, max(17, int(math.ceil(np.linalg.norm(path(right) - path(left)) / .015)) + 1))
            stack = list(zip(grid[:-1], grid[1:]))
            for endpoint in grid:
                valid, distance, pair = check(float(endpoint), edge)
                if not valid:
                    return edge, distance, pair
            while stack:
                a, b = stack.pop()
                mid = (a + b) / 2
                valid, distance, pair = check(float(mid), edge)
                if not valid:
                    return edge, distance, pair
                qa, qm, qb = path(a), path(mid), path(b)
                pa, _ = ik.forward(qa)
                pm, _ = ik.forward(qm)
                pb, _ = ik.forward(qb)
                cargo_motion = (max(ik.payload_motion(qa, qm), ik.payload_motion(qm, qb))
                                if getattr(ik, "payload_geoms", ()) else 0.)
                if (max(np.max(np.abs(qm - qa)), np.max(np.abs(qb - qm))) > .025
                        or max(np.linalg.norm(pm - pa), np.linalg.norm(pb - pm), cargo_motion) > .004):
                    stack.extend(((a, mid), (mid, b)))
        if initial_gaps:
            # The relaxed floor exists only for physically separated START
            # pairs. In path order their gap must never decrease, must recover
            # the nominal margin promptly, and can never become penetration.
            best = {pair: gap for pair, (gap, cap) in initial_gaps.items()}
            recovered = set()
            last_q = np.asarray(path(ss[0]) if initial_origin_q is None else initial_origin_q)
            last_p = ik.forward(last_q)[0]
            tool_travel = joint_travel = 0.
            for s, edge in sorted(checked_parameters):
                q = np.asarray(path(s))
                p = ik.forward(q)[0]
                tool_travel += float(np.linalg.norm(p - last_p))
                joint_travel += float(np.linalg.norm(q - last_q))
                last_q, last_p = q, p
                active_caps = ik.collision_pair_caps(policies[edge],
                    contact=bool(contacts is not None and contacts[edge]))
                for pair, (initial, nominal) in initial_gaps.items():
                    distance = ik.geom_distance(q, pair)
                    reason = None
                    if pair not in recovered:
                        if distance < -1e-9 or distance < best[pair] - 1e-6:
                            reason = "initial gap decreased"
                        best[pair] = max(best[pair], distance)
                        # A first recovered sample still belongs to the
                        # bounded escape: do not accept a late recovery.
                        if tool_travel > .04 + 1e-9 or joint_travel > .2 + 1e-9:
                            reason = "initial buffer was not exited promptly"
                        elif distance >= nominal - 1e-5:
                            recovered.add(pair)
                    elif pair in active_caps and distance < active_caps[pair] - 1e-5:
                        reason = "recovered clearance margin was re-entered"
                    if reason is not None:
                        diagnostics.update(failed_path_parameter=float(s), failed_configuration=q.tolist(),
                                           initial_buffer_escape_failure=reason)
                        return edge, distance, pair
            if len(recovered) != len(initial_gaps):
                pair = next(pair for pair in initial_gaps if pair not in recovered)
                diagnostics.update(failed_path_parameter=float(ss[-1]),
                    failed_configuration=np.asarray(path(ss[-1])).tolist(),
                    initial_buffer_escape_failure="path ended before nominal clearance recovered")
                return len(policies) - 1, best[pair], pair
            diagnostics["initial_buffer_escape_verified"] = True
        return None

    @staticmethod
    def _configuration_clearance_via(ik: IKSolver, witness: np.ndarray, pair: tuple[int, int],
                                     exclusions: tuple[str | int, ...], contact: bool,
                                     diagnostics: dict[str, Any], *, locked: bool = False,
                                     minimum_distances: dict[tuple[int, int], float] | None = None) -> np.ndarray | None:
        """Open a self-collision gap with a small configuration-space detour.

        Tool-null-space motion is tried first. Every candidate must clear all
        geometry; the caller then checks the entire new C2 spline again.
        This changes scratch candidates only and never loosens any margin.
        """
        diagnostics["configuration_clearance_repair_attempts"] = diagnostics.get("configuration_clearance_repair_attempts", 0) + 1
        epsilon = 1e-4
        gradient = np.zeros(7)
        lower, upper = ik.ranges[:, 0] + .005, ik.ranges[:, 1] - .005
        baseline = ik.geom_distance(witness, pair)
        for joint in range(7):
            plus, minus = witness.copy(), witness.copy()
            plus[joint] = min(upper[joint], plus[joint] + epsilon)
            minus[joint] = max(lower[joint], minus[joint] - epsilon)
            span = plus[joint] - minus[joint]
            if span > 1e-12:
                gradient[joint] = (ik.geom_distance(plus, pair) - ik.geom_distance(minus, pair)) / span
        jacobian = ik.tool_jacobian(witness)
        null_gradient = (np.eye(7) - np.linalg.pinv(jacobian, rcond=1e-5) @ jacobian) @ gradient
        target = SELF_CLEARANCE + .0005
        witness_pose = ik.forward(witness) if locked else None
        for mode, direction in (("tool_null_space", null_gradient), ("distance_gradient", gradient)):
            norm = float(np.linalg.norm(direction))
            if not np.isfinite(norm) or norm < 1e-10:
                continue
            direction = direction / norm
            gain = float(gradient @ direction)
            if gain <= 1e-10:
                continue
            required = float(np.clip((target - baseline) / gain, .003, .03))
            for step in sorted(set((required, .003, .006, .012, .02, .03))):
                if step + 1e-12 < required:
                    continue
                candidate = np.clip(witness + step * direction, lower, upper)
                if np.linalg.norm(candidate - witness) > .03 + 1e-12:
                    continue
                diagnostics["configuration_clearance_candidates_tested"] = diagnostics.get("configuration_clearance_candidates_tested", 0) + 1
                if ik.geom_distance(candidate, pair) < target - 1e-9:
                    continue
                if witness_pose is not None:
                    from scipy.spatial.transform import Rotation
                    candidate_position, candidate_rotation = ik.forward(candidate)
                    if (np.linalg.norm(candidate_position - witness_pose[0]) > .0005 + 1e-9
                            or Rotation.from_matrix(candidate_rotation @ witness_pose[1].T).magnitude() > .003 + 1e-9):
                        continue
                if ik.clearance(candidate, exclusions, contact=contact,
                                minimum_distances=minimum_distances)[0]:
                    diagnostics["last_configuration_clearance_mode"] = mode
                    diagnostics["last_configuration_clearance_step_rad"] = float(np.linalg.norm(candidate - witness))
                    return candidate
        return None

    @staticmethod
    def _joint_limit_violation(path: Any, ranges: np.ndarray) -> dict[str, Any] | None:
        """Check all polynomial extrema exactly, including endpoints and knots."""
        spline = path.cspl
        candidates = list(np.asarray(spline.x, dtype=float))
        for interval, (a, b) in enumerate(zip(spline.x[:-1], spline.x[1:])):
            width = float(b - a)
            for joint in range(len(ranges)):
                derivative = np.polyder(spline.c[:, interval, joint])
                derivative = np.trim_zeros(derivative, "f")
                for root in np.roots(derivative) if len(derivative) > 1 else []:
                    if abs(float(np.imag(root))) < 1e-10 and 0. < float(np.real(root)) < width:
                        candidates.append(float(a + np.real(root)))
        values = np.asarray(path(np.array(candidates)))
        invalid = (values < np.asarray(ranges)[:, 0] - 1e-8) | (values > np.asarray(ranges)[:, 1] + 1e-8)
        if np.any(invalid):
            row, joint = np.argwhere(invalid)[0]
            return {"joint": int(joint), "configuration": float(values[row, joint]),
                    "path_parameter": float(candidates[row]), "limits": np.asarray(ranges)[joint].tolist()}
        return None

    def validate_tick(self, env: Any, before: np.ndarray, diagnostics: dict[str, Any], *,
                      expected_q: np.ndarray | None = None,
                      sample_index: int | None = None) -> dict[str, Any]:
        """Observe one completed public tick, including task contact/hold ticks.

        This changes diagnostics only. It never projects simulator state or
        changes public dynamics. Both planned execution and event holds use
        exactly the same strict displacement and actual-penetration checks.
        """
        from vifbench.envs.contact_mode import require_strict_contact
        require_strict_contact(env)
        ik = self._ik(env, self.collision_margin)
        metrics = ik.runtime_metrics(np.asarray(before, dtype=float))
        for key in ("maximum_tool_step_m", "maximum_arm_scene_penetration_m",
                    "maximum_arm_self_penetration_m", "maximum_payload_scene_penetration_m",
                    "maximum_joint_tracking_error_rad",
                    "maximum_actual_joint_velocity_rad_s", "maximum_actual_joint_acceleration_rad_s2",
                    "actual_joint_velocity_limit_ratio", "actual_joint_acceleration_limit_ratio"):
            diagnostics.setdefault(key, 0.)
        diagnostics["executed_steps"] = int(diagnostics.get("executed_steps", 0)) + 1
        diagnostics["maximum_tool_step_m"] = max(diagnostics["maximum_tool_step_m"], metrics["tool_step_m"])
        diagnostics["maximum_arm_scene_penetration_m"] = max(diagnostics["maximum_arm_scene_penetration_m"], metrics["arm_scene_penetration_m"])
        diagnostics["maximum_arm_self_penetration_m"] = max(diagnostics["maximum_arm_self_penetration_m"], metrics.get("arm_self_penetration_m", 0.))
        diagnostics["maximum_payload_scene_penetration_m"] = max(diagnostics["maximum_payload_scene_penetration_m"], metrics.get("payload_scene_penetration_m", 0.))
        substep_peak = getattr(env, "_motion_substep_max_contact_depth_m", None)
        observed_substeps = getattr(env, "_motion_substep_observed_steps", 0)
        if observed_substeps > 0 and substep_peak is not None:
            substep_peak = float(substep_peak)
            if not np.isfinite(substep_peak) or substep_peak < 0.:
                raise ValueError("substep contact observer returned an invalid penetration depth")
            metrics["substep_all_contact_penetration_m"] = substep_peak
            diagnostics["substep_contact_depth_observed_ticks"] = int(diagnostics.get("substep_contact_depth_observed_ticks", 0)) + 1
            diagnostics["maximum_substep_all_contact_penetration_m"] = max(
                float(diagnostics.get("maximum_substep_all_contact_penetration_m", 0.)), substep_peak)
        else:
            diagnostics["substep_contact_depth_unavailable_ticks"] = int(diagnostics.get("substep_contact_depth_unavailable_ticks", 0)) + 1
        if expected_q is not None:
            from scipy.spatial.transform import Rotation
            expected_p, expected_r = ik.forward(expected_q)
            diagnostics["maximum_tool_tracking_error_m"] = max(diagnostics.get("maximum_tool_tracking_error_m", 0.),
                float(np.linalg.norm(np.asarray(env._eef_pos())-expected_p)))
            diagnostics["maximum_orientation_tracking_error_rad"] = max(diagnostics.get("maximum_orientation_tracking_error_rad", 0.),
                float(Rotation.from_matrix(expected_r@np.asarray(env._eef_matrix()).T).magnitude()))
            diagnostics["maximum_joint_tracking_error_rad"] = max(diagnostics["maximum_joint_tracking_error_rad"], float(np.max(np.abs(ik.current_q() - expected_q))))
        if "joint_velocity" in metrics:
            velocity = np.asarray(metrics["joint_velocity"])
            diagnostics["maximum_actual_joint_velocity_rad_s"] = max(diagnostics["maximum_actual_joint_velocity_rad_s"], float(np.max(np.abs(velocity))))
            diagnostics["actual_joint_velocity_limit_ratio"] = max(diagnostics["actual_joint_velocity_limit_ratio"], float(np.max(np.abs(velocity) / (PANDA_VELOCITY * self.velocity_scale))))
            previous = diagnostics.get("last_joint_velocity_rad_s")
            if previous is not None:
                acceleration = (velocity - np.asarray(previous)) / self.dt
                diagnostics["maximum_actual_joint_acceleration_rad_s2"] = max(diagnostics["maximum_actual_joint_acceleration_rad_s2"], float(np.max(np.abs(acceleration))))
                diagnostics["actual_joint_acceleration_limit_ratio"] = max(diagnostics["actual_joint_acceleration_limit_ratio"], float(np.max(np.abs(acceleration) / (PANDA_ACCELERATION * self.acceleration_scale))))
            diagnostics["last_joint_velocity_rad_s"] = velocity.tolist()
            if sample_index is not None and sample_index in diagnostics.get("stop_sample_indices", []):
                diagnostics.setdefault("stop_measurements", []).append({"sample_index": sample_index,
                    "maximum_joint_velocity_rad_s": float(np.max(np.abs(velocity))),
                    "tool_speed_m_s": metrics["tool_step_m"] / self.dt})
        reason = None
        if metrics["tool_step_m"] > float(getattr(env, "max_ee_step", .05)) + 1e-9:
            reason = "executed tool step exceeds environment limit"
        elif metrics["arm_scene_penetration_m"] > .001 + 1e-9:
            reason = "executed arm/scene penetration exceeds 1 mm cap"
        elif metrics.get("arm_self_penetration_m", 0.) > .001 + 1e-9:
            reason = "executed arm self penetration exceeds 1 mm cap"
        elif metrics.get("payload_scene_penetration_m", 0.) > .001 + 1e-9:
            reason = "executed payload/scene penetration exceeds 1 mm cap"
        elif metrics.get("substep_all_contact_penetration_m", 0.) > .001 + 1e-9:
            reason = "executed substep contact penetration exceeds 1 mm cap"
        if reason is not None:
            message = f"{reason}: {metrics}"
            diagnostics.update(execution_failed=True, execution_error=message,
                               execution_failure_stage=diagnostics.get("_execution_phase", "control"))
            if not hasattr(env, "_motion_failed_executions"):
                env._motion_failed_executions = []
            record = diagnostics.copy()
            record.pop("_execution_phase", None)
            env._motion_failed_executions.append(record)
            error = MotionPlanningError(message, diagnostics=record.copy())
            error.recorded_execution_failure = True
            error.execution_failure_record = record
            raise error
        return metrics

    def execute(self, env: Any, plan: MotionPlan, *, record_samples: bool = True,
                abort_if: Any | None = None) -> MotionPlan:
        """Execute publicly and retain failures from preflight through physics."""
        diagnostics = plan.diagnostics
        diagnostics["_execution_phase"] = "preflight"
        recording = []
        try:
            if not record_samples:
                # Keep internal trajectory/clock/event bookkeeping identical.
                # The recorder also wraps _apply_osc_action, independently of
                # callbacks; this flag is read only by that external strategy,
                # never by public dynamics, IK or the physical controller.
                for name in ("_motion_external_recording_suppressed","_control_sample_callback", "_capture_callback"):
                    recording.append((name, name in getattr(env, "__dict__", {}), getattr(env, name, None)))
                    setattr(env, name, True if name=="_motion_external_recording_suppressed" else None)
            return self._execute_adaptive(env, plan, record_samples=record_samples, abort_if=abort_if)
        except Exception as error:
            diagnostics.update(execution_failed=True, execution_error=str(error),
                execution_failure_stage=diagnostics.get("_execution_phase", "preflight"))
            if not hasattr(env, "_motion_failed_executions"):
                env._motion_failed_executions = []
            if hasattr(error, "native_contact_depth_m"):
                for attribute in ("native_contact_depth_source","contact_depth_phase","native_union_contact_depth_m",
                                  "native_contact_depth_phases","contact_depth_observation_phase_counts"):
                    if hasattr(error,attribute):
                        diagnostics["failed_"+attribute] = copy.deepcopy(getattr(error,attribute))
                if isinstance(getattr(error,"diagnostics",None),dict):
                    diagnostics["physical_error_diagnostics"] = copy.deepcopy(error.diagnostics)
                raw_native = error.native_contact_depth_m
                peak = None if raw_native is None else float(raw_native)
                diagnostics.update(failed_sample_index=diagnostics.get("_attempted_sample_index"),
                    failed_native_observed_steps=int(error.native_observed_steps),
                    failed_native_contact_depth_m=peak,
                    failed_native_contact_depth_complete=bool(getattr(error,"native_contact_depth_complete",
                        peak is not None and math.isfinite(peak))))
                conservative = getattr(error,"conservative_contact_depth_m",peak)
                if hasattr(error,"conservative_contact_depth_m"):
                    diagnostics.update(failed_conservative_contact_depth_m=conservative,
                        failed_geometric_contact_depth_m=getattr(error,"geometric_contact_depth_m",None),
                        failed_geometry_complete=bool(getattr(error,"geometry_complete",False)))
                if conservative is not None:
                    conservative = float(conservative)
                    diagnostics["maximum_substep_all_contact_penetration_m"] = (
                        max(diagnostics.get("maximum_substep_all_contact_penetration_m",0.),conservative)
                        if math.isfinite(conservative) else conservative)
                else:
                    diagnostics["failed_substep_geometry_unavailable"] = True
            existing_record = getattr(error,"execution_failure_record",None)
            if existing_record is not None:
                existing_record.clear()
                existing_record.update(copy.deepcopy(diagnostics))
                existing_record.pop("_execution_phase",None)
                existing_record.pop("_attempted_sample_index",None)
            elif not getattr(error, "recorded_execution_failure", False):
                record = diagnostics.copy()
                record.pop("_execution_phase", None)
                record.pop("_attempted_sample_index", None)
                env._motion_failed_executions.append(record)
            if isinstance(error, MotionPlanningError):
                error.diagnostics = diagnostics.copy()
            raise
        finally:
            diagnostics.pop("_execution_phase", None)
            diagnostics.pop("_attempted_sample_index", None)
            for name, existed, value in reversed(recording):
                if existed:
                    setattr(env, name, value)
                else:
                    delattr(env, name)

    @staticmethod
    def _disturbance_serial(env: Any) -> int:
        value = getattr(env, "_motion_disturbance_serial", 0)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value<0:
            raise ValueError("motion disturbance serial must be a nonnegative integer")
        return int(value)

    @staticmethod
    def _merge_execution_segment(target: dict, source: dict) -> None:
        """Fold a separately planned segment into the caller's single ledger."""
        target["executed_steps"] = int(target.get("executed_steps",0))+int(source.get("executed_steps",0))
        target["planning_seconds"] = float(target.get("planning_seconds",0.))+float(source.get("planning_seconds",0.))
        for key, value in source.items():
            if (key.startswith("maximum_") or key.endswith("_limit_ratio")) and isinstance(value,(float,int)):
                target[key] = max(float(target.get(key,0.)),float(value))
        for key in ("ik_calls","ik_failures","collision_checks","collision_failures","via_configurations",
                    "scene_barrier_ik_calls","scene_barrier_ik_successes","public_projection_ik_calls",
                    "raw_collision_checks","clearance_via_attempts","visible_clearance_vias",
                    "substep_contact_depth_observed_ticks","substep_contact_depth_unavailable_ticks"):
            target[key] = int(target.get(key,0))+int(source.get(key,0))
        if source.get("aborted_on_event"):
            target["aborted_on_event"] = True

    def _execute_adaptive(self, env: Any, plan: MotionPlan, *, record_samples: bool,
                          abort_if: Any | None) -> MotionPlan:
        """Replan only after explicitly substituted, completed public actions.

        This is an oracle strategy response to the recorder's perturbation
        signal. The public dynamics and recorded actions contain no plan q.
        External interventions break the original C2 reference; every new
        remaining segment is planned and checked before it is executed.
        """
        current = plan
        completed = []
        interrupted = []
        completed_stops, completed_stop_measurements = [], []
        replans = 0
        if plan.key_poses:
            goal = plan.key_poses[-1]
            plan.diagnostics["original_task_endpoint"] = {"position":goal.position.tolist(),
                "rotation":None if goal.rotation is None else np.asarray(goal.rotation).tolist()}

        def remember_stops(segment, used):
            offset = len(completed)
            completed_stops.extend(offset+int(i) for i in segment.diagnostics.get("stop_sample_indices",[]) if int(i)<used)
            for measurement in segment.diagnostics.get("stop_measurements",[]):
                if int(measurement["sample_index"])<used:
                    completed_stop_measurements.append(dict(measurement,sample_index=offset+int(measurement["sample_index"])))
        while True:
            current.diagnostics["_execution_phase"] = "preflight"
            try:
                self._execute_checked(env,current,record_samples=record_samples,abort_if=abort_if)
            except _DisturbedExecution as event:
                used = event.sample_index+1
                interrupted.append(copy.deepcopy(current.diagnostics))
                if current is not plan:
                    self._merge_execution_segment(plan.diagnostics,current.diagnostics)
                remember_stops(current,used)
                completed.extend(current.samples[:used])
                plan.diagnostics["disturbance_replans"] = replans
                plan.diagnostics["interrupted_reference_segments"] = interrupted
                if replans>=8:
                    raise MotionPlanningError("completed action substitutions exhausted the eight-replan budget")
                if not current.key_poses or not 0<=event.remaining_key_index<len(current.key_poses):
                    raise MotionPlanningError("disturbed plan has no verified remaining task-key progress")
                plan.diagnostics["_execution_phase"] = "disturbance_replan"
                current = self.plan(env,current.key_poses[event.remaining_key_index:])
                replans += 1
                plan.diagnostics["disturbance_replans"] = replans
                continue
            except Exception:
                if current is not plan:
                    plan.diagnostics["_execution_phase"] = current.diagnostics.get("_execution_phase","adaptive_control")
                    local_index = current.diagnostics.get("_attempted_sample_index")
                    if local_index is not None:
                        plan.diagnostics["_attempted_sample_index"] = len(completed)+int(local_index)
                        plan.diagnostics["failed_segment_sample_index"] = int(local_index)
                        plan.diagnostics["failed_segment_index"] = replans
                    else:
                        plan.diagnostics.pop("_attempted_sample_index",None)
                    self._merge_execution_segment(plan.diagnostics,current.diagnostics)
                    plan.diagnostics["adaptive_failed_segment"] = copy.deepcopy(current.diagnostics)
                raise
            else:
                if current is not plan:
                    self._merge_execution_segment(plan.diagnostics,current.diagnostics)
                    # Ordinary event abort retains the unexecuted task goal.
                    # Match that contract after adaptation: future samples stay
                    # a plan, never become retrospectively completed history.
                    remember_stops(current,len(current.samples))
                    completed.extend(current.samples)
                    plan.diagnostics["stop_sample_indices"] = completed_stops
                    plan.diagnostics["stop_measurements"] = completed_stop_measurements
                    plan.samples = [replace(sample,time=(i+1)*self.dt) for i,sample in enumerate(completed)]
                    plan.diagnostics["duration_seconds"] = len(plan.samples)*self.dt
                    plan.diagnostics["steps"] = len(plan.samples)
                    plan.diagnostics["adaptive_final_segment"] = copy.deepcopy(current.diagnostics)
                    plan.diagnostics["adaptive_reference_scope"] = "separately verified segments around external action substitutions; no C2 claim across disturbances"
                return plan

    def _execute_checked(self, env: Any, plan: MotionPlan, *, record_samples: bool = True,
                         abort_if: Any | None = None) -> MotionPlan:
        """The sole execution entry: exactly the public seven-dimensional action.

        ``record_samples=False`` bypasses external capture and its perturbation
        strategy, while public step retains internal trajectory/event/clock bookkeeping.
        No planned joint configuration is injected into OSC or live state.
        """
        del record_samples
        setpoint = getattr(env, "_motion_setpoint", None)
        if setpoint is None:
            raise RuntimeError("environment must enable the shared motion setpoint before execution")
        ik = self._ik(env, self.collision_margin)
        if plan.model_identity is not None:
            from .payload import planning_payloads
            if plan.model_identity != id(ik.model):
                raise MotionPlanningError("MuJoCo model changed since planning; replan")
            try:
                planning_payloads(env, plan.payloads)
            except ValueError as error:
                raise MotionPlanningError(f"physical payload changed since planning; replan: {error}") from error
            ik.set_payloads(plan.payloads)
            if plan.scene_state is not None:
                current_scene = self._scene_state(ik)
                if any(current_scene[key].shape != value.shape
                       or not np.allclose(current_scene[key], value, atol=1e-8, rtol=0.)
                       for key, value in plan.scene_state.items()):
                    raise MotionPlanningError("collision scene changed since planning; replan")
        if not math.isclose(float(getattr(env, "dt", self.dt)), self.dt, rel_tol=0., abs_tol=1e-12):
            raise MotionPlanningError("environment and shared motion solver must both run at 20 Hz")
        start_tolerance = 1e-8
        if plan.start_q is not None and np.max(np.abs(ik.current_q() - plan.start_q)) > start_tolerance:
            raise MotionPlanningError("live arm changed since planning; replan from the current configuration")
        if "physical_start_time" in plan.diagnostics:
            if float(env._backend.sim.data.time) != plan.diagnostics["physical_start_time"] or not np.allclose(
                    np.asarray(env._backend.sim.data.qvel)[ik.dof_ids], plan.diagnostics["physical_start_qvel"], atol=1e-8, rtol=0.):
                raise MotionPlanningError("physical starting dynamics changed since planning; replan")
            if "physical_start_qacc" in plan.diagnostics and not np.allclose(
                    np.asarray(env._backend.sim.data.qacc)[ik.dof_ids], plan.diagnostics["physical_start_qacc"], atol=1e-8, rtol=0.):
                raise MotionPlanningError("physical starting acceleration changed since planning; replan")
            initial_metrics = ik.runtime_metrics()
            if max(initial_metrics.get("arm_scene_penetration_m", 0.), initial_metrics.get("arm_self_penetration_m", 0.),
                   initial_metrics.get("payload_scene_penetration_m", 0.)) > .001+1e-9:
                raise MotionPlanningError("actual starting arm violates the physical1mm penetration cap")
        public_state = plan.diagnostics.get("public_start_state")
        if public_state is not None:
            for field, expected in public_state.items():
                current = getattr(setpoint, field, None)
                if (current is None) != (expected is None) or (current is not None and not np.allclose(current, expected, atol=1e-8, rtol=0.)):
                    raise MotionPlanningError("public reference changed since planning; replan")
        had_lazy = hasattr(env, "lazy_policy_frames")
        previous_lazy = getattr(env, "lazy_policy_frames", False)
        env.lazy_policy_frames = True
        diagnostics = plan.diagnostics
        diagnostics.setdefault("executed_steps", 0)
        diagnostics.setdefault("maximum_tool_step_m", 0.)
        diagnostics.setdefault("maximum_arm_scene_penetration_m", 0.)
        diagnostics.setdefault("maximum_arm_self_penetration_m", 0.)
        diagnostics.setdefault("maximum_joint_tracking_error_rad", 0.)
        diagnostics.setdefault("maximum_actual_joint_velocity_rad_s", 0.)
        diagnostics.setdefault("maximum_actual_joint_acceleration_rad_s2", 0.)
        diagnostics.setdefault("actual_joint_velocity_limit_ratio", 0.)
        diagnostics.setdefault("actual_joint_acceleration_limit_ratio", 0.)
        diagnostics.setdefault("stop_measurements", [])
        try:
            if hasattr(ik, "env"):
                diagnostics["last_joint_velocity_rad_s"] = ik.runtime_metrics()["joint_velocity"].tolist()
            diagnostics["_execution_phase"] = "control"
            for index, sample in enumerate(plan.samples):
                diagnostics["_attempted_sample_index"] = index
                before = np.asarray(env._eef_pos(), dtype=float).copy()
                action = setpoint.oracle_action(sample.position, sample.rotation, sample.aux)
                failures_before = setpoint.posture_failures
                serial_before = self._disturbance_serial(env)
                env.step({"osc": action.tolist()})
                self.validate_tick(env, before, diagnostics, expected_q=sample.q, sample_index=index)
                serial_after = self._disturbance_serial(env)
                if serial_after not in (serial_before,serial_before+1):
                    raise ValueError("motion disturbance serial changed by more than one completed tick")
                if serial_after != serial_before:
                    diagnostics.setdefault("disturbed_ticks",[]).append({"sample_index":index,
                        "serial_before":serial_before,"serial_after":serial_after,
                        "public_reference_q_error_rad":float(np.max(np.abs(setpoint.posture_q-sample.q))),
                        "public_inverse_failed":setpoint.posture_failures!=failures_before})
                    if abort_if is not None and bool(abort_if()):
                        diagnostics["aborted_on_event"] = True
                        break
                    if sample.restart_key_index is None:
                        raise MotionPlanningError("substituted action lacks verified remaining-key progress")
                    raise _DisturbedExecution(index,sample.restart_key_index)
                if setpoint.posture_failures != failures_before:
                    raise MotionPlanningError("public inverse failed during verified trajectory execution")
                public_error = float(np.max(np.abs(setpoint.posture_q-sample.q)))
                diagnostics["maximum_executed_public_reference_q_error_rad"] = max(
                    diagnostics.get("maximum_executed_public_reference_q_error_rad", 0.), public_error)
                bridge = diagnostics.get("cargo_reference_bridge", {})
                transition = (bridge.get("status")=="reference_curve_verified"
                    and bridge.get("public_target_geometry_checked") is True
                    and bridge.get("transition_duration_seconds")==.1
                    and bridge.get("transition_control_steps")==2 and index<2)
                budget = .001 if transition else .0001
                if transition:
                    diagnostics["maximum_executed_initial_transition_public_error_rad"] = max(
                        diagnostics.get("maximum_executed_initial_transition_public_error_rad",0.),public_error)
                if public_error > budget:
                    raise MotionPlanningError("online public inverse departed from verified reference posture")
                if abort_if is not None and bool(abort_if()):
                    diagnostics["aborted_on_event"] = True
                    break
        finally:
            if had_lazy:
                env.lazy_policy_frames = previous_lazy
            else:
                del env.lazy_policy_frames
        return plan

"""Measured payload prediction from a force-supported free-body grasp.

Snapshots are used only in scratch FK/collision checking. They never attach a
body, write live qpos, or alter public dynamics. Explicitly declared passive
limited hinges/slides keep their measured angles in scratch prediction;
their compliant dynamics remain observed by the native runtime guards.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class HeldPayload:
    object_id: str
    body_id: int
    geom_ids: tuple[int, ...]
    qpos_address: int
    tool_to_body_position: np.ndarray
    tool_to_body_rotation: np.ndarray
    model_identity: int
    passive_qpos_ids: tuple[int, ...] = ()
    passive_qpos: tuple[float, ...] = ()


def grasped_free_bodies(env: Any) -> dict[str, int]:
    """Derive payload identity from applied grip history and live bilateral contact."""
    if getattr(env, "_native_adhesion_tool", None) is not None:
        from .support import suction_supported_free_bodies
        return suction_supported_free_bodies(env)
    import mujoco
    setpoint = getattr(env, "_motion_setpoint", None)
    if not bool(getattr(setpoint, "_grip_closing", False)) or not hasattr(env, "_contact_sides"):
        return {}
    model = getattr(env._backend.sim.model, "_model", env._backend.sim.model)
    aliases: dict[int, list[str]] = {}
    sides: dict[int, set[Any]] = {}
    for object_id, body_id in getattr(env, "_obj_body_ids", {}).items():
        root = int(model.body_weldid[int(body_id)])
        if (int(model.body_jntnum[root]) != 1 or int(model.body_mocapid[root]) >= 0
                or int(model.jnt_type[int(model.body_jntadr[root])]) != int(mujoco.mjtJoint.mjJNT_FREE)):
            continue
        aliases.setdefault(root, []).append(str(object_id))
        sides.setdefault(root, set()).update(env._contact_sides(object_id))
    return {object_id: root for root, names in aliases.items() if len(sides[root]) == 2
            for object_id in names}


def capture_payload(env: Any, object_id: str) -> HeldPayload:
    """Measure supported cargo; refuse semantic-only or unheld objects."""
    model, _, _, _, _, site = env._arm_kinematics()
    bodies = grasped_free_bodies(env)
    if str(object_id) not in bodies:
        raise ValueError(f"payload {object_id!r} needs actual closing/holding intent and bilateral free-body contact")
    root = bodies[str(object_id)]
    data = getattr(env._backend.sim.data, "_data", env._backend.sim.data)
    descendants = {root}
    passive_ids = []
    declared = set(getattr(env, '_motion_passive_payload_joints', ()))
    for body in range(root + 1, model.nbody):
        if int(model.body_parentid[body]) in descendants:
            descendants.add(body)
            for joint in range(int(model.body_jntadr[body]),
                               int(model.body_jntadr[body])+int(model.body_jntnum[body])):
                import mujoco
                if (model.joint(joint).name not in declared or not model.jnt_limited[joint]
                        or model.jnt_type[joint] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                        or any(int(model.actuator_trnid[a,0]) == joint and
                               int(model.actuator_trntype[a]) in (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
                               for a in range(model.nu))):
                    raise ValueError("articulated payload requires explicitly declared passive limited joints")
                passive_ids.append(int(model.jnt_qposadr[joint]))
    if not np.isfinite([data.qpos[i] for i in passive_ids]).all():
        raise ValueError('passive payload joints must have finite measured positions')
    geoms = tuple(g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in descendants
                  and (model.geom_contype[g] or model.geom_conaffinity[g]))
    tool_rotation = np.asarray(data.site_xmat[site]).reshape(3, 3)
    body_rotation = np.asarray(data.xmat[root]).reshape(3, 3)
    position = tool_rotation.T @ (np.asarray(data.xpos[root]) - np.asarray(data.site_xpos[site]))
    rotation = tool_rotation.T @ body_rotation
    position, rotation = position.copy(), rotation.copy()
    position.setflags(write=False)
    rotation.setflags(write=False)
    return HeldPayload(str(object_id), root, geoms, int(model.jnt_qposadr[int(model.body_jntadr[root])]),
                       position, rotation, id(model), tuple(passive_ids),
                       tuple(float(data.qpos[i]) for i in passive_ids))


def planning_payloads(env: Any, snapshots: Sequence[HeldPayload] | None = None) -> tuple[HeldPayload, ...]:
    """Capture every live supported cargo; explicit snapshots must be fresh.

    A caller cannot accidentally suppress an actual held object's sweep by
    passing an empty list. Multiple distinct objects held at once need a
    dedicated contact model and are refused here rather than ignored.
    """
    observed = grasped_free_bodies(env)
    if len(set(observed.values())) > 1:
        raise ValueError("simultaneous multiple-body payload prediction is not supported")
    # Registered names can alias one welded root. Keep its first stable name.
    unique = {}
    for object_id, body_id in sorted(observed.items()):
        unique.setdefault(body_id, object_id)
    current = tuple(capture_payload(env, object_id) for object_id in unique.values())
    if snapshots is None:
        return current
    snapshots = tuple(snapshots)
    by_body = {payload.body_id: payload for payload in snapshots}
    if len(by_body) != len(snapshots) or set(by_body) != set(unique):
        raise ValueError("explicit payloads must match every actually supported free body")
    for fresh in current:
        supplied = by_body[fresh.body_id]
        if (supplied.model_identity != fresh.model_identity or observed.get(supplied.object_id) != fresh.body_id
                or supplied.geom_ids != fresh.geom_ids or supplied.qpos_address != fresh.qpos_address
                or supplied.passive_qpos_ids != fresh.passive_qpos_ids
                or not np.allclose(supplied.passive_qpos, fresh.passive_qpos, atol=1e-6, rtol=0.)
                or np.shape(supplied.tool_to_body_position) != (3,)
                or np.shape(supplied.tool_to_body_rotation) != (3, 3)
                or not np.allclose(supplied.tool_to_body_position, fresh.tool_to_body_position, atol=1e-6, rtol=0.)
                or not np.allclose(supplied.tool_to_body_rotation, fresh.tool_to_body_rotation, atol=1e-6, rtol=0.)):
            raise ValueError("payload snapshot is stale or belongs to another model; recapture after the grasp")
    return snapshots

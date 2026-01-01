"""Read-only physical suction support, independent of oracle event labels."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SuctionSupport:
    objects: tuple[tuple[str, int], ...]
    cup_object_pairs: frozenset[tuple[int, int]]


def _index(value: Any, size: int) -> int:
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or not 0 <= value < size:
        raise ValueError("suction hardware has an invalid model index")
    return int(value)


def suction_support(env: Any) -> SuctionSupport:
    """Measure declared cup/free-body contacts; never move or forward live data.

    Auxiliary control, actuator force and active touching native contacts must
    all agree. Opening control disables support immediately even if force and
    contact arrays still reflect the preceding physics evaluation. Returned
    aliases refer only to known free rigid roots, never a mission-selected ID.
    """
    config = getattr(env, "_native_adhesion_tool", None)
    if config is None:
        return SuctionSupport((), frozenset())
    import mujoco
    from vifbench.envs.native_panda import NativeAdhesionToolIds

    if type(config) is not NativeAdhesionToolIds or type(config.geom_ids) is not frozenset:
        raise ValueError("suction hardware needs immutable registered tool metadata")
    sim = env._backend.sim
    model = getattr(sim.model, "_model", sim.model)
    data = getattr(sim.data, "_data", sim.data)
    if config.model_identity != id(model) or data.model is not model:
        raise ValueError("suction hardware/state belongs to a different MuJoCo model")
    arm_model, _, qids, vids, _, _ = env._arm_kinematics()
    if arm_model is not model or len(qids) != 7 or len(vids) != 7:
        raise ValueError("suction needs the environment's own seven-joint arm")
    actuator = _index(config.actuator_id, model.nu)
    body = _index(config.body_id, model.nbody)
    geoms = frozenset(_index(g, model.ngeom) for g in config.geom_ids)
    registered = set(getattr(env._backend, "vif_fingertip_geom_ids", ()))
    actual = frozenset(g for g in range(model.ngeom) if model.geom_bodyid[g] == body
                       and (model.geom_contype[g] or model.geom_conaffinity[g]))
    if not geoms or geoms != actual or geoms != registered:
        raise ValueError("suction metadata must cover exactly the registered cup contact geoms")
    if any(model.geom_bodyid[g] != body or model.geom_margin[g] != 0 or model.geom_gap[g] != 0 for g in geoms):
        raise ValueError("suction cup contacts require zero positive gap and margin")
    arm_bodies = {int(model.jnt_bodyid[j]) for j in range(model.njnt)
                  if int(model.jnt_qposadr[j]) in set(map(int, qids))
                  and int(model.jnt_dofadr[j]) in set(map(int, vids))}
    ancestor = body
    while ancestor and ancestor not in arm_bodies:
        ancestor = int(model.body_parentid[ancestor])
    if len(arm_bodies) != 7 or ancestor not in arm_bodies or model.body_mocapid[body] >= 0:
        raise ValueError("suction body must be physical hardware on the controlled arm")
    gain = float(model.actuator_gainprm[actuator, 0])
    if (int(model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_BODY)
            or int(model.actuator_trnid[actuator, 0]) != body
            or int(model.actuator_gaintype[actuator]) != int(mujoco.mjtGain.mjGAIN_FIXED)
            or int(model.actuator_biastype[actuator]) != int(mujoco.mjtBias.mjBIAS_NONE)
            or int(model.actuator_dyntype[actuator]) != int(mujoco.mjtDyn.mjDYN_NONE)
            or not model.actuator_ctrllimited[actuator]
            or not np.array_equal(model.actuator_ctrlrange[actuator], [0., 1.])
            or not np.array_equal(model.actuator_gear[actuator], [1., 0., 0., 0., 0., 0.])
            or not math.isfinite(gain) or gain <= 0
            or (model.actuator_forcelimited[actuator] and not (
                model.actuator_forcerange[actuator, 0] <= 0 and model.actuator_forcerange[actuator, 1] >= gain))):
        raise ValueError("suction needs its declared finite, unbiased native body actuator")
    disabled = int(model.opt.disableflags)
    if (disabled & (int(mujoco.mjtDisableBit.mjDSBL_ACTUATION) | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
                    | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT))
            or int(getattr(model.opt, "disableactuator", 0)) & (1 << int(model.actuator_group[actuator]))):
        raise ValueError("suction contact and actuation must be enabled")
    control, force = float(data.ctrl[actuator]), float(data.actuator_force[actuator])
    if not math.isfinite(control) or not math.isfinite(force):
        raise ValueError("suction control/force is nonfinite")
    if control <= 0 or force <= 0:
        return SuctionSupport((), frozenset())
    aliases: dict[int, list[str]] = {}
    for object_id, body_id in getattr(env, "_obj_body_ids", {}).items():
        body_id = _index(body_id, model.nbody)
        root = int(model.body_weldid[body_id])
        if (root == 0 or model.body_mocapid[root] >= 0 or int(model.body_jntnum[root]) != 1
                or int(model.jnt_type[int(model.body_jntadr[root])]) != int(mujoco.mjtJoint.mjJNT_FREE)):
            continue
        aliases.setdefault(root, []).append(str(object_id))
    supported = set()
    pairs = set()
    for contact in data.contact[:int(data.ncon)]:
        # Native adhesion ignores flex contacts. Their missing rigid geom ID
        # is -1, which must not become NumPy's last-geom alias.
        a, b = int(contact.geom1), int(contact.geom2)
        if not (0 <= a < model.ngeom and 0 <= b < model.ngeom):
            continue
        if int(contact.efc_address) < 0 or not math.isfinite(float(contact.dist)) or float(contact.dist) > 1e-9:
            continue
        for cup, other in ((a, b), (b, a)):
            if cup not in geoms:
                continue
            root = int(model.body_weldid[int(model.geom_bodyid[other])])
            if root in aliases:
                supported.add(root)
                pairs.add((cup, other))
    objects = tuple((name, root) for root in sorted(supported) for name in sorted(aliases[root]))
    return SuctionSupport(objects, frozenset(pairs))


def suction_supported_free_bodies(env: Any) -> dict[str, int]:
    return dict(suction_support(env).objects)


def suction_supports_contact(env: Any, robot_geom: int, scene_geom: int) -> bool:
    return (int(robot_geom), int(scene_geom)) in suction_support(env).cup_object_pairs

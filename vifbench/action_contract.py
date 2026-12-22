"""Versioned public action semantics, shared by recordings and policy tools.

Two uniform contracts cover the benchmark:
- Tabletop (14 subfamilies): world-frame translation delta (norm_cap 0.05 m,
  windup 0.10 m), world-frame left-composed rotation delta (norm_cap 0.25 rad,
  windup 0.50 rad), and desired tool state a[6] in [-1, +1] (-1 open, +1 closed;
  explicitly declared inert for touch_in_order). Plant-side conversion (binary
  threshold, robosuite finger slew, or continuous opening) runs inside each
  Tabletop environment.
- Furniture (8 subfamilies): world-frame translation delta (norm_cap 0.05 m, no
  windup guard), world-frame left-composed rotation delta (norm_cap 0.25 rad;
  active in paper_cut, explicitly declared inert in bookcase_shelves,
  box_modules, desk_lamp), and tool latch at +-0.5 (active in bookcase_shelves,
  box_modules, paper_cut; explicitly declared inert in desk_lamp).
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

NATIVE_ID = "native_panda_world_setpoint_v1"
MEMORY_ID = "native_public_command_memory_v1"
PANDA_TOUCH_ID = "panda_world_setpoint_touch_v1"
PANDA_GRIPPER_ID = "panda_world_setpoint_incremental_gripper_v1"
PANDA_MEMORY_ID = "panda_public_command_memory_v1"
BLOCK_BUILD_ID = "block_build_world_setpoint_v1"
BLOCK_BUILD_MEMORY_ID = "block_build_public_command_memory_v1"
FURNITURE_ID = "furniture_world_setpoint_v1"

TABLETOP_TRANS_CAP_M = 0.05
TABLETOP_ROT_CAP_RAD = 0.25
TABLETOP_TRANS_WINDUP_M = 0.10
TABLETOP_ROT_WINDUP_RAD = 0.50

FURNITURE_TRANS_CAP_M = 0.05
FURNITURE_ROT_CAP_RAD = 0.25

_TABLETOP_IDS = (NATIVE_ID, PANDA_TOUCH_ID, PANDA_GRIPPER_ID, BLOCK_BUILD_ID)
_VALID_IDS = (*_TABLETOP_IDS, FURNITURE_ID)


def _materialize(value: Any) -> Any:
    # Runner observations are recursively frozen MappingProxyTypes, which
    # cannot be deep-copied. Do not retain a caller-owned nested mapping.
    if isinstance(value, Mapping):
        return {k: _materialize(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_materialize(v) for v in value]
    return copy.deepcopy(value)


def native_contract(
    *,
    translation_step: float = TABLETOP_TRANS_CAP_M,
    rotation_step: float = TABLETOP_ROT_CAP_RAD,
    translation_windup: float = TABLETOP_TRANS_WINDUP_M,
    rotation_windup: float = TABLETOP_ROT_WINDUP_RAD,
    auxiliary: str = "fingers",
) -> dict[str, Any]:
    """Uniform Tabletop contract for NativePandaPlant families (desired tool state)."""
    contract = {
        "id": NATIVE_ID,
        "schema": 1,
        "contract_group": "tabletop",
        "translation": {
            "frame": "world",
            "integration": "setpoint_delta",
            "norm_cap": float(translation_step),
            "measured_windup": float(translation_windup),
        },
        "rotation": {
            "frame": "world",
            "composition": "left",
            "representation": "rotvec",
            "norm_cap": float(rotation_step),
            "measured_windup": float(rotation_windup),
        },
        "auxiliary": {
            "kind": auxiliary,
            "semantics": "desired_state",
            "close_above": 0.0,
            "range": [-1.0, 1.0],
            "reset_on": False,
            "inert": False,
        },
        "state": {"position": "measured_world", "quaternion": "wxyz"},
        "command_memory": MEMORY_ID,
        "control_dt": 0.05,
        "native_dt": 0.002,
        "events": {
            "clock": "episode_seconds",
            "sampling": "native_contact",
            "position": "measured_tool_world",
        },
    }
    return validate_contract(contract)


def panda_contract(*, fingers: bool = False, gripper_step: float = 0.2) -> dict[str, Any]:
    """Uniform Tabletop contract for robosuite Panda families (touch_in_order, organize)."""
    c = native_contract(
        translation_step=TABLETOP_TRANS_CAP_M,
        rotation_step=TABLETOP_ROT_CAP_RAD,
        translation_windup=TABLETOP_TRANS_WINDUP_M,
        rotation_windup=TABLETOP_ROT_WINDUP_RAD,
        auxiliary="fingers",
    )
    c.update(
        id=PANDA_GRIPPER_ID if fingers else PANDA_TOUCH_ID,
        command_memory=PANDA_MEMORY_ID,
    )
    c["auxiliary"] = (
        {
            "kind": "robosuite_slew_fingers",
            "semantics": "desired_state",
            "step": float(gripper_step),
            "integration": "clip(current_action+[-1,+1]*clip(desired-u,-step,+step),-1,+1)",
            "range": [-1.0, 1.0],
            "inert": False,
        }
        if fingers
        else {
            "kind": "inert",
            "semantics": "inert",
            "training_label": "zero",
            "public_effect": "ignored",
            "inert": True,
        }
    )
    c["events"]["sampling"] = "control_physics_contact" if fingers else "native_touch_substeps"
    c["events"].update(
        position="cached_tool_world",
        pose_sampling="existing_cached_derived_arrays",
        timeline_field="physical_event_sequence",
    )
    return validate_contract(c)


def block_build_contract() -> dict[str, Any]:
    """Uniform Tabletop contract for block_build (continuous desired finger target)."""
    contract = {
        "id": BLOCK_BUILD_ID,
        "schema": 1,
        "contract_group": "tabletop",
        "translation": {
            "frame": "world",
            "integration": "setpoint_delta",
            "norm_cap": TABLETOP_TRANS_CAP_M,
            "measured_windup": TABLETOP_TRANS_WINDUP_M,
        },
        "rotation": {
            "frame": "world",
            "composition": "left",
            "representation": "rotvec",
            "norm_cap": TABLETOP_ROT_CAP_RAD,
            "measured_windup": TABLETOP_ROT_WINDUP_RAD,
        },
        "auxiliary": {
            "kind": "continuous_fingers",
            "semantics": "desired_state",
            "range": [-1.0, 1.0],
            "inert": False,
        },
        "state": {"position": "measured_world", "quaternion": "wxyz"},
        "command_memory": BLOCK_BUILD_MEMORY_ID,
        "control_dt": 0.05,
        "native_dt": 0.002,
    }
    return validate_contract(contract)


def furniture_contract(
    *,
    rotation: bool = False,
    auxiliary: str = "suction",
    integration: str = "setpoint_delta",
) -> dict[str, Any]:
    """Uniform Furniture action contract shared by bookcase, box, paper_cut, and desk_lamp."""
    if integration not in ("setpoint_delta", "measured_delta"):
        raise ValueError(f"unsupported furniture translation integration: {integration!r}")
    if auxiliary == "inert":
        aux: dict[str, Any] = {
            "kind": "inert",
            "semantics": "inert",
            "public_effect": "ignored",
            "inert": True,
        }
    elif auxiliary in ("suction", "fingers"):
        aux = {
            "kind": auxiliary,
            "semantics": "latch",
            "on_above": 0.5,
            "off_below": -0.5,
            "neutral": "hold",
            "reset_on": False,
            "inert": False,
        }
    else:
        raise ValueError(f"unsupported furniture auxiliary kind: {auxiliary!r}")
    contract = {
        "id": FURNITURE_ID,
        "schema": 1,
        "contract_group": "furniture",
        "translation": {
            "frame": "world",
            "integration": integration,
            "norm_cap": FURNITURE_TRANS_CAP_M,
        },
        "rotation": {
            "frame": "world",
            "composition": "left",
            "representation": "rotvec",
            "norm_cap": FURNITURE_ROT_CAP_RAD,
            "inert": not bool(rotation),
        },
        "auxiliary": aux,
        "state": {"position": "measured_world", "quaternion": "wxyz"},
        "control_dt": 0.05,
    }
    return validate_contract(contract)


def family_action_contract(family: str) -> dict[str, Any]:
    """Canonical action contract for any benchmark family."""
    key = str(family)
    if key in ("pour_manner", "coloring", "wandwork", "train_cargo", "jump_start", "switchboard"):
        return native_contract(auxiliary="fingers")
    if key == "organize":
        return panda_contract(fingers=True)
    if key == "touch_in_order":
        return panda_contract(fingers=False)
    if key == "block_build":
        return block_build_contract()
    if key == "paper_cut":
        return furniture_contract(rotation=True, auxiliary="suction")
    if key == "bookcase_shelves":
        return furniture_contract(rotation=False, auxiliary="suction")
    if key == "box_modules":
        return furniture_contract(rotation=False, auxiliary="fingers")
    if key == "desk_lamp":
        return furniture_contract(rotation=False, auxiliary="inert", integration="measured_delta")
    raise ValueError(f"no action contract for family {family!r}")


def idle_tool_command(env: Any) -> float:
    """Return the a[6] value that holds the environment's current tool state during zero-delta padding."""
    if hasattr(env, "_native_aux_on"):
        return 1.0 if env._native_aux_on else -1.0
    if hasattr(env, "_gripper_model") and env._gripper_model is not None:
        if hasattr(env, "_pose_hold_active") and env._pose_hold_active():
            return 0.0
        return float(np.asarray(env._gripper_model.current_action, dtype=float)[-1])
    if hasattr(env, "grip"):
        return float(env.grip)
    if hasattr(env, "_gripper_command"):
        return float(env._gripper_command)
    if hasattr(env, "_suction_command"):
        return float(env._suction_command)
    if hasattr(env, "_grip_command"):
        return float(env._grip_command)
    return 0.0


def validate_contract(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    c = _materialize(value)
    if not isinstance(c, dict) or c.get("id") not in _VALID_IDS or c.get("schema") != 1:
        raise ValueError("unsupported explicit action contract")
    cid = c["id"]
    if cid == FURNITURE_ID:
        if c.get("contract_group") != "furniture":
            raise ValueError("furniture contract requires contract_group='furniture'")
        trans = c.get("translation")
        rot = c.get("rotation")
        if (
            not isinstance(trans, dict)
            or set(trans) != {"frame", "integration", "norm_cap"}
            or trans.get("frame") != "world"
            or trans.get("integration") not in ("setpoint_delta", "measured_delta")
            or trans.get("norm_cap") != FURNITURE_TRANS_CAP_M
        ):
            raise ValueError("unsupported furniture translation action semantics")
        if (
            not isinstance(rot, dict)
            or rot.get("frame") != "world"
            or rot.get("composition") != "left"
            or rot.get("representation") != "rotvec"
            or rot.get("norm_cap") != FURNITURE_ROT_CAP_RAD
            or type(rot.get("inert")) is not bool
        ):
            raise ValueError("unsupported furniture rotation action semantics")
        if c.get("state") != {"position": "measured_world", "quaternion": "wxyz"} or c.get("control_dt") != 0.05:
            raise ValueError("unsupported furniture state/period semantics")
        aux = c.get("auxiliary")
        if not isinstance(aux, dict):
            raise ValueError("unsupported furniture auxiliary semantics")
        if aux.get("kind") == "inert":
            expected_aux = {"kind": "inert", "semantics": "inert", "public_effect": "ignored", "inert": True}
        elif aux.get("kind") in ("suction", "fingers"):
            expected_aux = {
                "kind": aux["kind"],
                "semantics": "latch",
                "on_above": 0.5,
                "off_below": -0.5,
                "neutral": "hold",
                "reset_on": False,
                "inert": False,
            }
        else:
            raise ValueError("unsupported furniture auxiliary semantics")
        if aux != expected_aux:
            raise ValueError("unsupported furniture auxiliary semantics")
        return c

    if c.get("contract_group") != "tabletop":
        raise ValueError("tabletop contract requires contract_group='tabletop'")
    panda = cid in (PANDA_TOUCH_ID, PANDA_GRIPPER_ID)
    block = cid == BLOCK_BUILD_ID
    expected_memory = (
        BLOCK_BUILD_MEMORY_ID if block else PANDA_MEMORY_ID if panda else MEMORY_ID
    )
    if c.get("command_memory") != expected_memory:
        raise ValueError("native action contract requires explicit initial public command memory")
    expected: dict[str, dict[str, Any]] = {
        "translation": {"frame": "world", "integration": "setpoint_delta"},
        "rotation": {"frame": "world", "composition": "left", "representation": "rotvec"},
        "state": {"position": "measured_world", "quaternion": "wxyz"},
    }
    if not block:
        expected["events"] = {
            "clock": "episode_seconds",
            "sampling": (
                ("native_touch_substeps" if cid == PANDA_TOUCH_ID else "control_physics_contact")
                if panda
                else "native_contact"
            ),
            "position": "cached_tool_world" if panda else "measured_tool_world",
        }
    for section, fields in expected.items():
        if not isinstance(c.get(section), dict) or any(c[section].get(k) != v for k, v in fields.items()):
            raise ValueError(f"unsupported {section} action semantics")
    for section in ("translation", "rotation"):
        for name in ("norm_cap", "measured_windup"):
            v = c[section].get(name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"invalid {section}.{name}")
    if c.get("control_dt") != 0.05 or c.get("native_dt") != 0.002:
        raise ValueError("unsupported native/public sampling periods")
    a = c.get("auxiliary", {})
    if panda:
        if (
            c["events"].get("pose_sampling") != "existing_cached_derived_arrays"
            or c["events"].get("timeline_field") != "physical_event_sequence"
        ):
            raise ValueError("Panda event stream/pose provenance missing")
        expected_aux = (
            {
                "kind": "inert",
                "semantics": "inert",
                "training_label": "zero",
                "public_effect": "ignored",
                "inert": True,
            }
            if cid == PANDA_TOUCH_ID
            else {
                "kind": "robosuite_slew_fingers",
                "semantics": "desired_state",
                "step": 0.2,
                "integration": "clip(current_action+[-1,+1]*clip(desired-u,-step,+step),-1,+1)",
                "range": [-1.0, 1.0],
                "inert": False,
            }
        )
        if (
            a != expected_aux
            or c["translation"]
            != {
                "frame": "world",
                "integration": "setpoint_delta",
                "norm_cap": TABLETOP_TRANS_CAP_M,
                "measured_windup": TABLETOP_TRANS_WINDUP_M,
            }
            or c["rotation"]
            != {
                "frame": "world",
                "composition": "left",
                "representation": "rotvec",
                "norm_cap": TABLETOP_ROT_CAP_RAD,
                "measured_windup": TABLETOP_ROT_WINDUP_RAD,
            }
        ):
            raise ValueError("unsupported planned Panda action semantics")
        return c
    if block:
        expected_aux = {
            "kind": "continuous_fingers",
            "semantics": "desired_state",
            "range": [-1.0, 1.0],
            "inert": False,
        }
        if (
            a != expected_aux
            or c["translation"]
            != {
                "frame": "world",
                "integration": "setpoint_delta",
                "norm_cap": TABLETOP_TRANS_CAP_M,
                "measured_windup": TABLETOP_TRANS_WINDUP_M,
            }
            or c["rotation"]
            != {
                "frame": "world",
                "composition": "left",
                "representation": "rotvec",
                "norm_cap": TABLETOP_ROT_CAP_RAD,
                "measured_windup": TABLETOP_ROT_WINDUP_RAD,
            }
        ):
            raise ValueError("unsupported block_build action semantics")
        return c
    kind = a.get("kind")
    if kind not in ("adhesion", "fingers") or a != {
        "kind": kind,
        "semantics": "desired_state",
        "close_above": 0.0,
        "range": [-1.0, 1.0],
        "reset_on": False,
        "inert": False,
    }:
        raise ValueError("unsupported native auxiliary semantics")
    return c


def require_same_contract(expected: Any, actual: Any) -> dict[str, Any] | None:
    left, right = validate_contract(expected), validate_contract(actual)
    if left != right:
        raise ValueError("action contract mismatch: recording/cache/checkpoint/environment must agree")
    return left


def validate_command_memory(value: Any, contract: Any) -> dict[str, Any] | None:
    c = validate_contract(contract)
    if c is None:
        if value is not None:
            raise ValueError("native command memory requires an explicit action contract")
        return None
    if c["id"] == FURNITURE_ID:
        return None if value is None else _materialize(value)
    memory = _materialize(value)
    cid = c["id"]
    panda = cid in (PANDA_TOUCH_ID, PANDA_GRIPPER_ID)
    block = cid == BLOCK_BUILD_ID
    expected_schema = BLOCK_BUILD_MEMORY_ID if block else PANDA_MEMORY_ID if panda else MEMORY_ID
    if (
        not isinstance(memory, dict)
        or memory.get("schema") != expected_schema
        or (cid == NATIVE_ID and type(memory.get("auxiliary_on")) is not bool)
    ):
        raise ValueError("native recording/observation needs initial public command memory")
    p = np.asarray(memory.get("position"), np.float64)
    R = np.asarray(memory.get("rotation"), np.float64)
    if (
        p.shape != (3,)
        or R.shape != (3, 3)
        or not np.isfinite(p).all()
        or not np.isfinite(R).all()
        or not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-7)
        or abs(np.linalg.det(R) - 1.0) > 1e-7
    ):
        raise ValueError("invalid public command-memory pose")
    if panda:
        result = {"schema": PANDA_MEMORY_ID, "position": p.tolist(), "rotation": R.tolist()}
        if cid == PANDA_GRIPPER_ID:
            target = np.asarray(memory.get("gripper_current_action"), np.float64)
            if (
                target.shape != (2,)
                or not np.isfinite(target).all()
                or np.any(np.abs(target) > 1.0)
                or abs(float(target.sum())) > 1e-8
            ):
                raise ValueError("Panda finger memory needs the actual accumulated two-motor target")
            result["gripper_current_action"] = target.tolist()
        return result
    if block:
        g = memory.get("gripper")
        if isinstance(g, bool) or not isinstance(g, (int, float)) or not np.isfinite(g) or abs(float(g)) > 1.0:
            raise ValueError("block_build command memory needs finite gripper in [-1, 1]")
        return {"schema": BLOCK_BUILD_MEMORY_ID, "position": p.tolist(), "rotation": R.tolist(), "gripper": float(g)}
    return {
        "schema": MEMORY_ID,
        "position": p.tolist(),
        "rotation": R.tolist(),
        "auxiliary_on": memory["auxiliary_on"],
    }


def native_recording_path(sidecar_path: Any, sidecar: Any) -> Path:
    """One source for replay admission and training; no alternate native NPZ."""
    if validate_contract(sidecar.get("action_contract")) is None:
        raise ValueError("native recording path requires an explicit action contract")
    path = Path(sidecar_path)
    declared = sidecar.get("npz", {}).get("file")
    if not isinstance(declared, str) or (path.parent / declared).resolve() != path.with_suffix(".npz").resolve():
        raise ValueError("native NPZ must be the declared same-stem recording used by replay")
    return path.parent / declared


def recording_source_hashes(sidecar_path: Any, sidecar: Any) -> dict[str, str]:
    path = Path(sidecar_path)
    npz = native_recording_path(path, sidecar)
    actual = json.loads(path.read_text())
    if {k: v for k, v in actual.items() if k != "_path"} != {k: v for k, v in sidecar.items() if k != "_path"}:
        raise ValueError("native sidecar changed after metadata loading")
    return {
        "sidecar": hashlib.sha256(path.read_bytes()).hexdigest(),
        "npz": hashlib.sha256(npz.read_bytes()).hexdigest(),
    }


def native_cache_files(directory: Any) -> dict[str, str | None]:
    root = Path(directory)
    return {
        name: (
            None
            if name == "demo_feats.f16" and not (root / name).is_file()
            else hashlib.sha256((root / name).read_bytes()).hexdigest()
        )
        for name in (
            "index.npz",
            "stats.json",
            "episodes.json",
            "feats.identity.json",
            "feats.f16",
            "text_tokens.f16",
            "text_mask.npy",
            "texts.json",
            "subsets.json",
            "demo_feats.f16",
            "demo_valid.npy",
        )
    }


def require_native_cache_complete(directory: Any, contract: Any) -> None:
    root = Path(directory)
    try:
        marker = json.loads((root / "native_cache_complete.json").read_text())
    except (OSError, ValueError) as error:
        raise ValueError("native feature cache is incomplete; rerun precompute") from error
    if marker.get("schema") != "native_action_cache_complete_v1":
        raise ValueError("unsupported native cache completion manifest")
    require_same_contract(contract, marker.get("action_contract"))
    if marker.get("files") != native_cache_files(root):
        raise ValueError("native feature cache changed after completion")
    feature_identity = json.loads((root / "feats.identity.json").read_text())
    if (
        feature_identity.get("pipeline", {}).get("action_contract.py")
        != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("native cache action semantics implementation changed; recompute cache")


def clamp_norm(vector: Any, cap: float) -> np.ndarray:
    vector = np.asarray(vector, np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("nonfinite action/setpoint")
    length = float(np.linalg.norm(vector))
    return vector * (cap / length) if length > cap else vector.copy()


def integrate_position(position: Any, delta: Any, measured: Any, contract: Any) -> np.ndarray:
    c = validate_contract(contract)
    if c is None:
        raise ValueError("native position integration requires an explicit contract")
    law = c["translation"]
    measured = np.asarray(measured, np.float64)
    if law["integration"] == "measured_delta":
        return measured + clamp_norm(delta, law["norm_cap"])
    proposed = np.asarray(position, np.float64) + clamp_norm(delta, law["norm_cap"])
    windup = law.get("measured_windup")
    if windup is None:
        return proposed
    return measured + clamp_norm(proposed - measured, windup)


def integrate_rotation(rotation: Any, delta: Any, measured: Any, contract: Any) -> np.ndarray:
    c = validate_contract(contract)
    if c is None:
        raise ValueError("native rotation integration requires an explicit contract")
    law = c["rotation"]
    if law.get("inert"):
        return np.asarray(rotation, np.float64).copy()
    proposed = Rotation.from_rotvec(clamp_norm(delta, law["norm_cap"])).as_matrix() @ np.asarray(rotation, np.float64)
    windup = law.get("measured_windup")
    if windup is None:
        return proposed
    measured = np.asarray(measured, np.float64)
    error = Rotation.from_matrix(proposed @ measured.T).as_rotvec()
    if np.linalg.norm(error) > windup:
        proposed = Rotation.from_rotvec(clamp_norm(error, windup)).as_matrix() @ measured
    return proposed


def auxiliary_intent(actions: Any, contract: Any, initial_memory: Any = None) -> np.ndarray:
    """Post-action tool target under the active contract.

    This is a command feature/label, never a physical ownership event.
    """
    c = validate_contract(contract)
    values = np.asarray(actions, np.float64)
    if values.ndim == 2:
        values = values[:, 6]
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("invalid auxiliary action series")
    if c is None:
        return np.where(values > 0.0, 1.0, -1.0).astype(np.float32)
    cid = c["id"]
    if cid == PANDA_TOUCH_ID:
        validate_command_memory(initial_memory, c)
        return np.zeros(len(values), np.float32)
    if cid == PANDA_GRIPPER_ID:
        mem = validate_command_memory(initial_memory, c)
        step = float(c["auxiliary"]["step"])
        u = float(mem["gripper_current_action"][1])
        out = np.empty(len(values), np.float32)
        for i, value in enumerate(values):
            desired = float(np.clip(value, -1.0, 1.0))
            u = float(np.clip(u + np.clip(desired - u, -step, step), -1.0, 1.0))
            out[i] = u
        return out
    if cid == BLOCK_BUILD_ID:
        validate_command_memory(initial_memory, c)
        return np.clip(values, -1.0, 1.0).astype(np.float32)
    if cid == FURNITURE_ID:
        if c["auxiliary"].get("inert"):
            return np.zeros(len(values), np.float32)
        law = c["auxiliary"]
        on = bool(initial_memory.get("auxiliary_on", False)) if isinstance(initial_memory, Mapping) else False
        out = np.empty(len(values), np.float32)
        for i, value in enumerate(values):
            if value > law["on_above"]:
                on = True
            elif value < law["off_below"]:
                on = False
            out[i] = 1.0 if on else -1.0
        return out
    # NATIVE_ID: unified Tabletop desired binary tool state (> 0 closed, <= 0 open)
    validate_command_memory(initial_memory, c)
    return np.where(values > 0.0, 1.0, -1.0).astype(np.float32)


def commanded_finger_targets(actions: Any, contract: Any, initial_memory: Any) -> np.ndarray:
    """N+1 two-motor finger targets [-u, +u] slewing toward desired a[6] by at most step."""
    c = validate_contract(contract)
    if c is None or c["id"] != PANDA_GRIPPER_ID:
        raise ValueError("Panda slew fingers contract required")
    a = np.asarray(actions, np.float64)
    if a.ndim != 2 or a.shape[1] != 7 or not np.isfinite(a).all():
        raise ValueError("invalid seven-dimensional actions")
    step = float(c["auxiliary"]["step"])
    result = np.empty((len(a) + 1, 2), dtype=np.float64)
    result[0] = validate_command_memory(initial_memory, c)["gripper_current_action"]
    for i, value in enumerate(a[:, 6]):
        u = float(result[i, 1])
        desired = float(np.clip(value, -1.0, 1.0))
        u_next = float(np.clip(u + np.clip(desired - u, -step, step), -1.0, 1.0))
        result[i + 1] = (-u_next, u_next)
    return result


def public_auxiliary_command(predicted: float, contract: Any) -> float:
    if not np.isfinite(predicted):
        raise ValueError("nonfinite auxiliary prediction")
    c = validate_contract(contract)
    if c is None or c["id"] == NATIVE_ID:
        return 1.0 if predicted > 0.0 else -1.0
    if c["id"] == PANDA_TOUCH_ID or c["auxiliary"].get("inert"):
        return 0.0
    if c["id"] in (PANDA_GRIPPER_ID, BLOCK_BUILD_ID):
        return float(np.clip(predicted, -1.0, 1.0))
    # FURNITURE_ID latch
    law = c["auxiliary"]
    return 1.0 if predicted > law["on_above"] else -1.0 if predicted < law["off_below"] else 0.0


def auxiliary_loss_mode(contract: Any) -> str:
    c = validate_contract(contract)
    if c is None:
        return "binary"
    if c["id"] == PANDA_TOUCH_ID or c["auxiliary"].get("inert"):
        return "unused"
    if c["id"] in (PANDA_GRIPPER_ID, BLOCK_BUILD_ID):
        return "desired_state"
    return "binary"


def future_auxiliary_labels(labels: Any, t: int, steps: Any, contract: Any) -> np.ndarray:
    validate_contract(contract)
    values = np.asarray(labels)
    indices = t + np.asarray(steps) - 1
    return values[np.minimum(indices, len(values) - 1)].copy()


def require_auxiliary_loss_mode(mode: str | None, contract: Any) -> str:
    expected = auxiliary_loss_mode(contract)
    if (mode if mode is not None else "binary") != expected:
        raise ValueError("checkpoint auxiliary loss mode does not match its action contract")
    return expected


def recorded_event_sequence(sidecar: Mapping[str, Any]) -> list[Any]:
    c = validate_contract(sidecar.get("action_contract"))
    field = "physical_event_sequence" if c is not None and c["id"] in (PANDA_TOUCH_ID, PANDA_GRIPPER_ID) else "event_sequence"
    events = sidecar.get(field)
    if not isinstance(events, (list, tuple)):
        raise ValueError("recording lacks its declared physical event sequence")
    return _materialize(events)


def validate_replay_state(value: Any, contract: Any) -> dict[str, Any]:
    c = validate_contract(contract)
    if c is None:
        raise ValueError("terminal replay state requires an explicit action contract")
    v = _materialize(value)
    if not isinstance(v, dict):
        raise ValueError("missing terminal replay state")
    state = np.asarray(v.get("state"), np.float32)
    if state.shape != (9,) or not np.isfinite(state).all():
        raise ValueError("invalid terminal control state")
    for key in ("native_time", "episode_time"):
        if isinstance(v.get(key), bool) or not isinstance(v.get(key), (float, int)) or not np.isfinite(v[key]) or v[key] < 0.0:
            raise ValueError("invalid terminal replay clock")
    return {
        "state": state.tolist(),
        "command_memory": validate_command_memory(v.get("command_memory"), c),
        "native_time": float(v["native_time"]),
        "episode_time": float(v["episode_time"]),
    }


def commanded_positions(states: Any, actions: Any, contract: Any, initial_memory: Any = None) -> np.ndarray:
    """N+1 integrated setpoints from N pre-action measured observations."""
    c = validate_contract(contract)
    s, a = np.asarray(states, np.float64), np.asarray(actions, np.float64)
    if s.ndim != 2 or s.shape[1] < 3 or a.shape != (len(s), 7) or not len(s):
        raise ValueError("expected N pre-action states and N seven-dimensional actions")
    out = np.empty((len(s) + 1, 3))
    if c is not None and c["translation"]["integration"] == "measured_delta":
        mem = validate_command_memory(initial_memory, c)
        out[0] = s[0, :3] if mem is None else mem["position"]
        for i in range(len(a)):
            out[i + 1] = integrate_position(s[i, :3], a[i, :3], s[i, :3], c)
        return out
    out[0] = validate_command_memory(initial_memory, c)["position"]
    for i in range(len(a)):
        out[i + 1] = integrate_position(out[i], a[i, :3], s[i, :3], c)
    return out


def commanded_rotations(states: Any, actions: Any, contract: Any, initial_memory: Any = None) -> np.ndarray:
    """N pre-action commanded frames; float32 observations imply reconstruction error."""
    c = validate_contract(contract)
    s, a = np.asarray(states, np.float64), np.asarray(actions, np.float64)
    if s.ndim != 2 or s.shape[1] < 7 or a.shape != (len(s), 7) or not len(s):
        raise ValueError("expected N pre-action states and N seven-dimensional actions")
    q = s[:, 3:7]
    measured = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    out = np.empty((len(s), 3, 3))
    out[0] = validate_command_memory(initial_memory, c)["rotation"]
    for i in range(1, len(s)):
        out[i] = integrate_rotation(out[i - 1], a[i - 1, 3:6], measured[i - 1], c)
    return out


def native_event_targets(timestamps: Any, states: Any, events: Any, contract: Any) -> dict[str, Any]:
    """Align actual native transitions by time, without gripper-flip pairing.

    A next-event head sees the first event strictly after its pre-action time.
    Ties retain append order. The complete timeline and containing-action groups
    preserve events that this single-head target cannot represent separately.
    """
    c = validate_contract(contract)
    if c is None:
        raise ValueError("native event alignment requires an explicit contract")
    ts, s = np.asarray(timestamps, np.float64), np.asarray(states, np.float64)
    if ts.ndim != 1 or len(ts) != len(s) or not len(ts) or not np.isfinite(ts).all() or not np.isfinite(s[:, :3]).all():
        raise ValueError("invalid native pre-action timestamps/states")
    dt, native_dt = c["control_dt"], c["native_dt"]
    if abs(ts[0]) > 1e-8 or not np.allclose(np.diff(ts), dt, rtol=0, atol=1e-8):
        raise ValueError("native timestamps must be episode-relative pre-action 20 Hz samples")
    if not isinstance(events, (list, tuple)):
        raise ValueError("native recording needs an explicitly recorded event timeline")
    timeline = []
    for order, source in enumerate(events):
        if not isinstance(source, Mapping):
            raise ValueError("invalid native event mapping")
        kinds = ("touch",) if c["id"] == PANDA_TOUCH_ID else ("pick", "place")
        if source.get("kind") not in kinds:
            continue
        if (
            c["id"] == PANDA_GRIPPER_ID
            and source.get("success") is False
            and not (source.get("kind") == "place" and source.get("released") is True)
        ):
            continue  # The unchanged full sidecar retains failed attempts.
        event = copy.deepcopy(source)
        t = event.get("t")
        point = np.asarray(event.get("tool_position"), np.float64)
        if (
            isinstance(t, bool)
            or not isinstance(t, (int, float))
            or not np.isfinite(t)
            or t < -1e-9
            or t > ts[-1] + dt + 1e-8
            or abs(t / native_dt - round(t / native_dt)) > 1e-5
            or point.shape != (3,)
            or not np.isfinite(point).all()
        ):
            raise ValueError("native ownership event needs an actual 2 ms time and measured tool_position")
        if c["id"] != NATIVE_ID:
            native = event.get("native_time")
            epoch = event.get("native_time_epoch")
            if (
                any(isinstance(v, bool) or not isinstance(v, (float, int)) or not np.isfinite(v) for v in (native, epoch))
                or abs(native - epoch - t) > 1e-8
            ):
                raise ValueError("Panda physical event needs a consistent reset-fixed native epoch")
            if c["id"] == PANDA_GRIPPER_ID and abs(t / dt - round(t / dt)) > 1e-7:
                raise ValueError("Panda finger events are control-rate observations, not2ms contacts")
            if timeline and abs(epoch - timeline[0]["native_time_epoch"]) > 1e-9:
                raise ValueError("Panda physical event native epoch changed")
        index = event.get("event_index")
        if isinstance(index, bool) or not isinstance(index, int) or index != order:
            raise ValueError("native event_index must preserve the full append order")
        identity = event.get("part_id") if c["id"] == PANDA_TOUCH_ID else event.get("obj_id")
        if (c["id"] != PANDA_TOUCH_ID or identity is not None) and (not isinstance(identity, str) or not identity):
            raise ValueError("every native ownership event requires object identity")
        event["containing_action"] = -1 if t <= 1e-9 else int((round(t / native_dt) - 1) // round(dt / native_dt))
        timeline.append(event)
    if any(a["t"] > b["t"] + 1e-9 for a, b in zip(timeline, timeline[1:])):
        raise ValueError("native event append times must be monotone")
    labels = ["end"] * len(ts)
    positions = np.repeat(s[-1:, :3], len(ts), axis=0).astype(np.float32)
    source_indices = np.full(len(ts), -1, np.int64)
    for frame, t in enumerate(ts):
        event = next((e for e in timeline if e["t"] > t + 1e-9), None)
        if event is None:
            continue
        loc = event.get("cell") or event.get("slot") or event.get("obj_id") or event.get("part_id")
        if c["id"] == PANDA_TOUCH_ID and loc is None:
            loc = "unassigned_contact"
        if loc is None:
            raise ValueError("native ownership event requires object identity")
        labels[frame] = f"{event['kind']}:{loc}"
        positions[frame] = event["tool_position"]
        source_indices[frame] = event["event_index"]
    represented = set(source_indices[source_indices >= 0].tolist())
    groups: dict[str, list[int]] = {}
    for e in timeline:
        groups.setdefault(str(e["containing_action"]), []).append(e["event_index"])
    return {
        "labels": labels,
        "positions": positions,
        "source_indices": source_indices,
        "timeline": timeline,
        "containing_action_groups": groups,
        "single_head_unrepresented_event_indices": [e["event_index"] for e in timeline if e["event_index"] not in represented],
    }


def physical_event_progress(timestamps: Any, events: Any) -> tuple[np.ndarray, np.ndarray]:
    """Pre-action event count and elapsed controls since the actual event clock."""
    ts = np.asarray(timestamps, np.float64)
    times = np.array([e["t"] for e in events], np.float64)
    if not np.isfinite(ts).all() or not np.isfinite(times).all() or np.any(np.diff(times) < 0.0):
        raise ValueError("invalid physical event clocks")
    count = np.searchsorted(times, ts + 1e-9, side="right")
    since = np.array([(t - times[n - 1]) / 0.05 if n else t / 0.05 for t, n in zip(ts, count)], np.float64)
    return count.astype(np.float32), np.maximum(since, 0).astype(np.float32)


def require_panda_execution_mode(contract: Any, event_mode: Any, *, serving: bool = False) -> None:
    """Touch admits dense offline actions, without inventing hold completion."""
    c = validate_contract(contract)
    if c is None or c["id"] != PANDA_TOUCH_ID:
        return
    if serving:
        raise ValueError("planned Touch policy serving lacks a hold/completion contract; recorded public-action replay remains supported")
    if event_mode not in (False, 0, None):
        raise ValueError("planned Touch event heads lack a hold/completion contract; dense offline training requires --event 0")

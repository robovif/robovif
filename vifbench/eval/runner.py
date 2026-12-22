"""Rollout, matched-test_case, and cell-level policy evaluation."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import math
import multiprocessing
import os
import pickle
import random
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, is_dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from vifbench.core.axes import Cell
from vifbench.core.test_case import TestCase
from vifbench.eval.instruction_cache import (
    INSTRUCTION_CACHE_DIR_ENV,
    cache_entry_dir,
    instruction_cache_key,
    load_cached_instruction,
    resolve_instruction_cache_dir,
    save_cached_instruction,
)
from vifbench.core.failure_provenance import failure_provenance
from vifbench.core.oracle import (
    OracleIncompletableError,
    PhysicalActionIncompletableError,
)
from vifbench.core.instruction import Instruction
from vifbench.proprioception import with_full_state
from vifbench.core.scene import canonical_json
from vifbench.envs.contact_mode import ContactMode, PolicyPhysicsError
from vifbench.envs.robot import LazyFrame, RobotTabletopEnv
from vifbench.envs.robot_suction import RobotSuctionEnv
from vifbench.envs.robot_stylus import RobotStylusEnv
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory
from vifbench.eval.family_registry import generate_touch_mainline as generate_touch_test_case
from vifbench.families.touch_in_order import (
    TouchInOrderEvaluator,
    TouchInOrderOracle,
    materialize_instruction as materialize_touch_instruction,
)
from vifbench.families.touch_in_order.evaluator import Evaluation

from .api import policy_protocol
from .margins import task_margins


RESULTS_SCHEMA = "vifbench.policy_eval.v3"
ROLLOUT_RESULTS_SCHEMA = "vifbench.policy_rollout.v3"
_LABEL = re.compile(r"^[A-Za-z0-9_.-]+$")
_WORKER_BATCH_QUEUE: Any | None = None
_WORKER_BATCH_RESPONSE_QUEUE: Any | None = None
_WORKER_BATCH_RESPONSE_INDEX: int | None = None

STATUS_OK = "ok"
STATUS_FAILED_INVALID = "failed_invalid"
STATUS_POLICY_ERROR = "policy_error"
STATUS_TRANSPORT_ERROR = "transport_error"
STATUS_TRANSPORT_TIMEOUT = "transport_timeout"
STATUS_SERVER_CONTRACT_ERROR = "server_contract_error"
STATUS_ACTION_INVALID = "action_invalid"
STATUS_SIM_UNSTABLE = "sim_unstable"
STATUS_PHYSICS_INVALID = "physics_invalid"
STATUS_RENDER_ERROR = "render_error"
STATUS_BUDGET_EXHAUSTED = "budget_exhausted"
STATUS_EVALUATOR_ERROR = "evaluator_error"
STATUS_WORKER_CRASH = "worker_crash"
STATUS_ORACLE_INCOMPLETABLE = "oracle_incompletable"
FAILURE_STATUSES = (
    STATUS_FAILED_INVALID,
    STATUS_POLICY_ERROR,
    STATUS_TRANSPORT_ERROR,
    STATUS_TRANSPORT_TIMEOUT,
    STATUS_SERVER_CONTRACT_ERROR,
    STATUS_ACTION_INVALID,
    STATUS_PHYSICS_INVALID,
    STATUS_SIM_UNSTABLE,
    STATUS_RENDER_ERROR,
    STATUS_BUDGET_EXHAUSTED,
    STATUS_EVALUATOR_ERROR,
    STATUS_WORKER_CRASH,
    STATUS_ORACLE_INCOMPLETABLE,
)
INFRA_FAILURE_STATUSES = (
    STATUS_FAILED_INVALID,
    STATUS_POLICY_ERROR,
    STATUS_TRANSPORT_ERROR,
    STATUS_TRANSPORT_TIMEOUT,
    STATUS_SERVER_CONTRACT_ERROR,
    STATUS_SIM_UNSTABLE,
    STATUS_RENDER_ERROR,
    STATUS_EVALUATOR_ERROR,
    STATUS_WORKER_CRASH,
)
FORCED_FAILURE_STATUSES = {
    STATUS_ACTION_INVALID,
    STATUS_PHYSICS_INVALID,
}
# Reaching the horizon is an ordinary judgement boundary.  Keep the
# termination status in run_info, independently of the evaluator's outcome.
SCORABLE_END_STATUSES = {STATUS_OK, STATUS_BUDGET_EXHAUSTED}
SCORING_PROTOCOL = "settled_final_state_v1"
RENDER_TIMEOUT_ENV = "VIFBENCH_RENDER_TIMEOUT_SECONDS"
DEFAULT_RENDER_TIMEOUT_SECONDS = 1200.0
ROLLOUT_TIMEOUT_ENV = "VIFBENCH_ROLLOUT_TIMEOUT_SECONDS"
DEFAULT_ROLLOUT_TIMEOUT_SECONDS = 1800.0
# Family-aware per-rollout wall clock (used only when the env var is unset).
# The four furniture families run oracle budgets of 1329-3948 control steps
# (oracle_control_samples_x3, 2026-09-24 smoke test_cases) against the ~<=200
# of the tabletop families; at the measured policy-server rate (about 10
# 8-step /act chunks per minute on 2 CPU cores, plus ~1.9 s env stepping
# per chunk) a full 3948-step budget needs ~65 min, so the flat 1800 s
# default cut long furniture rollouts as policy_error (unscored) before
# their step budget could decide them. 10800 s leaves ~2.8x headroom over
# that and matches what the 2026-09-24 furniture evals set by hand.
# Difficulty rows (``box_modules_easy`` ...) resolve to their package family.
# Tabletop families keep DEFAULT_ROLLOUT_TIMEOUT_SECONDS.
FAMILY_ROLLOUT_TIMEOUT_SECONDS: dict[str, float] = {
    "jump_start": 10800.0,
    "bookcase_shelves": 10800.0,
    "box_modules": 10800.0,
    "paper_cut": 10800.0,
    "desk_lamp": 10800.0,
    "block_build": 10800.0,
}
PARALLEL_STARTUP_SLACK_SECONDS = 5.0


class _InvalidAction(RuntimeError):
    """An environment-rejected action (as opposed to a policy exception)."""

    vif_status = STATUS_ACTION_INVALID


class _StepBudgetExceeded(RuntimeError):
    vif_step_budget_exceeded = True
    vif_status = STATUS_BUDGET_EXHAUSTED


class _SimUnstable(RuntimeError):
    vif_status = STATUS_SIM_UNSTABLE


class _EvaluatorOutputInvalid(RuntimeError):
    vif_status = STATUS_EVALUATOR_ERROR


class _RenderFailure(RuntimeError):
    vif_status = STATUS_RENDER_ERROR


class _RenderTimeout(_RenderFailure):
    pass


class _PolicyFailure(RuntimeError):
    vif_status = STATUS_POLICY_ERROR


class _PolicyTimeout(_PolicyFailure):
    pass


class EvaluationConfigurationError(RuntimeError):
    """The requested evaluation execution mode cannot honor its contract."""


def _require_serial_main_thread() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise EvaluationConfigurationError(
            "serial evaluation with timeouts must run on the main thread; "
            "use the process-isolated parallel runner (workers=1 is supported)"
        )


@dataclass
class _RolloutJob:
    test_case: TestCase
    task_idx: int
    instruction: Instruction | Mapping[str, Any] | None
    policy: Any
    execution_backend: str
    root_seed: int | None
    rollout_seed: int
    run_signature: str
    effective_seed: int | None = None
    batch_mode: str = "test_case"
    render_instruction: bool = True
    use_batch_transport: bool = False
    instruction_cache_dir: str | None = None


@dataclass
class _RolloutResult:
    row: list[Evaluation]
    run_info: dict[str, Any]
    error: str | None = None
    traceback: str | None = None


def _margin_passes(margin: float, delta: float) -> bool:
    """Apply a calibrated margin gate without admitting exact ties at zero."""

    return margin > 0.0 if delta == 0.0 else margin >= delta


def _freeze(value: Any) -> Any:
    if isinstance(value, LazyFrame):
        # Immutable by construction; freezing it eagerly would force a render.
        return value
    if isinstance(value, np.ndarray):
        result = np.array(value, copy=True)
        result.setflags(write=False)
        return result
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return copy.deepcopy(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _exception_label(error: BaseException) -> str:
    message = str(error)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _status_from_exception(error: BaseException) -> str:
    status = getattr(error, "vif_status", None)
    if isinstance(status, str) and status in FAILURE_STATUSES:
        return status
    if isinstance(error, BrokenProcessPool):
        return STATUS_WORKER_CRASH
    raise TypeError(f"{type(error).__name__} is not a typed rollout failure")


def _is_typed_rollout_failure(error: BaseException) -> bool:
    try:
        _status_from_exception(error)
    except TypeError:
        return False
    return True


def _status_from_stop_reason(stop_reason: str) -> str:
    if stop_reason == "step_budget_exhausted":
        return STATUS_BUDGET_EXHAUSTED
    if stop_reason.startswith("invalid_action"):
        return STATUS_ACTION_INVALID
    if stop_reason == "oracle_incompletable":
        return STATUS_ORACLE_INCOMPLETABLE
    if stop_reason.startswith("rollout_exception"):
        return STATUS_POLICY_ERROR
    return STATUS_OK


def _normalize_run_info_status(info: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(info)
    raw_status = normalized.get("status")
    if isinstance(raw_status, str) and raw_status:
        status = raw_status
    else:
        status = _status_from_stop_reason(str(normalized.get("stop_reason", "")))
    normalized["status"] = status
    return normalized


def _failure_counts(run_info: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for info in run_info:
        status = str(_normalize_run_info_status(info)["status"])
        if status in SCORABLE_END_STATUSES:
            continue
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def _infra_failure_counts(run_info: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    failures = _failure_counts(run_info)
    return {
        status: count
        for status, count in failures.items()
        if status in INFRA_FAILURE_STATUSES
    }


def _merge_counts(values: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for counts in values:
        for key, value in counts.items():
            try:
                amount = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid failure count for {key!r}") from exc
            if amount:
                result[str(key)] = result.get(str(key), 0) + amount
    return dict(sorted(result.items()))


def _nonfinite_path(value: Any, path: str) -> str | None:
    if is_dataclass(value):
        return _nonfinite_path(asdict(value), path)
    # Only NaN marks simulator instability.  Infinities are legitimate
    # sentinels in family state (e.g. support_margin=-inf for an unsupported
    # block) and must not be reported as sim_unstable.
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            if np.issubdtype(value.dtype, np.integer):
                return None
            if np.isnan(value).any():
                bad = np.argwhere(np.isnan(value))
                suffix = "".join(f"[{int(index)}]" for index in bad[0]) if bad.size else ""
                return f"{path}{suffix}"
            return None
        if value.dtype == object:
            for index, item in enumerate(value.reshape(-1)):
                found = _nonfinite_path(item, f"{path}[{index}]")
                if found is not None:
                    return found
        return None
    if isinstance(value, np.generic):
        return _nonfinite_path(value.item(), path)
    if isinstance(value, (bool, np.bool_, str, bytes)) or value is None:
        return None
    if isinstance(value, (int, float)):
        return path if math.isnan(float(value)) else None
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = _nonfinite_path(item, f"{path}.{key}")
            if found is not None:
                return found
        return None
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _nonfinite_path(item, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    return None


def _require_finite_tree(value: Any, *, label: str) -> None:
    found = _nonfinite_path(value, label)
    if found is not None:
        raise _SimUnstable(f"{found} is NaN")


def _validate_evaluation(result: Evaluation, *, label: str) -> Evaluation:
    score = float(result.score)
    if not math.isfinite(score):
        raise _EvaluatorOutputInvalid(f"{label}.score is not finite")
    metrics = result.factor_metrics
    if not isinstance(metrics, Mapping):
        raise _EvaluatorOutputInvalid(f"{label}.factor_metrics must be a mapping")
    for key, value in metrics.items():
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise _EvaluatorOutputInvalid(
                f"{label}.factor_metrics[{key!r}] is not numeric"
            ) from exc
        if not math.isfinite(number):
            raise _EvaluatorOutputInvalid(
                f"{label}.factor_metrics[{key!r}] is not finite"
            )
    return result


def _failure_note(status: str) -> str:
    return {
        STATUS_ACTION_INVALID: "rollout terminated by invalid action",
        STATUS_PHYSICS_INVALID: "rollout terminated by invalid physical state",
        STATUS_BUDGET_EXHAUSTED: "rollout exhausted its step budget",
        STATUS_SIM_UNSTABLE: "rollout terminated by simulator instability",
        STATUS_RENDER_ERROR: "rollout failed during materialization/rendering",
        STATUS_TRANSPORT_TIMEOUT: "rollout terminated by policy transport timeout",
        STATUS_TRANSPORT_ERROR: "rollout terminated by policy transport error",
        STATUS_SERVER_CONTRACT_ERROR: "rollout terminated by server contract error",
        STATUS_EVALUATOR_ERROR: "rollout terminated by evaluator output error",
        STATUS_POLICY_ERROR: "rollout terminated by policy exception",
        STATUS_WORKER_CRASH: "rollout worker crashed",
    }.get(status, f"rollout terminated with status {status}")


def _instruction_view(
    instruction: Instruction | Mapping[str, Any], c: str
) -> dict[str, Any]:
    public = instruction.policy_view() if isinstance(instruction, Instruction) else instruction
    allowed = {"c", "videos", "images", "text"}
    unknown = set(public).difference(allowed)
    if unknown:
        raise ValueError(f"instruction view contains unknown/private keys: {sorted(unknown)}")
    if isinstance(instruction, Instruction):
        instruction.validate(c)
        public = instruction.policy_view()
    else:
        normalized = Instruction(
            videos=public.get("videos", []),
            images=public.get("images", []),
            text=public.get("text"),
        )
        normalized.validate(c)
        public = normalized.policy_view()
    return {
        "c": public.get("c"),
        "videos": [np.array(value, copy=True) for value in public.get("videos", ())],
        "images": [np.array(value, copy=True) for value in public.get("images", ())],
        "text": public.get("text"),
    }


# --------------------------------------------------------- difficulty rows
# A furniture family's easy variant is a second REGISTRY ROW pointing at the
# same family package, not a new package and not a cell dimension: the A x B
# taxonomy is untouched. The row resolves to (package family id, scene
# difficulty profile); the profile is handed to the generator as an
# argument so it survives demo recording's spawned workers.
FAMILY_DIFFICULTY_ROWS: dict[str, tuple[str, str]] = {
    "jump_start_hard": ("jump_start", "hard"),
    "box_modules_easy": ("box_modules", "easy"),
    "paper_cut_easy": ("paper_cut", "easy"),
    "desk_lamp_easy": ("desk_lamp", "easy"),
    # the HARD bookcase row: shelf-pin case, 4-5 boards
    "bookcase_hard": ("bookcase_shelves", "hard"),
    # coloring easy: 1-2 region goals; plain "coloring" stays the 4-region level
    "coloring_easy": ("coloring", "easy"),
}


def split_family_id(family: Any) -> tuple[str, str | None]:
    """Resolve declared difficulty rows; return other names unchanged."""

    return FAMILY_DIFFICULTY_ROWS.get(str(family), (str(family), None))


def _family_name(test_case: TestCase) -> str:
    return str(test_case.tasks[0].mission.get("family", "touch_in_order"))


def robot_env_class_for_family(
    family: str,
    end_effector: str | None = None,
) -> type[Any] | None:
    """Return the robot env class whose OSC capability gates raw policies."""

    family, _profile = split_family_id(family)
    if family == "jump_start":
        from vifbench.families.jump_start.environment import JumpStartEnv
        return JumpStartEnv
    if family == "switchboard":
        from vifbench.families.switchboard.runtime import SwitchboardEnv
        return SwitchboardEnv
    if family == "wandwork":
        from vifbench.families.wandwork.env import WandworkEnv
        return WandworkEnv
    if family == "pour_manner":
        from vifbench.families.pour_manner.env import PourMannerEnv
        return PourMannerEnv
    if family == "coloring":
        from vifbench.families.coloring.env import ColoringEnv

        return ColoringEnv
    if family in ("tv_channel", "tv_volume"):
        return RobotTabletopEnv
    if family == "touch_in_order":
        return RobotTabletopEnv
    if family == "winding_trace":
        return RobotStylusEnv
    if family == "organize":
        if end_effector not in (None, "gripper"):
            raise ValueError("organize supports only gripper")
        from vifbench.families.organize.env import OrganizeEnv
        return OrganizeEnv
    if family == "train_cargo":
        if end_effector not in (None, "gripper"):
            raise ValueError("train_cargo requires the Panda gripper")
        from vifbench.families.train_cargo.environment import TrainCargoEnv
        return TrainCargoEnv
    if family == "block_build":
        if end_effector not in (None, "gripper"):
            raise ValueError("settled block_build requires the Panda gripper")
        from vifbench.families.block_build.environment import BlockBuildEnv
        return BlockBuildEnv
    if family == "paper_cut":
        # v2: the room render is the family; its OSC arm execution_backend
        # (vifbench/envs/paper_cut_arm.py) replaces the tabletop suction env
        try:
            from vifbench.envs.paper_cut_arm import PaperCutArmEnv
        except ImportError:
            return None
        return PaperCutArmEnv
    if family == "fastener_press":
        from vifbench.envs.robot_driver import RobotDriverEnv

        return RobotDriverEnv
    if family == "cloth_fold":
        return None
    if family == "box_modules":
        from vifbench.envs.box_arm import BoxModulesArmEnv

        return BoxModulesArmEnv
    if family == "bookcase_shelves":
        from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv

        return BookcaseShelvesArmEnv
    if family == "desk_lamp":
        from vifbench.envs.lamp_ball import DeskLampBallEnv

        return DeskLampBallEnv
    raise ValueError(f"unknown benchmark family: {family!r}")


def require_osc_event_synthesis(
    family: str,
    end_effector: str | None = None,
) -> str:
    """Reject a raw policy unless its concrete env exposes honest events."""

    family, _profile = split_family_id(family)
    env_type = robot_env_class_for_family(family, end_effector)
    if env_type is None:
        raise ValueError(
            f"--policy pi05 is unavailable for {family}: no robot OSC environment"
        )
    if not bool(getattr(env_type, "supports_osc_event_synthesis", False)):
        raise ValueError(
            f"--policy pi05 is unavailable for {family}: {env_type.__name__} "
            "lacks OSC event synthesis"
        )
    supported_families = getattr(env_type, "osc_event_synthesis_families", None)
    if supported_families is not None and family not in supported_families:
        raise ValueError(
            f"--policy pi05 is unavailable for {family}: {env_type.__name__} "
            f"does not synthesize OSC events for {family}"
        )
    contract = getattr(env_type, "osc_event_synthesis_contract", None)
    if not isinstance(contract, str) or not contract:
        raise ValueError(
            f"--policy pi05 is unavailable for {family}: {env_type.__name__} "
            "has no named OSC event-synthesis contract"
        )
    return contract


def _require_calibrated_cloth(test_case: TestCase) -> None:
    if _family_name(test_case) != "cloth_fold":
        return
    from vifbench.families.cloth_fold import family_gate

    if not family_gate(test_case)["pass"]:
        raise ValueError(
            "cloth_fold evaluation requires an oracle-measured calibrated test_case; "
            "use generate_calibrated_test_case or run_cells"
        )


def _family_components(test_case: TestCase) -> tuple[Any, Any, Any]:
    family = _family_name(test_case)
    if family == "jump_start":
        from vifbench.families.jump_start import JumpStartOracle, JumpStartEvaluator, materialize_instruction
        return JumpStartOracle, JumpStartEvaluator, materialize_instruction
    if family == "switchboard":
        from vifbench.families.switchboard import SwitchboardOracle,SwitchboardEvaluator,materialize_instruction
        return SwitchboardOracle,SwitchboardEvaluator,materialize_instruction
    if family == "wandwork":
        from vifbench.families.wandwork import WandworkOracle, WandworkEvaluator, materialize_instruction
        return WandworkOracle, WandworkEvaluator, materialize_instruction
    if family == "pour_manner":
        from vifbench.families.pour_manner import PourMannerOracle, PourMannerEvaluator, materialize_instruction
        return PourMannerOracle, PourMannerEvaluator, materialize_instruction
    if family == "coloring":
        from vifbench.families.coloring import ColoringOracle, ColoringEvaluator, materialize_instruction

        return ColoringOracle, ColoringEvaluator, materialize_instruction
    if family in ("tv_channel", "tv_volume"):
        from vifbench.families.tv_remote import TVRemoteOracle, TVRemoteEvaluator, materialize_instruction

        return TVRemoteOracle, TVRemoteEvaluator, materialize_instruction
    if family == "touch_in_order":
        return TouchInOrderOracle, TouchInOrderEvaluator, materialize_touch_instruction
    if family == "organize":
        from vifbench.families.organize import (
            OrganizeEvaluator,
            OrganizeOracle,
            materialize_instruction,
        )

        return OrganizeOracle, OrganizeEvaluator, materialize_instruction
    if family == "winding_trace":
        from vifbench.families.winding_trace import (
            WindingTraceEvaluator,
            WindingTraceOracle,
            materialize_instruction,
        )

        return WindingTraceOracle, WindingTraceEvaluator, materialize_instruction
    if family == "fastener_press":
        from vifbench.families.fastener_pattern.press import (
            FastenerPressEvaluator,
            FastenerPressOracle,
            materialize_instruction,
        )

        return FastenerPressOracle, FastenerPressEvaluator, materialize_instruction
    if family == "train_cargo":
        from vifbench.families.train_cargo import TrainCargoOracle, TrainCargoEvaluator, materialize_instruction
        return TrainCargoOracle, TrainCargoEvaluator, materialize_instruction
    if family == "block_build":
        from vifbench.families.block_build import (
            BlockBuildEvaluator,
            BlockBuildOracle,
            materialize_instruction,
        )

        return BlockBuildOracle, BlockBuildEvaluator, materialize_instruction
    if family == "cloth_fold":
        from vifbench.families.cloth_fold import (
            ClothFoldEvaluator,
            ClothFoldOracle,
            materialize_instruction,
        )

        return ClothFoldOracle, ClothFoldEvaluator, materialize_instruction
    if family == "paper_cut":
        from vifbench.families.paper_cut import (
            PaperCutEvaluator,
            PaperCutOracle,
            materialize_instruction,
        )

        return PaperCutOracle, PaperCutEvaluator, materialize_instruction
    if family == "box_modules":
        from vifbench.families.box_modules import (
            BoxModulesEvaluator,
            BoxModulesOracle,
            materialize_instruction,
        )

        return BoxModulesOracle, BoxModulesEvaluator, materialize_instruction
    if family == "bookcase_shelves":
        from vifbench.families.bookcase_shelves import (
            BookcaseShelvesEvaluator,
            BookcaseShelvesOracle,
            materialize_instruction,
        )

        return BookcaseShelvesOracle, BookcaseShelvesEvaluator, materialize_instruction
    if family == "desk_lamp":
        from vifbench.families.desk_lamp import (
            DeskLampEvaluator,
            DeskLampOracle,
            materialize_instruction,
        )

        return DeskLampOracle, DeskLampEvaluator, materialize_instruction
    raise ValueError(f"unknown benchmark family: {family!r}")


def _env(execution_backend: str, test_case: TestCase | None = None) -> Any:
    # All oracle budget, recording and admission construction starts strict.
    env = _make_env(execution_backend, test_case)
    configure = getattr(env, "configure_contact_mode", None)
    if callable(configure):
        configure(ContactMode.STRICT)
    return env


def _make_env(execution_backend: str, test_case: TestCase | None = None) -> Any:
    if test_case is not None and _family_name(test_case) == "jump_start" and execution_backend != "robot":
        raise ValueError("jump_start requires native robot physics")
    if test_case is not None and _family_name(test_case) == "switchboard" and execution_backend != "robot":
        raise ValueError("switchboard requires native robot physics")
    if test_case is not None and _family_name(test_case) in ("coloring", "wandwork") and execution_backend != "robot":
        raise ValueError(f"{_family_name(test_case)} requires the physical robot execution backend")
    if test_case is not None and _family_name(test_case) == "pour_manner":
        if execution_backend != "robot":
            raise ValueError("pour_manner requires native robot execution")
        from vifbench.families.pour_manner.env import PourMannerEnv
        return PourMannerEnv(seed=test_case.test_scene.seed)
    if test_case is not None and _family_name(test_case) == "cloth_fold":
        if execution_backend != "spec":
            raise ValueError("cloth_fold Stage 1 supports only the MuJoCo spec execution_backend")
        from vifbench.envs.cloth import ClothFoldEnv

        return ClothFoldEnv()
    if test_case is not None and _family_name(test_case) == "box_modules":
        if execution_backend == "robot":
            from vifbench.envs.box_arm import BoxModulesArmEnv

            return BoxModulesArmEnv(seed=test_case.test_scene.seed)
    if test_case is not None and _family_name(test_case) == "bookcase_shelves":
        if execution_backend == "robot":
            from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv

            return BookcaseShelvesArmEnv(seed=test_case.test_scene.seed)
    if test_case is not None and _family_name(test_case) == "desk_lamp":
        if execution_backend == "spec":
            from vifbench.families.desk_lamp import LampSpecEnv

            return LampSpecEnv()
        if execution_backend == "robot":
            from vifbench.envs.lamp_ball import DeskLampBallEnv

            return DeskLampBallEnv(seed=test_case.test_scene.seed)
        raise ValueError("execution_backend must be 'spec' or 'robot'")
    if test_case is not None and _family_name(test_case) == "organize":
        if execution_backend != "robot":
            raise ValueError("settled organize requires robot execution")
        if str(test_case.test_scene.table.get("mode", "gripper")) != "gripper":
            raise ValueError("organize supports only gripper")
        from vifbench.families.organize.env import OrganizeEnv
        return OrganizeEnv(seed=test_case.test_scene.seed)
    if execution_backend == "spec":
        if test_case is not None and _family_name(test_case) in ("block_build", "train_cargo"):
            raise ValueError("block_build requires physical Panda execution")
        return SpecTabletopEnv()
    if execution_backend == "robot":
        # The physical env is seeded from the test_case's scene seed. Unseeded
        # construction left every rollout on the env default, so the physics
        # realization silently differed from every seeded diagnostic run --
        # a reproducibility gap flagged when route D2 was fixed and finally
        # bitten by block_build D9, whose shore re-pick is sensitive to the
        # physical arrangement.
        seed = test_case.test_scene.seed if test_case is not None else 0
        if test_case is not None:
            family = _family_name(test_case)
            env_type = robot_env_class_for_family(
                family,
                (
                    str(test_case.test_scene.table.get("mode", "gripper" if family in ("block_build", "train_cargo") else "suction"))
                    if family in ("organize", "block_build", "train_cargo")
                    else None
                ),
            )
            if env_type is None:
                raise ValueError(f"{family} has no robot environment")
            return env_type(seed=seed)
        return RobotTabletopEnv(seed=seed)
    raise ValueError("execution_backend must be 'spec' or 'robot'")


def _close(env: Any) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def _finalize_env_events(env: Any) -> None:
    finalize = getattr(env, "finalize_osc_events", None)
    if callable(finalize):
        finalize()


def _oracle_budget(
    test_case: TestCase,
    task_idx: int,
    execution_backend: str,
    *,
    control_rate: bool = False,
) -> tuple[int, str]:
    """Look up a published budget; never execute the instructed task to pick it.

    Published lengths are 20 Hz robot controls. The historical semantic/spec
    interfaces remain diagnostics and do not convert an action into seconds.
    """
    if control_rate and execution_backend != "robot":
        raise ValueError("control-rate policy budgets require the robot execution_backend")
    family = _family_name(test_case)
    mission_type = test_case.tasks[0].mission.get("mission_type")
    if any(str(task.mission.get("family", "touch_in_order")) != family
           or task.mission.get("mission_type") != mission_type for task in test_case.tasks):
        raise ValueError("siblings must share their published budget's family and mission type")
    if _family_name(test_case) == "wandwork":
        from vifbench.families.wandwork.generator import STEP_BUDGETS,BUDGET_CALIBRATED
        if not BUDGET_CALIBRATED:
            raise RuntimeError("no published step budget for wandwork")
        mission_type=test_case.tasks[task_idx].mission['mission_type']
        return STEP_BUDGETS[mission_type], "wandwork_mission_type_"+("3xp95" if BUDGET_CALIBRATED else "provisional")
    if _family_name(test_case) == "pour_manner":
        if mission_type != "pour_tea":
            raise RuntimeError("no published step budget for this pour mission type")
        from vifbench.families.pour_manner.protocol import STEP_BUDGET
        return STEP_BUDGET, "pour_tea_published_step_budget"
    if _family_name(test_case) == "coloring":
        if mission_type != "color_regions":
            raise RuntimeError("no published step budget for this coloring mission type")
        from vifbench.families.coloring.generator import STEP_BUDGET, BUDGET_CALIBRATED, step_budget as coloring_step_budget

        if test_case.tasks[task_idx].mission.get("level") == "easy":
            budget, calibrated = coloring_step_budget("easy")
            if not calibrated:
                raise RuntimeError("no published step budget for coloring easy")
            return budget, "mission_type_color_regions_easy_3xp95"
        if not BUDGET_CALIBRATED:
            raise RuntimeError("no published step budget for coloring")
        return STEP_BUDGET, "mission_type_color_regions_" + ("3xp95" if BUDGET_CALIBRATED else "provisional")
    if _family_name(test_case) == "jump_start":
        from vifbench.families.jump_start.budgets import step_budget
        level = test_case.tasks[task_idx].mission["mission_type"]
        return step_budget(level), f"published_fixed_jump_start_{level}"
    if _family_name(test_case) == "switchboard":
        from vifbench.families.switchboard.budgets import step_budget
        mission_type=test_case.tasks[0].mission['mission_type']
        return step_budget(mission_type), f"fixed_{mission_type}"
    if _family_name(test_case) == "organize":
        from vifbench.families.organize.budget import step_budget
        return step_budget(test_case.tasks[task_idx].mission["mission_type"]), "organize_frozen_mission_type_p95_x3"
    family = _family_name(test_case)
    mission_type = test_case.tasks[0].mission.get("mission_type")
    if ((family == "block_build" and mission_type in ("bridge", "castle"))
            or family == "train_cargo"):
        # Native getters authenticate source and runtime. Their measured
        # values must never be assigned to retired legacy block missions.
        if any(task.mission.get("family") != family
               or task.mission.get("mission_type") != mission_type
               for task in test_case.tasks):
            raise ValueError("siblings must share their published budget's mission type")
        if family == "train_cargo" and mission_type != "load":
            raise RuntimeError("no published step budget for this cargo mission type")
        package = ("vifbench.families.block_build.construction_budget" if family == "block_build"
                   else "vifbench.families.train_cargo.budget")
        import importlib
        try:
            provider = importlib.import_module(package)
        except ModuleNotFoundError as exc:
            if exc.name in (package, package.rsplit(".", 1)[0]):
                raise RuntimeError(f"no published step budget provider on this source: {package}") from exc
            raise
        value = provider.step_budget(mission_type) if family == "block_build" else provider.step_budget()
        if type(value) is not int or value < 300:
            raise RuntimeError(f"invalid published control-step budget from {package}")
        return value, f"native_source_bound_{family}/{mission_type}"
    from .budgets import published_step_budget

    return published_step_budget(test_case)


class _PolicyEnv:
    """Reset-hidden env proxy with a write budget and detached reads."""

    __slots__ = ("__env", "_budget", "_control_rate", "_native_clock0", "steps", "writes", "_physics_error")

    def __init__(self, env: Any, budget: int, *, control_rate: bool = False) -> None:
        object.__setattr__(self, "_PolicyEnv__env", env)
        object.__setattr__(self, "_budget", budget)
        object.__setattr__(self, "_control_rate", control_rate)
        object.__setattr__(self, "_native_clock0", None)
        object.__setattr__(self, "steps", 0)
        object.__setattr__(self, "_physics_error", None)
        object.__setattr__(self, "writes", 0)
        setter = getattr(env, "set_control_step_guard", None)
        if control_rate and callable(setter):
            object.__setattr__(self, "_native_clock0", float(env._sim_time))
            setter(self._before_native_control_step)

    @property
    def contact_mode(self):
        return getattr(self.__env, 'contact_mode', ContactMode.STRICT)

    def _consume(self) -> None:
        if self._physics_error is not None:
            raise self._physics_error
        self._sync_native_steps()
        if self.steps >= self._budget:
            raise _StepBudgetExceeded
        object.__setattr__(self, "writes", self.writes + 1)
        if self._native_clock0 is None:
            object.__setattr__(self, "steps", self.steps + 1)

    def _sync_native_steps(self) -> None:
        if self._native_clock0 is not None:
            object.__setattr__(self, "steps", round((float(self.__env._sim_time) - self._native_clock0) / .05))

    def _before_native_control_step(self) -> None:
        if self._physics_error is not None:
            raise self._physics_error
        self._sync_native_steps()
        if self.steps >= self._budget:
            raise _StepBudgetExceeded

    @property
    def control_steps_source(self) -> str:
        return ("native_20Hz_clock" if self._native_clock0 is not None
                else "attempted_public_environment_writes")

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if self._control_rate and (not isinstance(action, dict) or set(action) != {"osc"}):
            raise _InvalidAction("control-rate policies require one explicit OSC action per 20 Hz control step")
        self._consume()
        try:
            obs, done, info = self.__env.step(action)
        except (KeyError, TypeError, ValueError) as exc:
            raise _InvalidAction(f"{type(exc).__name__}: {exc}") from exc
        except PhysicalActionIncompletableError as exc:
            if getattr(exc, 'vif_status', None) == STATUS_PHYSICS_INVALID:
                error = PolicyPhysicsError(str(exc))
                object.__setattr__(self, "_physics_error", error)
                raise error from exc
            # The execution_backend's physical action bound (e.g. an OSC step that would
            # move the end effector beyond its per-step limit) was hit by a
            # policy command.  That is the policy's invalid action, never a
            # run-level crash and never an oracle incompletability.
            raise _InvalidAction(f"{type(exc).__name__}: {exc}") from exc
        finally:
            self._sync_native_steps()
        return copy.deepcopy(with_full_state(self.__env, obs)), bool(done), copy.deepcopy(info)

    def state(self) -> dict[str, Any]:
        if getattr(self.__env, "public_observation_only", False) or getattr(self.__env, "requires_control_tick_budget", False):
            return copy.deepcopy(with_full_state(self.__env, self.__env.policy_observation()))
        return copy.deepcopy(self.__env.state())

    def hold(self, duration: float) -> None:
        if self._control_rate:
            raise _InvalidAction("control-rate policies require one explicit OSC action per 20 Hz control step")
        if getattr(self.__env,'requires_control_tick_budget',False):
            if not math.isfinite(duration) or duration<0:
                raise _InvalidAction('hold duration must be finite and nonnegative')
            for _ in range(round(duration/self.__env.dt)):
                self.step({'osc':[0.]*7})
            return
        self._consume()
        hold = getattr(self.__env, "hold", None)
        if not callable(hold):
            raise _InvalidAction("environment does not support hold")
        try:
            hold(duration)
        except (TypeError, ValueError) as exc:
            raise _InvalidAction(f"{type(exc).__name__}: {exc}") from exc
        except PhysicalActionIncompletableError as exc:
            if getattr(exc, 'vif_status', None) == STATUS_PHYSICS_INVALID:
                error = PolicyPhysicsError(str(exc))
                object.__setattr__(self, "_physics_error", error)
                raise error from exc
            raise

    @property
    def trajectory(self) -> Trajectory:
        if getattr(self.__env,'requires_control_tick_budget',False):
            raw=self.__env.trajectory
            return Trajectory(actions=copy.deepcopy(raw.actions),times=copy.deepcopy(raw.times),
                              tool_xy=copy.deepcopy(raw.tool_xy))
        result = copy.deepcopy(self.__env.trajectory)
        if getattr(self.__env, "public_observation_only", False):
            result.tool_extra.pop("block_frames", None)
            result.tool_extra.pop("cargo_frames", None)
        return result


def _bind_reference(policy: Any, test_case: TestCase, task_idx: int, execution_backend: str) -> None:
    # Importing here avoids a runner/reference cycle.  Exact concrete types are
    # intentional: arbitrary policies cannot opt into private labels by adding
    # ``cheating=True`` or a similarly named hook.
    from .mllm_planner import MLLMPlannerCeilingPolicy
    from .reference import OracleAdapter, RandomTaskPolicy

    if type(policy) in (OracleAdapter, RandomTaskPolicy, MLLMPlannerCeilingPolicy):
        policy._bind_rollout(test_case, task_idx, execution_backend)


def _call_policy(
    callback: Callable[..., Any],
    *args: Any,
    classify_errors: bool,
) -> Any:
    try:
        return callback(*args)
    except OracleIncompletableError:
        raise
    except Exception as exc:
        if _is_typed_rollout_failure(exc):
            raise
        if not classify_errors:
            raise
        raise _PolicyFailure(f"{type(exc).__name__}: {exc}") from exc


def _rollout_task_id(test_case: TestCase, task_idx: int) -> str:
    return f"{test_case.tasks[0].cell.format()}:{test_case.uid}:{task_idx}"


def _set_policy_rollout_seed(
    policy: Any,
    rollout_seed: int,
    *,
    root_seed: int | None = None,
    task_id: str | None = None,
) -> None:
    setter = getattr(policy, "set_rollout_seed", None)
    if callable(setter):
        kwargs: dict[str, Any] = {}
        try:
            parameters = inspect.signature(setter).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "root_seed" in parameters:
            kwargs["root_seed"] = root_seed
        if "task_id" in parameters:
            kwargs["task_id"] = task_id
        setter(int(rollout_seed), **kwargs)


@contextmanager
def _seeded_rollout(rollout_seed: int) -> Any:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    random.seed(rollout_seed)
    np.random.seed(rollout_seed % (2**32))
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _execute_block_oracle_rollout(
    test_case: TestCase,
    task_idx: int,
    instruction: Instruction | Mapping[str, Any],
    policy: Any,
    execution_backend: str,
    rollout_setup: Callable[[int, Any], None] | None = None,
) -> tuple[
    Trajectory,
    dict[str, Any],
    dict[str, Any],
    OracleIncompletableError | None,
]:
    """Execute a trusted block_build or organize oracle on the real environment.

    OracleAdapter is a benchmark-owned cheating upper bound, not an untrusted
    policy. Running it through ``_PolicyEnv`` can hide family-environment
    coordination hooks and make the scored rollout differ from the direct
    oracle rollout used to derive its budget. This path retains those native
    hooks and reads the published deadline without a duplicate physics run.
    """

    test_case.validate()
    _require_calibrated_cloth(test_case)
    if not 0 <= task_idx < test_case.k:
        raise IndexError(f"task_idx {task_idx} outside [0, {test_case.k})")
    published_budget, published_source = _oracle_budget(test_case, task_idx, execution_backend)
    env = _env(execution_backend, test_case)
    try:
        first_obs = env.reset(test_case.test_scene)
        if _family_name(test_case)=='wandwork' and hasattr(env,'bind_task'):env.bind_task(test_case.tasks[task_idx])
        organize_budget = None
        if _family_name(test_case) in ('organize', 'wandwork', 'jump_start'):
            organize_budget, _ = _oracle_budget(test_case, task_idx, execution_backend,
                                                 control_rate=True)
            original_step = env.step

            def budgeted_step(action):
                if len(env.trajectory.actions) >= organize_budget:
                    raise OracleIncompletableError(f'{_family_name(test_case)} oracle exceeded its fixed mission-type budget')
                return original_step(action)

            env.step = budgeted_step
        if rollout_setup is not None:
            rollout_setup(task_idx, env)
        policy_input = MappingProxyType(
            {
                "instruction": _freeze(
                    _instruction_view(instruction, test_case.tasks[task_idx].cell.c)
                ),
                "test_obs": _freeze(first_obs),
                "scene_properties": _freeze({
                    key: test_case.test_scene.table[key]
                    for key in ("maneuver_vocabulary", "n_pillars", "outer_side_offset_mm", "mode", "mission_type", "clear_zone", "render_style")
                    if key in test_case.test_scene.table
                }),
                **({"family": _family_name(test_case)} if _family_name(test_case) in ("block_build", "train_cargo", "tv_channel", "tv_volume") else {}),
            }
        )
        _bind_reference(policy, test_case, task_idx, execution_backend)
        oracle_error: OracleIncompletableError | None = None
        oracle_action_count = None
        try:
            policy.plan(policy_input, env)
            oracle_action_count = len(env.trajectory.actions)
            if organize_budget is not None:
                # Judge result missions at the fixed horizon using the same
                # budgeted public actions after privileged planning finishes.
                while len(env.trajectory.actions) < organize_budget:
                    env.step({'osc': [0., 0., 0., 0., 0., 0., -1.]})
        except OracleIncompletableError as exc:
            oracle_error = exc
        except PhysicalActionIncompletableError as exc:
            if organize_budget is None:
                raise
            oracle_error = OracleIncompletableError(str(exc))
            oracle_error.__cause__ = exc
        if oracle_action_count is None:
            oracle_action_count = len(env.trajectory.actions)
        _finalize_env_events(env)
        trajectory = copy.deepcopy(env.trajectory)
        final_state = copy.deepcopy(env.state())
        action_count = len(trajectory.actions)
        if oracle_error is None and action_count <= 0:
            raise RuntimeError("oracle produced an empty trajectory")
        run_info = {
            "step_budget": published_budget,
            "budget_source": published_source,
            "budget_unit": "20Hz_control_steps",
            "execution_step_unit": ("20Hz_control_steps" if organize_budget is not None
                                    else "legacy_trajectory_actions"),
            "control_steps": action_count,
            "oracle_execution_steps": getattr(env, "execution_steps", None),
            "mission_type": test_case.tasks[task_idx].mission["mission_type"],
            "split": test_case.tasks[task_idx].instruction_spec.get("split"),
            "motion_audit": env.motion_audit() if hasattr(env, "motion_audit") else {},
            "contact_mode": (
                ContactMode.STRICT.value
                if callable(getattr(env, "configure_contact_mode", None))
                else "kinematic_no_contact_physics"
            ),
            "stop_reason": (
                "oracle_incompletable"
                if oracle_error is not None
                else "plan_returned"
            ),
            "status": (
                STATUS_ORACLE_INCOMPLETABLE
                if oracle_error is not None
                else STATUS_OK
            ),
        }
        if organize_budget is not None:
            run_info['oracle_actions'] = oracle_action_count
        if _family_name(test_case) == "coloring":
            budget, source = _oracle_budget(test_case, task_idx, execution_backend)
            run_info.update(step_budget=budget, budget_source=source)
        if oracle_error is not None:
            details = failure_provenance(oracle_error)
            if details is not None:
                run_info['failure_provenance'] = details
        run_info = _run_info_with_instruction_receipt(run_info, instruction)
        return trajectory, final_state, run_info, oracle_error
    finally:
        _close(env)


def _execute_rollout(
    test_case: TestCase,
    task_idx: int,
    instruction: Instruction | Mapping[str, Any],
    policy: Any,
    execution_backend: str,
    *,
    classify_policy_errors: bool = False,
) -> tuple[Trajectory, dict[str, Any], dict[str, Any]]:
    test_case.validate()
    _require_calibrated_cloth(test_case)
    if not 0 <= task_idx < test_case.k:
        raise IndexError(f"task_idx {task_idx} outside [0, {test_case.k})")
    from .reference import OracleAdapter
    if type(policy) is OracleAdapter and _family_name(test_case) in (
        "organize", "block_build", "train_cargo", "pour_manner", "coloring", "jump_start",
    ):
        trajectory, final_state, run_info, error = _execute_block_oracle_rollout(
            test_case, task_idx, instruction, policy, execution_backend)
        if error is not None:
            raise error
        return trajectory, final_state, run_info
    control_rate_budget = getattr(policy, "control_rate_budget", False)
    if not isinstance(control_rate_budget, bool):
        raise TypeError("policy.control_rate_budget must be bool")
    if control_rate_budget and execution_backend == "robot":
        family = _family_name(test_case)
        if family in ("organize", "block_build", "train_cargo"):
            require_osc_event_synthesis(
                family,
                str(test_case.test_scene.table.get("mode", "gripper" if family in ("block_build", "train_cargo") else "suction")),
            )
        else:
            require_osc_event_synthesis(family)
    budget, budget_source = _oracle_budget(
        test_case,
        task_idx,
        execution_backend,
        control_rate=control_rate_budget,
    )
    capacity = getattr(policy, "control_action_capacity", None)
    if capacity is not None:
        if not control_rate_budget or type(capacity) is not int or capacity <= 0:
            raise ValueError("control_action_capacity requires a positive integer control-rate capacity")
        if capacity < budget:
            raise ValueError(
                f"transport action capacity {capacity} shortens evaluator budget {budget}; "
                "refusing policy execution"
            )
    env = _env(execution_backend, test_case)
    from .reference import OracleAdapter, RandomTaskPolicy
    contact_mode = (ContactMode.STRICT if type(policy) in (OracleAdapter, RandomTaskPolicy)
                    else ContactMode.POLICY_EVALUATION)
    configure = getattr(env, "configure_contact_mode", None)
    has_contact_physics = callable(configure)
    if has_contact_physics:
        configure(contact_mode)
    try:
        first_obs = env.reset(test_case.test_scene)
        if _family_name(test_case)=='wandwork' and hasattr(env,'bind_task'):env.bind_task(test_case.tasks[task_idx])
        if control_rate_budget:
            observation = getattr(env, "policy_observation", None)
            if not callable(observation):
                raise RuntimeError(
                    "control-rate policy requires robot policy observations"
                )
            # Render policy frames only when the policy reads them: a chunked
            # policy consumes one frame per chunk, not one per control step.
            if hasattr(env, "lazy_policy_frames"):
                env.lazy_policy_frames = True
            first_obs = observation()
        # The policy sees full proprioception; the instruction stays pixels only.
        first_obs = with_full_state(env, first_obs)
        policy_input = MappingProxyType(
            {
                "instruction": _freeze(
                    _instruction_view(instruction, test_case.tasks[task_idx].cell.c)
                ),
                "test_obs": _freeze(first_obs),
                "scene_properties": _freeze({
                    key: test_case.test_scene.table[key]
                    for key in ("maneuver_vocabulary", "n_pillars", "outer_side_offset_mm", "mode", "mission_type", "clear_zone", "render_style")
                    if key in test_case.test_scene.table
                }),
                "family": _family_name(test_case),
            }
        )
        _bind_reference(policy, test_case, task_idx, execution_backend)
        protocol = policy_protocol(policy)
        proxy = _PolicyEnv(env, budget, control_rate=control_rate_budget)
        stop_reason = "plan_returned"
        status = STATUS_OK
        control_steps = 0
        policy_decisions = 0
        failure_type: str | None = None
        failure_message: str | None = None
        failure_details: dict[str, Any] | None = None
        try:
            if protocol == "plan":
                from .reference import OracleAdapter,RandomTaskPolicy
                if _family_name(test_case)=='switchboard' and type(policy) in (OracleAdapter,RandomTaskPolicy):
                    # Exact trusted type only. Arbitrary policies retain an OSC-only
                    # proxy, and both routes pay for every native control tick.
                    from vifbench.families.switchboard import SwitchboardOracle
                    oracle_index=task_idx
                    if type(policy) is RandomTaskPolicy:
                        oracle_index=int(policy._rng.integers(test_case.k))
                        policy.last_sampled_idx=oracle_index
                    env._oracle_control_budget=budget
                    try:SwitchboardOracle().run(env,test_case.tasks[oracle_index])
                    finally:
                        control_steps=len(env.actions)
                        object.__setattr__(proxy,'steps',control_steps)
                else:
                    try:
                        _call_policy(
                            policy.plan,
                            policy_input,
                            proxy,
                            classify_errors=classify_policy_errors,
                        )  # any fabricated return is ignored
                    finally:
                        # A policy cannot erase a physical refusal by catching
                        # it or replacing it with an unrelated exception.
                        if proxy._physics_error is not None:
                            raise proxy._physics_error
                    control_steps = proxy.steps
            else:
                _call_policy(
                    policy.reset,
                    policy_input,
                    classify_errors=classify_policy_errors,
                )
                obs: Any = first_obs
                stop_reason = "step_budget_exhausted"
                for decision in range(1, budget + 1):
                    policy_decisions = decision
                    action = _call_policy(
                        policy.act,
                        _freeze(obs),
                        classify_errors=classify_policy_errors,
                    )
                    if not isinstance(action, dict):
                        raise _PolicyFailure(
                            "policy.act(obs) must return an action dict"
                        )
                    action = copy.deepcopy(action)
                    signal_done = action.pop("done", False)
                    if not isinstance(signal_done, bool):
                        raise _PolicyFailure("action.done must be bool")
                    env_done = False
                    if action:
                        obs, env_done, _ = proxy.step(action)
                    elif control_rate_budget and not signal_done:
                        raise _InvalidAction("control-rate policies require an OSC action or done=True")
                    # A terminal signal alone does not write to the environment.
                    control_steps = proxy.steps
                    if env_done:
                        stop_reason = "env_done"
                        break
                    if signal_done:
                        stop_reason = "policy_done"
                        break
                    if control_rate_budget and proxy.steps >= budget:
                        break
                if stop_reason == "step_budget_exhausted":
                    status = STATUS_BUDGET_EXHAUSTED
        except _StepBudgetExceeded:
            control_steps = proxy.steps
            stop_reason = "step_budget_exhausted"
            status = STATUS_BUDGET_EXHAUSTED
            failure_type = _StepBudgetExceeded.__name__
            failure_message = _exception_label(
                _StepBudgetExceeded("step budget exceeded")
            )
        except (PolicyPhysicsError, _InvalidAction) as exc:
            control_steps = proxy.steps
            status = getattr(exc, "vif_status", STATUS_ACTION_INVALID)
            stop_reason = f"{'physics_invalid' if status == STATUS_PHYSICS_INVALID else 'invalid_action'}({exc})"
            failure_type = type(exc).__name__
            failure_message = _exception_label(exc)
            failure_details = failure_provenance(exc)

        policy_stop_reason = stop_reason
        admission = getattr(env, 'replay_admission_state', None)
        recorded_terminal = (copy.deepcopy(admission())
                             if status in SCORABLE_END_STATUSES and callable(admission)
                             and _family_name(test_case) in ('block_build', 'train_cargo') else None)
        recorded_action_count = len(getattr(env.trajectory, 'actions', []))
        if ((control_rate_budget or _family_name(test_case) in ('wandwork', 'block_build', 'train_cargo'))
                and status in (STATUS_OK, STATUS_BUDGET_EXHAUSTED)
                and failure_type in (None,_StepBudgetExceeded.__name__)):
            # A policy's early done/plan return ends its commands, not native
            # time. Zero deltas retain its last grip intent through the same
            # fixed horizon used by the trusted oracle.
            try:
                from vifbench.action_contract import idle_tool_command
                idle_action = [0.] * 6 + [idle_tool_command(env)]
                while proxy.steps<budget:proxy.step({'osc':idle_action})
                control_steps=proxy.steps
                if status != STATUS_BUDGET_EXHAUSTED:
                    status=STATUS_OK;stop_reason='fixed_horizon'
                    failure_type=failure_message=failure_details=None
            except _StepBudgetExceeded:
                control_steps = proxy.steps
                stop_reason = "step_budget_exhausted"
                status = STATUS_BUDGET_EXHAUSTED
                failure_type = _StepBudgetExceeded.__name__
                failure_message = _exception_label(_StepBudgetExceeded("step budget exceeded"))
                failure_details = None
            except (PhysicalActionIncompletableError,_InvalidAction) as exc:
                control_steps=proxy.steps;status=getattr(exc,"vif_status",STATUS_ACTION_INVALID)
                stop_reason=f"{'physics_invalid' if status == STATUS_PHYSICS_INVALID else 'invalid_action'}({exc})"
                failure_type=type(exc).__name__
                failure_message=_exception_label(exc);failure_details=failure_provenance(exc)

        if status != STATUS_PHYSICS_INVALID:
            try:
                _finalize_env_events(env)
            except PhysicalActionIncompletableError as exc:
                physical_status = getattr(exc, "vif_status", STATUS_ACTION_INVALID)
                if status in SCORABLE_END_STATUSES or physical_status == STATUS_PHYSICS_INVALID:
                    stop_reason = f"{'physics_invalid' if physical_status == STATUS_PHYSICS_INVALID else 'invalid_action'}({exc})"
                    status = physical_status
                    failure_type = type(exc).__name__
                    failure_message = _exception_label(exc)
                    failure_details = failure_provenance(exc)
        snapshot_error = None
        if status == STATUS_PHYSICS_INVALID:
            try:
                trajectory = copy.deepcopy(env.trajectory)
            except Exception as exc:
                # Some family trajectory properties serialize live sensors.
                # A diagnostic must not replace the already classified fault.
                trajectory = Trajectory()
                snapshot_error = _exception_label(exc)
            final_state = {"physics_valid": False}
        else:
            trajectory = copy.deepcopy(env.trajectory)
            final_state = copy.deepcopy(env.state())
        admission=getattr(env,'replay_admission_state',None)
        if status in SCORABLE_END_STATUSES and callable(admission):
            terminal = recorded_terminal if recorded_terminal is not None else admission()
            if terminal is not None:trajectory.replay_admission_state=copy.deepcopy(terminal)
            trajectory.replay_admission_actions=(recorded_action_count if recorded_terminal is not None else len(trajectory.actions))
        run_info = {
            "step_budget": budget,
            "budget_source": budget_source,
            "budget_unit": "20Hz_control_steps",
            "execution_step_unit": ("20Hz_control_steps" if control_rate_budget
                                    else "legacy_environment_writes"),
            "control_steps": control_steps,
            "control_steps_source": proxy.control_steps_source,
            "environment_write_attempts": proxy.writes,
            "policy_decisions": policy_decisions if protocol != "plan" else None,
            "stop_reason": stop_reason,
            "policy_stop_reason": policy_stop_reason,
            "status": status,
            "contact_mode": (
                contact_mode.value
                if has_contact_physics
                else "kinematic_no_contact_physics"
            ),
            "max_penetration_m": getattr(env, '_policy_max_penetration_m', None),
            "penetration_observation_complete": getattr(env, '_policy_penetration_complete', None),
        }
        if snapshot_error is not None:
            run_info["diagnostic_snapshot_error"] = snapshot_error
        if failure_type is not None:
            run_info["failure_type"] = failure_type
        if failure_message is not None:
            run_info["failure_message"] = failure_message
        if failure_details is not None:
            run_info['failure_provenance'] = failure_details
        run_info = _run_info_with_instruction_receipt(run_info, instruction)
        run_info = _run_info_with_policy_diagnostics(run_info, policy)
        return trajectory, final_state, run_info
    finally:
        _close(env)


def replay_recorded_wandwork_actions(test_case,task_idx,actions,*,expected_model_binding,on_reset=None,before_action=None):
    """Training-frame replay of exactly T retained public commands.

    This artifact-only entry point has no policy budget opt-out. Normal
    benchmark evaluation continues through run_rollout at the fixed horizon.
    """
    _require_serial_main_thread()
    if _family_name(test_case)!='wandwork':raise ValueError('recorded replay helper is restricted to wandwork')
    commands=np.asarray(actions,dtype=np.float32)
    if commands.ndim!=2 or commands.shape[1]!=7 or not len(commands) or not np.isfinite(commands).all():
        raise ValueError('recorded replay requires nonempty finite Nx7 commands')
    budget,_=_oracle_budget(test_case,task_idx,'robot',control_rate=True)
    if len(commands)>budget:raise ValueError('recorded commands exceed the published mission-type budget')
    env=_env('robot',test_case)
    try:
        first=env.reset(test_case.test_scene)
        env.bind_task(test_case.tasks[task_idx])
        actual={'model_xml_sha256':env.model_xml_sha256,'external_asset_sha256':dict(env.asset_bindings)}
        if actual!=expected_model_binding:raise ValueError('recorded replay model XML/assets differ')
        if on_reset is not None:on_reset(first)
        for action in commands:
            obs=env.policy_observation()
            if before_action is not None:before_action(obs)
            env.step({'osc':action.tolist()})
        _finalize_env_events(env)
        if len(env.trajectory.actions)!=len(commands):raise RuntimeError('recorded replay changed command count')
        trajectory=copy.deepcopy(env.trajectory);state=copy.deepcopy(env.state())
        trajectory.replay_admission_state=copy.deepcopy(env.replay_admission_state())
        _,evaluator,_=_family_components(test_case)
        return trajectory,state,_validate_evaluation(evaluator().score(trajectory,state,test_case.tasks[task_idx]),label='recorded wandwork replay')
    finally:_close(env)


def run_rollout(
    test_case: TestCase,
    task_idx: int,
    instruction: Instruction | Mapping[str, Any],
    policy: Any,
    execution_backend: str = "spec",
    *,
    rollout_seed: int = 0,
) -> tuple[Trajectory, dict[str, Any], Evaluation]:
    """Execute and diagonally score one policy rollout.

    Typed policy, transport, action, simulator, and timeout failures propagate
    to the caller. Invalid environment actions preserve the env-owned prefix
    but force evaluation failure. Budget exhaustion is judged by the evaluator.
    Evaluator and runner
    bugs also propagate instead of being converted into rollout scores.
    """

    _require_serial_main_thread()
    _begin_policy_rollout(policy)
    trajectory, final_state, run_info = _execute_rollout_timed(
        test_case,
        task_idx,
        instruction,
        policy,
        execution_backend,
        rollout_seed=rollout_seed,
        root_seed=None,
        classify_policy_errors=False,
    )
    if run_info.get('status') == STATUS_PHYSICS_INVALID:
        return trajectory, final_state, _protocol_outcome(test_case, test_case.tasks[task_idx], Evaluation(
            success=False, score=0., notes=_failure_note(STATUS_PHYSICS_INVALID),
            progress=_rollout_progress(test_case, trajectory, final_state, test_case.tasks[task_idx], run_info)))
    _require_finite_tree(trajectory, label="trajectory")
    _require_finite_tree(final_state, label="final_state")
    if run_info.get("status") == STATUS_FAILED_INVALID:
        return trajectory, final_state, Evaluation(success=False, score=0.0, notes="model identity invalid")
    _, evaluator_type, _ = _family_components(test_case)
    result = _validate_evaluation(
        _contact_evaluator(evaluator_type, run_info).score(
            trajectory, final_state, test_case.tasks[task_idx]
        ),
        label=f"task[{task_idx}]",
    )
    if str(run_info["status"]) in FORCED_FAILURE_STATUSES:
        result = replace(
            result,
            success=False,
            **_failed_progress(result, _family_name(test_case)),
            notes="; ".join(
                value
                for value in (
                    result.notes,
                    _failure_note(str(run_info["status"])),
                )
                if value
            ),
        )
    return trajectory, final_state, _protocol_outcome(test_case, test_case.tasks[task_idx], result, final_state, run_info)


def _instruction_signature(test_case: TestCase, task_idx: int) -> str:
    task = test_case.tasks[task_idx]
    return canonical_json(
        {
            "a": task.cell.a,
            "instruction_scenes": task.instruction_spec["instruction_scenes"],
            "scripts": task.instruction_spec["scripts"],
        }
    )


_INSTRUCTION_RECORDER_FIELDS = (
    "demo_robots", "demo_recorder_variants", "demo_recorder_options",
    "demo_execution_settings", "render_contracts", "sim_time_dilations",
    "sim_effective_durations", "sim_executed_touch_counts",
)


def _instruction_recorder_receipt(instruction: Instruction | Mapping[str, Any]) -> dict[str, Any] | None:
    meta = instruction.meta if isinstance(instruction, Instruction) else instruction.get("meta", {})
    if not isinstance(meta, Mapping) or not any(key in meta for key in _INSTRUCTION_RECORDER_FIELDS):
        return None
    return {"schema": "vifbench.instruction_recorder_receipt.v1",
            **{key: copy.deepcopy(meta[key]) for key in ("instruction_scene_uids", *_INSTRUCTION_RECORDER_FIELDS)
               if key in meta}}


def _run_info_with_instruction_receipt(info: Mapping[str, Any], instruction: Instruction | Mapping[str, Any]) -> dict[str, Any]:
    result = dict(info)
    receipt = _instruction_recorder_receipt(instruction)
    if receipt is not None:
        result["instruction_recorder_receipt"] = receipt
    return result


def _materialize_one_instruction(
    test_case: TestCase,
    task_idx: int,
    *,
    render: bool = True,
    instruction_cache_dir: str | Path | None = None,
) -> Instruction:
    cache_dir = resolve_instruction_cache_dir(instruction_cache_dir) if render else None
    if cache_dir is not None:
        cached = load_cached_instruction(cache_dir, test_case, task_idx)
        if cached is not None:
            return cached
    _, _, materialize = _family_components(test_case)
    task = test_case.tasks[task_idx]
    if render:
        source = materialize(task)
        videos = source.videos
        images = source.images
        meta = copy.deepcopy(source.meta)
    else:
        videos = []
        images = []
        meta = {}
        if task.cell.c != "c1_text":
            videos = [np.zeros((1, 1, 1, 3), dtype=np.uint8)]
    result = Instruction(
        videos=[np.array(video, copy=True) for video in videos],
        images=[np.array(image, copy=True) for image in images],
        text=(None if _family_name(test_case) in ("switchboard", "jump_start") and task.cell.c == "c2_video"
              else task.instruction_spec.get("text")),
        meta=meta,
        c=task.cell.c,
    )
    if cache_dir is not None:
        save_cached_instruction(cache_dir, test_case, task_idx, result)
    return result


def _materialize_instructions(
    test_case: TestCase,
    *,
    render: bool = True,
    instruction_cache_dir: str | Path | None = None,
) -> list[Instruction]:
    # Corrective tasks share the exact default video.  Reusing that render
    # materially reduces test time while retaining each task's own text.
    _, _, materialize = _family_components(test_case)
    rendered: dict[str, Instruction] = {}
    instructions: list[Instruction] = []
    for index, task in enumerate(test_case.tasks):
        signature = _instruction_signature(test_case, index)
        if render and signature not in rendered:
            instruction = _materialize_one_instruction_timed(
                test_case,
                index,
                render=True,
                instruction_cache_dir=instruction_cache_dir,
            )
            rendered[signature] = instruction
        if render:
            source = rendered[signature]
            videos, images = source.videos, source.images
            meta = copy.deepcopy(source.meta)
        else:
            videos = []
            images = []
            meta = {}
            if task.cell.c != "c1_text":
                videos = [np.zeros((1, 1, 1, 3), dtype=np.uint8)]
        text = (None if _family_name(test_case) in ("switchboard", "jump_start") and task.cell.c == "c2_video"
                else task.instruction_spec.get("text"))
        instruction_c = task.cell.c
        instructions.append(
            Instruction(
                videos=[np.array(video, copy=True) for video in videos],
                images=[np.array(image, copy=True) for image in images],
                text=text,
                meta=meta,
                c=instruction_c,
            )
        )
    return instructions


def _terminate_process_pool(executor: ProcessPoolExecutor) -> None:
    processes = getattr(executor, "_processes", None)
    if not isinstance(processes, dict):
        return
    # The manager thread can remove workers during concurrent teardown.
    processes = list(processes.values())
    call_queue = getattr(executor, "_call_queue", None)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5.0)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
    for process in processes:
        process.join(timeout=1.0)

    if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 10):
        # gh-94777: 3.10's manager joins the call-queue feeder after killing
        # workers, but its own reader keeps a full pipe writable forever.
        # Release it only after workers have exited and before shutdown joins
        # the manager. Limit this workaround to the observed 3.10 runtime;
        # do not race runtimes that include upstream handle cleanup.
        handles = [getattr(call_queue, "_reader", None)]
        if sys.platform == "win32":
            handles.append(getattr(call_queue, "_writer", None))
        for handle in handles:
            if handle is not None:
                try:
                    handle.close()
                except (AttributeError, OSError, ValueError):
                    pass  # Already closed by concurrent exceptional cleanup.


def _render_timeout_seconds() -> float:
    raw = os.environ.get(RENDER_TIMEOUT_ENV)
    if raw is None:
        return DEFAULT_RENDER_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{RENDER_TIMEOUT_ENV} must be a float") from exc
    if value <= 0.0:
        raise ValueError(f"{RENDER_TIMEOUT_ENV} must be positive")
    return value


def _default_rollout_timeout_seconds(family: Any = None) -> float:
    if family is None:
        return DEFAULT_ROLLOUT_TIMEOUT_SECONDS
    package, _profile = split_family_id(family)
    return FAMILY_ROLLOUT_TIMEOUT_SECONDS.get(
        package, DEFAULT_ROLLOUT_TIMEOUT_SECONDS
    )


def _rollout_timeout_seconds(family: Any = None) -> float:
    """Per-rollout wall clock: ``VIFBENCH_ROLLOUT_TIMEOUT_SECONDS`` when set
    (applies to every family), else the family's declared default
    (``FAMILY_ROLLOUT_TIMEOUT_SECONDS``), else 1800 s."""

    raw = os.environ.get(ROLLOUT_TIMEOUT_ENV)
    if raw is None:
        return _default_rollout_timeout_seconds(family)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{ROLLOUT_TIMEOUT_ENV} must be a float") from exc
    if value <= 0.0:
        raise ValueError(f"{ROLLOUT_TIMEOUT_ENV} must be positive")
    return value


def _parallel_outer_timeout_seconds(
    job_count: int,
    max_workers: int,
    families: Sequence[Any] = (),
) -> float:
    if job_count <= 0 or max_workers <= 0:
        return 0.0
    batches = max(1, math.ceil(job_count / max_workers))
    rollout = max(
        [_rollout_timeout_seconds(family) for family in families]
        or [_rollout_timeout_seconds()]
    )
    return (
        (_render_timeout_seconds() + rollout) * batches
        + PARALLEL_STARTUP_SLACK_SECONDS
    )


@contextmanager
def _alarm_timeout(
    seconds: float,
    error_factory: Callable[[], BaseException],
) -> Any:
    if (
        not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)

    def timeout_handler(_signum: int, _frame: Any) -> None:
        raise error_factory()

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def _run_with_timeout(
    seconds: float,
    error_factory: Callable[[], BaseException],
    callback: Callable[[], Any],
) -> Any:
    if (
        hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    ):
        with _alarm_timeout(seconds, error_factory):
            return callback()
    raise EvaluationConfigurationError(
        "serial evaluation with timeouts must run on the main thread; "
        "use the process-isolated parallel runner (workers=1 is supported)"
    )



def _materialize_pour_checked(test_case,task_idx,*,render,instruction_cache_dir=None):
    try:
        kwargs = {"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}
        return _materialize_one_instruction(
            test_case,
            task_idx,
            render=render,
            **kwargs,
        )
    except OracleIncompletableError as error:
        if _family_name(test_case) not in ("pour_manner","wandwork"):raise
        label="pour" if _family_name(test_case)=="pour_manner" else "wandwork"
        raise _RenderFailure(f"{label} instruction oracle failed: {error}") from error


def _materialize_one_instruction_timed(
    test_case: TestCase,
    task_idx: int,
    *,
    render: bool,
    instruction_cache_dir: str | Path | None = None,
) -> Instruction:
    timeout = _render_timeout_seconds()
    kwargs = {"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}
    return _run_with_timeout(
        timeout,
        lambda: _RenderTimeout(
            f"materialization timed out after {timeout:g}s"
        ),
        lambda: _materialize_pour_checked(
            test_case,
            task_idx,
            render=render,
            **kwargs,
        ),
    )


def _execute_rollout_timed(
    test_case: TestCase,
    task_idx: int,
    instruction: Instruction | Mapping[str, Any],
    policy: Any,
    execution_backend: str,
    *,
    rollout_seed: int,
    root_seed: int | None = None,
    classify_policy_errors: bool,
) -> tuple[Trajectory, dict[str, Any], dict[str, Any]]:
    timeout = _rollout_timeout_seconds(_family_name(test_case))
    _set_policy_rollout_seed(
        policy,
        rollout_seed,
        root_seed=root_seed,
        task_id=_rollout_task_id(test_case, task_idx),
    )

    def execute() -> tuple[Trajectory, dict[str, Any], dict[str, Any]]:
        with _seeded_rollout(rollout_seed):
            if _family_name(test_case)=="pour_manner":
                from .reference import OracleAdapter,RandomTaskPolicy
                if type(policy) in (OracleAdapter,RandomTaskPolicy):
                    trajectory,state,info,error=_execute_block_oracle_rollout(test_case,task_idx,instruction,policy,execution_backend)
                    if error is not None:raise error
                    return trajectory,state,info
            return _execute_rollout(
                test_case,
                task_idx,
                instruction,
                policy,
                execution_backend,
                classify_policy_errors=classify_policy_errors,
            )

    return _run_with_timeout(
        timeout,
        lambda: _PolicyTimeout(
            f"rollout execution timed out after {timeout:g}s"
        ),
        execute,
    )


def _score_executed_rollout(
    test_case: TestCase,
    trajectory: Trajectory,
    final_state: Mapping[str, Any],
    run_info: Mapping[str, Any],
) -> _RolloutResult:
    info = _normalize_run_info_status(run_info)
    if info['status'] == STATUS_PHYSICS_INVALID:
        return _RolloutResult(row=[_protocol_outcome(test_case, task, Evaluation(
                                      success=False, score=0., notes=_failure_note(STATUS_PHYSICS_INVALID),
                                      progress=_rollout_progress(test_case, trajectory, final_state, task, info)))
                                  for task in test_case.tasks], run_info=info)
    try:
        _require_finite_tree(trajectory, label="trajectory")
        _require_finite_tree(final_state, label="final_state")
        return _RolloutResult(
            row=_score_rollout_row(test_case, trajectory, final_state, info),
            run_info=info,
        )
    except _SimUnstable as exc:
        return _failed_rollout_result(test_case, exc, status=STATUS_SIM_UNSTABLE)
    except _EvaluatorOutputInvalid as exc:
        return _failed_rollout_result(test_case, exc, status=STATUS_EVALUATOR_ERROR)


def _failed_test_case_report(
    test_case: TestCase,
    error: BaseException,
    *,
    execution_backend: str,
    policy_name: str,
    cheating: bool,
    delta: float | None,
    status: str,
) -> dict[str, Any]:
    label = _exception_label(error)
    details = failure_provenance(error)
    rows = [
        [
            Evaluation(
                success=False,
                score=0.0,
                notes=f"test_case failed before rollout: {label}",
            )
            for _task in test_case.tasks
        ]
        for _task in test_case.tasks
    ]
    run_info = [
        {
            "step_budget": 0,
            "budget_source": "unavailable_after_test_case_failure",
            "control_steps": 0,
            "stop_reason": f"test_case_exception({label})",
            "status": status,
            "failure_type": type(error).__name__,
            "failure_message": label,
            **({'failure_provenance': details} if details is not None else {}),
        }
        for _task in test_case.tasks
    ]
    return _assemble_test_case_report(
        test_case,
        rows,
        run_info,
        execution_backend=execution_backend,
        policy_name=policy_name,
        cheating=cheating,
        delta=delta,
    )


def _contact_mode_from_run_info(run_info: Mapping[str, Any] | None) -> ContactMode | None:
    if run_info is None:
        return None
    raw = run_info.get("contact_mode", ContactMode.STRICT.value)
    if raw is None or raw == "kinematic_no_contact_physics":
        return None
    return ContactMode(raw)


def _contact_evaluator(evaluator_type, run_info):
    if getattr(evaluator_type, "supports_contact_mode", False):
        mode = _contact_mode_from_run_info(run_info)
        return evaluator_type(contact_mode=mode if mode is not None else ContactMode.STRICT)
    return evaluator_type()


def _score_rollout_row(
    test_case: TestCase,
    trajectory: Trajectory,
    final_state: Mapping[str, Any],
    run_info: Mapping[str, Any],
) -> list[Evaluation]:
    if run_info.get("status") == STATUS_FAILED_INVALID:
        return [Evaluation(success=False, score=0.0, notes="model identity invalid") for _ in test_case.tasks]
    _, evaluator_type, _ = _family_components(test_case)
    row = [
        _validate_evaluation(
            _contact_evaluator(evaluator_type, run_info).score(trajectory, final_state, task),
            label=f"task[{index}]",
        )
        for index, task in enumerate(test_case.tasks)
    ]
    status = str(_normalize_run_info_status(run_info)["status"])
    if status in FORCED_FAILURE_STATUSES:
        row = [
            replace(
                result,
                success=False,
                **_failed_progress(result, _family_name(test_case)),
                notes="; ".join(
                    value
                    for value in (
                        result.notes,
                        _failure_note(status),
                    )
                    if value
                ),
            )
            for result in row
        ]
    return [_protocol_outcome(test_case, task, result, final_state, run_info)
            for task, result in zip(test_case.tasks, row)]


def _failed_rollout_result(
    test_case: TestCase,
    error: BaseException,
    *,
    status: str | None = None,
) -> _RolloutResult:
    status = _status_from_exception(error) if status is None else status
    label = _exception_label(error)
    details = failure_provenance(error)
    traceback_text = traceback.format_exc()
    if traceback_text.strip() == "NoneType: None":
        traceback_text = None
    return _RolloutResult(
        row=[
            Evaluation(
                success=False,
                score=0.0,
                notes=f"rollout failed: {label}",
            )
            for _task in test_case.tasks
        ],
        run_info={
            "step_budget": 0,
            "budget_source": "unavailable_after_rollout_failure",
            "control_steps": 0,
            "stop_reason": f"rollout_exception({label})",
            "status": status,
            "failure_type": type(error).__name__,
            "failure_message": label,
            **({'failure_provenance': details} if details is not None else {}),
        },
        error=label,
        traceback=traceback_text,
    )


def _assemble_test_case_report(
    test_case: TestCase,
    rows: Sequence[Sequence[Evaluation]],
    run_info: Sequence[Mapping[str, Any]],
    *,
    execution_backend: str,
    policy_name: str,
    cheating: bool,
    delta: float | None,
    oracle_error_task_indices: Sequence[int] = (),
    capture_oracle_incompletable: bool = False,
) -> dict[str, Any]:
    matrix = [list(row) for row in rows]
    if len(matrix) != test_case.k or any(len(row) != test_case.k for row in matrix):
        raise ValueError("test_case report requires a complete K-by-K matrix")
    if len(run_info) != test_case.k:
        raise ValueError("test_case report requires one run_info row per task")
    normalized_run_info = [_normalize_run_info_status(value) for value in run_info]
    failures = _failure_counts(normalized_run_info)
    infra_failures = _infra_failure_counts(normalized_run_info)
    oracle_error_indices = list(oracle_error_task_indices)
    rollout_statuses = [str(info["status"]) for info in normalized_run_info]
    valid_indices = [
        index for index, status in enumerate(rollout_statuses)
        if status in SCORABLE_END_STATUSES
    ]
    valid_set = set(valid_indices)
    status_matrix = [
        [
            (
                rollout_statuses[row]
                if row not in valid_set
                else STATUS_OK
            )
            for column in range(test_case.k)
        ]
        for row in range(test_case.k)
    ]
    public_matrix = [
        [
            matrix[row][column]
            if row in valid_set
            else None
            for column in range(test_case.k)
        ]
        for row in range(test_case.k)
    ]
    confusion_matrix = [
        [
            bool(matrix[row][column].success)
            if row in valid_set
            else None
            for column in range(test_case.k)
        ]
        for row in range(test_case.k)
    ]
    score_matrix = [
        [
            float(matrix[row][column].score)
            if row in valid_set
            else None
            for column in range(test_case.k)
        ]
        for row in range(test_case.k)
    ]
    diagonal = [
        bool(matrix[index][index].success)
        if index in valid_set
        else False
        for index in range(test_case.k)
    ]
    progress_by_task = [
        (getattr(matrix[index][index], "progress", None)
         if rollout_statuses[index] not in INFRA_FAILURE_STATUSES else None)
        for index in range(test_case.k)
    ]
    progress_values = [value for value in progress_by_task if value is not None]
    infra_unscored = bool(infra_failures)
    margins: list[float | None] = [None] * test_case.k
    minimum_margin: float | None = None
    identified: list[bool | None] = [None] * test_case.k
    if not infra_unscored and len(valid_indices) >= 2:
        valid_scores = [
            [
                float(matrix[row][column].score)
                for column in valid_indices
            ]
            for row in valid_indices
        ]
        valid_margins = task_margins(valid_scores)
        for index, value in zip(valid_indices, valid_margins):
            margins[index] = value
        minimum_margin = min(valid_margins)
        for index in valid_indices:
            identified[index] = (
                index not in oracle_error_indices
                and all(
                    (
                        int(matrix[index][index].success),
                        float(matrix[index][index].score),
                    )
                    > (
                        int(matrix[index][other].success),
                        float(matrix[index][other].score),
                    )
                    for other in valid_indices
                    if other != index
                )
            )
    no_rollout_failures = not failures
    strict: bool | None = None
    if not infra_unscored:
        offdiagonal_fail = [
            not bool(matrix[row][column].success)
            for row in valid_indices
            for column in valid_indices
            if row != column
        ]
        strict = bool(
            no_rollout_failures
            and all(diagonal)
            and all(offdiagonal_fail)
        )
    identification = (
        None
        if infra_unscored or len(valid_indices) < 2
        else sum(bool(identified[index]) for index in valid_indices)
        / len(valid_indices)
    )
    report = {
        "scoring_protocol": SCORING_PROTOCOL,
        "test_case_uid": test_case.uid,
        **({"mission_type": test_case.tasks[0].mission["mission_type"]} if _family_name(test_case)=="block_build" else {}),
        "scene_uid": test_case.test_scene.uid,
        "scene_configuration": {
            key: test_case.test_scene.table[key]
            for key in ("mode", "render_style", "n_pillars", "outer_side_offset_mm", "maneuver_vocabulary", "object_replacements", "arrangement_precision", "gripper_execution", "source_gripper_ingress", "gripper_asset_admission")
            if key in test_case.test_scene.table
        },
        "end_effector": str(test_case.test_scene.table.get("mode", "touch")),
        "cell": test_case.tasks[0].cell.format(),
        "k": test_case.k,
        "execution_backend": execution_backend,
        "policy": policy_name,
        "cheating": cheating,
        "matrix": public_matrix,
        "confusion_matrix": confusion_matrix,
        "matrix_orientation": "instructed_by_fulfilled",
        "score_matrix": score_matrix,
        "progress_by_task": progress_by_task,
        "progress": _mean_progress(progress_values),
        "n_progress": len(progress_values),
        "status_matrix": status_matrix,
        "scoring_status": "unscored" if infra_unscored else "scored",
        "unscored_reason": "infra" if infra_unscored else None,
        "scored_task_indices": valid_indices,
        "strict": strict,
        "task_margins": margins,
        "test_case_margin": minimum_margin,
        "margin_delta": delta,
        "margin_controllability": (
            None
            if infra_unscored or minimum_margin is None
            else False
            if failures or oracle_error_indices
            else (
                bool(strict)
                if delta is None
                else _margin_passes(minimum_margin, delta)
            )
        ),
        "identification_accuracy": identification,
        "task_identified": identified,
        "confusion_rate": (
            None if infra_unscored else sum(
                not diagonal[index] and any(
                    bool(confusion_matrix[index][other])
                    for other in range(test_case.k) if other != index
                ) for index in range(test_case.k)
            ) / test_case.k
        ),
        "fail_rate": (
            None if infra_unscored else sum(
                not diagonal[index] and not any(
                    bool(confusion_matrix[index][other])
                    for other in range(test_case.k) if other != index
                ) for index in range(test_case.k)
            ) / test_case.k
        ),
        "success_rate": (
            None
            if infra_unscored
            else sum(diagonal) / test_case.k
        ),
        "status_counts": {status: rollout_statuses.count(status)
                          for status in sorted({STATUS_OK, *rollout_statuses})},
        "failure_counts": failures,
        "infra_failure_counts": infra_failures,
        "failure_rows": [
            {
                "task_idx": index,
                "status": str(info["status"]),
                "stop_reason": str(info.get("stop_reason", "")),
                **(
                    {"failure_type": str(info["failure_type"])}
                    if info.get("failure_type") is not None
                    else {}
                ),
                **(
                    {"failure_message": str(info["failure_message"])}
                    if info.get("failure_message") is not None
                    else {}
                ),
            }
            for index, info in enumerate(normalized_run_info)
            if str(info["status"]) not in SCORABLE_END_STATUSES
        ],
        "run_info": normalized_run_info,
        "instruction_provenance": [
            {"task_idx": index, "recorder_receipt": copy.deepcopy(info.get("instruction_recorder_receipt"))}
            for index, info in enumerate(normalized_run_info)
        ],
        "seed_provenance": [
            {
                "task_idx": index,
                "rollout_seed": info.get("rollout_seed"),
                "effective_seed": info.get("effective_seed"),
                "effective_seeds": info.get("effective_seeds", []),
                "batch_mode": info.get("batch_mode"),
            }
            for index, info in enumerate(normalized_run_info)
        ],
    }
    if capture_oracle_incompletable:
        report["oracle_error_task_indices"] = oracle_error_indices
    if report["success_rate"] is not None:
        report["fail_rate"] = 1.0 - report["success_rate"] - report["confusion_rate"]
    return report


def _observe_rollout(callback: Callable[..., None], *values: Any) -> None:
    """Detach evidence and preserve the runner's Python/NumPy RNG streams."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        callback(*copy.deepcopy(values))
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def run_test_case(
    test_case: TestCase,
    instructions: Sequence[Instruction | Mapping[str, Any]] | Any | None = None,
    policy: Any | None = None,
    execution_backend: str = "spec",
    delta: float | None = None,
    *,
    oracle_rollout_setup: Callable[[int, Any], None] | None = None,
    oracle_rollout_observer: Callable[
        [
            int,
            Trajectory,
            dict[str, Any],
            tuple[Evaluation, ...],
            dict[str, Any],
            OracleIncompletableError | None,
        ],
        None,
    ]
    | None = None,
    capture_oracle_incompletable: bool = False,
    root_seed: int = 0,
    rollout_observer: Callable[..., None] | None = None,
    instruction_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run K isolated policy rollouts and cross-score the resulting KxK.

    Declared rollout failures are recorded with typed statuses. Instruction
    validation, runner preconditions, evaluator bugs, and other undeclared
    exceptions propagate to the caller.
    """

    # Convenience spelling: run_test_case(test_case, policy, execution_backend=...).
    if policy is None and instructions is not None and not isinstance(instructions, (list, tuple)):
        policy, instructions = instructions, None
    if policy is None:
        raise TypeError("run_test_case requires a policy")
    if rollout_observer is not None and not callable(rollout_observer):
        raise TypeError("rollout_observer must be callable or None")
    _require_serial_main_thread()
    from .reference import OracleAdapter, RandomTaskPolicy

    trusted_block_oracle = (
        type(policy) is OracleAdapter
        and _family_name(test_case) in ("block_build", "train_cargo", "pour_manner", "coloring", "jump_start", "wandwork")
    )
    if _family_name(test_case) in ("pour_manner", "coloring", "wandwork") and type(policy) is RandomTaskPolicy:
        trusted_block_oracle = True
    if (
        oracle_rollout_setup is not None
        or oracle_rollout_observer is not None
        or capture_oracle_incompletable
    ) and not trusted_block_oracle:
        raise ValueError(
            "oracle rollout diagnostics require block_build's exact "
            "OracleAdapter"
        )
    if delta is not None:
        delta = float(delta)
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError("delta must be finite and non-negative")
    if _family_name(test_case) in ("block_build", "train_cargo"):
        from .reference import RandomTaskPolicy, InstructionBlindPolicy
        if type(policy) in (RandomTaskPolicy, InstructionBlindPolicy):
            raise ValueError("block_build uses the analytic blind bound; legacy semantic control references are unsupported")
    test_case.validate()
    _require_calibrated_cloth(test_case)
    actual_instructions = None if instructions is None else list(instructions)
    if actual_instructions is not None and len(actual_instructions) != test_case.k:
        raise ValueError("run_test_case requires exactly one instruction/view per task")

    matrix: list[list[Evaluation]] = []
    run_info: list[dict[str, Any]] = []
    oracle_error_task_indices: list[int] = []
    for produced_idx in range(test_case.k):
        oracle_error: OracleIncompletableError | None = None
        trajectory: Trajectory | None = None
        final_state: dict[str, Any] | None = None
        info: dict[str, Any] | None = None
        rollout_seed = _rollout_seed(
            root_seed,
            test_case.tasks[0].cell.format(),
            test_case.uid,
            produced_idx,
        )
        rollout_policy = _policy_snapshot(policy)
        _begin_policy_rollout(rollout_policy)
        try:
            instruction = (
                actual_instructions[produced_idx]
                if actual_instructions is not None
                else _materialize_one_instruction_timed(
                    test_case,
                    produced_idx,
                    render=bool(getattr(policy, "requires_pixels", True)),
                    **({"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}),
                )
            )
        except _RenderFailure as exc:
            rollout = _failed_rollout_result(
                test_case,
                exc,
                status=STATUS_RENDER_ERROR,
            )
            rollout.run_info["rollout_seed"] = rollout_seed
            rollout.run_info = _run_info_with_policy_diagnostics(
                rollout.run_info,
                rollout_policy,
            )
            run_info.append(rollout.run_info)
            matrix.append(rollout.row)
            if rollout_observer is not None:
                _observe_rollout(
                    rollout_observer,
                    produced_idx, None, None,
                    tuple(rollout.row), rollout.run_info,
                )
            continue
        if trusted_block_oracle:
            try:
                _set_policy_rollout_seed(
                    rollout_policy,
                    rollout_seed,
                    root_seed=root_seed,
                    task_id=_rollout_task_id(test_case, produced_idx),
                )

                def execute_oracle_rollout() -> tuple[
                    Trajectory,
                    dict[str, Any],
                    dict[str, Any],
                    OracleIncompletableError | None,
                ]:
                    with _seeded_rollout(rollout_seed):
                        return (
                            _execute_block_oracle_rollout(
                                test_case,
                                produced_idx,
                                instruction,
                                rollout_policy,
                                execution_backend,
                                rollout_setup=oracle_rollout_setup,
                            )
                        )

                timeout = _rollout_timeout_seconds(_family_name(test_case))
                trajectory, final_state, info, oracle_error = _run_with_timeout(
                    timeout,
                    lambda: _PolicyTimeout(
                        f"rollout execution timed out after {timeout:g}s"
                    ),
                    execute_oracle_rollout,
                )
                if oracle_error is not None and not capture_oracle_incompletable:
                    raise oracle_error
                if oracle_error is not None:
                    info = dict(info, failure_type=type(oracle_error).__name__,
                                failure_message=_exception_label(oracle_error))
                rollout = _score_executed_rollout(
                    test_case,
                    trajectory,
                    final_state,
                    info,
                )
            except OracleIncompletableError:
                raise
            except Exception as exc:
                if not _is_typed_rollout_failure(exc):
                    raise
                rollout = _failed_rollout_result(test_case, exc)
        else:
            try:
                trajectory, final_state, info = _execute_rollout_timed(
                    test_case,
                    produced_idx,
                    instruction,
                    rollout_policy,
                    execution_backend,
                    rollout_seed=rollout_seed,
                    root_seed=root_seed,
                    classify_policy_errors=True,
                )
                rollout = _score_executed_rollout(
                    test_case,
                    trajectory,
                    final_state,
                    info,
                )
            except Exception as exc:
                if not _is_typed_rollout_failure(exc):
                    raise
                rollout = _failed_rollout_result(test_case, exc)
        rollout.run_info = _run_info_with_instruction_receipt(rollout.run_info, instruction)
        rollout.run_info = _run_info_with_policy_diagnostics(
            rollout.run_info,
            rollout_policy,
        )
        rollout.run_info["rollout_seed"] = rollout_seed
        run_info.append(rollout.run_info)
        row = rollout.row
        observed_row = tuple(copy.deepcopy(row))
        if oracle_error is not None:
            oracle_error_task_indices.append(produced_idx)
            row[produced_idx] = replace(
                row[produced_idx],
                success=False,
                notes="; ".join(
                    value
                    for value in (
                        row[produced_idx].notes,
                        "oracle declared the rollout incompletable",
                    )
                    if value
                ),
            )
        matrix.append(row)
        if rollout_observer is not None:
            # Evidence consumers cannot mutate the scored rollout. Failed
            # executions still emit a callback, with absent state represented
            # explicitly; observer/storage failures propagate to the caller.
            _observe_rollout(
                rollout_observer, produced_idx, trajectory, final_state,
                tuple(row), rollout.run_info,
            )
        if (
            oracle_rollout_observer is not None
            and trajectory is not None
            and final_state is not None
            and info is not None
        ):
            oracle_rollout_observer(
                produced_idx,
                copy.deepcopy(trajectory),
                copy.deepcopy(final_state),
                observed_row,
                copy.deepcopy(info),
                oracle_error,
            )

    return _assemble_test_case_report(
        test_case,
        matrix,
        run_info,
        execution_backend=execution_backend,
        policy_name=type(policy).__name__,
        cheating=bool(getattr(policy, "cheating", False)),
        delta=delta,
        oracle_error_task_indices=oracle_error_task_indices,
        capture_oracle_incompletable=capture_oracle_incompletable,
    )


def _rollout_progress(test_case, trajectory, final_state, task, run_info=None):
    from vifbench.core.progress import PROGRESS_FAMILIES, mission_progress
    family = _family_name(test_case)
    mode = _contact_mode_from_run_info(run_info)
    return (mission_progress(family, trajectory, final_state, task, contact_mode=mode)
            if family in PROGRESS_FAMILIES else None)


def _mean_progress(values):
    values = [float(value) for value in values if value is not None]
    return math.fsum(values) / len(values) if values else None


def _failed_progress(result, family=None):
    from vifbench.core.progress import SCORE_PROGRESS_FAMILIES
    if family in SCORE_PROGRESS_FAMILIES:
        return {"progress": 0.0}  # an invalid rollout has no evaluator score to report
    value = getattr(result, "progress", None)
    return ({"progress": min(value, math.nextafter(1.0, 0.0))}
            if value is not None else {})


def _protocol_outcome(test_case, task, result, final_state=None, run_info=None):
    """Progress 100 holds exactly when the rollout succeeds; the evaluator verdict stays in notes."""
    from vifbench.core.outcome import final_state_fault, protocol_outcome
    family = _family_name(test_case)
    mode = _contact_mode_from_run_info(run_info)
    limit = mode.penetration_limit_m if mode is not None else None
    # A passing evaluator already checked physics and contact; only a failure needs the split.
    fault = not result.success and final_state_fault(family, final_state, limit)
    success, progress, _ = protocol_outcome(family, task, result, invalid=fault)
    if bool(success) == bool(result.success) and progress == getattr(result, "progress", None):
        return result
    changes = dict(success=bool(success), progress=progress)
    if float(result.score) == float(bool(result.success)):
        changes["score"] = float(bool(success))
    if success and not result.success:
        changes["notes"] = "; ".join(v for v in (result.notes, "evaluator verdict failed; success") if v)
    return replace(result, **changes)


def _aggregate_test_cases(
    test_cases: Sequence[dict[str, Any]],
    delta: float | None = None,
    *,
    use_reported_margin_gate: bool = False,
) -> dict[str, Any]:
    count = len(test_cases)
    if delta is not None:
        delta = float(delta)
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError("delta must be finite and non-negative")
    scored_test_cases = [
        test_case
        for test_case in test_cases
        if test_case.get("scoring_status", "scored") == "scored"
    ]
    diagonal_results = [
        report["matrix"][index][index]
        for report in scored_test_cases
        for index in range(int(report["k"]))
        if report["matrix"][index][index] is not None
    ]
    progress_values = [value for report in test_cases
                       for value in report.get("progress_by_task", [])
                       if value is not None]
    factor_names = sorted(
        {
            name
            for result in diagonal_results
            for name in result.factor_metrics
        }
    )
    factor_observations = {
        name: [
            float(result.factor_metrics[name])
            for result in diagonal_results
            if name in result.factor_metrics
            and result.factor_metrics[name] is not None
            and math.isfinite(float(result.factor_metrics[name]))
        ]
        for name in factor_names
    }
    failure_counts = _merge_counts(
        [
            test_case.get("failure_counts", {})
            for test_case in test_cases
            if isinstance(test_case.get("failure_counts", {}), Mapping)
        ]
    )
    infra_failure_counts = _merge_counts(
        [
            test_case.get("infra_failure_counts", {})
            for test_case in test_cases
            if isinstance(test_case.get("infra_failure_counts", {}), Mapping)
        ]
    )
    def mean_metric(name: str) -> float | None:
        values = [
            float(test_case[name])
            for test_case in scored_test_cases
            if test_case.get(name) is not None
        ]
        return sum(values) / len(values) if values else None

    margins = [
        float(test_case["test_case_margin"])
        for test_case in scored_test_cases
        if test_case.get("test_case_margin") is not None
    ]
    unscored_reason_counts: dict[str, int] = {}
    for test_case in test_cases:
        if test_case.get("scoring_status", "scored") == "scored":
            continue
        reason = str(test_case.get("unscored_reason") or "unknown")
        unscored_reason_counts[reason] = unscored_reason_counts.get(reason, 0) + 1
    return {
        "n_test_cases": count,
        "n_scored_test_cases": len(scored_test_cases),
        "n_unscored_test_cases": count - len(scored_test_cases),
        "unscored_reason_counts": dict(sorted(unscored_reason_counts.items())),
        "n_tasks": sum(int(test_case["k"]) for test_case in test_cases),
        "n_scored_tasks": len(diagonal_results),
        "strict": mean_metric("strict"),
        "progress": _mean_progress(progress_values),
        "n_progress": len(progress_values),
        "mean_test_case_margin": sum(margins) / len(margins) if margins else None,
        "min_test_case_margin": min(margins) if margins else None,
        "margin_controllability": mean_metric("margin_controllability"),
        "identification_accuracy": mean_metric("identification_accuracy"),
        "success_rate": mean_metric("success_rate"),
        "confusion_rate": mean_metric("confusion_rate"),
        "fail_rate": mean_metric("fail_rate"),
        "failure_counts": failure_counts,
        "infra_failure_counts": infra_failure_counts,
        "n_failures": sum(failure_counts.values()),
        "n_infra_failures": sum(infra_failure_counts.values()),
        "factor_metrics": {
            name: math.fsum(values) / len(values) if values else None
            for name, values in factor_observations.items()
        },
        "factor_metric_counts": {
            name: {"observed": len(values), "missing": len(diagonal_results) - len(values)}
            for name, values in factor_observations.items()
        },
    }


def _run_videoreader_test_case(
    test_case: TestCase,
    execution_backend: str,
    delta: float | None = None,
    root_seed: int = 0,
) -> dict[str, Any]:
    """Process worker used to keep the pixels-only suite below its time budget."""

    from .reference import HeuristicVideoReader

    return run_test_case(
        test_case,
        policy=HeuristicVideoReader(),
        execution_backend=execution_backend,
        delta=delta,
        root_seed=root_seed,
    )


def _run_goal_image_test_case(
    test_case: TestCase,
    execution_backend: str,
    delta: float | None = None,
    root_seed: int = 0,
) -> dict[str, Any]:
    """Process worker for the organize goal-image exhibit."""

    from .diagnostics import goal_image
    from .reference import GoalImageMatcher
    from vifbench.families.organize import materialize_instruction as materialize_organize_instruction

    instructions = [
        materialize_organize_instruction(task, goal_image_only=True)
        for task in test_case.tasks
    ]
    views = [
        Instruction(**goal_image(instruction)[0], meta=copy.deepcopy(instruction.meta))
        for instruction in instructions
    ]
    return run_test_case(
        test_case,
        instructions=views,
        policy=GoalImageMatcher(),
        execution_backend=execution_backend,
        delta=delta,
        root_seed=root_seed,
    )


def _init_rollout_worker(
    batch_queue: Any | None,
    batch_response_queues: Sequence[Any],
    batch_worker_counter: Any | None,
) -> None:
    global _WORKER_BATCH_QUEUE
    global _WORKER_BATCH_RESPONSE_INDEX
    global _WORKER_BATCH_RESPONSE_QUEUE
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    _WORKER_BATCH_QUEUE = batch_queue
    _WORKER_BATCH_RESPONSE_QUEUE = None
    _WORKER_BATCH_RESPONSE_INDEX = None
    if batch_queue is not None:
        if batch_worker_counter is None:
            raise RuntimeError("batch worker counter is unavailable")
        with batch_worker_counter.get_lock():
            worker_index = int(batch_worker_counter.value)
            batch_worker_counter.value += 1
        if not 0 <= worker_index < len(batch_response_queues):
            raise RuntimeError("batch worker index exceeds response queue count")
        _WORKER_BATCH_RESPONSE_INDEX = worker_index
        _WORKER_BATCH_RESPONSE_QUEUE = batch_response_queues[worker_index]


def _run_rollout_job(job: _RolloutJob) -> _RolloutResult:
    policy = job.policy
    _begin_policy_rollout(policy)
    batch_transport = None
    if job.use_batch_transport:
        if (
            _WORKER_BATCH_QUEUE is None
            or _WORKER_BATCH_RESPONSE_QUEUE is None
            or _WORKER_BATCH_RESPONSE_INDEX is None
        ):
            raise RuntimeError("batch transport queues are unavailable in worker")
        from .vla_client import BatchedPi05Transport, Pi05ClientPolicy

        if not isinstance(policy, Pi05ClientPolicy):
            raise TypeError("--batch requires Pi05ClientPolicy")
        batch_transport = BatchedPi05Transport(
            _WORKER_BATCH_QUEUE,
            _WORKER_BATCH_RESPONSE_QUEUE,
            _WORKER_BATCH_RESPONSE_INDEX,
            timeout=policy.timeout,
            batch_mode=job.batch_mode,
            test_case_id=(
                f"{job.test_case.tasks[0].cell.format()}:{job.test_case.uid}"
                if job.batch_mode == "test_case"
                else None
            ),
            task_index=job.task_idx,
            test_case_size=job.test_case.k,
            root_seed=job.root_seed,
            task_id=_rollout_task_id(job.test_case, job.task_idx),
        )
        policy._transport = batch_transport  # noqa: SLF001
    try:
        try:
            instruction = (
                job.instruction
                if job.instruction is not None
                else _materialize_one_instruction_timed(
                    job.test_case,
                    job.task_idx,
                    render=job.render_instruction,
                    **({"instruction_cache_dir": job.instruction_cache_dir} if job.instruction_cache_dir is not None else {}),
                )
            )
        except _RenderFailure as exc:
            result = _failed_rollout_result(
                job.test_case,
                exc,
                status=STATUS_RENDER_ERROR,
            )
            result.run_info = _run_info_with_policy_diagnostics(result.run_info, policy)
            result.run_info["rollout_seed"] = job.rollout_seed
            if job.use_batch_transport:
                result.run_info["batch_mode"] = job.batch_mode
            return result
        try:
            from .reference import OracleAdapter, RandomTaskPolicy
            if _family_name(job.test_case) in ("coloring", "wandwork") and type(policy) in (OracleAdapter,RandomTaskPolicy):
                if _family_name(job.test_case) == 'wandwork' and type(policy) is OracleAdapter:
                    _set_policy_rollout_seed(policy,job.rollout_seed,root_seed=job.root_seed,
                                             task_id=_rollout_task_id(job.test_case,job.task_idx))
                def trusted_coloring_rollout():
                    with _seeded_rollout(job.rollout_seed):
                        return _execute_block_oracle_rollout(job.test_case,job.task_idx,instruction,policy,job.execution_backend)
                timeout=_rollout_timeout_seconds('coloring')
                trajectory,final_state,info,_error=_run_with_timeout(
                    timeout,lambda:_PolicyTimeout(f'rollout execution timed out after {timeout:g}s'),trusted_coloring_rollout)
            else:
                trajectory, final_state, info = _execute_rollout_timed(
                    job.test_case,
                    job.task_idx,
                    instruction,
                    policy,
                    job.execution_backend,
                    rollout_seed=job.rollout_seed,
                    root_seed=job.root_seed,
                    classify_policy_errors=True,
                )
            result = _score_executed_rollout(
                job.test_case, trajectory, final_state, info
            )
        except Exception as exc:
            if not _is_typed_rollout_failure(exc):
                raise
            result = _failed_rollout_result(job.test_case, exc)
        result.run_info = _run_info_with_instruction_receipt(result.run_info, instruction)
        result.run_info = _run_info_with_policy_diagnostics(
            result.run_info,
            policy,
        )
        result.run_info["rollout_seed"] = job.rollout_seed
        if job.use_batch_transport:
            result.run_info["batch_mode"] = job.batch_mode
        return result
    finally:
        if batch_transport is not None:
            batch_transport.close()


def _rollout_seed(
    root_seed: int,
    cell: str,
    test_case_uid: str,
    task_idx: int,
) -> int:
    digest = hashlib.sha256(
        f"{root_seed}:{cell}:{test_case_uid}:{task_idx}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def _begin_policy_rollout(policy: Any) -> None:
    """Clear rollout receipts before rendering can fail, retaining run configuration."""
    begin_rollout = getattr(policy, "begin_rollout", None)
    if callable(begin_rollout):
        begin_rollout()


def _run_info_with_policy_diagnostics(
    run_info: Mapping[str, Any],
    policy: Any,
) -> dict[str, Any]:
    result = dict(run_info)
    diagnostics = getattr(policy, "diagnostics", None)
    if not callable(diagnostics):
        return result
    values = diagnostics()
    if not isinstance(values, Mapping):
        raise TypeError("policy diagnostics must be a mapping")
    detached = dict(_jsonable(values))
    result["policy_diagnostics"] = detached
    if detached.get("failed_invalid") is True:
        result["status"] = STATUS_FAILED_INVALID
        result["stop_reason"] = "model_identity_invalid"
        result["invalid_reason"] = (detached.get("answer") or {}).get("invalid_reason")
    raw_seeds = detached.get("server_effective_seeds")
    if isinstance(raw_seeds, list):
        effective_seeds = [
            int(value)
            for value in raw_seeds
            if isinstance(value, int) and not isinstance(value, bool)
        ]
        result["effective_seeds"] = effective_seeds
        unique = sorted(set(effective_seeds))
        result["effective_seed"] = unique[0] if len(unique) == 1 else None
    return result


def _policy_fingerprint(policy: Any) -> str:
    try:
        state_digest = hashlib.sha256(
            pickle.dumps(policy, protocol=pickle.HIGHEST_PROTOCOL)
        ).hexdigest()
    except Exception:
        state_digest = hashlib.sha256(
            (
                f"{type(policy).__module__}.{type(policy).__qualname__}:"
                f"{repr(policy)}"
            ).encode("utf-8")
        ).hexdigest()
    payload = {
        "type": f"{type(policy).__module__}.{type(policy).__qualname__}",
        "state_sha256": state_digest,
        "source_hashes": _policy_source_hashes(policy),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _source_path(value: Any) -> Path | None:
    try:
        path = inspect.getsourcefile(value)
    except (TypeError, OSError):
        path = None
    if path is None and not inspect.isclass(value):
        try:
            path = inspect.getsourcefile(type(value))
        except (TypeError, OSError):
            path = None
    return None if path is None else Path(path).resolve()


def _policy_source_hashes(policy: Any) -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    candidates = [type(policy)]
    transport = getattr(policy, "_transport", None)
    if transport is not None:
        candidates.extend((transport, type(transport)))
    paths = {
        path
        for candidate in candidates
        if (path := _source_path(candidate)) is not None and path.is_file()
    }
    hashes: dict[str, str] = {}
    for path in sorted(paths):
        try:
            key = str(path.relative_to(root))
        except ValueError:
            key = str(path)
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _rollout_run_signature(
    test_case: TestCase,
    task_idx: int,
    policy: Any,
    execution_backend: str,
    rollout_seed: int,
    batch: bool,
    resume_identity: Any,
    *,
    batch_mode: str = "test_case",
    effective_seed: int | None = None,
    runtime_payload: Mapping[str, Any] | None = None,
) -> str:
    return hashlib.sha256(
        canonical_json(
            {
                "schema": ROLLOUT_RESULTS_SCHEMA,
                "scoring_protocol": SCORING_PROTOCOL,
                "test_case_uid": test_case.uid,
                "task_idx": task_idx,
                "execution_backend": execution_backend,
                "rollout_seed": rollout_seed,
                "batch": batch,
                "batch_mode": batch_mode if batch else None,
                "effective_seed": effective_seed,
                "render_instruction": bool(getattr(policy, "requires_pixels", True)),
                "policy_fingerprint": _policy_fingerprint(policy),
                "resume_identity": _jsonable(resume_identity),
                "runtime": (
                    dict(runtime_payload)
                    if runtime_payload is not None
                    else _runtime_signature_payload(_family_name(test_case))
                ),
            }
        ).encode("utf-8")
    ).hexdigest()


def _rollout_result_path(
    rollout_dir: Path,
    test_case: TestCase,
    task_idx: int,
) -> Path:
    return (
        rollout_dir
        / test_case.tasks[0].cell.format()
        / test_case.uid
        / f"task-{task_idx:03d}.json"
    )


def _write_rollout_result(
    path: Path,
    job: _RolloutJob,
    result: _RolloutResult,
) -> None:
    payload = {
        "schema": ROLLOUT_RESULTS_SCHEMA,
        "run_signature": job.run_signature,
        "test_case_uid": job.test_case.uid,
        "cell": job.test_case.tasks[0].cell.format(),
        "task_idx": job.task_idx,
        "rollout_seed": job.rollout_seed,
        "effective_seed": result.run_info.get("effective_seed"),
        "row": _jsonable(result.row),
        "run_info": _jsonable(result.run_info),
        "error": result.error,
        "traceback": result.traceback,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _cacheable_rollout_result(
    result: _RolloutResult,
    job: _RolloutJob,
) -> bool:
    if job.use_batch_transport and job.batch_mode == "greedy":
        return False
    diagnostics = result.run_info.get("policy_diagnostics")
    if isinstance(diagnostics, Mapping) and any(
        value is True
        for value in diagnostics.get("server_batch_fallbacks", [])
    ):
        return False
    if (
        job.effective_seed is not None
        and result.run_info.get("effective_seed") != job.effective_seed
    ):
        return False
    return (
        str(_normalize_run_info_status(result.run_info)["status"]) in SCORABLE_END_STATUSES
        and result.error is None
    )


def _load_rollout_result(
    path: Path,
    job: _RolloutJob,
) -> _RolloutResult | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("schema") != ROLLOUT_RESULTS_SCHEMA
            or payload.get("run_signature") != job.run_signature
            or payload.get("test_case_uid") != job.test_case.uid
            or payload.get("task_idx") != job.task_idx
            or payload.get("rollout_seed") != job.rollout_seed
            or payload.get("effective_seed") != job.effective_seed
        ):
            return None
        row = [Evaluation(**value) for value in payload["row"]]
        if len(row) != job.test_case.k:
            return None
        run_info = payload["run_info"]
        if not isinstance(run_info, dict):
            return None
        if str(_normalize_run_info_status(run_info)["status"]) not in SCORABLE_END_STATUSES:
            return None
        if run_info.get("effective_seed") != job.effective_seed:
            return None
        return _RolloutResult(
            row=row,
            run_info=run_info,
            error=payload.get("error"),
            traceback=payload.get("traceback"),
        )
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _policy_snapshot(policy: Any) -> Any:
    """Return a detached policy instance for one rollout."""

    return copy.deepcopy(policy)


def _progress_line(
    completed: int,
    total: int,
    skipped: int,
    started_at: float,
) -> str:
    elapsed = max(time.monotonic() - started_at, 1e-9)
    rate = completed / elapsed
    remaining = max(total - completed, 0)
    eta_seconds = remaining / rate if rate > 0.0 else float("inf")
    eta = (
        "unknown"
        if not math.isfinite(eta_seconds)
        else time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
    )
    return (
        f"[eval] rollouts={completed}/{total} skipped={skipped} "
        f"rate={rate:.3f} envs/s eta={eta}"
    )


def _run_test_cases_parallel(
    test_cases: Sequence[TestCase],
    policy: Any,
    *,
    execution_backend: str,
    delta: float | None,
    workers: int,
    root_seed: int,
    batch: bool,
    rollout_dir: Path | None,
    resume_identity: Any,
    progress_logger: Callable[[str], None] | None,
    batch_mode: str = "test_case",
    instruction_cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    from .vla_client import (
        Pi05BatchBroker,
        Pi05ClientPolicy,
        seeded_batch_effective_seed,
    )

    if batch and not isinstance(policy, Pi05ClientPolicy):
        raise TypeError("--batch requires Pi05ClientPolicy")
    if batch_mode not in {"test_case", "greedy"}:
        raise ValueError("batch_mode must be 'test_case' or 'greedy'")
    if batch and batch_mode == "test_case" and test_cases:
        required_workers = max(test_case.k for test_case in test_cases)
        if workers < required_workers:
            raise EvaluationConfigurationError(
                "test_case batching requires at least K workers "
                f"(workers={workers}, required={required_workers}); "
                "increase workers or choose batch_mode='greedy'"
            )
    policy_name = type(policy).__name__
    cheating = bool(getattr(policy, "cheating", False))
    render_instructions = bool(getattr(policy, "requires_pixels", True))
    resolved_cache_dir = resolve_instruction_cache_dir(instruction_cache_dir)
    cache_dir_str = None if resolved_cache_dir is None else str(resolved_cache_dir)
    runtime_payload = _runtime_signature_payload(
        _family_name(test_cases[0]) if test_cases else None
    )
    jobs: list[tuple[int, _RolloutJob, Path | None]] = []
    for test_case_index, test_case in enumerate(test_cases):
        test_case_effective_seed = (
            seeded_batch_effective_seed(
                [root_seed] * test_case.k,
                [
                    _rollout_task_id(test_case, task_idx)
                    for task_idx in range(test_case.k)
                ],
            )
            if batch and batch_mode == "test_case"
            else None
        )
        for task_idx in range(test_case.k):
            snapshot = _policy_snapshot(policy)
            job_seed = _rollout_seed(
                root_seed,
                test_case.tasks[0].cell.format(),
                test_case.uid,
                task_idx,
            )
            job = _RolloutJob(
                test_case=test_case,
                task_idx=task_idx,
                instruction=None,
                policy=snapshot,
                execution_backend=execution_backend,
                root_seed=root_seed,
                rollout_seed=job_seed,
                run_signature=_rollout_run_signature(
                    test_case,
                    task_idx,
                    snapshot,
                    execution_backend,
                    job_seed,
                    batch,
                    resume_identity,
                    batch_mode=batch_mode,
                    effective_seed=test_case_effective_seed,
                    runtime_payload=runtime_payload,
                ),
                effective_seed=test_case_effective_seed,
                batch_mode=batch_mode,
                render_instruction=render_instructions,
                use_batch_transport=batch,
                instruction_cache_dir=cache_dir_str,
            )
            path = (
                None
                if rollout_dir is None
                else _rollout_result_path(rollout_dir, test_case, task_idx)
            )
            jobs.append((test_case_index, job, path))

    rows: list[list[list[Evaluation] | None]] = [
        [None] * test_case.k for test_case in test_cases
    ]
    infos: list[list[dict[str, Any] | None]] = [
        [None] * test_case.k for test_case in test_cases
    ]
    pending: list[tuple[int, _RolloutJob, Path | None]] = []
    skipped = 0
    started_at = time.monotonic()
    logger = (
        progress_logger
        if progress_logger is not None
        else lambda message: print(message, file=sys.stderr, flush=True)
    )
    if batch and batch_mode == "test_case":
        for test_case_index in range(len(test_cases)):
            test_case_jobs = [
                metadata for metadata in jobs if metadata[0] == test_case_index
            ]
            resumed = [
                None if path is None else _load_rollout_result(path, job)
                for _index, job, path in test_case_jobs
            ]
            if all(result is not None for result in resumed):
                for metadata, result in zip(test_case_jobs, resumed):
                    _index, job, _path = metadata
                    assert result is not None
                    rows[test_case_index][job.task_idx] = result.row
                    infos[test_case_index][job.task_idx] = result.run_info
                    skipped += 1
            else:
                pending.extend(test_case_jobs)
    else:
        for test_case_index, job, path in jobs:
            resumed = None if path is None else _load_rollout_result(path, job)
            if resumed is None:
                pending.append((test_case_index, job, path))
                continue
            rows[test_case_index][job.task_idx] = resumed.row
            infos[test_case_index][job.task_idx] = resumed.run_info
            skipped += 1
    completed = skipped
    if skipped:
        logger(_progress_line(completed, len(jobs), skipped, started_at))

    context = multiprocessing.get_context("spawn")
    executor_workers = min(workers, len(pending)) if pending else 0
    batch_queue = context.Queue() if batch and pending else None
    batch_response_queues = (
        [context.Queue() for _index in range(executor_workers)]
        if batch_queue is not None
        else []
    )
    broker = None
    if batch_queue is not None:
        broker = Pi05BatchBroker(
            batch_queue,
            batch_response_queues,
            server_url=policy.server_url,
            timeout=policy.timeout,
            upstream_transport=policy._transport,  # noqa: SLF001
            max_batch=workers,
            batch_mode=batch_mode,
        )
        broker.start()
    try:
        def record_result(
            metadata: tuple[int, _RolloutJob, Path | None],
            result: _RolloutResult,
        ) -> None:
            nonlocal completed
            test_case_index, job, path = metadata
            result.run_info = _normalize_run_info_status(result.run_info)
            rows[test_case_index][job.task_idx] = result.row
            infos[test_case_index][job.task_idx] = result.run_info
            if path is not None and _cacheable_rollout_result(result, job):
                _write_rollout_result(path, job, result)
            status = str(result.run_info["status"])
            if status not in SCORABLE_END_STATUSES:
                message = result.run_info.get("failure_message") or result.error
                if not message:
                    message = _failure_note(status)
                logger(
                    "[eval] rollout failed "
                    f"cell={job.test_case.tasks[0].cell.format()} "
                    f"test_case={job.test_case.uid} task={job.task_idx}: "
                    f"{message}"
                )
            completed += 1
            logger(_progress_line(completed, len(jobs), skipped, started_at))

        def run_pool(
            work: Sequence[tuple[int, _RolloutJob, Path | None]],
            max_workers: int,
        ) -> list[tuple[int, _RolloutJob, Path | None]]:
            if not work:
                return []
            worker_counter = (
                context.Value("i", 0) if batch_queue is not None else None
            )
            unresolved: list[tuple[int, _RolloutJob, Path | None]] = []
            executor = ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=context,
                initializer=_init_rollout_worker,
                initargs=(
                    batch_queue,
                    batch_response_queues,
                    worker_counter,
                ),
            )
            timed_out = False
            broken = False
            aborting = False
            try:
                futures = {}
                for index, metadata in enumerate(work):
                    try:
                        future = executor.submit(
                            _run_rollout_job,
                            metadata[1],
                        )
                    except BrokenProcessPool:
                        broken = True
                        unresolved.extend(work[index:])
                        break
                    futures[future] = metadata
                pending_futures = set(futures)
                timeout_seconds = _parallel_outer_timeout_seconds(
                    len(futures),
                    max_workers,
                    families=sorted(
                        {_family_name(meta[1].test_case) for meta in futures.values()}
                    ),
                )
                deadline = time.monotonic() + timeout_seconds
                while pending_futures:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        timed_out = True
                        timeout = BrokenProcessPool(
                            "parallel rollout worker "
                            f"timed out after {timeout_seconds:g}s"
                        )
                        for future in pending_futures:
                            future.cancel()
                            metadata = futures[future]
                            if len(work) == 1 and max_workers == 1:
                                record_result(
                                    metadata,
                                    _failed_rollout_result(
                                        metadata[1].test_case,
                                        timeout,
                                        status=STATUS_WORKER_CRASH,
                                    ),
                                )
                            else:
                                unresolved.append(metadata)
                        break
                    done, pending_futures = wait(
                        pending_futures,
                        timeout=remaining,
                        return_when=FIRST_COMPLETED,
                    )
                    if not done:
                        continue
                    for future in done:
                        metadata = futures[future]
                        try:
                            result = future.result()
                        except BrokenProcessPool:
                            broken = True
                            unresolved.append(metadata)
                            continue
                        except Exception as exc:
                            if not _is_typed_rollout_failure(exc):
                                raise
                            result = _failed_rollout_result(metadata[1].test_case, exc)
                        record_result(metadata, result)
            except BaseException:
                # An escaping error may precede observation of a sibling's
                # BrokenProcessPool. Do not wait on its abandoned work queue.
                aborting = True
                raise
            finally:
                if timed_out or broken or aborting or getattr(executor, "_broken", False):
                    _terminate_process_pool(executor)
                executor.shutdown(wait=not timed_out, cancel_futures=True)
            return unresolved

        if pending and batch and batch_mode == "test_case":
            pending_by_test_case: OrderedDict[
                int, list[tuple[int, _RolloutJob, Path | None]]
            ] = OrderedDict()
            for metadata in pending:
                pending_by_test_case.setdefault(metadata[0], []).append(metadata)
            for test_case_work in pending_by_test_case.values():
                unresolved = run_pool(
                    sorted(test_case_work, key=lambda item: item[1].task_idx),
                    min(workers, len(test_case_work)),
                )
                if unresolved:
                    crash = BrokenProcessPool(
                        "test_case-batched rollout worker terminated or timed out"
                    )
                    for metadata in unresolved:
                        record_result(
                            metadata,
                            _failed_rollout_result(metadata[1].test_case, crash),
                        )
        elif pending:
            unresolved = run_pool(pending, executor_workers)
            if unresolved:
                logger(
                    "[eval] worker process crashed; retrying "
                    f"{len(unresolved)} unresolved rollouts in isolated pools"
                )
            for metadata in unresolved:
                still_unresolved = run_pool([metadata], 1)
                if still_unresolved:
                    crash = BrokenProcessPool(
                        "rollout worker terminated abruptly during isolated retry"
                    )
                    record_result(
                        metadata,
                        _failed_rollout_result(metadata[1].test_case, crash),
                    )
    finally:
        if broker is not None:
            broker.close()
        if batch_queue is not None:
            batch_queue.close()
            batch_queue.join_thread()
        for response_queue in batch_response_queues:
            response_queue.close()
            response_queue.join_thread()

    reports: list[dict[str, Any]] = []
    for test_case, test_case_rows, test_case_infos in zip(test_cases, rows, infos):
        if any(row is None for row in test_case_rows) or any(
            info is None for info in test_case_infos
        ):
            raise RuntimeError("parallel rollout runner did not return every rollout")
        reports.append(
            _assemble_test_case_report(
                test_case,
                [row for row in test_case_rows if row is not None],
                [info for info in test_case_infos if info is not None],
                execution_backend=execution_backend,
                policy_name=policy_name,
                cheating=cheating,
                delta=delta,
            )
        )
    return reports


def _bank_seed_universe(family: str, difficulty_profile: str | None) -> set[int] | None:
    """No current family requires a pre-recorded case at a scene seed.

    Lamp's recorded commands support continuous sampling. Its published
    cohorts are recommended evaluation subsets, not a finite valid universe.
    """
    return None


def _bank_nonexclusive_seeds(family: str, difficulty_profile: str | None) -> set[int]:
    """Seeds of a bank-keyed family's installed bank whose test_case fails the
    target-exclusivity admission rule (desk_lamp: two task goals one head
    pose could both satisfy). Empty for every other family and for exclusive
    banks. ``run_cells`` excludes these test_cases before generation and records
    them with reason ``"non-exclusive targets"``."""

    if _bank_seed_universe(family, difficulty_profile) is None:
        return set()
    from vifbench.families.desk_lamp import shape as lamp_shape
    from vifbench.families.desk_lamp.common import PROFILE_BASE

    return set(lamp_shape.nonexclusive_goalbank_seeds(difficulty_profile or PROFILE_BASE))


def _bank_untransformable_seeds(family: str, difficulty_profile: str | None) -> set[int]:
    """desk_lamp under VIF_LAMP_DEMO_TRANSFORM=base_v1 only: bank test_cases for
    which no video instruction base placement exists (excluded before generation
    with reason ``"no base_v1 video instruction placement"``). Empty otherwise."""

    if _bank_seed_universe(family, difficulty_profile) is None:
        return set()
    from vifbench.families.desk_lamp import shape as lamp_shape
    from vifbench.families.desk_lamp.common import PROFILE_BASE

    return set(lamp_shape.untransformable_goalbank_seeds(difficulty_profile or PROFILE_BASE))


def _test_case_admission_block(nonexclusive_seeds: Sequence[int],
                           untransformable_seeds: Sequence[int] = ()) -> dict[str, Any]:
    from vifbench.families.desk_lamp.shape import NO_DEMO_TRANSFORM_REASON, NONEXCLUSIVE_REASON

    block = {
        "target_exclusivity": True,
        "rule": (
            "exclude a bank test_case with two task goals both within 2 tau "
            "(head height and beam angle) of each other"
        ),
        "excluded": [
            {"seed": int(value), "reason": NONEXCLUSIVE_REASON}
            for value in nonexclusive_seeds
        ],
    }
    if untransformable_seeds:
        block["excluded"] += [
            {"seed": int(value), "reason": NO_DEMO_TRANSFORM_REASON}
            for value in untransformable_seeds
        ]
    return block


def run_cells(
    family: str,
    cells: Sequence[Cell | str],
    n_test_cases: int,
    seed: int,
    policy: Any,
    execution_backend: str = "spec",
    delta: float | Mapping[Cell | str, float] | None = None,
    end_effector: str | None = None,
    completability_filter: bool | None = None,
    completability_observer: Callable[
        [
            int,
            str,
            str,
            tuple[Any, ...] | None,
            OracleIncompletableError | None,
        ],
        None,
    ]
    | None = None,
    workers: int = 1,
    batch: bool = False,
    batch_mode: str = "test_case",
    rollout_dir: str | Path | None = None,
    progress_logger: Callable[[str], None] | None = None,
    resume_identity: Any = None,
    rollout_observer: Callable[..., None] | None = None,
    assembly_profile: str | None = None,
    size: str | None = None,
    mission_type: str | None = None,
    connection_count: int | None = None,
    split: str | None = None,
    instruction_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate and evaluate test_cases, reporting per-cell and aggregate rates.

    ``split`` must be named for new evaluations. The library-only ``None``
    default retains native generation for historical callers and marks the
    result ``legacy_unvalidated``; public evaluation CLIs require a split.

    ``delta`` may be one float applied to every requested cell as a convenience,
    or a mapping from cell (``Cell`` or canonical cell string) to its
    calibration.  A mapping must contain every requested cell.

    ``end_effector`` is an opt-in ``organize`` / ``block_build`` generator
    argument.  When unset, it follows that family's generator default; other
    families reject it.

    ``mission_type`` selects bridge or castle in block_build.

    ``completability_filter`` prescreens each test_case with the family oracle on
    the requested execution_backend and admits it only when every diagonal task
    succeeds.  ``None`` enables the filter for robot runs and disables it for
    deterministic-perfect spec runs.  Admission is local to this call and is
    a pure function of the generated test_case and execution_backend.

    ``completability_observer`` is an opt-in diagnostic hook invoked once per
    prescreened candidate.  It receives the test_case seed, cell, test_case UID, and
    either detached diagonal evaluations or the declared oracle exception.
    It is intentionally excluded from the standard results schema.

    ``workers`` enables rollout-level process parallelism. Each submitted
    rollout receives an independent policy snapshot and deterministic seed;
    the parent assembles the same test_case and cell result schema as the serial
    path. ``rollout_dir`` stores resumable, per-rollout scored rows outside
    that public schema. ``batch`` coalesces pi0.5 worker requests through the
    server's ``/act_batch`` endpoint. ``batch_mode="test_case"`` keeps every
    planning batch within one test_case and orders it by task index;
    ``batch_mode="greedy"`` opts into timing-dependent cross-test_case batches.
    ``resume_identity`` lets callers bind sidecars to external state such as a
    remote checkpoint.

    ``rollout_observer`` receives (test_case UID, task index, detached trajectory,
    detached final state, scored row, run info) for each admitted policy
    rollout. It is a serial main-thread diagnostic path, distinct from oracle
    admission. Missing execution evidence on a failure is passed as None.

    BANK-KEYED FAMILIES (desk_lamp d7_head).  The test_case window is still
    ``seed .. seed + n_test_cases - 1``, but a seed the installed goal bank does
    not hold is SKIPPED AND RECORDED (``bank_missing_seeds``, per cell and at
    top level), never generated.  Deliberately not "walk on until n_test_cases
    are found": that would silently slide the window into another seed range
    (the base bank's 12000+ block is the historical held-out range), and it
    would make the same (seed, n_test_cases) request mean different seed sets on
    different banks.  Denominators are honest because a missing bank seed is
    not a family instance: every rate (success, completability, exclusion) is
    over the ``bank_present`` test_cases actually generated, and the result
    carries ``n_test_cases_requested`` / ``bank_present`` / ``bank_missing_seeds``
    so a reader can see the shrink.  A window with no bank seed at all is an
    error (ValueError), not an empty result.  Tasks that generate at every
    seed are unchanged (no extra keys).

    TARGET-EXCLUSIVITY ADMISSION (desk_lamp, default, every bank).  A bank
    test_case holding two task goals that one head pose could both satisfy
    (``_bank_nonexclusive_seeds``) is a candidate that is EXCLUDED before
    generation, oracle prescreen and policy rollout: it counts in
    ``excluded`` / ``excluded_seeds`` like a prescreen exclusion, is listed
    under ``excluded_nonexclusive`` / ``nonexclusive_seeds`` (per cell), and
    the result's ``test_case_admission`` block (copied into provenance) records
    each such seed with reason ``"non-exclusive targets"``.  Deterministic
    (a pure function of the installed bank); a no-op on exclusive banks.
    """

    # a difficulty row ("box_modules_easy") resolves to its package family
    # plus the scene profile the generator is asked for; every dispatch
    # below (env class, oracle, evaluator, module hashes) keeps using the
    # package family, because mission["family"] is the package family on both rows
    family, difficulty_profile = split_family_id(family)
    if execution_backend not in ("spec", "robot"):
        raise ValueError("execution_backend must be 'spec' or 'robot'")
    if (
        not isinstance(workers, int)
        or isinstance(workers, bool)
        or workers <= 0
    ):
        raise ValueError("workers must be a positive integer")
    if not isinstance(batch, bool):
        raise TypeError("batch must be bool")
    if batch_mode not in {"test_case", "greedy"}:
        raise ValueError("batch_mode must be 'test_case' or 'greedy'")
    if batch and workers <= 1:
        raise ValueError("batch requires workers > 1")
    resume_directory = None if rollout_dir is None else Path(rollout_dir)
    if completability_filter is not None and not isinstance(
        completability_filter, bool
    ):
        raise TypeError("completability_filter must be bool or None")
    filter_enabled = (
        execution_backend == "robot"
        if completability_filter is None
        else completability_filter
    )
    if completability_observer is not None and not callable(
        completability_observer
    ):
        raise TypeError("completability_observer must be callable or None")
    if completability_observer is not None and not filter_enabled:
        raise ValueError(
            "completability_observer requires the completability filter"
        )
    if size is not None:
        raise ValueError("construction size profiles were removed")
    if assembly_profile is not None:
        raise ValueError("construction assembly profiles were removed")
    end_effector_families = ("organize", "block_build", "train_cargo")
    if family in end_effector_families:
        if family == "organize":
            from vifbench.families.organize import DEFAULT_END_EFFECTOR
        elif family == "train_cargo":
            from vifbench.families.train_cargo import DEFAULT_END_EFFECTOR
        else:
            from vifbench.families.block_build import DEFAULT_END_EFFECTOR

        if end_effector is not None and end_effector not in ("suction", "gripper"):
            raise ValueError("end_effector must be 'suction' or 'gripper'")
        end_effector = DEFAULT_END_EFFECTOR if end_effector is None else end_effector
    elif end_effector is not None:
        raise ValueError(
            "end_effector is only supported for organize and block_build"
        )
    if mission_type is not None and family != "block_build":
        raise ValueError("mission_type is only supported for block_build")
    if family == "block_build":
        mission_type = mission_type or os.environ.get("VIF_BLOCK_BUILD_MISSION_TYPE", "bridge")
    selection = None
    if split is not None:
        from .splits import normalize_split, selection_provenance, validate_request
        split = normalize_split(split)
        validate_request(family, split, seed, n_test_cases,profile=difficulty_profile,mission_type=mission_type if family=="block_build" else None)
        for requested_cell in cells:
            validate_request(family, split, seed, n_test_cases,cell=requested_cell,profile=difficulty_profile,mission_type=mission_type if family=="block_build" else None)
        selection = selection_provenance(family, split, difficulty_profile,mission_type=mission_type if family=="block_build" else None)
    from contextlib import nullcontext
    from .splits import selected_environment
    with (selected_environment(family,split,difficulty_profile,mission_type=mission_type if family=="block_build" else None) if split is not None else nullcontext()):
        instruction_split = _instruction_split_provenance(family, difficulty_profile)
        # Freeze runtime/render evidence before generation or rollout. Deferred
        # serialization must describe this evaluation, not its caller's later env.
        provenance = build_provenance(family=family, difficulty_profile=difficulty_profile)
    if selection is not None:
        instruction_split['selection'] = selection
        instruction_split['active'] = True
        instruction_split.setdefault(family,{}).update(mode=split, effective_mode=split,
            variable_source='explicit_split_argument', native_mode=selection['native_mode'])
    else:
        instruction_split['selection'] = dict(schema='vifbench.split_selection.v1',
            route='legacy_unvalidated', split=None, membership_basis='native_family_selector',
            checkpoint_training_dataset_verified=False,
            reason='Native train can mean eligible-pool sampling; use the explicit split argument for allocation checks')
    provenance['instruction_split'] = instruction_split
    if selection is not None:
        provenance['instruction_split'] = instruction_split
        provenance['split_selection'] = selection
    configuration_reader = getattr(policy, "resolved_configuration", None)
    model_configuration = configuration_reader() if callable(configuration_reader) else None
    generators = {"touch_in_order": generate_touch_test_case}
    if family == "jump_start":
        from vifbench.families.jump_start import generate_test_case as generate_jump_start
        generators[family] = generate_jump_start
    if family == "switchboard":
        from vifbench.families.switchboard import generate_test_case as generate_switchboard
        generators[family] = partial(generate_switchboard,connection_count=connection_count)
    elif connection_count is not None:
        raise ValueError("connection_count is only supported for switchboard")
    if family == "wandwork":
        from vifbench.families.wandwork import generate_test_case as generate_wandwork_test_case
        generators[family] = generate_wandwork_test_case
    if family == "pour_manner":
        from vifbench.families.pour_manner import generate_test_case as generate_pour_test_case
        generators[family]=generate_pour_test_case
    if family == "coloring":
        from vifbench.families.coloring import generate_test_case as generate_coloring_test_case

        generators[family] = generate_coloring_test_case
    if family in ("tv_channel", "tv_volume"):
        from vifbench.families.tv_remote import generate_channel_test_case, generate_volume_test_case

        generators[family] = generate_channel_test_case if family == "tv_channel" else generate_volume_test_case
    if family == "organize":
        from vifbench.families.organize import generate_test_case as generate_organize_test_case

        generators[family] = generate_organize_test_case
    if family == "winding_trace":
        from vifbench.families.winding_trace import generate_test_case as generate_winding_test_case

        generators[family] = generate_winding_test_case
    if family == "fastener_press":
        from vifbench.families.fastener_pattern.press import (
            generate_test_case as generate_workpiece_test_case,
        )

        generators[family] = generate_workpiece_test_case
    if family == "train_cargo":
        from vifbench.families.train_cargo import generate_test_case as generate_train_test_case
        generators[family] = generate_train_test_case
    if family == "block_build":
        from vifbench.families.block_build import generate_test_case as generate_block_test_case

        generators[family] = partial(generate_block_test_case, mission_type=mission_type)
    if family == "cloth_fold":
        from vifbench.families.cloth_fold import generate_calibrated_test_case

        generators[family] = generate_calibrated_test_case
    if family == "paper_cut":
        from vifbench.families.paper_cut import generate_test_case as generate_paper_test_case

        generators[family] = generate_paper_test_case
    if family == "box_modules":
        from vifbench.families.box_modules import generate_test_case as generate_box_test_case

        generators[family] = generate_box_test_case
    if family == "bookcase_shelves":
        from vifbench.families.bookcase_shelves import (
            generate_test_case as generate_bookcase_test_case,
        )

        generators[family] = generate_bookcase_test_case
    if family == "desk_lamp":
        from vifbench.families.desk_lamp import (
            generate_test_case as generate_lamp_test_case,
        )

        generators[family] = generate_lamp_test_case
    if family not in generators:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if difficulty_profile is not None:
        base_generator = generators[family]
        generators[family] = partial(base_generator, profile=difficulty_profile)
    if split is not None:
        from .splits import generate_test_case as generate_selected
        generators[family] = partial(generate_selected, family, split=split,
            profile=difficulty_profile, generator=generators[family],
            **({"mission_type":mission_type} if family=="block_build" else {}))
    if not isinstance(n_test_cases, int) or isinstance(n_test_cases, bool) or n_test_cases <= 0:
        raise ValueError("n_test_cases must be a positive integer")
    parsed = [Cell.parse(value) if isinstance(value, str) else value for value in cells]
    if not parsed:
        raise ValueError("at least one cell is required")
    requested_cells = list(OrderedDict.fromkeys(cell.format() for cell in parsed))
    if isinstance(delta, Mapping):
        supplied_deltas: dict[str, float] = {}
        for key, value in delta.items():
            if isinstance(key, Cell):
                cell_name = key.format()
            elif isinstance(key, str):
                cell_name = Cell.parse(key).format()
            else:
                raise TypeError("delta mapping keys must be Cell objects or strings")
            if cell_name in supplied_deltas:
                raise ValueError(f"duplicate delta mapping cell: {cell_name}")
            cell_delta = float(value)
            if not math.isfinite(cell_delta) or cell_delta < 0.0:
                raise ValueError("delta values must be finite and non-negative")
            supplied_deltas[cell_name] = cell_delta
        missing = [cell for cell in requested_cells if cell not in supplied_deltas]
        if missing:
            raise ValueError(f"delta mapping is missing requested cells: {missing}")
        deltas_by_cell = OrderedDict(
            (cell, supplied_deltas[cell]) for cell in requested_cells
        )
        reported_delta: float | dict[str, float] | None = dict(deltas_by_cell)
    else:
        if delta is not None:
            delta = float(delta)
            if not math.isfinite(delta) or delta < 0.0:
                raise ValueError("delta must be finite and non-negative")
        deltas_by_cell = OrderedDict((cell, delta) for cell in requested_cells)
        reported_delta = delta
    from .reference import GoalImageMatcher, HeuristicVideoReader, OracleAdapter, RandomTaskPolicy

    if rollout_observer is not None:
        if not callable(rollout_observer):
            raise TypeError("rollout_observer must be callable or None")
        if workers != 1 or threading.current_thread() is not threading.main_thread():
            raise ValueError("rollout_observer requires serial main-thread evaluation")
        if type(policy) is OracleAdapter:
            raise ValueError("use run_test_case rollout_observer for oracle execution evidence")
        if resume_directory is not None:
            raise ValueError("rollout_observer does not support rollout_dir sidecars")
        if type(policy) in (GoalImageMatcher, HeuristicVideoReader):
            raise ValueError("rollout_observer does not replace specialized reference rendering paths")

    bank_seeds = None if split is not None else _bank_seed_universe(family, difficulty_profile)
    window = [seed + offset for offset in range(n_test_cases)]
    if bank_seeds is None:
        window_seeds = window
        bank_missing_seeds: list[int] = []
    else:
        window_seeds = [value for value in window if value in bank_seeds]
        bank_missing_seeds = [value for value in window if value not in bank_seeds]
        if not window_seeds:
            raise ValueError(
                f"{family} goal bank holds no test_case in seeds {window[0]}..{window[-1]}"
            )
    n_candidates = len(window_seeds)
    nonexclusive_bank_seeds = set() if split is not None else _bank_nonexclusive_seeds(family, difficulty_profile)
    nonexclusive_seeds = [
        value for value in window_seeds if value in nonexclusive_bank_seeds
    ]
    untransformable_bank_seeds = set() if split is not None else _bank_untransformable_seeds(family, difficulty_profile) - nonexclusive_bank_seeds
    untransformable_seeds = [
        value for value in window_seeds if value in untransformable_bank_seeds
    ]
    generated_seeds = [
        value for value in window_seeds
        if value not in nonexclusive_bank_seeds and value not in untransformable_bank_seeds
    ]

    reports_by_cell: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    completability_by_cell: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for cell in parsed:
        cell_name = cell.format()
        cell_delta = deltas_by_cell[cell_name]
        if family in end_effector_families:
            seeded_test_cases = [
                (
                    test_case_seed,
                    generators[family](
                        test_case_seed,
                        cell,
                        end_effector=end_effector,
                                    ),
                )
                for test_case_seed in generated_seeds
            ]
        else:
            seeded_test_cases = [
                (test_case_seed, generators[family](test_case_seed, cell))
                for test_case_seed in generated_seeds
            ]

        test_cases = [test_case for _test_case_seed, test_case in seeded_test_cases]
        oracle_reports: list[dict[str, Any]] | None = None
        preflight_infra_reports: list[dict[str, Any]] = []
        incompletable_seeds: list[int] = []
        infra_seeds: list[int] = []
        excluded_seeds: list[int] = []
        if filter_enabled:
            admitted_test_cases: list[TestCase] = []
            oracle_reports = []
            for test_case_seed, test_case in seeded_test_cases:
                captured_block_errors: list[OracleIncompletableError] = []
                oracle_run_kwargs: dict[str, Any] = {}
                if family in ("block_build", "train_cargo", "coloring", "wandwork"):

                    def capture_block_error(
                        _task_index: int,
                        _trajectory: Trajectory,
                        _final_state: dict[str, Any],
                        _row: tuple[Evaluation, ...],
                        _run_info: dict[str, Any],
                        error: OracleIncompletableError | None,
                    ) -> None:
                        if error is not None:
                            captured_block_errors.append(error)

                    oracle_run_kwargs = {
                        "capture_oracle_incompletable": True,
                        "oracle_rollout_observer": capture_block_error,
                    }
                try:
                    oracle_report = run_test_case(
                        test_case,
                        policy=OracleAdapter(),
                        execution_backend=execution_backend,
                        delta=cell_delta,
                        root_seed=seed,
                        **oracle_run_kwargs,
                    )
                except OracleIncompletableError as exc:
                    # Physical oracle failures are often raised by the family
                    # after bounded grasp/recovery attempts.  They are exactly
                    # the incompletable cases the design excludes. ValueError contract
                    # and validation failures continue to propagate.
                    if completability_observer is not None:
                        completability_observer(
                            test_case_seed,
                            cell_name,
                            str(test_case.uid),
                            None,
                            exc,
                        )
                    incompletable_seeds.append(test_case_seed)
                    excluded_seeds.append(test_case_seed)
                    continue
                if captured_block_errors:
                    if completability_observer is not None:
                        completability_observer(
                            test_case_seed,
                            cell_name,
                            str(test_case.uid),
                            None,
                            captured_block_errors[0],
                        )
                    incompletable_seeds.append(test_case_seed)
                    excluded_seeds.append(test_case_seed)
                    continue
                oracle_report.pop("oracle_error_task_indices", None)
                if oracle_report.get("failure_counts"):
                    oracle_report["evaluation_phase"] = "completability_preflight"
                    oracle_report["scoring_status"] = "unscored"
                    oracle_report["unscored_reason"] = "infra"
                    oracle_report["candidate_seed"] = test_case_seed
                    preflight_infra_reports.append(oracle_report)
                    infra_seeds.append(test_case_seed)
                    excluded_seeds.append(test_case_seed)
                    if completability_observer is not None:
                        completability_observer(
                            test_case_seed,
                            cell_name,
                            str(test_case.uid),
                            None,
                            None,
                        )
                    continue
                diagonal_results = tuple(
                    oracle_report["matrix"][index][index]
                    for index in range(int(oracle_report["k"]))
                )
                oracle_diagonal = [
                    bool(oracle_report["confusion_matrix"][index][index])
                    for index in range(int(oracle_report["k"]))
                ]
                if completability_observer is not None:
                    completability_observer(
                        test_case_seed,
                        cell_name,
                        str(test_case.uid),
                        copy.deepcopy(diagonal_results),
                        None,
                    )
                if all(oracle_diagonal):
                    admitted_test_cases.append(test_case)
                    oracle_reports.append(oracle_report)
                else:
                    incompletable_seeds.append(test_case_seed)
                    excluded_seeds.append(test_case_seed)
            test_cases = admitted_test_cases
        admitted_count = len(test_cases)
        excluded_count = n_candidates - admitted_count
        excluded_seeds = sorted([*nonexclusive_seeds, *untransformable_seeds, *excluded_seeds])
        completability_by_cell[cell_name] = {
            "rate": admitted_count / n_candidates,
            "admitted": admitted_count,
            "excluded": excluded_count,
            "excluded_seeds": excluded_seeds,
            "excluded_incompletable": len(incompletable_seeds),
            "excluded_infra": len(infra_seeds),
            "incompletable_seeds": incompletable_seeds,
            "infra_seeds": infra_seeds,
            **(
                {
                    "bank_missing_seeds": list(bank_missing_seeds),
                    "excluded_nonexclusive": len(nonexclusive_seeds),
                    "nonexclusive_seeds": list(nonexclusive_seeds),
                    **(
                        {"excluded_no_demo_transform": len(untransformable_seeds),
                         "no_demo_transform_seeds": list(untransformable_seeds)}
                        if untransformable_seeds else {}
                    ),
                }
                if bank_seeds is not None
                else {}
            ),
        }

        # Independent A3 renders dominate the pixels-only reference runtime.
        # Each rollout is isolated by a policy copy and deterministic seed, so
        # process scheduling changes neither seeds nor test_case boundaries.
        if filter_enabled and type(policy) is OracleAdapter:
            assert oracle_reports is not None
            reports = oracle_reports
        elif (type(policy) is OracleAdapter and family in ("block_build", "train_cargo", "pour_manner", "coloring", "jump_start", "wandwork")) or (type(policy) is RandomTaskPolicy and family == "pour_manner"):
            reports = [
                run_test_case(
                    test_case,
                    policy=policy,
                    execution_backend=execution_backend,
                    delta=cell_delta,
                    root_seed=seed,
                    **({"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}),
                    **({"capture_oracle_incompletable": True} if family=="pour_manner" else {}),
                    **({"rollout_observer": lambda *values, uid=test_case.uid: rollout_observer(uid, *values)}
                       if rollout_observer is not None else {}),
                )
                for test_case in test_cases
            ]
        elif rollout_observer is not None:
            reports = [
                run_test_case(
                    test_case, policy=policy, execution_backend=execution_backend, delta=cell_delta,
                    root_seed=seed,
                    rollout_observer=lambda *values, uid=test_case.uid: rollout_observer(uid, *values),
                    **({"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}),
                )
                for test_case in test_cases
            ]
        elif (
            test_cases
            and (
                workers > 1
                or threading.current_thread() is not threading.main_thread()
            )
        ):
            reports = _run_test_cases_parallel(
                test_cases,
                policy,
                execution_backend=execution_backend,
                delta=cell_delta,
                workers=workers,
                root_seed=seed,
                batch=batch,
                batch_mode=batch_mode,
                rollout_dir=resume_directory,
                resume_identity=resume_identity,
                progress_logger=progress_logger,
                **({"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}),
            )
        elif (
            type(policy) is HeuristicVideoReader
            and execution_backend == "spec"
            and len(test_cases) > 1
        ):
            # ``spawn`` is deliberate: a caller may already have created an
            # OSMesa context (for example an earlier render test), which makes
            # forking the process unsafe.
            with ProcessPoolExecutor(
                max_workers=min(2, len(test_cases)),
                mp_context=multiprocessing.get_context("spawn"),
            ) as executor:
                reports = list(
                    executor.map(
                        _run_videoreader_test_case,
                        test_cases,
                        [execution_backend] * len(test_cases),
                        [cell_delta] * len(test_cases),
                        [seed] * len(test_cases),
                    )
                )
        elif (
            type(policy) is GoalImageMatcher
            and execution_backend == "spec"
            and len(test_cases) > 1
        ):
            with ProcessPoolExecutor(
                max_workers=min(2, len(test_cases)),
                mp_context=multiprocessing.get_context("spawn"),
            ) as executor:
                reports = list(
                    executor.map(
                        _run_goal_image_test_case,
                        test_cases,
                        [execution_backend] * len(test_cases),
                        [cell_delta] * len(test_cases),
                        [seed] * len(test_cases),
                    )
                )
        else:
            reports = [
                run_test_case(
                    test_case,
                    policy=policy,
                    execution_backend=execution_backend,
                    delta=cell_delta,
                    root_seed=seed,
                    **({"instruction_cache_dir": instruction_cache_dir} if instruction_cache_dir is not None else {}),
                )
                for test_case in test_cases
            ]
        reports_by_cell[cell_name] = [*reports, *preflight_infra_reports]
    all_test_cases = [test_case for test_cases in reports_by_cell.values() for test_case in test_cases]
    admitted_total = sum(
        int(block["admitted"]) for block in completability_by_cell.values()
    )
    excluded_total = sum(
        int(block["excluded"]) for block in completability_by_cell.values()
    )
    candidate_total = admitted_total + excluded_total
    completability = {
        "rate": admitted_total / candidate_total,
        "admitted": admitted_total,
        "excluded": excluded_total,
        "excluded_seeds": [
            test_case_seed
            for block in completability_by_cell.values()
            for test_case_seed in block["excluded_seeds"]
        ],
        "excluded_incompletable": sum(
            int(block["excluded_incompletable"])
            for block in completability_by_cell.values()
        ),
        "excluded_infra": sum(
            int(block["excluded_infra"])
            for block in completability_by_cell.values()
        ),
        "incompletable_seeds": [
            test_case_seed
            for block in completability_by_cell.values()
            for test_case_seed in block["incompletable_seeds"]
        ],
        "infra_seeds": [
            test_case_seed
            for block in completability_by_cell.values()
            for test_case_seed in block["infra_seeds"]
        ],
    }
    aggregate = (
        _aggregate_test_cases(all_test_cases, use_reported_margin_gate=True)
        if isinstance(reported_delta, dict)
        else _aggregate_test_cases(all_test_cases, reported_delta)
    )
    aggregate["exclusion_rate"] = excluded_total / candidate_total
    return {
        "schema": RESULTS_SCHEMA,
        "provenance": provenance,
        "budget_protocol_scope": ("control_rate_robot_d183" if execution_backend == "robot" and getattr(policy, "control_rate_budget", False) is True else "legacy_action_diagnostic"),
        "instruction_split": instruction_split,
        **({"model_configuration": model_configuration} if model_configuration is not None else {}),
        "family": family,
        **({"mission_type": mission_type} if family=="block_build" else {}),
        **({"connection_count":connection_count} if family=='switchboard' else {}),
        **({"difficulty_profile": difficulty_profile} if difficulty_profile else {}),
        "execution_backend": execution_backend,
        **({"end_effector": end_effector} if family in end_effector_families else {}),
        "policy": type(policy).__name__,
        "cheating": bool(getattr(policy, "cheating", False)),
        "seed": int(seed),
        "n_test_cases_per_cell": n_candidates,
        **(
            {
                "n_test_cases_requested": n_test_cases,
                "bank_present": n_candidates,
                "bank_missing_seeds": list(bank_missing_seeds),
                "test_case_admission": _test_case_admission_block(nonexclusive_seeds, untransformable_seeds),
            }
            if bank_seeds is not None
            else {}
        ),
        "margin_delta": reported_delta,
        "batch": batch,
        "batch_mode": batch_mode if batch else None,
        "completability_filter": filter_enabled,
        "completability": completability,
        "per_cell": {
            cell: {
                "margin_delta": deltas_by_cell[cell],
                **_aggregate_test_cases(test_cases, deltas_by_cell[cell]),
                "exclusion_rate": (
                    completability_by_cell[cell]["excluded"] / n_candidates
                ),
                "completability": completability_by_cell[cell],
                "test_cases": test_cases,
            }
            for cell, test_cases in reports_by_cell.items()
        },
        "aggregate": aggregate,
    }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _run_git(args: Sequence[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[2],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    # Empty stdout is a valid answer (a clean `git status --porcelain`);
    # only a failed invocation maps to None.
    return result.stdout.strip()


def _git_provenance() -> dict[str, Any]:
    status = _run_git(["status", "--porcelain"])
    commit = _run_git(["rev-parse", "HEAD"])
    return {
        "commit": commit or None,
        "dirty": None if status is None else bool(status),
    }


def _package_versions() -> dict[str, str | None]:
    packages = ("mujoco", "robosuite", "numpy", "Pillow", "torch", "lerobot",
                "mink", "toppra", "scipy", "qpsolvers", "quadprog")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            if package == "numpy":
                versions[package] = np.__version__
            else:
                versions[package] = None
    return versions


def _env_thread_vars() -> dict[str, str | None]:
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MUJOCO_GL",
        "PYOPENGL_PLATFORM",
    )
    return {name: os.environ.get(name) for name in names}


def _timeout_env_values(family: str | None = None) -> dict[str, Any]:
    return {
        "env": {
            RENDER_TIMEOUT_ENV: os.environ.get(RENDER_TIMEOUT_ENV),
            ROLLOUT_TIMEOUT_ENV: os.environ.get(ROLLOUT_TIMEOUT_ENV),
        },
        "seconds": {
            "render": _render_timeout_seconds(),
            "rollout": _rollout_timeout_seconds(family),
        },
    }


def _module_digest(module_name: str) -> dict[str, Any]:
    try:
        module = __import__(module_name, fromlist=["__name__"])
        path = inspect.getsourcefile(module)
    except Exception as exc:
        return {"module": module_name, "path": None, "sha256": None, "error": str(exc)}
    if path is None:
        return {"module": module_name, "path": None, "sha256": None}
    source = Path(path)
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    except OSError as exc:
        return {
            "module": module_name,
            "path": str(source),
            "sha256": None,
            "error": str(exc),
        }
    return {"module": module_name, "path": str(source), "sha256": digest}


def _module_hashes(family: Any) -> dict[str, Any]:
    if not isinstance(family, str) or not family:
        return {}
    from vifbench.eval.family_registry import family_package

    root = family_package(family)
    return {
        "generator": _module_digest(f"{root}.generator"),
        "evaluator": _module_digest(f"{root}.evaluator"),
    }


def _runtime_file_paths(family: str | None) -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    paths = set((root / "vifbench").rglob("*.py"))
    paths.add(root / "vifbench/eval/step_budgets.json")
    paths.update((root / "vifbench/families").rglob("*budget*.json"))
    if family == "block_build":
        paths.update(path for path in (root / "vifbench/families/block_build/native_box").rglob("*")
                     if path.is_file())
    assets = root / "assets"
    if assets.is_dir():
        paths.update(path for path in assets.rglob("*") if path.is_file())
    scripts_root = root / "scripts"
    for module in tuple(sys.modules.values()):
        source = _source_path(module)
        if (
            source is not None
            and source.suffix == ".py"
            and source.parent == scripts_root
        ):
            paths.add(source)
    paths.update(scripts_root.glob("eval_*.py"))
    paths.update(
        path
        for path in (
            scripts_root / "vif_report.py",
            scripts_root / "policy_server_common.py",
            scripts_root / "pi05_lerobot_compat.py",
            scripts_root / "pi05_policy_server.py",
            scripts_root / "pi05_vif_server.py",
        )
        if path.is_file()
    )
    return sorted(path for path in paths if path.is_file())


def _runtime_file_hashes(family: str | None) -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in _runtime_file_paths(family)
    }


def _runtime_signature_payload(family: str | None) -> dict[str, Any]:
    from vifbench.eval.audit_evidence import _render_settings

    file_hashes = _runtime_file_hashes(family)
    collider = {}
    if family == "block_build":
        from vifbench.families.block_build.collision import binding
        collider = {"construction_collider": binding()}
    runtime_digest = hashlib.sha256(
        canonical_json({"files": file_hashes, **collider} if collider else file_hashes).encode("utf-8")
    ).hexdigest()
    git = _git_provenance()
    return {
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "dirty_digest": runtime_digest if git.get("dirty") else None,
        "runtime_digest": runtime_digest,
        "runtime_file_hashes": file_hashes,
        "render_settings": _render_settings(),
        "timeout_env": _timeout_env_values(family),
        "package_versions": _package_versions(),
        **collider,
    }


def _server_identity_fields(
    server_identity: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(server_identity, Mapping):
        return {"server_identity": None}
    identity = _jsonable(server_identity)
    alignment = (
        identity.get("dataset_alignment_tag")
        or identity.get("observation_action_alignment")
        or identity.get("alignment")
    )
    checkpoint_sha256 = (
        identity.get("checkpoint_sha256")
        or identity.get("checkpoint_digest")
    )
    return {
        "server_identity": identity,
        "dataset_alignment_tag": alignment,
        "checkpoint_sha256": checkpoint_sha256,
    }


# --------------------------------------------------------- instruction split
# A held-out number that does not say which split it ran under cannot be
# audited from its own artefact.  That is exactly how the bookcase v2 defect
# survived: bookcase read 97.1% contaminated without VIF_BOOKCASE_SPLIT and
# 0.0% with it, and the result JSON could not tell the two apart -- the only
# evidence was a line in a launch script, which no reader of the paper has.
# So every result now records the split configuration AND enough of the
# split's identity to reconstruct exactly which instructions were held out.
#
# A result file with no "instruction_split" block predates this mechanism,
# which means its active instruction split cannot be established from it.
SPLIT_PROVENANCE_SCHEMA = "vifbench.instruction_split.v2"


def _lamp_goalbank_provenance(profile: str) -> dict[str, Any]:
    """Recorded physical witnesses used by the lamp's current sampler."""

    import json as _json

    try:
        from vifbench.families.desk_lamp import shape as _shape

        key = "easy" if profile == "easy" else "base"
        path = str(_shape.goalbank_path(key))
        entry: dict[str, Any] = {"selected_by": "VIF_LAMP_SPLIT", "path": path}
        entry["role"] = "recorded_reachability_witnesses"
        with open(path, encoding="utf-8") as handle:
            meta = _json.load(handle).get("meta", {})
        for field in ("quant", "split", "split_salt", "split_permille",
                      "split_permille_superseded", "split_unit",
                      "test_case_formation", "seed_block", "no_new_rollouts",
                      "profile", "built", "derived_from"):
            if field in meta:
                entry[field] = meta[field]
        return entry
    except Exception as exc:                                   # noqa: BLE001
        return {"error": repr(exc)[:200]}


def _instruction_split_provenance(family: Any = None, difficulty_profile: str | None = None) -> dict[str, Any]:
    """The split configuration in force, plus each split's own identity.
    ``family`` may be a difficulty row ("desk_lamp_easy") or the package family
    with its ``difficulty_profile`` (what run_cells reports)."""

    name = str(family) if isinstance(family, str) and family else ""
    base, profile = split_family_id(name) if name else ("", None)
    if difficulty_profile:
        profile = str(difficulty_profile)
    block: dict[str, Any] = {"schema": SPLIT_PROVENANCE_SCHEMA, "active": False}

    from vifbench.core import splits as _splits

    split_variables = {
        "wandwork": "VIF_WANDWORK_SPLIT",
        "pour_manner": "VIF_POUR_SPLIT",
        "coloring": "VIF_COLORING_SPLIT",
        "organize": "VIF_ORGANIZE_SPLIT",
        "train_cargo": "VIF_TRAIN_CARGO_SPLIT",
        "block_build": "VIF_BLOCK_BUILD_SPLIT",
        "winding_trace": "VIF_WINDING_SPLIT",
        "fastener_press": "VIF_FASTENER_PRESS_SPLIT",
        "bookcase_shelves": "VIF_BOOKCASE_SPLIT",
        "box_modules": "VIF_BOX_SPLIT",
        "desk_lamp": "VIF_LAMP_SPLIT",
        "paper_cut": "VIF_PAPER_SPLIT",
        "touch_in_order": "VIF_TOUCH_SPLIT",
    }
    env = {variable: os.environ.get(variable, "") for variable in split_variables.values()}
    block["env"] = env
    train_range = os.environ.get(_splits.TRAIN_SEEDS_ENV, "").strip() or _splits.DEFAULT_TRAIN_SEEDS
    train_source = _splits.TRAIN_SEEDS_ENV if os.environ.get(_splits.TRAIN_SEEDS_ENV, "").strip() else "default"
    for family, variable in split_variables.items():
        block[family] = {
            "env": variable,
            "value": (env[variable] or "train") if family=="pour_manner" else env[variable],
            "mode": (env[variable].strip().lower() or "train") if family=="pour_manner" else (env[variable].strip().lower() or "none"),
            "variable_source": variable,
            "train_seed_range": None,
            "train_seeds": None,
            "train_seed_source": "instruction_partition",
            "train_seed_range_scope": "independent_of_scene_seed",

        }

    block["pour_manner"].update({"mode":env["VIF_POUR_SPLIT"].strip().lower() or "train",
        "mechanism_present":True,"train_seed_range":"0:600","train_seed_range_scope":"published_finite_scene_bank"})
    coverage_families = ("winding_trace", "fastener_press")
    configured_seeds = list(_splits.parse_seed_ranges(train_range))
    block["configured_train_seeds"] = {
        "range": train_range,
        "seeds": configured_seeds,
        "source": train_source,
        "variable": _splits.TRAIN_SEEDS_ENV,
        "applies_to": list(coverage_families),
    }
    for family in coverage_families:
        block[family].update({
            "train_seed_range": train_range,
            "train_seeds": configured_seeds,
            "train_seed_source": train_source,
            "train_seed_range_scope": "training_coverage_window",
        })

    def population_file(path: Path, *, kind: str) -> dict[str, Any]:
        # Stream the bytes for identity without loading/parsing a goal bank.
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return {"kind": kind, "path": str(path), "sha256": digest.hexdigest()}

    block["paper_cut"].update({
        "train_seed_source": "recorded_training_arrangements",
        "train_seed_range_scope": "recorded_arrangements_without_an_enforced_seed_window",
    })
    if base == "paper_cut":
        try:
            from vifbench.families.paper_cut import placement as _paper_placement

            block["paper_cut"].update({
                "mode": _paper_placement.split_mode(),
                "effective_mode": _paper_placement.split_mode(),
                "heldout_rule": "outside every source-trained arrangement's closed 20 mm success region; canonical upright yaw",
                "scene_mission_reuse": "exact source-trained arrangements",
            })
            path = Path(_paper_placement.__file__).with_name(_paper_placement.TRAIN_ARRANGEMENTS_FILE)
            population = population_file(path, kind="recorded_training_arrangements")
            # Source descriptions are retained verbatim; the hard row's bank
            # does not declare an exact scene-seed range.
            population["declared_sources"] = json.loads(path.read_text(encoding="utf-8")).get("source", {})
            block["paper_cut"]["training_population"] = population
        except Exception as exc:                               # noqa: BLE001
            block["paper_cut"]["error"] = repr(exc)[:200]

    block["desk_lamp"].update({
        "train_seed_source": "frozen_source_training_references",
        "train_seed_range_scope": "source_reconstruction_not_external_kept_episode_audit",
    })
    if base == "desk_lamp":
        try:
            from vifbench.families.desk_lamp import continuous as _lamp_continuous

            row = "easy" if profile == "easy" else "base"
            path = _lamp_continuous.MANIFEST_PATH
            block["desk_lamp"]["training_population"] = {
                **population_file(path, kind="frozen_source_training_references"), "profile": row,
                **_lamp_continuous.training_counts(row),
            }
        except Exception as exc:                               # noqa: BLE001
            block["desk_lamp"]["error"] = repr(exc)[:200]

    from vifbench.families.organize.split import SEED_RANGES
    import hashlib as _hashlib
    organize_schedule=Path(__file__).resolve().parents[1]/"families/organize/allocation.json"
    block["organize"].update({"mission_type":os.environ.get("VIF_ORGANIZE_MISSION_TYPE","copy_placement"),
                              "train_seed_range":"10000-10599","train_seeds":list(range(10000,10600)),
                              "train_seed_source":"published_schedule","train_seed_range_scope":"fixed_schedule",
                              "seed_ranges":SEED_RANGES,"allocation_sha256":_hashlib.sha256(organize_schedule.read_bytes()).hexdigest()})

    try:
        from vifbench.families.bookcase_shelves import slots as _receptacles

        entry: dict[str, Any] = {
            "env": "VIF_BOOKCASE_SPLIT",
            "value": env["VIF_BOOKCASE_SPLIT"],
        }
        entry["held_out_subsets"] = len(_receptacles.HELD_OUT_SUBSETS)
        entry["universe"] = len(_receptacles._all_subsets())
        entry["mechanism_present"] = True
        if base == "bookcase_shelves" and profile == "hard":
            # bookcase_hard: the same variable drives a hashed split
            # over the full 4-5 board target (plus "heldout_scene" = recorded targets)
            from vifbench.families.bookcase_shelves import hard as _hard

            entry["hard"] = _hard.split_provenance()
        block["bookcase_shelves"].update(entry)
    except Exception as exc:                                   # noqa: BLE001
        block["bookcase_shelves"]["error"] = repr(exc)[:200]

    try:
        from vifbench.families.box_modules import split as _box_split

        block["box_modules"].update({
            "env": _box_split.SPLIT_ENV,
            "value": env["VIF_BOX_SPLIT"],
            "rng_seed": _box_split.HELD_OUT_RNG_SEED,
            "held_out_sizes": dict(_box_split.HELD_OUT_SIZES),
            "held_out_profiles": {
                row: sorted("".join(str(h) for h in prof)
                            for prof in _box_split.held_out_profiles(row))
                for row in sorted(_box_split.HELD_OUT_SIZES)
            },
        })
    except Exception as exc:                                   # noqa: BLE001
        block["box_modules"]["error"] = repr(exc)[:200]

    try:
        from vifbench.families.desk_lamp import split as _lamp_split
        from vifbench.families.desk_lamp import continuous as _lamp_continuous
        from vifbench.families.desk_lamp import common as _lamp_common

        row = profile or "base"
        lamp: dict[str, Any] = {
            "env": _lamp_split.SPLIT_ENV,
            "value": env["VIF_LAMP_SPLIT"],
            "row": row,
            "unit": "continuous_head_height_and_beam_direction",
            "sampler": _lamp_continuous.SAMPLER_VERSION,
            "heldout_rule": "outside every source-trained goal's closed 30 mm / 15 degree success region",
            "training_filter": "frozen source references; external kept episodes not audited",
            "scene_mission_reuse": "exact source-trained goals",
            "eval_test_case_formation": "continuous goal draws conditioned on recorded physical support and exclusive siblings",
            "archive_mode": False,
            "effective_mode": _lamp_split.split_mode(),
            "mode": _lamp_split.split_mode(),
            "instruction_scene_transform": _lamp_common.demo_transform_mode(),
        }
        # resolving a bank parses a multi-MB file; only do it on a lamp run
        if base == "desk_lamp":
            lamp["goalbank"] = _lamp_goalbank_provenance(profile or "base")
        block["desk_lamp"].update(lamp)
    except Exception as exc:                                   # noqa: BLE001
        block["desk_lamp"]["error"] = repr(exc)[:200]

    try:
        from vifbench.families.touch_in_order import split as _touch_split

        block["touch_in_order"].update(_touch_split.provenance())
    except Exception as exc:                                   # noqa: BLE001
        block["touch_in_order"]["error"] = repr(exc)[:200]

    block["active"] = base in ("pour_manner", "desk_lamp", "paper_cut") or any(value.strip().lower() not in ("", "none") for value in env.values())
    if base == "coloring":
        from vifbench.families.coloring.split import SEED_RANGES, split_mode

        block["coloring"].update(mode=split_mode(), train_seed_range="0-599",
                                 train_seeds=list(range(600)), train_seed_source="fixed_coloring_allocation",
                                 split_seed_ranges={k:list(v) for k,v in SEED_RANGES.items()})
        block["active"] = True
    if base == "wandwork":
        from vifbench.families.wandwork.split import SEED_RANGES, split_mode
        block["wandwork"].update(mode=split_mode(), train_seed_range="10000-10599",
            train_seeds=list(range(10000,10600)),train_seed_source="fixed_wandwork_allocation",
            split_seed_ranges={k:list(v) for k,v in SEED_RANGES.items()})
        block["active"]=True

    return block


def build_provenance(
    *,
    family: Any = None,
    difficulty_profile: str | None = None,
    argv: Sequence[str] | None = None,
    server_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a serializable run-provenance block for public result JSON."""

    family_name = family if isinstance(family, str) and family else None
    runtime = _runtime_signature_payload(family_name)
    return {
        "schema": "vifbench.provenance.v1",
        "created_at_utc": _utc_now(),
        "argv": list(sys.argv if argv is None else argv),
        "git": {
            "commit": runtime["git_commit"],
            "dirty": runtime["git_dirty"],
            "dirty_digest": runtime["dirty_digest"],
        },
        "env_thread_vars": _env_thread_vars(),
        "timeout_env": runtime["timeout_env"],
        "package_versions": runtime["package_versions"],
        "module_hashes": _module_hashes(family),
        "runtime_digest": runtime["runtime_digest"],
        "runtime_file_hashes": runtime["runtime_file_hashes"],
        **({"construction_collider": runtime["construction_collider"]} if "construction_collider" in runtime else {}),
        "render_settings": runtime["render_settings"],
        "instruction_split": _instruction_split_provenance(family, difficulty_profile),
        **_server_identity_fields(server_identity),
    }


def attach_provenance(
    results: Mapping[str, Any],
    *,
    argv: Sequence[str] | None = None,
    server_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy evaluation-time provenance and add explicit serialization metadata."""

    payload = dict(_jsonable(results))
    if not isinstance(payload.get("provenance"), dict):
        raise ValueError("results require an evaluation-time provenance snapshot")
    if argv is not None:
        payload["provenance"]["argv"] = list(argv)
    if server_identity is not None:
        payload["provenance"].update(_server_identity_fields(server_identity))
    if "model_configuration" in payload and isinstance(payload["provenance"], dict):
        payload["provenance"]["model_configuration"] = payload["model_configuration"]
    if "instruction_split" in payload and isinstance(payload["provenance"], dict):
        payload["provenance"]["instruction_split"] = payload["instruction_split"]
    if "test_case_admission" in payload and isinstance(payload["provenance"], dict):
        payload["provenance"].setdefault("test_case_admission", payload["test_case_admission"])
    return payload


def write_results(
    results: Mapping[str, Any],
    label: str,
    output_dir: str | Path = "out/eval",
    *,
    argv: Sequence[str] | None = None,
    server_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Write label-named JSON with strict finite values and run provenance."""

    if not isinstance(label, str) or not _LABEL.fullmatch(label) or label in {".", ".."}:
        raise ValueError("label must use only letters, digits, '.', '_', and '-'")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{label}.json"
    payload = attach_provenance(
        results,
        argv=argv,
        server_identity=server_identity,
    )
    payload["label"] = label
    output.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return output


def split_test_cases(
    test_cases: Sequence[TestCase],
    fractions: Mapping[str, float] | Sequence[float],
    seed: int,
) -> dict[str, list[TestCase]]:
    """Deterministically split whole matched test_cases (never sibling tasks)."""

    if isinstance(fractions, Mapping):
        names = list(fractions)
        values = [float(fractions[name]) for name in names]
    else:
        values = [float(value) for value in fractions]
        names = (
            ["train", "test"]
            if len(values) == 2
            else ["train", "val", "test"]
            if len(values) == 3
            else [f"split_{index}" for index in range(len(values))]
        )
    if not names or len(names) != len(set(names)):
        raise ValueError("splits require unique names")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("split fractions must be finite and non-negative")
    if not math.isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split fractions must sum to one")
    ordered = sorted(
        test_cases,
        key=lambda test_case: hashlib.sha256(f"{seed}:{test_case.uid}".encode()).hexdigest(),
    )
    exact = [len(ordered) * value for value in values]
    counts = [int(math.floor(value)) for value in exact]
    remainder = len(ordered) - sum(counts)
    priority = sorted(
        range(len(names)), key=lambda index: (-(exact[index] - counts[index]), index)
    )
    for index in priority[:remainder]:
        counts[index] += 1
    result: dict[str, list[TestCase]] = {}
    offset = 0
    for name, count in zip(names, counts):
        result[name] = ordered[offset : offset + count]
        offset += count
    return result


__all__ = [
    "EvaluationConfigurationError",
    "RESULTS_SCHEMA",
    "run_cells",
    "run_rollout",
    "run_test_case",
    "split_test_cases",
    "attach_provenance",
    "build_provenance",
    "write_results",
]

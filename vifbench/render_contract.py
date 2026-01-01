"""The render/physics contract that recorded media and frozen test cases are bound to.

A recorded video instruction or frozen test case is a function of

  (a) the environment and mission content  -> the test case uid
  (b) the code and assets that render and simulate its family -> ``RENDER_CONTRACT_VERSION`` here
  (c) the runtime (library versions, GL render backend, render settings).

(b) is an explicit version per contract key: ``shared`` (the robot tabletop render/physics stack every family runs
through) and one key per family (its family package and arm execution backend). ``render_contract.lock.json``
records, per key, the sha256 of exactly the files its globs select (``CONTRACT_FILES``). After a change to any of
those files:

  1. bump ``RENDER_CONTRACT_VERSION[key]`` for every key whose hash changed (frozen cases and recordings of that
     family are then rejected, as they must be);
  2. ``python -m vifbench.render_contract --relock`` (refuses to record a new hash under an old version, and refuses
     to reuse a version). ``python -m vifbench.render_contract`` checks the lock.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

RENDER_CONTRACT_VERSION: dict[str, int] = {
    "jump_start": 22,
    "block_build": 67,
    "bookcase_shelves": 25,
    "box_modules": 24,
    "coloring": 41,
    "desk_lamp": 23,
    "organize": 183,
    "paper_cut": 21,
    "pour_manner": 36,
    "shared": 91,
    "touch_in_order": 23,
    "train_cargo": 37,
    "wandwork": 130,
}

# The robot tabletop stack: every family's generator, materialization, render
# and robot replay runs through these (closure of a render + replay, measured
# with an audit hook; the runner imports touch_in_order and winding_trace for
# every family, robot.py the toy builders).
_SHARED = (
    "assetgen/*.py",
    "assets/backdrop_props/**",
    "vifbench/__init__.py",
    "vifbench/action_contract.py",
    "vifbench/core/*.py",
    "vifbench/envs/*.py",
    "vifbench/motion/**",
    "vifbench/eval/__init__.py",
    "vifbench/eval/api.py",
    "vifbench/eval/budgets.py",
    "vifbench/eval/step_budgets.json",
    "vifbench/eval/margins.py",
    "vifbench/eval/metrics.py",
    "vifbench/eval/mllm_planner.py",
    "vifbench/eval/reference.py",
    "vifbench/eval/runner.py",
    "vifbench/eval/splits.py",
    "vifbench/eval/split_reference.json",
    "vifbench/eval/family_registry.py",
    "vifbench/eval/vla_client.py",
    "vifbench/proprioception.py",
    "vifbench/families/__init__.py",
    "vifbench/families/recorded_goals.py",
    "vifbench/families/winding_trace/**",
)
# touch_in_order's own files (its family package, the toys and the touch motion
# settings of RobotTabletopEnv).  Every family's runner / robot execution backend imports
# them, but outside a touch environment only two applicability checks in
# touch_toys.py run, so a touch change bumps "touch_in_order" alone.
_TOUCH = (
    "vifbench/families/touch_in_order/**",
    "vifbench/envs/touch_toys.py",
    "vifbench/envs/toys.py",
    "vifbench/envs/touch_robot.py",
)
# env modules that belong to one family (or to none of the furniture families)
_FAMILY_ENVS = {
    "bookcase_shelves": ("vifbench/envs/bookcase_arm.py",),
    "box_modules": ("vifbench/envs/box_arm.py",),
    "desk_lamp": ("vifbench/envs/lamp_ball.py",),
    "paper_cut": ("vifbench/envs/paper_cut_arm.py",),
}
# The bookcase and box arm envs import this module on every control frame.
_ECHO_DART = "vifbench/families/furniture_echo_dart.py"
_OTHER_ENVS = (
    "vifbench/envs/human_hand.py", "vifbench/envs/block_support_observation.py",
    "vifbench/envs/observed_block_state.py",
)
# These families validate a measured budget against every environment module.
# Hashing those files is an observed render/replay dependency, even when the
# corresponding environment is not executed in the scene.
_BUDGET_ENV_FILES = (tuple(p for ps in _FAMILY_ENVS.values() for p in ps) + _OTHER_ENVS + (_ECHO_DART,)
                     + tuple(p for p in _TOUCH if not p.endswith("/**")))
_BLOCK_BUDGET_PRODUCERS = (
    "scripts/qualify_block_build.py",
    "scripts/measure_block_construction_budget.py",
    "scripts/merge_block_construction_reports.py",
    "scripts/summarize_block_construction_prefix.py",
)
CONTRACT_FILES: dict[str, dict[str, tuple[str, ...]]] = {
    # The validation receipt names the test run that admitted the budgets, so it is left out of the
    # contract it would otherwise be part of. Mechanics and qualified budgets stay bound.
    "jump_start": {"include": ("vifbench/families/jump_start/**",),
                   "exclude": ("vifbench/families/jump_start/validation.json",)},
    "wandwork": {"include": ("vifbench/families/wandwork/**",), "exclude": ()},
    "coloring": {"include": ("vifbench/families/coloring/**", "vifbench/motion/**",
                              "vifbench/action_contract.py"), "exclude": ()},
    "shared": {"include": _SHARED,
               "exclude": tuple(p for ps in _FAMILY_ENVS.values() for p in ps) + _OTHER_ENVS
               + tuple(p for p in _TOUCH if not p.endswith("/**"))},
    "pour_manner": {"include": ("vifbench/families/pour_manner/**",), "exclude": ()},
    "organize": {"include": ("vifbench/families/organize/**", "vifbench/motion/**", "vifbench/action_contract.py") + _TOUCH, "exclude": ()},
    "touch_in_order": {"include": _TOUCH, "exclude": ()},
    "train_cargo": {"include": ("vifbench/families/train_cargo/**", "vifbench/action_contract.py", "vifbench/motion/**", "vifbench/envs/setpoint_guard.py") + _BUDGET_ENV_FILES, "exclude": ()},
    "block_build": {"include": ("vifbench/families/block_build/**", "vifbench/envs/setpoint_guard.py") + _BUDGET_ENV_FILES + _BLOCK_BUDGET_PRODUCERS, "exclude": ()},
    "bookcase_shelves": {"include": ("vifbench/families/bookcase_shelves/**", "vifbench/families/box_modules/**",)
                         + _FAMILY_ENVS["bookcase_shelves"] + (_ECHO_DART,), "exclude": ()},
    "box_modules": {"include": ("vifbench/families/box_modules/**",) + _FAMILY_ENVS["box_modules"] + (_ECHO_DART,), "exclude": ()},
    "desk_lamp": {"include": ("vifbench/families/desk_lamp/**", "vifbench/families/furniture_reservation.py",) + _FAMILY_ENVS["desk_lamp"], "exclude": ()},
    "paper_cut": {"include": ("vifbench/families/paper_cut/**", "assets/objects/**",) + _FAMILY_ENVS["paper_cut"],
                  "exclude": ()},
}
LOCK = Path(__file__).with_name("render_contract.lock.json")
ROOT = Path(__file__).resolve().parents[1]


def family_of(family_variant: str) -> str:
    """The contract family of a family row (``bookcase_hard`` -> ``bookcase_shelves``)."""
    from vifbench.eval.runner import split_family_id

    family, _ = split_family_id(str(family_variant))
    if family not in RENDER_CONTRACT_VERSION or family == "shared":
        raise ValueError(f"no render contract for family row {family_variant!r} (family {family!r})")
    return family


def contract(family_variant: str) -> dict[str, Any]:
    """The contract versions a cache of this family row is bound to."""
    family = family_of(family_variant)
    return {"family": family, "shared": RENDER_CONTRACT_VERSION["shared"], "version": RENDER_CONTRACT_VERSION[family]}


def _ignored(rel: str) -> bool:
    return "__pycache__" in rel.split("/") or rel.endswith((".pyc", ".pyo"))


def contract_files(root: Path, key: str, files: dict | None = None) -> list[str]:
    """Repo-relative paths selected by ``key``'s globs (``**`` = any depth)."""
    spec = (files or CONTRACT_FILES)[key]
    root = Path(root)
    out: set[str] = set()
    for pattern in spec["include"]:
        if pattern.endswith("/**"):
            base = root / pattern[:-3]
            found = [p for p in base.rglob("*") if p.is_file()] if base.is_dir() else []
        else:
            found = [p for p in root.glob(pattern) if p.is_file()]
        out.update(p.relative_to(root).as_posix() for p in found)
    return sorted(p for p in out if not _ignored(p)
                  and not any(fnmatch.fnmatchcase(p, x) for x in spec["exclude"]))


def files_sha256(root: Path, key: str, files: dict | None = None) -> str:
    h = hashlib.sha256()
    for rel in contract_files(root, key, files):
        fh = hashlib.sha256()
        with open(Path(root) / rel, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                fh.update(block)
        h.update(f"{rel}\0{fh.hexdigest()}\n".encode())
    return h.hexdigest()


def check(root: Path = ROOT, versions: dict | None = None, lock: dict | None = None,
          files: dict | None = None) -> list[str]:
    """Problems: a key whose files changed (or whose version moved) without relocking."""
    versions = versions or RENDER_CONTRACT_VERSION
    lock = lock if lock is not None else json.loads(LOCK.read_text())
    problems = []
    for key in sorted(set(versions) | set(lock["keys"])):
        entry = lock["keys"].get(key)
        if key not in versions or entry is None:
            problems.append(f"{key}: in only one of RENDER_CONTRACT_VERSION / the lock")
            continue
        digest = files_sha256(root, key, files)
        if digest != entry["files_sha256"]:
            if versions[key] == entry["version"]:
                problems.append(f"{key}: render/physics files changed without a version bump: bump "
                                f"RENDER_CONTRACT_VERSION[{key!r}] (now {versions[key]}) and run "
                                f"`python -m vifbench.render_contract --relock`")
            else:
                problems.append(f"{key}: version bumped to {versions[key]}; record it with --relock")
        elif versions[key] != entry["version"]:
            problems.append(f"{key}: version {versions[key]} != locked {entry['version']} but the files are unchanged")
    return problems


def relock(root: Path = ROOT, versions: dict | None = None, lock: dict | None = None,
           files: dict | None = None) -> dict:
    """The new lock; raises when a changed key keeps its version or a version is reused."""
    versions = versions or RENDER_CONTRACT_VERSION
    lock = lock if lock is not None else (json.loads(LOCK.read_text()) if LOCK.exists() else
                                          {"schema": "vifbench.render_contract_lock.v1", "keys": {}})
    keys = {}
    for key, version in versions.items():
        digest = files_sha256(root, key, files)
        entry = lock["keys"].get(key)
        history = list(entry.get("history", [])) if entry else []
        if entry and digest != entry["files_sha256"]:
            if version == entry["version"]:
                raise ValueError(f"{key}: files changed; bump RENDER_CONTRACT_VERSION[{key!r}] first")
            if any(h["version"] == version for h in history):
                raise ValueError(f"{key}: version {version} was used before")
            history.append({"version": entry["version"], "files_sha256": entry["files_sha256"]})
        elif entry and version != entry["version"]:
            history.append({"version": entry["version"], "files_sha256": entry["files_sha256"]})
        keys[key] = {"version": version, "files_sha256": digest,
                     "files": len(contract_files(root, key, files)), "history": history}
    return {"schema": "vifbench.render_contract_lock.v1", "keys": keys}


def closure(family_variant: str, root: Path = ROOT, with_calls: bool = False):
    """Repo files read (opened or imported) by one c2 video instruction render plus
    three policy actions and fixed-budget settling in its c1 test scene."""
    root = Path(root).resolve()
    seen: set[str] = set()

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            try:
                p = Path(os.fsdecode(args[0])).resolve()
            except (OSError, ValueError, TypeError):
                return
            if root in p.parents:
                seen.add(p.relative_to(root).as_posix())

    sys.addaudithook(hook)
    touch_files = {str((root / rel).resolve()): rel for rel in contract_files(root, "touch_in_order")}
    touch_calls: set[tuple[str, str]] = set()

    def profiler(frame, event, arg):
        if event == "call":
            rel = touch_files.get(frame.f_code.co_filename)
            if rel is not None and frame.f_code.co_name != "<module>":
                touch_calls.add((rel, frame.f_code.co_name))

    if with_calls:
        sys.setprofile(profiler)
        import threading
        threading.setprofile(profiler)

    from vifbench.eval.runner import _materialize_one_instruction, run_rollout

    coloring = family_of(family_variant) == "coloring"
    if coloring:
        def generate(seed, cell):
            from vifbench.families.coloring.generator import generate_test_case
            return generate_test_case(seed, cell, split="heldout_scene")
    else:
        frs = sys.modules.get("furniture_replay_sanity")
        if frs is not None:
            _, generate = frs.test_case_generator(family_variant)
        else:
            from vifbench.eval.runner import split_family_id
            from vifbench.eval.splits import generate_test_case as _gen_tc
            base, profile = split_family_id(family_variant)

            def generate(seed, cell):
                return _gen_tc(base, seed, cell, split="train", profile=profile)

    test_case = None
    audit_seed = 11000 if coloring else 10000
    for d in (("d10",) if coloring else ("d2", "d1", "d3", "d7", "d4", "d5", "d6")):
        try:
            test_case, cell = generate(audit_seed, f"a1.b1.c2.{d}"), f"a1.b1.c1.{d}"
            break
        except Exception:  # noqa: BLE001 - not this row's cell
            continue
    if test_case is None:
        raise RuntimeError(f"{family_variant}: no a1.b1.c2.dN cell")
    _materialize_one_instruction(test_case, 0, render=True)
    test_case_for_policy = generate(audit_seed, cell)
    instruction = _materialize_one_instruction(test_case_for_policy, 0, render=False)

    class _Still:
        control_rate_budget = True
        requires_pixels = True

        def reset(self, policy_input):
            self.i = 0

        def act(self, obs):
            self.i += 1
            return {"done": True} if self.i > 3 else {"osc": [0.0] * 7}

    run_info: dict[str, Any] = {}
    if family_of(family_variant) in ("block_build", "train_cargo"):
        from vifbench.eval import runner
        saved_budget = runner._oracle_budget
        try:
            runner._oracle_budget = lambda *args, **kwargs: (3, "dependency_audit_only")
            trajectory, _, _ = run_rollout(test_case_for_policy, 0, instruction, _Still(), execution_backend="robot")
        finally:
            runner._oracle_budget = saved_budget
    elif coloring:
        from vifbench.eval import runner
        execute = runner._execute_rollout_timed

        def observed_execution(*args, **kwargs):
            result = execute(*args, **kwargs)
            run_info.update(result[2])
            return result

        runner._execute_rollout_timed = observed_execution
        try:
            trajectory, _, _ = run_rollout(test_case_for_policy, 0, instruction, _Still(), execution_backend="robot")
        finally:
            runner._execute_rollout_timed = execute
    else:
        trajectory, _, _ = run_rollout(test_case_for_policy, 0, instruction, _Still(), execution_backend="robot")
    if coloring and (len(trajectory.actions) != run_info.get("step_budget")
                     or run_info.get("status") != "ok" or run_info.get("stop_reason") != "fixed_horizon"
                     or run_info.get("policy_stop_reason") != "policy_done"
                     or run_info.get("policy_decisions") != 4):
        raise RuntimeError(f"coloring closure replay did not complete its fixed horizon: {run_info}")
    for module in list(sys.modules.values()):
        f = getattr(module, "__file__", None)
        if f:
            p = Path(f).resolve()
            if root in p.parents:
                seen.add(p.relative_to(root).as_posix())
    files = sorted(p for p in seen if not _ignored(p) and (root / p).is_file())
    if not with_calls:
        return files
    sys.setprofile(None)
    return files, sorted(touch_calls)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--relock", action="store_true", help="record the current file hashes (after a version bump)")
    a = ap.parse_args()
    if a.relock:
        new = relock()
        LOCK.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: (v["version"], v["files"]) for k, v in new["keys"].items()}))
    else:
        problems = check()
        print("\n".join(problems) or "render contract lock matches")
        raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()

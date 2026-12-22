"""Run public policies through the fixed-budget evaluation harness."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from functools import partial
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import tempfile
import threading
import time

import numpy as np

from . import camera, cases as case_store, results, suite
from vifbench import runtime_certification
from .bridge import RunnerBridge


def policy_seed(root_seed, rollout_seed):
    value = hashlib.sha256(f"vif-policy-v1:{root_seed}:{rollout_seed}".encode()).digest()
    return int.from_bytes(value[:8], "big") % (2**63)


def build_factory(spec):
    """Resolve factories in the process that owns the rollout."""
    if spec[0] == "server":
        from .remote import RemotePolicy

        return partial(RemotePolicy, spec[1], timeout=180.0, health=spec[2])
    if spec[0] == "factory":
        from .remote import load_factory

        return load_factory(spec[1], spec[2])
    raise ValueError("factory_spec must select a policy server or a factory")


def initial_state_sha256(env):
    """sha256 of the simulator state after reset: the tabletop env's data, its robosuite backend's, or (furniture
    families) the MuJoCo data of the env's rig."""
    data = getattr(env, "data", None)
    if data is None:
        data = getattr(getattr(getattr(env, "_backend", None), "sim", None), "data", None)
    if data is None:
        data = getattr(getattr(env, "rig", None), "d", None)
    if data is None:
        return None
    digest = hashlib.sha256()
    for name in ("qpos", "qvel", "act"):
        value = getattr(data, name, None)
        if value is not None:
            digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _metadata_case(job):
    if job["case_source"] == "frozen":
        return case_store.load_case(job["cases_dir"], job["key"], job["split"],
                                    job["scene_seed"], sibling=job["sibling"])
    from vifbench.eval import runner

    task_case = suite.generate_case(job["key"], job["split"], job["scene_seed"], job["condition"])
    budgets = [runner._oracle_budget(task_case, i, "robot", control_rate=True) for i in range(task_case.k)]
    if len(set(budgets)) != 1:
        raise ValueError("siblings must share one published step budget")
    budget, source = budgets[0]
    return case_store.Case(job["key"], job["split"], job["scene_seed"], task_case,
                           budget, None, [None] * task_case.k, "generated", None, source)


def _result_row(job, case, result, *, started, bridge=None, initial_hash=None,
                trajectory=None, final_state=None):
    from vifbench.eval import runner

    info = result.run_info
    status = info["status"]
    fulfilled = (None if status in runner.INFRA_FAILURE_STATUSES
                 else [bool(item.success) for item in result.row])
    diagnostics = bridge.diagnostics() if bridge is not None else {}
    sibling = job["sibling"]
    optional = {name: info[name] for name in
                ("stop_reason", "policy_stop_reason", "failure_type", "failure_message", "failure_provenance")
                if info.get(name) is not None}
    if case.instruction_cache is not None:
        optional["instruction_cache"] = case.instruction_cache[sibling]
    if case.initial_state_sha256 is not None:
        optional["initial_state_match"] = initial_hash == case.initial_state_sha256
    frozen_contract = getattr(case, "render_contract", None)
    current_contract = job["versions"].get("render_contract")
    if frozen_contract is not None and current_contract is not None:
        family_group = suite.FAMILIES[job["key"]]["family"]
        frozen_versions = {"shared": frozen_contract.get("shared"),
                           family_group: frozen_contract.get(family_group, frozen_contract.get("version"))}
        current_versions = {name: current_contract.get(name) for name in ("shared", family_group)}
        if all(value is not None for value in current_versions.values()):
            optional["render_contract_match"] = frozen_versions == current_versions
    return results.rollout_row(
        key=job["key"], split=job["split"], scene_seed=job["scene_seed"],
        case_uid=case.test_case.uid, sibling=sibling, rollout_seed=job["rollout_seed"],
        training_seed=job["training_seed"], status=status,
        outcome=None if fulfilled is None else results.outcome_of(fulfilled, sibling),
        fulfilled=fulfilled,
        progress=None if fulfilled is None else result.row[sibling].progress,
        controls_used=int(info.get("control_steps", 0)), step_budget=case.step_budget,
        policy_decisions=diagnostics.get("decisions", 0), case_source=case.source,
        clip_sha256=case.clip_sha256[sibling] if case.clip_sha256 else None,
        initial_state_sha256=initial_hash, budget_source=case.budget_source,
        trace_sha256=None if trajectory is None else results.digest(runner._jsonable(trajectory)),
        final_state_sha256=None if trajectory is None else results.digest(runner._jsonable(final_state)),
        versions=job["versions"], wall_s=time.monotonic() - started,
        policy_s=diagnostics.get("policy_seconds", 0.0), policy_diagnostics=diagnostics,
        certified_runtime=runtime_certification.certified(),
        uncertified_reasons=runtime_certification.mismatches() or None,
        **optional,
    )


def run_rollout(job):
    camera.environment()
    from vifbench.core.instruction import Instruction
    from vifbench.core.oracle import OracleIncompletableError, PhysicalActionIncompletableError
    from vifbench.eval import runner
    from vifbench.motion.solver import MotionPlanningError

    started = time.monotonic()
    cache_dir = job.get("instruction_cache_dir")
    generated_kwargs = {} if cache_dir is None else {"instruction_cache_dir": cache_dir}
    with suite.environment(job["key"]):
        try:
            case = (case_store.load_case(job["cases_dir"], job["key"], job["split"],
                                         job["scene_seed"], sibling=job["sibling"])
                    if job["case_source"] == "frozen" else
                    case_store.generated_case(job["key"], job["split"], job["scene_seed"],
                                              job["condition"], sibling=job["sibling"], **generated_kwargs))
        except Exception as exc:
            if job["case_source"] == "generated":
                if not isinstance(exc, (OracleIncompletableError, MotionPlanningError, runner._RenderFailure)):
                    raise
                status = runner.STATUS_RENDER_ERROR
            elif runner._is_typed_rollout_failure(exc):
                status = None
            else:
                raise
            case = _metadata_case(job)
            result = runner._failed_rollout_result(case.test_case, exc, status=status)
            return _result_row(job, case, result, started=started)
        task_case, sibling = case.test_case, job["sibling"]
        task = task_case.tasks[sibling]
        expected = "c1_text" if job["condition"] == "text" else "c2_video"
        if task.cell.c != expected:
            raise ValueError("frozen case condition differs from the requested condition")
        budget, _ = runner._oracle_budget(task_case, sibling, "robot", control_rate=True)
        if budget != case.step_budget:
            raise ValueError("case step budget differs from the published runner budget")
        frames = None if case.clips is None else case.clips[sibling]
        text = task.instruction_spec["text"] if job["condition"] == "text" else None
        instruction = Instruction(c=task.cell.c, videos=[] if frames is None else [frames],
                                  text=text, meta={"source": case.source})
        root = job["root_seed"] + job["rollout_seed"]
        harness_seed = runner._rollout_seed(root, task.cell.format(), task_case.uid, sibling)
        live = {"env": None, "initial_hash": None}

        def on_reset():
            live["initial_hash"] = initial_state_sha256(live["env"])

        bridge = RunnerBridge(build_factory(job["factory_spec"]), key=job["key"], frames=frames, text=text,
                              step_budget=case.step_budget,
                              policy_seed=policy_seed(job["root_seed"], job["rollout_seed"]),
                              use_rollout_seed=job["use_rollout_seed"], on_reset=on_reset,
                              keep_trace=job.get("trace_dir") is not None)
        trajectory = final_state = None
        try:
            with camera.capture_environments(job["key"], lambda env: live.update(env=env)):
                try:
                    trajectory, final_state, info = runner._execute_rollout_timed(
                        task_case, sibling, instruction, bridge, "robot", rollout_seed=harness_seed,
                        root_seed=root, classify_policy_errors=True)
                    if isinstance(bridge.factory_error, PhysicalActionIncompletableError):
                        raise bridge.factory_error
                    result = runner._score_executed_rollout(task_case, trajectory, final_state, info)
                except Exception as exc:
                    if isinstance(bridge.factory_error, PhysicalActionIncompletableError):
                        raise bridge.factory_error
                    if not runner._is_typed_rollout_failure(exc):
                        raise
                    result = runner._failed_rollout_result(task_case, exc)
            if job.get("trace_dir") is not None:
                _atomic_json(Path(job["trace_dir"]) / "trace_{key}_{split}_{scene_seed}_{sibling}_{rollout_seed}.json".format(
                    **{**job, "key": job["key"].replace("/", "-")}), bridge.trace())
            return _result_row(job, case, result, started=started, bridge=bridge,
                               initial_hash=live["initial_hash"], trajectory=trajectory, final_state=final_state)
        finally:
            bridge.close()


def _atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _row_id(row):
    return (row["key"], row["split"], row["scene_seed"], row["sibling"], row["rollout_seed"])


def _validate(factory_spec, selected, splits, count, rollout_seeds, training_seed,
              root_seed, workers, case_seeds, condition):
    if (not isinstance(factory_spec, tuple) or len(factory_spec) != 3
            or factory_spec[0] not in ("server", "factory")):
        raise ValueError("factory_spec must be a three-item server or factory tuple")
    kind, target, arguments = factory_spec
    if not isinstance(target, str) or not target or not isinstance(arguments, dict):
        raise ValueError("factory and server specs require a name or URL and an argument dictionary")
    if kind == "factory" and (":" not in target or not all(target.split(":", 1))):
        raise ValueError("policy must be specified as pkg.module:factory")
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("families must be nonempty and unique")
    for key in selected:
        if key not in suite.FAMILIES:
            raise ValueError(f"unknown family {key!r}; valid keys: {', '.join(suite.FAMILIES)}")
    from vifbench.eval.splits import SPLITS

    if not splits or len(set(splits)) != len(splits) or any(split not in SPLITS for split in splits):
        raise ValueError(f"splits must be nonempty, unique, and drawn from {SPLITS}")
    if type(count) is not int or count < 1 or type(workers) is not int or workers < 1:
        raise ValueError("cases and workers must be positive integers")
    seeds = list(rollout_seeds)
    if (not seeds or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("rollout seeds must be nonempty, unique nonnegative integers")
    if any(type(seed) is not int or seed < 0 for seed in (root_seed, training_seed)):
        raise ValueError("root_seed and training_seed must be nonnegative integers")
    if condition not in ("video", "text"):
        raise ValueError("condition must be video or text")
    if case_seeds is not None and (len(case_seeds) != count or len(set(case_seeds)) != len(case_seeds)
                                   or any(type(seed) is not int or seed < 0 for seed in case_seeds)):
        raise ValueError("case_seeds must contain exactly cases unique nonnegative integers")
    if workers == 1 and threading.current_thread() is not threading.main_thread():
        raise ValueError("workers=1 evaluation must run in the main thread for SIGALRM timeouts")


def evaluate(*, factory_spec, families=None, subfamilies=None, splits, cases, rollout_seeds, training_seed,
             root_seed, cases_dir, out, workers=1, allow_generated=False, case_seeds=None,
             condition="video", use_rollout_seed=False, argv=None, identity=None, resume=False, save_traces=False,
             instruction_cache_dir=None):
    if families is not None and subfamilies is not None:
        raise ValueError("pass either families or subfamilies, not both")
    if families is None and subfamilies is None:
        raise ValueError("families must be nonempty and unique")
    selected = list(families if families is not None else subfamilies)
    splits, rollout_seeds = list(splits), list(rollout_seeds)
    case_seeds = None if case_seeds is None else list(case_seeds)
    camera.environment()
    _validate(factory_spec, selected, splits, cases, rollout_seeds, training_seed,
              root_seed, workers, case_seeds, condition)
    from vifbench.eval import runner
    from vifbench.eval.instruction_cache import resolve_instruction_cache_dir

    cache_dir = (resolve_instruction_cache_dir(instruction_cache_dir)
                 if allow_generated and condition == "video" else None)
    cache_dir = os.path.abspath(cache_dir) if cache_dir is not None else None

    plan = {}
    for key in selected:
        for split in splits:
            refusals = {}
            with suite.environment(key):
                seeds, skipped, sources = case_store.select_cases(
                    cases_dir, key, split, cases, case_seeds=case_seeds, allow_generated=allow_generated,
                    refusals=refusals)
            for seed in seeds:
                if sources[seed] == "frozen":
                    case_store.check_frozen(cases_dir, key, split, seed)
            refused = {str(seed): cause for seed, cause in case_store.list_refused(cases_dir, key, split).items()}
            refused.update({str(seed): {"stage": "generation", "type": "CaseRefused", "message": reason}
                            for seed, reason in refusals.items()})
            plan[f"{key}/{split}"] = {"seeds": seeds, "skipped": skipped,
                                      "refused": refused,
                                      "sources": {str(seed): sources[seed] for seed in seeds}}
    out = Path(out)
    run_path = out / "run.json"
    if run_path.exists() and not resume:
        raise ValueError(f"{run_path} already exists; use --resume")
    if not run_path.exists() and (out / "rollouts.jsonl").exists():
        raise ValueError("rollouts.jsonl exists without run.json")
    out.mkdir(parents=True, exist_ok=True)
    if save_traces:
        (out / "traces").mkdir(exist_ok=True)
    family_groups = list(dict.fromkeys(suite.FAMILIES[key]["family"] for key in selected))
    provenance = {group: runner.build_provenance(family=group, argv=argv,
                                                 server_identity=identity) for group in family_groups}
    from vifbench.render_contract import contract

    contracts = {group: contract(group) for group in family_groups}
    render_contract = {"shared": contracts[family_groups[0]]["shared"],
                       **{group: contracts[group]["version"] for group in family_groups}}
    versions = {"code": os.environ.get("VIF_SOURCE_COMMIT") or runner._git_provenance()["commit"],
                "render_contract": render_contract,
                "mujoco": provenance[family_groups[0]]["package_versions"].get("mujoco"),
                "protocol": "vif-policy/1", "schema": results.SCHEMA}
    policy_identity = identity if identity is not None else {"name": str(factory_spec[1])}
    run = {"schema": results.SCHEMA, "argv": list(sys.argv if argv is None else argv),
           "policy": runner._jsonable(policy_identity), "factory_spec": runner._jsonable(factory_spec),
           "plan": plan, "root_seed": root_seed, "rollout_seeds": rollout_seeds,
           "training_seed": training_seed, "condition": condition,
           "seed_rule": "rollout_seed" if use_rollout_seed else "sha256(vif-policy-v1:root_seed:rollout_seed)[:8] mod 2**63",
           "selection_partial": cases < 50 or case_seeds is not None,
           "cases_dir": str(Path(cases_dir).resolve()), "instruction_cache_dir": cache_dir,
           "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
           "kernels": {name: os.environ.get(name) for name in ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES")},
           "uncertified_runtime": runtime_certification.allowed(),
           "render_contract": render_contract, "versions": versions, "provenance": provenance,
           "hardware": {"platform": platform.platform(), "machine": platform.machine(),
                        "processor": platform.processor(), "cpu_count": os.cpu_count(),
                        "NVIDIA_VISIBLE_DEVICES": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
                        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}}
    existing = {}
    if run_path.exists():
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        fields = ("schema", "policy", "factory_spec", "plan", "root_seed", "rollout_seeds", "training_seed",
                  "condition", "seed_rule", "selection_partial", "cases_dir", "versions", "MUJOCO_GL",
                  "kernels", "uncertified_runtime")
        if any(previous.get(field) != run.get(field) for field in fields):
            raise ValueError("resume identity differs from run.json")
        for group in family_groups:
            old = previous.get("provenance", {}).get(group, {})
            if any(old.get(field) != provenance[group].get(field) for field in
                   ("runtime_digest", "render_settings", "package_versions")):
                raise ValueError("resume runtime or render settings differ from run.json")
        rows_path = out / "rollouts.jsonl"
        if rows_path.exists():
            for line in rows_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    identifier = _row_id(row)
                    if existing.get(identifier, {}).get("outcome") is None:
                        existing[identifier] = row
    else:
        _atomic_json(run_path, run)
    jobs, scheduled_ids, scheduled = [], set(), {}
    for key in selected:
        k = suite.siblings(key)
        for split in splits:
            group = f"{key}/{split}"
            plan_entry = plan[group]
            scheduled[group] = len(plan_entry["seeds"]) * k * len(rollout_seeds)
            for seed in plan_entry["seeds"]:
                for sibling in range(k):
                    for repeat in rollout_seeds:
                        job = dict(key=key, split=split, scene_seed=seed, sibling=sibling,
                                   rollout_seed=repeat, root_seed=root_seed, training_seed=training_seed,
                                   case_source=plan_entry["sources"][str(seed)], cases_dir=str(cases_dir),
                                   condition=condition, factory_spec=factory_spec, use_rollout_seed=use_rollout_seed,
                                   instruction_cache_dir=cache_dir,
                                   versions=versions, trace_dir=str(out / "traces") if save_traces else None)
                        identifier = _row_id(job)
                        scheduled_ids.add(identifier)
                        if existing.get(identifier, {}).get("outcome") is None:
                            jobs.append(job)
    if set(existing) - scheduled_ids:
        raise ValueError("resume rows contain rollouts outside the run plan")

    def update_summary():
        summary = results.summarize(list(existing.values()), scheduled,
                                    selection_partial=run["selection_partial"])
        _atomic_json(out / "summary.json", summary)
        return summary

    summary = update_summary()

    def record(row):
        results.append_row(out / "rollouts.jsonl", row)
        existing[_row_id(row)] = row
        value = update_summary()
        print(f"{row['key']} {row['split']} scene={row['scene_seed']} sibling={row['sibling']} "
              f"rollout={row['rollout_seed']} {row['outcome'] or row['status']}"
              + (f" instruction_cache={row['instruction_cache']}" if "instruction_cache" in row else ""),
              file=sys.stderr, flush=True)
        return value

    if workers == 1:
        for job in jobs:
            summary = record(run_rollout(job))
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            pending = {executor.submit(run_rollout, job): job for job in jobs}
            for future in as_completed(pending):
                try:
                    row = future.result()
                except BrokenProcessPool as exc:
                    job = pending[future]
                    with suite.environment(job["key"]):
                        case = _metadata_case(job)
                    result = runner._failed_rollout_result(case.test_case, exc)
                    row = _result_row(job, case, result, started=time.monotonic())
                summary = record(row)
    return summary

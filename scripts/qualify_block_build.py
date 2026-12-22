#!/usr/bin/env python3
"""CI qualification of settled block_build, with no silent seed replacement.

Physics is evaluated on every requested sibling. Eight real simulator frames
per rollout are rendered from saved robot/object integration states, rather
than fabricating intermediate poses. Full instruction videos use render.py.
"""

from __future__ import annotations
import argparse
import copy
from dataclasses import asdict, replace
import hashlib
import gzip
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scripts.replay_block_build_actions import history_digest
from vifbench.core.scene import Scene
from vifbench.families.block_build import (
    generate_test_case,
    BlockBuildOracle,
    BlockBuildEvaluator,
)
from vifbench.families.block_build import design as d, split
from vifbench.families.block_build.environment import BlockBuildEnv
from vifbench.families.block_build.gates import adversarial_gate, replay_adversaries
from vifbench.families.block_build.render import (
    contact_sheet,
    record_instruction,
    resize224,
    visible_object_areas,
)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "vifbench/families/block_build").rglob("*.py")) + sorted(
        (root / "vifbench/families/block_build/allocations").glob("*.json")
    )
    paths += [path for path in sorted((root / "vifbench/families/block_build/native_box").rglob("*")) if path.is_file()]
    paths += (
        sorted((root / "vifbench/core").glob("*.py"))
        + sorted((root / "vifbench/envs").glob("*.py"))
        + sorted((root / "assetgen").glob("*.py"))
        + sorted((root / "assets/backdrop_props").rglob("asset.json"))
        + sorted((root / "assets/backdrop_props").rglob("*.xml"))
    )
    paths += [
        root / "scripts/replay_block_build_actions.py",
        root / "scripts/qualify_block_build.py",
        *sorted((root / "vifbench/motion").glob("*.py")),
        root / "vifbench/render_contract.py",
        root / "vifbench/render_contract.lock.json",
    ]
    for filename in ("step_budget.json", "construction_step_budget.json"):
        budget = root / "vifbench/families/block_build" / filename
        if budget.exists():
            paths.append(budget)
    paths.extend(root / "scripts" / name for name in
        ("measure_block_construction_budget.py", "merge_block_construction_reports.py",
         "summarize_block_construction_prefix.py"))
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def runtime_binding():
    from vifbench.families.block_build.collision import binding as collider_binding
    import cv2
    import importlib.util

    assets = Path(importlib.util.find_spec("robosuite").origin).parent / "models/assets"
    paths = (
        list((assets / "robots/panda").rglob("*"))
        + list((assets / "grippers/meshes/panda_gripper").rglob("*"))
        + list((assets / "bases/meshes/rethink_mount").rglob("*"))
        + list((assets / "bases").glob("*.xml"))
        + [assets / "grippers/panda_gripper.xml"]
        + list(assets.rglob("*.xml"))
    )
    robot_assets = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(paths))
        if p.is_file()
    }
    return dict(
        python=sys.version,
        mujoco=mujoco.__version__,
        numpy=np.__version__,
        scipy=importlib.metadata.version("scipy"),
        **{name: importlib.metadata.version(name) for name in ("mink", "toppra", "qpsolvers", "quadprog")},
        robosuite=importlib.metadata.version("robosuite"),
        opencv=cv2.__version__,
        pillow=importlib.metadata.version("Pillow"),
        platform=platform.platform(),
        host=platform.node(),
        render_backend=os.environ.get("MUJOCO_GL"),
        robot_assets=robot_assets,
        box_distance_fix=collider_binding(),
    )


LOADED_RUNTIME = runtime_binding()

# Workers retain imported modules, so bind their source at import, not at the
# start of each later job. The CI launcher also freezes a dedicated checkout.
LOADED_SOURCE_HASHES = source_hashes()
LOADED_SOURCE_DIGEST = hashlib.sha256(
    json.dumps(LOADED_SOURCE_HASHES, sort_keys=True).encode()
).hexdigest()


def artifact_hashes(folder):
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "result.json"
    }


def reusable_receipt(old, folder):
    if not old or old.get("finalized") is not True or "admitted" not in old:
        return False
    if [r.get("sibling") for r in old.get("rollouts", [])] != [0, 1, 2]:
        return False
    if not old.get("artifacts") or artifact_hashes(folder) != old["artifacts"]:
        return False
    for row in old["rollouts"]:
        for name, digest in row.get("asset_sha256", {}).items():
            path = Path(name)
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                return False
    return True


def worker(job):
    (
        mt,
        split_name,
        seed,
        folder,
        instructions,
        replay,
        sheets,
        calibration,
        admission,
        adversaries,
        expected_digest,
    ) = job
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    receipt = dict(
        mission_type=mt,
        split=split_name,
        seed=seed,
        rollouts=[],
        source_hashes=LOADED_SOURCE_HASHES,
        runtime=LOADED_RUNTIME,
        calibration=calibration,
        requested_checks=dict(
            instructions=instructions,
            replay=replay,
            sheets=sheets,
            admission=admission,
            adversaries=adversaries,
            calibration=calibration,
        ),
    )
    try:
        if (
            LOADED_SOURCE_DIGEST != expected_digest
            or source_hashes() != LOADED_SOURCE_HASHES
        ):
            raise RuntimeError(
                "qualification source differs from imported worker snapshot"
            )
        tc = generate_test_case(seed, mission_type=mt, split=split_name)
        receipt["deterministic"] = (
            tc.canonical_json()
            == generate_test_case(
                seed, mission_type=mt, split=split_name
            ).canonical_json()
        )
        receipt["test_case_uid"] = tc.uid
        write(folder / "test_case.json", tc.to_dict())
        for index, task in enumerate(tc.tasks):
            env = BlockBuildEnv(seed=seed, enforce_budget=not calibration)
            evaluator = BlockBuildEvaluator(require_budget=not calibration)
            row = dict(sibling=index, mission=task.mission, scored=False)
            stage = "oracle"
            states = []
            try:
                env.reset(tc.test_scene)
                spec = mujoco.mjtState.mjSTATE_INTEGRATION
                size = mujoco.mj_stateSize(env.model, spec)

                def snapshot(_sample=None):
                    state = np.empty(size)
                    mujoco.mj_getState(env.model, env.data, state, spec)
                    states.append(state)

                if sheets:
                    snapshot()
                    env.set_control_sample_callback(snapshot)
                BlockBuildOracle().run(env, task)
                row["completed"] = True
                row["grasp_receipts"] = env.grasp_receipts
                row["steps"] = env.execution_steps
                row["scored"] = True
                row["verdicts"] = [
                    evaluator.score(env.trajectory, env.state(), s).success
                    for s in tc.tasks
                ]
                row["notes"] = evaluator.score(env.trajectory, env.state(), task).notes
                write(folder / f"sibling{index}_final.json", env.state())
                row["max_penetration_m"] = env.max_penetration
                row["worst_contact"] = env.worst_contact
                row["transit_speed_p90"] = (
                    float(np.percentile(env.transit_speeds, 90))
                    if env.transit_speeds
                    else None
                )
                row["transit_speed_qualified"] = (
                    row["transit_speed_p90"] is not None
                    and 0.3 <= row["transit_speed_p90"] <= 0.65
                )
                row["model_sha256"] = hashlib.sha256(env.xml.encode()).hexdigest()
                row["asset_sha256"] = env.model_assets
                row["success"] = bool(row["verdicts"][index])
                row["physics_qualified"] = row["success"] and env.max_penetration <= 0.001
                stage = "checks"
                if mt in ("bridge", "castle"):
                    from vifbench.families.block_build.visibility import final_visibility, backdrop_audit
                    row["final_visibility"] = final_visibility(env, [p["id"] for p in env.piece_steps])
                    row["backdrop_audit"] = backdrop_audit(env)
                if sheets:
                    selected = [
                        r["id"]
                        for r in d.placements(
                            mt,
                            task.mission["parameters"],
                            tc.test_scene.table["build_frame"]["origin"],
                        )
                        if r["id"] in d.COLORS
                    ]
                    row["visible_object_areas"], mask = visible_object_areas(
                        env, selected
                    )
                    row["selected_min_pixels"] = min(
                        row["visible_object_areas"][p]["pixels"] for p in selected
                    )
                    Image.fromarray(mask.astype(np.uint8) * 255).save(
                        folder / f"sibling{index}_mask224.png"
                    )
                if adversaries and row["success"]:
                    row["evaluator_gate"] = adversarial_gate(
                        env.trajectory,
                        env.state(),
                        task,
                        folder / f"gate{index}",
                        require_budget=not calibration,
                    )
                    row["evaluator_gate_replay"] = replay_adversaries(
                        folder / f"gate{index}", require_budget=not calibration
                    )
                if admission:
                    isc = Scene.from_dict(
                        task.instruction_spec["instruction_scenes"][0]
                    )
                    ie = BlockBuildEnv(seed=seed, enforce_budget=False)
                    try:
                        ie.reset(isc)
                        BlockBuildOracle().run(ie, task)
                        ev = BlockBuildEvaluator(require_budget=False)
                        row["instruction_verdicts"] = [
                            ev.score(
                                ie.trajectory, ie.state(), replace(s, test_scene=isc)
                            ).success
                            for s in tc.tasks
                        ]
                        row["instruction_max_penetration_m"] = ie.max_penetration
                        with gzip.open(
                            folder / f"sibling{index}_instruction_rollout.json.gz",
                            "wt",
                            compresslevel=1,
                        ) as stream:
                            json.dump(
                                dict(
                                    trajectory=vars(ie.trajectory),
                                    final_state=ie.state(),
                                    task=replace(task, test_scene=isc).to_dict(),
                                ),
                                stream,
                                separators=(",", ":"),
                            )
                        # A state-log counterexample copies only the used
                        # pieces' absolute video endpoints. Test-scene spares
                        # keep their own starts. This is a geometry gate, not
                        # a claim that the copied contacts are a robot rollout.
                        copied = copy.copy(ie.trajectory)
                        copied.tool_extra = dict(ie.trajectory.tool_extra)
                        # env.frames also contains the reset sample at t=0;
                        # evaluator logs contain control endpoints only.
                        frames = list(ie.trajectory.tool_extra["block_frames"])
                        from vifbench.families.block_build.evaluator import (
                            _required_rows,
                            _pose_close,
                        )

                        required, heading = _required_rows(
                            isc, task.mission, frames[-1]["poses"]
                        )
                        used = {
                            r["id"] for r in required if not r["id"].startswith("cube")
                        }
                        for r in required:
                            if not r["id"].startswith("cube"):
                                continue
                            matches = [
                                name
                                for name, pose in frames[-1]["poses"].items()
                                if name.startswith("cube")
                                and name not in used
                                and _pose_close(
                                    pose,
                                    r["xyz"],
                                    cube=True,
                                    target_yaw=heading,
                                    xy_tol=0.006,
                                    z_tol=0.004,
                                    angle_tol=math.radians(8),
                                    per_axis_tilt=True,
                                )
                            ]
                            if len(matches) != 1:
                                raise ValueError(
                                    "instruction cube assignment is not unique"
                                )
                            used.add(matches[0])
                        for n in range(max(0, len(frames) - 10), len(frames)):
                            frames[n] = copy.deepcopy(frames[n])
                            for name in set(frames[n]["poses"]) - used:
                                frames[n]["poses"][name] = copy.deepcopy(
                                    env.initial["poses"][name]
                                )
                        copied.tool_extra["block_frames"] = frames
                        copied_state = {
                            **ie.state(),
                            "scene": tc.test_scene.to_dict(),
                            "initial": copy.deepcopy(env.initial),
                            "frame": frames[-1],
                        }
                        copied_results = [
                            ev.score(copied, copied_state, s) for s in tc.tasks
                        ]
                        row["instruction_position_copy_verdicts"] = [
                            r.success for r in copied_results
                        ]
                        row["instruction_position_copy_notes"] = [
                            r.notes for r in copied_results
                        ]
                        row["instruction_position_copy_geometry_rejected"] = (
                            copied_results[index].notes.startswith("ordered piece pose")
                            if mt == "train_cargo"
                            # A structure off the mat maps no row.
                            else copied_results[index].notes
                            in ("structure outside build mat", "pier or tower geometry")
                        )
                        replay_actions = copy.deepcopy(ie.trajectory.actions)
                        row["absolute_destination_guard"] = (
                            abs(
                                isc.table["build_frame"]["origin"][1]
                                - tc.test_scene.table["build_frame"]["origin"][1]
                            )
                            > 0.032
                        )
                    finally:
                        ie.close()
                    pe = BlockBuildEnv(seed=seed, enforce_budget=False)
                    try:
                        pe.reset(tc.test_scene)
                        for action in replay_actions:
                            pe.step(action)
                        row["instruction_arm_path_replay"] = [
                            ev.score(pe.trajectory, pe.state(), s).success
                            for s in tc.tasks
                        ]
                    finally:
                        pe.close()
                if replay:
                    actions = copy.deepcopy(env.trajectory.actions)
                    check = BlockBuildEnv(seed=seed, enforce_budget=not calibration)
                    try:
                        check.reset(tc.test_scene)
                        for action in actions:
                            check.step(action)
                        row["action_replay_exact"] = check.frames == env.frames
                        row["action_replay_verdicts"] = [
                            evaluator.score(check.trajectory, check.state(), s).success
                            for s in tc.tasks
                        ]
                    finally:
                        check.close()
                if instructions:
                    row["instruction"] = record_instruction(
                        task, folder / f"instruction{index}"
                    )
            except Exception as exc:
                row["error_stage"] = stage
                if stage == "oracle":
                    row["error"] = str(exc)
                    row["error_type"] = type(exc).__name__
                    row["success"] = False
                    row["physics_qualified"] = False
                else:
                    row["postprocess_error"] = str(exc)
                row["traceback"] = traceback.format_exc()
                from vifbench.core.oracle import OracleIncompletableError

                if stage == "oracle" and isinstance(exc, OracleIncompletableError):
                    row["scored"] = True
                if hasattr(env, "frames"):
                    if stage == "oracle":
                        row["steps"] = env.step_count
                    row["rollout_steps"] = env.step_count
                    row["max_penetration_m"] = env.max_penetration
                    row["worst_contact"] = env.worst_contact
                    write(folder / f"sibling{index}_failure.json", env.state())
            finally:
                row["motion_plans"] = getattr(env, "motion_plans", [])
                row["piece_steps"] = getattr(env, "piece_steps", [])
                row["motion_events"] = getattr(env, "motion_events", [])
                row["max_grasp_shift_m"] = getattr(env, "max_grasp_shift", None)
                row["failed_motion_plans"] = getattr(env, "_motion_failed_plans", [])
                row["failed_motion_executions"] = getattr(env, "_motion_failed_executions", [])
                if hasattr(env, "frames"):
                    # Preserve complete trusted evidence even in the inexpensive
                    # sweep. A checker revision can then be audited on the same
                    # physical attempt without silently replacing its seed.
                    with gzip.open(
                        folder / f"sibling{index}_rollout.json.gz",
                        "wt",
                        compresslevel=1,
                    ) as stream:
                        json.dump(
                            dict(
                                trajectory=vars(env.trajectory),
                                final_state=env.state(),
                                task=task.to_dict(),
                            ),
                            stream,
                            separators=(",", ":"),
                        )
                    np.savez_compressed(
                        folder / f"sibling{index}_actions.npz",
                        actions=np.asarray(
                            [a["osc"] for a in env.trajectory.actions], dtype=np.float32
                        ).reshape(-1, 7),
                        scene_json=np.asarray(env.scene.canonical_json()),
                        history_sha256=np.asarray(history_digest(env.frames)),
                        judgement_step=np.asarray(env.step_budget or 0),
                    )
                # Failed robot attempts also need inspectable rendered evidence.
                if sheets and states:
                    try:
                        images = []
                        indices = np.rint(np.linspace(0, len(states) - 1, 8)).astype(
                            int
                        )
                        for j in indices:
                            mujoco.mj_setState(env.model, env.data, states[j], spec)
                            mujoco.mj_forward(env.model, env.data)
                            images.append(env.render())
                        path = folder / f"sibling{index}_contact.jpg"
                        contact_sheet(images, path, times=indices / 20)
                        Image.fromarray(resize224(images[-1])).save(
                            folder / f"sibling{index}_goal224.png"
                        )
                        row["contact_sheet"] = str(path)
                    except Exception as exc:
                        row["postprocess_error"] = str(exc)
                env.close()
            receipt["rollouts"].append(row)
            write(folder / "result.json", receipt)
        receipt["exclusive"] = all(
            sum(r.get("verdicts", [])) <= 1 for r in receipt["rollouts"]
        )
        receipt["admitted"] = (
            all(
                r.get("physics_qualified", False)
                and r.get("transit_speed_qualified", False)
                and (mt == "train_cargo" or
                     (r.get("final_visibility", {}).get("passed", False)
                      and r.get("backdrop_audit", {}).get("passed", False)))
                for r in receipt["rollouts"]
            )
            and receipt["exclusive"]
            and receipt["deterministic"]
            and not any("postprocess_error" in r for r in receipt["rollouts"])
        )
        if replay:
            receipt["admitted"] = receipt["admitted"] and all(
                r.get("action_replay_exact", False)
                and r.get("action_replay_verdicts") == r.get("verdicts")
                for r in receipt["rollouts"]
            )
        if adversaries:
            receipt["admitted"] = receipt["admitted"] and all(
                r.get("evaluator_gate", {}).get("false_accepts", 1) == 0
                and r.get("evaluator_gate", {}).get("false_rejects", 1) == 0
                and r.get("evaluator_gate_replay", {}).get("exact", False)
                for r in receipt["rollouts"]
            )
        if admission:
            receipt["admitted"] = receipt["admitted"] and all(
                r.get("instruction_verdicts") == [j == i for j in range(3)]
                and r.get("instruction_max_penetration_m", 1) <= 0.001
                and not any(r.get("instruction_arm_path_replay", [True]))
                and not any(r.get("instruction_position_copy_verdicts", [True]))
                and r.get("instruction_position_copy_geometry_rejected", False)
                and r.get("absolute_destination_guard", False)
                for i, r in enumerate(receipt["rollouts"])
            )
        if source_hashes() != receipt["source_hashes"]:
            raise RuntimeError("qualification source changed during execution")
    except Exception as exc:
        receipt.update(error=str(exc), traceback=traceback.format_exc(), admitted=False)
    receipt["wall_seconds"] = time.monotonic() - start
    receipt["artifacts"] = artifact_hashes(folder)
    receipt["finalized"] = True
    write(folder / "result.json", receipt)
    return receipt


def summarize(rows, out, command, expected_cases):
    identities = [(r["mission_type"], r["split"], r["seed"]) for r in rows]
    if len(identities) != len(set(identities)) or set(identities) != set(
        expected_cases
    ):
        raise RuntimeError("qualification coverage differs from requested cases")
    if any(r.get("runtime") != LOADED_RUNTIME for r in rows):
        raise RuntimeError("mixed runtime bindings in qualification cohort")
    splits = {}
    all_lengths = []
    for mt in d.MISSION_TYPES:
        for name in split.SCHEDULES:
            rr = [r for r in rows if r["mission_type"] == mt and r["split"] == name]
            if not rr:
                continue
            rollouts = [v for r in rr for v in r["rollouts"]]
            scored = [v for v in rollouts if v["scored"]]
            lengths = [
                v["steps"]
                for v in rollouts
                if v.get("completed", False) and v.get("physics_qualified", False)
            ]
            all_lengths += lengths
            splits[f"{mt}/{name}"] = dict(
                test_cases=len(rr),
                admitted=sum(r["admitted"] for r in rr),
                requested_rollouts=3 * len(rr),
                scored=len(scored),
                successes=sum(r["success"] for r in rollouts),
                physics_qualified=sum(
                    r.get("physics_qualified", False) for r in rollouts
                ),
                oracle_errors=sum("error" in r for r in rollouts),
                postprocess_errors=sum("postprocess_error" in r for r in rollouts),
                generation_errors=sum("error" in r for r in rr),
                max_penetration_m=max(
                    [r.get("max_penetration_m", 0) for r in rollouts], default=0
                ),
                success_rate=sum(r.get("success", False) for r in rollouts) / (3 * len(rr)),
                scored_success_rate=(sum(r["success"] for r in scored) / len(scored) if scored else None),
                requested_success_rate=sum(r.get("success", False) for r in rollouts)
                / (3 * len(rr)),
                oracle_length_samples=len(lengths),
                instruction_videos=sum("instruction" in r for r in rollouts),
                length_p95=float(np.percentile(lengths, 95)) if lengths else None,
            )
    if source_hashes() != LOADED_SOURCE_HASHES or any(
        r["source_hashes"] != LOADED_SOURCE_HASHES for r in rows
    ):
        raise RuntimeError("mixed source bindings in qualification cohort")
    report = dict(
        command=command,
        runtime=LOADED_RUNTIME,
        source_hashes=source_hashes(),
        splits=splits,
        measured_length_p95=(
            float(np.percentile(all_lengths, 95)) if all_lengths else None
        ),
        measured_step_budget=(
            max(300, math.ceil(3 * np.percentile(all_lengths, 95)))
            if all_lengths
            else None
        ),
        test_cases=rows,
    )
    write(out / "REPORT.json", report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("test_cases", "source_hashes")
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument(
        "--mission-types",
        nargs="+",
        choices=d.MISSION_TYPES,
        default=list(d.MISSION_TYPES),
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(split.SCHEDULES),
        default=[
            "train",
            "validation",
            "heldout_scene",
            "heldout_mission",
            "unseen_combination",
        ],
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--exclude-cell", nargs="*", default=[],
        choices=[f"{mt}/{name}" for mt in d.MISSION_TYPES for name in split.SCHEDULES],
        help="predeclared mission-type/split cells assigned to another cohort")
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--admission", action="store_true")
    ap.add_argument("--adversaries", action="store_true")
    ap.add_argument("--instructions", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.processes <= 32:
        ap.error("use 1–32 processes")
    if not 1 <= args.count <= 600:
        ap.error("count must be in 1–600")
    if len(set(args.mission_types)) != len(args.mission_types) or len(
        set(args.splits)
    ) != len(args.splits):
        ap.error("mission types and splits must be unique")
    if args.instructions and args.processes > 8:
        ap.error("use at most eight concurrent video jobs")
    excluded=sorted(set(args.exclude_cell))
    if not set(excluded)<={f"{mt}/{name}" for mt in args.mission_types for name in args.splits}:
        ap.error("excluded cells must belong to the requested mission types and splits")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for mt in args.mission_types:
        for name in args.splits:
            if f"{mt}/{name}" in excluded:
                continue
            cases = split.allocation(mt)[split.SCHEDULES[name]][: args.count]
            for case in cases:
                jobs.append(
                    (
                        mt,
                        name,
                        case["seed"],
                        str(args.out / mt / name / str(case["seed"])),
                        args.instructions,
                        args.replay,
                        not args.no_sheets,
                        args.calibration,
                        args.admission,
                        args.adversaries,
                        LOADED_SOURCE_DIGEST,
                    )
                )
    if not jobs:
        ap.error("the requested cohort has no scheduled cases")
    # Early receipts cover every assigned cell, including long builds.
    jobs.sort(
        key=lambda j: (
            j[2] - split.STARTS[j[1]],
            d.MISSION_TYPES.index(j[0]),
            list(split.SCHEDULES).index(j[1]),
        )
    )
    expected_cases = [(j[0], j[1], j[2]) for j in jobs]
    run_path = args.out / "RUN.json"
    run = dict(command=" ".join(sys.argv), argv=sys.argv, runtime=LOADED_RUNTIME,
        source_hashes=LOADED_SOURCE_HASHES, mission_types=args.mission_types,
        splits=args.splits, exclude_cells=excluded,
        expected_cases=expected_cases, calibration=args.calibration)
    if run_path.exists():
        previous = json.loads(run_path.read_text())
        for key in ("runtime", "source_hashes", "mission_types", "splits", "exclude_cells", "calibration"):
            if previous[key] != run[key]:
                raise RuntimeError("cohort execution identity changed; use a fresh output directory")
        if previous["expected_cases"] != [list(v) for v in expected_cases]:
            raise RuntimeError("cohort roster changed; use a fresh output directory")
    else:
        write(run_path, run)
    rows = []
    if args.resume:
        pending = []
        for job in jobs:
            path = Path(job[3]) / "result.json"
            old = json.loads(path.read_text()) if path.exists() else None
            if (
                reusable_receipt(old, path.parent)
                and (old.get("mission_type"), old.get("split"), old.get("seed"))
                == job[:3]
                and old.get("runtime") == LOADED_RUNTIME
                and old.get("test_case_uid")
                == generate_test_case(job[2], mission_type=job[0], split=job[1]).uid
                and old.get("source_hashes") == LOADED_SOURCE_HASHES
                and old.get("requested_checks")
                == dict(
                    instructions=args.instructions,
                    replay=args.replay,
                    sheets=not args.no_sheets,
                    admission=args.admission,
                    adversaries=args.adversaries,
                    calibration=args.calibration,
                )
            ):
                rows.append(old)
            else:
                pending.append(job)
        jobs = pending
    with mp.get_context("spawn").Pool(args.processes) as pool:
        for result in pool.imap_unordered(worker, jobs):
            rows.append(result)
            print(
                result["mission_type"],
                result["seed"],
                result["admitted"],
                [r.get("notes", r.get("error")) for r in result["rollouts"]],
                flush=True,
            )
    rows.sort(key=lambda r: (r["mission_type"], r["seed"]))
    summarize(rows, args.out, " ".join(sys.argv), expected_cases)
    if not args.calibration and any(not r["admitted"] for r in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

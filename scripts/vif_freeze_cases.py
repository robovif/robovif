"""Freeze admitted live test cases and replace refused seeds within each split."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _refusable():
    """What a seed may legitimately fail with. Anything else is a bug or a broken machine, and stops the build."""
    from vifbench.core.oracle import OracleIncompletableError, PhysicalActionIncompletableError
    from vifbench.eval import runner
    from vifbench.eval.splits import CaseRefused
    from vifbench.interface.cases import ClipRefused
    from vifbench.motion.solver import MotionPlanningError

    return (OracleIncompletableError, PhysicalActionIncompletableError, MotionPlanningError, runner._RenderFailure,
            ClipRefused, CaseRefused)


def _generate(key, split, seed, source):
    """The case, generated from its seed, or rebuilt bit for bit from an existing record under `source`."""
    from vifbench.eval import frozen_cases, runner
    from vifbench.interface import camera, cases, suite

    if source is None:
        return cases.generated_case(key, split, seed, "video")
    case = frozen_cases.load(cases.split_directory(source, key, split) / f"case_{seed}.json")
    suite.check_identity(case, key)
    budgets = [runner._oracle_budget(case, index, "robot", control_rate=True) for index in range(case.k)]
    if any(value != budgets[0] for value in budgets[1:]):
        raise ValueError("siblings have different published step budgets")
    clips = [cases._frames(camera.materialize_live(case, index, key).videos[0]) for index in range(case.k)]
    return cases.Case(key, split, seed, case, budgets[0][0], clips, [cases._sha256(clip) for clip in clips], "generated",
                      budget_source=budgets[0][1])


def _freeze_one(job):
    """Returns (status, stage, cause); a refusable failure comes back as data so its type survives the pool."""
    from vifbench.interface import camera, cases, suite

    root, key, split, seed, source, clip_format = job
    camera.environment()
    from vifbench.eval import runner
    from vifbench.envs.contact_mode import ContactMode
    from vifbench.interface.evaluation import initial_state_sha256
    from vifbench.render_contract import contract

    stage = "instruction_render"
    with suite.environment(key):
        try:
            case = _generate(key, split, seed, source)
            with camera.capture_environments(key, lambda env: None):
                env = runner._env("robot", case.test_case)
                try:
                    configure = getattr(env, "configure_contact_mode", None)
                    if callable(configure):
                        configure(ContactMode.POLICY_EVALUATION)
                    env.reset(case.test_case.test_scene)
                    if suite.FAMILIES[key]["family"] == "wandwork" and hasattr(env, "bind_task"):
                        env.bind_task(case.test_case.tasks[0])
                    case.initial_state_sha256 = initial_state_sha256(env)
                finally:
                    runner._close(env)
            stage = "clip_encode"
            case.provenance = {"code": os.environ.get("VIF_SOURCE_COMMIT") or runner._git_provenance()["commit"],
                               "from_record": source is not None}
            cases.write_case(root, case, render_contract=contract(suite.FAMILIES[key]["family"]), clip_format=clip_format)
        except FileExistsError:
            return "existing", None, None
        except _refusable() as exc:
            if type(exc).__name__ == "CaseRefused":
                stage = "generation"
            return "refused", stage, {"type": type(exc).__name__, "message": str(exc)}
    return "written", None, None


def _write_manifest(root, key, split, window, count):
    """Every file's sha256, plus who was refused and which later seed took each place."""
    from vifbench.interface import cases

    parent = cases.split_directory(root, key, split)
    admitted = [seed for seed in window if seed in set(cases.list_frozen(root, key, split))]
    refused = cases.list_refused(root, key, split)
    files = {path.name: cases._file_sha256(path) for path in sorted(parent.iterdir())
             if path.name != "manifest.json" and path.is_file()}
    spare = [seed for seed in admitted if seed not in window[:count]]
    manifest = {"schema": "vifbench.frozen_split_manifest.v1", "key": key, "split": split, "requested": count,
                "admitted": admitted, "short_by": max(0, count - len(admitted)),
                "refused": {str(seed): cause for seed, cause in refused.items()},
                "replaced_by": {str(seed): spare[index] if index < len(spare) else None
                                for index, seed in enumerate(sorted(refused))},
                "files": files}
    (parent / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    if argv is None:
        from vifbench.interface.cli import pin_kernels_and_reexec

        pin_kernels_and_reexec([str(Path(__file__).resolve())], sys.argv[1:])
    from vifbench.interface import camera, cases, suite

    camera.environment()
    from vifbench.eval.splits import SPLITS

    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--families", nargs="+", choices=tuple(suite.FAMILIES), metavar="GROUP/FAMILY",
                           help="one or more of the 22 family keys (legacy alias: --subfamilies)")
    selection.add_argument("--subfamilies", nargs="+", choices=tuple(suite.FAMILIES), metavar="GROUP/FAMILY",
                           help=argparse.SUPPRESS)
    parser.add_argument("--splits", nargs="+", required=True, choices=SPLITS)
    parser.add_argument("--cases", type=int, required=True)
    parser.add_argument("--case-seeds", nargs="+", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--from", dest="source", type=Path, metavar="ROOT",
                        help="complete the bare records under ROOT instead of generating cases; their ids are kept")
    parser.add_argument("--clip-format", choices=("mp4", "npz"), default="mp4")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    selected_families = args.families if args.families is not None else args.subfamilies
    if args.cases < 1 or args.workers < 1:
        parser.error("cases and workers must be positive")
    if len(set(selected_families)) != len(selected_families) or len(set(args.splits)) != len(args.splits):
        parser.error("families and splits must be distinct")
    if args.case_seeds is not None and len(set(args.case_seeds)) != len(args.case_seeds):
        parser.error("case-seeds must be distinct")
    plan = []
    try:
        for key in selected_families:
            for split in args.splits:
                published = suite.published_seeds(key, split)
                seeds = published if args.case_seeds is None else args.case_seeds
                if len(seeds) < args.cases:
                    raise ValueError(f"not enough candidate seeds for {key}/{split}")
                for seed in seeds:
                    if seed not in published:
                        if split != "train":
                            raise ValueError(f"scene seed {seed} is outside the published {split} allocation")
                        suite.generate_case(key, split, seed).validate()
                plan.append((key, split, list(seeds)))
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    short = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key, split, seeds in plan:
            if args.source is not None:
                existing = set(cases.list_frozen(args.source, key, split))
                seeds = [seed for seed in seeds if seed in existing]
            frozen = set(cases.list_frozen(args.out, key, split))
            refused = set(cases.list_refused(args.out, key, split))
            written = min(args.cases, sum(seed in frozen for seed in seeds))
            candidates = iter(seed for seed in seeds if seed not in frozen and seed not in refused)
            pending = {}
            exhausted = False
            while written < args.cases:
                while len(pending) < min(args.workers, args.cases - written) and not exhausted:
                    seed = next(candidates, None)
                    if seed is None:
                        exhausted = True
                        break
                    job = (str(args.out), key, split, seed, None if args.source is None else str(args.source), args.clip_format)
                    pending[pool.submit(_freeze_one, job)] = seed
                if not pending:
                    break
                future = next(as_completed(pending))
                seed = pending.pop(future)
                status, stage, cause = future.result()
                if status == "refused":
                    cases.write_refusal(args.out, key, split, seed, cause, stage)
                    print(f"{key}/{split} seed={seed} refused at {stage}: {cause['message']}", file=sys.stderr, flush=True)
                else:
                    written += 1
                    print(f"{key}/{split} seed={seed} {status} {written}/{args.cases}", file=sys.stderr, flush=True)
            manifest = _write_manifest(args.out, key, split, seeds, args.cases)
            if manifest["short_by"]:
                short += 1
                print(f"{key}/{split}: the window ran out, {manifest['short_by']} short of {args.cases}", file=sys.stderr, flush=True)
    if short:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Public evaluation and training-seed report commands for RoboVIF."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# docs/reproducibility.md: without these an Intel Xeon machine simulates other physics than an AMD machine from
# the first control, and a multi-threaded BLAS may sum in another order. They must be set before numpy loads, so a
# process whose environment differs starts itself again with them. env/Dockerfile sets the same values.
KERNEL_PINS = {"OPENBLAS_CORETYPE": "Haswell",
               "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1"}
ROLLOUT_TIMEOUT_SECONDS = "10800"  # one loaded machine needed over 1,720 s for one oracle pour
DEFAULT_CASES_DIR = Path.home() / ".cache" / "robovif" / "test_cases"


def pin_kernels_and_reexec(entry, command):
    """Start ``python *entry *command`` again unless every kernel pin is already in the environment."""
    if any(os.environ.get(name) != value for name, value in KERNEL_PINS.items()):
        os.environ.update(KERNEL_PINS)
        os.execv(sys.executable, [sys.executable, *entry, *command])


def _pin_kernels_and_reexec(command):
    os.environ.setdefault("VIFBENCH_ROLLOUT_TIMEOUT_SECONDS", ROLLOUT_TIMEOUT_SECONDS)
    pin_kernels_and_reexec(["-m", "vifbench.interface.cli"], command)


def _parser(prog="robovif-eval"):
    parser = argparse.ArgumentParser(prog=prog, description="Evaluate a policy on RoboVIF test cases.")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--server", metavar="URL")
    policy.add_argument("--policy", metavar="MODULE:FACTORY")
    parser.add_argument("--policy-arg", nargs="+", action="append", default=[], metavar="K=V")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--families", nargs="+", metavar="GROUP/FAMILY",
        help="e.g. touch_in_order/object bookcase_shelves/advanced; see docs/tasks (legacy alias: --subfamilies)",
    )
    selection.add_argument(
        "--suite", choices=("all", "result", "process"),
        help="named family preset: all (22), result (14), process (8)",
    )
    selection.add_argument(
        "--all-families", action="store_true",
        help="all 22 families (alias for --suite all; legacy alias: --all-subfamilies)",
    )
    selection.add_argument("--subfamilies", nargs="+", metavar="GROUP/FAMILY", help=argparse.SUPPRESS)
    selection.add_argument("--all-subfamilies", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "heldout_scene",
                                                       "heldout_mission", "unseen_combination"))
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--cases", type=int, metavar="N")
    count.add_argument("--quick", action="store_true", help="First 10 cases of heldout_scene and heldout_mission, one rollout seed.")
    parser.add_argument("--rollout-seeds", nargs="+", type=int)
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--root-seed", type=int, default=20320261025)
    parser.add_argument("--cases-dir", default=None, type=Path,
                        help="frozen test-case directory (optional when --allow-generated is set; defaults to ~/.cache/robovif/test_cases)")
    parser.add_argument("--allow-generated", action="store_true")
    parser.add_argument("--instruction-cache-dir", metavar="DIR",
                        help="reuse generated video instructions across runs; overrides VIFBENCH_INSTRUCTION_CACHE_DIR")
    parser.add_argument("--case-seeds", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-rollout-seed", action="store_true",
                        help="seed the policy with the case's rollout seed instead of the hashed seed rule")
    parser.add_argument("--condition", choices=("video", "text"), default="video")
    parser.add_argument("--save-traces", action="store_true",
                        help="Also write each rollout's executed commands and sparse states to OUT/traces.")
    parser.add_argument("--uncertified-runtime", action="store_true",
                        help="Run outside the image built from env/: runtime mismatches warn instead of failing, and "
                             "every result is stamped certified_runtime=false (never headline eligible).")
    return parser


def _policy_args(parser, groups):
    result = {}
    for item in (item for group in groups for item in group):
        key, separator, value = item.partition("=")
        if not separator or not key or key in result:
            parser.error("--policy-arg requires distinct k=v entries")
        try:
            result[key] = json.loads(value)
        except ValueError:
            result[key] = value
    return result


def main(argv=None):
    command = list(sys.argv[1:] if argv is None else argv)
    if argv is None:
        _pin_kernels_and_reexec(command)
    prog = Path(sys.argv[0]).name if sys.argv else "robovif-eval"
    if prog not in ("robovif-eval", "vif-eval"):
        prog = "robovif-eval"
    parser = _parser(prog=prog)
    args = parser.parse_args(command)
    from .suite import FAMILIES, SUITES
    if args.all_families or args.all_subfamilies:
        families = list(FAMILIES)
    elif args.suite is not None:
        families = list(SUITES[args.suite])
    else:
        families = args.families if args.families is not None else args.subfamilies
    invalid = set(families) - set(FAMILIES)
    if invalid:
        parser.error(f"unknown families: {', '.join(sorted(invalid))}; valid keys: {', '.join(FAMILIES)}")
    if len(set(families)) != len(families):
        parser.error("--families must be distinct")
    cases_dir = args.cases_dir
    if cases_dir is None:
        if not args.allow_generated:
            parser.error("--cases-dir is required unless --allow-generated is set")
        cases_dir = DEFAULT_CASES_DIR
    if args.uncertified_runtime:
        from vifbench.runtime_certification import VARIABLE
        os.environ[VARIABLE] = "1"
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.root_seed < 0 or args.training_seed < 0:
        parser.error("--root-seed and --training-seed must be nonnegative")
    policy_args = _policy_args(parser, args.policy_arg)
    if args.server and policy_args:
        parser.error("--policy-arg requires --policy")
    if args.policy and (":" not in args.policy or not all(args.policy.split(":", 1))):
        parser.error("--policy must be pkg.module:factory")
    if args.quick:
        quick_splits = ["heldout_scene", "heldout_mission"]
        if args.case_seeds is not None:
            parser.error("--quick uses the first 10 published cases and cannot take --case-seeds")
        if args.splits is not None and args.splits != quick_splits:
            parser.error("--quick uses --splits heldout_scene heldout_mission")
        if args.rollout_seeds is not None and args.rollout_seeds != [0]:
            parser.error("--quick uses --rollout-seeds 0")
        count, splits, rollout_seeds = 10, quick_splits, [0]
    else:
        if args.splits is None:
            parser.error("--splits is required unless --quick is selected")
        count = args.cases if args.cases is not None else len(args.case_seeds) if args.case_seeds is not None else 50
        splits, rollout_seeds = args.splits, args.rollout_seeds or [0, 1, 2]
    if count < 1:
        parser.error("--cases must be positive")
    if args.case_seeds is not None and (len(args.case_seeds) != count or
            len(set(args.case_seeds)) != len(args.case_seeds) or any(seed < 0 for seed in args.case_seeds)):
        parser.error("--case-seeds must contain exactly --cases distinct nonnegative seeds")
    if len(set(splits)) != len(splits):
        parser.error("--splits must be distinct")
    if len(set(rollout_seeds)) != len(rollout_seeds) or any(seed < 0 for seed in rollout_seeds):
        parser.error("--rollout-seeds must be distinct nonnegative integers")
    try:
        from . import camera
        camera.environment()
        if args.server:
            from .remote import RemotePolicy
            remote = RemotePolicy(args.server, timeout=180)
            identity = dict(remote.identity)
            factory_spec = ("server", args.server, identity)
        else:
            from .remote import load_factory, policy_identity
            identity = {"name": args.policy, "factory": args.policy, "args": policy_args,
                        "model": policy_identity(load_factory(args.policy, policy_args))}
            factory_spec = ("factory", args.policy, policy_args)
        from .evaluation import evaluate
        evaluate(factory_spec=factory_spec, families=families, splits=splits,
                 cases=count, rollout_seeds=rollout_seeds, training_seed=args.training_seed,
                 root_seed=args.root_seed, cases_dir=cases_dir, out=args.out,
                 workers=args.workers, allow_generated=args.allow_generated,
                 case_seeds=args.case_seeds, condition=args.condition,
                 use_rollout_seed=args.use_rollout_seed, resume=args.resume, save_traces=args.save_traces,
                 argv=[prog, *command], identity=identity, instruction_cache_dir=args.instruction_cache_dir)
    except Exception as exc:
        parser.exit(1, f"{prog}: {exc}\n")
    return 0


def report_main(argv=None):
    prog = Path(sys.argv[0]).name if sys.argv else "robovif-eval-report"
    if prog not in ("robovif-eval-report", "vif-eval-report"):
        prog = "robovif-eval-report"
    parser = argparse.ArgumentParser(prog=prog, description="Reported cells: the mean over three training seeds.")
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--json", dest="json_out", type=Path, metavar="OUT")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    from .results import report
    try:
        result = report(args.dirs, allow_incomplete=args.allow_incomplete)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except Exception as exc:
        parser.exit(1, f"{prog}: {exc}\n")
    columns = ("family / split", "success (%)", "confusion (%)", "fail (%)", "progress (%)")
    table = [columns]
    for key, group in result["by_key_split"].items():
        table.append((key, *("--" if group[name] is None else f"{group[name]:.1f}"
                             for name in ("success", "confusion", "fail", "progress"))))
    widths = [max(len(row[index]) for row in table) for index in range(len(columns))]
    for row in table:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)))
    if result.get("draft"):
        print("Draft: " + "; ".join(result["draft_reasons"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

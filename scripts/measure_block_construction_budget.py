#!/usr/bin/env python3
"""Construction budgets from the fixed first-20 calibration cohort."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from vifbench.families.block_build import design, split
from vifbench.families.block_build.construction_budget import (
    runtime as measurement_runtime, source_hashes as measurement_source_hashes,
)

MISSION_TYPES = ("bridge", "castle")


def receipt(report, report_path):
    sources = measurement_source_hashes()
    if any(
        report["source_hashes"].get(path) != digest for path, digest in sources.items()
    ):
        raise ValueError("measurement source does not match this checkout")
    runtime = measurement_runtime()
    if report["runtime"].get("box_distance_fix") != runtime.get("box_distance_fix"):
        raise ValueError("measurement construction collider changed")
    try:
        measured_python = [
            int(v) for v in report["runtime"]["python"].split()[0].split(".")[:2]
        ]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("measurement Python runtime is missing or invalid") from exc
    if measured_python != runtime["python"]:
        raise ValueError("measurement Python runtime changed")
    revision = report.get("evaluation_revision")
    if revision is not None:
        evaluation_runtime = revision["evaluation_runtime"]
        evaluated_python = [
            int(v) for v in evaluation_runtime["python"].split()[0].split(".")[:2]
        ]
        if evaluated_python != runtime["python"] or any(
            evaluation_runtime[name] != runtime["versions"][name]
            for name in ("numpy", "scipy")
        ):
            raise ValueError("rejudgement numerical runtime changed")
    if any(
        report["runtime"].get(name) != version
        for name, version in runtime["versions"].items()
    ):
        raise ValueError("measurement numerical runtime changed")
    measured_assets = {
        path.split("models/assets/", 1)[-1]: digest
        for path, digest in report["runtime"]["robot_assets"].items()
    }
    if measured_assets != runtime["robot_assets"]:
        raise ValueError("measurement installed model assets changed")
    cases = report["test_cases"]
    # Never choose successful replacement seeds. Extra measured cases are
    # retained in REPORT, but calibration always uses the scheduled prefix.
    prefix = {(mt, name, c["seed"]) for mt in MISSION_TYPES
        for name, field in split.SCHEDULES.items()
        for c in split.allocation(mt)[field][:20]}
    cases = [c for c in cases if (c["mission_type"], c["split"], c["seed"]) in prefix]
    identities = [(r["mission_type"], r["split"], r["seed"]) for r in cases]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate measurement cases")
    if any(
        mt not in MISSION_TYPES or name not in split.SCHEDULES
        for mt, name, _seed in identities
    ):
        raise ValueError("unknown measurement namespace")
    coverage = Counter((r["mission_type"], r["split"]) for r in cases)
    for mission_type in MISSION_TYPES:
        for name, field in split.SCHEDULES.items():
            available = len(split.allocation(mission_type)[field])
            if available and coverage[mission_type, name] < min(20, available):
                raise ValueError(f"insufficient case coverage: {mission_type}/{name}")
            actual = sorted(
                r["seed"]
                for r in cases
                if (r["mission_type"], r["split"]) == (mission_type, name)
            )
            expected = [
                r["seed"] for r in split.allocation(mission_type)[field][: len(actual)]
            ]
            if actual != expected:
                raise ValueError(
                    f"measurement roster is not the scheduled prefix: {mission_type}/{name}"
                )
    lengths = {mt: [] for mt in MISSION_TYPES}
    accepted = Counter()
    for case in cases:
        if report.get("execution_cohorts"):
            from scripts.merge_block_construction_reports import physics_runtime
            if physics_runtime(case["runtime"]) != physics_runtime(report["runtime"]):
                raise ValueError("case physical runtime differs from measurement")
        if not case.get("finalized") or len(case.get("rollouts", [])) != 3:
            raise ValueError("unfinished measurement case")
        if case.get("calibration") is not True:
            raise ValueError("measurement case is not an explicit calibration run")
        if [row.get("sibling") for row in case["rollouts"]] != [0, 1, 2]:
            raise ValueError("measurement sibling roster must be 0, 1, 2")
        for row in case["rollouts"]:
            if (
                not row.get("completed")
                or not row.get("physics_qualified")
                or not row.get("transit_speed_qualified")
            ):
                continue
            steps = row["steps"]
            if type(steps) is not int or steps <= 0:
                raise ValueError("invalid physical execution length")
            lengths[case["mission_type"]].append(steps)
            accepted[case["mission_type"], case["split"]] += 1
    if any(
        not sum(n for (mt, _), n in accepted.items() if mt == mission_type)
        for mission_type in MISSION_TYPES
    ):
        raise ValueError("every mission type needs successful physical length samples")
    measured = {}
    for mt, values in lengths.items():
        p95 = float(np.percentile(values, 95))
        measured[mt] = dict(step_budget=max(300, math.ceil(3*p95)),
            sample_count=len(values), oracle_length_p95=p95,
            median=float(np.median(values)), maximum=max(values),
            attempted=sum(len(c["rollouts"]) for c in cases if c["mission_type"] == mt))
    return dict(
        schema="block_build.construction_step_budget.v1",
        family="block_build",
        status="measured",
        mission_types=measured,
        sample_definition="completed goal/physics-qualified rollouts with transit p90 in 0.3–0.65 m/s; brisk target 0.45–0.60 reported separately; execution lengths exclude fixed-budget padding",
        source_report=str(report_path),
        source_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        qualification_command=report["command"],
        execution_cohorts=report.get("execution_cohorts"),
        measurement_source_sha256=sources,
        measurement_runtime=runtime,
        measurement_mode=(
            "cached_physics_rejudgement" if revision else "direct_calibration"
        ),
        evaluation_revision=revision,
        samples_per_split={
            f"{mt}/{name}": n for (mt, name), n in sorted(accepted.items())
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("vifbench/families/block_build/construction_step_budget.json"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = receipt(json.loads(args.report.read_text()), args.report)
    if not args.dry_run:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "mission_types",
                    "samples_per_split",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

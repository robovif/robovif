"""One published, oracle-measured step budget for the whole block family."""

import json
import hashlib
import math
import importlib.metadata
import importlib.util
import sys
from pathlib import Path
from vifbench.runtime_certification import block_build_runtime_mismatch


def measurement_runtime():
    from .collision import binding as collider_binding
    assets = Path(importlib.util.find_spec("robosuite").origin).parent / "models/assets"
    paths = (
        list((assets / "robots/panda").rglob("*"))
        + list((assets / "grippers/meshes/panda_gripper").rglob("*"))
        + list((assets / "bases/meshes/rethink_mount").rglob("*"))
        + list((assets / "bases").glob("*.xml"))
        + [assets / "grippers/panda_gripper.xml"]
        + list(assets.rglob("*.xml"))
    )
    return dict(
        python=list(sys.version_info[:2]),
        versions={
            name: importlib.metadata.version(name)
            for name in ("mujoco", "robosuite", "numpy", "scipy")
        },
        robot_assets={
            str(p.relative_to(assets)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))
            if p.is_file()
        },
        box_distance_fix=collider_binding(),
    )


def measurement_source_hashes():
    family = Path(__file__).resolve().parent
    root = family.parents[2]
    paths = sorted(family.glob("*.py")) + sorted(
        (family / "allocations").glob("*.json")
    )
    paths += [path for path in sorted((family / "native_box").rglob("*")) if path.is_file()]
    for folder in (root / "vifbench/core", root / "vifbench/envs", root / "assetgen"):
        paths.extend(sorted(folder.glob("*.py")))
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def step_budget(*, required=True):
    path = Path(__file__).with_name("step_budget.json")
    if not path.exists():
        if required:
            raise RuntimeError(
                "block_build step budget has not been measured; use explicit calibration mode"
            )
        return None
    data = json.loads(path.read_text())
    if (
        data["status"] != "measured"
        or type(data["step_budget"]) is not int
        or type(data.get("sample_count")) is not int
        or data["sample_count"] <= 0
        or type(data.get("oracle_length_p95")) not in (int, float)
        or not math.isfinite(data.get("oracle_length_p95", float("nan")))
        or data["oracle_length_p95"] <= 0
        or data["step_budget"] != max(300, math.ceil(3 * data["oracle_length_p95"]))
    ):
        raise ValueError("invalid block_build step budget receipt")
    if data.get("measurement_source_sha256") != measurement_source_hashes():
        raise RuntimeError(
            "block_build budget source changed; remeasure in calibration mode"
        )
    current_runtime = measurement_runtime()
    if data.get("measurement_runtime") != current_runtime:
        block_build_runtime_mismatch(
            data.get("measurement_runtime"),
            current_runtime,
            "block_build budget runtime/model changed; remeasure in calibration mode",
        )
    return int(data["step_budget"])

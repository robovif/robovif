"""One measured budget for load, independent of sibling identity."""
import hashlib
import json
import math
from pathlib import Path
from vifbench.runtime_certification import runtime_mismatch


def source_hashes():
    root=Path(__file__).resolve().parents[3]
    paths=list(Path(__file__).parent.glob("*.py"))
    paths+=list((Path(__file__).parent/"allocations").glob("*.json"))
    for folder in ("vifbench/motion","vifbench/envs","vifbench/core","assetgen"):
        paths+=list((root/folder).glob("*.py"))
    paths+=[root/"vifbench/action_contract.py"]
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


def step_budget(*, required=True):
    path=Path(__file__).with_name("step_budget.json")
    if not path.is_file():
        if required: raise RuntimeError("train_cargo load budget has not been measured")
        return None
    data=json.loads(path.read_text())
    p95 = data.get("oracle_length_p95")
    if (data.get("schema") != "train_cargo.load_budget.v1"
        or data.get("mission_type") != "load"
        or type(data.get("sample_count")) is not int or data["sample_count"] <= 0
        or type(data.get("step_budget")) is not int
        or type(p95) not in (int, float) or not math.isfinite(p95) or p95 <= 0
        or data["step_budget"] != max(300, math.ceil(3*p95))):
        raise ValueError("invalid train_cargo budget receipt")
    if data.get("source_sha256")!=source_hashes():
        raise RuntimeError("train_cargo source changed; remeasure the step budget")
    from vifbench.envs.measurement import panda_runtime
    if data.get("runtime")!=panda_runtime():
        runtime_mismatch("train_cargo runtime/model changed; remeasure the step budget")
    return int(data["step_budget"])

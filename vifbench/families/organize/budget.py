"""Fixed measured budgets, selected by mission type before the rollout."""
import json
import hashlib
from pathlib import Path
from .split import MISSION_TYPES

ROOT=Path(__file__).resolve().parents[3]


def step_budget(mission_type):
    if mission_type not in MISSION_TYPES:
        raise ValueError(f"unknown organize mission type {mission_type!r}")
    path = Path(__file__).with_name("budget.json")
    if not path.exists():
        raise RuntimeError("organize has no qualified mission-type step budgets; run the gates first")
    manifest=json.loads(path.read_text())
    sources=manifest.get('source_sha256')
    if not isinstance(sources,dict) or not sources:
        raise RuntimeError('organize step budgets lack their measured source binding')
    for name,expected in sources.items():
        source=(ROOT/name).resolve()
        if not source.is_relative_to(ROOT.resolve()):
            raise RuntimeError('invalid organize budget source path')
        try:actual=hashlib.sha256(source.read_bytes()).hexdigest()
        except OSError as exc:
            raise RuntimeError(f'organize budget source missing: {name}') from exc
        if actual!=expected:
            raise RuntimeError(f'organize step budgets are stale: {name}')
    value = manifest.get("mission_types", {}).get(mission_type, {})
    if (value.get("qualified") is not True
            or type(value.get("step_budget")) is not int
            or value["step_budget"] < 300):
        raise RuntimeError(f"organize {mission_type} step budget is not qualified")
    return value["step_budget"]

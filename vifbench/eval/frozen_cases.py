"""Frozen test cases: a generated case written to a file and loaded back bit for bit.

Today an evaluation regenerates every case from its seed (splits.generate_test_case). The
generator's float results depend on the machine's numeric kernels, and the case id is a hash
of the exact float bits (TestCase.uid), so the same seed can give another id on another CPU
class, and with it other rollout seeds (runner._rollout_seed). A frozen case removes that
step: the file holds TestCase.to_dict and the id; load rebuilds the case with
TestCase.from_dict and refuses the file unless the rebuilt case has the recorded id.
JSON keeps Python floats exactly (shortest repr round-trips), so no rounding is involved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from vifbench.core.test_case import TestCase
from vifbench.eval.instruction_cache import cache_entry_dir, instruction_cache_key

SCHEMA = 'vifbench.frozen_test_case.v1'


def freeze(case: TestCase, *, family: str, split: str, seed: int, mission_type: str | None = None,
           source: dict[str, Any] | None = None) -> dict[str, Any]:
    data = case.to_dict()
    return dict(schema=SCHEMA, family=family, mission_type=mission_type, split=split, seed=int(seed),
                cell=case.tasks[0].cell.format(), uid=str(case.uid),
                case_sha256=hashlib.sha256(case.canonical_json().encode('utf-8')).hexdigest(),
                split_selection=getattr(case, 'split_selection', None), source=source or {}, case=data)


def write(path: Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True, ensure_ascii=False) + '\n')


def load(path: Path) -> TestCase:
    record = json.loads(Path(path).read_text())
    if record.get('schema') != SCHEMA:
        raise ValueError(f'{path}: not a frozen test case')
    case = TestCase.from_dict(record['case'])
    digest = hashlib.sha256(case.canonical_json().encode('utf-8')).hexdigest()
    if case.uid != record['uid'] or digest != record['case_sha256']:
        raise ValueError(f'{path}: rebuilt case {case.uid} differs from the frozen {record["uid"]}')
    case.validate()
    if record.get('split_selection') is not None:
        case.split_selection = record['split_selection']
    case.frozen_source = dict(path=str(path), seed=record['seed'], split=record['split'])
    return case


def instruction_cache_path(cache_dir: str | Path, case: TestCase, task_idx: int, **kwargs: Any) -> Path:
    """Return the content-addressed instruction cache directory for a frozen test case task."""
    return cache_entry_dir(cache_dir, case, task_idx, **kwargs)


__all__ = ['SCHEMA', 'freeze', 'write', 'load', 'instruction_cache_key', 'instruction_cache_path']

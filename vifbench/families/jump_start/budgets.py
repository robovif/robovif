"""budgets stay unavailable until production oracle calibration passes."""
import hashlib
import json
import math
from pathlib import Path
from vifbench.runtime_certification import runtime_mismatch
import numpy as np


def source_hashes():
    root = Path(__file__).resolve().parents[3]
    paths = list(Path(__file__).parent.glob('*.py'))
    for directory in ('vifbench/motion', 'vifbench/envs', 'vifbench/core', 'assetgen'):
        paths += list((root/directory).glob('*.py'))
    paths += [root/'vifbench/action_contract.py', root/'vifbench/proprioception.py']
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def calibration(lengths):
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or not len(lengths) or not np.isfinite(lengths).all() or np.any(lengths < 1):
        raise ValueError('completed production oracle lengths required')
    p95 = float(np.quantile(lengths, .95, method='linear'))
    return dict(sample_count=len(lengths), oracle_length_p95=p95,
                step_budget=max(300, math.ceil(3*p95)))


def step_budget(mission_type, *, required=True):
    if mission_type not in ('easy', 'hard'):
        raise ValueError('unknown jump_start mission type')
    path = Path(__file__).with_name('step_budgets.json')
    receipt = json.loads(path.read_text()) if path.exists() else {}
    row = receipt.get(mission_type, {})
    if not row.get('qualified'):
        if required:
            raise RuntimeError(f'jump_start/{mission_type} production oracle budget is not qualified')
        return None
    if row.get('source_sha256') != source_hashes():
        raise RuntimeError('jump_start source changed; requalify oracle and budgets')
    from vifbench.envs.measurement import panda_runtime
    if row.get('runtime') != panda_runtime():
        runtime_mismatch('jump_start runtime changed; requalify oracle and budgets')
    computed = calibration(row['oracle_lengths'])
    if any(row.get(key) != value for key, value in computed.items()):
        raise ValueError('invalid jump_start calibration receipt')
    return computed['step_budget']

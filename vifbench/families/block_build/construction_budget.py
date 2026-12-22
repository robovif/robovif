"""Budgets for solver-driven bridge and castle missions only."""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from vifbench.runtime_certification import block_build_runtime_mismatch

from .budget import measurement_runtime, measurement_source_hashes


def source_hashes():
    root = Path(__file__).resolve().parents[3]
    result = measurement_source_hashes()
    result.update({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((root / 'vifbench/motion').glob('*.py'))})
    for p in sorted((root / 'assets/backdrop_props').rglob('*')):
        if p.is_file() and (p.name == 'asset.json' or p.suffix == '.xml'):
            result[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ('qualify_block_build.py', 'measure_block_construction_budget.py', 'merge_block_construction_reports.py', 'summarize_block_construction_prefix.py'):
        p = root / 'scripts' / name
        result[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def runtime():
    result = measurement_runtime()
    result['versions'].update({name: _package_version(name)
        for name in ('mink', 'toppra', 'qpsolvers', 'quadprog')})
    return result


def runtime_compatible(recorded, current):
    """Equal, or equal apart from where the same pinned engine is installed.

    The collider links with an RPATH, so moving the environment changes the
    engine path, its directory and the generated library's digest. Every build
    input stays compared; collision.binding verifies the local library.
    """
    if recorded == current:
        return True
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    left, right = deepcopy(recorded), deepcopy(current)
    first, second = left.get('box_distance_fix'), right.get('box_distance_fix')
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    first_identity, second_identity = first.get('identity'), second.get('identity')
    if not isinstance(first_identity, dict) or not isinstance(second_identity, dict):
        return False
    if any(identity.get('schema') != 'block_build.scoped_box_collider.v1'
           for identity in (first_identity, second_identity)):
        return False
    locations = ('engine_path', 'link_directory')
    first_location = tuple(first_identity.get(key) for key in locations)
    second_location = tuple(second_identity.get(key) for key in locations)
    if first_location == second_location or not all(isinstance(value, str) and value
                                                   for value in first_location + second_location):
        return False
    for box, identity in ((first, first_identity), (second, second_identity)):
        digest = box.get('library_sha256')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            return False
        for key in locations:
            identity.pop(key)
        box.pop('library_sha256')
    return left == right


def step_budget(mission_type, *, required=True):
    if mission_type not in ('bridge', 'castle'):
        raise ValueError('construction budget requires bridge or castle')
    path = Path(__file__).with_name('construction_step_budget.json')
    if not path.exists():
        if not required:
            return None
        raise RuntimeError('construction step budget has not been measured; use calibration mode')
    data = json.loads(path.read_text())
    if data.get('schema') != 'block_build.construction_step_budget.v1' or data.get('status') != 'measured':
        raise ValueError('invalid construction budget receipt')
    row = data['mission_types'][mission_type]
    if (type(row.get('step_budget')) is not int or type(row.get('sample_count')) is not int
            or row['sample_count'] <= 0 or type(row.get('oracle_length_p95')) not in (float, int)
            or not math.isfinite(row['oracle_length_p95']) or row['oracle_length_p95'] <= 0
            or row['step_budget'] != max(300, math.ceil(3*row['oracle_length_p95']))):
        raise ValueError('invalid construction budget formula or samples')
    if data.get('measurement_source_sha256') != source_hashes():
        raise RuntimeError('construction budget source changed; remeasure in calibration mode')
    current_runtime = runtime()
    if not runtime_compatible(data.get('measurement_runtime'), current_runtime):
        block_build_runtime_mismatch(
            data.get('measurement_runtime'),
            current_runtime,
            'construction budget runtime/model changed; remeasure in calibration mode',
        )
    return row['step_budget']

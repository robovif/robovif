"""Technical recording gate for 's required production checks."""
import json
from pathlib import Path
from vifbench.runtime_certification import runtime_mismatch
from .budgets import source_hashes, step_budget
from vifbench.envs.measurement import panda_runtime


def require_recording_ready(level):
    path = Path(__file__).with_name('validation.json')
    if not path.exists():
        raise RuntimeError('jump_start recording waits for production qualification, shortcut tests and inspected media')
    receipt = json.loads(path.read_text())
    if receipt.get('source_sha256') != source_hashes():
        raise RuntimeError('jump_start validation source changed')
    if receipt.get('runtime') != panda_runtime():
        runtime_mismatch('jump_start validation runtime changed')
    qualification = receipt.get('qualification',{})
    if (qualification.get('passed') is not True or qualification.get('full_cohort') is not True
            or qualification.get('cases',0) < 450 or qualification.get('passed_cases') != qualification.get('cases')):
        raise RuntimeError('jump_start production qualification is incomplete')
    shortcut = receipt.get('shortcut',{})
    cells = shortcut.get('cells',[])
    if shortcut.get('passed') is not True or not cells:
        raise RuntimeError('jump_start shortcut tests are incomplete')
    observed = set()
    for row in cells:
        bounds = row.get('interval95',[])
        role_counts = row.get('role_counts',[])
        if (row.get('total',0) < 200 or len(bounds) != 2 or not 0 <= bounds[0] <= .5 <= bounds[1] <= 1
                or len(role_counts) != 2 or min(role_counts) < 100 or row.get('includes_chance') is not True):
            raise RuntimeError('jump_start final-image or final-window role test failed')
        observed.add((row.get('level'),row.get('input'),row.get('domain')))
    if observed != {(difficulty,kind,domain) for difficulty in ('easy','hard') for kind in ('final','last_2s') for domain in ('raw','h264')}:
        raise RuntimeError('both difficulties and both shortcut inputs are required')
    review = receipt.get('review',{})
    if review.get('inspected') is not True or review.get('clips') != 8:
        raise RuntimeError('jump_start production review media are not completely inspected')
    if receipt.get('ci',{}).get('no_new_failures') is not True:
        raise RuntimeError('jump_start awaits the complete CI comparison')
    return step_budget(level)

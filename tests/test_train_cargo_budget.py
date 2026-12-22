"""Cargo budget lookup validates the receipt and keeps source guards closed."""
import json

import pytest

from vifbench.families.train_cargo import budget
from vifbench.envs import measurement


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, '__file__', str(tmp_path / 'budget.py'))
    monkeypatch.setattr(budget, 'source_hashes', lambda: {'oracle.py': 'current'})
    monkeypatch.setattr(measurement, 'panda_runtime', lambda: {'runtime': 'current'})
    value = dict(schema='train_cargo.load_budget.v1', mission_type='load',
                 sample_count=300, oracle_length_p95=547, step_budget=1641,
                 source_sha256={'oracle.py': 'current'}, runtime={'runtime': 'current'})
    def save(**updates):
        (tmp_path / 'step_budget.json').write_text(json.dumps({**value, **updates}))
    save()
    return save


def test_source_and_runtime_changes_require_remeasurement(receipt, monkeypatch):
    assert budget.step_budget() == 1641
    receipt(source_sha256={'oracle.py': 'old'})
    with pytest.raises(RuntimeError, match='source changed'):
        budget.step_budget()
    receipt(runtime={'runtime': 'old'})
    with pytest.raises(RuntimeError, match='runtime/model changed'):
        budget.step_budget()


@pytest.mark.parametrize('updates', [
    {'schema': 'unknown'}, {'sample_count': True}, {'sample_count': 0},
    {'step_budget': 1641.0}, {'step_budget': True}, {'step_budget': 1642},
    {'oracle_length_p95': True}, {'oracle_length_p95': None},
    {'oracle_length_p95': float('nan')}, {'oracle_length_p95': float('inf')},
    {'oracle_length_p95': -1},
])
def test_malformed_receipts_are_rejected(receipt, updates):
    receipt(**updates)
    with pytest.raises(ValueError, match='invalid train_cargo budget receipt'):
        budget.step_budget()

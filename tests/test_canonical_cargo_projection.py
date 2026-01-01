"""Cargo padding remains scoped during public-posture endpoint selection."""
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.motion import MotionSolver, IKError, MotionPlanningError


class CargoInverse:
    payload_geoms = {10}
    self_geoms = {1, 2}

    def __init__(self):
        self.calls = []
        self.accepted = []
        self.model = SimpleNamespace(geom=lambda gid: SimpleNamespace(name=f'geom_{gid}'))

    def solve(self, p, r, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(q=np.full(7, .1 if kwargs['collision'] else .2))

    def clearance(self, q, excluded, *, contact, **kwargs):
        self.accepted.append((q.copy(), excluded, contact, kwargs))
        return True, .006, (10, 20)


def test_cargo_floor_applies_to_scene_proposal_and_final_acceptance_only():
    ik = CargoInverse()
    floor = {(10, 20): .006}
    q = MotionSolver._scene_public_proposal(ik, np.zeros(3), np.eye(3), np.zeros(7),
        {}, exclude_geoms=('destination',), contact=True, minimum_distances=floor)
    assert ik.calls[0]['minimum_distances'] is floor
    assert ik.calls[0]['collision'] is True
    # The public inverse is pose-defined and independent of payload metadata.
    assert ik.calls[1]['collision'] is False and ik.calls[1]['converged_posture']
    assert 'minimum_distances' not in ik.calls[1]
    np.testing.assert_array_equal(q, np.full(7, .2))
    accepted_q, excluded, contact, kwargs = ik.accepted[-1]
    np.testing.assert_array_equal(accepted_q, q)
    assert excluded == ('destination',) and contact
    assert kwargs['minimum_distances'] is floor


@pytest.mark.parametrize('pair', [(1, 2), (10, 1), (20, 30)])
def test_cargo_endpoint_floor_cannot_relax_arm_self_or_unrelated_scene_pairs(pair):
    ik = CargoInverse()
    with pytest.raises(ValueError, match='cargo/scene'):
        MotionSolver._scene_public_proposal(ik, np.zeros(3), np.eye(3), np.zeros(7),
            {}, minimum_distances={pair: .006})
    assert not ik.calls


def test_payload_free_endpoint_keeps_nominal_acceptance():
    ik = CargoInverse()
    MotionSolver._scene_public_proposal(ik, np.zeros(3), np.eye(3), np.zeros(7), {})
    assert all('minimum_distances' not in call for call in ik.calls)
    assert not ik.accepted[-1][-1]


def test_cargo_collision_after_public_projection_is_rejected():
    ik = CargoInverse()
    ik.clearance = lambda *args, **kwargs: (False, -.002, (10, 20))
    diagnostics = {}
    with pytest.raises(IKError, match='scene clearance'):
        MotionSolver._scene_public_proposal(ik, np.zeros(3), np.eye(3), np.zeros(7),
            diagnostics, minimum_distances={(10, 20): .006})
    assert diagnostics['public_endpoint_failure']['pair'] == ['geom_10', 'geom_20']
    assert diagnostics['public_endpoint_failure']['distance_m'] == -.002


def path_inverse(reference_gap):
    return SimpleNamespace(payload_geoms={10}, self_geoms={1},
        initial_buffer_gaps=lambda *args, **kwargs: {(10, 20): (reference_gap, .01)} if reference_gap < .01 else {},
        collision_pair_caps=lambda *args, **kwargs: {(10, 20): .01},
        geom_distance=lambda *args: reference_gap)


def test_public_reference_cannot_rebase_actual_start_cargo_floor_downward():
    diagnostics = {'ik_initial_clearance_floors': [{'pair': [10, 20], 'floor_m': .007}]}
    with pytest.raises(MotionPlanningError, match='weakens measured initial cargo clearance'):
        MotionSolver._initial_path_gaps(path_inverse(.006), np.zeros(7), (), False, diagnostics)
    accepted = MotionSolver._initial_path_gaps(path_inverse(.008), np.zeros(7), (), False, diagnostics)
    assert accepted[(10, 20)] == (.007, .01)
    # Even immediate recovery must retain the physical origin for bounded exit.
    accepted = MotionSolver._initial_path_gaps(path_inverse(.012), np.zeros(7), (), False, diagnostics)
    assert accepted[(10, 20)] == (.007, .01)


def test_public_reference_cannot_invent_an_unobserved_initial_cargo_allowance():
    with pytest.raises(MotionPlanningError, match='unobserved cargo clearance padding'):
        MotionSolver._initial_path_gaps(path_inverse(.006), np.zeros(7), (), False, {})
    # Following stop chunks cannot reopen an allowance from the old plan start.
    diagnostics = {'ik_initial_clearance_floors': [{'pair': [10, 20], 'floor_m': .007}],
                   'stop_sample_indices': [10]}
    with pytest.raises(MotionPlanningError, match='unobserved cargo clearance padding'):
        MotionSolver._initial_path_gaps(path_inverse(.008), np.zeros(7), (), False, diagnostics)


def test_stationary_public_pose_cannot_hide_outstanding_actual_cargo_escape():
    # A public pose can be nominally safe while actual cargo lags in padding.
    # An empty geometric path has no certificate for that physical departure.
    ik = SimpleNamespace(payload_geoms={10}, clearance=lambda *args, **kwargs: (True, .012, None))
    diagnostics = {'ik_initial_clearance_floors': [{'pair': [10, 20], 'floor_m': .006}],
                   'actual_start_q': np.full(7, .1).tolist()}
    q = np.zeros(7)
    with pytest.raises(MotionPlanningError, match='stationary motion cannot certify actual cargo'):
        MotionSolver()._trajectory(ik, [q, q.copy()], [()], [False], diagnostics, aux=1.)

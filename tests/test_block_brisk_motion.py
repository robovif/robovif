"""The faster approach still slows the solved path before a physical stop."""
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.families.block_build.construction_oracle import ConstructionMotionSolver
from vifbench.families.train_cargo.oracle import CargoMotionSolver


@pytest.mark.parametrize('solver_class', (ConstructionMotionSolver, CargoMotionSolver))
def test_spatial_approach_profile_keeps_final_centimetre_slow(solver_class):
    ik = SimpleNamespace(
        ranges=np.repeat([[-3., 3.]], 7, axis=0),
        collision_pair_caps=lambda *args, **kwargs: {},
        solve=lambda position, rotation, seed, **kwargs: SimpleNamespace(
            q=np.r_[position, np.zeros(4)], iterations=0),
        forward=lambda q: (np.asarray(q[:3]).copy(), np.eye(3)),
        tool_velocity=lambda q, dq: np.asarray(dq[:3]),
        tool_jacobian=lambda q: np.vstack((np.eye(3, 7), np.zeros((3, 7)))),
        clearance=lambda *args, **kwargs: (True, .1, None),
    )
    qs = [np.r_[x, np.zeros(6)] for x in (0., .05, .35, .39)]
    lengths = []
    for spatial in (False, True):
        extra = {'near_event_speed': .045 if spatial else None} if solver_class is ConstructionMotionSolver else {}
        solver = solver_class(time_stretch=1., transit_speed=.60,
            transit_speed_ceiling=.65, approach_speed=.12 if spatial else .045,
            **extra)
        solver._approach_goal = np.array([.39, 0., 0.])
        diagnostics = {'collision_checks': 0}
        samples = solver._trajectory(ik, qs, [(), (), ()], [False, False, True],
            diagnostics, aux=1., global_lines=[None, None,
                (np.array([.35, 0., 0.]), np.array([.39, 0., 0.]))])
        positions = np.array([np.zeros(3)] + [sample.position for sample in samples])
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1)/.05
        final = (positions[:-1, 0] >= .38) & (positions[1:, 0] >= .38)
        assert final.any()
        assert max(speeds[final]) <= .045 + 1e-6
        assert diagnostics['joint_velocity_limit_ratio'] <= 1. + 1e-8
        assert diagnostics['joint_acceleration_limit_ratio'] <= 1. + 1e-8
        np.testing.assert_allclose(positions[-1], [.39, 0., 0.], atol=1e-10)
        lengths.append(len(samples))
    assert lengths[1] < lengths[0]

"""Positive initial buffer bounds apply to IK proposals and full path checks."""
import numpy as np
import pytest
from tests.test_motion_payload import swept_env
from vifbench.motion import IKError, IKSolver
from vifbench.motion.payload import planning_payloads


def _nearby_payload(env):
    import mujoco
    env._backend.sim.data.mocap_pos[0] = [.166, 0., .7]
    mujoco.mj_forward(env._backend.sim.model, env._backend.sim.data)
    ik = IKSolver(env)
    ik.set_payloads(planning_payloads(env))
    q = ik.current_q()
    position, rotation = ik.forward(q)
    gaps = ik.initial_buffer_gaps(q, ())
    assert gaps
    return ik, q, position, rotation, {pair: gap for pair, (gap, cap) in gaps.items()}


def test_ik_can_propose_exact_current_pose_inside_only_observed_positive_buffer(swept_env):
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    before = swept_env._backend.sim.data.qpos.copy()
    with pytest.raises(IKError):
        ik.solve(position, rotation, seed=q, iterations=0)
    result = ik.solve(position, rotation, seed=q, iterations=0, minimum_distances=floors)
    np.testing.assert_array_equal(result.q, q)
    assert not ik.clearance(result.q)[0]
    assert ik.clearance(result.q, minimum_distances=floors)[0]
    np.testing.assert_array_equal(swept_env._backend.sim.data.qpos, before)


@pytest.mark.parametrize('floor', [-.001, 0., .002, .02, float('nan')])
def test_ik_initial_buffer_cannot_lower_observed_gap_or_replace_positive_margin(swept_env, floor):
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    pair = next(iter(floors))
    with pytest.raises(ValueError):
        ik.solve(position, rotation, seed=q, iterations=0, minimum_distances={pair: floor})


def test_ik_initial_buffer_cannot_authorize_an_already_penetrating_start(swept_env):
    import mujoco
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    swept_env._backend.sim.data.mocap_pos[0] = [.15, 0., .7]
    mujoco.mj_forward(ik.model, swept_env._backend.sim.data)
    with pytest.raises(ValueError, match='separated starting gap'):
        ik.solve(position, rotation, seed=q, iterations=0, minimum_distances=floors)


def test_positive_start_floor_requires_collision_validation(swept_env):
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    with pytest.raises(ValueError, match="full collision validation"):
        ik.solve(position, rotation, seed=q, iterations=0, collision=False,
                 minimum_distances=floors)


def test_positive_start_floor_does_not_replace_nominal_qp_margin(swept_env):
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    pairs, limit = ik.collision_pairs()
    assert all(cap == .01 for pair, cap in ik.collision_pair_caps().items() if pair in floors)
    ik.solve(position, rotation, seed=q, iterations=0, minimum_distances=floors)
    assert ik.collision_pairs()[1] is limit
    assert all(cap == .01 for pair, cap in ik.collision_pair_caps().items() if pair in floors)


def test_stationary_plan_cannot_repeat_a_positive_initial_buffer_forever(swept_env):
    from vifbench.motion import MotionPlanningError, MotionSolver
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    assert ik.clearance(q, minimum_distances=floors)[0]
    with pytest.raises(MotionPlanningError, match="stationary motion"):
        MotionSolver()._trajectory(ik, [q, q.copy()], [()], [False], {}, aux=1.)


def test_non_payload_planner_does_not_enable_initial_ik_padding():
    from types import SimpleNamespace
    from vifbench.motion import KeyPose, MotionSolver, MotionPlanningError
    def no_floor_capture(*args, **kwargs):
        raise AssertionError("non-payload planner changed its clearance policy")
    def fail(*args, **kwargs):
        assert "minimum_distances" not in kwargs
        raise IKError("deliberately unreachable")
    ik = SimpleNamespace(current_q=lambda: np.zeros(7), payload_geoms=set(),
        forward=lambda q: (np.zeros(3), np.eye(3)), solve=fail,
        initial_buffer_gaps=no_floor_capture, set_payloads=lambda payloads: None)
    solver = MotionSolver()
    solver._ik = lambda *args: ik
    with pytest.raises(MotionPlanningError):
        solver.plan(SimpleNamespace(), [KeyPose([1., 0., 0.])])


@pytest.mark.parametrize("floor", [-.001, 0., float("nan"), .02])
def test_direct_scalar_clearance_never_accepts_nonpositive_or_oversized_floor(swept_env, floor):
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    pair = next(iter(floors))
    with pytest.raises(ValueError, match="finite positive"):
        ik.clearance(q, minimum_distances={pair: floor})


def test_certified_endpoint_floor_requires_the_exact_planned_arm_start():
    from types import SimpleNamespace
    from vifbench.motion import MotionSolver, MotionPlan, MotionPlanningError
    solver = MotionSolver()
    solver._ik = lambda *args: SimpleNamespace(current_q=lambda: np.full(7, .001))
    plan = MotionPlan([], diagnostics={"ik_initial_clearance_floors": [{"pair": [1, 2], "floor_m": .006}]},
                      start_q=np.zeros(7))
    with pytest.raises(MotionPlanningError, match="live arm changed"):
        solver.execute(SimpleNamespace(_motion_setpoint=object()), plan)


@pytest.mark.parametrize("diagnostic", ["ik_initial_clearance_floors", "initial_buffer_escape_pairs"])
def test_every_escape_certification_requires_exact_execution_start(diagnostic):
    from types import SimpleNamespace
    from vifbench.motion import MotionSolver, MotionPlan, MotionPlanningError
    solver = MotionSolver()
    solver._ik = lambda *args: SimpleNamespace(current_q=lambda: np.full(7, .001))
    plan = MotionPlan([], diagnostics={diagnostic: [{"pair": [1, 2]}]}, start_q=np.zeros(7))
    with pytest.raises(MotionPlanningError, match="live arm changed"):
        solver.execute(SimpleNamespace(_motion_setpoint=object()), plan)


def test_repeated_entry_cannot_erase_cargo_escape_requirement_with_later_exclusion(swept_env, monkeypatch):
    from vifbench.motion import MotionPlanningError, MotionSolver
    ik, q, position, rotation, floors = _nearby_payload(swept_env)
    tiny_turn = q.copy()
    tiny_turn[0] = .02
    assert not ik.clearance(tiny_turn)[0]
    assert ik.clearance(tiny_turn, ("mover_col",))[0]
    diagnostics = {"collision_checks": 0, "collision_failures": 0, "via_configurations": 0}
    diagnostics.update(actual_start_q=q.tolist(), ik_initial_clearance_floors=[
        {"pair": list(pair), "floor_m": floor} for pair, floor in floors.items()])
    # Isolate duplicate collision-policy merging from the public posture
    # objective: this fixture has seven coaxial yaw joints, not a Panda.
    monkeypatch.setattr(MotionSolver, '_project_public_path',
        lambda self, ik, qs, ss, path, policies, locked, contacts, lines, rotations, diagnostics:
            (qs, ss, path, policies, locked, contacts, lines, rotations))
    with pytest.raises(MotionPlanningError):
        MotionSolver(max_replans=0)._trajectory(ik, [q, q.copy(), tiny_turn],
            [(), ("mover_col",)], [False, False], diagnostics, aux=1.)
    assert diagnostics["initial_buffer_escape_failure"] == "path ended before nominal clearance recovered"
    assert diagnostics["duplicate_policy_merges"] == 1

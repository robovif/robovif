"""Motion contracts exercised on CI, never on the development host."""
from __future__ import annotations

import numpy as np
import pytest

from vifbench.motion import IKError, IKSolver, KeyPose, MotionPlanningError, MotionSolver


def test_local_public_posture_bend_converges_without_relaxing_accuracy_or_edge_metadata():
    from types import SimpleNamespace
    import toppra as ta
    class PostureMap:
        def forward(self, q):
            return np.asarray(q[:3]), np.eye(3)
        def solve(self, position, rotation, **kwargs):
            return SimpleNamespace(q=np.r_[position, 0., 0., 0., abs(position[0]-.053)], iterations=1)
    knots=np.array([[x,0.,0.,0.,0.,0.,abs(x-.053)] for x in (0.,.05,.1)])
    parameters=np.array([0.,.5,1.])
    source=ta.SplineInterpolator(parameters,knots,bc_type='clamped')
    solver=MotionSolver(projection_refinements=12)
    solver._possible_replaced_prefix_end=lambda *args:0.
    diagnostics={}
    original_lines=[(np.array([0.,0.,0.]),np.array([.05,0.,0.])),
                    (np.array([.05,0.,0.]),np.array([.1,0.,0.]))]
    original_rotations=[np.eye(3),np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])]
    qs,locations,path,policies,locked,contacts,lines,rotations=solver._project_public_path(
        PostureMap(),knots,parameters,source,[('first',),('second',)],
        [True,False],[False,True],original_lines,original_rotations,diagnostics)
    assert 5<diagnostics['public_projection_refits']<=12
    assert len(qs)<=2000
    assert diagnostics['public_projection_midpoint_error_rad']<=2e-5
    assert .5 in locations
    for i,(left,right) in enumerate(zip(locations[:-1],locations[1:])):
        edge=0 if (left+right)/2<.5 else 1
        assert policies[i]==[('first',),('second',)][edge]
        assert locked[i]==[True,False][edge] and contacts[i]==[False,True][edge]
        np.testing.assert_array_equal(lines[i],original_lines[edge])
        np.testing.assert_array_equal(rotations[i],original_rotations[edge])


@pytest.fixture(scope="module")
def motion_env():
    from vifbench.envs.robot import RobotTabletopEnv
    from vifbench.families.touch_in_order import generate_test_case
    env = RobotTabletopEnv(seed=0)
    env.lazy_policy_frames = True
    env.reset(generate_test_case(3, "a1.b1.c3.d2").test_scene)
    yield env
    env.close()


@pytest.mark.remote_mujoco
def test_mink_only_moves_arm_and_never_modifies_live_scene(motion_env):
    ik = IKSolver(motion_env)
    live_before = np.asarray(motion_env._backend.sim.data.qpos).copy()
    position, rotation = ik.forward(ik.current_q())
    target = position + np.array([.04, .03, .02])
    result = ik.solve(target, rotation)
    position_after, _ = ik.forward(result.q)
    assert np.linalg.norm(position_after - target) < .001
    frozen = np.setdiff1d(np.arange(ik.model.nq), ik.qpos_ids)
    np.testing.assert_allclose(ik.configuration.q[frozen], live_before[frozen], atol=1e-14)
    np.testing.assert_array_equal(motion_env._backend.sim.data.qpos, live_before)
    assert ik.clearance(result.q)[0]


@pytest.mark.remote_mujoco
def test_unreachable_pose_reports_failure_and_preserves_live_state(motion_env):
    ik = IKSolver(motion_env)
    before = np.asarray(motion_env._backend.sim.data.qpos).copy()
    with pytest.raises(IKError):
        ik.solve(np.array([5., 5., 5.]), iterations=4)
    np.testing.assert_array_equal(motion_env._backend.sim.data.qpos, before)


@pytest.mark.remote_mujoco
def test_nonstop_keys_share_spline_and_timing_is_deterministic(motion_env):
    ik = IKSolver(motion_env)
    position, rotation = ik.forward(ik.current_q())
    keys = [KeyPose(position + [.06, .02, .04], rotation),
            KeyPose(position + [.12, .08, .03], rotation, stop=True)]
    solver = MotionSolver()
    first, second = solver.plan(motion_env, keys), solver.plan(motion_env, keys)
    np.testing.assert_array_equal(np.array([s.q for s in first.samples]), np.array([s.q for s in second.samples]))
    assert first.diagnostics["collision_failures"] == 0
    assert first.diagnostics["collision_checks"] > len(first.samples)
    assert len(first.samples) > 3
    positions = np.array([position] + [s.position for s in first.samples])
    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) <= .026
    # Passing through the intermediate key is not a second zero-speed event.
    near = int(np.argmin(np.linalg.norm(positions - keys[0].position, axis=1)))
    assert np.linalg.norm(positions[near + 1] - positions[near - 1]) / .1 > .05


def test_execute_uses_only_public_actions_and_stops_on_contact():
    from types import SimpleNamespace
    from vifbench.motion import MotionPlan, MotionSample
    class Setpoint:
        posture_failures=0
        posture_q=np.zeros(7)
        def oracle_action(self, position, rotation, aux):
            return np.r_[position, np.zeros(3), aux]
    class Env:
        _motion_setpoint = Setpoint()
        def __init__(self):
            self.actions = []
        def step(self, action):
            self.actions.append(action)
        def _eef_pos(self):
            return np.zeros(3)
        def _eef_matrix(self):
            return np.eye(3)
    env = Env()
    solver = MotionSolver()
    solver._ik = lambda env, margin: SimpleNamespace(current_q=lambda: np.zeros(7),
        forward=lambda q:(np.zeros(3),np.eye(3)),runtime_metrics=lambda before: {"tool_step_m": 0., "arm_scene_penetration_m": 0.})
    samples = [MotionSample(np.zeros(7), np.ones(3) * i, np.eye(3), (i + 1) * .05, -1.) for i in range(3)]
    solver.execute(env, MotionPlan(samples), abort_if=lambda: len(env.actions) == 2)
    assert len(env.actions) == 2
    assert all(set(action) == {"osc"} for action in env.actions)
    assert env.actions[-1]["osc"][-1] == -1.
    assert not hasattr(env, "lazy_policy_frames")


def test_execute_restores_lazy_frames_and_preserves_failure_diagnostics():
    from types import SimpleNamespace
    from vifbench.motion import MotionPlan, MotionSample
    class Env:
        lazy_policy_frames = False
        max_ee_step = .05
        _motion_setpoint = SimpleNamespace(oracle_action=lambda *args: np.zeros(7),posture_failures=0,posture_q=np.zeros(7))
        def _eef_pos(self):
            return np.zeros(3)
        def _eef_matrix(self):
            return np.eye(3)
        def step(self, action):
            assert self.lazy_policy_frames
    env, solver = Env(), MotionSolver()
    solver._ik = lambda env, margin: SimpleNamespace(current_q=lambda: np.zeros(7),
        forward=lambda q:(np.zeros(3),np.eye(3)),runtime_metrics=lambda before: {"tool_step_m": .06, "arm_scene_penetration_m": 0.})
    plan = MotionPlan([MotionSample(np.zeros(7), np.zeros(3), np.eye(3), .05, 1.)])
    with pytest.raises(MotionPlanningError) as error:
        solver.execute(env, plan)
    assert not env.lazy_policy_frames
    assert error.value.diagnostics["maximum_tool_step_m"] == .06
    assert env._motion_failed_executions[-1]["executed_steps"] == 1
    assert len(env._motion_failed_executions) == 1


def test_key_pose_rejects_nonfinite_target():
    with pytest.raises(ValueError):
        KeyPose([0., float("nan"), 0.])


def test_failed_plan_keeps_ik_counts_on_exception_and_environment(motion_env,monkeypatch):
    from types import SimpleNamespace
    def fail(*args, **kwargs):
        raise IKError("unreachable test pose")
    env, solver = motion_env, MotionSolver()
    monkeypatch.setattr(solver._ik(env,solver.collision_margin),'solve',fail)
    with pytest.raises(MotionPlanningError) as error:
        solver.plan(env, [KeyPose([1., 0., 0.])])
    assert error.value.diagnostics["ik_failures"] >= 1
    assert env._motion_failed_plans[-1]["ik_calls"] == error.value.diagnostics["ik_failures"]
    assert env._motion_failed_plans[-1]["planning_seconds"] >= 0.


def test_planner_domain_failure_is_bounded_but_programming_errors_are_not_hidden():
    from types import SimpleNamespace
    from vifbench.core.oracle import OracleIncompletableError
    assert isinstance(MotionPlanningError("no collision-free path"), OracleIncompletableError)
    env, solver = SimpleNamespace(), MotionSolver()
    solver._ik = lambda env, margin: SimpleNamespace(current_q=lambda: np.zeros(7),
        forward=lambda q: (np.zeros(3), np.eye(3)), set_payloads=lambda payloads: None)
    with pytest.raises(TypeError, match="KeyPose"):
        solver.plan(env, [object()])
    # Invalid caller input is rejected before environment/IK access; it is
    # not an attempted physical planning failure.
    assert not hasattr(env,"_motion_failed_plans")


def test_collision_check_includes_internal_initial_grid_boundaries():
    from types import SimpleNamespace
    path = lambda s: np.r_[.24 * s, np.zeros(6)]
    ik = SimpleNamespace(clearance=lambda q, exclusions: (abs(q[0] - .12) > 1e-14, -.01, (1, 2)),
                         forward=lambda q: (np.zeros(3), np.eye(3)))
    result = MotionSolver()._check_path(ik, path, np.array([0., 1.]), [()], {"collision_checks": 0})
    assert result == (0, -.01, (1, 2))


def test_cubic_joint_limit_check_includes_interior_extrema():
    import toppra
    knots = np.repeat(np.array([[0.], [.99], [.99], [0.]]), 7, axis=1)
    path = toppra.SplineInterpolator([0., .4, .6, 1.], knots, bc_type="clamped")
    ranges = np.repeat([[-1., 1.]], 7, axis=0)
    assert np.all(np.abs(knots) <= 1.)
    assert MotionSolver._joint_limit_violation(path, ranges) is not None


def test_mink_collision_bound_is_converted_to_displacement():
    import mink
    from types import SimpleNamespace
    from vifbench.motion.ik import _DisplacementCollisionLimit
    limit = SimpleNamespace(compute_qp_inequalities=lambda configuration, dt:
                            mink.Constraint(G=np.array([[-1.]]), h=np.array([.85 * .01 / dt])))
    result = _DisplacementCollisionLimit(limit).compute_qp_inequalities(None, .05)
    np.testing.assert_allclose(result.h, [.85 * .01])
    np.testing.assert_allclose(result.G, [[-1.]])


def test_stationary_auxiliary_command_still_executes_one_tick():
    from types import SimpleNamespace
    ik = SimpleNamespace(forward=lambda q: (np.zeros(3), np.eye(3)),
                         solve=lambda position,rotation,seed,**kwargs:SimpleNamespace(q=np.asarray(seed).copy(),iterations=0),
                         clearance=lambda *args, **kwargs: (True, float("inf"), None))
    result = MotionSolver()._trajectory(ik, [np.zeros(7), np.zeros(7)], [()], [False], {}, aux=-1.)
    assert len(result) == 1
    assert result[0].aux == -1.
    assert result[0].time == .05


def test_solver_rejects_non_twenty_hertz_execution():
    with pytest.raises(ValueError, match="20 Hz"):
        MotionSolver(control_frequency=10.)


@pytest.mark.remote_mujoco
def test_visual_only_excluded_geometry_cannot_create_phantom_penetration(motion_env, monkeypatch):
    import mujoco
    ik = IKSolver(motion_env)
    visual = next(g for g in range(ik.model.ngeom)
                  if not (ik.model.geom_contype[g] or ik.model.geom_conaffinity[g]))
    pairs = []
    def distance(model, data, a, b, maximum, result):
        pairs.append((a, b))
        return -.015 if visual in (a, b) else .02
    monkeypatch.setattr(mujoco, "mj_geomDistance", distance)
    assert ik.clearance(ik.current_q(), [visual])[0]
    assert all(visual not in pair for pair in pairs)


@pytest.mark.remote_mujoco
def test_intended_contact_only_allows_selected_movable_fingertip_pairs(motion_env, monkeypatch):
    import mujoco
    ik = IKSolver(motion_env)
    target = next(g for g in motion_env._backend.vif_part_geom_ids
                  if g in ik.scene_geoms and ik._intended_contact_pairs([g], True))
    table = ik.model.geom("table_collision").id
    tip = next(iter(motion_env._backend.vif_fingertip_geom_ids))
    link = next(g for g in ik.arm_geoms if g not in motion_env._backend.vif_fingertip_geom_ids)
    bad_pair = {tip, target}
    def distance(model, data, a, b, maximum, result):
        return -.01 if {a, b} == bad_pair else .02
    # This test injects abstract distances independent of the physical poses.
    # Keep the broad phase exhaustive and inject at the certified-query boundary.
    import vifbench.motion.contact_depth as depth
    monkeypatch.setattr(ik,"_current_sphere_radii",lambda:np.full(ik.model.ngeom,np.inf))
    monkeypatch.setattr(depth,"certified_geom_distance",lambda model,data,a,b,maximum:distance(model,data,a,b,maximum,None))
    q = ik.current_q()
    assert not ik.clearance(q, [target], contact=False)[0]
    assert ik.clearance(q, [target], contact=True)[0]
    bad_pair = {link, target}
    assert not ik.clearance(q, [target], contact=True)[0]
    bad_pair = {tip, table}
    assert not ik.clearance(q, [target, table], contact=True)[0]


@pytest.mark.remote_mujoco
def test_final_approach_has_precise_endpoint_and_stays_on_ik_line(motion_env):
    ik = IKSolver(motion_env)
    p, r = ik.forward(ik.current_q())
    target = p + [.02, .01, -.015]
    plan = MotionSolver().plan(motion_env, [KeyPose(target, r, stop=True, approach="line")])
    assert np.linalg.norm(plan.samples[-1].position - target) <= .00015
    assert plan.diagnostics["approach_spline_deviation_m"] <= .001


def test_nonuniform_contact_knots_do_not_create_a_stationary_timing_tail():
    import json
    from pathlib import Path
    import toppra
    import toppra.algorithm as algorithm
    import toppra.constraint as constraint
    from vifbench.motion import PANDA_ACCELERATION, PANDA_VELOCITY
    captured = json.loads((Path(__file__).parent / "data" / "motion_slow_contact_knots.json").read_text())
    ss, qs = np.array(captured["s"]), np.array(captured["q"])
    path = toppra.SplineInterpolator(ss, qs, bc_type="clamped")
    trajectory = algorithm.TOPPRA([
        constraint.JointVelocityConstraint(PANDA_VELOCITY * .65),
        constraint.JointAccelerationConstraint(PANDA_ACCELERATION * .45)], path,
        gridpoints=MotionSolver._timing_grid(ss), parametrizer="ParametrizeConstAccel").compute_trajectory(0., 0.)
    assert trajectory is not None
    # A global-only grid took 14.16 seconds for these exact valid knots,
    # including a spurious 12.81-second final parameter interval.
    assert trajectory.duration < 2.
    assert trajectory._ts[-1] - trajectory._ts[-2] < .15
    np.testing.assert_allclose(trajectory([0., trajectory.duration], 1), 0., atol=1e-8)


def test_redundant_timing_samples_preserve_knots_and_time_captured_refusal():
    import json
    from pathlib import Path
    from scipy.interpolate import PPoly
    import toppra
    import toppra.algorithm as algorithm
    import toppra.constraint as constraint
    from vifbench.motion import PANDA_ACCELERATION, PANDA_VELOCITY
    captured = json.loads((Path(__file__).parents[1] / "tests/data/coloring-13012-timing-path.json").read_text())
    ss = np.array(captured["path_breaks"])
    poly = PPoly(np.array(captured["path_coefficients"]), ss)
    path = toppra.SplineInterpolator([0., 1.], np.array([poly(0.), poly(1.)]), bc_type="clamped")
    path.cspl, path.cspld, path.cspldd = poly, poly.derivative(), poly.derivative(2)
    class Rate(constraint.LinearConstraint):
        def __init__(self):
            super().__init__()
            self.dof = 7
        def compute_constraint_params(self, candidate, grid):
            return None, None, None, None, None, None, np.column_stack((np.zeros(len(grid)), np.ones(len(grid))))
    grid = MotionSolver._timing_grid(ss)
    assert all(np.any(grid == knot) for knot in ss)
    assert np.min(np.diff(grid)) > 1e-7
    trajectory = algorithm.TOPPRA([
        constraint.JointVelocityConstraint(PANDA_VELOCITY * captured["velocity_scale"]),
        constraint.JointAccelerationConstraint(PANDA_ACCELERATION * captured["acceleration_scale"]), Rate()],
        path, gridpoints=grid, parametrizer="ParametrizeConstAccel").compute_trajectory(0., 0.)
    assert trajectory is not None and np.isfinite(trajectory.duration)
    dense = np.linspace(0., trajectory.duration, 10001)
    assert np.max(abs(trajectory(dense, 1)) / (PANDA_VELOCITY * captured["velocity_scale"])) <= 1.001
    assert np.max(abs(trajectory(dense, 2)) / (PANDA_ACCELERATION * captured["acceleration_scale"])) <= 1.001


def test_close_true_knots_keep_interior_timing_coverage():
    ss = np.array([0., .5, .50000005, 1.])
    grid = MotionSolver._timing_grid(ss)
    assert all(np.any(grid == knot) for knot in ss)
    # A small absolute coalescing radius must not erase a whole true span.
    for left, right in zip(ss[:-1], ss[1:]):
        local = grid[(grid >= left) & (grid <= right)]
        assert len(local) >= 15
        assert np.max(np.diff(local)) <= (right-left)/10.


@pytest.mark.parametrize("depth,accepted", [(.001, True), (.001000002, False)])
def test_runtime_contact_cap_has_only_floating_point_tolerance(depth, accepted):
    from types import SimpleNamespace
    from vifbench.motion import MotionPlan, MotionSample
    class Env:
        _motion_setpoint = SimpleNamespace(oracle_action=lambda *args: np.zeros(7),posture_failures=0,posture_q=np.zeros(7))
        def _eef_pos(self):
            return np.zeros(3)
        def _eef_matrix(self):
            return np.eye(3)
        def step(self, action):
            pass
    env, solver = Env(), MotionSolver()
    solver._ik = lambda env, margin: SimpleNamespace(current_q=lambda: np.zeros(7),
        forward=lambda q:(np.zeros(3),np.eye(3)),runtime_metrics=lambda before: {"tool_step_m": 0., "arm_scene_penetration_m": depth})
    plan = MotionPlan([MotionSample(np.zeros(7), np.zeros(3), np.eye(3), .05, 1.)])
    if accepted:
        solver.execute(env, plan)
    else:
        with pytest.raises(MotionPlanningError, match="penetration"):
            solver.execute(env, plan)
    assert plan.diagnostics["maximum_arm_scene_penetration_m"] == depth


def test_event_hold_tick_uses_the_same_runtime_contact_cap_without_state_changes():
    from types import SimpleNamespace
    env = SimpleNamespace(max_ee_step=.05, physics_qpos=np.array([.1, .2, .3]))
    before = env.physics_qpos.copy()
    solver = MotionSolver()
    solver._ik = lambda env, margin: SimpleNamespace(
        runtime_metrics=lambda position: {"tool_step_m": .0001,
                                         "arm_scene_penetration_m": .0012})
    diagnostics = {"phase": "timed_hold"}
    with pytest.raises(MotionPlanningError, match="penetration") as error:
        solver.validate_tick(env, np.zeros(3), diagnostics)
    np.testing.assert_array_equal(env.physics_qpos, before)
    assert diagnostics["executed_steps"] == 1
    assert error.value.diagnostics["maximum_arm_scene_penetration_m"] == .0012
    assert len(env._motion_failed_executions) == 1


def test_approach_velocity_constraint_caps_tool_motion_without_a_key_stop():
    from types import SimpleNamespace
    ik = SimpleNamespace(ranges=np.repeat([[-3., 3.]], 7, axis=0),
        collision_pair_caps=lambda *args,**kwargs:{},
        solve=lambda position,rotation,seed,**kwargs:SimpleNamespace(q=np.r_[position,np.zeros(4)],iterations=0),
        forward=lambda q: (np.asarray(q[:3]).copy(), np.eye(3)),
        tool_velocity=lambda q, dq: np.asarray(dq[:3]),
        clearance=lambda *args, **kwargs: (True, .1, None))
    qs = [np.r_[x, np.zeros(6)] for x in [0., .02, .04]]
    diagnostics = {"collision_checks": 0}
    result = MotionSolver()._trajectory(ik, qs, [(), ()], [True, True], diagnostics,
        aux=1., global_lines=[(np.zeros(3), np.array([.04, 0., 0.]))] * 2)
    assert diagnostics["planned_approach_speed_max_m_s"] <= .15 + 1e-10
    positions = np.array([np.zeros(3)] + [s.position for s in result])
    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1) / .05) <= .15 + 1e-8
    near = int(np.argmin(np.linalg.norm(positions - [.02, 0., 0.], axis=1)))
    assert np.linalg.norm(positions[near + 1] - positions[near - 1]) > .005


def test_local_transit_timing_preserves_transit_and_contact_speed_bounds():
    from types import SimpleNamespace
    ik = SimpleNamespace(ranges=np.repeat([[-3., 3.]], 7, axis=0),
        collision_pair_caps=lambda *args, **kwargs: {},
        solve=lambda position, rotation, seed, **kwargs: SimpleNamespace(q=np.r_[position, np.zeros(4)], iterations=0),
        forward=lambda q: (np.asarray(q[:3]).copy(), np.eye(3)),
        tool_velocity=lambda q, dq: np.asarray(dq[:3]),
        clearance=lambda *args, **kwargs: (True, .1, None))
    qs = [np.r_[x, np.zeros(6)] for x in [0., .05, .35, .39]]
    outputs = []
    for ceiling in (None, .44):
        diagnostics = {"collision_checks": 0}
        samples = MotionSolver(time_stretch=1., transit_speed=.44, transit_speed_ceiling=ceiling)._trajectory(
            ik, qs, [(), (), ()], [False, False, True], diagnostics, aux=1.,
            global_lines=[None, None, (np.array([.35, 0., 0.]), np.array([.39, 0., 0.]))])
        positions = np.array([np.zeros(3)] + [sample.position for sample in samples])
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1)/.05
        assert diagnostics["planned_approach_speed_max_m_s"] <= .15 + 1e-10
        if ceiling is not None:
            assert speeds.max() <= ceiling + 1e-8
        outputs.append(len(samples))
    assert outputs[1] < outputs[0]


def test_bounded_fallback_is_c2_and_does_not_overshoot_valid_joint_knots():
    knots = np.repeat(np.array([[0.], [.99], [.99], [0.]]), 7, axis=1)
    ss = np.array([0., .4, .6, 1.])
    path = MotionSolver._bounded_joint_path(ss, knots)
    ranges = np.repeat([[-1., 1.]], 7, axis=0)
    assert MotionSolver._joint_limit_violation(path, ranges) is None
    np.testing.assert_allclose(path(ss), knots, atol=1e-10)
    for s in ss[1:-1]:
        np.testing.assert_allclose(path(s - 1e-8, 2), path(s + 1e-8, 2), atol=1e-4)


def test_collision_sampling_refines_curved_excursions_with_close_endpoints():
    from types import SimpleNamespace
    checked = []
    def clearance(q, exclusions):
        checked.append(np.asarray(q).copy())
        return True, .1, None
    path = lambda s: np.r_[.04 * np.sin(16. * np.pi * s), 1e-4 * s, np.zeros(5)]
    ik = SimpleNamespace(clearance=clearance, forward=lambda q: (q[:3], np.eye(3)))
    assert MotionSolver()._check_path(ik, path, np.array([0., 1.]), [()], {"collision_checks": 0}) is None
    checked = np.array(sorted(checked, key=lambda q: q[1]))
    assert np.max(np.linalg.norm(np.diff(checked[:, :3], axis=0), axis=1)) <= .004 + 1e-10


def test_configuration_clearance_via_opens_the_gap_in_tool_null_space():
    from types import SimpleNamespace
    ik = SimpleNamespace(ranges=np.repeat([[-1., 1.]], 7, axis=0),
        geom_distance=lambda q, pair: .0002 + .1 * q[6],
        tool_jacobian=lambda q: np.column_stack((np.eye(6), np.zeros(6))),
        clearance=lambda q, *args, **kwargs: (.005 - 1e-10 <= q[6] <= .01, .001, None))
    diagnostics = {}
    via = MotionSolver._configuration_clearance_via(ik, np.zeros(7), (1, 2), (), False, diagnostics)
    assert via is not None
    np.testing.assert_allclose(via[:6], 0., atol=1e-12)
    assert .003 <= np.linalg.norm(via) <= .03
    assert ik.geom_distance(via, (1, 2)) >= .0007 - 1e-9
    assert diagnostics["last_configuration_clearance_mode"] == "tool_null_space"


def test_configuration_clearance_via_cannot_ignore_another_obstacle():
    from types import SimpleNamespace
    ik = SimpleNamespace(ranges=np.repeat([[-1., 1.]], 7, axis=0),
        geom_distance=lambda q, pair: .0002 + .1 * q[6],
        tool_jacobian=lambda q: np.column_stack((np.eye(6), np.zeros(6))),
        clearance=lambda *args, **kwargs: (False, -.002, (3, 4)))
    assert MotionSolver._configuration_clearance_via(ik, np.zeros(7), (1, 2), (), False, {}) is None


@pytest.mark.parametrize("error_mode", ["position", "rotation"])
def test_locked_line_repair_checks_finite_pose_error_not_only_linear_null_space(error_mode):
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    def forward(q):
        position = np.array([2. * q[6] ** 2, 0., 0.]) if error_mode == "position" else np.zeros(3)
        angle = 10. * q[6] ** 2 if error_mode == "rotation" else 0.
        return position, Rotation.from_rotvec([0., 0., angle]).as_matrix()
    ik = SimpleNamespace(ranges=np.repeat([[-1., 1.]], 7, axis=0),
        geom_distance=lambda q, pair: .0002 + .04 * q[6],
        tool_jacobian=lambda q: np.column_stack((np.eye(6), np.zeros(6))),
        forward=forward, clearance=lambda *args, **kwargs: (True, .001, None))
    assert MotionSolver._configuration_clearance_via(ik, np.zeros(7), (1, 2), (), False, {}, locked=True) is None


def test_approach_rotation_is_checked_between_accurate_ik_knots():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    def forward(q):
        return np.array([q[0], 0., 0.]), Rotation.from_rotvec([0., 0., .02 * np.sin(np.pi * q[0] / .02)]).as_matrix()
    ik = SimpleNamespace(ranges=np.repeat([[-1., 1.]], 7, axis=0), forward=forward,
        solve=lambda position,rotation,seed,**kwargs:SimpleNamespace(q=np.r_[position,np.zeros(4)],iterations=0),
        collision_pair_caps=lambda *args,**kwargs:{},clearance=lambda *args,**kwargs:(True,.1,None))
    knots = [np.r_[x, np.zeros(6)] for x in (0., .02, .04)]
    diagnostics = {"collision_checks":0}
    with pytest.raises(MotionPlanningError, match="orientation"):
        MotionSolver()._trajectory(ik, knots, [(), ()], [True, True], diagnostics,
            aux=1., global_lines=[(np.zeros(3), np.array([.04, 0., 0.]))] * 2,
            global_rotations=[np.eye(3), np.eye(3)])
    assert diagnostics["approach_spline_orientation_deviation_rad"] > .01


def _native_ik_chain(spacing, scene_z):
    import mujoco
    from types import SimpleNamespace
    bodies = ''.join(f'<body pos="0 0 {spacing}"><joint name="j{i}" range="-3 3"/>'
        f'<geom name="link{i}" type="sphere" size=".01"/>' for i in range(7))
    model = mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody>' +
        f'<geom name="scene" type="sphere" size=".01" pos="0 0 {scene_z}"/>' + bodies +
        '<site name="tool"/>' + '</body>' * 7 + '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    ids = np.arange(7)
    env = SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model, data=data)),
        _arm_kinematics=lambda: (model, mujoco.MjData(model), ids, ids, model.jnt_range.copy(), model.site("tool").id))
    return IKSolver(env)


def test_self_only_ik_allows_scene_contact_but_full_ik_still_rejects_it():
    ik = _native_ik_chain(.05, .35)
    q = np.zeros(7)
    position, rotation = ik.forward(q)
    assert ik.self_clearance(q)[0]
    assert not ik.clearance(q)[0]
    assert not ik.initial_buffer_gaps(q, ())
    result = ik.solve(position, rotation, seed=q, collision=False, self_collision=True)
    np.testing.assert_allclose(result.q, q, atol=1e-12)
    with pytest.raises(IKError):
        ik.solve(position, rotation, seed=q, collision=True, iterations=2)


def test_self_only_ik_never_returns_a_self_penetrating_pose():
    ik = _native_ik_chain(.005, 10.)
    q = np.zeros(7)
    position, rotation = ik.forward(q)
    assert not ik.self_clearance(q)[0]
    # Unconstrained endpoint proposals remain available, but cannot be used
    # as public posture targets without passing the explicit self mode.
    ik.solve(position, rotation, seed=q, collision=False)
    with pytest.raises(IKError):
        ik.solve(position, rotation, seed=q, collision=False, self_collision=True, iterations=2)


@pytest.mark.remote_mujoco
def test_public_and_full_ik_share_the_same_filtered_self_geometry(motion_env):
    ik = IKSolver(motion_env)
    owned = set(ik.self_geoms)
    full_self_pairs = {pair for pair in ik.collision_pairs()[0] if all(g in owned for g in pair)}
    assert full_self_pairs == set(ik._filtered_self_limit().geom_id_pairs)
    assert ik.self_clearance(ik.current_q())[0]
    for a, b in full_self_pairs:
        assert not ("finger" in ik.model.geom(a).name and "finger" in ik.model.geom(b).name)


def test_self_only_ik_includes_fixed_robot_link_zero_geometry():
    import mujoco
    from types import SimpleNamespace
    offsets = [.05, -.05, 0., .1, .1, .1, .1]
    bodies = ''.join(f'<body name="robot0_link{i+1}" pos="0 0 {offset}">'
        f'<joint name="robot0_joint{i+1}" range="-3 3"/>'
        f'<geom name="robot0_link{i+1}_collision" type="sphere" size=".01"/>'
        for i, offset in enumerate(offsets))
    model = mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="robot0_base"><geom name="robot0_link0_collision" type="sphere" size=".02"/>' +
        bodies + '<site name="tool"/>' + '</body>' * 8 + '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    ids = np.arange(7)
    env = SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model, data=data)),
        _arm_kinematics=lambda: (model, mujoco.MjData(model), ids, ids, model.jnt_range.copy(), model.site("tool").id))
    ik = IKSolver(env)
    base = model.geom("robot0_link0_collision").id
    assert base not in ik.arm_geoms and base in ik.self_geoms
    assert any(base in pair for pair in ik._filtered_self_limit().geom_id_pairs)
    q = np.zeros(7)
    p, r = ik.forward(q)
    assert not ik.self_clearance(q)[0]
    with pytest.raises(IKError):
        ik.solve(p, r, seed=q, collision=False, self_collision=True, iterations=2)


def _buffer_escape_kinematics(distance):
    from types import SimpleNamespace
    def clearance(q, exclusions, **kwargs):
        cap = kwargs.get("minimum_distances", {}).get((1, 2), .01)
        gap = distance(q)
        return gap >= cap - 1e-9, gap, (1, 2)
    return SimpleNamespace(clearance=clearance, forward=lambda q: (q[:3] * .1, np.eye(3)),
        geom_distance=lambda q, pair: distance(q), collision_pair_caps=lambda *args, **kwargs: {(1, 2): .01})


def test_initial_positive_buffer_can_only_escape_monotonically_then_recovers_nominal_margin():
    ik = _buffer_escape_kinematics(lambda q: .008 + .02 * q[0])
    path = lambda s: np.r_[.15 * s, np.zeros(6)]
    diagnostics = {"collision_checks": 0}
    result = MotionSolver()._check_path(ik, path, np.array([0., 1.]), [()], diagnostics,
        initial_gaps={(1, 2): (.008, .01)})
    assert result is None
    assert diagnostics["initial_buffer_escape_verified"]


def test_recovered_initial_buffer_cannot_be_used_as_a_global_relaxed_margin():
    ik = _buffer_escape_kinematics(lambda q: .008 + .02 * q[0])
    path = lambda s: np.r_[.15 * s + .08 * np.sin(2. * np.pi * s), np.zeros(6)]
    diagnostics = {"collision_checks": 0}
    assert MotionSolver()._check_path(ik, path, np.array([0., 1.]), [()], diagnostics,
        initial_gaps={(1, 2): (.008, .01)}) is not None


def test_initial_positive_buffer_must_recover_within_bounded_motion():
    ik = _buffer_escape_kinematics(lambda q: .008 + .002 * q[0])
    path = lambda s: np.r_[.3 * s, np.zeros(6)]
    diagnostics = {"collision_checks": 0}
    assert MotionSolver()._check_path(ik, path, np.array([0., 1.]), [()], diagnostics,
        initial_gaps={(1, 2): (.008, .01)}) is not None
    assert "promptly" in diagnostics["initial_buffer_escape_failure"]


def test_initial_buffer_first_recovery_sample_cannot_exceed_escape_bound():
    # The first sample at nominal clearance is already beyond the 0.2rad
    # escape budget; checking recovery before the budget would accept it.
    ik = _buffer_escape_kinematics(lambda q: .008 + .01 * q[0])
    path = lambda s: np.r_[.3 * s, np.zeros(6)]
    diagnostics = {"collision_checks": 0}
    assert MotionSolver()._check_path(ik, path, np.array([0., 1.]), [()], diagnostics,
        initial_gaps={(1, 2): (.008, .01)}) is not None
    assert "promptly" in diagnostics["initial_buffer_escape_failure"]


def test_fixed_mount_uses_actual_robosuite_base_metadata_without_robot_prefix():
    import mujoco
    from types import SimpleNamespace
    bodies = ''.join(f'<body name="robot0_link{i+1}" pos="0 0 {z}">'
        f'<joint name="robot0_joint{i+1}" range="-3 3"/>'
        f'<geom name="robot0_link{i+1}_collision" type="sphere" size=".01"/>'
        for i, z in enumerate([.05, -.05, 0., .1, .1, .1, .1]))
    model = mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="fixed_mount0"><geom name="fixed_mount0_collision" type="sphere" size=".02"/></body>'
        '<body name="robot0_base">' + bodies + '<site name="tool"/>' +
        '</body>' * 8 + '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    ids = np.arange(7)
    robot_model = SimpleNamespace(contact_geoms=[],
        base=SimpleNamespace(contact_geoms=["fixed_mount0_collision"]))
    env = SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model, data=data),
        robots=[SimpleNamespace(robot_model=robot_model)]),
        _arm_kinematics=lambda: (model, mujoco.MjData(model), ids, ids, model.jnt_range.copy(), model.site("tool").id))
    ik = IKSolver(env)
    mount = model.geom("fixed_mount0_collision").id
    assert mount in ik.self_geoms and mount not in ik.arm_geoms
    assert any(mount in pair for pair in ik._filtered_self_limit().geom_id_pairs)
    assert not ik.self_clearance(np.zeros(7))[0]


def test_signed_distance_cutoff_supports_scene_margins_above_25mm():
    import mujoco
    from types import SimpleNamespace
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>'
        '<geom name="a" type="sphere" size=".01"/>'
        '<geom name="b" type="sphere" size=".01" pos=".052 0 0"/>'
        '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ik = IKSolver.__new__(IKSolver)
    ik.model, ik.data, ik.margin = model, data, .03
    ik.forward = lambda q: (np.zeros(3), np.eye(3))
    # A 32mm gap must clear a requested 30mm scene margin. A 25mm
    # distance-query cutoff would incorrectly report the gap as 25mm.
    assert ik.geom_distance(np.zeros(7), (0, 1)) >= .03


@pytest.mark.remote_mujoco
def test_generated_first_press_preserves_intermediate_self_clearance(monkeypatch):
    from vifbench.envs.robot import RobotTabletopEnv, TABLE_TOP_Z
    from vifbench.envs.touch_toys import toy_tops
    from vifbench.families.touch_in_order import generate_test_case
    from vifbench.families.touch_in_order.oracle import TouchInOrderOracle
    monkeypatch.setenv("VIF_TOUCH_SPLIT", "train")
    case = generate_test_case(10009, "a1.b1.c1.d2")
    env = RobotTabletopEnv(seed=int(case.test_scene.seed), supersample=1, motion_solver=True)
    env.lazy_policy_frames = True
    try:
        env.reset(case.test_scene)
        part = str(case.tasks[2].mission["order"][0])
        xy = next(p["pose"]["xy"] for p in env.state()["parts"] if str(p["id"]) == part)
        model = env._backend.sim.model
        excluded = tuple(g for g, pid in env._backend.vif_part_geom_ids.items()
                         if pid == part and (model.geom_contype[g] or model.geom_conaffinity[g]))
        rotation = env._tool_target_matrix
        press = TouchInOrderOracle._contact_pose(env, xy,
            TABLE_TOP_Z + toy_tops(env.scene)[part], rotation, excluded)
        press[2] -= .7 * env._toy_slides[part][1]
        solver = MotionSolver()
        plan = solver.plan(env, [KeyPose([*press[:2], env.hover_z], rotation),
            KeyPose(press, rotation, stop=True, approach="line", exclude_geoms=excluded, contact=True)])
        assert plan.samples
        ik = solver._ik(env, solver.collision_margin)
        assert all(ik.self_clearance(sample.q)[0] for sample in plan.samples)
    finally:
        env.close()


@pytest.mark.parametrize('limit', [0., -1., float('nan'), float('inf'), 1e200, 1e-300])
def test_parameter_speed_limit_rejects_invalid_values(limit):
    with pytest.raises(ValueError, match='parameter speed limit'):
        MotionSolver(parameter_speed_limit=limit)


def test_optional_parameter_speed_bound_only_tightens_tool_constraint():
    from types import SimpleNamespace
    ik=SimpleNamespace(tool_velocity=lambda q,dq: np.array([1.,0.,0.]),
                       forward=lambda q: (np.zeros(3), np.eye(3)))
    path=lambda s,*args: np.zeros(7)
    grid=np.array([0.,.5,1.])
    ss=np.array([0.,1.])
    default=MotionSolver()._approach_velocity_constraint(ik,path,ss,[False])
    np.testing.assert_array_equal(default.compute_constraint_params(path,grid)[-1][:,1],np.full(3,100.))
    bounded=MotionSolver(parameter_speed_limit=2.)._approach_velocity_constraint(ik,path,ss,[False])
    np.testing.assert_array_equal(bounded.compute_constraint_params(path,grid)[-1][:,1],np.full(3,4.))
    approach=MotionSolver(parameter_speed_limit=2.,approach_speed=.08)._approach_velocity_constraint(ik,path,ss,[True])
    np.testing.assert_allclose(approach.compute_constraint_params(path,grid)[-1][:,1],np.full(3,.08**2))


def test_parameter_bound_wins_for_a_short_active_approach_and_times_it():
    from types import SimpleNamespace
    import toppra
    import toppra.algorithm as algorithm
    import toppra.constraint as constraint
    from vifbench.motion.ik import PANDA_VELOCITY, PANDA_ACCELERATION
    ss=np.linspace(0.,1.,5)
    points=np.zeros((5,7));points[:,0]=ss*.0015
    path=toppra.SplineInterpolator(ss,points,bc_type="clamped")
    ik=SimpleNamespace(tool_velocity=lambda q,dq: np.asarray(dq[:3]),
                       forward=lambda q: (np.zeros(3), np.eye(3)))
    solver=MotionSolver(parameter_speed_limit=2.,approach_speed=.08)
    bound=solver._approach_velocity_constraint(ik,path,ss,[True]*4)
    grid=np.linspace(0.,1.,101)
    assert np.all(bound.compute_constraint_params(path,grid)[-1][:,1]<=4.)
    trajectory=algorithm.TOPPRA([constraint.JointVelocityConstraint(PANDA_VELOCITY*.65),
        constraint.JointAccelerationConstraint(PANDA_ACCELERATION*.45),bound],path,
        gridpoints=grid,parametrizer="ParametrizeConstAccel").compute_trajectory(0.,0.)
    assert trajectory is not None and trajectory.duration>=.5
    times=np.linspace(0.,trajectory.duration,500)
    assert np.max(np.abs(trajectory(times,1))/(PANDA_VELOCITY*.65))<=1.00001
    assert np.max(np.abs(trajectory(times,2))/(PANDA_ACCELERATION*.45))<=1.00001


def test_timing_grid_coalesces_recorded_near_duplicates_but_keeps_exact_knots():
    import json
    from pathlib import Path
    fixture=json.loads((Path(__file__).parent/'data/block_short_timing_knots.json').read_text())
    knots=np.asarray(fixture['knots'])
    assert fixture['original_minimum_spacing']<1e-5
    from vifbench.families.block_build.construction_oracle import ConstructionMotionSolver
    from vifbench.families.train_cargo.oracle import CargoMotionSolver
    # This recorded build regression now covers the two opt-in adapters.
    # Main's generic timing policy and its close-knot test stay unchanged.
    for solver in (ConstructionMotionSolver, CargoMotionSolver):
        grid=solver._timing_grid(knots)
        assert np.min(np.diff(grid))>=1e-5
        assert all(np.any(grid==knot) for knot in knots)


def test_family_build_timing_preserves_close_knots_and_rejects_ill_conditioning():
    from vifbench.families.block_build.construction_oracle import ConstructionMotionSolver
    from vifbench.families.train_cargo.oracle import CargoMotionSolver
    knots=np.array([0.,.5,.5000001,1.])
    for solver in (ConstructionMotionSolver, CargoMotionSolver):
        grid=solver._timing_grid(knots)
        assert all(np.any(grid==knot) for knot in knots)
        assert np.all(np.diff(grid)>0.)
        with pytest.raises(MotionPlanningError, match='numerically ill-conditioned'):
            solver._timing_grid(np.array([0.,.5,.5+1e-11,1.]))


def test_timing_grid_never_merges_distinct_required_spline_knots():
    knots=np.array([0.,.5,.5000001,1.])
    grid=MotionSolver._timing_grid(knots)
    assert all(np.any(grid==knot) for knot in knots)
    assert np.all(np.diff(grid)>0.)


@pytest.mark.remote_mujoco
def test_collision_policy_cache_copies_maps_and_invalidates_with_payloads():
    from vifbench.families.block_build.environment import BlockBuildEnv
    from vifbench.families.block_build.generator import scene
    from vifbench.motion.payload import HeldPayload
    env=BlockBuildEnv(enforce_budget=False)
    try:
        env.reset(scene(10000,'bridge'));ik=IKSolver(env)
        original=ik.collision_pair_caps();key=next(iter(original));value=original[key]
        original[key]=123.
        assert ik.collision_pair_caps()[key]==value
        body=env.objects['cube0'];geom=next(g for g in ik.scene_geoms if env.model.geom_bodyid[g]==body)
        before=ik.collision_pair_caps();selected=ik.collision_pair_caps([geom])
        assert selected!=before
        # A planning-only snapshot exercises policy invalidation; this test
        # does not execute or count an ungrasped body as physical cargo.
        joint=int(env.model.body_jntadr[body])
        payload=HeldPayload('cube0',body,(geom,),int(env.model.jnt_qposadr[joint]),
                            np.zeros(3),np.eye(3),id(env.model))
        ik.set_payloads([payload]);after=ik.collision_pair_caps()
        assert after!=before
        after.clear()
        assert ik.collision_pair_caps()
        ik.set_payloads([])
        assert ik.collision_pair_caps()==before
    finally:env.close()

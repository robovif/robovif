from __future__ import annotations

import copy

import pytest

from vifbench.core.axes import Cell, d7_relational_structure
from vifbench.core.gates import run_test_case_gate
from vifbench.core.test_case import TestCase
from vifbench.core.scene import canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.families.box_modules import (
    AXIS_EXCLUSIONS,
    BOX_COUNT,
    COLS,
    DEFAULT_PROFILE,
    MAX_LAYERS,
    PROFILES,
    BoxModulesEvaluator,
    BoxModulesOracle,
    family_gate,
    generate_test_case,
    valid_heights,
    verify_scripts_encode_mission,
)
from vifbench.families.box_modules.common import render_transform


def _rollout(test_case: TestCase, task_index: int):
    env = SpecTabletopEnv(mode="suction")
    env.reset(test_case.test_scene)
    trajectory = BoxModulesOracle().run(env, test_case.tasks[task_index])
    return trajectory, env.state()


def _heights_of(task) -> tuple[int, ...]:
    heights = [0] * COLS
    for name in task.mission["occupied_cells"]:
        body = name[len("cell_c"):]
        col_text, layer_text = body.split("l")
        heights[int(col_text)] = max(heights[int(col_text)], int(layer_text) + 1)
    return tuple(heights)


def test_axis_support_and_v1_exclusions_are_explicit():
    assert Cell.parse("a1.b1.c2.d7").d == d7_relational_structure
    # a3 / a2h are registered on c2 since WP5 (cell_exclusion keeps them off c1/c3/c4c)
    assert set(AXIS_EXCLUSIONS) == {"a2", "b2", "c4a", "c4b"}
    for c in ("c1", "c2", "c3", "c4c"):
        test_case = generate_test_case(5, f"a1.b1.{c}.d7")
        assert test_case.k == 3
        test_case.validate()
    for cell in (
        "a2.b1.c2.d7",
        "a3.b1.c1.d7",
        "a1.b2.c2.d7",
        "a1.b1.c4a.d7",
        "a1.b1.c4b.d7",
    ):
        with pytest.raises(ValueError):
            generate_test_case(5, cell)
    with pytest.raises(ValueError):
        generate_test_case(5, "a1.b1.c2.d1")


def test_family_gate_admits_three_distinct_shapes():
    test_case = generate_test_case(17, "a1.b1.c2.d7")
    gate = family_gate(test_case)
    assert gate["pass"] is True
    assert gate["k"] == 3
    assert gate["distinct_shapes"] == 3


def test_delta_is_measured_from_the_reference_trajectories():
    test_case = generate_test_case(17, "a1.b1.c2.d7")
    calibration = test_case.tasks[0].mission["score_calibration"]
    assert calibration["status"] == "oracle_measured"
    assert calibration["execution_backend"] == "SpecTabletopEnv"
    assert calibration["repeatability_byte_identical"] is True
    assert calibration["epsilon_score"] == 0.0
    assert calibration["delta_test_case"] > 0.0
    matrix = calibration["score_matrix"]
    assert [matrix[index][index] for index in range(3)] == [1.0, 1.0, 1.0]
    assert all(
        canonical_json(task.mission["score_calibration"]) == canonical_json(calibration)
        for task in test_case.tasks
    )


def test_gate_rejects_an_uncalibrated_or_tampered_test_case():
    test_case = generate_test_case(17, "a1.b1.c2.d7")
    stripped = TestCase.from_dict(test_case.to_dict())
    for task in stripped.tasks:
        task.mission.pop("score_calibration")
    assert family_gate(stripped)["pass"] is False
    tampered = TestCase.from_dict(test_case.to_dict())
    for task in tampered.tasks:
        task.mission["score_calibration"]["score_matrix"][0][1] = 1.0
    assert family_gate(tampered)["pass"] is False


def test_oracle_gate_and_scalar_cross_scores():
    test_case = generate_test_case(23, "a1.b1.c2.d7")
    result = run_test_case_gate(
        test_case,
        lambda: SpecTabletopEnv(mode="suction"),
        BoxModulesOracle(),
        BoxModulesEvaluator(),
    )
    assert result["strict_pass"] is True
    matrix = result["matrix"]
    for row in range(3):
        assert matrix[row][row].score == 1.0
        assert matrix[row][row].success is True
        assert matrix[row][row].factor_metrics["occupied_target"] == float(BOX_COUNT)
    for row in range(3):
        for column in range(3):
            if row == column:
                continue
            assert matrix[row][column].success is False
            assert 0.0 <= matrix[row][column].score < 1.0


def test_a_do_nothing_rollout_scores_zero_on_every_task():
    """The graded credit is re-based on the episode's OWN work: boxes
    that were already in place before the episode started earn nothing,
    and the ones the goal wants gone count against the score while they
    sit there. So an idle rollout gets 0, not most of the credit."""

    from vifbench.families.box_modules.common import initial_occupied_cells

    for profile in ("hard", "easy"):
        test_case = generate_test_case(5, "a1.b1.c2.d7", profile=profile)
        env = SpecTabletopEnv(mode="suction")
        env.reset(test_case.test_scene)
        idle_state = copy.deepcopy(env.state())
        start = initial_occupied_cells(test_case.test_scene)
        assert start == sorted(
            cell
            for cell, occupant in test_case.test_scene.table["occupancy"].items()
            if occupant is not None
        )
        for task in test_case.tasks:
            verdict = BoxModulesEvaluator().score(
                env.trajectory, idle_state, task
            )
            assert verdict.score == 0.0
            assert verdict.success is False
            # ... while most of the target cells ARE occupied: that is
            # exactly the credit the old scalar handed out for free
            assert verdict.factor_metrics["occupied_target"] > 0.0


def test_partial_credit_is_linear_in_the_moves_completed():
    """Every shortest-path move fills one target cell and clears one cell the
    goal wants empty, so k of m moves is exactly k/m of the work. A box
    still sitting where the goal does not want it is charged once (it is
    not in ``done``), never twice -- charging it again as ``extra`` would
    hold the credit at 0 over the first third of the episode without
    changing the idle rollout at all."""

    from vifbench.families.box_modules.common import (replay_script,
                                                   script_for_rearrange)

    for profile in ("hard", "easy"):
        test_case = generate_test_case(11, "a1.b1.c2.d7", profile=profile)
        for task in test_case.tasks:
            script = script_for_rearrange(test_case.test_scene, task.mission["occupied_cells"])
            places = [i for i, row in enumerate(script) if row.get("place") is True]
            moves = len(places)
            assert moves > 0
            for done_moves in range(moves + 1):
                prefix = script[: places[done_moves - 1] + 1] if done_moves else []
                trajectory, final_state = replay_script(test_case.test_scene, prefix)
                verdict = BoxModulesEvaluator().score(
                    trajectory, final_state, task
                )
                assert verdict.score == pytest.approx(done_moves / moves)
                assert verdict.success is (done_moves == moves)


def test_a_goal_that_needs_no_work_is_rejected_not_scored():
    """work == 0 would make the ratio 0/0. sample_test_case draws three targets distinct
    from the shared start and shape_gate re-checks every task against both
    initials, so a generated instance never gets there; the metric
    asserts it rather than inventing a value."""

    from vifbench.families.box_modules.common import (initial_occupied_cells,
                                                   shape_metrics)

    test_case = generate_test_case(7, "a1.b1.c2.d7")
    env = SpecTabletopEnv(mode="suction")
    env.reset(test_case.test_scene)
    start = initial_occupied_cells(test_case.test_scene)
    for task in test_case.tasks:
        assert shape_metrics(
            env.state(), task.mission["occupied_cells"], start
        )["work"] > 0
    with pytest.raises(ValueError, match="work == 0"):
        shape_metrics(env.state(), sorted(start), start)


def test_boxes_are_interchangeable_any_pairing_scores_the_same():
    test_case = generate_test_case(29, "a1.b1.c2.d7")
    trajectory, final_state = _rollout(test_case, 0)
    baseline = BoxModulesEvaluator().score(trajectory, final_state, test_case.tasks[0])
    assert baseline.success is True
    occupancy = final_state["occupancy"]
    occupied = {slot for slot, occupant in occupancy.items() if occupant is not None}
    assert occupied == set(test_case.tasks[0].mission["occupied_cells"])


def test_a_box_left_on_the_tool_zeroes_the_score():
    test_case = generate_test_case(31, "a1.b1.c2.d7")
    trajectory, final_state = _rollout(test_case, 0)
    baseline = BoxModulesEvaluator().score(trajectory, final_state, test_case.tasks[0])
    assert baseline.success is True
    tampered = copy.deepcopy(final_state)
    tampered["held_obj"] = "box_0"
    result = BoxModulesEvaluator().score(trajectory, tampered, test_case.tasks[0])
    assert result.score == 0.0
    assert result.success is False
    assert result.violations["held_at_end"] == 1


def test_an_off_target_cell_fails_the_binary_criterion():
    from vifbench.families.box_modules.common import cell_id

    test_case = generate_test_case(37, "a1.b1.c2.d7")
    trajectory, final_state = _rollout(test_case, 0)
    all_cells = {cell_id(col, layer)
                 for col in range(COLS) for layer in range(MAX_LAYERS)}
    off_target = sorted(all_cells - set(test_case.tasks[0].mission["occupied_cells"]))[0]
    tampered = copy.deepcopy(final_state)
    tampered["occupancy"][off_target] = "phantom_box"
    result = BoxModulesEvaluator().score(trajectory, tampered, test_case.tasks[0])
    assert result.success is False
    assert result.violations["extra_occupied"] == 1
    assert result.score < 1.0


def test_script_verification_detects_a_truncated_video_instruction():
    test_case = generate_test_case(41, "a1.b1.c2.d7")
    verify_scripts_encode_mission(test_case)
    tampered = TestCase.from_dict(test_case.to_dict())
    tampered.tasks[0].instruction_spec["scripts"][0] = tampered.tasks[
        0
    ].instruction_spec["scripts"][0][:-4]
    with pytest.raises(ValueError):
        verify_scripts_encode_mission(tampered)


def test_c4c_uses_one_default_script_and_text_carries_the_correction():
    test_case = generate_test_case(43, "a1.b1.c4c.d7")
    scripts = {
        canonical_json(task.instruction_spec["scripts"])
        for task in test_case.tasks
    }
    assert len(scripts) == 1
    assert all(task.instruction_spec["text"] for task in test_case.tasks)
    assert all("correction" in task.mission for task in test_case.tasks)
    verify_scripts_encode_mission(test_case)


def test_c1_text_lists_five_column_heights():
    test_case = generate_test_case(47, "a1.b1.c1.d7")
    for task in test_case.tasks:
        text = task.instruction_spec["text"]
        assert text
        assert "5 columns" in text
        assert "from left to right" in text
        listed = ", ".join(str(h) for h in _heights_of(task))
        assert listed in text


def test_generation_is_byte_deterministic():
    left = generate_test_case(53, "a1.b1.c2.d7")
    right = generate_test_case(53, "a1.b1.c2.d7")
    other = generate_test_case(54, "a1.b1.c2.d7")
    assert left.canonical_json().encode() == right.canonical_json().encode()
    assert left.canonical_json().encode() != other.canonical_json().encode()


def test_generation_calls_shuffle_tasks(monkeypatch: pytest.MonkeyPatch):
    from vifbench.families.box_modules import shape

    original = shape.shuffle_tasks
    calls: list[int] = []

    def spy(rng, tasks):
        calls.append(len(tasks))
        return original(rng, tasks)

    monkeypatch.setattr(shape, "shuffle_tasks", spy)
    generate_test_case(61, "a1.b1.c2.d7")
    assert calls == [3]


def test_sampled_profiles_are_valid_compositions():
    for seed in (5, 17, 23, 29, 31, 37, 41, 53):
        test_case = generate_test_case(seed, "a1.b1.c2.d7")
        for task in test_case.tasks:
            heights = _heights_of(task)
            assert valid_heights(heights)
            assert len(task.mission["occupied_cells"]) == BOX_COUNT


def test_render_geometry_is_reach_safe():
    """Every possible grasp/placement waypoint of the v3 renderer sits
    inside the measured Panda annulus -- the regression that shipped v1
    (never-converging renderer) is guarded at geometry level here and by
    hard convergence asserts inside render_shape itself. v3 has no staging
    row: every waypoint is a (column, layer) cell of the flush grid."""
    from vifbench.families.box_modules import render as R

    for col in range(COLS):
        for layer in range(MAX_LAYERS):
            assert R._reach_ok(R._cell_world(col, layer) + R._RIM), (col, layer)


def test_rearrange_moves_are_legal_and_minimal():
    """Greedy move list: only top boxes move, no intermediate profile
    breaks validity, every move lands on the current top of the receiving
    column, and the count equals the L1 profile gap / 2 (minimal for
    interchangeable boxes)."""
    import itertools

    from vifbench.families.box_modules.common import rearrange_moves

    profiles = [
        h for h in itertools.product(range(MAX_LAYERS + 1), repeat=COLS)
        if sum(h) == BOX_COUNT
    ]
    pairs = [(profiles[i], profiles[(i * 7 + 3) % len(profiles)])
             for i in range(0, len(profiles), 9)]
    for p0, p1 in pairs:
        if p0 == p1:
            continue
        moves = rearrange_moves(p0, p1)
        gap = sum(abs(a - b) for a, b in zip(p0, p1))
        assert len(moves) == gap // 2
        cur = list(p0)
        for src, src_layer, dst, dst_layer in moves:
            assert src_layer == cur[src] - 1, "must take the top box"
            assert dst_layer == cur[dst], "must land on the receiving top"
            cur[src] -= 1
            cur[dst] += 1
            assert all(0 <= h <= MAX_LAYERS for h in cur)
        assert tuple(cur) == tuple(p1)


def test_test_scene_prefills_initial_occupancy():
    """The v3 test scene starts with every box seated in its P0 cell: the spec
    env must report that occupancy at reset, before any action."""
    test_case = generate_test_case(3, "a1.b1.c1.d7")
    env = SpecTabletopEnv(mode="suction")
    env.reset(test_case.test_scene)
    state = env.state()
    initial = tuple(test_case.tasks[0].mission["initial_heights"])
    occupied = sum(1 for v in state["occupancy"].values() if v is not None)
    assert occupied == BOX_COUNT
    for col in range(COLS):
        for layer in range(MAX_LAYERS):
            cell = f"cell_c{col}l{layer}"
            expected = layer < initial[col]
            assert (state["occupancy"].get(cell) is not None) == expected


def test_every_task_rearranges_and_demo_initial_matches_test():
    """Every goal needs work, and instruction and test share that work."""
    for seed in (0, 11, 19):
        test_case = generate_test_case(seed, "a1.b1.c2.d7")
        for task in test_case.tasks:
            target = _heights_of(task)
            assert target != tuple(task.mission["initial_heights"])
            assert target != tuple(task.mission["video_instruction_initial_heights"])
        assert (
            tuple(test_case.tasks[0].mission["initial_heights"])
            == tuple(test_case.tasks[0].mission["video_instruction_initial_heights"])
        )

def test_arm_backend_registration_and_contract():
    """The arm env is the family's OSC robot execution_backend, with a named event
    synthesis contract (the desk_lamp/lamp_ball pattern)."""
    from vifbench.envs.box_arm import BoxModulesArmEnv
    from vifbench.eval.runner import (require_osc_event_synthesis,
                                      robot_env_class_for_family)

    assert robot_env_class_for_family("box_modules") is BoxModulesArmEnv
    contract = require_osc_event_synthesis("box_modules")
    assert contract == "kinematic_pinch_attach_release_v1"


def test_arm_backend_scores_identically_to_spec():
    """The oracle driven through the ARM env must reproduce the spec
    env's K x K score matrix exactly (dual-execution_backend parity: the policy is
    evaluated in the world the demos were filmed in)."""
    import numpy as np

    from vifbench.envs.box_arm import BoxModulesArmEnv

    test_case = generate_test_case(0, "a1.b1.c1.d7")
    evaluator = BoxModulesEvaluator()
    matrices = {}
    for execution_backend, factory in (
        ("spec", lambda: SpecTabletopEnv(mode="suction")),
        ("arm", BoxModulesArmEnv),
    ):
        matrix = []
        for task in test_case.tasks:
            env = factory()
            try:
                env.reset(test_case.test_scene)
                trajectory = BoxModulesOracle().run(env, task)
                final_state = env.state()
                matrix.append(
                    [
                        round(
                            evaluator.score(trajectory, final_state, t).score, 6
                        )
                        for t in test_case.tasks
                    ]
                )
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
        matrices[execution_backend] = matrix
    assert matrices["spec"] == matrices["arm"]


def test_arm_backend_raw_osc_attach_carry_release(monkeypatch):
    """A scripted raw-OSC policy moves one box between columns: close
    near a rim attaches, open over a column seats, occupancy and the
    pick/place events reflect the move (env-authoritative grasp
    semantics, contract kinematic_pinch_attach_release_v1).

    The waypoints are derived from the EPISODE's own kit (2026-09-21:
    the env honours the scene jitter), which is a ~40 mm difference
    from the nominal lattice -- larger than ATTACH_TOL_M, so a nominal
    grasp point would close on air."""
    # raw-OSC displacements integrate into the env's EE setpoint: the stub
    # commands against that setpoint and checks arrival on the measured EE
    import numpy as np

    from vifbench.families.box_modules import render as R
    from vifbench.envs.box_arm import BoxModulesArmEnv

    test_case = generate_test_case(0, "a1.b1.c1.d7")
    geom = R.geom_for(render_transform(test_case.test_scene.table))
    env = BoxModulesArmEnv()
    try:
        env.reset(test_case.test_scene)
        initial = list(env.state()["heights"])
        src_col = max(range(COLS), key=lambda c: initial[c])
        dst_col = min(range(COLS), key=lambda c: initial[c])
        grasp = R._cell_world(src_col, initial[src_col] - 1, COLS,
                              geom) + geom.rim
        dest_grasp = R._cell_world(dst_col, initial[dst_col], COLS,
                                   geom) + geom.rim
        _PLANE_Z = geom.plane_z

        def drive(point, grip, max_steps=200):
            for _ in range(max_steps):
                if float(np.linalg.norm(np.asarray(point) - env.rig.ee())) < 0.008:
                    return
                sp = getattr(env, "_osc_setpoint", None)
                delta = np.asarray(point) - (env.rig.ee() if sp is None else sp)
                action = np.zeros(7)
                action[:3] = delta * 0.5
                action[6] = grip
                env.step({"osc": action})

        drive([grasp[0], grasp[1], _PLANE_Z], -1.0)
        drive(grasp, -1.0)
        close = np.zeros(7)
        close[6] = 1.0
        _obs, _done, info = env.step({"osc": close})
        assert info["attached"] is not None
        drive([grasp[0], grasp[1], _PLANE_Z], 1.0)
        drive([dest_grasp[0], dest_grasp[1], _PLANE_Z], 1.0)
        drive(dest_grasp, 1.0)
        release = np.zeros(7)
        release[6] = -1.0
        _obs, _done, info = env.step({"osc": release})
        assert info["released"] is not None
        final = env.state()
        expect = list(initial)
        expect[src_col] -= 1
        expect[dst_col] += 1
        assert final["heights"] == expect
        assert final["held_obj"] is None
        events = [e for e in env.trajectory.events if e.get("synthesized")]
        kinds = [(e["kind"], e["success"]) for e in events]
        assert ("pick", True) in kinds and ("place", True) in kinds
    finally:
        env.close()


# --------------------------------------------------------- difficulty rows
# Regression guard (2026-09-21). The abstract scoring plane and the demo
# renderer were made grid-aware when the easy row landed; the ARM env was
# not, so box_modules_easy crashed on reset ("initial profile must place
# every box") and had only ever been exercised on the abstract plane.
#
# The rows are read off the REGISTRY (runner.FAMILY_DIFFICULTY_ROWS) rather
# than written out here: a hard-coded family id is exactly how the easy row
# went unexercised in the first place, and it is the live bug shape in
# tests/test_gate_sweep_split.py (owned elsewhere).
def _box_difficulty_rows() -> list[tuple[str, str]]:
    from vifbench.eval.runner import FAMILY_DIFFICULTY_ROWS

    rows = [("box_modules", DEFAULT_PROFILE)]
    rows += sorted(
        (row, profile)
        for row, (family, profile) in FAMILY_DIFFICULTY_ROWS.items()
        if family == "box_modules"
    )
    return rows


BOX_DIFFICULTY_ROWS = _box_difficulty_rows()


def test_every_box_difficulty_row_is_registered_here():
    """If a third difficulty row is added, this file must exercise it."""
    assert [row for row, _ in BOX_DIFFICULTY_ROWS] == [
        "box_modules",
        "box_modules_easy",
    ]
    assert len({profile for _, profile in BOX_DIFFICULTY_ROWS}) == len(
        BOX_DIFFICULTY_ROWS
    )


@pytest.mark.parametrize(
    "row,profile", BOX_DIFFICULTY_ROWS, ids=[r for r, _ in BOX_DIFFICULTY_ROWS]
)
def test_arm_backend_runs_each_difficulty_row(row, profile):
    """EVERY difficulty row must reset AND complete an oracle rollout on
    the ARM execution_backend, landing its boxes at the episode grid's own world
    poses. A reset that merely stops raising is not enough: a row whose
    lattice came from the module constants would seat boxes at the wrong
    world x and still report a clean abstract occupancy."""
    import numpy as np

    from vifbench.envs.box_arm import BoxModulesArmEnv
    from vifbench.families.box_modules import render as R
    from vifbench.families.box_modules.common import grid_of_heights
    from vifbench.families.box_modules.render import _cell_world

    del row
    test_case = generate_test_case(0, "a1.b1.c1.d7", profile=profile)
    grid = grid_of_heights(tuple(test_case.test_scene.table["initial_heights"]))
    geom = R.geom_for(render_transform(test_case.test_scene.table))
    expected = PROFILES[profile]
    assert (grid.cols, grid.box_count, grid.max_layers) == (
        expected.cols,
        expected.box_count,
        expected.max_layers,
    )
    # the scene really is this row's size (guards the fixture, not the env)
    assert len(test_case.test_scene.table["receptacles"]) == grid.cols * grid.max_layers
    assert len(test_case.test_scene.parts) == grid.box_count

    task = test_case.tasks[0]
    env = BoxModulesArmEnv()
    try:
        state = env.reset(test_case.test_scene)
        assert len(state["occupancy"]) == grid.cols * grid.max_layers
        assert len(state["receptacles"]) == grid.cols * grid.max_layers
        assert len(state["heights"]) == grid.cols
        assert sum(state["heights"]) == grid.box_count

        trajectory = BoxModulesOracle().run(env, task)
        final = env.state()
        assert final["held_obj"] is None
        assert final["loose_boxes"] == []
        occupied = sorted(c for c, v in final["occupancy"].items() if v)
        assert occupied == sorted(task.mission["occupied_cells"])
        assert sum(final["heights"]) == grid.box_count

        result = BoxModulesEvaluator().score(trajectory, final, task)
        assert result.success, result.notes

        # world-pose audit, stated independently of the env: the row is
        # centred on the robot and then rigidly jittered, so cell
        # (col, layer) sits at (col - (cols - 1) / 2) * geom.pitch +
        # geom.tx in x. With the module's five columns used for a
        # three-column episode this is off by a whole pitch; with the
        # nominal kit used for a jittered episode it is off by tens of
        # millimetres.
        assert env._at_cell, "no box ended up seated"
        for (col, layer), name in env._at_cell.items():
            want_x = (col - (grid.cols - 1) / 2.0) * geom.pitch + geom.tx
            got = np.asarray(env.rig.get_mocap(name), dtype=float)
            assert abs(float(got[0]) - want_x) < 1e-9
            assert np.allclose(got, _cell_world(col, layer, grid.cols, geom),
                               atol=1e-9)
    finally:
        env.close()


@pytest.mark.parametrize(
    "row,profile", BOX_DIFFICULTY_ROWS, ids=[r for r, _ in BOX_DIFFICULTY_ROWS]
)
def test_arm_and_spec_agree_on_each_difficulty_row(row, profile):
    """Dual-execution_backend parity holds per difficulty row, not just for hard:
    the arm env must score the oracle exactly as the abstract plane
    does."""
    from vifbench.envs.box_arm import BoxModulesArmEnv

    del row
    test_case = generate_test_case(1, "a1.b1.c1.d7", profile=profile)
    evaluator = BoxModulesEvaluator()
    task = test_case.tasks[0]
    scores = {}
    for execution_backend, factory in (
        ("spec", lambda: SpecTabletopEnv(mode="suction")),
        ("arm", BoxModulesArmEnv),
    ):
        env = factory()
        try:
            env.reset(test_case.test_scene)
            trajectory = BoxModulesOracle().run(env, task)
            final = env.state()
            scores[execution_backend] = [
                round(evaluator.score(trajectory, final, t).score, 6)
                for t in test_case.tasks
            ]
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
    assert scores["spec"] == scores["arm"]


@pytest.mark.parametrize(
    "row,profile", BOX_DIFFICULTY_ROWS, ids=[r for r, _ in BOX_DIFFICULTY_ROWS]
)
def test_arm_raw_osc_attach_carry_release_each_difficulty_row(row, profile, monkeypatch):
    """The POLICY dialect (raw OSC) on every difficulty row: the attach
    tolerance, the carry plane and the seat test all live on the
    episode's own lattice, so a row whose column count came from the
    module constant would close on air or release off-column."""
    # raw-OSC displacements integrate into the env's EE setpoint: the stub
    # commands against that setpoint and checks arrival on the measured EE
    import numpy as np

    from vifbench.envs.box_arm import BoxModulesArmEnv
    from vifbench.families.box_modules import render as R
    from vifbench.families.box_modules.common import grid_of_heights
    from vifbench.families.box_modules.render import _cell_world

    del row
    test_case = generate_test_case(0, "a1.b1.c1.d7", profile=profile)
    grid = grid_of_heights(tuple(test_case.test_scene.table["initial_heights"]))
    geom = R.geom_for(render_transform(test_case.test_scene.table))
    _PLANE_Z = geom.plane_z
    env = BoxModulesArmEnv()
    try:
        env.reset(test_case.test_scene)
        initial = list(env.state()["heights"])
        assert len(initial) == grid.cols
        src_col = max(range(grid.cols), key=lambda c: initial[c])
        dst_col = min(range(grid.cols), key=lambda c: initial[c])
        grasp = _cell_world(src_col, initial[src_col] - 1, grid.cols,
                            geom) + geom.rim
        dest_grasp = _cell_world(dst_col, initial[dst_col], grid.cols,
                                 geom) + geom.rim

        def drive(point, grip, max_steps=200):
            for _ in range(max_steps):
                if float(np.linalg.norm(np.asarray(point) - env.rig.ee())) < 0.008:
                    return
                sp = getattr(env, "_osc_setpoint", None)
                delta = np.asarray(point) - (env.rig.ee() if sp is None else sp)
                action = np.zeros(7)
                action[:3] = delta * 0.5
                action[6] = grip
                env.step({"osc": action})

        drive([grasp[0], grasp[1], _PLANE_Z], -1.0)
        drive(grasp, -1.0)
        close = np.zeros(7)
        close[6] = 1.0
        _obs, _done, info = env.step({"osc": close})
        assert info["attached"] is not None
        drive([grasp[0], grasp[1], _PLANE_Z], 1.0)
        drive([dest_grasp[0], dest_grasp[1], _PLANE_Z], 1.0)
        drive(dest_grasp, 1.0)
        release = np.zeros(7)
        release[6] = -1.0
        _obs, _done, info = env.step({"osc": release})
        assert info["released"] is not None
        final = env.state()
        expect = list(initial)
        expect[src_col] -= 1
        expect[dst_col] += 1
        assert final["heights"] == expect
        assert final["held_obj"] is None
        assert final["loose_boxes"] == []
    finally:
        env.close()


# ------------------------------------------------------- per-episode jitter
# Regression guard (2026-09-21). The rigid-kit jitter reached the abstract
# scoring plane (cell_slots) and the demo video (render_shape's transform)
# and STOPPED at the surface the robot acts in: the arm env always built
# the nominal kit. The demo showed a jittered kit while the policy
# manipulated a straight one, and 150 re-recorded "jittered"
# video instructions were in fact filmed against nominal geometry.
@pytest.mark.parametrize(
    "row,profile", BOX_DIFFICULTY_ROWS, ids=[r for r, _ in BOX_DIFFICULTY_ROWS]
)
def test_arm_backend_honours_the_episode_jitter(row, profile):
    """The kit the arm manipulates IS the kit the episode declares, and
    the abstract slot table the oracle plans against is the one the
    generator realised -- one geometry across all three surfaces."""
    import numpy as np

    from vifbench.envs.box_arm import BoxModulesArmEnv
    from vifbench.families.box_modules import render as R
    from vifbench.families.box_modules.common import grid_of_heights

    del row
    test_case = generate_test_case(0, "a1.b1.c1.d7", profile=profile)
    table = test_case.test_scene.table
    grid = grid_of_heights(tuple(table["initial_heights"]))
    transform = render_transform(table)
    geom = R.geom_for(transform)
    # the fixture must actually be jittered, or this test proves nothing
    assert table.get("jitter") is not None
    assert transform != (1.0, 0.0, 0.0)

    env = BoxModulesArmEnv()
    try:
        state = env.reset(test_case.test_scene)
        # surface 1 (generator's realised slot table) == surface 2 (the
        # lattice state reports, which is what the oracle plans on)
        scene_xy = {str(s["id"]): np.asarray(s["xy"], float)
                    for s in table["receptacles"]}
        env_xy = {str(s["id"]): np.asarray(s["xy"], float)
                  for s in state["receptacles"]}
        assert set(scene_xy) == set(env_xy)
        assert max(float(np.max(np.abs(scene_xy[k] - env_xy[k])))
                   for k in scene_xy) == 0.0
        # surface 3 (the kit the arm manipulates), derived independently
        moved = 0.0
        for (col, layer), name in env._at_cell.items():
            got = np.asarray(env.rig.get_mocap(name), float)
            want = np.array([
                (col - (grid.cols - 1) / 2.0) * geom.pitch + geom.tx,
                geom.row_y,
                geom.bz0 + layer * geom.layer_dz,
            ])
            assert np.allclose(got, want, atol=1e-9), (col, layer, got, want)
            nominal = R._cell_world(col, layer, grid.cols)
            moved = max(moved, float(np.max(np.abs(got - nominal))))
        # and it really is a different kit from the nominal one
        assert moved > 1e-4, moved
    finally:
        env.close()


def test_arm_backend_refuses_a_lattice_that_is_not_the_episodes():
    """paper_cut's verification shape: the env matches the scene's
    realised cells metrically and refuses the episode if they are not
    its own. An index-only check passes anything under half a pitch,
    which is the margin this change stops relying on."""
    import copy

    from vifbench.envs.box_arm import BoxModulesArmEnv

    test_case = generate_test_case(0, "a1.b1.c1.d7")
    scene = copy.deepcopy(test_case.test_scene.to_dict())
    # nudge ONE slot by 5 mm: far too small to change any rounded index,
    # far too big to be this episode's lattice
    scene["table"]["receptacles"][0]["xy"][0] += 0.005
    env = BoxModulesArmEnv()
    try:
        with pytest.raises(RuntimeError, match="off the episode's own lattice"):
            env.reset(scene)
    finally:
        env.close()


def test_jittered_kit_stays_inside_the_reach_annulus():
    """Every cell grasp and carry-plane waypoint stays reachable at the
    CORNERS of the chosen jitter amplitudes, on both rows. This is the
    live bound on how far the amplitudes can be pushed: the nominal kit
    clears the annulus by 134 mm, the corners by 20 mm."""
    import itertools

    import numpy as np

    from vifbench.families.box_modules import render as R
    from vifbench.families.box_modules.common import EASY_GRID, SCENE_JITTER

    amp, scl = SCENE_JITTER.translate_m, SCENE_JITTER.scale
    worst = None
    for grid in (PROFILES[DEFAULT_PROFILE], EASY_GRID):
        for scale in (1.0 - scl, 1.0, 1.0 + scl):
            for tx, ty in itertools.product((-amp, 0.0, amp), repeat=2):
                geom = R.Geom(scale, tx, ty)
                for col in range(grid.cols):
                    for layer in range(grid.max_layers):
                        cell = R._cell_world(col, layer, grid.cols, geom)
                        grasp = cell + geom.rim
                        for point in (grasp, np.array([grasp[0], grasp[1],
                                                       geom.plane_z])):
                            assert R._reach_ok(point), (grid.cols, scale,
                                                        tx, ty, col, layer)
                            d = float(np.linalg.norm(point - R.BASE))
                            m = min(d - 0.30, 0.79 - d)
                            worst = m if worst is None else min(worst, m)
    # characterisation: if this margin ever goes negative the amplitudes
    # have outgrown the arm, which is a decision for the owner, not a
    # number to tune here
    assert worst > 0.015, worst


@pytest.mark.parametrize("profile", ["easy", "hard"])
@pytest.mark.parametrize("setting", ["", "same_start_v2", "replay_guard_v1", "replay_guard_v2"])
def test_copied_column_moves_fulfill_own_mission(profile, setting, monkeypatch):
    monkeypatch.setenv("VIF_BOX_DEMO_TRANSFORM", setting)
    case = generate_test_case(17, profile=profile)
    gate = family_gate(case)
    assert gate["pass"]
    assert gate["instruction_test_same_start"]
    assert gate["minimum_move_scripts"]
    assert gate["copied_column_move_landings"] == list(range(case.k))


def test_gate_rejects_a_script_for_the_wrong_mission():
    from vifbench.families.box_modules.common import script_for_rearrange

    case = generate_test_case(17, profile="easy")
    case.tasks[0].instruction_spec["scripts"][0] = script_for_rearrange(
        case.instruction_scenes[0], case.tasks[1].mission["occupied_cells"])
    gate = family_gate(case)
    assert gate["scripts_match_mission"] is False
    assert gate["pass"] is False


def test_oracle_finishes_through_runner_proxy():
    from vifbench.eval.runner import _PolicyEnv

    class FinishingEnv(SpecTabletopEnv):
        finished = False

        def finish_oracle(self):
            self.finished = True

    case = generate_test_case(17, profile="easy")
    native = FinishingEnv(mode="suction")
    native.reset(case.test_scene)
    BoxModulesOracle().run(_PolicyEnv(native, 300), case.tasks[0])
    assert native.finished

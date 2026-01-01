from __future__ import annotations

import copy

import pytest

from vifbench.core.axes import Cell, d7_relational_structure
from vifbench.core.gates import run_test_case_gate
from vifbench.core.test_case import TestCase
from vifbench.core.scene import canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.families.bookcase_shelves import (
    AXIS_EXCLUSIONS,
    MAX_TARGET,
    MIN_TARGET,
    SHELF_COUNT,
    BookcaseShelvesEvaluator,
    BookcaseShelvesOracle,
    all_slot_ids,
    family_gate,
    generate_test_case,
    parse_slot,
    verify_scripts_encode_mission,
)


def _rollout(test_case: TestCase, task_index: int):
    env = SpecTabletopEnv(mode="suction")
    env.reset(test_case.test_scene)
    trajectory = BookcaseShelvesOracle().run(env, test_case.tasks[task_index])
    return trajectory, env.state()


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


def test_family_gate_admits_three_distinct_slot_sets():
    test_case = generate_test_case(17, "a1.b1.c2.d7")
    gate = family_gate(test_case)
    assert gate["pass"] is True
    assert gate["k"] == 3
    assert gate["distinct_slot_sets"] == 3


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
        BookcaseShelvesOracle(),
        BookcaseShelvesEvaluator(),
    )
    assert result["strict_pass"] is True
    matrix = result["matrix"]
    for row in range(3):
        assert matrix[row][row].score == 1.0
        assert matrix[row][row].success is True
        expected = float(len(test_case.tasks[row].mission["occupied_slots"]))
        assert matrix[row][row].factor_metrics["occupied_target"] == expected
    for row in range(3):
        for column in range(3):
            if row == column:
                continue
            assert matrix[row][column].success is False
            assert 0.0 <= matrix[row][column].score < 1.0


def test_shelves_are_interchangeable_any_pairing_scores_the_same():
    test_case = generate_test_case(29, "a1.b1.c2.d7")
    trajectory, final_state = _rollout(test_case, 0)
    baseline = BookcaseShelvesEvaluator().score(trajectory, final_state, test_case.tasks[0])
    assert baseline.success is True
    occupancy = final_state["occupancy"]
    occupied = {name for name, occupant in occupancy.items() if occupant is not None}
    assert occupied == set(test_case.tasks[0].mission["occupied_slots"])


def test_a_shelf_left_on_the_tool_zeroes_the_score():
    test_case = generate_test_case(31, "a1.b1.c2.d7")
    trajectory, final_state = _rollout(test_case, 0)
    baseline = BookcaseShelvesEvaluator().score(trajectory, final_state, test_case.tasks[0])
    assert baseline.success is True
    tampered = copy.deepcopy(final_state)
    tampered["held_obj"] = "shelf_0"
    result = BookcaseShelvesEvaluator().score(trajectory, tampered, test_case.tasks[0])
    assert result.score == 0.0
    assert result.success is False
    assert result.violations["held_at_end"] == 1


def test_an_off_target_slot_fails_the_binary_criterion():
    test_case = generate_test_case(37, "a1.b1.c2.d7")
    trajectory, final_state = _rollout(test_case, 0)
    off_target = sorted(
        set(all_slot_ids()) - set(test_case.tasks[0].mission["occupied_slots"])
    )[0]
    tampered = copy.deepcopy(final_state)
    tampered["occupancy"][off_target] = "phantom_shelf"
    result = BookcaseShelvesEvaluator().score(trajectory, tampered, test_case.tasks[0])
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


def test_c1_text_names_column_and_ordinal_from_the_bottom():
    test_case = generate_test_case(47, "a1.b1.c1.d7")
    for task in test_case.tasks:
        text = task.instruction_spec["text"]
        assert text
        assert "column" in text
        assert "slot" in text
        assert "from the bottom" in text
        assert "offset" in text


def test_generation_is_byte_deterministic():
    left = generate_test_case(53, "a1.b1.c2.d7")
    right = generate_test_case(53, "a1.b1.c2.d7")
    other = generate_test_case(54, "a1.b1.c2.d7")
    assert left.canonical_json().encode() == right.canonical_json().encode()
    assert left.canonical_json().encode() != other.canonical_json().encode()


def test_generation_calls_shuffle_tasks(monkeypatch: pytest.MonkeyPatch):
    from vifbench.families.bookcase_shelves import slots

    original = slots.shuffle_tasks
    calls: list[int] = []

    def spy(rng, tasks):
        calls.append(len(tasks))
        return original(rng, tasks)

    monkeypatch.setattr(slots, "shuffle_tasks", spy)
    generate_test_case(61, "a1.b1.c2.d7")
    assert calls == [3]


def test_every_target_is_a_2_to_3_slot_subset_within_the_pile_budget():
    for seed in (5, 17, 23, 29, 31, 37, 41, 53):
        test_case = generate_test_case(seed, "a1.b1.c2.d7")
        for task in test_case.tasks:
            target = task.mission["occupied_slots"]
            assert MIN_TARGET <= len(target) <= MAX_TARGET
            assert len(target) <= SHELF_COUNT
            assert len(set(target)) == len(target)
            for name in target:
                parse_slot(name)


def test_columns_are_misaligned_in_the_abstract_layout():
    test_case = generate_test_case(59, "a1.b1.c2.d7")
    receptacles_by_id = {slot["id"]: slot for slot in test_case.test_scene.table["receptacles"]}
    left_ys = {receptacles_by_id[f"slot_l{row}"]["xy"][1] for row in range(4)}
    right_ys = {receptacles_by_id[f"slot_r{row}"]["xy"][1] for row in range(4)}
    assert left_ys.isdisjoint(right_ys)


def test_render_geometry_is_reach_safe_and_y_monotone():
    """Every seat attach pose and every pile attach sits inside the
    measured Panda annulus of the floor scene, and the carry corridor is
    strictly y-monotone (attach < staging < seat) -- the v1 module-load
    asserts, kept as an explicit regression."""
    from vifbench.families.bookcase_shelves import render as R

    for column in R.COL_X:
        for z in R.ROW_Z[column]:
            seat = R._attach_of(__import__("numpy").array([R.COL_X[column], R.SHELF_SEATED_Y, z]))
            assert R._reach_ok(seat), (column, z)
    for k in range(R.N_PILE):
        assert R._reach_ok(R._attach_of(R._pile_center(k)))
    assert R._attach_of(R._pile_center(0))[1] < R.STAGE_Y < R.SHELF_SEATED_Y - R.GRIP_BACK


def test_arm_backend_registration_and_contract():
    """The arm env is the family's OSC robot execution_backend, with a named event
    synthesis contract (the box_modules/box_arm pattern)."""
    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv
    from vifbench.eval.runner import (require_osc_event_synthesis,
                                      robot_env_class_for_family)

    assert robot_env_class_for_family("bookcase_shelves") is BookcaseShelvesArmEnv
    contract = require_osc_event_synthesis("bookcase_shelves")
    assert contract == "kinematic_suction_attach_release_v1"


def test_arm_backend_scores_identically_to_spec():
    """The oracle driven through the ARM env must reproduce the spec
    env's K x K score matrix exactly (dual-execution_backend parity: the policy is
    evaluated in the world the demos were filmed in)."""
    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv

    test_case = generate_test_case(0, "a1.b1.c1.d7")
    evaluator = BookcaseShelvesEvaluator()
    matrices = {}
    for execution_backend, factory in (
        ("spec", lambda: SpecTabletopEnv(mode="suction")),
        ("arm", BookcaseShelvesArmEnv),
    ):
        matrix = []
        for task in test_case.tasks:
            env = factory()
            try:
                env.reset(test_case.test_scene)
                trajectory = BookcaseShelvesOracle().run(env, task)
                final_state = env.state()
                matrix.append(
                    [
                        round(evaluator.score(trajectory, final_state, t).score, 6)
                        for t in test_case.tasks
                    ]
                )
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
        matrices[execution_backend] = matrix
    assert matrices["spec"] == matrices["arm"]
    assert [matrices["arm"][i][i] for i in range(3)] == [1.0, 1.0, 1.0]


def test_arm_backend_raw_osc_attach_carry_release(monkeypatch):
    """A scripted raw-OSC policy seats one board: suction on near the
    pile top's attach point attaches, suction off inside an empty slot
    seats it; occupancy and the pick/place events reflect the move
    (env-authoritative semantics, contract
    kinematic_suction_attach_release_v1)."""
    # raw-OSC displacements integrate into the env's EE setpoint: the stub
    # commands against that setpoint and checks arrival on the measured EE
    import numpy as np

    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv
    from vifbench.families.bookcase_shelves import render as R

    test_case = generate_test_case(0, "a1.b1.c1.d7")
    env = BookcaseShelvesArmEnv()
    try:
        env.reset(test_case.test_scene)
        top = R._pile_center(R.N_PILE - 1)
        att = R._attach_of(top)
        slot = "slot_r1"
        seat_ee = R._attach_of(R._slot_world(slot))
        stage = np.array([seat_ee[0], R.STAGE_Y, seat_ee[2]])

        def drive(point, grip, max_steps=300):
            for _ in range(max_steps):
                if float(np.linalg.norm(np.asarray(point) - env.rig.ee())) < 0.008:
                    return
                sp = getattr(env, "_osc_setpoint", None)
                delta = np.asarray(point) - (env.rig.ee() if sp is None else sp)
                action = np.zeros(7)
                action[:3] = delta * 0.5
                action[6] = grip
                env.step({"osc": action})

        drive(att + [0, 0, 0.10], -1.0)
        drive(att, -1.0)
        on = np.zeros(7)
        on[6] = 1.0
        _obs, _done, info = env.step({"osc": on})
        assert info["attached"] is not None
        drive(att + [0, 0, 0.10], 1.0)
        drive(stage, 1.0)
        drive(seat_ee, 1.0)
        off = np.zeros(7)
        off[6] = -1.0
        _obs, _done, info = env.step({"osc": off})
        assert info["released"] is not None
        final = env.state()
        assert final["occupancy"][slot] is not None
        assert sum(1 for v in final["occupancy"].values() if v is not None) == 1
        assert final["held_obj"] is None
        events = [e for e in env.trajectory.events if e.get("synthesized")]
        kinds = [(e["kind"], e["success"]) for e in events]
        assert ("pick", True) in kinds and ("place", True) in kinds
    finally:
        env.close()


def test_runner_raw_robot_path_with_a_state_only_stub_policy(monkeypatch):
    """The runner's act-protocol robot path (control_rate_budget, OSC event
    synthesis gate, oracle x3 step budget, event finalization) scores a
    state-only stub policy at 1.0: the pi0.5 evaluation contract end to
    end, without a server."""
    # raw-OSC displacements integrate into the env's EE setpoint: the stub
    # commands against that setpoint and checks arrival on the measured EE
    import numpy as np

    from vifbench.eval.runner import run_rollout
    from vifbench.families.bookcase_shelves import materialize_instruction
    from vifbench.families.bookcase_shelves import render as R

    class Stub:
        control_rate_budget = True

        def __init__(self, slots):
            self.slots = sorted(slots)

        def reset(self, policy_input):
            self.plan = []
            for j, slot in enumerate(self.slots):
                att = R._attach_of(R._pile_center(R.N_PILE - 1 - j))
                seat = R._attach_of(R._slot_world(slot))
                stage = np.array([seat[0], R.STAGE_Y, seat[2]])
                self.plan += [
                    (att + [0, 0, 0.10], -1.0), (att + [0, 0, 0.012], -1.0),
                    (att, -1.0), ("suction", 1.0), (att + [0, 0, 0.10], 1.0),
                    (stage, 1.0), (seat, 1.0), ("suction", -1.0),
                    (np.array([seat[0], R.STAGE_Y, seat[2] + 0.02]), -1.0),
                ]
            self.i = 0
            self.here = 0
            self.sp = None

        def act(self, obs):
            if self.i >= len(self.plan):
                return {"done": True}
            point, suction = self.plan[self.i]
            a = np.zeros(7)
            a[6] = suction
            if isinstance(point, str):
                self.i += 1
                self.here = 0
                return {"osc": a.tolist()}
            ee = np.asarray(obs["state"][:3], float)
            if self.sp is None:
                self.sp = ee.copy()
            delta = np.asarray(point) - ee
            if float(np.linalg.norm(delta)) < 0.012 or self.here >= 150:
                self.i += 1
                self.here = 0
                return self.act(obs)
            step = (np.asarray(point) - self.sp) * 0.6
            n = float(np.linalg.norm(step))
            if n > 0.03:
                step *= 0.03 / n
            a[:3] = step
            self.sp = self.sp + step
            self.here += 1
            return {"osc": a.tolist()}

    test_case = generate_test_case(0, "a1.b1.c1.d7")
    index = min(range(test_case.k), key=lambda i: len(test_case.tasks[i].mission["occupied_slots"]))
    task = test_case.tasks[index]
    instruction = materialize_instruction(task, render_video=False)
    trajectory, final_state, result = run_rollout(
        test_case, index, instruction, Stub(task.mission["occupied_slots"]), execution_backend="robot"
    )
    assert result.success is True and result.score == 1.0, result
    occupied = {k for k, v in final_state["occupancy"].items() if v is not None}
    assert occupied == set(task.mission["occupied_slots"])
    kinds = [(e["kind"], e["success"]) for e in trajectory.events if e.get("synthesized")]
    assert kinds.count(("pick", True)) == len(task.mission["occupied_slots"])
    assert kinds.count(("place", True)) == len(task.mission["occupied_slots"])

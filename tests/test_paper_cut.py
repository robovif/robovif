from __future__ import annotations

import copy

import numpy as np
import pytest

from vifbench.core.axes import Cell, d3_contact_geometry
from vifbench.core.gates import run_test_case_gate
from vifbench.core.test_case import TestCase
from vifbench.core.scene import canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv
from vifbench.families.paper_cut import (
    AXIS_EXCLUSIONS,
    CUTOUTS,
    materialize_instruction,
    TASK_MIN_DISPLACEMENT_M,
    PaperCutEvaluator,
    PaperCutOracle,
    family_gate,
    generate_test_case,
    verify_scripts_encode_mission,
)


from vifbench.families.paper_cut.common import (
    CUT_SIZE,
    PANE_HALF_X,
    PANE_HALF_Y,
    arrangement_clear,
    kit_order_of,
)


def _rollout(test_case: TestCase, task_index: int):
    env = SpecTabletopEnv(mode="suction")
    env.reset(test_case.test_scene)
    trajectory = PaperCutOracle().run(env, test_case.tasks[task_index])
    return trajectory, env.state()


def test_axis_support_and_v2_exclusions_are_explicit():
    assert Cell.parse("a1.b1.c2.d3").d == d3_contact_geometry
    # a3 / a2h are registered on c2 since WP5 (cell_exclusion keeps them off c1/c3/c4c)
    assert set(AXIS_EXCLUSIONS) == {"a2", "b2", "c4a", "c4b"}
    for c in ("c1", "c2", "c3", "c4c"):
        test_case = generate_test_case(5, f"a1.b1.{c}.d3")
        assert test_case.k == 3
        test_case.validate()
    for cell in (
        "a3.b1.c1.d3",
        "a2.b1.c2.d3",
        "a1.b2.c2.d3",
        "a1.b1.c4a.d3",
        "a1.b1.c4b.d3",
    ):
        with pytest.raises(ValueError):
            generate_test_case(5, cell)
    with pytest.raises(ValueError):
        generate_test_case(5, "a1.b1.c2.d7")


def test_family_gate_admits_three_separated_tasks():
    test_case = generate_test_case(17, "a1.b1.c2.d3")
    gate = family_gate(test_case)
    assert gate["pass"] is True
    assert gate["k"] == 3
    assert gate["minimum_displacement"] >= TASK_MIN_DISPLACEMENT_M
    assert len(gate["pairwise_min_displacements"]) == 3


def test_delta_is_measured_from_the_reference_trajectories():
    test_case = generate_test_case(17, "a1.b1.c2.d3")
    calibration = test_case.tasks[0].mission["score_calibration"]
    assert calibration["status"] == "oracle_measured"
    assert calibration["execution_backend"] == "SpecTabletopEnv"
    assert calibration["repeatability_byte_identical"] is True
    assert calibration["epsilon_score"] == 0.0
    assert calibration["delta_test_case"] > 0.0
    matrix = calibration["score_matrix"]
    assert [matrix[index][index] for index in range(3)] == [1.0, 1.0, 1.0]
    assert all(
        value >= calibration["delta_test_case"] - 1e-12
        for value in calibration["task_margins"]
    )
    assert all(
        canonical_json(task.mission["score_calibration"]) == canonical_json(calibration)
        for task in test_case.tasks
    )


def test_gate_rejects_an_uncalibrated_or_tampered_test_case():
    test_case = generate_test_case(17, "a1.b1.c2.d3")
    stripped = TestCase.from_dict(test_case.to_dict())
    for task in stripped.tasks:
        task.mission.pop("score_calibration")
    assert family_gate(stripped)["pass"] is False
    tampered = TestCase.from_dict(test_case.to_dict())
    for task in tampered.tasks:
        task.mission["score_calibration"]["score_matrix"][0][1] = 1.0
    assert family_gate(tampered)["pass"] is False


def test_oracle_gate_and_scalar_cross_scores():
    test_case = generate_test_case(23, "a1.b1.c2.d3")
    result = run_test_case_gate(
        test_case,
        lambda: SpecTabletopEnv(mode="suction"),
        PaperCutOracle(),
        PaperCutEvaluator(),
    )
    assert result["strict_pass"] is True
    matrix = result["matrix"]
    for row in range(3):
        assert matrix[row][row].score == 1.0
        assert matrix[row][row].success is True
        assert matrix[row][row].factor_metrics["within_tolerance"] == float(
            len(CUTOUTS)
        )
    for row in range(3):
        for column in range(3):
            if row == column:
                continue
            assert matrix[row][column].success is False
            assert 0.0 <= matrix[row][column].score < 1.0


def test_kit_layout_is_perturbed_between_test_and_video_instruction():
    test_case = generate_test_case(29, "a1.b1.c2.d3")
    test_poses = {
        str(spec["id"]): tuple(pose["xy"]) for spec, pose in test_case.test_scene.parts
    }
    video_instruction_poses = {
        str(spec["id"]): tuple(pose["xy"])
        for spec, pose in test_case.instruction_scenes[0].parts
    }
    assert set(test_poses) == set(video_instruction_poses)
    # the demo kit is a DERANGEMENT of the test scene kit: no cutout keeps its cell
    assert all(
        test_poses[part_id] != video_instruction_poses[part_id] for part_id in test_poses
    )
    assert sorted(kit_order_of(test_case.test_scene)) == sorted(kit_order_of(test_case.instruction_scenes[0]))


def test_a_cutout_left_on_the_tool_zeroes_the_score():
    test_case = generate_test_case(31, "a1.b1.c2.d3")
    trajectory, final_state = _rollout(test_case, 0)
    baseline = PaperCutEvaluator().score(
        trajectory, final_state, test_case.tasks[0]
    )
    assert baseline.success is True
    tampered = copy.deepcopy(final_state)
    tampered["parts"][0]["held"] = True
    result = PaperCutEvaluator().score(trajectory, tampered, test_case.tasks[0])
    assert result.score == 0.0
    assert result.success is False
    assert result.violations["held_at_end"] == 1


def test_an_extra_place_attempt_is_reported_but_not_vetoed():
    # judge v2 judges the final state; extra place attempts are a diagnostic
    test_case = generate_test_case(37, "a1.b1.c2.d3")
    trajectory, final_state = _rollout(test_case, 0)
    tampered = copy.deepcopy(trajectory)
    tampered.events.append(
        {
            "kind": "place",
            "obj_id": "fu",
            "success": False,
            "index": len(tampered.events),
        }
    )
    baseline = PaperCutEvaluator().score(trajectory, final_state, test_case.tasks[0])
    result = PaperCutEvaluator().score(tampered, final_state, test_case.tasks[0])
    assert result.success is baseline.success
    assert result.violations["extra_places"] == 1
    assert result.score > 0.0


def test_script_verification_detects_a_truncated_video_instruction():
    test_case = generate_test_case(41, "a1.b1.c2.d3")
    verify_scripts_encode_mission(test_case)
    tampered = TestCase.from_dict(test_case.to_dict())
    tampered.tasks[0].instruction_spec["scripts"][0] = tampered.tasks[
        0
    ].instruction_spec["scripts"][0][:-4]
    with pytest.raises(ValueError):
        verify_scripts_encode_mission(tampered)


def test_c4c_uses_one_default_script_and_text_carries_the_correction():
    test_case = generate_test_case(43, "a1.b1.c4c.d3")
    scripts = {
        canonical_json(task.instruction_spec["scripts"])
        for task in test_case.tasks
    }
    assert len(scripts) == 1
    assert all(task.instruction_spec["text"] for task in test_case.tasks)
    assert all("correction" in task.mission for task in test_case.tasks)
    verify_scripts_encode_mission(test_case)


def test_c1_text_names_every_cutout_and_keeps_coordinates_separate():
    test_case = generate_test_case(47, "a1.b1.c1.d3")
    for task in test_case.tasks:
        text = task.instruction_spec["text"]
        assert text
        assert "cm" not in text
        assert "cm" in task.instruction_spec["technical_language_text"]
        assert task.mission["instruction_text_best_effort"] is True
        assert all(name in text for _pid, _sides, name in CUTOUTS)


def test_generation_is_byte_deterministic():
    left = generate_test_case(53, "a1.b1.c2.d3")
    right = generate_test_case(53, "a1.b1.c2.d3")
    other = generate_test_case(54, "a1.b1.c2.d3")
    assert left.canonical_json().encode() == right.canonical_json().encode()
    assert left.canonical_json().encode() != other.canonical_json().encode()


def test_generation_calls_shuffle_tasks(monkeypatch: pytest.MonkeyPatch):
    from vifbench.families.paper_cut import placement

    original = placement.shuffle_tasks
    calls: list[int] = []

    def spy(rng, tasks):
        calls.append(len(tasks))
        return original(rng, tasks)

    monkeypatch.setattr(placement, "shuffle_tasks", spy)
    generate_test_case(61, "a1.b1.c2.d3")
    assert calls == [3]


def test_parking_slot_exists_and_targets_stay_clear_of_it():
    test_case = generate_test_case(67, "a1.b1.c2.d3")
    slots = test_case.test_scene.table["receptacles"]
    assert len(slots) == 1
    receptacle_xy = np.asarray(slots[0]["xy"], dtype=float)
    for task in test_case.tasks:
        for target in task.mission["placements"].values():
            assert float(
                np.linalg.norm(np.asarray(target, dtype=float) - receptacle_xy)
            ) > float(slots[0]["radius"])


def test_v2_identity_is_the_motif_and_arrangements_are_shape_clear():
    """Clearance and on-the-glass hold at the size the cutouts ACTUALLY are.

    The rigid-kit jitter scales the pieces, and the sampler is scale-aware, so
    the invariant is per episode: an arrangement is clear for its own kit, not
    for the nominal one.  The binding size is the larger of the test scene's and the
    video instruction's scale, because the pane render runs on the test scene's cutouts and the
    demo render on the video instruction's."""
    from vifbench.families.paper_cut.common import kit_transform

    assert [pid for pid, _m, _n in CUTOUTS] == ["doily6", "doily12", "fish", "fu"]
    test_case = generate_test_case(71, "a1.b1.c2.d3")
    scale = max(
        kit_transform(test_case.test_scene.table)[0],
        *(kit_transform(video_instruction.table)[0] for video_instruction in test_case.instruction_scenes),
    )
    for task in test_case.tasks:
        placements = task.mission["placements"]
        assert arrangement_clear(placements, scale=scale)
        for pid, xy in placements.items():
            half = CUT_SIZE[pid] / 2 * scale
            assert abs(xy[0]) + half <= PANE_HALF_X and abs(xy[1]) + half <= PANE_HALF_Y   # fully on the glass


def test_jitter_scale_is_on_and_the_sampler_respects_it():
    """The scale amplitude is live, and every episode's arrangement clears at
    its own scale -- the property the amplitude was measured against."""
    from vifbench.families.paper_cut.common import SCENE_JITTER, kit_transform

    assert SCENE_JITTER.scale > 0.0
    seen = []
    for seed in (3, 11, 29):
        test_case = generate_test_case(seed, "a1.b1.c1.d3")
        scale = max(
            kit_transform(test_case.test_scene.table)[0],
            *(kit_transform(video_instruction.table)[0] for video_instruction in test_case.instruction_scenes),
        )
        seen.append(scale)
        for task in test_case.tasks:
            assert arrangement_clear(task.mission["placements"], scale=scale)
    assert max(seen) != min(seen)      # the draw actually varies
    assert all(
        abs(value - 1.0) <= SCENE_JITTER.scale + 1e-9 for value in seen
    )


def test_script_order_follows_the_kit_cells():
    test_case = generate_test_case(73, "a1.b1.c2.d3")
    order = kit_order_of(test_case.instruction_scenes[0])
    script = test_case.tasks[0].instruction_spec["scripts"][0]
    picked = [row["obj_id"] for row in script if row.get("pick")]
    assert picked == order


def test_materialize_renders_the_room_demo_final_frame():
    test_case = generate_test_case(79, "a1.b1.c2.d3")
    instruction = materialize_instruction(test_case.tasks[0], goal_image_only=True)
    assert len(instruction.videos) == 1 and instruction.videos[0].shape == (1, 512, 640, 3)
    assert instruction.meta["fps"] == 20 and instruction.meta["demo_robots"] == ["Panda"]
    metrics = instruction.meta["render_metrics"]
    assert metrics["max_pane_depth_mm"] == 0.0 and metrics["max_cutout_overlap_mm"] == 0.0
    assert max(metrics["press_mm"]) < 15.0 + 1e-9
    text_instruction = materialize_instruction(test_case.tasks[0], render=False) if test_case.tasks[0].cell.c == "c1_text" else None
    assert text_instruction is None


def test_demo_clip_uses_the_instruction_scene_kit_jitter(monkeypatch):
    """The c2 demo is rendered with the PROMPT scene's rigid-kit jitter, not the nominal tray."""
    import numpy as np

    from vifbench.core.scene import Scene
    from vifbench.families.paper_cut import generator as gen
    from vifbench.families.paper_cut import render as room
    from vifbench.families.paper_cut.common import kit_transform

    seen = []

    def fake(placements, order, *, goal_image_only=False, transform=(1.0, (0.0, 0.0))):
        seen.append(transform)
        return np.zeros((1, 4, 4, 3), np.uint8), {}

    monkeypatch.setattr(room, "render_placements", fake)
    test_case = gen.generate_test_case(100, "a1.b1.c2.d3")
    task = test_case.tasks[0]
    gen.materialize_instruction(task, goal_image_only=True)
    expected = [kit_transform(Scene.from_dict(v).table) for v in task.instruction_spec["instruction_scenes"]]
    assert seen == expected
    assert any(abs(dx) + abs(dy) > 1e-6 for _s, (dx, dy) in seen), "seed 100 draws a non-zero demo jitter"


def test_oracle_final_rest_through_policy_proxy(monkeypatch):
    from vifbench.eval.runner import _PolicyEnv
    from vifbench.families.paper_cut import oracle
    from vifbench.envs.tabletop import Trajectory

    class Backend:
        trajectory = Trajectory()
        finished = False

        def state(self):
            return {}

        def finish_oracle(self):
            self.finished = True

    backend = Backend()
    monkeypatch.setattr(oracle, "script_for_placements", lambda state, placements: [])
    PaperCutOracle().run(_PolicyEnv(backend, 10),
                         {"mission_type": "d3_placement", "placements": {}})
    assert backend.finished

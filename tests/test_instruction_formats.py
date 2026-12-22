"""Unit tests for alternative instruction formats and unified helpers."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench import instruction_formats as ifmt
from vifbench.core.axes import Cell
from vifbench.core.instruction import Instruction
from vifbench.eval.splits import generate_test_case
from vifbench.interface import suite


def test_family_sets_are_complete_and_consistent():
    assert len(ifmt.RESULT_FAMILIES) == 14
    assert len(ifmt.PROCESS_FAMILIES) == 8
    assert set(ifmt.RESULT_FAMILIES) | set(ifmt.PROCESS_FAMILIES) == set(suite.FAMILIES)
    assert len(ifmt.TECHNICAL_LANGUAGE_FAMILIES) == 11
    assert set(ifmt.TECHNICAL_LANGUAGE_FAMILIES) <= set(suite.FAMILIES)
    assert len(ifmt.HUMAN_POINTER_FAMILIES) == 7
    assert "bookcase_shelves/advanced" not in ifmt.HUMAN_POINTER_FAMILIES
    assert set(ifmt.HUMAN_POINTER_FAMILIES) <= set(ifmt.RESULT_FAMILIES)


def test_goal_image_from_video_extracts_final_frame():
    clip = np.zeros((5, 224, 224, 3), dtype=np.uint8)
    clip[-1, :, :, 0] = 200
    goal = ifmt.goal_image_from_video(clip)
    assert goal.shape == (224, 224, 3)
    assert goal.dtype == np.uint8
    assert int(goal[0, 0, 0]) == 200
    goal[0, 0, 0] = 0
    assert int(clip[-1, 0, 0, 0]) == 200  # returns a copy


def test_goal_image_rejects_process_families():
    with pytest.raises(ValueError, match="Result families"):
        ifmt.materialize_goal_image("touch_in_order/spatial", SimpleNamespace())


def test_block_build_and_organize_goal_image_only_return_single_frame_video(monkeypatch):
    from vifbench.families.block_build import render as bb_render
    from vifbench.families.organize import generator as org_gen

    # Mock organize record_instruction to verify goal_image_only returns 1-frame video consistently.
    fake_video = np.zeros((7, 224, 224, 3), dtype=np.uint8)
    fake_video[-1, 10, 10] = [11, 22, 33]
    monkeypatch.setattr("vifbench.families.organize.render.record_instruction", lambda task, **kw: fake_video)
    org_case = suite.generate_case("organize/copy_placement", "heldout_scene", 20000, condition="video")
    org_inst = org_gen.materialize_instruction(org_case.tasks[0], goal_image_only=True)
    assert len(org_inst.videos) == 1
    assert org_inst.videos[0].shape == (1, 224, 224, 3)
    assert org_inst.videos[0][0, 10, 10].tolist() == [11, 22, 33]
    assert org_inst.images == []

    # Verify block_build.render.materialize_instruction explicitly accepts goal_image_only.
    import inspect

    sig = inspect.signature(bb_render.materialize_instruction)
    assert "goal_image_only" in sig.parameters
    assert sig.parameters["goal_image_only"].default is False


@pytest.mark.parametrize("key", ifmt.TECHNICAL_LANGUAGE_FAMILIES)
def test_technical_and_ordinary_text_for_all_11_families(key):
    seed = suite.published_seeds(key, "heldout_scene")[0]
    case = suite.generate_case(key, "heldout_scene", seed, condition="text")
    task = case.tasks[0]
    ord_txt = ifmt.ordinary_text(task)
    tech_txt = ifmt.technical_text(task)
    assert isinstance(ord_txt, str) and len(ord_txt.strip()) > 10
    assert isinstance(tech_txt, str) and len(tech_txt.strip()) > 10

    # Also verify materialize_instruction(..., language="technical") works for all 11 families.
    import importlib

    materialize = importlib.import_module(f"vifbench.families.{suite.FAMILIES[key]['family']}").materialize_instruction
    inst = materialize(task, language="technical")
    assert isinstance(inst, Instruction)
    assert inst.text == tech_txt


def test_technical_text_rejects_families_without_technical_channel():
    case = suite.generate_case("touch_in_order/object", "heldout_scene", 11000, condition="text")
    assert ifmt.ordinary_text(case.tasks[0])
    with pytest.raises(ValueError, match="technical-language channel"):
        ifmt.technical_text(case.tasks[0])


def test_ordinary_text_train_cargo_fallback_without_spec_text():
    from vifbench.families.train_cargo import design as train_design

    case = suite.generate_case("train_cargo/load", "heldout_scene", 20000, condition="video")
    base_task = case.tasks[0]
    assert base_task.mission.get("family") == "train_cargo"
    assert "parameters" in base_task.mission
    stripped_task = SimpleNamespace(instruction_spec={"text": None}, mission=base_task.mission)
    text = ifmt.ordinary_text(stripped_task)
    assert isinstance(text, str) and len(text.strip()) > 0
    assert text == train_design.instruction(base_task.mission["parameters"])


def test_touch_spatial_schematic_is_deterministic_and_distinguishes_siblings():
    case = suite.generate_case("touch_in_order/spatial", "heldout_mission", 12000, condition="video")
    imgs = [ifmt.render_touch_spatial_schematic(task) for task in case.tasks]
    assert len(imgs) == 3
    for img in imgs:
        assert img.shape == (224, 224, 3)
        assert img.dtype == np.uint8
    # Deterministic across repeated calls.
    assert np.array_equal(imgs[0], ifmt.render_touch_spatial_schematic(case.tasks[0]))
    # Siblings have distinct press orders so their schematics must differ.
    assert not np.array_equal(imgs[0], imgs[1])
    assert not np.array_equal(imgs[1], imgs[2])
    # Supports source="test" as well.
    test_img = ifmt.render_touch_spatial_schematic(case.tasks[0], source="test")
    assert test_img.shape == (224, 224, 3)


def test_press_cue_render_mode_context_manager_restores_original():
    from vifbench.envs import touch_toys
    from vifbench.families.touch_in_order.press_cue import current_mode, press_cue_render_mode

    original = touch_toys.apply_press_cue
    assert current_mode() == "glow"
    with press_cue_render_mode("off"):
        assert current_mode() == "off"
        assert touch_toys.apply_press_cue is not original
    assert touch_toys.apply_press_cue is original
    assert current_mode() == "glow"


def test_human_arm_cc0_assets_present_and_loadable():
    arm_dir = Path(__file__).resolve().parents[1] / "assets" / "human_arm"
    for name in ("arm_right.npz", "LICENSE.md", "README.md", "provenance.json"):
        assert (arm_dir / name).is_file(), f"missing {name}"
    from vifbench.envs.human_hand import load_arm_model

    arm = load_arm_model()
    assert arm.vertices.shape[0] == 8453
    assert arm.triangles.shape[0] == 16840


def test_c4a_additive_wandwork_circling_generates_four_siblings():
    from vifbench.families.wandwork import generate_test_case as generate_wandwork_case

    case = generate_wandwork_case(20000, "a1.b1.c4a.d5", split="heldout_scene", mission_type="circling")
    assert case.k == 4
    assert all(task.cell == Cell.parse("a1.b1.c4a.d5") for task in case.tasks)
    assert all(isinstance(task.instruction_spec.get("text"), str) and task.instruction_spec["text"] for task in case.tasks)

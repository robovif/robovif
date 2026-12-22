"""The policy frame transform matches each family's training export."""
from pathlib import Path

import numpy as np
import pytest

from vifbench.eval.policy_frames import (CENTER_CROP, FULL_FRAME_AREA, FULL_FRAME_BOX, policy_frame_224,
                                         training_frame_transform)


def _frame():
    # Left and right 64 columns red, the central 512 x 512 square green.
    frame = np.zeros((512, 640, 3), np.uint8)
    frame[:, :64, 0] = frame[:, -64:, 0] = 255
    frame[:, 64:-64, 1] = 255
    return frame


def test_center_crop_drops_the_side_bands():
    out = policy_frame_224("touch_in_order", _frame())
    assert out.shape == (224, 224, 3)
    assert out[..., 0].max() == 0 and out[..., 1].min() == 255


def test_jump_start_keeps_the_full_frame():
    assert training_frame_transform("jump_start") == FULL_FRAME_AREA
    out = policy_frame_224("jump_start", _frame())
    assert out.shape == (224, 224, 3)
    assert out[:, :20, 0].min() == 255 and out[:, -20:, 0].min() == 255


@pytest.mark.parametrize("family", ["bookcase_shelves", "box_modules", "desk_lamp", "paper_cut"])
def test_furniture_keeps_the_full_frame(family):
    assert training_frame_transform(family) == FULL_FRAME_AREA
    out = policy_frame_224(family, _frame())
    assert out[:, :20, 0].min() == 255 and out[:, -20:, 0].min() == 255


def test_native_224_frames_pass_through_and_unknown_families_refuse():
    frame = np.full((224, 224, 3), 7, np.uint8)
    assert np.array_equal(policy_frame_224("jump_start", frame), frame)
    assert np.array_equal(policy_frame_224("organize", frame), frame)
    with pytest.raises(KeyError):
        training_frame_transform("no_such_family")
    assert training_frame_transform("organize") == CENTER_CROP



def test_coloring_easy_uses_unified_center_crop(monkeypatch):
    """(v1.0 unified): both Coloring basic (coloring_easy) and Coloring advanced use center_crop."""
    monkeypatch.delenv("VIF_COLORING_LEVEL", raising=False)
    frame = _frame()
    expected = policy_frame_224("coloring", frame)
    assert training_frame_transform("coloring") == CENTER_CROP
    assert expected[..., 0].max() == 0
    for out in (policy_frame_224("coloring", frame, level="easy"), policy_frame_224("coloring_easy", frame)):
        assert np.array_equal(out, expected)
    assert training_frame_transform("coloring", "easy") == CENTER_CROP
    assert training_frame_transform("coloring_easy") == CENTER_CROP
    assert training_frame_transform("coloring", "hard") == CENTER_CROP


@pytest.mark.parametrize("value,expected", [("easy", CENTER_CROP), (" Easy ", CENTER_CROP), ("hard", CENTER_CROP),
                                            ("", CENTER_CROP)])
def test_coloring_level_variable_selects_the_view(monkeypatch, value, expected):
    monkeypatch.setenv("VIF_COLORING_LEVEL", value)
    assert training_frame_transform("coloring") == expected
    # An explicit level works uniformly; other families ignore the variable.
    assert training_frame_transform("coloring", "hard") == CENTER_CROP
    assert training_frame_transform("coloring", "easy") == CENTER_CROP
    for family in ("touch_in_order", "organize", "pour_manner", "block_build", "train_cargo"):
        assert training_frame_transform(family) == CENTER_CROP
    assert training_frame_transform("wandwork") == FULL_FRAME_BOX
    assert training_frame_transform("jump_start") == FULL_FRAME_AREA


@pytest.mark.parametrize("key,square", [("coloring/advanced", True), ("coloring/basic", True)])
def test_public_camera_renders_the_coloring_level_view(key, square):
    """The public camera hook supplies the unified square render size for both Coloring levels."""
    from vifbench.interface.camera import public_camera

    env = type("ColoringEnv", (), {"__module__": "vifbench.families.coloring.env"})()
    env.camera_width, env.camera_height = 640, 512
    env.native_render_size = (640, 512)
    public_camera(env, key)
    expected = (224, 224) if square else (640, 512)
    assert (env.camera_width, env.camera_height) == expected
    assert env.native_render_size == expected

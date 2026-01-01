"""Policy frames are rendered only when a policy reads them."""

from __future__ import annotations

import copy

import numpy as np

import vifbench.eval.runner as runner
from vifbench.envs.robot import LazyFrame


def _counting_renderer() -> tuple[list[int], object]:
    calls: list[int] = []

    def render() -> np.ndarray:
        calls.append(1)
        return np.full((4, 5, 3), len(calls), dtype=np.uint8)

    return calls, render


def test_lazy_frame_renders_once_on_first_access() -> None:
    calls, render = _counting_renderer()
    frame = LazyFrame(render)

    assert not frame.rendered
    assert calls == []

    array = np.asarray(frame)
    assert calls == [1]
    assert array.shape == (4, 5, 3)
    assert array.dtype == np.uint8
    assert not array.flags.writeable

    # Later accesses reuse the cached frame; shape/ndim/dtype do not re-render.
    np.testing.assert_array_equal(np.asarray(frame), array)
    assert frame.shape == (4, 5, 3) and frame.ndim == 3 and frame.dtype == np.uint8
    assert calls == [1]


def test_lazy_frame_survives_copies_and_freezing_without_rendering() -> None:
    calls, render = _counting_renderer()
    obs = {"image": LazyFrame(render), "state": np.zeros(9, dtype=np.float32)}

    copied = copy.deepcopy(obs)
    frozen = runner._freeze(obs)

    assert copied["image"] is obs["image"]
    assert frozen["image"] is obs["image"]
    assert calls == []

    # Reading through any alias renders exactly once for all of them.
    np.asarray(frozen["image"])
    assert calls == [1]
    assert copied["image"].rendered

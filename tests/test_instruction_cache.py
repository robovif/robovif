"""Unit tests for Tier A1 pre-rendered instruction .mp4 disk cache."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from vifbench.core.instruction import Instruction
from vifbench.eval import frozen_cases, runner
from vifbench.eval.instruction_cache import (
    CACHE_SCHEMA,
    INSTRUCTION_CACHE_DIR_ENV,
    cache_entry_dir,
    instruction_cache_key,
    load_cached_instruction,
    resolve_instruction_cache_dir,
    save_cached_instruction,
)
from vifbench.families.touch_in_order import generate_test_case as generate_touch_case


def _synthetic_video(seed: int, frames: int = 8, height: int = 64, width: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[..., 0] = np.linspace(20, 230, width, dtype=np.uint8)[None, :]
    base[..., 1] = np.linspace(30, 210, height, dtype=np.uint8)[:, None]
    base[..., 2] = int(rng.integers(40, 200))
    out = np.repeat(base[None], frames, axis=0)
    for t in range(frames):
        x = (t * 6) % max(1, width - 16)
        out[t, 12:32, x : x + 16] = rng.integers(0, 256, size=3, dtype=np.uint8)
    return out


def test_instruction_cache_roundtrip_bit_identical_mp4(tmp_path):
    case = generate_touch_case(10000, "a1.b1.c2.d2")
    video = _synthetic_video(7, frames=10, height=51, width=63)  # odd dimensions supported by libx264rgb
    meta = {
        "demo_fps": 20,
        "instruction_scene_uids": ["scene_a"],
        "nested": {"flag": True, "score": 1.25},
    }
    original = Instruction(videos=[video], images=[], text=None, meta=meta, c="c2_video")

    entry = save_cached_instruction(tmp_path, case, 0, original)
    assert entry == cache_entry_dir(tmp_path, case, 0)
    assert (entry / "video_0.mp4").is_file()
    assert (entry / "meta.json").is_file()

    record = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
    uid, idx, spec_hash = instruction_cache_key(case, 0)
    assert record["schema"] == CACHE_SCHEMA
    assert record["test_case_uid"] == uid
    assert record["task_idx"] == idx
    assert record["instruction_spec_hash"] == spec_hash

    loaded = load_cached_instruction(tmp_path, case, 0)
    assert loaded is not None
    assert loaded.c == original.c
    assert loaded.text == original.text
    assert loaded.meta == original.meta
    assert len(loaded.videos) == 1
    assert loaded.videos[0].dtype == np.uint8
    assert loaded.videos[0].shape == video.shape
    assert np.array_equal(loaded.videos[0], video)


def test_cache_key_separates_tasks_and_matches_frozen_cases(tmp_path):
    case = generate_touch_case(10000, "a1.b1.c2.d2")
    keys = [instruction_cache_key(case, idx) for idx in range(case.k)]
    assert len(set(keys)) == case.k

    frozen_path = tmp_path / "frozen.json"
    frozen_cases.write(
        frozen_path,
        frozen_cases.freeze(case, family="touch_in_order", split="train", seed=10000),
    )
    reloaded = frozen_cases.load(frozen_path)
    assert instruction_cache_key(reloaded, 1) == keys[1]
    assert frozen_cases.instruction_cache_path(tmp_path / "cache", reloaded, 1) == cache_entry_dir(
        tmp_path / "cache", case, 1
    )


def test_runner_materialize_uses_disk_cache_and_skips_oracle(tmp_path, monkeypatch):
    case = generate_touch_case(10000, "a1.b1.c2.d2")
    expected_video = _synthetic_video(42, frames=12, height=64, width=80)
    expected_meta = {"source": "spy_oracle", "frames": 12}
    calls: list[int] = []

    def fake_materialize(task):
        calls.append(1)
        return Instruction(
            videos=[expected_video.copy()],
            images=[],
            text=None,
            meta=dict(expected_meta),
            c=task.cell.c,
        )

    monkeypatch.setattr(
        runner,
        "_family_components",
        lambda _tc: (None, None, fake_materialize),
    )

    # First call: cache miss -> runs fake_materialize and populates disk cache.
    first = runner._materialize_one_instruction(
        case, 0, render=True, instruction_cache_dir=tmp_path
    )
    assert len(calls) == 1
    assert np.array_equal(first.videos[0], expected_video)
    assert first.meta == expected_meta

    # Second call via explicit arg: cache hit -> skips fake_materialize completely.
    def fail_materialize(_task):
        raise AssertionError("cache hit must skip oracle/rendering materialization")

    monkeypatch.setattr(
        runner,
        "_family_components",
        lambda _tc: (None, None, fail_materialize),
    )
    second = runner._materialize_one_instruction(
        case, 0, render=True, instruction_cache_dir=tmp_path
    )
    assert second.c == first.c
    assert second.text == first.text
    assert second.meta == first.meta
    assert np.array_equal(second.videos[0], first.videos[0])

    # Third call via VIFBENCH_INSTRUCTION_CACHE_DIR env var: also hits cache.
    monkeypatch.setenv(INSTRUCTION_CACHE_DIR_ENV, str(tmp_path))
    assert resolve_instruction_cache_dir(None) == tmp_path
    third = runner._materialize_one_instruction_timed(case, 0, render=True)
    assert third.c == first.c
    assert third.meta == first.meta
    assert np.array_equal(third.videos[0], first.videos[0])


def test_corrupt_cache_entry_recovers_via_rematerialization(tmp_path, monkeypatch):
    case = generate_touch_case(10000, "a1.b1.c2.d2")
    video = _synthetic_video(99, frames=6, height=48, width=64)
    calls = 0

    def fake_materialize(task):
        nonlocal calls
        calls += 1
        return Instruction(videos=[video.copy()], images=[], text=None, meta={"attempt": calls}, c=task.cell.c)

    monkeypatch.setattr(runner, "_family_components", lambda _tc: (None, None, fake_materialize))
    first = runner._materialize_one_instruction(case, 0, render=True, instruction_cache_dir=tmp_path)
    assert calls == 1

    # Corrupt the cached .mp4 file.
    entry = cache_entry_dir(tmp_path, case, 0)
    (entry / "video_0.mp4").write_bytes(b"corrupt-mp4-data")
    assert load_cached_instruction(tmp_path, case, 0) is None

    # Runner should transparently recover by re-materializing and rewriting valid cache.
    second = runner._materialize_one_instruction(case, 0, render=True, instruction_cache_dir=tmp_path)
    assert calls == 2
    assert second.meta == {"attempt": 2}
    assert np.array_equal(second.videos[0], first.videos[0])

    # Subsequent load now hits the repaired cache.
    repaired = load_cached_instruction(tmp_path, case, 0)
    assert repaired is not None
    assert repaired.meta == {"attempt": 2}
    assert np.array_equal(repaired.videos[0], video)


def test_cache_roundtrip_with_text_and_images(tmp_path):
    case = generate_touch_case(10000, "a1.b1.c3.d2")
    video = _synthetic_video(13, frames=4, height=32, width=32)
    image = video[0]
    original = Instruction(
        videos=[video],
        images=[image],
        text=case.tasks[0].instruction_spec["text"],
        meta={"kind": "c3"},
        c="c3_redundant",
    )
    save_cached_instruction(tmp_path, case, 0, original)
    loaded = load_cached_instruction(tmp_path, case, 0)
    assert loaded is not None
    assert loaded.c == "c3_redundant"
    assert loaded.text == original.text
    assert loaded.meta == original.meta
    assert np.array_equal(loaded.videos[0], video)
    assert np.array_equal(loaded.images[0], image)

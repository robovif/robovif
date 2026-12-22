"""Unit tests for pre-rendered instruction .mp4 disk cache."""

from __future__ import annotations

import json
import sys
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
    instruction_render_profile,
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


@pytest.mark.parametrize("legacy", [False, True])
def test_decoder_requests_frame_passthrough(monkeypatch, legacy):
    import subprocess
    from vifbench.eval import instruction_cache

    def run(cmd, **kwargs):
        if legacy and "-fps_mode" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr=b"Unrecognized option 'fps_mode'.")
        option, value = ("-vsync", "0") if legacy else ("-fps_mode", "passthrough")
        assert cmd[cmd.index(option) + 1] == value
        assert ("-fps_mode" if legacy else "-vsync") not in cmd
        return subprocess.CompletedProcess(cmd, 0, b"rgb", b"Parsed_showinfo_0 n: 0 s:1x1")

    monkeypatch.setattr(instruction_cache, "_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)
    assert instruction_cache._decode_mp4(Path("clip.mp4"), (1, 1, 1, 3)).tobytes() == b"rgb"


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


@pytest.fixture
def public_clip(monkeypatch):
    from vifbench.interface import camera, cases, suite

    case = generate_touch_case(10000, "a1.b1.c2.d2")
    key = "touch_in_order/object"
    frames = _synthetic_video(28, frames=2, height=224, width=224)
    materializations = []
    budget_checks = []
    monkeypatch.setattr(camera, "environment", lambda: None)
    monkeypatch.setattr(suite, "generate_case", lambda *args: case)

    def budget(case, index, *args, **kwargs):
        budget_checks.append(index)
        return 300, "fixture"

    def materialize(case, index, key):
        materializations.append(index)
        return Instruction(videos=[frames.copy()], c=case.tasks[index].cell.c)

    monkeypatch.setattr(runner, "_oracle_budget", budget)
    monkeypatch.setattr(camera, "materialize_live", materialize)
    return cases, case, key, frames, materializations, budget_checks


def test_public_generated_cache_reuses_policy_rgb_and_checks_budget(tmp_path, monkeypatch, public_clip):
    cases, case, key, frames, materializations, budget_checks = public_clip
    cache_dir = tmp_path / "cache"
    native = Instruction(videos=[frames ^ 0xff], c=case.tasks[0].cell.c)
    save_cached_instruction(cache_dir, case, 0, native)

    first = cases.generated_case(key, "train", 10000, "video", sibling=0, instruction_cache_dir=cache_dir)
    assert first.instruction_cache == {0: "miss"}
    second = cases.generated_case(key, "train", 10000, "video", sibling=0, instruction_cache_dir=cache_dir)
    assert second.instruction_cache == {0: "hit"}
    assert second.clip_sha256 == first.clip_sha256
    assert np.array_equal(second.clips[0], frames)
    assert materializations == [0]
    assert budget_checks == list(range(case.k)) * 2
    assert np.array_equal(load_cached_instruction(cache_dir, case, 0).videos[0], native.videos[0])

    fresh = cases.generated_case(key, "train", 10000, "video", sibling=0)
    assert fresh.instruction_cache == {0: "fresh"}
    assert materializations == [0, 0]

    def refused(*args, **kwargs):
        raise ValueError("budget receipt does not match")

    monkeypatch.setattr(runner, "_oracle_budget", refused)
    with pytest.raises(ValueError, match="budget receipt"):
        cases.generated_case(key, "train", 10000, "video", sibling=0, instruction_cache_dir=cache_dir)
    assert materializations == [0, 0]


def test_public_camera_disables_native_cache_even_with_env(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from vifbench.interface import camera

    case = generate_touch_case(10000, "a1.b1.c2.d2")
    frames = _synthetic_video(13, frames=2, height=224, width=224)
    monkeypatch.setenv(INSTRUCTION_CACHE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(camera, "policy_camera", lambda key: nullcontext())

    def materialize(test_case, index, *, render, instruction_cache_dir):
        assert render and index == 0 and test_case is case
        assert resolve_instruction_cache_dir(instruction_cache_dir) is None
        return Instruction(videos=[frames], c=case.tasks[0].cell.c)

    monkeypatch.setattr(runner, "_materialize_one_instruction_timed", materialize)
    result = camera.materialize_live(case, 0, "touch_in_order/object")
    assert np.array_equal(result.videos[0], frames)


@pytest.mark.parametrize("change", ["crop", "geometry", "subfamily", "backend", "import_supersample",
                                    "explicit_supersample", "render_contract", "mission"])
def test_cache_key_separates_render_profiles_and_task_identity(tmp_path, monkeypatch, change):
    from vifbench import render_contract
    from vifbench.envs import rendering
    import mujoco.gl_context

    case = generate_touch_case(10000, "a1.b1.c2.d2")
    video = _synthetic_video(13, frames=2, height=224, width=224)
    profile = {"mode": "public_policy", "subfamily": "touch_in_order/spatial", "crop": "center_crop",
               "video_hw": [224, 224], "supersample_for_explicit_camera_kwargs": 1}
    save_cached_instruction(tmp_path, case, 0, Instruction(videos=[video], c=case.tasks[0].cell.c),
                            profile=profile)
    assert load_cached_instruction(tmp_path, case, 0, profile=profile) is not None
    if change == "crop":
        profile["crop"] = "full_frame_box"
    elif change == "geometry":
        profile["video_hw"] = [112, 448]
    elif change == "subfamily":
        profile["subfamily"] = "touch_in_order/object"
    elif change == "backend":
        monkeypatch.setattr(mujoco.gl_context, "_MUJOCO_GL", "different-at-import")
    elif change == "import_supersample":
        monkeypatch.setattr(rendering, "DEFAULT_SUPERSAMPLE", rendering.DEFAULT_SUPERSAMPLE + 1)
    elif change == "explicit_supersample":
        profile["supersample_for_explicit_camera_kwargs"] = 2
    elif change == "render_contract":
        from vifbench.eval.instruction_cache import _render_sources

        try:
            with monkeypatch.context() as patch:
                patch.setitem(render_contract.RENDER_CONTRACT_VERSION, "shared", 9000)
                _render_sources.cache_clear()
                assert load_cached_instruction(tmp_path, case, 0, profile=profile) is None
        finally:
            _render_sources.cache_clear()
        return
    else:
        case.tasks[0].mission["cache_test"] = "changed"
    assert load_cached_instruction(tmp_path, case, 0, profile=profile) is None


def test_cache_key_stable_across_robosuite_import_and_detects_gl_mismatch(monkeypatch):
    from types import SimpleNamespace

    case = generate_touch_case(10000, "a1.b1.c2.d2")
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.delitem(sys.modules, "robosuite.utils.binding_utils", raising=False)
    key_before = instruction_cache_key(case, 0)

    monkeypatch.setitem(sys.modules, "robosuite.utils.binding_utils", SimpleNamespace(_MUJOCO_GL="osmesa"))
    assert instruction_cache_key(case, 0) == key_before

    monkeypatch.setitem(sys.modules, "robosuite.utils.binding_utils", SimpleNamespace(_MUJOCO_GL="egl"))
    assert instruction_cache_key(case, 0) != key_before


def test_cache_key_ignores_cv2_ld_library_path_injection(monkeypatch):
    case = generate_touch_case(10000, "a1.b1.c2.d2")

    # Unset LD_LIBRARY_PATH vs cv2-injected empty-tail entry must produce identical key.
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    k_unset = instruction_cache_key(case, 0)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/venv/lib/python3.10/site-packages/cv2/../../lib64:")
    assert instruction_cache_key(case, 0) == k_unset

    # Real LD_LIBRARY_PATH vs cv2-prefixed real LD_LIBRARY_PATH must produce identical key.
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/mesa:/opt/gl:")
    k_real = instruction_cache_key(case, 0)
    assert k_real != k_unset
    monkeypatch.setenv("LD_LIBRARY_PATH", "/venv/lib/python3.10/site-packages/cv2/../../lib64:/opt/mesa:/opt/gl:")
    assert instruction_cache_key(case, 0) == k_real

    # Different real library directory must still separate the cache key.
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/mesa-other:/opt/gl")
    assert instruction_cache_key(case, 0) != k_real


def test_instruction_render_profile_contextvar_isolates_native_cache(tmp_path):
    case = generate_touch_case(10000, "a1.b1.c2.d2")
    video = _synthetic_video(19, frames=2, height=64, width=80)
    k_native = instruction_cache_key(case, 0)
    with instruction_render_profile("policy:center_crop", (224, 224)):
        k_crop = instruction_cache_key(case, 0)
    with instruction_render_profile("policy:full_frame_box", "native"):
        k_box = instruction_cache_key(case, 0)
    assert len({k_native, k_crop, k_box}) == 3

    save_cached_instruction(tmp_path, case, 0, Instruction(videos=[video], c="c2_video"))
    assert load_cached_instruction(tmp_path, case, 0) is not None
    with instruction_render_profile("policy:center_crop", (224, 224)):
        assert load_cached_instruction(tmp_path, case, 0) is None
        # Explicit profile takes precedence over the ContextVar.
        explicit = {"mode": "public_policy", "video_hw": [224, 224]}
        k_inside = instruction_cache_key(case, 0, profile=explicit)
    assert k_inside == instruction_cache_key(case, 0, profile=explicit)


@pytest.mark.parametrize("damage", ["wrong_rgb", "wrong_geometry", "extra_frame", "missing_frame",
                                    "old_schema", "missing_media", "partial_metadata"])
def test_public_cache_recomputes_invalid_entries(tmp_path, public_clip, damage):
    from vifbench.eval.instruction_cache import _encode_mp4, _record_sha256

    cases, _, key, frames, materializations, _ = public_clip

    def generate():
        return cases.generated_case(key, "train", 10000, "video", sibling=0, instruction_cache_dir=tmp_path)

    generate()
    metadata, = tmp_path.glob("*/meta.json")
    media = metadata.with_name("video_0.mp4")
    if damage == "wrong_rgb":
        _encode_mp4(frames ^ 0xff, media)
    elif damage == "wrong_geometry":
        _encode_mp4(frames.reshape(2, 112, 448, 3), media)
    elif damage == "extra_frame":
        _encode_mp4(np.concatenate([frames, frames[:1]]), media)
    elif damage == "missing_frame":
        _encode_mp4(frames[:-1], media)
    elif damage == "old_schema":
        record = json.loads(metadata.read_text())
        record.pop("record_sha256")
        record["schema"] = "vifbench.instruction_cache.v1"
        record["record_sha256"] = _record_sha256(record)
        metadata.write_text(json.dumps(record))
    elif damage == "missing_media":
        media.unlink()
    else:
        metadata.write_text('{"schema"')
    repaired = generate()
    assert repaired.instruction_cache == {0: "miss"}
    assert np.array_equal(repaired.clips[0], frames)
    assert materializations == [0, 0]
    assert generate().instruction_cache == {0: "hit"}


def test_public_cache_read_only_hit_and_miss(tmp_path, monkeypatch, public_clip):
    cases, _, key, frames, materializations, _ = public_clip

    def generate(index):
        return cases.generated_case(key, "train", 10000, "video", sibling=index, instruction_cache_dir=tmp_path)

    assert generate(0).instruction_cache == {0: "miss"}
    original_open = Path.open

    def read_only(path, mode="r", *args, **kwargs):
        if tmp_path in path.parents and mode != "r":
            raise PermissionError("read-only cache")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only)
    assert generate(0).instruction_cache == {0: "hit"}
    second = generate(1)
    assert second.instruction_cache == {1: "miss_unstored"}
    assert np.array_equal(second.clips[1], frames)
    assert materializations == [0, 1]


def test_public_cache_workers_share_one_materialization(tmp_path, monkeypatch, public_clip):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    from vifbench.eval import instruction_cache

    _, case, _, frames, _, _ = public_clip
    profile = {"mode": "public_policy", "video_hw": [224, 224]}
    original_load = instruction_cache._load_entry
    ready = Event()
    start = Barrier(2, action=ready.set)

    def load(*args):
        # Force both workers to observe the cold entry before either can lock it.
        result = original_load(*args)
        if not ready.is_set():
            start.wait(timeout=10)
        return result

    monkeypatch.setattr(instruction_cache, "_load_entry", load)
    calls = []

    def materialize():
        calls.append(1)
        return Instruction(videos=[frames.copy()], c=case.tasks[0].cell.c)

    def reuse():
        return instruction_cache.reuse_policy_instruction(tmp_path, case, 0, profile, materialize)

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(reuse), workers.submit(reuse)]
        loaded = [future.result(timeout=20) for future in futures]
    assert sorted(status for _, status in loaded) == ["hit", "miss"]
    assert calls == [1]
    assert all(np.array_equal(instruction.videos[0], frames) for instruction, _ in loaded)

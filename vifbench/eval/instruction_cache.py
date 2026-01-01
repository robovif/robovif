"""Content-addressed disk cache for materialized instruction videos (.mp4) and metadata.

Tier A1 optimization (100% v1.0-safe):
- Keyed by ``(test_case_uid, task_idx, instruction_spec_hash)``.
- Stores each instruction video as a lossless RGB H.264 ``.mp4`` (``libx264rgb``,
  ``crf=0``, ``preset=ultrafast``, ``pix_fmt=rgb24``) so decoded frames are
  bit-identical to the live render while achieving ~50-100x storage reduction
  and ~0.3-1.3 s load time. Also transparently decodes externally pre-rendered
  standard H.264 ``.mp4`` files stored in the same entry layout.
- All file writes are atomic (same-directory temp file + ``os.replace``), with
  ``meta.json`` committed last so concurrent multi-worker runs never observe
  partially written entries.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from vifbench.core.instruction import Instruction
from vifbench.core.scene import canonical_json
from vifbench.core.test_case import TestCase

INSTRUCTION_CACHE_DIR_ENV = "VIFBENCH_INSTRUCTION_CACHE_DIR"
CACHE_SCHEMA = "vifbench.instruction_cache.v1"
DEFAULT_FPS = 20


def resolve_instruction_cache_dir(
    cache_dir: str | Path | None = None,
) -> Path | None:
    """Resolve the active instruction cache directory from explicit arg or env."""
    if cache_dir is not None:
        text = str(cache_dir).strip()
        return Path(text) if text else None
    env_value = os.environ.get(INSTRUCTION_CACHE_DIR_ENV, "").strip()
    return Path(env_value) if env_value else None


def _family_name_for_case(test_case: TestCase) -> str:
    return str(test_case.tasks[0].mission.get("family", "touch_in_order"))


def instruction_cache_key(test_case: TestCase, task_idx: int) -> tuple[str, int, str]:
    """Return the stable cache key ``(test_case_uid, task_idx, instruction_spec_hash)``."""
    task = test_case.tasks[task_idx]
    spec_payload = canonical_json(
        {
            "family": _family_name_for_case(test_case),
            "c": task.cell.c,
            "a": task.cell.a,
            "instruction_spec": task.instruction_spec,
        }
    )
    spec_hash = hashlib.sha256(spec_payload.encode("utf-8")).hexdigest()[:24]
    return str(test_case.uid), int(task_idx), spec_hash


def cache_entry_dir(
    cache_dir: str | Path,
    test_case: TestCase,
    task_idx: int,
) -> Path:
    """Return the directory path for one cached instruction entry."""
    uid, idx, spec_hash = instruction_cache_key(test_case, task_idx)
    return Path(cache_dir) / f"{uid}_t{idx}_{spec_hash}"


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _atomic_tmp_path(target: Path) -> Path:
    return target.parent / f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}"


def _encode_mp4(frames: np.ndarray, path: Path, *, fps: int = DEFAULT_FPS) -> None:
    array = np.ascontiguousarray(frames, dtype=np.uint8)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"expected THW3 uint8 video array, got {array.shape} {array.dtype}")
    t_len, height, width, _ = array.shape
    if t_len == 0:
        return
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary is required to write .mp4 instruction cache entries")
    tmp = _atomic_tmp_path(path)
    # Use .mp4 suffix on temp name so ffmpeg selects the mp4 muxer automatically.
    tmp_mp4 = tmp.with_suffix(".mp4")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "rgb24",
        "-g",
        str(int(fps)),
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None
    try:
        proc.stdin.write(array.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg failed encoding {path} (rc={rc}): {stderr.decode('utf-8', errors='replace').strip()}"
            )
        os.replace(tmp_mp4, path)
    except Exception:
        try:
            tmp_mp4.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _decode_mp4(path: Path, expected_shape: tuple[int, int, int, int]) -> np.ndarray:
    t_len, height, width, channels = expected_shape
    if channels != 3:
        raise ValueError(f"expected 3-channel video shape, got {expected_shape}")
    if t_len == 0:
        return np.empty(expected_shape, dtype=np.uint8)
    expected_bytes = int(t_len) * int(height) * int(width) * 3
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is not None:
        cmd = [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        raw = proc.stdout.read()
        proc.stdout.close()
        stderr = proc.stderr.read()
        proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg failed decoding {path} (rc={rc}): {stderr.decode('utf-8', errors='replace').strip()}"
            )
        if len(raw) != expected_bytes:
            raise ValueError(
                f"decoded byte count mismatch for {path}: got {len(raw)}, expected {expected_bytes} ({expected_shape})"
            )
        return np.frombuffer(raw, dtype=np.uint8).reshape(expected_shape).copy()

    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr[:, :, ::-1].copy())
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    out = np.stack(frames, axis=0)
    if tuple(out.shape) != expected_shape:
        raise ValueError(f"decoded shape mismatch for {path}: got {out.shape}, expected {expected_shape}")
    return np.ascontiguousarray(out, dtype=np.uint8)


def _save_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    array = np.ascontiguousarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HW3 uint8 image array, got {array.shape} {array.dtype}")
    tmp = _atomic_tmp_path(path).with_suffix(".png")
    try:
        Image.fromarray(array).save(tmp, format="PNG")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_png(path: Path, expected_shape: tuple[int, int, int]) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as img:
        array = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    if tuple(array.shape) != expected_shape:
        raise ValueError(f"decoded image shape mismatch for {path}: got {array.shape}, expected {expected_shape}")
    return array


def load_cached_instruction(
    cache_dir: str | Path,
    test_case: TestCase,
    task_idx: int,
) -> Instruction | None:
    """Load a cached ``Instruction`` if present and key-verified, else ``None``."""
    uid, idx, spec_hash = instruction_cache_key(test_case, task_idx)
    entry = Path(cache_dir) / f"{uid}_t{idx}_{spec_hash}"
    meta_path = entry / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        record = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            return None
        if record.get("schema") != CACHE_SCHEMA:
            return None
        if (
            record.get("test_case_uid") != uid
            or record.get("task_idx") != idx
            or record.get("instruction_spec_hash") != spec_hash
        ):
            return None
        videos: list[np.ndarray] = []
        for item in record.get("videos", []):
            shape = tuple(int(v) for v in item["shape"])
            if len(shape) != 4:
                return None
            if shape[0] == 0:
                videos.append(np.empty(shape, dtype=np.uint8))
            else:
                video_path = entry / str(item["file"])
                if not video_path.is_file():
                    return None
                videos.append(_decode_mp4(video_path, shape))
        images: list[np.ndarray] = []
        for item in record.get("images", []):
            shape = tuple(int(v) for v in item["shape"])
            if len(shape) != 3:
                return None
            image_path = entry / str(item["file"])
            if not image_path.is_file():
                return None
            images.append(_load_png(image_path, shape))
        return Instruction(
            videos=videos,
            images=images,
            text=record.get("text"),
            meta=copy.deepcopy(record.get("meta", {})),
            c=record.get("c"),
        )
    except Exception:
        return None


def save_cached_instruction(
    cache_dir: str | Path,
    test_case: TestCase,
    task_idx: int,
    instruction: Instruction,
    *,
    fps: int = DEFAULT_FPS,
) -> Path:
    """Atomically write an ``Instruction`` (``.mp4`` videos + ``meta.json``) into the cache."""
    uid, idx, spec_hash = instruction_cache_key(test_case, task_idx)
    entry = Path(cache_dir) / f"{uid}_t{idx}_{spec_hash}"
    entry.mkdir(parents=True, exist_ok=True)

    video_entries: list[dict[str, Any]] = []
    for i, video in enumerate(instruction.videos):
        arr = np.ascontiguousarray(video, dtype=np.uint8)
        filename = f"video_{i}.mp4"
        if arr.shape[0] > 0:
            _encode_mp4(arr, entry / filename, fps=fps)
        video_entries.append(
            {
                "file": filename,
                "shape": [int(dim) for dim in arr.shape],
                "codec": "libx264rgb",
                "fps": int(fps),
            }
        )

    image_entries: list[dict[str, Any]] = []
    for i, image in enumerate(instruction.images):
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        filename = f"image_{i}.png"
        _save_png(arr, entry / filename)
        image_entries.append(
            {
                "file": filename,
                "shape": [int(dim) for dim in arr.shape],
            }
        )

    record = {
        "schema": CACHE_SCHEMA,
        "test_case_uid": uid,
        "task_idx": idx,
        "instruction_spec_hash": spec_hash,
        "c": instruction.c,
        "text": instruction.text,
        "meta": copy.deepcopy(instruction.meta),
        "videos": video_entries,
        "images": image_entries,
    }
    meta_path = entry / "meta.json"
    tmp_meta = _atomic_tmp_path(meta_path)
    try:
        tmp_meta.write_text(
            json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_meta, meta_path)
    except Exception:
        try:
            tmp_meta.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return entry


__all__ = [
    "CACHE_SCHEMA",
    "DEFAULT_FPS",
    "INSTRUCTION_CACHE_DIR_ENV",
    "cache_entry_dir",
    "instruction_cache_key",
    "load_cached_instruction",
    "resolve_instruction_cache_dir",
    "save_cached_instruction",
]

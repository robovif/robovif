"""Lossless instruction cache bound to case content and the render profile."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import shutil
import subprocess
import socket
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vifbench.core.instruction import Instruction
from vifbench.core.scene import canonical_json
from vifbench.core.test_case import TestCase

INSTRUCTION_CACHE_DIR_ENV = "VIFBENCH_INSTRUCTION_CACHE_DIR"
CACHE_SCHEMA = "vifbench.instruction_cache.v2"
_LOG = logging.getLogger(__name__)
DEFAULT_FPS = 20

_ACTIVE_RENDER_PROFILE: ContextVar[tuple[str, Any] | None] = ContextVar(
    "vifbench_instruction_render_profile", default=None
)


@contextmanager
def instruction_render_profile(
    render_profile: str,
    render_size: tuple[int, int] | list[int] | str = "native",
):
    """Bind the active materialization profile and render size for disk-cache keys."""
    normalized_size: Any = (
        [int(render_size[0]), int(render_size[1])]
        if isinstance(render_size, (tuple, list)) and len(render_size) == 2
        else str(render_size)
    )
    token = _ACTIVE_RENDER_PROFILE.set((str(render_profile), normalized_size))
    try:
        yield
    finally:
        _ACTIVE_RENDER_PROFILE.reset(token)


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


@lru_cache(maxsize=None)
def _render_sources(family: str, policy_view: bool) -> dict[str, Any]:
    from vifbench.render_contract import ROOT, RENDER_CONTRACT_VERSION, files_sha256

    keys = ["shared", family] if family in RENDER_CONTRACT_VERSION else ["shared"]
    sources = {key: [RENDER_CONTRACT_VERSION[key], files_sha256(ROOT, key)] for key in keys}
    sources["objects"] = _object_asset_digest()
    if policy_view:
        for name in ("interface/camera.py", "interface/suite.py", "eval/policy_frames.py"):
            sources[name] = hashlib.sha256((ROOT / "vifbench" / name).read_bytes()).hexdigest()
    return sources


@lru_cache(maxsize=1)
def _object_asset_digest() -> str:
    from vifbench.render_contract import ROOT, files_sha256

    files = {"objects": {"include": ("assets/objects/**",), "exclude": ()}}
    return files_sha256(ROOT, "objects", files)


@lru_cache(maxsize=1)
def _runtime_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("vifbench", "mujoco", "robosuite", "numpy", "scipy", "Pillow",
                 "opencv-python-headless", "PyOpenGL", "mink", "toppra", "quadprog", "qpsolvers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _normalized_ld_library_path(value: str | None) -> str | None:
    if not value:
        return None
    # Importing cv2 prepends ``<site-packages>/cv2/../../lib64:`` to
    # os.environ["LD_LIBRARY_PATH"] (for subprocesses only; glibc ld.so ignores
    # post-startup edits). Strip cv2-injected entries so cache keys stay
    # invariant before and after cv2/robosuite import across worker counts.
    parts = [
        part for part in value.split(os.pathsep)
        if part and f"{os.sep}cv2{os.sep}.." not in part
    ]
    return os.pathsep.join(parts) if parts else None


def _render_settings() -> dict[str, Any]:
    # Inspect already imported modules. Importing render modules here could bind
    # their defaults before the caller has applied its environment.
    rendering = sys.modules.get("vifbench.envs.rendering")
    gl_context = sys.modules.get("mujoco.gl_context")
    robosuite_bindings = sys.modules.get("robosuite.utils.binding_utils")
    configured_gl = os.environ.get("MUJOCO_GL", "").strip().lower()
    font = os.environ.get("VIF_CJK_FONT")
    env = {name: value for name, value in os.environ.items()
           if name.startswith(("VIF_", "MUJOCO_", "MESA_", "GALLIUM_", "LIBGL_", "__GL", "__EGL"))
           or name in ("PYOPENGL_PLATFORM", "EGL_PLATFORM", "NVIDIA_VISIBLE_DEVICES",
                       "CUDA_VISIBLE_DEVICES", "LP_NUM_THREADS", "OPENBLAS_CORETYPE",
                       "NPY_DISABLE_CPU_FEATURES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                       "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    ld_library_path = _normalized_ld_library_path(os.environ.get("LD_LIBRARY_PATH"))
    if ld_library_path is not None:
        env["LD_LIBRARY_PATH"] = ld_library_path
    settings = {
        "supersample_default": str(getattr(rendering, "DEFAULT_SUPERSAMPLE",
                                          os.environ.get("VIF_SUPERSAMPLE", "2"))),
        "mujoco_gl_at_import": getattr(gl_context, "_MUJOCO_GL", configured_gl),
        "robosuite_gl_at_import": getattr(robosuite_bindings, "_MUJOCO_GL", configured_gl),
        "host": socket.gethostname(),
        "python": sys.version,
        "env": env,
    }
    if font and Path(font).is_file():
        settings["font_sha256"] = hashlib.sha256(Path(font).read_bytes()).hexdigest()
    return settings


def _effective_view(profile: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
    if profile is not None:
        return profile, True
    active = _ACTIVE_RENDER_PROFILE.get()
    if active is None:
        return {"mode": "native"}, False
    render_profile, render_size = active
    return {"mode": render_profile, "render_size": render_size}, True


def instruction_cache_key(
    test_case: TestCase, task_idx: int, *, profile: dict[str, Any] | None = None,
) -> tuple[str, int, str]:
    """Bind the entry to the complete case, sibling and materialization profile."""
    case_sha256 = hashlib.sha256(test_case.canonical_json().encode("utf-8")).hexdigest()
    family = _family_name_for_case(test_case)
    view, policy_view = _effective_view(profile)
    payload = canonical_json({
        "schema": CACHE_SCHEMA,
        "case_sha256": case_sha256,
        "task_idx": task_idx,
        "family": family,
        "view": view,
        "render_sources": _render_sources(family, policy_view),
        "render_settings": _render_settings(),
        "packages": _runtime_versions(),
    })
    return case_sha256[:16], int(task_idx), hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_entry_dir(
    cache_dir: str | Path, test_case: TestCase, task_idx: int, *,
    profile: dict[str, Any] | None = None,
) -> Path:
    """Return the directory path for one cached instruction entry."""
    uid, idx, spec_hash = instruction_cache_key(test_case, task_idx, profile=profile)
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
    return target.with_name(f".{target.stem}.{uuid.uuid4().hex}{target.suffix}")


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
    tmp_mp4 = _atomic_tmp_path(path)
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
    try:
        subprocess.run(cmd, input=memoryview(array), stderr=subprocess.PIPE, check=True)
        os.replace(tmp_mp4, path)
    finally:
        tmp_mp4.unlink(missing_ok=True)


def _decode_mp4(path: Path, expected_shape: tuple[int, ...]) -> np.ndarray:
    t_len, height, width, _ = expected_shape
    ffmpeg = _ffmpeg_exe()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to read instruction cache videos")

    def decode(option: str, value: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [ffmpeg, "-nostdin", "-loglevel", "info", "-xerror", "-noautorotate", "-i", str(path),
             "-map", "0:v:0", "-vf", "showinfo", option, value, "-frames:v", str(t_len + 1),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True,
        )

    # Preserve every frame. FFmpeg 9 removed -vsync, older builds lack -fps_mode.
    try:
        decoded = decode("-fps_mode", "passthrough")
    except subprocess.CalledProcessError as exc:
        if b"Unrecognized option 'fps_mode'" not in exc.stderr:
            raise
        decoded = decode("-vsync", "0")

    sizes = re.findall(rb"Parsed_showinfo[^\r\n]*\bn:\s*\d+[^\r\n]*\bs:(\d+x\d+)", decoded.stderr)
    if sizes != [f"{width}x{height}".encode()] * t_len or len(decoded.stdout) != t_len * height * width * 3:
        raise ValueError("decoded video shape differs from cache metadata")
    return np.frombuffer(decoded.stdout, dtype=np.uint8).reshape(expected_shape).copy()


def _save_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    array = np.ascontiguousarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HW3 uint8 image array, got {array.shape} {array.dtype}")
    tmp = _atomic_tmp_path(path)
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


def _rgb_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _record_sha256(record: dict) -> str:
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


def _load_entry(entry: Path, c: str, profile: dict[str, Any] | None) -> Instruction | None:
    try:
        record = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
        digest = record.pop("record_sha256")
        if (_record_sha256(record) != digest or record["schema"] != CACHE_SCHEMA
                or record["entry"] != entry.name or record["c"] != c):
            return None
        if not isinstance(record["videos"], list) or not isinstance(record["images"], list):
            return None
        if profile is not None and (len(record["videos"]) != 1 or record["images"] or record["text"] is not None):
            return None

        def read_media(items, prefix, suffix, ndim, decode):
            media = []
            for index, item in enumerate(items):
                shape = tuple(item["shape"])
                if (len(shape) != ndim or shape[-1] != 3
                        or any(type(dim) is not int or dim < 1 for dim in shape)):
                    raise ValueError("invalid cache media shape")
                if profile is not None and shape[1:3] != tuple(profile["video_hw"]):
                    raise ValueError("incorrect policy frame size")
                filename = f"{prefix}_{index}.{suffix}"
                if item["file"] != filename:
                    raise ValueError("invalid cache media filename")
                frames = decode(entry / filename, shape)
                if _rgb_sha256(frames) != item["rgb_sha256"]:
                    raise ValueError("cached RGB digest differs from source")
                media.append(frames)
            return media

        return Instruction(
            videos=read_media(record["videos"], "video", "mp4", 4, _decode_mp4),
            images=read_media(record["images"], "image", "png", 3, _load_png),
            text=record["text"], meta=record["meta"], c=record["c"],
        )
    except Exception:
        # Cache files are optional and may be absent, incomplete or undecodable.
        return None


def load_cached_instruction(
    cache_dir: str | Path, test_case: TestCase, task_idx: int, *,
    profile: dict[str, Any] | None = None,
) -> Instruction | None:
    """Load an instruction only if the entry and its decoded RGB match."""
    entry = cache_entry_dir(cache_dir, test_case, task_idx, profile=profile)
    return _load_entry(entry, test_case.tasks[task_idx].cell.c, profile)


def _save_entry(entry: Path, instruction: Instruction, fps: int) -> None:
    entry.mkdir(parents=True, exist_ok=True)

    def write_media(arrays, prefix, suffix, encode):
        media = []
        for index, array in enumerate(arrays):
            filename = f"{prefix}_{index}.{suffix}"
            encode(array, entry / filename)
            media.append({"file": filename, "shape": list(array.shape), "rgb_sha256": _rgb_sha256(array)})
        return media

    uid, idx, spec_hash = entry.name.split("_")
    record = {
        "schema": CACHE_SCHEMA,
        "entry": entry.name,
        "test_case_uid": uid,
        "task_idx": int(idx[1:]),
        "instruction_spec_hash": spec_hash,
        "c": instruction.c,
        "text": instruction.text,
        "meta": instruction.meta,
        "videos": write_media(instruction.videos, "video", "mp4",
                              lambda array, path: _encode_mp4(array, path, fps=fps)),
        "images": write_media(instruction.images, "image", "png", _save_png),
    }
    record["record_sha256"] = _record_sha256(record)
    # A reader racing a replacement accepts the entry only if every decoded
    # file matches the metadata snapshot it read.
    target = entry / "meta.json"
    temporary = _atomic_tmp_path(target)
    try:
        temporary.write_text(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def save_cached_instruction(
    cache_dir: str | Path, test_case: TestCase, task_idx: int, instruction: Instruction, *,
    fps: int = DEFAULT_FPS, profile: dict[str, Any] | None = None,
) -> Path:
    """Write lossless media, publishing the metadata last."""
    entry = cache_entry_dir(cache_dir, test_case, task_idx, profile=profile)
    _save_entry(entry, instruction, fps)
    return entry


def reuse_policy_instruction(
    cache_dir: Path, test_case: TestCase, task_idx: int, profile: dict[str, Any],
    materialize: Callable[[], Instruction],
) -> tuple[Instruction, str]:
    """Load a public clip or let one worker materialize a missing entry."""
    import fcntl

    entry = cache_entry_dir(cache_dir, test_case, task_idx, profile=profile)
    c = test_case.tasks[task_idx].cell.c
    cached = _load_entry(entry, c, profile)
    if cached is not None:
        return cached, "hit"

    try:
        entry.mkdir(parents=True, exist_ok=True)
        lock = (entry / ".lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError:
            lock.close()
            raise
    except OSError as exc:
        _LOG.warning("Instruction cache unavailable at %s: %s", entry, exc)
        return materialize(), "miss_unstored"

    with lock:
        cached = _load_entry(entry, c, profile)
        if cached is not None:
            return cached, "hit"
        instruction = materialize()
        try:
            _save_entry(entry, instruction, DEFAULT_FPS)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            _LOG.warning("Instruction cache write failed at %s: %s", entry, exc)
            return instruction, "miss_unstored"
        return instruction, "miss"


__all__ = [
    "CACHE_SCHEMA",
    "DEFAULT_FPS",
    "INSTRUCTION_CACHE_DIR_ENV",
    "cache_entry_dir",
    "instruction_cache_key",
    "instruction_render_profile",
    "load_cached_instruction",
    "resolve_instruction_cache_dir",
    "reuse_policy_instruction",
    "save_cached_instruction",
]

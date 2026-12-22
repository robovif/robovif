"""Evidence rules shared by the audit entry points.

Three things the audits must never do: count a instruction that violates the
native modality contract or carries no real media as a render pass (the
runner substitutes a 1x1x1x3 placeholder video for non-pixel policies, and a
materializer can return an empty list); write results into an output tree
that already holds results (there is no resume or merge; a run is one fresh
directory); and describe a run as bound to a source/runtime configuration
that was not actually recorded. ``media_evidence`` applies ``Instruction.validate``
plus renderer-size checks; ``runtime_binding`` freezes the source tree
(families, envs, core, eval, scripts, vendored assets), the effective render and
calibration settings, and the runtime; ``require_fresh_output`` /
``write_binding`` / ``finalize_binding`` give a run an atomic boundary.

What the binding does NOT cover is listed in its ``limitations`` field: compiled
libraries (MuJoCo, OSMesa, robosuite) are bound by version string only, files
outside the listed repository directories are not hashed, and the cloth
calibration cache is recorded (listing + hashes) but not frozen, because a run
may legitimately populate it.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from vifbench.core.axes import (
    Cell,
    c1_text,
    c2_video,
    c3_redundant,
    c4a_additive,
    c4b_disambiguating,
    c4c_corrective,
)
from vifbench.core.instruction import Instruction

# Smallest frame that is accepted as a rendered image. The runner's
# non-pixel placeholder is 1x1; every family renderer declares far larger frames.
MIN_FRAME_EDGE = 8

BINDING_FILE = "run_manifest.json"
BINDING_SCHEMA = "vifbench.audit_run_binding.v2"

# Repository directories whose every file (tracked or untracked, not
# git-ignored) is content-hashed into the binding.
BOUND_DIRECTORIES = ("vifbench", "scripts", "assets", "assetgen")

# Modality contract mirrored from vifbench.core.instruction.Instruction.validate.
MODALITY_CONTRACT = {
    c1_text: {"text": "required", "video": "forbidden", "image": "forbidden"},
    c2_video: {"text": "forbidden", "video": "required", "image": "optional"},
    c3_redundant: {"text": "required", "video": "required", "image": "optional"},
    c4a_additive: {"text": "required", "video": "required", "image": "forbidden"},
    c4b_disambiguating: {"text": "required", "video": "required", "image": "optional"},
    c4c_corrective: {"text": "required", "video": "required", "image": "optional"},
}


def _video_record(video: Any) -> tuple[dict[str, Any], str | None]:
    if not isinstance(video, np.ndarray):
        return {"type": type(video).__name__}, "video is not a numpy array"
    record: dict[str, Any] = {"shape": [int(v) for v in video.shape], "dtype": str(video.dtype)}
    if video.dtype != np.uint8:
        return record, "video dtype is not uint8"
    if video.ndim != 4 or video.shape[-1] != 3:
        return record, "video is not a (frames, height, width, 3) array"
    frames, height, width = video.shape[:3]
    if frames < 1:
        return record, "video has no frames"
    if height < MIN_FRAME_EDGE or width < MIN_FRAME_EDGE:
        return record, f"video frame {height}x{width} is a placeholder, not a render"
    record["sha256"] = hashlib.sha256(np.ascontiguousarray(video).tobytes()).hexdigest()
    return record, None


def _image_record(image: Any) -> tuple[dict[str, Any], str | None]:
    if not isinstance(image, np.ndarray):
        return {"type": type(image).__name__}, "image is not a numpy array"
    record: dict[str, Any] = {"shape": [int(v) for v in image.shape], "dtype": str(image.dtype)}
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        return record, "image is not a (height, width, 3) uint8 array"
    if image.shape[0] < MIN_FRAME_EDGE or image.shape[1] < MIN_FRAME_EDGE:
        return record, "image is a placeholder, not a render"
    record["sha256"] = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
    return record, None


def media_evidence(instruction: Any, cell: Cell | str) -> dict[str, Any]:
    """Validate what a materializer returned against the task's modality.

    The modality contract is the native one (``Instruction.validate``): c1 needs
    text and forbids media; c2 forbids text; c3/c4b/c4c need text and video;
    c4a needs text and video and forbids images. Every video/image must
    be a real render (uint8, renderer-sized, not the runner's placeholder).
    ``video_required`` False (c1) is stated with a reason and is distinct from
    a video being unavailable.
    """

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    contract = MODALITY_CONTRACT[parsed.c]
    evidence: dict[str, Any] = {
        "cell": parsed.format(),
        "modality": parsed.c,
        "contract": dict(contract),
        "video_required": contract["video"] == "required",
        "image_required": contract["image"] == "required",
        "text_required": contract["text"] == "required",
        "text_forbidden": contract["text"] == "forbidden",
        "native_instruction": isinstance(instruction, Instruction),
        "text_present": False,
        "videos": [],
        "images": [],
    }
    if not evidence["video_required"]:
        evidence["video_not_required_reason"] = "c1 text-only instruction; no instruction video is defined"
    if instruction is None:
        return {**evidence, "ok": False, "reasons": ["materializer returned no instruction"]}
    if not isinstance(instruction, Instruction):
        return {**evidence, "ok": False, "reasons": [f"materializer returned {type(instruction).__name__}, not a native Instruction"]}
    reasons: list[str] = []
    try:
        instruction.validate(parsed.c)
    except (ValueError, TypeError) as exc:
        reasons.append(f"instruction contract: {exc}")
    text = instruction.text
    evidence["text_present"] = isinstance(text, str) and bool(text.strip())
    for video in instruction.videos:
        record, problem = _video_record(video)
        evidence["videos"].append(record)
        if problem:
            reasons.append(problem)
    for image in instruction.images:
        record, problem = _image_record(image)
        evidence["images"].append(record)
        if problem:
            reasons.append(problem)
    if evidence["text_required"] and not evidence["text_present"]:
        reasons.append("instruction text missing")
    if evidence["text_forbidden"] and text is not None:
        reasons.append(f"{parsed.c} task must not carry text")
    if evidence["video_required"] and not instruction.videos:
        reasons.append(f"{parsed.c} task materialized no video")
    if not evidence["video_required"] and (instruction.videos or instruction.images):
        reasons.append("c1 task unexpectedly materialized media")
    if contract.get("image") == "forbidden" and instruction.images:
        reasons.append(f"{parsed.c} text task must not carry an image")
    evidence["ok"] = not reasons
    evidence["reasons"] = sorted(set(reasons))
    return evidence


# --- source / runtime binding ---------------------------------------------


def _git(root: Path, *args: str, binary: bool = False) -> Any:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout if binary else out.stdout.decode("utf-8", "replace").strip()


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _bound_files(root: Path, directories: tuple[str, ...]) -> tuple[list[str], str]:
    """Files under ``directories`` (tracked + untracked, not ignored) and how they were listed."""

    present = [d for d in directories if (root / d).is_dir()]
    if present:
        listing = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *present, binary=True)
        if listing is not None:
            files = sorted({p for p in listing.decode("utf-8", "replace").split("\0") if p and (root / p).is_file()})
            return files, "git ls-files --cached --others --exclude-standard"
    files = []
    for directory in present:
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files.append(path.relative_to(root).as_posix())
    return sorted(files), "filesystem walk (git unavailable)"


def source_tree_digest(root: Path, directories: tuple[str, ...] = BOUND_DIRECTORIES) -> dict[str, Any]:
    """Content hash of every bound file, plus per-top-level-directory digests."""

    root = Path(root)
    started = time.perf_counter()
    files, method = _bound_files(root, directories)
    hashes = {name: _sha256_file(root / name) for name in files}
    test_cases: dict[str, hashlib._Hash] = {}
    total = hashlib.sha256()
    for name in files:
        line = f"{name}\0{hashes[name]}\n".encode("utf-8")
        total.update(line)
        parts = name.split("/")
        key = "/".join(parts[:2]) if parts[0] == "vifbench" and len(parts) > 2 else parts[0]
        test_cases.setdefault(key, hashlib.sha256()).update(line)
    return {
        "directories": list(directories),
        "listing_method": method,
        "file_count": len(files),
        "tree_sha256": total.hexdigest(),
        "group_sha256": {key: value.hexdigest() for key, value in sorted(test_cases.items())},
        "hash_seconds": round(time.perf_counter() - started, 3),
    }


def _version(distribution: str) -> str | None:
    try:
        import importlib.metadata as metadata

        return metadata.version(distribution)
    except Exception:
        return None


def _render_settings() -> dict[str, Any]:
    settings: dict[str, Any] = {
        "VIF_SUPERSAMPLE_env": os.environ.get("VIF_SUPERSAMPLE"),
        "VIF_CJK_FONT_env": os.environ.get("VIF_CJK_FONT"),
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
        "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
    }
    settings["effective_render_style"] = "cozy"
    from vifbench.envs import rendering
    from vifbench.envs.tabletop import VIDEO_FPS
    from vifbench.families.paper_cut.patterns import cjk_font_path

    # DEFAULT_SUPERSAMPLE is resolved at import, as are renderer defaults.
    # The raw environment alone does not describe frames in this process.
    settings["effective_supersample"] = int(rendering.DEFAULT_SUPERSAMPLE)
    settings["tabletop_video_fps"] = float(VIDEO_FPS)
    font = cjk_font_path()
    settings["cjk_font"] = (
        {"path": str(Path(font).resolve()), "sha256": _sha256_file(Path(font))}
        if font is not None else None
    )
    # Backend and driver selection can change rasterized pixels even when
    # all scene/camera parameters (bound by source and test_case UID) are fixed.
    settings["driver_env"] = {
        key: os.environ.get(key) for key in (
            "GALLIUM_DRIVER", "MESA_LOADER_DRIVER_OVERRIDE", "LIBGL_ALWAYS_SOFTWARE",
            "MESA_GL_VERSION_OVERRIDE", "MESA_GLSL_VERSION_OVERRIDE",
            "EGL_PLATFORM", "MUJOCO_EGL_DEVICE_ID", "NVIDIA_VISIBLE_DEVICES",
            "LP_NUM_THREADS",
        )
    }
    return settings


def _cloth_calibration() -> dict[str, Any]:
    record: dict[str, Any] = {"VIF_CLOTH_CALIBRATION_CACHE_env": os.environ.get("VIF_CLOTH_CALIBRATION_CACHE")}
    try:
        from vifbench.families.cloth_fold import generator as cloth
    except Exception as exc:  # pragma: no cover
        record["effective_cache_root"] = f"unavailable: {exc}"
        return record
    cache_root = cloth.calibration_cache_path(0, "a3.b1.c1.d2").parents[1]
    record["effective_cache_root"] = str(cache_root.resolve())
    record["schemas"] = {
        "calibrated_test_case": getattr(cloth, "CALIBRATION_CACHE_SCHEMA", None),
        "method_calibrated_test_case": getattr(cloth, "METHOD_CALIBRATION_CACHE_SCHEMA", None),
        "max_attempts": getattr(cloth, "CALIBRATION_MAX_ATTEMPTS", None),
    }
    entries = []
    if cache_root.is_dir():
        for path in sorted(cache_root.rglob("*.json")):
            entries.append({"path": path.relative_to(cache_root).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    record["cache_listing_at_start"] = entries
    record["cache_listing_note"] = (
        "recorded, not frozen: a run may populate the cache; cached-test_case equality across "
        "regeneration is not independent calibration reproducibility"
    )
    return record


def runtime_binding(root: Path, *, entrypoint: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Freeze the source/runtime/execution_backend/render configuration a run is produced under."""

    root = Path(root)
    tracked_diff = _git(root, "diff", "HEAD", "--binary", binary=True)
    local_git_head = _git(root, "rev-parse", "HEAD")
    supplied_revision = os.environ.get("VIFBENCH_CODE_REVISION", "").strip()
    binding = {
        "schema": BINDING_SCHEMA,
        "entrypoint": entrypoint,
        "run_status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "finished_utc": None,
        "source": {
            "git_head": supplied_revision or local_git_head,
            "revision_source": "VIFBENCH_CODE_REVISION" if supplied_revision else "local_git",
            "local_git_head": local_git_head,
            "supplied_code_revision": supplied_revision or None,
            "tracked_diff_sha256": None if tracked_diff is None else hashlib.sha256(tracked_diff).hexdigest(),
            "tree": source_tree_digest(root),
        },
        "runtime": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": str(np.__version__),
            "mujoco": _version("mujoco"),
            "robosuite": _version("robosuite"),
            "pillow": _version("Pillow"),
            "imageio": _version("imageio"),
            **{name: _version(name) for name in ('mink', 'toppra', 'scipy', 'qpsolvers', 'quadprog')},
        },
        "render": _render_settings(),
        "cloth_calibration": _cloth_calibration(),
        "settings": dict(settings),
        "argv": list(sys.argv),
        "resume": "unsupported: a run owns one fresh output directory; nothing is merged or resumed",
        "limitations": [
            "compiled libraries (MuJoCo, OSMesa/EGL, robosuite) are bound by version string only",
            f"files outside {list(BOUND_DIRECTORIES)} are not hashed",
            "cloth calibration cache contents are recorded at start, not frozen",
            "media checks are structural (contract, dtype, size, hash); they do not verify render fidelity",
        ],
    }
    return binding


def binding_key(binding: dict[str, Any]) -> dict[str, Any]:
    """The part of a binding two runs must share to be the same configuration."""

    return {
        "source": {
            "git_head": binding["source"]["git_head"],
            "revision_source": binding["source"].get("revision_source"),
            "tracked_diff_sha256": binding["source"]["tracked_diff_sha256"],
            "tree_sha256": binding["source"]["tree"]["tree_sha256"],
        },
        "runtime": {k: binding["runtime"].get(k) for k in ("python", "platform", "machine", "numpy", "mujoco", "robosuite", "pillow", "imageio", "mink", "toppra", "scipy", "qpsolvers", "quadprog")},
        "render": binding["render"],
        "cloth_calibration": {
            "effective_cache_root": binding["cloth_calibration"].get("effective_cache_root"),
            "schemas": binding["cloth_calibration"].get("schemas"),
        },
        "settings": binding["settings"],
    }


def require_fresh_output(out_dir: Path) -> None:
    """A run owns one fresh directory: refuse anything that already has content.

    Populated legacy trees without a manifest, trees with a manifest, and
    partial trees are all refused; historical results are preserved by never
    writing next to them.
    """

    out_dir = Path(out_dir)
    if not out_dir.exists():
        return
    if not out_dir.is_dir():
        raise SystemExit(f"--out {out_dir} exists and is not a directory")
    entries = sorted(p.name for p in out_dir.iterdir())
    if entries:
        has_manifest = BINDING_FILE in entries
        raise SystemExit(
            f"--out {out_dir} is not empty ({len(entries)} entries, manifest={'present' if has_manifest else 'absent'}); "
            "a run owns one fresh output directory and results are never merged or resumed. Use a new --out."
        )


def write_binding(out_dir: Path, binding: dict[str, Any]) -> Path:
    path = Path(out_dir) / BINDING_FILE
    path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def finalize_binding(out_dir: Path, binding: dict[str, Any], *, run_status: str, summary: dict[str, Any] | None = None) -> Path:
    """Close the run boundary: status, finish time, and the files the run produced."""

    out_dir = Path(out_dir)
    binding["run_status"] = run_status
    binding["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    binding["outputs"] = {
        p.relative_to(out_dir).as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p != out_dir / BINDING_FILE
    }
    if summary is not None:
        binding["summary"] = summary
    return write_binding(out_dir, binding)


__all__ = [
    "BINDING_FILE",
    "BINDING_SCHEMA",
    "BOUND_DIRECTORIES",
    "MIN_FRAME_EDGE",
    "MODALITY_CONTRACT",
    "binding_key",
    "finalize_binding",
    "media_evidence",
    "require_fresh_output",
    "runtime_binding",
    "source_tree_digest",
    "write_binding",
]

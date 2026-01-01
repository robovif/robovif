#!/usr/bin/env python3
"""Offline LeRobot v3.0 Parquet action relabeler (zero re-recording).

Relabels the ``action`` column of existing LeRobot v3.0 Parquet files directly
from ``observation.state`` (24-D proprioception) so existing recordings
match the unified Tabletop and Furniture contracts with zero video
re-encoding and zero simulator re-recording:

- ``paper_cut`` (easy/hard): recomputes ``action[:, 3:6]`` in world frame as
  ``log(R_cmd(t+1) @ R_cmd(t)^T)`` from ``observation.state[:, 19:23]`` (wxyz),
  with zero on the terminal frame, optional 0.25 rad norm clamp, cap-overflow
  accounting, and SO(3) round-trip verification.
- Tabletop ``organize`` (copy_placement/desk_zones): recomputes ``action[:, 6]``
  as the desired finger motor target in ``[-1, 1]`` from ``state[t+1, 23]``
  (terminal frame repeats ``state[-1, 23]``) and verifies round-trip slew.
- Tabletop NativePanda families (``train_cargo``, ``pour_manner``, ``coloring``,
  ``wandwork``, ``jump_start``, ``switchboard``): recomputes ``action[:, 6]``
  as desired binary tool state in ``{-1.0, +1.0}`` from ``state[t+1, 23] > 0``
  (terminal frame repeats ``state[-1, 23] > 0``) and verifies round-trip match.
- Already-matching families (``block_build``, ``touch_in_order``,
  ``bookcase_shelves``, ``box_modules``, ``desk_lamp``): verifies identity and
  caps with zero mutation.

Every transform is a pure, deterministic, idempotent function of
``observation.state`` and can be imported directly by the HF packager.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

WORLD_ROT_CAP_RAD = 0.25
TRANS_CAP_M = 0.05
ORGANIZE_SLEW_STEP = 0.2

NATIVE_BINARY_FAMILIES = frozenset(
    ("train_cargo", "pour_manner", "coloring", "wandwork", "jump_start", "switchboard")
)
UNCHANGED_FURNITURE_FAMILIES = frozenset(("bookcase_shelves", "box_modules", "desk_lamp"))
SUPPORTED_FAMILIES = frozenset(
    (
        "paper_cut",
        "organize",
        "block_build",
        "touch_in_order",
        *NATIVE_BINARY_FAMILIES,
        *UNCHANGED_FURNITURE_FAMILIES,
    )
)

_FAMILY_ALIASES = {
    "paper_cut": "paper_cut",
    "paper_cut_easy": "paper_cut",
    "paper_cut_hard": "paper_cut",
    "paper_cut/easy": "paper_cut",
    "paper_cut/hard": "paper_cut",
    "paper_cut/basic": "paper_cut",
    "paper_cut/advanced": "paper_cut",
    "bookcase": "bookcase_shelves",
    "bookcase_easy": "bookcase_shelves",
    "bookcase_hard": "bookcase_shelves",
    "bookcase_shelves": "bookcase_shelves",
    "bookcase_shelves_easy": "bookcase_shelves",
    "bookcase_shelves_hard": "bookcase_shelves",
    "box": "box_modules",
    "box_easy": "box_modules",
    "box_hard": "box_modules",
    "box_modules": "box_modules",
    "box_modules_easy": "box_modules",
    "box_modules_hard": "box_modules",
    "desk_lamp": "desk_lamp",
    "desk_lamp_easy": "desk_lamp",
    "desk_lamp_hard": "desk_lamp",
    "desk_lamp_base": "desk_lamp",
    "touch": "touch_in_order",
    "touch_in_order": "touch_in_order",
    "touch_object": "touch_in_order",
    "touch_spatial": "touch_in_order",
    "touch_easy": "touch_in_order",
    "touch_hard": "touch_in_order",
    "organize": "organize",
    "organize_copy": "organize",
    "organize_desk": "organize",
    "copy_placement": "organize",
    "desk_zones": "organize",
    "block_build": "block_build",
    "bridge": "block_build",
    "castle": "block_build",
    "train_cargo": "train_cargo",
    "pour_manner": "pour_manner",
    "coloring": "coloring",
    "coloring_easy": "coloring",
    "coloring_hard": "coloring",
    "coloring_basic": "coloring",
    "coloring_advanced": "coloring",
    "wandwork": "wandwork",
    "route": "wandwork",
    "circling": "wandwork",
    "wandwork_route": "wandwork",
    "wandwork_circling": "wandwork",
    "jump_start": "jump_start",
    "jump_start_easy": "jump_start",
    "jump_start_hard": "jump_start",
    "switchboard": "switchboard",
}


def normalize_family(family: str) -> str:
    raw = str(family).strip()
    if raw in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[raw]
    prefix = raw.split("/", 1)[0]
    if prefix in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[prefix]
    raise ValueError(f"unsupported family for action relabeling: {family!r}")


def _quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternion(s) of shape (..., 4) to rotation matrices (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8) or not np.isfinite(q).all():
        raise ValueError("nonfinite or degenerate command quaternion in observation.state[:, 19:23]")
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def _rot_exp(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = np.asarray(v, dtype=np.float64) / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _rot_log(Rm: np.ndarray) -> np.ndarray:
    c = min(1.0, max(-1.0, (float(np.trace(Rm)) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3, dtype=np.float64)
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]], dtype=np.float64)
    if math.sin(th) < 1e-6:
        Bm = (Rm + np.eye(3, dtype=np.float64)) / 2.0
        k = np.sqrt(np.maximum(np.diag(Bm), 0.0))
        return k / max(float(np.linalg.norm(k)), 1e-12) * th
    return w / (2.0 * math.sin(th)) * th


def _rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = min(1.0, max(-1.0, (float(np.trace(Ra @ Rb.T)) - 1.0) / 2.0))
    return math.acos(c)


def relabel_paper_cut_rotation(
    states: np.ndarray,
    *,
    clamp_rot: bool = True,
    rot_cap: float = WORLD_ROT_CAP_RAD,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recompute paper_cut world-frame rotation action[3:6] from state24[:, 19:23]."""
    s = np.asarray(states, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 24 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("expected finite (T, 24) observation.state array")
    n = len(s)
    R = _quat_wxyz_to_matrix(s[:, 19:23])
    raw_rv = np.zeros((n, 3), dtype=np.float64)
    for t in range(n - 1):
        raw_rv[t] = _rot_log(R[t + 1] @ R[t].T)

    norms = np.linalg.norm(raw_rv, axis=1)
    overflow_mask = norms > rot_cap + 1e-12
    overflow_rows = int(np.count_nonzero(overflow_mask))
    out_rv = raw_rv.copy()
    if clamp_rot and overflow_rows:
        scale = rot_cap / norms[overflow_mask]
        out_rv[overflow_mask] *= scale[:, None]
    out_f32 = out_rv.astype(np.float32)

    # Round-trip consistency check against R_cmd(t)
    R_rec_raw = R[0].copy()
    R_rec_out = R[0].copy()
    max_raw_rt_err = 0.0
    max_out_rt_err = 0.0
    for t in range(n - 1):
        R_rec_raw = _rot_exp(raw_rv[t]) @ R_rec_raw
        R_rec_out = _rot_exp(out_f32[t].astype(np.float64)) @ R_rec_out
        max_raw_rt_err = max(max_raw_rt_err, _rot_angle(R_rec_raw, R[t + 1]))
        max_out_rt_err = max(max_out_rt_err, _rot_angle(R_rec_out, R[t + 1]))

    stats = {
        "rows": n,
        "rot_overflow_rows": overflow_rows,
        "rot_overflow_rate": float(overflow_rows / n),
        "max_raw_rot_norm_rad": float(norms.max(initial=0.0)),
        "p99_raw_rot_norm_rad": float(np.percentile(norms, 99)) if n else 0.0,
        "max_roundtrip_rot_err_rad": float(max_out_rt_err),
        "max_unclamped_roundtrip_rot_err_rad": float(max_raw_rt_err),
    }
    return out_f32, stats


def relabel_episode_actions(
    family: str,
    states: np.ndarray,
    actions: np.ndarray,
    *,
    clamp_rot: bool = True,
    rot_cap: float = WORLD_ROT_CAP_RAD,
    trans_cap: float = TRANS_CAP_M,
    strict_roundtrip: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure, deterministic, idempotent relabeling for a single episode.

    Returns ``(new_actions_f32, stats_dict)``. Does not mutate inputs.
    """
    fam = normalize_family(family)
    s = np.asarray(states, dtype=np.float64)
    a_in = np.asarray(actions, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != 24 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError(f"{fam}: expected nonempty finite (T, 24) states, got {s.shape}")
    if a_in.ndim != 2 or a_in.shape != (len(s), 7) or not np.isfinite(a_in).all():
        raise ValueError(f"{fam}: expected finite ({len(s)}, 7) actions, got {a_in.shape}")

    n = len(s)
    out = a_in.copy()
    trans_norms = np.linalg.norm(out[:, :3].astype(np.float64), axis=1)
    trans_overflow = int(np.count_nonzero(trans_norms > trans_cap + 1e-6))

    stats: dict[str, Any] = {
        "family": fam,
        "rows": n,
        "trans_overflow_rows": trans_overflow,
        "max_trans_norm_m": float(trans_norms.max(initial=0.0)),
        "rot_overflow_rows": 0,
        "rot_overflow_rate": 0.0,
        "max_raw_rot_norm_rad": float(np.linalg.norm(out[:, 3:6].astype(np.float64), axis=1).max(initial=0.0)),
        "max_roundtrip_rot_err_rad": 0.0,
        "tool_roundtrip_max_err": 0.0,
        "tool_roundtrip_mismatches": 0,
        "action_changed_rows": 0,
        "identity_preserved": True,
    }

    if fam == "paper_cut":
        new_rot, rot_stats = relabel_paper_cut_rotation(s, clamp_rot=clamp_rot, rot_cap=rot_cap)
        out[:, 3:6] = new_rot
        stats.update(
            rot_overflow_rows=rot_stats["rot_overflow_rows"],
            rot_overflow_rate=rot_stats["rot_overflow_rate"],
            max_raw_rot_norm_rad=rot_stats["max_raw_rot_norm_rad"],
            max_roundtrip_rot_err_rad=rot_stats["max_roundtrip_rot_err_rad"],
            max_unclamped_roundtrip_rot_err_rad=rot_stats["max_unclamped_roundtrip_rot_err_rad"],
        )
        if strict_roundtrip and rot_stats["max_unclamped_roundtrip_rot_err_rad"] > 1e-3:
            raise ValueError(
                f"paper_cut rotation round-trip error {rot_stats['max_unclamped_roundtrip_rot_err_rad']:.6f} rad exceeds 1e-3"
            )
    elif fam == "organize":
        # Desired motor target u_{t+1} from state[t+1, 23]; terminal frame repeats state[-1, 23].
        targets = np.clip(np.r_[s[1:, 23], s[-1, 23]], -1.0, 1.0).astype(np.float32)
        out[:, 6] = targets
        # Verify round-trip slew law reproduces state[1:, 23]
        u = float(np.clip(s[0, 23], -1.0, 1.0))
        max_err = 0.0
        mismatches = 0
        for t in range(n - 1):
            desired = float(out[t, 6])
            u = float(np.clip(u + np.clip(desired - u, -ORGANIZE_SLEW_STEP, ORGANIZE_SLEW_STEP), -1.0, 1.0))
            err = abs(u - float(s[t + 1, 23]))
            max_err = max(max_err, err)
            if err > 1e-4:
                mismatches += 1
        stats["tool_roundtrip_max_err"] = float(max_err)
        stats["tool_roundtrip_mismatches"] = mismatches
        if strict_roundtrip and mismatches > 0:
            raise ValueError(
                f"organize slew round-trip failed on {mismatches} steps (max err {max_err:.6f})"
            )
    elif fam in NATIVE_BINARY_FAMILIES:
        # Desired binary tool state (+1 closed, -1 open) from state[t+1, 23] > 0; terminal repeats state[-1, 23].
        next_u = np.r_[s[1:, 23], s[-1, 23]]
        desired = np.where(next_u > 0.0, 1.0, -1.0).astype(np.float32)
        out[:, 6] = desired
        # Verify round-trip: (out[:-1, 6] > 0) matches (s[1:, 23] > 0)
        if n > 1:
            mismatches = int(np.count_nonzero((out[:-1, 6] > 0.0) != (s[1:, 23] > 0.0)))
            stats["tool_roundtrip_mismatches"] = mismatches
            if strict_roundtrip and mismatches > 0:
                raise ValueError(f"{fam}: binary desired-state round-trip mismatch on {mismatches} steps")
    elif fam == "touch_in_order":
        if strict_roundtrip and not np.allclose(s[:, 23], 0.0, atol=1e-5):
            raise ValueError(f"touch_in_order expects inert state[23]==0, got max {float(np.max(np.abs(s[:, 23]))):.6f}")
        out[:, 6] = 0.0
    elif fam == "block_build":
        if n > 1:
            errs = np.abs(np.clip(out[:-1, 6].astype(np.float64), -1.0, 1.0) - s[1:, 23])
            max_err = float(errs.max(initial=0.0))
            mismatches = int(np.count_nonzero(errs > 1e-4))
            stats["tool_roundtrip_max_err"] = max_err
            stats["tool_roundtrip_mismatches"] = mismatches
            if strict_roundtrip and mismatches > 0:
                raise ValueError(
                    f"block_build continuous tool channel disagrees with state[23] on {mismatches} steps (max err {max_err:.6f})"
                )
    elif fam in UNCHANGED_FURNITURE_FAMILIES:
        pass
    else:
        raise ValueError(f"unhandled family {fam!r}")

    changed = np.any(out != a_in, axis=1)
    stats["action_changed_rows"] = int(np.count_nonzero(changed))
    stats["identity_preserved"] = stats["action_changed_rows"] == 0
    return out, stats


def relabel_parquet_table(
    table: Any,
    family: str,
    *,
    clamp_rot: bool = True,
    strict_roundtrip: bool = True,
    action_col: str = "action",
    state_col: str = "observation.state",
    episode_col: str = "episode_index",
    frame_col: str = "frame_index",
) -> tuple[Any, dict[str, Any]]:
    """Relabel a single PyArrow Table (one LeRobot v3.0 Parquet file).

    Preserves all other columns, exact row ordering, and exact Arrow column
    schema/types (FixedSizeList or List of float32).
    """
    import pyarrow as pa

    fam = normalize_family(family)
    if action_col not in table.column_names or state_col not in table.column_names:
        raise ValueError(f"Parquet table missing required columns {action_col!r}/{state_col!r}")

    n_rows = table.num_rows
    if n_rows == 0:
        return table, {"family": fam, "episodes": 0, "rows": 0, "action_changed_rows": 0}

    episodes = np.asarray(table[episode_col].to_pylist(), dtype=np.int64)
    frames = np.asarray(table[frame_col].to_pylist(), dtype=np.int64) if frame_col in table.column_names else np.arange(n_rows, dtype=np.int64)
    states = np.asarray(table[state_col].to_pylist(), dtype=np.float32)
    actions = np.asarray(table[action_col].to_pylist(), dtype=np.float32)
    relabeled = actions.copy()

    ep_stats: list[dict[str, Any]] = []
    for ep_id in np.unique(episodes):
        idx = np.flatnonzero(episodes == ep_id)
        order = idx[np.argsort(frames[idx], kind="stable")]
        new_ep_actions, st = relabel_episode_actions(
            fam,
            states[order],
            actions[order],
            clamp_rot=clamp_rot,
            strict_roundtrip=strict_roundtrip,
        )
        relabeled[order] = new_ep_actions
        st["episode_index"] = int(ep_id)
        ep_stats.append(st)

    action_field = table.schema.field(action_col)
    flat = pa.array(relabeled.reshape(-1), type=pa.float32())
    if pa.types.is_fixed_size_list(action_field.type):
        new_col = pa.FixedSizeListArray.from_arrays(flat, action_field.type.list_size)
    else:
        new_col = pa.array(relabeled.tolist(), type=action_field.type)

    col_idx = table.schema.get_field_index(action_col)
    new_table = table.set_column(col_idx, action_field, new_col)

    summary = _aggregate_stats(fam, ep_stats)
    return new_table, summary


def _aggregate_stats(family: str, ep_stats: list[dict[str, Any]]) -> dict[str, Any]:
    total_rows = sum(s["rows"] for s in ep_stats)
    rot_overflow = sum(s["rot_overflow_rows"] for s in ep_stats)
    trans_overflow = sum(s["trans_overflow_rows"] for s in ep_stats)
    changed_rows = sum(s["action_changed_rows"] for s in ep_stats)
    tool_mismatches = sum(s["tool_roundtrip_mismatches"] for s in ep_stats)
    return {
        "family": family,
        "episodes": len(ep_stats),
        "rows": total_rows,
        "action_changed_rows": changed_rows,
        "identity_preserved": changed_rows == 0,
        "trans_overflow_rows": trans_overflow,
        "max_trans_norm_m": max((s["max_trans_norm_m"] for s in ep_stats), default=0.0),
        "rot_overflow_rows": rot_overflow,
        "rot_overflow_rate": float(rot_overflow / total_rows) if total_rows else 0.0,
        "episodes_with_rot_overflow": sum(1 for s in ep_stats if s["rot_overflow_rows"] > 0),
        "max_raw_rot_norm_rad": max((s["max_raw_rot_norm_rad"] for s in ep_stats), default=0.0),
        "max_roundtrip_rot_err_rad": max((s["max_roundtrip_rot_err_rad"] for s in ep_stats), default=0.0),
        "tool_roundtrip_max_err": max((s["tool_roundtrip_max_err"] for s in ep_stats), default=0.0),
        "tool_roundtrip_mismatches": tool_mismatches,
    }


def relabel_dataset_dir(
    input_path: Path,
    output_path: Path | None,
    family: str,
    *,
    in_place: bool = False,
    dry_run: bool = False,
    clamp_rot: bool = True,
    strict_roundtrip: bool = True,
) -> dict[str, Any]:
    """Relabel all Parquet files under ``input_path`` (file or LeRobot v3.0 root)."""
    import pyarrow.parquet as pq

    fam = normalize_family(family)
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"input path does not exist: {src}")
    if in_place and output_path is not None:
        raise ValueError("specify either --in-place or --output, not both")
    if not dry_run and not in_place and output_path is None:
        raise ValueError("must specify --output, --in-place, or --dry-run")

    if src.is_file():
        parquet_files = [src]
        base_dir = src.parent
    else:
        data_dir = src / "data"
        search_root = data_dir if data_dir.is_dir() else src
        parquet_files = sorted(search_root.rglob("*.parquet"))
        base_dir = src

    if not parquet_files:
        raise FileNotFoundError(f"no .parquet files found under {src}")

    file_summaries: list[dict[str, Any]] = []
    for pq_path in parquet_files:
        table = pq.read_table(pq_path, use_threads=False)
        new_table, summary = relabel_parquet_table(
            table,
            fam,
            clamp_rot=clamp_rot,
            strict_roundtrip=strict_roundtrip,
        )
        summary["file"] = str(pq_path.relative_to(base_dir))
        file_summaries.append(summary)

        if dry_run:
            continue
        if in_place:
            dst_path = pq_path
        else:
            assert output_path is not None
            dst = Path(output_path)
            dst_path = dst if (src.is_file() and dst.suffix == ".parquet") else dst / pq_path.relative_to(base_dir)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".relabel_", suffix=".parquet", dir=str(dst_path.parent))
        os.close(fd)
        try:
            pq.write_table(new_table, tmp_name)
            os.replace(tmp_name, dst_path)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    total_rows = sum(s["rows"] for s in file_summaries)
    rot_overflow = sum(s["rot_overflow_rows"] for s in file_summaries)
    changed_rows = sum(s["action_changed_rows"] for s in file_summaries)
    return {
        "family": fam,
        "input": str(src),
        "output": str(src if in_place else output_path) if not dry_run else None,
        "dry_run": bool(dry_run),
        "files_processed": len(file_summaries),
        "episodes": sum(s["episodes"] for s in file_summaries),
        "rows": total_rows,
        "action_changed_rows": changed_rows,
        "identity_preserved": changed_rows == 0,
        "trans_overflow_rows": sum(s["trans_overflow_rows"] for s in file_summaries),
        "max_trans_norm_m": max((s["max_trans_norm_m"] for s in file_summaries), default=0.0),
        "rot_overflow_rows": rot_overflow,
        "rot_overflow_rate": float(rot_overflow / total_rows) if total_rows else 0.0,
        "episodes_with_rot_overflow": sum(s["episodes_with_rot_overflow"] for s in file_summaries),
        "max_raw_rot_norm_rad": max((s["max_raw_rot_norm_rad"] for s in file_summaries), default=0.0),
        "max_roundtrip_rot_err_rad": max((s["max_roundtrip_rot_err_rad"] for s in file_summaries), default=0.0),
        "tool_roundtrip_max_err": max((s["tool_roundtrip_max_err"] for s in file_summaries), default=0.0),
        "tool_roundtrip_mismatches": sum(s["tool_roundtrip_mismatches"] for s in file_summaries),
        "files": file_summaries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, help="Family or subfamily name (e.g. paper_cut, organize, coloring)")
    parser.add_argument("--input", required=True, type=Path, help="Input Parquet file or LeRobot v3.0 dataset directory")
    parser.add_argument("--output", type=Path, default=None, help="Output Parquet file or directory")
    parser.add_argument("--in-place", action="store_true", help="Atomically rewrite input Parquet files in place")
    parser.add_argument("--dry-run", action="store_true", help="Audit and verify relabeling without writing files")
    parser.add_argument("--no-clamp-rot", action="store_true", help="Do not clamp paper_cut world rotation at 0.25 rad")
    parser.add_argument("--stats-out", type=Path, default=None, help="Optional JSON path to write relabeling summary")
    args = parser.parse_args(argv)

    report = relabel_dataset_dir(
        args.input,
        args.output,
        args.family,
        in_place=args.in_place,
        dry_run=args.dry_run,
        clamp_rot=not args.no_clamp_rot,
    )
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

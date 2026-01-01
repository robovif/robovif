"""Unit tests for offline LeRobot v3.0 Parquet action relabeling."""
from __future__ import annotations

import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.spatial.transform import Rotation

from scripts.relabel_d308_lerobot import (
    NATIVE_BINARY_FAMILIES,
    UNCHANGED_FURNITURE_FAMILIES,
    WORLD_ROT_CAP_RAD,
    normalize_family,
    relabel_dataset_dir,
    relabel_episode_actions,
    relabel_parquet_table,
)


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _make_paper_cut_episode(rotvecs: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic paper_cut episode with known world rotations and arbitrary legacy residual a[3:6]."""
    n = len(rotvecs) + 1
    states = np.zeros((n, 24), dtype=np.float32)
    actions = np.zeros((n, 7), dtype=np.float32)
    R = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    for t in range(n):
        q = _quat_wxyz(R)
        # Alternate quaternion sign hemisphere to verify sign-invariance
        if t % 2 == 1:
            q = -q
        states[t, 3:7] = q
        states[t, 19:23] = q
        states[t, 23] = 1.0 if t >= 2 else -1.0
        actions[t, :3] = [0.01, -0.005, 0.008]
        actions[t, 3:6] = [0.18, -0.11, 0.09]  # stale pre-schedule residual
        actions[t, 6] = 1.0 if t >= 1 else -1.0
        if t < len(rotvecs):
            R = Rotation.from_rotvec(rotvecs[t]).as_matrix() @ R
    return states, actions


def test_paper_cut_relabel_world_rotation_roundtrip_and_idempotency():
    rotvecs = [[0.02, -0.01, 0.03], [-0.04, 0.02, 0.01], [0.0, 0.05, -0.02], [0.01, 0.0, -0.01]]
    states, legacy_actions = _make_paper_cut_episode(rotvecs)

    relabeled, stats = relabel_episode_actions("paper_cut_easy", states, legacy_actions)
    assert stats["family"] == "paper_cut"
    assert stats["rot_overflow_rows"] == 0
    assert stats["rot_overflow_rate"] == 0.0
    assert stats["max_roundtrip_rot_err_rad"] < 1e-4
    assert not stats["identity_preserved"]

    # Translation and tool channels untouched
    np.testing.assert_array_equal(relabeled[:, :3], legacy_actions[:, :3])
    np.testing.assert_array_equal(relabeled[:, 6], legacy_actions[:, 6])
    # World rotations recovered accurately; terminal frame is zero
    np.testing.assert_allclose(relabeled[:-1, 3:6], np.asarray(rotvecs, np.float32), atol=1e-5)
    np.testing.assert_array_equal(relabeled[-1, 3:6], [0.0, 0.0, 0.0])

    # Strictly idempotent
    again, stats2 = relabel_episode_actions("paper_cut", states, relabeled)
    np.testing.assert_array_equal(again, relabeled)
    assert stats2["identity_preserved"] is True
    assert stats2["action_changed_rows"] == 0


def test_paper_cut_relabel_counts_and_clamps_cap_overflow():
    rotvecs = [[0.02, 0.0, 0.0], [0.40, 0.0, 0.0], [0.0, 0.03, 0.0]]
    states, legacy_actions = _make_paper_cut_episode(rotvecs)

    relabeled, stats = relabel_episode_actions("paper_cut_hard", states, legacy_actions, clamp_rot=True)
    assert stats["rot_overflow_rows"] == 1
    assert stats["rot_overflow_rate"] == pytest.approx(1.0 / 4.0)
    assert stats["max_raw_rot_norm_rad"] == pytest.approx(0.40, abs=1e-4)
    assert float(np.linalg.norm(relabeled[1, 3:6])) == pytest.approx(WORLD_ROT_CAP_RAD, abs=1e-6)
    assert stats["max_unclamped_roundtrip_rot_err_rad"] < 1e-4


def test_organize_relabel_from_state23_roundtrip_and_idempotency():
    pulses = [1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0]
    n = len(pulses)
    states = np.zeros((n, 24), dtype=np.float32)
    actions = np.zeros((n, 7), dtype=np.float32)
    u = -1.0
    for t, p in enumerate(pulses):
        states[t, 23] = u
        actions[t, 6] = p
        u = float(np.clip(u + 0.2 * np.sign(p), -1.0, 1.0))

    relabeled, stats = relabel_episode_actions("organize_copy", states, actions)
    expected = np.array([-0.8, -0.6, -0.6, -0.6, -0.8, -1.0, -1.0], dtype=np.float32)
    np.testing.assert_allclose(relabeled[:, 6], expected, atol=1e-6)
    assert stats["tool_roundtrip_mismatches"] == 0
    assert stats["tool_roundtrip_max_err"] < 1e-6

    again, stats2 = relabel_episode_actions("organize", states, relabeled)
    np.testing.assert_array_equal(again, relabeled)
    assert stats2["identity_preserved"] is True


@pytest.mark.parametrize("family", sorted(NATIVE_BINARY_FAMILIES))
def test_native_binary_families_relabel_drops_hold_tokens_and_is_idempotent(family):
    # Legacy sign-latch actions with 0.0 hold tokens (as in coloring/oracle.py)
    pulses = [-1.0, 1.0, 0.0, 0.0, -1.0, 0.0]
    n = len(pulses)
    states = np.zeros((n, 24), dtype=np.float32)
    actions = np.zeros((n, 7), dtype=np.float32)
    on = False
    for t, p in enumerate(pulses):
        states[t, 23] = 1.0 if on else -1.0
        actions[t, 6] = p
        if p > 0:
            on = True
        elif p < 0:
            on = False

    relabeled, stats = relabel_episode_actions(family, states, actions)
    np.testing.assert_array_equal(relabeled[:, 6], [-1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
    assert stats["tool_roundtrip_mismatches"] == 0
    assert not np.any(relabeled[:, 6] == 0.0)

    again, stats2 = relabel_episode_actions(family, states, relabeled)
    np.testing.assert_array_equal(again, relabeled)
    assert stats2["identity_preserved"] is True


@pytest.mark.parametrize("family", ["block_build", "touch_in_order", *sorted(UNCHANGED_FURNITURE_FAMILIES)])
def test_already_matching_families_preserve_identity(family):
    n = 5
    states = np.zeros((n, 24), dtype=np.float32)
    actions = np.zeros((n, 7), dtype=np.float32)
    actions[:, 0] = 0.015
    if family == "block_build":
        vals = np.array([-1.0, -0.3, 0.5, 0.8, 0.8], dtype=np.float32)
        actions[:, 6] = vals
        states[0, 23] = -1.0
        states[1:, 23] = vals[:-1]
    elif family == "touch_in_order":
        actions[:, 6] = 0.0
        states[:, 23] = 0.0
    else:
        actions[:, 6] = [-1.0, 1.0, 1.0, -1.0, -1.0]
        states[:, 23] = [-1.0, -1.0, 1.0, 1.0, -1.0]

    relabeled, stats = relabel_episode_actions(family, states, actions)
    np.testing.assert_array_equal(relabeled, actions)
    assert stats["identity_preserved"] is True
    assert stats["action_changed_rows"] == 0


def test_parquet_table_and_directory_relabel_preserves_schema_order_and_idempotency(tmp_path):
    s0, a0 = _make_paper_cut_episode([[0.01, 0.02, -0.01], [0.03, 0.0, 0.02]])
    s1, a1 = _make_paper_cut_episode([[-0.02, 0.01, 0.04], [0.01, -0.03, 0.01]])

    # Interleave episode rows out of frame order to verify stable per-episode ordering & restoration
    ep_ids = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    fr_ids = np.array([2, 0, 0, 2, 1, 1], dtype=np.int64)
    states_list = [s1[2], s0[0], s1[0], s0[2], s1[1], s0[1]]
    actions_list = [a1[2], a0[0], a1[0], a0[2], a1[1], a0[1]]
    extra = ["r0", "r1", "r2", "r3", "r4", "r5"]

    table = pa.table(
        {
            "episode_index": pa.array(ep_ids, type=pa.int64()),
            "frame_index": pa.array(fr_ids, type=pa.int64()),
            "observation.state": pa.FixedSizeListArray.from_arrays(
                pa.array(np.asarray(states_list, np.float32).reshape(-1), type=pa.float32()), 24
            ),
            "action": pa.FixedSizeListArray.from_arrays(
                pa.array(np.asarray(actions_list, np.float32).reshape(-1), type=pa.float32()), 7
            ),
            "row_tag": pa.array(extra, type=pa.string()),
        }
    )

    new_table, summary = relabel_parquet_table(table, "paper_cut")
    assert new_table.schema == table.schema
    assert new_table["row_tag"].to_pylist() == extra
    assert summary["episodes"] == 2 and summary["rows"] == 6
    assert summary["rot_overflow_rows"] == 0

    # Write LeRobot v3.0 layout and verify directory CLI/API + dry-run + in-place idempotency
    src_root = tmp_path / "src_ds"
    pq_file = src_root / "data" / "chunk-000" / "file-000.parquet"
    pq_file.parent.mkdir(parents=True)
    pq.write_table(table, pq_file)

    dry = relabel_dataset_dir(src_root, None, "paper_cut/easy", dry_run=True)
    assert dry["dry_run"] is True and dry["episodes"] == 2
    assert pq.read_table(pq_file).equals(table)

    dst_root = tmp_path / "dst_ds"
    report = relabel_dataset_dir(src_root, dst_root, "paper_cut/easy")
    assert report["files_processed"] == 1
    out_file = dst_root / "data" / "chunk-000" / "file-000.parquet"
    written = pq.read_table(out_file)
    assert written.equals(new_table)

    # Re-running in-place on already-relabeled dataset is a bit-identical no-op
    again = relabel_dataset_dir(dst_root, None, "paper_cut/easy", in_place=True)
    assert again["identity_preserved"] is True
    assert again["action_changed_rows"] == 0
    assert pq.read_table(out_file).equals(written)
    # JSON serializable
    json.dumps(again)


def test_normalize_family_aliases():
    assert normalize_family("paper_cut/hard") == "paper_cut"
    assert normalize_family("touch_spatial") == "touch_in_order"
    assert normalize_family("bridge") == "block_build"
    assert normalize_family("route") == "wandwork"
    assert normalize_family("coloring_basic") == "coloring"
    with pytest.raises(ValueError):
        normalize_family("unknown_family")

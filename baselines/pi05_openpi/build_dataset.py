"""Flatten one VIF dataset split (LeRobot v3.0, as released) into memmaps that the pi0.5 trainer indexes cheaply.

openpi pins an older LeRobot that cannot read the v3.0 format, so the trainer reads these arrays instead. Runs in the
benchmark environment (pyarrow and PyAV); about 15 minutes and 65 GB for Touch Object's 402,209 frames.

    python build_dataset.py build <snapshot>/touch_in_order-object <out_dir> [--instr-frames 8] [--max-episodes N]

out_dir gets front.npy uint8 [N,224,224,3], state.npy float32 [N,24], action.npy float32 [N,7], episode.npy int32 [N],
frame.npy int32 [N], instr<K>.npy uint8 [E,K,224,224,3] per K, and episodes.json (start, length, mission_text,
instruction clip length per episode).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

IMG = (224, 224, 3)


def uniform(n_frames: int, k: int) -> np.ndarray:
    """k indices including both end frames (the release's reference sampler)."""
    return np.round(np.linspace(0, n_frames - 1, k)).astype(np.int64)


def decode(path: Path, start_s: float | None = None, end_s: float | None = None, fps: float = 20.0) -> np.ndarray:
    frames = []
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        for frame in box.decode(stream):
            t = float(frame.pts * stream.time_base)
            if start_s is not None and t < start_s - 0.5 / fps:
                continue
            if end_s is not None and t >= end_s - 0.5 / fps:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    return np.stack(frames)


def read_table(root: Path, sub: str):
    files = sorted((root / sub).rglob("*.parquet"))
    return pa.concat_tables([pq.read_table(f) for f in files]).to_pandas()


def build(root: Path, out: Path, ks: list[int], max_episodes: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    excluded = set(info.get("vif_release", {}).get("excluded_episodes", []))
    fps = float(info["fps"])
    video_tpl = info["video_path"]
    data = read_table(root, "data").sort_values("index").reset_index(drop=True)
    eps = read_table(root, "meta/episodes").sort_values("episode_index").reset_index(drop=True)
    keep = [int(e) for e in eps["episode_index"] if int(e) not in excluded][:max_episodes]
    rows = data[data["episode_index"].isin(keep)].sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
    n = len(rows)
    print(f"{root}: {len(keep)} episodes ({len(excluded)} excluded), {n} frames, fps {fps}", flush=True)

    front = np.lib.format.open_memmap(out / "front.npy", "w+", np.uint8, (n, *IMG))
    instr = {k: np.lib.format.open_memmap(out / f"instr{k}.npy", "w+", np.uint8, (len(keep), k, *IMG)) for k in ks}
    np.save(out / "state.npy", np.stack(rows["observation.state"].to_numpy()).astype(np.float32))
    np.save(out / "action.npy", np.stack(rows["action"].to_numpy()).astype(np.float32))
    np.save(out / "episode.npy", rows["episode_index"].to_numpy().astype(np.int32))
    np.save(out / "frame.npy", rows["frame_index"].to_numpy().astype(np.int32))

    meta = []
    cursor = 0
    key = "observation.images.front"
    for slot, ep in enumerate(keep):
        e = eps[eps["episode_index"] == ep].iloc[0]
        ep_rows = rows[rows["episode_index"] == ep]
        length = len(ep_rows)
        assert (ep_rows["frame_index"].to_numpy() == np.arange(length)).all(), f"episode {ep} frame gap"
        video = root / video_tpl.format(video_key=key, chunk_index=int(e[f"videos/{key}/chunk_index"]),
                                        file_index=int(e[f"videos/{key}/file_index"]))
        frames = decode(video, float(e[f"videos/{key}/from_timestamp"]), float(e[f"videos/{key}/to_timestamp"]), fps)
        if len(frames) != length:
            raise RuntimeError(f"episode {ep}: {len(frames)} decoded frames, {length} rows ({video})")
        front[cursor:cursor + length] = frames
        ref = str(ep_rows["instruction.video_reference"].iloc[0])
        clip = decode(root / ref)
        for k, arr in instr.items():
            arr[slot] = clip[uniform(len(clip), k)]
        meta.append({"episode": ep, "start": cursor, "length": length, "mission_text": str(ep_rows["mission_text"].iloc[0]),
                     "instruction": ref, "instruction_frames": len(clip)})
        cursor += length
        if slot % 100 == 0:
            print(f"  {slot}/{len(keep)} episodes, {cursor} frames", flush=True)
    assert cursor == n
    front.flush()
    for arr in instr.values():
        arr.flush()
    (out / "episodes.json").write_text(json.dumps({"source": str(root), "fps": fps, "instr_frames": ks,
                                                   "episodes": meta}, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build"])
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--instr-frames", type=int, nargs="+", default=[8],
                   help="one instr<K>.npy per value; train with --frames K")
    p.add_argument("--max-episodes", type=int, default=None, help="first N episodes only (smoke tests)")
    a = p.parse_args()
    build(a.root, a.out, a.instr_frames, a.max_episodes)

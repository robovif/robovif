"""The narrow storage boundary for frozen test cases: vifbench.eval.frozen_cases records plus their clips.

<root>/<name>/<split>/case_<seed>.json              main's record, extended with step budget, clips and admission
<root>/<name>/<split>/case_<seed>.sibling_<i>.mp4   one instruction clip per sibling
<root>/<name>/<split>/refused_<seed>.json           the admission record of a seed that was refused
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from . import suite

REFUSAL_SCHEMA = "vifbench.frozen_refusal.v1"


class ClipRefused(ValueError):
    """A case's instruction clip cannot be published. The case is refused and the next seed takes its place."""


@dataclass
class Case:
    key: str
    split: str
    scene_seed: int
    test_case: Any
    step_budget: int
    clips: list[np.ndarray | None] | None
    clip_sha256: list[str | None]
    source: str
    initial_state_sha256: str | None = None
    budget_source: str | None = None
    render_contract: dict | None = None
    provenance: dict | None = None
    instruction_cache: dict[int, str] | None = None


def split_directory(root, key, split):
    from vifbench.eval.splits import normalize_split

    return Path(root) / suite._entry(key)["frozen_name"] / normalize_split(split)


def _path(root, key, split, seed):
    return split_directory(root, key, split) / f"case_{seed}.json"


def _frames(value):
    frames = np.asarray(value)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (224, 224, 3) or not len(frames):
        raise ValueError(f"clip must be uint8 [T,224,224,3], got {frames.dtype} {frames.shape}")
    return frames


def _sha256(frames):
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_identity(test_case, key):
    test_case.validate()
    suite.check_identity(test_case, key)


def _encode_mp4(frames, path):
    """The export settings, one thread. Encoding is not reproducible across CPUs; decoding is, so a clip is encoded once."""
    import imageio_ffmpeg
    from vifbench.envs.export_video import EXPORT_VIDEO as v

    height, width = frames.shape[1:3]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "20", "-i", "-", "-c:v", v["codec"],
                    "-pix_fmt", v["pix_fmt"], "-crf", str(v["crf"]), "-preset", v["preset"], "-g", str(v["g"]),
                    "-threads", "1", "-movflags", "+faststart", str(path)],
                   input=np.ascontiguousarray(frames).tobytes(), check=True)


def _write_clip(directory, stem, index, frames, clip_format):
    source = _sha256(frames)
    if clip_format == "npz":
        filename = f"{stem}.sibling_{index}.npz"
        np.savez_compressed(directory / filename, frames=frames)
        return {"sibling": index, "file": filename, "sha256": source, "source_sha256": source, "n_frames": len(frames),
                "file_sha256": _file_sha256(directory / filename)}
    if clip_format != "mp4":
        raise ValueError(f"unsupported clip format: {clip_format}")
    from vifbench.envs.export_video import EXPORT_VIDEO_ID, MIN_EXPORT_PSNR_DB, psnr_db

    filename = f"{stem}.sibling_{index}.mp4"
    _encode_mp4(frames, directory / filename)
    decoded = _frames(_read_clip(directory / filename))
    if len(decoded) != len(frames):
        raise ClipRefused(f"sibling {index}: encoded {len(frames)} frames, decoded {len(decoded)}")
    quality = psnr_db(frames, decoded)
    if quality < MIN_EXPORT_PSNR_DB:
        raise ClipRefused(f"sibling {index}: {quality:.2f} dB is below the export floor of {MIN_EXPORT_PSNR_DB} dB")
    return {"sibling": index, "file": filename, "sha256": _sha256(decoded), "source_sha256": source,
            "n_frames": len(decoded), "file_sha256": _file_sha256(directory / filename),
            "psnr_db": round(float(quality), 3), "encoding": EXPORT_VIDEO_ID}


def write_case(root, case: Case, render_contract=None, clip_format="npz", admission=None):
    """Write main's frozen record, extended with what an evaluation needs, and the clips beside it.

    The record goes last, so its presence means the case is complete. mp4 is the release format; npz keeps the pixels
    exact for external drivers whose policies look clips up by hash.
    """
    from vifbench.eval import frozen_cases

    _validate_identity(case.test_case, case.key)
    if type(case.step_budget) is not int or case.step_budget < 1:
        raise ValueError("step_budget must be a positive integer")
    path = _path(root, case.key, case.split, case.scene_seed)
    if path.exists():
        raise FileExistsError(f"frozen test case already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = suite._entry(case.key)
    condition = "text" if case.test_case.tasks[0].cell.c == "c1_text" else "video"
    clips = []
    if condition == "text":
        if case.clips is not None:
            raise ValueError("text test cases must not contain video clips")
    else:
        k = case.test_case.k
        if case.clips is None or len(case.clips) != k or len(case.clip_sha256) != k:
            raise ValueError("a frozen video test case requires one clip and hash per sibling")
        for index, value in enumerate(case.clips):
            frames = _frames(value)
            if case.clip_sha256[index] is not None and case.clip_sha256[index] != _sha256(frames):
                raise ValueError(f"clip hash mismatch for sibling {index}")
            clips.append(_write_clip(path.parent, path.stem, index, frames, clip_format))
    record = frozen_cases.freeze(case.test_case, family=entry["family"], split=case.split, seed=case.scene_seed,
                                 mission_type=entry["mission_type"], source=case.provenance or {})
    record.update(condition=condition, step_budget=case.step_budget, budget_source=case.budget_source,
                  render_contract=render_contract, initial_state_sha256=case.initial_state_sha256,
                  instruction_clips=clips, admission=admission or {"status": "admitted"})
    temporary = path.with_name(f".{path.name}.tmp")
    frozen_cases.write(temporary, record)
    os.replace(temporary, path)


def write_refusal(root, key, split, seed, cause, stage):
    """The admission record of a seed that will not be frozen; the next seed in the window takes its place."""
    entry = suite._entry(key)
    path = split_directory(root, key, split) / f"refused_{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": REFUSAL_SCHEMA, "family": entry["family"], "subfamily": key,
                                "split": split, "seed": seed, "status": "refused", "stage": stage, "cause": cause},
                               sort_keys=True) + "\n", encoding="utf-8")


def _read_clip(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return archive["frames"].copy()
    if path.suffix != ".mp4":
        raise ValueError(f"unsupported clip format: {path.suffix}")
    try:
        import av
    except ImportError:
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"cannot open clip: {path}")
            frames = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
    else:
        with av.open(str(path)) as container:
            frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError(f"clip has no frames: {path}")
    return np.stack(frames)


def _read_record(path, key, split, seed):
    record = json.loads(path.read_text(encoding="utf-8"))
    entry = suite._entry(key)
    if record.get("family") != entry["family"] or record.get("split") != split or record.get("seed") != seed:
        raise ValueError("frozen test case identity mismatch")
    condition = record.get("condition")
    if condition is None:
        raise ValueError("record has no instruction clips or step budget; "
                         "complete it with scripts/vif_freeze_cases.py --from")
    budget = record["step_budget"]
    if type(budget) is not int or budget < 1:
        raise ValueError("frozen step_budget must be a positive integer")
    metadata = record["instruction_clips"]
    if condition == "text":
        if metadata:
            raise ValueError("frozen text test case contains clips")
    elif condition != "video" or (any(type(item["sibling"]) is not int for item in metadata)
                                  or sorted(item["sibling"] for item in metadata) != list(range(suite.siblings(key)))):
        raise ValueError("frozen test case requires one clip per sibling")
    return record


def _load_clip(path, item, index):
    filename = item["file"]
    if filename not in (f"{path.stem}.sibling_{index}.npz", f"{path.stem}.sibling_{index}.mp4"):
        raise ValueError("frozen clip filename mismatch")
    for digest in (item["sha256"], item["file_sha256"]):
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError("invalid frozen clip hash")
    if type(item["n_frames"]) is not int or item["n_frames"] < 1:
        raise ValueError("invalid frozen clip frame count")
    clip = path.parent / filename
    if _file_sha256(clip) != item["file_sha256"]:
        raise ValueError(f"frozen clip file changed for sibling {index}")
    frames = _frames(_read_clip(clip))
    if len(frames) != item["n_frames"]:
        raise ValueError(f"frozen clip frame-count mismatch for sibling {index}")
    if _sha256(frames) != item["sha256"]:
        raise ValueError(f"this decoder's pixels differ from the frozen pixels for sibling {index}")
    return frames


def _check_sibling(key, sibling):
    if sibling is not None and (type(sibling) is not int or not 0 <= sibling < suite.siblings(key)):
        raise ValueError(f"sibling must be an index below K={suite.siblings(key)}")


def load_case(root, key, split, seed, sibling=None):
    _check_sibling(key, sibling)
    path = _path(root, key, split, seed)
    from vifbench.eval import frozen_cases

    try:
        record = _read_record(path, key, split, seed)
        test_case = frozen_cases.load(path)
        _validate_identity(test_case, key)
        expected_condition = "text" if test_case.tasks[0].cell.c == "c1_text" else "video"
        if record["condition"] != expected_condition:
            raise ValueError("frozen instruction condition mismatch")
        clips = None if expected_condition == "text" else [None] * test_case.k
        hashes = [None] * test_case.k
        for item in record["instruction_clips"]:
            index = item["sibling"]
            hashes[index] = item["sha256"]
            if sibling is None or sibling == index:
                clips[index] = _load_clip(path, item, index)
        return Case(key, split, seed, test_case, record["step_budget"], clips, hashes, "frozen",
                    record.get("initial_state_sha256"), record.get("budget_source"), record.get("render_contract"))
    except (KeyError, TypeError, OSError, EOFError, ValueError) as exc:
        raise ValueError(f"invalid frozen test case {path}: {exc}") from exc


def check_frozen(root, key, split, seed):
    """Refuse a run before any rollout when a selected record is incomplete. Does not decode clips."""
    path = _path(root, key, split, seed)
    try:
        _read_record(path, key, split, seed)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise ValueError(f"invalid frozen test case {path}: {exc}") from exc


def _seeds_named(parent, pattern, prefix):
    seeds = []
    for path in parent.glob(pattern):
        try:
            seeds.append(int(path.stem[len(prefix):]))
        except ValueError:
            continue
    return sorted(seeds)


def list_frozen(root, key, split):
    return _seeds_named(split_directory(root, key, split), "case_*.json", "case_")


def list_refused(root, key, split):
    """{seed: cause} for the seeds whose admission record refuses them."""
    parent = split_directory(root, key, split)
    return {seed: json.loads((parent / f"refused_{seed}.json").read_text(encoding="utf-8"))["cause"]
            for seed in _seeds_named(parent, "refused_*.json", "refused_")}


def generation_refusal(key, split, seed):
    """The reason generation refuses this environment seed, or None. Only for seeds without a frozen case."""
    from vifbench.eval.splits import CaseRefused

    try:
        suite.generate_case(key, split, seed)
    except CaseRefused as exc:
        return str(exc)
    return None


def select_cases(root, key, split, count, case_seeds=None, allow_generated=False, refusals=None):
    """(seeds, skipped, sources) of the first ``count`` cases of a split. With ``allow_generated``, seeds that have no
    frozen case are generated; one that generation refuses is passed over and its reason stored in ``refusals``."""
    refusals = {} if refusals is None else refusals
    if type(count) is not int or count < 1:
        raise ValueError("case count must be positive")
    published = suite.published_seeds(key, split)
    frozen = set(list_frozen(root, key, split))
    if case_seeds is not None:
        selected = list(case_seeds)
        if (len(selected) != count or any(type(seed) is not int for seed in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("case-seeds must contain exactly count distinct integer seeds")
        for seed in selected:
            if seed not in published:
                if split != "train":
                    raise ValueError(f"scene seed {seed} is outside the published {split} allocation")
                suite.generate_case(key, split, seed).validate()
        skipped = [seed for seed in selected if seed not in frozen]
        if skipped and not allow_generated:
            raise ValueError(f"missing frozen test cases for {key}/{split}: {skipped}")
        for seed in skipped:
            reason = generation_refusal(key, split, seed)
            if reason is not None:
                raise ValueError(f"{key}/{split}: generation refuses seed {seed}: {reason}")
        return selected, skipped, {seed: "frozen" if seed in frozen else "generated" for seed in selected}
    if count > len(published):
        raise ValueError("case count outside the published split")
    refused = set(list_refused(root, key, split))
    selected, skipped = [], []
    for seed in published:
        if seed in frozen:
            selected.append(seed)
            if len(selected) == count:
                break
        else:
            skipped.append(seed)
    # A published seed may be passed over only with a recorded refusal; anything else could be cherry-picking.
    unexplained = [seed for seed in skipped if seed not in refused]
    if selected and not allow_generated and any(seed < selected[-1] for seed in unexplained):
        raise ValueError(f"{key}/{split}: seeds {unexplained} have neither a frozen case nor a refusal record")
    if len(selected) < count:
        if not allow_generated:
            raise ValueError(f"only {len(selected)} frozen test cases available for {key}/{split}; requested {count}")
        for seed in skipped:
            if len(selected) == count:
                break
            if seed in refused:
                continue
            reason = generation_refusal(key, split, seed)
            if reason is None:
                selected.append(seed)
            else:
                refusals[seed] = reason
        if len(selected) < count:
            raise ValueError(f"{key}/{split}: only {len(selected)} admitted seeds in the published split; "
                             f"requested {count}")
        selected_set = set(selected)
        selected = [seed for seed in published if seed in selected_set]
    return selected, skipped, {seed: "frozen" if seed in frozen else "generated" for seed in selected}


def generated_case(key, split, seed, condition, sibling=None, *, instruction_cache_dir=None):
    _check_sibling(key, sibling)
    from . import camera

    camera.environment()
    from vifbench.eval import runner

    with suite.environment(key):
        test_case = suite.generate_case(key, split, seed, condition)
        k = test_case.k
        budgets = [runner._oracle_budget(test_case, index, "robot", control_rate=True) for index in range(k)]
        if any(value != budgets[0] for value in budgets[1:]):
            raise ValueError("siblings have different published step budgets")
        clips = None if condition == "text" else [None] * k
        hashes = [None] * k
        cache_status = {}
        if clips is not None and instruction_cache_dir is not None:
            from vifbench.eval.instruction_cache import reuse_policy_instruction

            view = suite.policy_view(key)
            profile = {"mode": "public_policy", "subfamily": key, "crop": view,
                       "video_hw": [224, 224],
                       "supersample_for_explicit_camera_kwargs": (
                           camera._configured_supersample() if suite.renders_policy_size(key) else None
                       )}
        if clips is not None:
            for index in range(k) if sibling is None else [sibling]:
                if instruction_cache_dir is None:
                    instruction = camera.materialize_live(test_case, index, key)
                    cache_status[index] = "fresh"
                else:
                    instruction, cache_status[index] = reuse_policy_instruction(
                        Path(instruction_cache_dir), test_case, index, profile,
                        lambda: camera.materialize_live(test_case, index, key))
                clips[index] = _frames(instruction.videos[0])
                hashes[index] = _sha256(clips[index])
        budget, budget_source = budgets[0]
        return Case(key, split, seed, test_case, budget, clips, hashes, "generated",
                    budget_source=budget_source, instruction_cache=cache_status or None)

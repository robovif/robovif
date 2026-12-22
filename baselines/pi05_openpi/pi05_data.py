"""Dataset and transforms for pi0.5 on VIF. A module of its own so that torch's spawned loader workers can unpickle them."""
from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
from openpi import transforms

NEUTRAL = "Do the task shown in the video instruction."


def image_keys(cond: str, k: int) -> tuple[str, ...]:
    return ("base_0_rgb",) if cond == "text" else ("base_0_rgb", *[f"instr_{i:02d}" for i in range(k)])


def uniform(n: int, k: int) -> np.ndarray:
    """k indices including both end frames (same rule as vifbench.interface.sampling.uniform)."""
    return np.round(np.linspace(0, n - 1, k)).astype(np.int64)


class VifDataset:
    """One sample = frame t of an episode, its next H actions (zero-motion padding past the end), its prompt.
    Memmaps open lazily so the object pickles small into spawned loader workers."""

    def __init__(self, root: str, horizon: int, cond: str, k: int):
        self.root, self.horizon, self.cond, self.k = pathlib.Path(root), horizon, cond, k
        self.eps = json.loads((self.root / "episodes.json").read_text())["episodes"]
        n = sum(e["length"] for e in self.eps)
        self.episode_slot = np.zeros(n, np.int32)
        self.end = np.zeros(n, np.int64)
        for slot, e in enumerate(self.eps):
            self.episode_slot[e["start"]:e["start"] + e["length"]] = slot
            self.end[e["start"]:e["start"] + e["length"]] = e["start"] + e["length"]
        self._arrays = None

    def _open(self):
        if self._arrays is None:
            r = self.root
            arrays = {"front": np.load(r / "front.npy", mmap_mode="r"), "state": np.load(r / "state.npy", mmap_mode="r"),
                      "action": np.load(r / "action.npy", mmap_mode="r")}
            if self.cond == "video":
                # k uniform frames of the whole clip, both ends included: the same rule the eval client applies
                arrays["instr"] = np.load(r / f"instr{self.k}.npy", mmap_mode="r")
            self._arrays = arrays
        return self._arrays

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_arrays"] = None
        return state

    def __len__(self) -> int:
        return len(self.end)

    def __getitem__(self, i):
        A = self._open()
        i = int(i)
        stop = min(i + self.horizon, int(self.end[i]))
        chunk = np.zeros((self.horizon, A["action"].shape[1]), np.float32)
        chunk[: stop - i] = A["action"][i:stop]
        chunk[stop - i:, -1] = A["action"][stop - 1, -1]  # past the end: no motion, tool command held
        slot = int(self.episode_slot[i])
        out = {"image": np.array(A["front"][i]), "state": np.array(A["state"][i]), "actions": chunk}
        if self.cond == "text":
            out["prompt"] = self.eps[slot]["mission_text"]
        else:
            out["prompt"] = NEUTRAL
            out["instr"] = np.array(A["instr"][slot])
        return out


@dataclasses.dataclass(frozen=True)
class VifInputs(transforms.DataTransformFn):
    cond: str
    k: int

    def __call__(self, data: dict) -> dict:
        keys = image_keys(self.cond, self.k)
        images = {"base_0_rgb": np.asarray(data["image"], np.uint8)}
        if self.cond == "video":
            frames = np.asarray(data["instr"], np.uint8)
            assert frames.shape[0] == self.k, frames.shape
            images.update({key: frames[j] for j, key in enumerate(keys[1:])})
        out = {"state": np.asarray(data["state"], np.float32), "image": images,
               "image_mask": {key: np.True_ for key in keys}}
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], np.float32)
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class VifOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :7])}

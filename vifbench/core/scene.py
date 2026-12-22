from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any


def _mujoco_version() -> str:
    import mujoco

    return str(mujoco.__version__)


def canonicalize(value: Any, path: str = "value") -> Any:
    """Copy a value into the deliberately small canonical-JSON domain."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float")
        return value
    if hasattr(value, "item") and callable(value.item):
        return canonicalize(value.item(), path)
    if isinstance(value, (list, tuple)):
        return [canonicalize(item, f"{path}[]") for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{path} keys must be strings")
        return {
            key: canonicalize(value[key], f"{path}.{key}")
            for key in sorted(value)
        }
    raise TypeError(f"{path} contains unsupported value {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        canonicalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _default_table() -> dict[str, Any]:
    return {"size": [0.24, 0.20, 0.008], "material": "oak", "start_marker": [-0.20, -0.15]}


def _default_camera() -> dict[str, Any]:
    return {
        "name": "test",
        "pos": [0.32, -0.42, 0.42],
        "xyaxes": [0.8, 0.6, 0.0, -0.27, 0.36, 0.89],
        "resolution": [320, 256],
    }


@dataclass
class Scene:
    """Simulator-neutral asset specs and poses for one tabletop layout.

    Each parts entry is ``(assetgen_spec, {"xy": [x, y], "yaw": radians})``.
    """

    parts: list[tuple[dict[str, Any], dict[str, Any]]] = field(default_factory=list)
    table: dict[str, Any] = field(default_factory=_default_table)
    camera: dict[str, Any] = field(default_factory=_default_camera)
    seed: int = 0
    mujoco_version: str = field(default_factory=_mujoco_version)

    def __post_init__(self) -> None:
        normalized: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if not isinstance(self.parts, list):
            raise TypeError("parts must be a list")
        for index, entry in enumerate(self.parts):
            if isinstance(entry, dict):
                spec, pose = entry.get("spec"), entry.get("pose")
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                spec, pose = entry
            else:
                raise ValueError("each part must be a (spec, pose) pair")
            if isinstance(pose, (list, tuple)) and len(pose) == 3:
                pose = {"xy": [pose[0], pose[1]], "yaw": pose[2]}
            if not isinstance(spec, dict) or not isinstance(pose, dict):
                raise TypeError("part specs must be dictionaries and poses must be mappings or (x,y,yaw)")
            spec_copy = canonicalize(spec, f"parts[{index}].spec")
            pose_copy = canonicalize(pose, f"parts[{index}].pose")
            xy = pose_copy.get("xy")
            if not isinstance(xy, list) or len(xy) != 2 or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in xy
            ):
                raise ValueError("part pose.xy must contain two numbers")
            if not isinstance(pose_copy.get("yaw"), (int, float)) or isinstance(
                pose_copy.get("yaw"), bool
            ):
                raise ValueError("part pose.yaw must be numeric (radians)")
            if not isinstance(spec_copy.get("kind"), str):
                raise ValueError("part spec requires an assetgen kind")
            spec_copy.setdefault("id", f"part_{index}")
            normalized.append((spec_copy, pose_copy))
        ids = [spec["id"] for spec, _ in normalized]
        if not all(isinstance(part_id, str) and part_id for part_id in ids):
            raise ValueError("part ids must be non-empty strings")
        if len(ids) != len(set(ids)):
            raise ValueError("part ids must be unique")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer")
        if not isinstance(self.mujoco_version, str) or not self.mujoco_version:
            raise ValueError("mujoco_version must be a non-empty string")
        self.parts = normalized
        self.table = canonicalize(self.table, "table")
        self.camera = canonicalize(self.camera, "camera")
        resolution = self.camera.get("resolution")
        if not isinstance(resolution, list) or len(resolution) != 2 or not all(
            isinstance(value, int) and value > 0 for value in resolution
        ):
            raise ValueError("camera.resolution must contain two positive integers")

    def to_dict(self) -> dict[str, Any]:
        return {
            "parts": [
                {"spec": copy.deepcopy(spec), "pose": copy.deepcopy(pose)}
                for spec, pose in self.parts
            ],
            "table": copy.deepcopy(self.table),
            "camera": copy.deepcopy(self.camera),
            "seed": self.seed,
            "mujoco_version": self.mujoco_version,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Scene:
        mujoco_version = (
            value["mujoco_version"]
            if "mujoco_version" in value
            else _mujoco_version()
        )
        return cls(
            parts=[(entry["spec"], entry["pose"]) for entry in value.get("parts", [])],
            table=value.get("table", _default_table()),
            camera=value.get("camera", _default_camera()),
            seed=value.get("seed", 0),
            mujoco_version=mujoco_version,
        )

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    @property
    def uid(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:16]

    @property
    def scene_uid(self) -> str:
        return self.uid

    def part_ids(self) -> list[str]:
        return [str(spec["id"]) for spec, _ in self.parts]


QueryScene = Scene

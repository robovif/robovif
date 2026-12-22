#!/usr/bin/env python3
"""Reproduce a saved physical action stream and its complete evidence digest."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from vifbench.core.scene import Scene
from vifbench.families.block_build.environment import BlockBuildEnv


def history_digest(frames):
    h = hashlib.sha256()
    for frame in frames:
        h.update(
            json.dumps(
                frame, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        h.update(b"\n")
    return h.hexdigest()


def replay(path):
    with np.load(path, allow_pickle=False) as data:
        scene = Scene.from_dict(json.loads(str(data["scene_json"])))
        actions = data["actions"].copy()
        expected = str(data["history_sha256"])
        budget = int(data["judgement_step"])
    env = BlockBuildEnv(seed=scene.seed, enforce_budget=False)
    try:
        env.step_budget = budget or None
        env.reset(scene)
        for action in actions:
            env.step({"osc": action.tolist()})
        actual = history_digest(env.frames)
        return dict(
            actions=len(actions),
            expected=expected,
            actual=actual,
            exact=actual == expected,
        )
    finally:
        env.close()


if __name__ == "__main__":
    result = replay(sys.argv[1])
    print(json.dumps(result, indent=2))
    if not result["exact"]:
        raise SystemExit(1)

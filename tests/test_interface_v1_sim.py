"""Simulator checks for a simulator machine, excluded from the pure harness checks."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vifbench.interface.contracts import ActionChunk

pytestmark = pytest.mark.sim


class HoldPolicy:
    def reset(self, instruction, seed):
        pass

    def act(self, obs):
        return ActionChunk(np.zeros((16, 7), np.float32), execute=10)


def hold_policy():
    return HoldPolicy()


@pytest.mark.parametrize("key", ["touch_in_order/object", "bookcase_shelves/basic", "wandwork/route"])
def test_policy_frame_is_224_for_every_view(key):
    from vifbench.eval import runner
    from vifbench.interface import camera, suite

    camera.environment()
    with suite.environment(key):
        case = suite.generate_case(key, "heldout_scene", suite.published_seeds(key, "heldout_scene")[0])
        env = camera.public_camera(runner._env("robot", case), key)
        try:
            env.reset(case.test_scene)
            image = np.asarray(camera.policy_image(key, env.policy_observation()["image"]))
        finally:
            env.close()
    assert image.shape == (224, 224, 3) and image.dtype == np.uint8 and image.std() > 0


@pytest.mark.parametrize(
    ("key", "native_size"),
    [("coloring/basic", (224, 224)), ("coloring/advanced", (224, 224))],
)
def test_coloring_renderer_uses_the_subfamily_view_on_reset(key, native_size):
    from vifbench.eval import runner
    from vifbench.interface import camera, suite

    camera.environment()
    with suite.environment(key):
        case = suite.generate_case(key, "heldout_scene", 11000)
        env = camera.public_camera(runner._env("robot", case), key)
        try:
            env.reset(case.test_scene)
            image = np.asarray(camera.policy_image(key, env.policy_observation()["image"]))
            assert (env._renderer.width, env._renderer.height) == native_size
            assert image.shape == (224, 224, 3) and image.dtype == np.uint8
        finally:
            env.close()


def test_hold_policy_workers_one_runs_fixed_budget(tmp_path):
    from vifbench.interface import cases, evaluation

    frozen = cases.generated_case("touch_in_order/object", "heldout_scene", 11000, "text")
    cases_dir = tmp_path / "cases"
    cases.write_case(cases_dir, frozen)
    out = tmp_path / "results"
    summary = evaluation.evaluate(
        factory_spec=("factory", f"{__name__}:hold_policy", {}),
        subfamilies=["touch_in_order/object"], splits=["heldout_scene"], cases=1,
        rollout_seeds=[0], training_seed=0, root_seed=20320261025,
        cases_dir=cases_dir, out=out, workers=1, condition="text")
    rows = [json.loads(line) for line in (out / "rollouts.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and summary["complete"]
    required = {"family", "subfamily", "split", "scene_seed", "case_uid", "sibling",
                "rollout_seed", "training_seed", "status", "outcome", "fulfilled", "progress",
                "controls_used", "step_budget", "policy_decisions", "stop_reason", "case_source",
                "clip_sha256", "initial_state_sha256", "final_state_sha256", "trace_sha256",
                "versions", "wall_s", "policy_s", "certified_runtime"}
    for row in rows:
        assert required <= row.keys()
        assert row["controls_used"] == row["step_budget"] == frozen.step_budget
        assert row["policy_decisions"] == (frozen.step_budget + 9) // 10
        assert row["case_source"] == "frozen"
        assert row["status"] == "budget_exhausted"
        assert row["outcome"] in ("success", "confusion", "fail")
        assert len(row["fulfilled"]) == 3
        assert len(row["final_state_sha256"]) == 64
        assert len(row["trace_sha256"]) == 64

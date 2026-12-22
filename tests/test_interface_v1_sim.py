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
def test_coloring_renderer_uses_the_family_view_on_reset(key, native_size):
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
        families=["touch_in_order/object"], splits=["heldout_scene"], cases=1,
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


def test_workers_one_and_two_touch_in_order_supersample_and_rgb_parity(tmp_path):
    """Fresh subprocesses with VIF_SUPERSAMPLE unset must match across --workers 1 and --workers 2."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    probe_mod = tmp_path / "rgb_probe_policy.py"
    probe_mod.write_text(
        "import hashlib\n"
        "import json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "from vifbench.interface.contracts import ActionChunk\n"
        "class ProbePolicy:\n"
        "    def __init__(self, log_dir):\n"
        "        self.log_dir = Path(log_dir)\n"
        "        self.log_dir.mkdir(parents=True, exist_ok=True)\n"
        "        self.step = 0\n"
        "        self.clip_sha = None\n"
        "        self.obs_hashes = []\n"
        "    def reset(self, instruction, seed):\n"
        "        self.step = 0\n"
        "        self.obs_hashes = []\n"
        "        if instruction.frames is not None:\n"
        "            self.clip_sha = hashlib.sha256(np.ascontiguousarray(instruction.frames).tobytes()).hexdigest()\n"
        "    def act(self, obs):\n"
        "        h = hashlib.sha256(np.ascontiguousarray(obs.image).tobytes()).hexdigest()\n"
        "        self.obs_hashes.append((int(obs.control_index), h))\n"
        "        self.step += 1\n"
        "        if self.step == 1:\n"
        "            return ActionChunk(np.zeros((1, 7), np.float32), execute=1)\n"
        "        out_file = self.log_dir / f'{self.clip_sha or \"text\"}.json'\n"
        "        out_file.write_text(json.dumps({'clip_sha': self.clip_sha, 'obs_hashes': self.obs_hashes}), encoding='utf-8')\n"
        "        return ActionChunk.stop_now()\n"
        "def build(log_dir):\n"
        "    return ProbePolicy(log_dir)\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "instr_cache"

    def run_cli(workers: int, tag: str):
        out_dir = tmp_path / f"run_{tag}"
        log_dir = tmp_path / f"probe_{tag}"
        env = os.environ.copy()
        env.pop("VIF_SUPERSAMPLE", None)
        env["MUJOCO_GL"] = "osmesa"
        env["PYOPENGL_PLATFORM"] = "osmesa"
        py_paths = [str(tmp_path), str(repo_root)]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
        cmd = [
            sys.executable, "-m", "vifbench.interface.cli",
            "--policy", "rgb_probe_policy:build",
            "--policy-arg", f"log_dir={log_dir}",
            "--families", "touch_in_order/object",
            "--splits", "heldout_scene",
            "--cases", "1",
            "--rollout-seeds", "0",
            "--allow-generated",
            "--uncertified-runtime",
            "--instruction-cache-dir", str(cache_dir),
            "--workers", str(workers),
            "--out", str(out_dir),
        ]
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
        run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
        rows = sorted(
            (json.loads(line) for line in (out_dir / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()),
            key=lambda r: r["sibling"],
        )
        probes = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(log_dir.glob("*.json"))}
        return run, rows, probes

    run1, rows1, probes1 = run_cli(1, "w1_cold")
    run2, rows2, probes2 = run_cli(2, "w2_warm")
    for run in (run1, run2):
        rs = run["provenance"]["touch_in_order"]["render_settings"]
        assert rs["VIF_SUPERSAMPLE_env"] == "1"
        assert rs["effective_supersample"] == 1
        assert run["instruction_cache_dir"] == str(cache_dir.resolve())
    assert [r["instruction_cache"] for r in rows1] == ["miss", "miss", "miss"]
    assert [r["instruction_cache"] for r in rows2] == ["hit", "hit", "hit"]
    assert len(list(cache_dir.glob("*/meta.json"))) == 3
    assert [r["clip_sha256"] for r in rows1] == [r["clip_sha256"] for r in rows2]
    assert [r["final_state_sha256"] for r in rows1] == [r["final_state_sha256"] for r in rows2]
    assert [r["trace_sha256"] for r in rows1] == [r["trace_sha256"] for r in rows2]
    assert len(probes1) == 3 and probes1 == probes2

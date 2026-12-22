"""Public harness checks that require neither simulation nor rendering."""
from __future__ import annotations

import hashlib
import inspect
import json
from types import MappingProxyType

import numpy as np
import pytest

from vifbench.interface import cases, results, suite
from vifbench.interface.bridge import RunnerBridge
from vifbench.interface.contracts import ActionChunk, Observation, PolicyOutputInvalid


class LazyFrame:
    def __init__(self):
        self.reads = 0

    def __array__(self, dtype=None, copy=None):
        self.reads += 1
        return np.zeros((224, 224, 3), dtype=dtype or np.uint8)


class ChunkPolicy:
    def __init__(self, *, stop_at=None, reads_image=False, chunk=None):
        self.stop_at, self.reads_image = stop_at, reads_image
        self.chunk = chunk
        self.observations = []
        self.closed = False

    def reset(self, instruction, seed):
        self.instruction, self.seed = instruction, seed

    def act(self, obs):
        assert isinstance(obs, Observation)
        self.observations.append(obs)
        if self.reads_image:
            assert obs.image.shape == (224, 224, 3)
        return self.chunk if self.chunk is not None else ActionChunk(
            np.zeros((16, 7), np.float32), execute=10, stop_at=self.stop_at)

    def close(self):
        self.closed = True


def bridge_for(policy, **kwargs):
    kwargs.setdefault("key", "touch_in_order/object")
    bridge = RunnerBridge(lambda: policy, text="public instruction", step_budget=25,
                          policy_seed=71, **kwargs)
    bridge.set_rollout_seed(93)
    bridge.reset({"test_obs": {"action_contract": None}, "family": "private",
                  "scene_properties": {"secret": True},
                  "instruction": {"meta": {"mission": "private"}}})
    return bridge


def raw(image=None):
    return {"image": image if image is not None else LazyFrame(),
            "state": np.zeros(24), "physical_events": ["private"],
            "episode_time": 99.0,
            "command_memory": MappingProxyType({"position": (1, 2, 3)})}


@pytest.mark.parametrize("reads_image", [False, True])
def test_bridge_execute_counts_and_lazy_image(reads_image):
    policy = ChunkPolicy(reads_image=reads_image)
    bridge = bridge_for(policy)
    frames = [LazyFrame() for _ in range(25)]
    for frame in frames:
        assert bridge.act(raw(frame)) == {"osc": [0.0] * 7, "done": False}
    assert [obs.control_index for obs in policy.observations] == [0, 10, 20]
    assert [obs.remaining for obs in policy.observations] == [25, 15, 5]
    assert sum(frame.reads for frame in frames) == (3 if reads_image else 0)
    assert [frame.reads for frame in frames] == [
        int(reads_image and index in (0, 10, 20)) for index in range(25)]
    diagnostics = bridge.diagnostics()
    assert diagnostics["decisions"] == 3
    assert diagnostics["rows_received"] == 48
    assert diagnostics["rows_executed"] == 25
    assert diagnostics["policy_seconds"] >= 0
    bridge.close()
    assert policy.closed


@pytest.mark.parametrize("stop_at", [0, 4, 10])
def test_bridge_stop_at(stop_at):
    policy = ChunkPolicy(stop_at=stop_at)
    bridge = bridge_for(policy)
    actions = [bridge.act(raw()) for _ in range(stop_at)]
    assert all(action["done"] is False for action in actions)
    assert bridge.act(raw()) == {"done": True}
    assert bridge.act(raw()) == {"done": True}
    assert bridge.diagnostics()["rows_executed"] == stop_at
    assert bridge.diagnostics()["decisions"] == 1


@pytest.mark.parametrize("chunk", [object(),
    ActionChunk(np.zeros((1, 6)), 1), ActionChunk(np.full((1, 7), np.nan), 1),
    ActionChunk(np.full((1, 7), 1.6), 1), ActionChunk(np.zeros((1, 7)), 0)])
def test_bridge_invalid_output_is_runner_invalid_action(chunk):
    from vifbench.eval.runner import _InvalidAction

    bridge = bridge_for(ChunkPolicy(chunk=chunk))
    with pytest.raises(_InvalidAction):
        bridge.act(raw())


def test_bridge_converts_invalid_reply_raised_by_policy():
    from vifbench.eval.runner import _InvalidAction

    class InvalidReplyPolicy(ChunkPolicy):
        def act(self, obs):
            raise PolicyOutputInvalid("wrong reply shape")

    bridge = bridge_for(InvalidReplyPolicy())
    with pytest.raises(_InvalidAction) as caught:
        bridge.act(raw())
    assert isinstance(caught.value.__cause__, PolicyOutputInvalid)
    assert bridge.diagnostics()["decisions"] == 1


def test_bridge_float32_rows_and_clipping():
    values = np.array([[.1, .2, .3, -.4, .5, -.6, 1.2]], dtype=np.float64)
    bridge = bridge_for(ChunkPolicy(chunk=ActionChunk(values, 1)))
    expected = np.clip(values.astype(np.float32), -1, 1)[0].tolist()
    assert bridge.act(raw())["osc"] == expected
    assert bridge.diagnostics()["clipped_values"] == 1


def test_bridge_accepts_array_compatible_actions_without_len():
    class Actions:
        def __array__(self, dtype=None, copy=None):
            return np.zeros((16, 7), dtype=dtype or np.float32)

    bridge = bridge_for(ChunkPolicy(chunk=ActionChunk(Actions(), 10)))
    assert bridge.act(raw())["osc"] == [0.0] * 7
    assert bridge.diagnostics()["rows_received"] == 16


def test_chunk_numeric_overflow_is_invalid_output():
    from vifbench.interface.contracts import validate_chunk

    with pytest.raises(PolicyOutputInvalid, match="not numeric") as caught:
        validate_chunk(ActionChunk([[10**1000] * 7], 1))
    assert isinstance(caught.value.__cause__, OverflowError)


def test_bridge_creates_fresh_policy_on_every_reset():
    policies = []

    def factory():
        policies.append(ChunkPolicy())
        return policies[-1]

    bridge = RunnerBridge(factory, key="touch_in_order/object", text="public", step_budget=25, policy_seed=17)
    for _ in range(2):
        bridge.reset({"test_obs": {"action_contract": None}})
        bridge.act(raw())
        bridge.close()
    assert len(policies) == 2 and policies[0] is not policies[1]
    assert [policy.observations[0].control_index for policy in policies] == [0, 0]
    assert all(policy.closed for policy in policies)


def test_bridge_exposes_only_public_fields():
    class ResetInput:
        def __getitem__(self, key):
            assert key == "test_obs"
            return self

        def get(self, key):
            assert key == "action_contract"
            return MappingProxyType({"nested": MappingProxyType({"rows": (1, 2)})})

    policy = ChunkPolicy()
    bridge = RunnerBridge(lambda: policy, key="touch_in_order/object", text="public", step_budget=4, policy_seed=17)
    bridge.reset(ResetInput())
    bridge.act(raw())
    obs = policy.observations[0]
    assert set(Observation.__slots__) == {
        "lazy_image", "state", "control_index", "remaining", "command_memory"}
    assert not hasattr(obs, "__dict__")
    assert not any(hasattr(obs, name) for name in ("family", "mission", "physical_events", "episode_time"))
    assert obs.command_memory == {"position": [1, 2, 3]}
    assert type(policy.instruction.action_contract) is dict
    assert type(policy.instruction.action_contract["nested"]) is dict
    assert policy.instruction.action_contract["nested"]["rows"] == [1, 2]


def test_bridge_seeds_and_reset_callback():
    policy = ChunkPolicy()
    calls = []
    bridge = bridge_for(policy, on_reset=lambda: calls.append(policy.seed))
    assert list(inspect.signature(bridge.set_rollout_seed).parameters) == ["seed"]
    assert policy.seed == 71
    assert calls == [71]
    bridge = bridge_for(policy, use_rollout_seed=True)
    assert policy.seed == 93


def test_factory_failure_is_retained_for_harness_classification():
    from vifbench.core.oracle import PhysicalActionIncompletableError

    failure = PhysicalActionIncompletableError("factory failure")

    def factory():
        raise failure

    bridge = RunnerBridge(factory, key="touch_in_order/object", text="public", step_budget=1, policy_seed=17)
    with pytest.raises(PhysicalActionIncompletableError):
        bridge.reset({"test_obs": {"action_contract": None}})
    assert bridge.factory_error is failure


@pytest.mark.parametrize("runner_catches", [False, True])
def test_factory_physics_failure_never_becomes_a_score(monkeypatch, runner_catches):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from vifbench.core.oracle import PhysicalActionIncompletableError
    from vifbench.eval import runner
    from vifbench.interface import evaluation

    failure = PhysicalActionIncompletableError("factory failed before any control")

    def factory():
        raise failure

    task = SimpleNamespace(cell=SimpleNamespace(c="c1_text", format=lambda: "a1.b1.c1.d2"),
                           instruction_spec={"text": "public"})
    case = SimpleNamespace(test_case=SimpleNamespace(tasks=[task], uid="fake-case"),
                           step_budget=2, clips=None, clip_sha256=[None] * 3,
                           source="frozen", initial_state_sha256=None, budget_source="test")
    monkeypatch.setattr(evaluation.camera, "environment", lambda: None)
    monkeypatch.setattr(evaluation.camera, "capture_environments", lambda key, callback: nullcontext())
    monkeypatch.setattr(evaluation.case_store, "load_case", lambda *args, **kwargs: case)
    monkeypatch.setattr(evaluation, "build_factory", lambda spec: factory)
    monkeypatch.setattr(runner, "_oracle_budget", lambda *args, **kwargs: (2, "test"))

    def execute(test_case, sibling, instruction, bridge, *args, **kwargs):
        try:
            bridge.reset({"test_obs": {"action_contract": None}})
        except PhysicalActionIncompletableError:
            if not runner_catches:
                raise
        return None, {}, {"status": "physics_invalid"}

    def must_not_score(*args, **kwargs):
        pytest.fail("a factory physics failure reached scoring")

    monkeypatch.setattr(runner, "_execute_rollout_timed", execute)
    monkeypatch.setattr(runner, "_score_executed_rollout", must_not_score)
    monkeypatch.setattr(runner, "_failed_rollout_result", must_not_score)
    job = {"key": "touch_in_order/object", "split": "heldout_scene", "scene_seed": 11000,
           "sibling": 0, "case_source": "frozen", "cases_dir": "unused", "condition": "text",
           "root_seed": 7, "rollout_seed": 0, "training_seed": 0, "use_rollout_seed": False,
           "factory_spec": ("factory", "fake:factory", {}), "versions": {}}
    with pytest.raises(PhysicalActionIncompletableError) as caught:
        evaluation.run_rollout(job)
    assert caught.value is failure


def test_policy_seed_is_independent_of_case_and_sibling():
    from vifbench.interface.evaluation import policy_seed

    root, rollout = 20320261025, 2
    expected = int.from_bytes(hashlib.sha256(f"vif-policy-v1:{root}:{rollout}".encode()).digest()[:8], "big") % (2**63)
    assert policy_seed(root, rollout) == expected
    assert 0 <= expected < 2**63
    assert list(inspect.signature(policy_seed).parameters) == ["root_seed", "rollout_seed"]
    assert policy_seed(root, rollout + 1) != expected


@pytest.mark.parametrize("fulfilled,sibling,outcome", [
    ([True, True, False], 0, "success"), ([True, False, False], 1, "confusion"),
    ([False, False, False], 2, "fail"), ([False, True, False], 1, "success")])
def test_outcome_of(fulfilled, sibling, outcome):
    assert results.outcome_of(fulfilled, sibling) == outcome


GROUP = "touch_in_order/object/heldout_scene"


def row(seed=11000, sibling=0, outcome="success", **kwargs):
    return {"family": "touch_in_order", "subfamily": "object", "split": "heldout_scene",
            "scene_seed": seed, "sibling": sibling, "rollout_seed": 0,
            "outcome": outcome, "progress": 1.0, "status": "budget_exhausted",
            "case_source": "frozen", **kwargs}


def test_summary_counts_unscored_separately_and_strict_appendix():
    rows = [row(sibling=i) for i in range(3)] + [
        row(11001, 0, progress=.5), row(11001, 1, "confusion", progress=.25),
        row(11001, 2, None, progress=None, status="transport_error")]
    summary = results.summarize(rows, {GROUP: 6})
    group = summary["by_key_split"][GROUP]
    assert (summary["scheduled"], summary["scored"], summary["unscored"]) == (6, 5, 1)
    assert not summary["complete"] and not summary["headline_eligible"]
    assert group["unscored_by_status"] == {"transport_error": 1}
    assert (group["success"], group["confusion"], group["fail"]) == (4, 1, 0)
    assert group["success_rate"] == .8 and group["confusion_rate"] == .2
    assert group["mean_progress"] == .75 and group["n_progress"] == 5
    assert group["appendix"] == {"strict": 1.0, "n_strict": 1}
    assert group["case_sources"] == {"frozen": 2}


@pytest.mark.parametrize("source,split,partial,eligible", [
    ("frozen", "heldout_scene", False, True), ("generated", "heldout_scene", False, False),
    ("frozen", "train", False, False), ("frozen", "validation", False, False),
    ("frozen", "heldout_scene", True, False)])
def test_headline_eligibility(source, split, partial, eligible):
    rows = [row(sibling=i, case_source=source, split=split) for i in range(3)]
    summary = results.summarize(rows, 3, selection_partial=partial)
    assert summary["complete"]
    assert summary["headline_eligible"] is eligible


@pytest.mark.parametrize("field", ["initial_state_match", "render_contract_match"])
def test_summary_counts_integrity_mismatches_without_changing_scores(field):
    rows = [row(sibling=0, **{field: False}), row(sibling=1, **{field: True}),
            row(sibling=2)]
    summary = results.summarize(rows, 3)
    assert summary["initial_state_mismatches"] == int(field == "initial_state_match")
    assert summary["render_contract_mismatches"] == int(field == "render_contract_match")
    assert summary["complete"] and summary["scored"] == 3
    assert not summary["headline_eligible"]


def test_summary_unknown_integrity_is_not_a_mismatch():
    summary = results.summarize([row(sibling=i) for i in range(3)], 3)
    assert summary["initial_state_mismatches"] == 0
    assert summary["render_contract_mismatches"] == 0
    assert summary["headline_eligible"]


def report_run(path, training_seed, success, confusion, progress):
    path.mkdir()
    run = {"schema": results.SCHEMA, "policy": {"model": {"name": "test-policy"}},
           "plan": {GROUP: {"seeds": [11000], "skipped": []}},
           "versions": {"code": "abc123", "render_contract": {"shared": 81},
                        "mujoco": "test", "protocol": "vif-policy/1", "schema": results.SCHEMA},
           "condition": "video", "seed_rule": "public-policy-seed",
           "rollout_seeds": [0], "training_seed": training_seed}
    summary = {"schema": results.SCHEMA, "scheduled": 3, "scored": 3,
               "unscored": 0, "complete": True, "headline_eligible": True,
               "by_key_split": {GROUP: {"scheduled": 3, "scored": 3, "unscored": 0,
                   "success_rate": success, "confusion_rate": confusion, "fail_rate": 0,
                   "mean_progress": progress, "n_progress": 3,
                   "success": round(3 * success), "confusion": round(3 * confusion), "fail": 0}}}
    (path / "run.json").write_text(json.dumps(run))
    (path / "summary.json").write_text(json.dumps(summary))
    rows = [row(sibling=i, key="touch_in_order/object", case_uid="frozen-case",
                clip_sha256=str(i) * 64, training_seed=training_seed) for i in range(3)]
    (path / "rollouts.jsonl").write_text("".join(json.dumps(item) + "\n" for item in rows))
    return path


def test_report_means_over_training_seeds(tmp_path):
    dirs = [report_run(tmp_path / str(i), i, s, 1-s, p)
            for i, (s, p) in enumerate([(1.0, 1.0), (.5, .5), (0.0, .25)])]
    report = results.report(dirs)
    assert report["by_key_split"][GROUP] == {
        "success": 50.0, "confusion": 50.0, "fail": 0.0, "progress": 58.3}
    assert report["appendix"]["training_seeds"] == [0, 1, 2]
    assert len(report["appendix"]["by_key_split"][GROUP]["per_seed"]) == 3
    assert not report.get("draft", False)


@pytest.mark.parametrize("field", ["policy", "cases", "code", "render_contract", "mujoco",
                                  "protocol", "schema", "condition", "seed_rule",
                                  "rollout_seeds", "training_seed"])
def test_report_refuses_mixed_runs(tmp_path, field):
    dirs = [report_run(tmp_path / str(i), i, 1, 0, 1) for i in range(3)]
    path = dirs[1] / "run.json"
    run = json.loads(path.read_text())
    if field == "policy":
        run["policy"]["model"]["name"] = "other"
    elif field == "cases":
        run["plan"][GROUP]["seeds"] = [11001]
    elif field in ("code", "render_contract", "mujoco", "protocol", "schema"):
        run["versions"][field] = "other"
    elif field in ("condition", "seed_rule"):
        run[field] = "other"
    else:
        run[field] = [1] if field == "rollout_seeds" else 0
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError):
        results.report(dirs)
    if field != "training_seed":
        with pytest.raises(ValueError):
            results.report(dirs, allow_incomplete=True)


@pytest.mark.parametrize("field,value", [
    ("scene_seed", 11001), ("case_uid", "other-case"),
    ("sibling", 1), ("clip_sha256", "f" * 64)])
def test_report_refuses_different_row_case_identities(tmp_path, field, value):
    dirs = [report_run(tmp_path / str(i), i, 1, 0, 1) for i in range(3)]
    path = dirs[1] / "rollouts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0][field] = value
    path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    for allow_incomplete in (False, True):
        with pytest.raises(ValueError, match="case identities"):
            results.report(dirs, allow_incomplete=allow_incomplete)


def test_report_compares_case_sets_and_policy_name_only(tmp_path):
    dirs = [report_run(tmp_path / str(i), i, 1, 0, 1) for i in range(3)]
    for i, directory in enumerate(dirs):
        path = directory / "run.json"
        run = json.loads(path.read_text())
        run["policy"].update(checkpoint=f"seed-{i}", weights_sha256=str(i) * 64,
                             checkpoint_receipt_sha256=str(i + 1) * 64, step=i + 100)
        path.write_text(json.dumps(run))
        path = directory / "rollouts.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(reversed(lines)) + "\n" + lines[0] + "\n")
    assert not results.report(dirs).get("draft", False)


@pytest.mark.parametrize("training_seeds", [[0], [0, 1], [0, 1, 2, 3], [0, 0, 1]])
def test_report_requires_exactly_three_distinct_training_seeds(tmp_path, training_seeds):
    dirs = [report_run(tmp_path / str(i), seed, 1, 0, 1)
            for i, seed in enumerate(training_seeds)]
    with pytest.raises(ValueError, match="three distinct training seeds"):
        results.report(dirs)
    report = results.report(dirs, allow_incomplete=True)
    assert report["draft"] is True
    assert any("three distinct training seeds" in reason for reason in report["draft_reasons"])


def test_report_requires_every_summary_to_be_headline_eligible(tmp_path):
    dirs = [report_run(tmp_path / str(i), i, 1, 0, 1) for i in range(3)]
    path = dirs[1] / "summary.json"
    summary = json.loads(path.read_text())
    summary["headline_eligible"] = False
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="headline eligible"):
        results.report(dirs)
    report = results.report(dirs, allow_incomplete=True)
    assert report["draft"] is True
    assert any("headline eligible" in reason for reason in report["draft_reasons"])


def test_cli_report_finishes_with_draft_reasons(tmp_path, capsys):
    from vifbench.interface.cli import report_main

    directory = report_run(tmp_path / "run", 0, 1, 0, 1)
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    summary["headline_eligible"] = False
    path.write_text(json.dumps(summary))
    output = tmp_path / "report.json"
    assert report_main([str(directory), "--allow-incomplete", "--json", str(output)]) == 0
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert last_line.startswith("Draft:")
    assert "three distinct training seeds" in last_line and "headline eligible" in last_line
    assert json.loads(output.read_text())["draft"] is True


def test_report_refuses_incomplete_unless_requested(tmp_path):
    directory = report_run(tmp_path / "run", 0, 1, 0, 1)
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    summary["complete"] = False
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        results.report([directory])
    assert GROUP in results.report([directory], allow_incomplete=True)["by_key_split"]


def test_report_refuses_summary_count_differing_from_run_plan(tmp_path):
    directory = report_run(tmp_path / "run", 0, 1, 0, 1)
    path = directory / "summary.json"
    summary = json.loads(path.read_text())
    summary["scheduled"] = summary["scored"] = 2
    summary["by_key_split"][GROUP]["scheduled"] = 2
    summary["by_key_split"][GROUP]["scored"] = 2
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        results.report([directory])


@pytest.fixture
def frozen_case():
    from vifbench.core.axes import Cell
    from vifbench.core.scene import Scene
    from vifbench.core.test_case import Task, TestCase

    scene = Scene(parts=[({"kind": "toy", "id": name}, {"xy": [0, 0], "yaw": 0})
                         for name in ("a", "b", "c")], seed=11000, mujoco_version="test")
    tasks = [Task({"family": "touch_in_order", "selection": ["a", "b", "c"],
                   "order": order}, Cell.parse("a1.b1.c2.d2"),
                  {"instruction_scenes": [scene.to_dict()], "scripts": [[]]})
             for order in (["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"])]
    test_case = TestCase(scene, tasks, [scene])
    test_case.validate()
    clips = [np.full((1, 224, 224, 3), i, np.uint8) for i in range(3)]
    return cases.Case(key="touch_in_order/object", split="heldout_scene", scene_seed=11000,
                      test_case=test_case, step_budget=25, clips=clips,
                      clip_sha256=[hashlib.sha256(clip.tobytes()).hexdigest() for clip in clips],
                      source="generated", initial_state_sha256=None, budget_source="test")


@pytest.mark.parametrize("render_contract", [None, {
    "family": "touch_in_order", "shared": 81, "version": 23, "runtime": {"backend": "mock"}}])
def test_frozen_case_roundtrip_and_sibling_loading(tmp_path, frozen_case, render_contract):
    cases.write_case(tmp_path, frozen_case, render_contract=render_contract)
    loaded = cases.load_case(tmp_path, frozen_case.key, frozen_case.split, 11000)
    assert loaded.test_case.uid == frozen_case.test_case.uid
    assert loaded.source == "frozen"
    assert loaded.clip_sha256 == frozen_case.clip_sha256
    assert loaded.render_contract == render_contract
    for actual, expected in zip(loaded.clips, frozen_case.clips):
        np.testing.assert_array_equal(actual, expected)
    single = cases.load_case(tmp_path, frozen_case.key, frozen_case.split, 11000, sibling=1)
    assert single.render_contract == render_contract
    assert single.clips[0] is None and single.clips[2] is None
    np.testing.assert_array_equal(single.clips[1], frozen_case.clips[1])
    assert cases.list_frozen(tmp_path, frozen_case.key, frozen_case.split) == [11000]
    with pytest.raises((ValueError, FileExistsError)):
        cases.write_case(tmp_path, frozen_case)


@pytest.mark.parametrize("tamper", ["uid", "clip", "family"])
def test_frozen_case_refuses_tampering(tmp_path, frozen_case, tamper):
    cases.write_case(tmp_path, frozen_case)
    path = tmp_path / "touch_object/heldout_scene/case_11000.json"
    if tamper == "clip":
        np.savez_compressed(path.with_name("case_11000.sibling_1.npz"), frames=np.full((1, 224, 224, 3), 9, np.uint8))
    else:
        data = json.loads(path.read_text())
        data["uid" if tamper == "uid" else "family"] = "tampered"
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        cases.load_case(tmp_path, frozen_case.key, frozen_case.split, 11000)


def rollout_job(**changes):
    return {"key": "touch_in_order/object", "split": "heldout_scene", "scene_seed": 11000,
            "sibling": 0, "case_source": "generated", "cases_dir": "unused", "condition": "video",
            "root_seed": 7, "rollout_seed": 0, "training_seed": 0, "use_rollout_seed": False,
            "factory_spec": ("factory", "fake:factory", {}),
            "versions": {"render_contract": {"shared": 81, "touch_in_order": 23}}, **changes}


@pytest.mark.parametrize("frozen,current,expected", [
    ({"shared": 81, "touch_in_order": 23}, {"shared": 81, "touch_in_order": 23}, True),
    ({"family": "touch_in_order", "shared": 81, "version": 23, "runtime": "old"},
     {"shared": 81, "touch_in_order": 23, "organize": 9}, True),
    ({"shared": 80, "version": 23}, {"shared": 81, "touch_in_order": 23}, False),
    ({"shared": 81, "version": 22}, {"shared": 81, "touch_in_order": 23}, False),
    ({"shared": 80}, {"shared": 81, "touch_in_order": 23}, False),
    ({}, {"shared": 81, "touch_in_order": 23}, False),
    (None, {"shared": 81, "touch_in_order": 23}, None),
    ({"shared": 81, "version": 23}, None, None)])
def test_result_row_compares_render_contract_versions_only(frozen_case, frozen, current, expected):
    from types import SimpleNamespace
    from vifbench.interface import evaluation

    frozen_case.render_contract = frozen
    result = SimpleNamespace(run_info={"status": "budget_exhausted"},
                             row=[SimpleNamespace(success=True, progress=1.0)] * 3)
    output = evaluation._result_row(rollout_job(versions={"render_contract": current}),
                                    frozen_case, result, started=0)
    assert output.get("render_contract_match") is expected


@pytest.mark.parametrize("source", ["frozen", "generated"])
def test_cache_status_and_frozen_integrity_do_not_change_score(monkeypatch, frozen_case, source):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from vifbench.eval import runner
    from vifbench.interface import evaluation

    frozen_case.source = source
    monkeypatch.setattr(evaluation.camera, "environment", lambda: None)
    monkeypatch.setattr(evaluation.camera, "capture_environments", lambda key, callback: nullcontext())
    monkeypatch.setattr(evaluation.suite, "environment", lambda key: nullcontext())
    monkeypatch.setattr(evaluation.case_store, "load_case", lambda *args, **kwargs: frozen_case)
    monkeypatch.setattr(evaluation, "build_factory", lambda spec: ChunkPolicy)
    monkeypatch.setattr(evaluation, "initial_state_sha256", lambda env: "current-state")
    monkeypatch.setattr(runner, "_oracle_budget", lambda *args, **kwargs: (25, "test"))

    def execute(test_case, sibling, instruction, bridge, *args, **kwargs):
        bridge.reset({"test_obs": {"action_contract": None}})
        return [], {}, {"status": "budget_exhausted"}

    monkeypatch.setattr(runner, "_execute_rollout_timed", execute)
    monkeypatch.setattr(runner, "_score_executed_rollout", lambda case, trajectory, state, info:
                        SimpleNamespace(run_info=info,
                                        row=[SimpleNamespace(success=True, progress=1.0)] * 3))
    if source == "frozen":
        frozen_case.render_contract = {"shared": 80, "version": 22}
        frozen_case.initial_state_sha256 = "frozen-state"
    else:
        def generated(*args, **kwargs):
            assert kwargs == {"sibling": 0, "instruction_cache_dir": "/cache"}
            frozen_case.instruction_cache = {0: "hit"}
            return frozen_case

        monkeypatch.setattr(evaluation.case_store, "generated_case", generated)
    output = evaluation.run_rollout(rollout_job(case_source=source, instruction_cache_dir="/cache"))
    assert output["outcome"] == "success"
    if source == "frozen":
        assert output["initial_state_match"] is False
        assert output["render_contract_match"] is False
        assert "instruction_cache" not in output
    else:
        assert output["instruction_cache"] == "hit"


@pytest.mark.parametrize("error_name", ["oracle", "motion", "render"])
def test_generated_instruction_failures_are_unscored_render_errors(monkeypatch, frozen_case, error_name):
    from contextlib import nullcontext
    from vifbench.core.oracle import OracleIncompletableError
    from vifbench.eval import runner
    from vifbench.interface import evaluation
    from vifbench.motion.solver import MotionPlanningError

    error_type = {"oracle": OracleIncompletableError, "motion": MotionPlanningError,
                  "render": runner._RenderFailure}[error_name]
    failure = error_type("instruction materialization failed")
    frozen_case.clips, frozen_case.clip_sha256 = None, [None] * 3
    monkeypatch.setattr(evaluation.camera, "environment", lambda: None)
    monkeypatch.setattr(evaluation.suite, "environment", lambda key: nullcontext())

    def materialize(*args, **kwargs):
        raise failure

    metadata_jobs, failures = [], []

    def metadata(job):
        metadata_jobs.append(job)
        return frozen_case

    failed_rollout = runner._failed_rollout_result

    def failed(case, exc, *, status=None):
        failures.append((case, exc, status))
        return failed_rollout(case, exc, status=status)

    monkeypatch.setattr(evaluation.case_store, "generated_case", materialize)
    monkeypatch.setattr(evaluation, "_metadata_case", metadata)
    monkeypatch.setattr(runner, "_failed_rollout_result", failed)
    monkeypatch.setattr(evaluation, "build_factory", lambda spec: pytest.fail("policy was created"))
    job = rollout_job()
    output = evaluation.run_rollout(job)
    assert metadata_jobs == [job]
    assert failures == [(frozen_case.test_case, failure, runner.STATUS_RENDER_ERROR)]
    assert output["status"] == "render_error"
    assert output["outcome"] is output["fulfilled"] is output["progress"] is None
    assert output["case_uid"] == frozen_case.test_case.uid
    assert output["step_budget"] == 25 and output["controls_used"] == 0
    assert output["case_source"] == "generated"
    assert output["failure_type"] == error_type.__name__


@pytest.mark.parametrize("error_name", ["value", "runtime", "invalid_action"])
def test_generated_materialization_other_exceptions_propagate(monkeypatch, error_name):
    from contextlib import nullcontext
    from vifbench.eval import runner
    from vifbench.interface import evaluation

    failure = {"value": ValueError, "runtime": RuntimeError,
               "invalid_action": runner._InvalidAction}[error_name]("unexpected failure")
    monkeypatch.setattr(evaluation.camera, "environment", lambda: None)
    monkeypatch.setattr(evaluation.suite, "environment", lambda key: nullcontext())

    def materialize(*args, **kwargs):
        raise failure

    monkeypatch.setattr(evaluation.case_store, "generated_case", materialize)
    monkeypatch.setattr(evaluation, "_metadata_case", lambda job: pytest.fail("metadata was generated"))
    with pytest.raises(type(failure)) as caught:
        evaluation.run_rollout(rollout_job())
    assert caught.value is failure


def test_selection_replaces_absent_case_with_next_published(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "published_seeds", lambda key, split: [1, 2, 3, 4])
    monkeypatch.setattr(cases, "list_frozen", lambda root, key, split: [2, 4])
    monkeypatch.setattr(cases, "list_refused", lambda root, key, split: {1: {"type": "x"}, 3: {"type": "x"}})
    seeds, skipped, sources = cases.select_cases(tmp_path, "touch_in_order/object", "heldout_scene", 2)
    assert seeds == [2, 4] and skipped == [1, 3]
    assert all(value == "frozen" for value in (sources.values() if isinstance(sources, dict) else sources))
    with pytest.raises(ValueError):
        cases.select_cases(tmp_path, "touch_in_order/object", "heldout_scene", 3)


def test_selection_refuses_a_gap_without_a_refusal_record(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "published_seeds", lambda key, split: [1, 2, 3, 4])
    monkeypatch.setattr(cases, "list_frozen", lambda root, key, split: [2, 4])
    monkeypatch.setattr(cases, "list_refused", lambda root, key, split: {1: {"type": "x"}})
    with pytest.raises(ValueError, match="neither a frozen case nor a refusal"):
        cases.select_cases(tmp_path, "touch_in_order/object", "heldout_scene", 2)
    assert cases.select_cases(tmp_path, "touch_in_order/object", "heldout_scene", 1)[0] == [2]


def test_generated_selection_passes_over_a_seed_generation_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "published_seeds", lambda key, split: [1, 2, 3, 4])
    monkeypatch.setattr(cases, "list_frozen", lambda root, key, split: [])
    monkeypatch.setattr(cases, "list_refused", lambda root, key, split: {})
    monkeypatch.setattr(cases, "generation_refusal", lambda key, split, seed: "crosses a zone" if seed == 2 else None)
    refusals = {}
    seeds, _, sources = cases.select_cases(tmp_path, "touch_in_order/spatial", "heldout_scene", 2,
                                           allow_generated=True, refusals=refusals)
    assert seeds == [1, 3] and refusals == {2: "crosses a zone"} and set(sources.values()) == {"generated"}
    with pytest.raises(ValueError, match="refuses seed 2"):
        cases.select_cases(tmp_path, "touch_in_order/spatial", "heldout_scene", 2, case_seeds=[1, 2],
                           allow_generated=True)
    with pytest.raises(ValueError, match="only 3 admitted"):
        cases.select_cases(tmp_path, "touch_in_order/spatial", "heldout_scene", 4, allow_generated=True)


def test_refusal_record_names_the_cause_and_lists(tmp_path):
    cause = {"type": "_RenderFailure", "message": "pour instruction oracle failed"}
    cases.write_refusal(tmp_path, "touch_in_order/object", "heldout_scene", 11046, cause, "instruction_render")
    assert cases.list_refused(tmp_path, "touch_in_order/object", "heldout_scene") == {11046: cause}
    record = json.loads((tmp_path / "touch_object/heldout_scene/refused_11046.json").read_text())
    assert record["status"] == "refused" and record["stage"] == "instruction_render"
    assert cases.list_frozen(tmp_path, "touch_in_order/object", "heldout_scene") == []


def test_bare_record_of_mains_format_is_refused_with_the_remedy(tmp_path, frozen_case):
    from vifbench.eval import frozen_cases

    record = frozen_cases.freeze(frozen_case.test_case, family="touch_in_order", split="heldout_scene", seed=11000)
    frozen_cases.write(tmp_path / "touch_object/heldout_scene/case_11000.json", record)
    with pytest.raises(ValueError, match="vif_freeze_cases.py --from"):
        cases.check_frozen(tmp_path, "touch_in_order/object", "heldout_scene", 11000)
    with pytest.raises(ValueError, match="vif_freeze_cases.py --from"):
        cases.load_case(tmp_path, "touch_in_order/object", "heldout_scene", 11000)


def test_written_record_loads_through_mains_reader(tmp_path, frozen_case):
    from vifbench.eval import frozen_cases

    cases.write_case(tmp_path, frozen_case)
    loaded = frozen_cases.load(tmp_path / "touch_object/heldout_scene/case_11000.json")
    assert loaded.uid == frozen_case.test_case.uid


def _smooth_clip(count=30):
    y, x = np.mgrid[0:224, 0:224]
    return np.stack([np.stack([(x + 2 * i) // 2, (y + i) // 2, np.full((224, 224), 60 + i)], -1)
                     for i in range(count)]).astype(np.uint8)


def test_mp4_clip_roundtrip_verifies_bytes_and_pixels(tmp_path, frozen_case):
    pytest.importorskip("imageio_ffmpeg")
    from dataclasses import replace

    clips = [_smooth_clip() for _ in range(3)]
    case = replace(frozen_case, clips=clips, clip_sha256=[None] * 3)
    cases.write_case(tmp_path, case, clip_format="mp4")
    path = tmp_path / "touch_object/heldout_scene/case_11000.json"
    item = json.loads(path.read_text())["instruction_clips"][1]
    assert item["file"] == "case_11000.sibling_1.mp4" and item["n_frames"] == 30 and item["psnr_db"] >= 40
    assert item["source_sha256"] == hashlib.sha256(clips[1].tobytes()).hexdigest()
    loaded = cases.load_case(tmp_path, case.key, case.split, 11000, sibling=1)
    assert loaded.clip_sha256[1] == item["sha256"] and loaded.clips[1].shape == (30, 224, 224, 3)
    clip = path.with_name(item["file"])
    clip.write_bytes(clip.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="clip file changed"):
        cases.load_case(tmp_path, case.key, case.split, 11000, sibling=1)


def test_mp4_below_the_quality_floor_is_a_refusal_and_leaves_no_record(tmp_path, frozen_case, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    from dataclasses import replace

    from vifbench.envs import export_video

    monkeypatch.setattr(export_video, "MIN_EXPORT_PSNR_DB", 200.0)
    case = replace(frozen_case, clips=[_smooth_clip() for _ in range(3)], clip_sha256=[None] * 3)
    with pytest.raises(cases.ClipRefused):
        cases.write_case(tmp_path, case, clip_format="mp4")
    assert cases.list_frozen(tmp_path, case.key, case.split) == []


@pytest.fixture
def fake_evaluation(tmp_path, monkeypatch):
    from vifbench import render_contract
    from vifbench.eval import runner
    from vifbench.interface import evaluation

    monkeypatch.setattr(evaluation.camera, "environment", lambda: None)
    monkeypatch.setenv("VIF_SOURCE_COMMIT", "test-commit")
    monkeypatch.setattr(runner, "_git_provenance", lambda: {"commit": "test-commit"})
    monkeypatch.setattr(runner, "build_provenance", lambda **kwargs: {
        "package_versions": {"mujoco": "test"}, "runtime_digest": "test-runtime",
        "render_settings": {"backend": "mock"}})
    monkeypatch.setattr(render_contract, "contract", lambda family: {"shared": 81, "version": 23})
    monkeypatch.setattr(evaluation.case_store, "check_frozen", lambda *args, **kwargs: None)
    monkeypatch.setattr(evaluation.case_store, "select_cases", lambda *args, **kwargs:
                        ([11000], [], {11000: "frozen"}))
    calls = []

    def execute(job):
        unscored = job["sibling"] == 1 and 1 not in calls
        calls.append(job["sibling"])
        return results.rollout_row(
            key=job["key"], split=job["split"], scene_seed=job["scene_seed"],
            case_uid="mock-case", sibling=job["sibling"], rollout_seed=job["rollout_seed"],
            training_seed=job["training_seed"], status="transport_error" if unscored else "budget_exhausted",
            outcome=None if unscored else "success", fulfilled=None if unscored else [True] * 3,
            progress=None if unscored else 1.0, controls_used=0 if unscored else 25,
            step_budget=25, versions=job["versions"])

    monkeypatch.setattr(evaluation, "run_rollout", execute)
    kwargs = dict(factory_spec=("factory", "mock:factory", {}), families=["touch_in_order/object"],
                  splits=["heldout_scene"], cases=1, rollout_seeds=[0], training_seed=0,
                  root_seed=7, cases_dir=tmp_path / "cases", out=tmp_path / "out", workers=1)
    return evaluation, kwargs, calls


@pytest.mark.parametrize("explicit,env,allow_generated,condition,expected", [
    (None, None, True, "video", None),
    (None, "env", True, "video", "env"),
    ("explicit", "env", True, "video", "explicit"),
    ("", "env", True, "video", None),
    ("explicit", "env", False, "video", None),
    ("explicit", "env", True, "text", None),
])
def test_evaluation_cache_directory_precedence(fake_evaluation, monkeypatch, tmp_path,
                                               explicit, env, allow_generated, condition, expected):
    evaluation, kwargs, _ = fake_evaluation
    name = "VIFBENCH_INSTRUCTION_CACHE_DIR"
    if env is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, str(tmp_path / env))
    if explicit:
        explicit = str(tmp_path / explicit)
    evaluation.evaluate(**kwargs, allow_generated=allow_generated, condition=condition,
                        instruction_cache_dir=explicit)
    run = json.loads((kwargs["out"] / "run.json").read_text())
    assert run["instruction_cache_dir"] == (str(tmp_path / expected) if expected else None)
    assert not (tmp_path / "env").exists() and not (tmp_path / "explicit").exists()


def test_resume_reruns_only_unscored_rows(fake_evaluation):
    evaluation, kwargs, calls = fake_evaluation
    first = evaluation.evaluate(**kwargs)
    assert (first["scored"], first["unscored"], first["complete"]) == (2, 1, False)
    assert calls == [0, 1, 2]
    path = kwargs["out"] / "rollouts.jsonl"
    assert len(path.read_text().splitlines()) == 3
    resumed = evaluation.evaluate(**kwargs, resume=True)
    assert (resumed["scored"], resumed["unscored"], resumed["complete"]) == (3, 0, True)
    assert calls == [0, 1, 2, 1]
    assert len(path.read_text().splitlines()) == 4
    assert evaluation.evaluate(**kwargs, resume=True) == resumed
    assert calls == [0, 1, 2, 1]
    assert len(path.read_text().splitlines()) == 4


def test_missing_case_refuses_before_rollouts_or_run_file(fake_evaluation, monkeypatch):
    evaluation, kwargs, calls = fake_evaluation

    def missing(*args, **kwargs):
        raise ValueError("missing frozen test case")

    monkeypatch.setattr(evaluation.case_store, "select_cases", missing)
    with pytest.raises(ValueError, match="missing frozen"):
        evaluation.evaluate(**kwargs)
    assert calls == []
    assert not kwargs["out"].exists()


@pytest.mark.parametrize("extra", [[], ["--server", "x", "--policy", "x:y"],
    ["--policy", "x:y", "--all-families", "--cases", "0"],
    ["--policy", "x:y", "--all-families", "--workers", "0"],
    ["--policy", "x:y", "--families", "unknown/key"],
    ["--policy", "x:y", "--all-subfamilies", "--cases", "0"],
    ["--policy", "x:y", "--subfamilies", "unknown/key"],
    ["--policy", "x:y", "--families", "touch_in_order/object", "--subfamilies", "touch_in_order/object", "--quick"],
    ["--policy", "x:y", "--all-families", "--all-subfamilies", "--quick"],
    ["--policy", "x:y", "--suite", "result", "--subfamilies", "touch_in_order/object", "--quick"]])
def test_cli_argument_errors(tmp_path, extra):
    from vifbench.interface.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--cases-dir", str(tmp_path), "--out", str(tmp_path / "out"), *extra])
    assert error.value.code != 0


def _freeze_script():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "vif_freeze_cases", Path(__file__).resolve().parents[1] / "scripts/vif_freeze_cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_freeze_refuses_an_unrenderable_clip_and_stops_on_anything_else(tmp_path, monkeypatch):
    from vifbench.eval import runner

    script = _freeze_script()
    job = (str(tmp_path), "touch_in_order/object", "heldout_scene", 11000, None, "mp4")

    def render_failure(*args):
        raise runner._RenderFailure("no clip")

    monkeypatch.setattr(script, "_generate", render_failure)
    assert script._freeze_one(job) == ("refused", "instruction_render", {"type": "_RenderFailure", "message": "no clip"})

    def bug(*args):
        raise KeyError("a bug, not a bad case")

    monkeypatch.setattr(script, "_generate", bug)
    with pytest.raises(KeyError):
        script._freeze_one(job)


def test_manifest_names_the_replacement_and_a_shortfall(tmp_path, monkeypatch, frozen_case):
    script = _freeze_script()
    key, split = frozen_case.key, frozen_case.split
    cases.write_case(tmp_path, frozen_case)
    cases.write_refusal(tmp_path, key, split, 11001, {"type": "x", "message": "y"}, "instruction_render")
    from dataclasses import replace

    cases.write_case(tmp_path, replace(frozen_case, scene_seed=11002))
    manifest = script._write_manifest(tmp_path, key, split, [11000, 11001, 11002], 2)
    assert manifest["admitted"] == [11000, 11002] and manifest["short_by"] == 0
    assert manifest["replaced_by"] == {"11001": 11002} and "case_11002.json" in manifest["files"]
    manifest = script._write_manifest(tmp_path, key, split, [11000, 11001], 2)
    assert manifest["short_by"] == 1 and manifest["replaced_by"] == {"11001": None}


def test_bridge_trace_keeps_executed_commands_and_sparse_states():
    bridge = bridge_for(ChunkPolicy(), keep_trace=True)
    state = np.arange(24, dtype=np.float64)
    for _ in range(25):
        bridge.act({**raw(), "state": state})
    trace = bridge.trace()
    assert trace["commands"] == [[0.0] * 7] * 25
    assert set(trace["states"]) == {"0"}
    assert trace["states"]["0"] == state.tolist()
    assert trace["last_state"] == state.tolist()
    assert trace["state_every"] == 100


def test_bridge_keeps_no_trace_by_default():
    bridge = bridge_for(ChunkPolicy())
    bridge.act(raw())
    assert bridge.trace()["commands"] == []
    assert bridge.trace()["states"] == {}


def test_twenty_two_families_with_their_sibling_counts():
    assert len(suite.FAMILIES) == 22
    assert suite.SUBFAMILIES is suite.FAMILIES
    assert {key: suite.siblings(key) for key in suite.FAMILIES if suite.siblings(key) != 3} == {"jump_start/basic": 2}


def test_check_identity_refuses_a_case_of_another_family():
    from types import SimpleNamespace

    def case(missions):
        return SimpleNamespace(k=len(missions), tasks=[SimpleNamespace(mission=m) for m in missions])

    suite.check_identity(case([{"order": [0]}] * 3), "touch_in_order/object")
    with pytest.raises(ValueError):
        suite.check_identity(case([{"level": "hard"}] * 3), "touch_in_order/object")
    suite.check_identity(case([{"family": "jump_start", "mission_type": "easy"}] * 2), "jump_start/basic")
    with pytest.raises(ValueError, match="K=2"):
        suite.check_identity(case([{"family": "jump_start", "mission_type": "easy"}] * 3), "jump_start/basic")
    coloring = {"family": "coloring", "mission_type": "color_regions"}
    suite.check_identity(case([coloring] * 3), "coloring/advanced")
    suite.check_identity(case([dict(coloring, level="easy")] * 3), "coloring/basic")
    with pytest.raises(ValueError, match="advanced"):
        suite.check_identity(case([coloring] * 3), "coloring/basic")
    with pytest.raises(ValueError, match="basic"):
        suite.check_identity(case([dict(coloring, level="easy")] * 3), "coloring/advanced")


def test_two_sibling_outcomes_and_strict():
    assert results.outcome_of([False, True], 1) == "success"
    assert results.outcome_of([True, False], 1) == "confusion"
    rows = [results.rollout_row(key="jump_start/basic", split="heldout_scene", scene_seed=20000, case_uid="c",
                                sibling=i, rollout_seed=0, training_seed=0, status="budget_exhausted",
                                outcome="success", fulfilled=[i == 0, i == 1], progress=1.0, controls_used=1,
                                step_budget=1) for i in range(2)]
    summary = results.summarize(rows, {"jump_start/basic/heldout_scene": 2})
    group = summary["by_key_split"]["jump_start/basic/heldout_scene"]
    assert group["appendix"] == {"strict": 1.0, "n_strict": 1}


def test_uncertified_runtime_warns_and_blocks_headline(monkeypatch):
    from vifbench import runtime_certification as rc

    monkeypatch.setattr(rc, "_MISMATCHES", [])
    monkeypatch.delenv(rc.VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match="uncertified-runtime"):
        rc.runtime_mismatch("budget runtime changed")
    assert rc.certified()
    monkeypatch.setenv(rc.VARIABLE, "1")
    assert not rc.certified(), "the flag alone stamps every result, with or without a receipt mismatch"
    with pytest.warns(UserWarning):
        rc.runtime_mismatch("budget runtime changed")
    assert not rc.certified() and rc.mismatches() == ["budget runtime changed"]
    rows = [results.rollout_row(key="touch_in_order/object", split="heldout_scene", scene_seed=11000,
                                case_uid="c", sibling=i, rollout_seed=0, training_seed=0, status="budget_exhausted",
                                outcome="fail", fulfilled=[False] * 3, progress=0.0, controls_used=1, step_budget=1,
                                case_source="frozen", certified_runtime=False) for i in range(3)]
    summary = results.summarize(rows, 3)
    assert summary["uncertified_runtime_rollouts"] == 3 and not summary["headline_eligible"]


def test_block_build_toolchain_mismatch_warns_and_marks_uncertified_by_default(monkeypatch):
    from vifbench import runtime_certification as rc

    recorded = dict(
        python=[3, 10],
        versions={"mujoco": "3.3.2"},
        robot_assets={"model.xml": "asset"},
        box_distance_fix=dict(
            library_sha256="a" * 64,
            identity=dict(
                schema="block_build.scoped_box_collider.v1",
                engine_path="/old/mujoco/lib.so",
                link_directory="/old/mujoco",
                engine_sha256="e" * 64,
                headers_sha256={"api.h": "header"},
                native_source_sha256={"box.c": "source"},
                compiler={"sha256": "gcc-old"},
                compile_dependencies_sha256={"/usr/include/math.h": "h1"},
                build_environment={"PATH": "/usr/bin:/bin"},
                link_libraries={"libc.so.6": {"sha256": "libc-old"}},
                flags=["-O3"],
            ),
        ),
    )
    other_host = {
        **recorded,
        "box_distance_fix": dict(
            library_sha256="b" * 64,
            identity={
                **recorded["box_distance_fix"]["identity"],
                "engine_path": "/new/mujoco/lib.so",
                "link_directory": "/new/mujoco",
                "compiler": {"sha256": "gcc-new"},
                "link_libraries": {"libc.so.6": {"sha256": "libc-new"}},
            },
        ),
    }
    monkeypatch.setattr(rc, "_MISMATCHES", [])
    monkeypatch.delenv(rc.VARIABLE, raising=False)
    monkeypatch.delenv(rc.STRICT_TOOLCHAIN_VARIABLE, raising=False)
    with pytest.warns(UserWarning, match="host C toolchain differs"):
        rc.block_build_runtime_mismatch(recorded, other_host, "construction budget runtime/model changed")
    assert not rc.certified()
    assert len(rc.mismatches()) == 1

    # Strict toolchain opt-in restores hard error without --uncertified-runtime.
    monkeypatch.setattr(rc, "_MISMATCHES", [])
    monkeypatch.setenv(rc.STRICT_TOOLCHAIN_VARIABLE, "1")
    with pytest.raises(RuntimeError, match="construction budget runtime/model changed"):
        rc.block_build_runtime_mismatch(recorded, other_host, "construction budget runtime/model changed")

    # Physics / engine mismatch still hard-fails by default even without strict toolchain.
    monkeypatch.setattr(rc, "_MISMATCHES", [])
    monkeypatch.delenv(rc.STRICT_TOOLCHAIN_VARIABLE, raising=False)
    bad_engine = {
        **other_host,
        "box_distance_fix": {
            **other_host["box_distance_fix"],
            "identity": {**other_host["box_distance_fix"]["identity"], "engine_sha256": "f" * 64},
        },
    }
    with pytest.raises(RuntimeError, match="construction budget runtime/model changed"):
        rc.block_build_runtime_mismatch(recorded, bad_engine, "construction budget runtime/model changed")


def test_bridge_supplies_canonical_action_contract_for_all_22_families():
    for key in suite.FAMILIES:
        policy = ChunkPolicy()
        bridge = bridge_for(policy, key=key)
        contract = policy.instruction.action_contract
        assert isinstance(contract, dict) and "id" in contract and "auxiliary" in contract
        if suite.FAMILIES[key]["family"] in suite._FURNITURE_GROUPS:
            assert contract["id"] == "furniture_world_setpoint_v1"
        else:
            assert contract["contract_group"] == "tabletop"
        bridge.close()


@pytest.mark.parametrize("key,view", [("touch_in_order/object", "center_crop"),
                                      ("bookcase_shelves/basic", "full_frame_area"),
                                      ("jump_start/advanced", "full_frame_area"),
                                      ("wandwork/route", "full_frame_box"),
                                      ("coloring/basic", "center_crop"),
                                      ("coloring/advanced", "center_crop")])
def test_policy_view_per_family(key, view):
    assert suite.policy_view(key) == view


def test_native_frames_become_224_policy_frames_on_first_read():
    from vifbench.interface.camera import policy_image

    native = np.zeros((512, 640, 3), np.uint8)
    native[:, :320] = 200
    frame = policy_image("bookcase_shelves/basic", native)
    obs = Observation(frame, np.zeros(24), 0, 1)
    assert obs.image.shape == (224, 224, 3) and obs.image[:, :100].min() == 200 and obs.image[:, 124:].max() == 0
    square = np.zeros((224, 224, 3), np.uint8)
    assert policy_image("touch_in_order/object", square) is square


def test_initial_state_hash_reads_a_furniture_rig():
    from types import SimpleNamespace

    from vifbench.interface.evaluation import initial_state_sha256

    data = SimpleNamespace(qpos=np.arange(3.0), qvel=np.zeros(3), act=np.zeros(0))
    assert initial_state_sha256(SimpleNamespace(rig=SimpleNamespace(d=data))) == initial_state_sha256(
        SimpleNamespace(data=data))
    assert initial_state_sha256(SimpleNamespace(rig=None)) is None


def test_named_suites_partition_all_families_by_mission_type():
    assert set(suite.SUITES) == {"all", "result", "process"}
    assert len(suite.SUITES["all"]) == 22
    assert len(suite.SUITES["result"]) == 14
    assert len(suite.SUITES["process"]) == 8
    assert set(suite.SUITES["result"]).isdisjoint(suite.SUITES["process"])
    assert set(suite.SUITES["result"]) | set(suite.SUITES["process"]) == set(suite.FAMILIES)


@pytest.mark.parametrize("suite_name,expected_count", [("all", 22), ("result", 14), ("process", 8)])
def test_cli_suite_and_optional_cases_dir_with_allow_generated(tmp_path, monkeypatch, suite_name, expected_count):
    from vifbench.interface import cli, evaluation

    captured = {}

    def fake_evaluate(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(evaluation, "evaluate", fake_evaluate)
    rc = cli.main(["--policy", "examples.random_policy:RandomPolicy",
                   "--suite", suite_name, "--quick", "--allow-generated",
                   "--instruction-cache-dir", str(tmp_path / "cache"),
                   "--out", str(tmp_path / "out")])
    assert rc == 0
    assert len(captured["families"]) == expected_count
    assert captured["families"] == list(suite.SUITES[suite_name])
    assert captured["cases_dir"] == cli.DEFAULT_CASES_DIR
    assert captured["allow_generated"] is True
    assert captured["instruction_cache_dir"] == str(tmp_path / "cache")


@pytest.mark.parametrize(
    ("flag_args", "expected"),
    [
        (["--families", "touch_in_order/object", "bookcase_shelves/basic"],
         ["touch_in_order/object", "bookcase_shelves/basic"]),
        (["--subfamilies", "touch_in_order/object", "bookcase_shelves/basic"],
         ["touch_in_order/object", "bookcase_shelves/basic"]),
        (["--all-families"], list(suite.FAMILIES)),
        (["--all-subfamilies"], list(suite.FAMILIES)),
    ],
)
def test_cli_primary_family_flags_and_legacy_subfamily_aliases(tmp_path, monkeypatch, flag_args, expected):
    from vifbench.interface import cli, evaluation

    captured = {}

    def fake_evaluate(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(evaluation, "evaluate", fake_evaluate)
    rc = cli.main(["--policy", "examples.random_policy:RandomPolicy",
                   *flag_args, "--quick", "--allow-generated",
                   "--out", str(tmp_path / "out")])
    assert rc == 0
    assert captured["families"] == expected


def test_cli_help_shows_primary_family_flags_and_hides_legacy_aliases():
    from vifbench.interface import cli

    help_text = " ".join(cli._parser().format_help().split())
    usage_line = " ".join(cli._parser().format_usage().split())
    assert "--families" in usage_line and "--all-families" in usage_line
    assert "--subfamilies" not in usage_line and "--all-subfamilies" not in usage_line
    assert "GROUP/FAMILY" in help_text
    assert "legacy alias: --subfamilies" in help_text
    assert "legacy alias: --all-subfamilies" in help_text


def test_evaluate_accepts_legacy_subfamilies_kwarg_and_rejects_both(fake_evaluation):
    evaluation, kwargs, _ = fake_evaluation
    legacy_kwargs = dict(kwargs)
    legacy_kwargs["subfamilies"] = legacy_kwargs.pop("families")
    summary = evaluation.evaluate(**legacy_kwargs)
    assert summary["scheduled"] == 3

    both_kwargs = dict(kwargs, families=[], subfamilies=["touch_in_order/object"])
    with pytest.raises(ValueError, match="not both"):
        evaluation.evaluate(**both_kwargs)

    neither_kwargs = dict(kwargs)
    neither_kwargs.pop("families")
    with pytest.raises(ValueError, match="nonempty"):
        evaluation.evaluate(**neither_kwargs)


def test_freeze_script_cli_accepts_families_and_legacy_subfamilies(tmp_path):
    script = _freeze_script()
    with pytest.raises(SystemExit) as err:
        script.main(["--families", "touch_in_order/object", "--subfamilies", "touch_in_order/object",
                     "--splits", "heldout_scene", "--cases", "1", "--out", str(tmp_path)])
    assert err.value.code != 0
    with pytest.raises(SystemExit) as err_dup:
        script.main(["--subfamilies", "touch_in_order/object", "touch_in_order/object",
                     "--splits", "heldout_scene", "--cases", "1", "--out", str(tmp_path)])
    assert err_dup.value.code != 0


def test_rollout_row_preserves_v1_json_keys():
    row = results.rollout_row(
        key="touch_in_order/object", split="heldout_scene", scene_seed=11000,
        case_uid="c", sibling=0, rollout_seed=0, training_seed=0,
        status="budget_exhausted", outcome="success", fulfilled=[True, False, False],
        progress=1.0, controls_used=1, step_budget=1)
    assert row["key"] == "touch_in_order/object"
    assert row["family"] == "touch_in_order"
    assert row["subfamily"] == "object"


def test_cli_requires_cases_dir_without_allow_generated(tmp_path):
    from vifbench.interface.cli import main

    with pytest.raises(SystemExit) as error:
        main(["--policy", "examples.random_policy:RandomPolicy",
              "--suite", "result", "--quick", "--out", str(tmp_path / "out")])
    assert error.value.code != 0


def test_example_adapters_follow_public_policy_contract():
    from examples.adapters.custom_policy_adapter import CustomAdapterPolicy
    from vifbench.interface.contracts import Instruction, validate_chunk

    instruction = Instruction(frames=np.zeros((10, 224, 224, 3), dtype=np.uint8), fps=20.0,
                              timestamps_s=np.arange(10, dtype=np.float64) * 0.05, step_budget=50,
                              control_dt=0.05, action_contract={"auxiliary": {"kind": "unused"}})
    obs = Observation(np.zeros((224, 224, 3), dtype=np.uint8), np.zeros(24, dtype=np.float32), 0, 50)
    custom = CustomAdapterPolicy(num_frames=4, chunk=8, execute=4)
    custom.reset(instruction, seed=7)
    chunk = custom.act(obs)
    validate_chunk(chunk)
    assert chunk.actions.shape == (8, 7) and chunk.execute == 4

    torch = pytest.importorskip("torch")
    _ = torch
    from examples.adapters.minimal_pytorch_policy import MinimalPyTorchPolicy

    pt = MinimalPyTorchPolicy(num_frames=4, chunk=8, execute=4, device="cpu")
    pt.reset(instruction, seed=7)
    pt_chunk = pt.act(obs)
    validate_chunk(pt_chunk)
    assert pt_chunk.actions.shape == (8, 7) and pt_chunk.execute == 4


def test_public_camera_supersample_guard_honors_env_and_renderer_lifecycle(monkeypatch):
    from types import SimpleNamespace
    from vifbench.interface import camera

    # Pre-imported RobotTabletopEnv with default supersample=2, no renderer yet:
    # unset VIF_SUPERSAMPLE -> defensive guard sets 1.
    monkeypatch.delenv("VIF_SUPERSAMPLE", raising=False)
    env = SimpleNamespace(camera_width=640, camera_height=512, _supersample=2, _mj_renderer=None)
    camera.public_camera(env, "touch_in_order/object")
    assert env._supersample == 1

    # Explicit VIF_SUPERSAMPLE=2 must NOT be forced down to 1.
    monkeypatch.setenv("VIF_SUPERSAMPLE", "2")
    env_explicit = SimpleNamespace(camera_width=640, camera_height=512, _supersample=2, _mj_renderer=None)
    camera.public_camera(env_explicit, "organize/copy_placement")
    assert env_explicit._supersample == 2

    # If a renderer was already allocated, do not desynchronize _supersample.
    monkeypatch.setenv("VIF_SUPERSAMPLE", "1")
    env_rendered = SimpleNamespace(camera_width=640, camera_height=512, _supersample=2, _mj_renderer=object())
    camera.public_camera(env_rendered, "touch_in_order/object")
    assert env_rendered._supersample == 2

    # Non-center_crop family leaves _supersample untouched.
    env_full = SimpleNamespace(camera_width=640, camera_height=512, _supersample=2, _mj_renderer=None)
    camera.public_camera(env_full, "wandwork/route")
    assert env_full._supersample == 2


@pytest.mark.parametrize("workers", [1, 2])
def test_evaluate_sets_supersample_one_before_rendering_import(tmp_path, workers):
    import os
    from pathlib import Path
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    helper = tmp_path / "fake_ss_worker.py"
    helper.write_text(
        "import os\n"
        "from vifbench.interface import results\n"
        "def fake_run_rollout(job):\n"
        "    from vifbench.envs import rendering\n"
        "    return results.rollout_row(\n"
        "        key=job['key'], split=job['split'], scene_seed=job['scene_seed'],\n"
        "        case_uid='case-uid', sibling=job['sibling'], rollout_seed=job['rollout_seed'],\n"
        "        training_seed=job['training_seed'], status='budget_exhausted', outcome='fail',\n"
        "        fulfilled=[False, False, False], progress=0.0, controls_used=1, step_budget=1,\n"
        "        versions=job['versions'],\n"
        "        policy_diagnostics={'worker_env': os.environ.get('VIF_SUPERSAMPLE'),\n"
        "                            'worker_default': int(rendering.DEFAULT_SUPERSAMPLE)},\n"
        "    )\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / f"out_w{workers}"
    script = (
        "from pathlib import Path\n"
        "import fake_ss_worker\n"
        "from vifbench.interface import evaluation\n"
        "evaluation.case_store.select_cases = lambda *a, **k: ([11000], [], {11000: 'generated'})\n"
        "evaluation.case_store.list_refused = lambda *a, **k: {}\n"
        "evaluation.run_rollout = fake_ss_worker.fake_run_rollout\n"
        "evaluation.evaluate(\n"
        "    factory_spec=('factory', 'examples.random_policy:RandomPolicy', {}),\n"
        "    families=['touch_in_order/object'], splits=['heldout_scene'], cases=1,\n"
        "    rollout_seeds=[0], training_seed=0, root_seed=7,\n"
        f"    cases_dir=Path({str(tmp_path / 'cases')!r}), out=Path({str(out_dir)!r}),\n"
        f"    workers={workers}, allow_generated=True, condition='text',\n"
        ")\n"
    )
    env = os.environ.copy()
    env.pop("VIF_SUPERSAMPLE", None)
    py_paths = [str(tmp_path), str(repo_root)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    _ = proc
    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    rs = run["provenance"]["touch_in_order"]["render_settings"]
    assert rs["VIF_SUPERSAMPLE_env"] == "1"
    assert rs["effective_supersample"] == 1
    rows = [json.loads(line) for line in (out_dir / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for row in rows:
        assert row["policy_diagnostics"]["worker_env"] == "1"
        assert row["policy_diagnostics"]["worker_default"] == 1


@pytest.mark.parametrize("explicit_ss,expected_ss", [(None, 1), ("2", 2)])
def test_cli_sets_camera_environment_before_loading_policy_module(tmp_path, explicit_ss, expected_ss):
    import os
    from pathlib import Path
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    policy_mod = tmp_path / "eager_import_policy.py"
    policy_mod.write_text(
        "import os\n"
        "from vifbench.envs import rendering\n"
        "CAPTURED = {\n"
        "    'env_ss': os.environ.get('VIF_SUPERSAMPLE'),\n"
        "    'default_ss': int(rendering.DEFAULT_SUPERSAMPLE),\n"
        "    'mujoco_gl': os.environ.get('MUJOCO_GL'),\n"
        "}\n"
        "class DummyPolicy:\n"
        "    identity = dict(CAPTURED)\n"
        "    def reset(self, instruction, seed): pass\n"
        "    def act(self, obs): raise NotImplementedError\n"
        "def build(): return DummyPolicy()\n",
        encoding="utf-8",
    )
    script = (
        "import json\n"
        "from vifbench.interface import cli, evaluation\n"
        "captured = {}\n"
        "def fake_evaluate(**kwargs):\n"
        "    captured['identity'] = kwargs['identity']\n"
        "    return {}\n"
        "evaluation.evaluate = fake_evaluate\n"
        "rc = cli.main([\n"
        "    '--policy', 'eager_import_policy:build',\n"
        "    '--families', 'touch_in_order/object', '--splits', 'heldout_scene',\n"
        "    '--cases', '1', '--rollout-seeds', '0', '--allow-generated',\n"
        f"    '--out', {str(tmp_path / 'out')!r},\n"
        "])\n"
        "assert rc == 0\n"
        "print(json.dumps(captured['identity']['model']))\n"
    )
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    env.pop("PYOPENGL_PLATFORM", None)
    if explicit_ss is None:
        env.pop("VIF_SUPERSAMPLE", None)
    else:
        env["VIF_SUPERSAMPLE"] = explicit_ss
    py_paths = [str(tmp_path), str(repo_root)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    model_info = json.loads(proc.stdout.strip())
    assert model_info["env_ss"] == str(expected_ss)
    assert model_info["default_ss"] == expected_ss
    assert model_info["mujoco_gl"] == "osmesa"

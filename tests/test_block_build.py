"""Settled block_build contracts; run only on a simulator machine."""

import copy
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np
import pytest

from vifbench.core.scene import Scene, canonical_json
from vifbench.core.test_case import TestCase
from vifbench.families.block_build import generate_test_case
from vifbench.families.block_build import design as d, split


@pytest.mark.parametrize("mt", d.MISSION_TYPES)
def test_published_allocation(mt):
    a = split.allocation(mt)
    missions = list(d.all_missions(mt))
    assert len(missions) == a["total"]
    assert sum(d.heldout(mt, p) for p in missions) == a["heldout"]
    keys = lambda rows: [canonical_json(p) for c in rows for p in c["missions"]]
    train = keys(a["training_cases"])
    counts = Counter(train)
    assert len(train) == 1800 and len(counts) == a["trained_distinct"]
    assert max(counts.values()) - min(counts.values()) <= 1
    covered = set()
    for key in train:
        if key in covered:
            assert len(covered) == a["trained_distinct"]
        covered.add(key)
    unseen = set(keys(a["unseen_combination_cases"]))
    assert len(unseen) == a["unseen_combinations"]
    assert not unseen & set(train)
    assert set(keys(a["validation_cases"])) | set(
        keys(a["heldout_scene_cases"])
    ) <= set(train)
    for field in split.SCHEDULES.values():
        for case in a[field]:
            assert (
                len(case["missions"])
                == len({canonical_json(p) for p in case["missions"]})
                == 3
            )
            assert all(
                d.heldout(mt, p) == (field == "heldout_mission_cases")
                for p in case["missions"]
            )


@pytest.mark.parametrize("mt", d.MISSION_TYPES)
@pytest.mark.parametrize("seed", [10000, 10600, 20000, 30000, 40000])
def test_seed_consuming_scenes(mt, seed):
    if mt == "bridge" and seed == 40000:
        with pytest.raises(ValueError, match="has no"):
            generate_test_case(seed, mission_type=mt)
        return
    a = generate_test_case(seed, mission_type=mt)
    assert a.k == 3
    assert (
        a.canonical_json() == generate_test_case(seed, mission_type=mt).canonical_json()
    )
    assert a.canonical_json() == TestCase.from_dict(a.to_dict()).canonical_json()
    a.validate()
    starts = []
    for task in a.tasks:
        s = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
        starts.append(s.canonical_json())
        assert (
            s.camera == a.test_scene.camera and s.camera["fixed"] == "tabletop_fixed_v1"
        )
        assert s.table["build_frame"]["yaw"] == s.table["build_frame"]["table_yaw"] == 0
        assert (
            abs(
                s.table["build_frame"]["origin"][1]
                - a.test_scene.table["build_frame"]["origin"][1]
            )
            > 0.032
        )
        assert all(abs(p["yaw"]) <= np.deg2rad(5) for _, p in s.parts)
        if mt != "train_cargo":
            assert all(p["yaw"] == 0.0 for _, p in s.parts + a.test_scene.parts)
        if seed < 10600:
            assert not d.heldout(mt, task.mission["parameters"])
    assert len(set(starts)) == 3
    assert a.test_scene.canonical_json() not in starts


def test_panda_finger_gear_does_not_constrain_payloads():
    import xml.etree.ElementTree as ET
    from vifbench.families.block_build.environment import model_xml

    root = ET.fromstring(model_xml(generate_test_case(10000).test_scene))
    constraints = list(root.find("equality"))
    assert len(constraints) == 1
    gear = constraints[0]
    assert gear.tag == "joint" and gear.get("polycoef") == "0 -1 0 0 0"
    assert gear.get("joint1") == "gripper0_right_finger_joint1"
    assert gear.get("joint2") == "gripper0_right_finger_joint2"


def test_unmarked_cube_face_symmetry_preserves_physical_center():
    from scipy.spatial.transform import Rotation
    from vifbench.families.block_build.evaluator import CUBE_ROTATIONS, _pose_close

    target = np.array([0.06, 0.08, 0.032])
    half = np.array([0.0, 0.0, d.CUBE / 2])
    centre = target + half
    for matrix in CUBE_ROTATIONS:
        q = Rotation.from_matrix(matrix).as_quat()
        pose = dict(xyz=(centre - matrix @ half).tolist(), quat=[q[3], *q[:3]])
        assert _pose_close(pose, target, cube=True)
        if np.linalg.norm(matrix @ half - half) > 0.001:
            assert not _pose_close({**pose, "xyz": target.tolist()}, target, cube=True)


def test_flat_beam_faces_preserve_physical_center():
    from scipy.spatial.transform import Rotation
    from vifbench.families.block_build.evaluator import FLAT_ROTATIONS, _pose_close

    target = np.array([0.06, 0.08, 0.064])
    half = np.array([0.0, 0.0, d.BEAM[2] / 2])
    centre = target + half
    for matrix in FLAT_ROTATIONS:
        q = Rotation.from_matrix(matrix).as_quat()
        pose = dict(xyz=(centre - matrix @ half).tolist(), quat=[q[3], *q[:3]])
        assert _pose_close(pose, target, flat_height=d.BEAM[2])
    q = Rotation.from_euler("x", np.pi / 2).as_quat()
    assert not _pose_close(
        dict(xyz=target.tolist(), quat=[q[3], *q[:3]]), target, flat_height=d.BEAM[2]
    )


def test_construction_frame_follows_colours_within_mat():
    from scipy.spatial.transform import Rotation
    from vifbench.families.block_build.evaluator import _required_rows

    case = generate_test_case(10000, mission_type="bridge")
    mission = dict(
        mission_type="bridge",
        parameters=dict(spans=2, height=1, decks=["red", "green"]),
    )
    heading = np.deg2rad(10)
    rot = Rotation.from_euler("z", heading)
    quat = rot.as_quat()
    centre = np.array([0.025, 0.073])
    poses = {}
    for c, x in (("red", -0.058), ("green", 0.058)):
        xy = centre + rot.apply([x, 0, 0])[:2]
        poses[c] = dict(xyz=[*xy, 0.032], quat=[quat[3], *quat[:3]])
    rows, inferred = _required_rows(case.test_scene, mission, poses)
    assert inferred == pytest.approx(heading)
    assert rows[0]["xyz"] == pytest.approx(
        [*(centre + rot.apply([-0.116, 0, 0])[:2]), 0]
    )
    assert rows[-1]["xyz"] == pytest.approx(poses["green"]["xyz"])


def test_construction_support_requires_a_wide_contact_patch():
    from vifbench.families.block_build.evaluator import _support_patch

    beam = dict(xyz=[0, 0, 0.032], quat=[1, 0, 0, 0])
    cube = dict(xyz=[0.058, 0, 0], quat=[1, 0, 0, 0])
    assert _support_patch(beam, cube, d.BEAM, [d.CUBE] * 3, 0)
    cube["xyz"][0] = 0.064  # only 8 mm overlap at this beam end
    assert not _support_patch(beam, cube, d.BEAM, [d.CUBE] * 3, 0)


def test_construction_limits_roll_and_pitch_separately():
    from scipy.spatial.transform import Rotation
    from vifbench.families.block_build.evaluator import _pose_close

    rotation = Rotation.from_euler("xyz", [6, 6, 0], degrees=True)
    q = rotation.as_quat()
    half = np.array([0, 0, d.CUBE / 2])
    pose = dict(xyz=(half - rotation.apply(half)).tolist(), quat=[q[3], *q[:3]])
    assert _pose_close(
        pose, [0, 0, 0], cube=True, angle_tol=np.deg2rad(8), per_axis_tilt=True
    )


def test_rotated_spares_use_real_clearance_not_overlapping_aabbs():
    from scipy.spatial.transform import Rotation
    from vifbench.families.block_build.evaluator import _footprints_apart

    rotation = Rotation.from_euler("z", 5, degrees=True)
    q = rotation.as_quat()
    a = dict(xyz=[-0.1, -0.12, 0], quat=[q[3], *q[:3]])

    def offset(distance):
        return dict(
            xyz=(np.asarray(a["xyz"]) + rotation.apply([distance, 0, 0])).tolist(),
            quat=a["quat"],
        )

    assert _footprints_apart(a, offset(0.034), [0.032] * 3, [0.032] * 3)
    assert not _footprints_apart(a, offset(0.0325), [0.032] * 3, [0.032] * 3)
    assert not _footprints_apart(a, offset(0.0315), [0.032] * 3, [0.032] * 3)


@pytest.mark.parametrize("heading", [0, 4])
@pytest.mark.parametrize("mixed_faces", [False, True])
def test_reserved_beam_pair_detects_tilted_opposite_face(heading, mixed_faces):
    from scipy.spatial.transform import Rotation

    rz = Rotation.from_euler("z", np.deg2rad(heading)).as_matrix()
    matrix = rz @ Rotation.from_euler("x", np.pi + np.deg2rad(4.5)).as_matrix()
    poses = {}
    for i, c in enumerate(d.COLORS):
        poses[c] = dict(xyz=[0.5 + i * 0.2, 0.3, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    for c, x in [("red", 0.0), ("blue", 0.116)]:
        face = rz if mixed_faces and c == "blue" else matrix
        q = Rotation.from_matrix(face).as_quat()
        poses[c] = dict(
            xyz=(
                rz @ np.array([x, 0.0, 0.0409]) - face @ np.array([0, 0, 0.008])
            ).tolist(),
            quat=[q[3], *q[:3]],
        )
    for i, x in enumerate((-0.058, 0.058, 0.174)):
        poses[f"cube{i}"] = dict(
            xyz=(rz @ [x, 0.0, 0.0]).tolist(), quat=[1.0, 0.0, 0.0, 0.0]
        )
    contacts = []
    for beam, lower, x in [
        ("red", "cube0", -0.05),
        ("red", "cube1", 0.05),
        ("blue", "cube1", 0.066),
        ("blue", "cube2", 0.166),
    ]:
        contacts.append(
            dict(
                a=beam,
                b=lower,
                force=0.1,
                normal=[0, 0, 1],
                xyz=(
                    rz
                    @ [
                        x,
                        -0.0132,
                        0.0329 if mixed_faces and beam == "blue" else 0.031835,
                    ]
                ).tolist(),
            )
        )
    with pytest.raises(AssertionError, match="held-out beam pair"):
        split.assert_training_rollout(
            "bridge", [dict(poses=poses, contacts=contacts, interval_contacts=contacts)]
        )


def test_direct_adjacency_and_colour_direction():
    assert d.heldout(
        "castle", dict(gate_height=1, watch_height=1, caps=["red", "blue", "purple"])
    )
    assert not d.heldout(
        "castle", dict(gate_height=1, watch_height=1, caps=["purple", "red", "blue"])
    )


def test_both_ends_are_explicit_supports():
    bridge = d.placements(
        "bridge", dict(spans=3, height=3, decks=["red", "green", "purple"]), [0, 0]
    )
    assert len(bridge) == 15 and all(len(r["supports"]) == 2 for r in bridge[-3:])
    castle = d.placements(
        "castle",
        dict(gate_height=3, watch_height=3, caps=["red", "blue", "green"]),
        [0, 0],
    )
    assert len(castle) == 13
    lintel = next(r for r in castle if r["id"] == "lintel")
    assert lintel["supports"] == ["cube2", "cube5"]


def test_old_family_is_not_registered():
    from vifbench.eval.family_registry import FAMILY_VARIANTS, family_names

    assert FAMILY_VARIANTS["block_build"] == ("block_build",)
    assert "block_build_large" not in family_names()


def test_independent_instruction_scene_validation():
    case = generate_test_case(10000)
    case.tasks[1].instruction_spec["instruction_scenes"] = copy.deepcopy(
        case.tasks[0].instruction_spec["instruction_scenes"]
    )
    with pytest.raises(ValueError, match="differ from the test and siblings"):
        case.validate()
    payload = generate_test_case(10000).to_dict()
    payload["independent_instruction_scenes"] = "false"
    with pytest.raises(TypeError, match="must be bool"):
        TestCase.from_dict(payload)


def test_policy_proxy_does_not_expose_block_simulator_truth():
    from vifbench.envs.tabletop import Trajectory
    from vifbench.eval.runner import _PolicyEnv

    class Env:
        public_observation_only = True
        trajectory = Trajectory(
            tool_extra={"block_frames": [{"private_poses": "secret"}]}
        )

        def state(self):
            return {"private_poses": "secret"}

        def policy_observation(self):
            return {"image": np.zeros((8, 8, 3), dtype=np.uint8), "state": np.zeros(9)}

    proxy = _PolicyEnv(Env(), 300)
    assert set(proxy.state()) == {"image", "state"}
    assert "block_frames" not in proxy.trajectory.tool_extra


def test_early_done_still_reaches_fixed_block_judgement(monkeypatch):
    from vifbench.core.instruction import Instruction
    from vifbench.envs.tabletop import Trajectory
    from vifbench.eval import runner

    case = generate_test_case(10000, "a1.b1.c1.d7")

    class Env:
        step_count = 0
        grip = -1.0
        trajectory = Trajectory()

        def reset(self, scene):
            return {"image": np.zeros((8, 8, 3), dtype=np.uint8), "state": np.zeros(9)}

        def step(self, action):
            self.step_count += 1
            self.trajectory.actions.append(action)
            assert action["osc"][6] == -1.0
            return self.reset(None), False, {}

        def state(self):
            return {"step_count": self.step_count}

        def close(self):
            pass

    class Done:
        def reset(self, policy_input):
            pass

        def act(self, obs):
            return {"done": True}

    env = Env()
    monkeypatch.setattr(runner, "_env", lambda *a: env)
    monkeypatch.setattr(
        runner, "_oracle_budget", lambda *a, **kw: (300, "fixed_test_budget")
    )
    trajectory, state, info = runner._execute_rollout(
        case, 0, Instruction(text="Build it.", c="c1_text"), Done(), "robot"
    )
    assert (
        state["step_count"] == len(trajectory.actions) == info["control_steps"] == 300
    )


def test_video_only_instruction_has_no_language_in_shared_materialization():
    from vifbench.eval.runner import _materialize_one_instruction

    case = generate_test_case(10000, "a1.b1.c2.d7")
    assert all(t.instruction_spec["text"] is None for t in case.tasks)
    instruction = _materialize_one_instruction(case, 0, render=False)
    assert instruction.text is None and instruction.videos


def test_settle_window_is_ten_control_intervals(monkeypatch):
    from vifbench.envs.tabletop import Trajectory
    from vifbench.families.block_build import evaluator as ev

    case = generate_test_case(10000)
    frames = [
        dict(t=i * 0.05, penetration=0.0, max_penetration=0.0, interval_contacts=[])
        for i in range(1, 12)
    ]
    checked = []

    def check(frame, *args):
        checked.append(frame["t"])
        return "earlier gripper contact" if frame["t"] == 0.05 else None

    monkeypatch.setattr(ev, "_check_frame", check)
    trajectory = Trajectory(tool_extra={"block_frames": frames})
    state = dict(
        scene=case.test_scene.to_dict(),
        step_count=11,
        frame=frames[-1],
        judgement_step=None,
    )
    assert (
        ev.BlockBuildEvaluator(require_budget=False)
        .score(trajectory, state, case.tasks[0])
        .success
    )
    assert len(checked) == 10 and checked[0] == 0.1


def test_raw_nonfinite_contact_distance_cannot_disappear():
    from types import SimpleNamespace
    from vifbench.families.block_build.environment import BlockBuildEnv

    env = BlockBuildEnv.__new__(BlockBuildEnv)
    env.data = SimpleNamespace(
        ncon=2, contact=SimpleNamespace(dist=np.array([-0.002, np.nan]))
    )
    env.model = None
    env.interval_penetration = env.max_penetration = 0.0
    with pytest.raises(FloatingPointError, match="raw contact distance"):
        env._track_penetration()


def test_qualification_resume_requires_complete_untampered_evidence(tmp_path):
    from scripts.qualify_block_build import artifact_hashes, reusable_receipt

    artifact = tmp_path / "sibling0_actions.npz"
    artifact.write_bytes(b"recorded action evidence")
    receipt = dict(
        finalized=True,
        admitted=True,
        rollouts=[dict(sibling=i) for i in range(3)],
        artifacts=artifact_hashes(tmp_path),
    )
    assert reusable_receipt(receipt, tmp_path)
    assert not reusable_receipt({**receipt, "finalized": False}, tmp_path)
    assert not reusable_receipt(
        {**receipt, "rollouts": receipt["rollouts"][:1]}, tmp_path
    )
    artifact.write_bytes(b"corrupted action evidence")
    assert not reusable_receipt(receipt, tmp_path)
    artifact.unlink()
    assert not reusable_receipt(receipt, tmp_path)


def test_measured_budget_rejects_stale_source_and_wrong_formula(tmp_path, monkeypatch):
    from vifbench.families.block_build import budget

    source = tmp_path / "budget.py"
    source.write_text("receipt source\n")
    monkeypatch.setattr(budget, "__file__", str(source))
    monkeypatch.setattr(budget, "measurement_runtime", lambda: {"panda": "fixture-v1"})
    receipt = dict(
        status="measured",
        step_budget=1500,
        sample_count=30,
        oracle_length_p95=500.0,
        measurement_source_sha256=budget.measurement_source_hashes(),
        measurement_runtime=budget.measurement_runtime(),
    )
    path = tmp_path / "step_budget.json"
    path.write_text(json.dumps(receipt))
    assert budget.step_budget() == 1500
    source.write_text("changed source\n")
    with pytest.raises(RuntimeError, match="source changed"):
        budget.step_budget()
    source.write_text("receipt source\n")
    monkeypatch.setattr(budget, "measurement_runtime", lambda: {"panda": "fixture-v2"})
    with pytest.raises(RuntimeError, match="runtime/model changed"):
        budget.step_budget()
    path.write_text(json.dumps({**receipt, "step_budget": 1501}))
    with pytest.raises(ValueError, match="invalid"):
        budget.step_budget()

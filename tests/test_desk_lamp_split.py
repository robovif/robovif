"""The desk_lamp instruction split: the SECOND cut (2026-09-21).

What these pin down is the part the first cut got wrong -- the UNIT of the
filter and the SIZE of the held-out slice -- plus the property that makes
the correction safe to apply on top of last night's work: the new partition
is a strict SUBSET of the old one, so nothing that was train-side became
held out.
"""

import json

import pytest

from vifbench.families.desk_lamp import shape
from vifbench.families.desk_lamp.common import (HEAD_SEP_TAU, head_distinguishable,
                                             head_goal_from_joints, head_pose,
                                             head_quant)
from vifbench.families.desk_lamp import split as S


def _quant(profile):
    qh, qa, qe = head_quant(profile)
    return {"azimuth_deg": qa, "elevation_deg": qe, "height_mm": qh}


def _tasks(profile, limit=400):
    bank = json.load(open(shape.GOALBANK_PATHS["easy" if profile == "easy" else "base"]))
    out = []
    for _seed, rec in sorted(bank["test_cases"].items(), key=lambda kv: int(kv[0])):
        for m in rec["tasks"]:
            ach = [float(v) for v in m["achieved_deg"]]
            out.append({"achieved_deg": ach,
                        "goal_head": head_goal_from_joints(ach, profile)})
            if len(out) >= limit:
                return out
    return out


@pytest.mark.parametrize("profile", ["base", "easy"])
def test_permille_is_small_and_per_row(profile):
    p = S.held_out_permille(profile)
    assert 0 < p < S.HELD_OUT_PERMILLE_V1, (
        "the held-out slice must be SMALL and a subset of the superseded 167")
    assert S.HELD_OUT_PERMILLE_BY_PROFILE[profile] == p


@pytest.mark.parametrize("profile", ["base", "easy"])
def test_new_partition_is_a_subset_of_the_superseded_one(profile):
    """Nothing that was train-side under permille=167 may become held out:
    a training run done under the old split (the lamp-easy A/B on the GPU
    a simulator machine) stays uncontaminated under the new, smaller one."""
    quant = _quant(profile)
    for m in _tasks(profile):
        if S.is_held_out(m["goal_head"], quant, profile):
            assert S.is_held_out(m["goal_head"], quant, profile,
                                 permille=S.HELD_OUT_PERMILLE_V1)


@pytest.mark.parametrize("profile", ["base", "easy"])
def test_task_side_depends_only_on_the_bin(profile):
    quant = _quant(profile)
    seen = {}
    for m in _tasks(profile):
        key = S.bin_index(m["goal_head"], quant)
        side = S.task_side(m["goal_head"], quant, profile)
        assert seen.setdefault(key, side) == side
        assert side in ("train", "heldout_mission")


@pytest.mark.parametrize("profile", ["base", "easy"])
def test_the_filter_unit_is_the_task_not_the_test_case(profile):
    """The defect the owner rejected: at test_case level a straddling test_case
    takes its train-side tasks down with it.  Task level must keep
    strictly more, and on the recorded bank it does."""
    quant = _quant(profile)
    bank = json.load(open(shape.GOALBANK_PATHS["easy" if profile == "easy" else "base"]))
    by_task = by_test_case = total = 0
    for _seed, rec in bank["test_cases"].items():
        goals = [head_goal_from_joints([float(v) for v in m["achieved_deg"]], profile)
                 for m in rec["tasks"]]
        sides = [S.task_side(g, quant, profile) for g in goals]
        total += len(sides)
        by_task += sum(1 for s in sides if s == "train")
        by_test_case += len(sides) if all(s == "train" for s in sides) else 0
    assert by_task > by_test_case
    assert by_task / total > 0.95


@pytest.mark.parametrize("profile", ["base", "easy"])
def test_regroup_obeys_the_bank_acceptance_contract(profile):
    """Contract parity: the SAME call forms both sides, and what it emits
    satisfies the goal bank's own within-test_case constraint."""
    quant = _quant(profile)
    pool = _tasks(profile, limit=120)
    for side in ("train", "heldout_mission"):
        tasks = [m for m in pool
                   if S.task_side(m["goal_head"], quant, profile) == side]
        test_cases = S.regroup(tasks, profile, k=3, limit=5)
        used = []
        for g in test_cases:
            assert len(g) == 3
            assert len({json.dumps(m["goal_head"], sort_keys=True) for m in g}) == 3
            for a in g:
                ha, axa = head_pose(a["achieved_deg"])
                for b in g:
                    if a is b:
                        continue
                    assert head_distinguishable(ha, axa, b["goal_head"], profile)
            used.extend(id(m) for m in g)
        assert len(used) == len(set(used)), "a task was reused across test_cases"


def test_bank_selection_follows_vif_lamp_split(monkeypatch):
    """Explicit splits use the full archive as reachability witnesses.

    Historical finite hash-cell sub-banks must no longer select missions.
    """
    monkeypatch.delenv("VIF_LAMP_SPLIT", raising=False)
    assert shape.goalbank_path("base") == shape.GOALBANK_PATHS["base"]
    assert shape.goalbank_path("easy") == shape.GOALBANK_PATHS["easy"]
    for mode in ("train", "validation", "heldout_scene", "heldout_mission"):
        monkeypatch.setenv("VIF_LAMP_SPLIT", mode)
        for row in ("base", "easy"):
            path = shape.goalbank_path(row)
            assert path == shape.GOALBANK_PATHS[row] and path.exists()


def test_easy_c2_demo_ends_on_a_goal_the_pinned_render_cannot_reach():
    """A recorded stop pose still renders on the native pin-less plant."""
    import numpy as np

    from vifbench.families.desk_lamp.generator import generate_test_case, materialize_instruction

    task = next(task for seed in range(10000, 10030)
                for task in generate_test_case(seed, "a1.b1.c2.d7", profile="easy").tasks
                if task.mission["goal_deg"][2] < -150.0)
    assert task.mission["goal_deg"][2] < -150.0
    instruction = materialize_instruction(task, goal_image_only=True)
    assert len(instruction.videos) == 1
    assert np.asarray(instruction.videos[0]).shape == (1, 512, 640, 3)


@pytest.mark.parametrize("profile", ["base", "easy"])
def test_spec_oracle_lands_exactly_on_every_recorded_goal(profile):
    """The spec-execution_backend d7_head oracle must be perfect on EVERY bank task,
    not only the first seed: LampSpecEnv used to clamp a nudge to the
    sampling envelope, so a recorded goal resting on a hard stop (the elbow
    at -153 deg, 8 deg past the envelope) was unreachable and the reference
    missed its own goal by 30-45 mm of head height (measured 2026-09-24 on
    the first 30 bank seeds: easy 73/81 own-goal / strict 0.741, base 82/87
    / strict 0.828). The sweep must contain such tasks, else it proves
    nothing."""
    from vifbench.families.desk_lamp.common import (RANGES_DEG, LampSpecEnv,
                                                 valid_goal)
    from vifbench.families.desk_lamp.evaluator import DeskLampEvaluator
    from vifbench.families.desk_lamp.generator import generate_test_case
    from vifbench.families.desk_lamp.oracle import DeskLampOracle

    seeds = shape.goalbank_seeds(profile)[:30]
    evaluator = DeskLampEvaluator()
    tasks = past_envelope = 0
    for seed in seeds:
        test_case = generate_test_case(seed, "a1.b1.c1.d7", mission_type="d7_head",
                               profile=profile)
        for task in test_case.tasks:
            env = LampSpecEnv()
            env.reset(test_case.test_scene)
            trajectory = DeskLampOracle().run(env, task)
            final = env.state()
            assert final["joints_deg"] == pytest.approx(
                task.mission["goal_deg"], abs=1e-6
            ), (seed, task.mission["goal_deg"], final["joints_deg"])
            result = evaluator.score(trajectory, final, task)
            assert result.success, (seed, result.notes)
            assert result.factor_metrics["pose_max_error_deg"] < 1e-6
            tasks += 1
            past_envelope += not valid_goal(task.mission["goal_deg"], profile)
    assert tasks == 3 * len(seeds)
    assert past_envelope > 0, "sweep never left the sampling envelope"
    del RANGES_DEG


def test_physical_plant_oracle_still_replays_the_command():
    """The robot-execution_backend path is byte-for-byte what the bank was recorded with:
    the oracle must script commanded_deg there, never goal_deg."""
    from vifbench.families.desk_lamp import oracle as O

    class _Spec:            # LampSpecEnv shape: no OSC hook
        pass

    class _Ball:            # DeskLampBallEnv shape: has the choke point
        def _apply_osc_action(self, *a, **k):
            pass

    assert O._is_physical_plant(_Ball()) is True
    assert O._is_physical_plant(_Spec()) is False


def test_physical_plant_is_seen_through_the_runner_proxy():
    """run_cells hands the oracle a write-budgeted _PolicyEnv proxy that does
    not forward _apply_osc_action; the physical plant must still be detected
    through it, or the oracle scripts goal_deg on the physical plant."""
    from vifbench.eval.runner import _PolicyEnv
    from vifbench.families.desk_lamp import oracle as O

    class _Spec:
        pass

    class _Ball:
        def _apply_osc_action(self, *a, **k):
            pass

    assert O._is_physical_plant(_PolicyEnv(_Ball(), 10)) is True
    assert O._is_physical_plant(_PolicyEnv(_Spec(), 10)) is False


def test_split_provenance_records_the_difficulty_row(monkeypatch):
    """run_cells reports the package family plus difficulty_profile; the split
    provenance must describe the easy row's bank, not the base row's."""
    from vifbench.eval.runner import _instruction_split_provenance

    monkeypatch.setenv("VIF_LAMP_SPLIT", "heldout_mission")
    for args in (("desk_lamp", "easy"), ("desk_lamp_easy", None)):
        lamp = _instruction_split_provenance(*args)["desk_lamp"]
        assert lamp["row"] == "easy"
        assert lamp["goalbank"]["path"] == str(shape.GOALBANK_PATHS["easy"])
        assert lamp["sampler"] == "continuous_head_v1"
        assert "salt" not in lamp and "permille" not in lamp
    assert _instruction_split_provenance("desk_lamp")["desk_lamp"]["row"] == "base"

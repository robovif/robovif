"""bookcase_hard difficulty row: shelf-pin case, 4-5 boards, hole-snap
release, exact-hole success at the 3.5 cm pitch, hashed held-out split."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from vifbench.core.scene import canonical_json
from vifbench.envs.tabletop import SpecTabletopEnv, Trajectory
from vifbench.families.bookcase_shelves import (
    BookcaseShelvesEvaluator,
    BookcaseShelvesOracle,
    family_gate,
    generate_test_case,
)
from vifbench.families.bookcase_shelves import hard
from vifbench.families.bookcase_shelves import hard_layout as L

CELL = "a1.b1.c1.d7"


def _hard(seed: int, cell: str = CELL):
    return generate_test_case(seed, cell, profile="hard")


def _final(placed, held=None, pile=None):
    occupancy = {h: None for h in L.all_hole_ids()}
    for i, h in enumerate(placed):
        occupancy[h] = f"shelf_{i}"
    state = {"occupancy": occupancy, "held_obj": held}
    if pile is not None:
        state["pile"] = pile
    return state


def _score(placed, target, **kw):
    mission = {"mission_type": "d7_pins", "occupied_slots": list(target)}
    return BookcaseShelvesEvaluator().score(Trajectory(), _final(placed, **kw), mission)


# ------------------------------------------------------------- layout

def test_layout_is_three_columns_of_ten_staggered_holes():
    from vifbench.families.bookcase_shelves import hard_render as H

    assert L.COLUMNS == ("l", "m", "r") and 8 <= L.HOLES_PER_COLUMN <= 10
    assert 0.03 <= L.HOLE_PITCH <= 0.04
    heights = sorted((z, c) for c in H.COLUMNS for z in H.HOLE_Z_BASE[c])
    # no height is shared across columns: neighbours in the merged order
    # alternate columns and sit a third of a pitch apart
    gaps = [b[0] - a[0] for a, b in zip(heights, heights[1:])]
    assert min(gaps) == pytest.approx(L.HOLE_PITCH / 3, abs=1e-9)
    assert all(a[1] != b[1] for a, b in zip(heights, heights[1:]))
    # dividers sit between columns, never inside one
    xs = sorted(H.COL_X.values())
    assert H.DIVIDER_X == pytest.approx([(a + b) / 2 for a, b in zip(xs, xs[1:])])
    # the per-scene hole-grid shift moves every column together
    a, b = H.hole_z_for_seed(1), H.hole_z_for_seed(2)
    shifts = {round(b[c][k] - a[c][k], 9) for c in H.COLUMNS for k in range(L.HOLES_PER_COLUMN)}
    assert len(shifts) == 1 and abs(next(iter(shifts))) <= 2 * L.HOLE_SHIFT_M


def test_success_tolerance_follows_the_pitch_rule():
    # owner rule 2026-10-07: +-1 hole may be a success only at pitch <= ~2 cm
    assert L.HOLE_PITCH > 0.0205
    assert L.SUCCESS_TOL_HOLES == 0
    assert L.NEAR_CREDIT == 0.5


def test_target_space_has_no_crowding():
    targets = L.all_targets()
    assert len(targets) == 22797
    assert len(set(targets)) == len(targets)
    for t in targets[::97]:
        assert L.MIN_BOARDS <= len(t) <= L.MAX_BOARDS
        assert L.admissible(t)
        by_col = {}
        for h in t:
            c, k = L.parse_hole(h)
            by_col.setdefault(c, []).append(k)
        for ks in by_col.values():
            assert all(abs(a - b) >= L.MIN_SEP_HOLES for a, b in itertools.combinations(ks, 2))
    assert not L.admissible(("pin_l00", "pin_l03", "pin_m00", "pin_r00"))
    assert L.admissible(("pin_l00", "pin_l04", "pin_m00", "pin_r00"))


def test_held_out_split_is_a_salted_hash_of_the_whole_target():
    targets = L.all_targets()
    held = [t for t in targets if L.is_held_out(t)]
    assert 0.13 < len(held) / len(targets) < 0.17
    # order-free key
    t = held[0]
    assert L.is_held_out(tuple(reversed(t)))


@pytest.mark.parametrize("mode, held", [("train", False), ("heldout_mission", True)])
def test_split_modes_sample_only_their_side(monkeypatch, mode, held):
    monkeypatch.setenv("VIF_BOOKCASE_SPLIT", mode)
    for seed in (10000, 10001, 12000):
        test_case = _hard(seed)
        assert all(L.is_held_out(m.mission["occupied_slots"]) is held for m in test_case.tasks)


# ------------------------------------------------------------- scoring

def test_exact_board_set_is_a_full_success():
    target = ["pin_l02", "pin_l07", "pin_m04", "pin_r00", "pin_r09"]
    ev = _score(target, target)
    assert ev.success and ev.score == 1.0
    assert ev.factor_metrics["boards_exact"] == 5.0


def test_one_hole_off_is_partial_credit_not_success():
    target = ["pin_l02", "pin_l07", "pin_m04", "pin_r00"]
    placed = ["pin_l03", "pin_l07", "pin_m04", "pin_r00"]
    ev = _score(placed, target)
    assert ev.success is False
    assert ev.score == pytest.approx((3 + L.NEAR_CREDIT) / 4)
    assert ev.factor_metrics["boards_off1"] == 1.0


def test_far_off_wrong_column_extra_and_held_boards():
    target = ["pin_l02", "pin_m04", "pin_r00", "pin_r05"]
    # l02 -> l05 (3 holes off), r05 -> m09 (wrong column), r00 exact, m04 exact
    ev = _score(["pin_l05", "pin_m04", "pin_m09", "pin_r00"], target)
    assert ev.success is False
    assert ev.score == pytest.approx(0.0)        # 2 exact - 2 extra
    fm = ev.factor_metrics
    assert (fm["boards_exact"], fm["boards_off_gt1"], fm["boards_wrong_column"]) == (2.0, 1.0, 1.0)
    held = _score(["pin_l02", "pin_m04", "pin_r00"], target, held="shelf_4",
                  pile=["shelf_0"])
    assert held.score == 0.0 and held.success is False
    assert held.factor_metrics["boards_unplaced"] == 1.0
    not_picked = _score(["pin_l02", "pin_m04", "pin_r00"], target,
                        pile=["shelf_0", "shelf_1"])
    assert not_picked.factor_metrics["boards_not_picked"] == 1.0
    assert not_picked.score == pytest.approx(3 / 4)


def test_boards_are_interchangeable():
    target = ["pin_l01", "pin_m05", "pin_r08", "pin_r03"]
    a = _score(target, target)
    b = _score(list(reversed(target)), target)
    assert (a.success, a.score) == (b.success, b.score) == (True, 1.0)


# ------------------------------------------------------------- generation

def test_hard_test_case_admits_and_is_deterministic(monkeypatch):
    monkeypatch.setenv("VIF_BOOKCASE_SPLIT", "train")
    a, b = _hard(10000), _hard(10000)
    assert canonical_json(a.to_dict()) == canonical_json(b.to_dict())
    assert family_gate(a)["pass"]
    for m in a.tasks:
        assert m.mission["mission_type"] == "d7_pins" and m.mission["family"] == "bookcase_shelves"
        assert L.MIN_BOARDS <= len(m.mission["occupied_slots"]) <= L.MAX_BOARDS
        assert L.admissible(m.mission["occupied_slots"])
    assert a.test_scene.table["bookcase_profile"] == "hard"
    assert len({tuple(m.mission["occupied_slots"]) for m in a.tasks}) == 3


def test_easy_row_is_unchanged_by_the_profile_argument():
    a = generate_test_case(0, CELL)
    b = generate_test_case(0, CELL, profile="easy")
    assert canonical_json(a.to_dict()) == canonical_json(b.to_dict())
    assert a.tasks[0].mission["mission_type"] == "d7_slots"


def test_text_names_columns_and_hole_numbers_and_stays_short():
    text = hard.pins_text(["pin_l00", "pin_l05", "pin_m09", "pin_r03"])
    assert "left column holes 1 and 6" in text
    assert "middle column hole 10" in text and "right column hole 4" in text
    for seed in range(10000, 10010):
        for m in _hard(seed).tasks:
            # the baseline CLIP text tower reads 77 tokens; words are a safe proxy
            # (tests/... CLIP count measured at <= 53 tokens on 180 tasks)
            assert len(m.instruction_spec["text"].split()) <= 45


def test_oracle_on_spec_realises_every_task():
    test_case = _hard(10003)
    ev = BookcaseShelvesEvaluator()
    for task in test_case.tasks:
        env = SpecTabletopEnv(mode="suction")
        env.reset(test_case.test_scene)
        traj = BookcaseShelvesOracle().run(env, task)
        assert ev.score(traj, env.state(), task).success


# ------------------------------------------------------------- registration

def test_row_is_registered_everywhere():
    from vifbench.eval import runner
    from vifbench.interface import suite

    assert runner.split_family_id("bookcase_hard") == ("bookcase_shelves", "hard")
    assert runner._rollout_timeout_seconds("bookcase_hard") == 10800.0
    assert suite.SUBFAMILIES["bookcase_shelves/advanced"]["profile"] == "hard"


# ------------------------------------------------------------- arm execution_backend

def test_arm_backend_scores_identically_to_spec():
    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv

    test_case = _hard(10001)
    evaluator = BookcaseShelvesEvaluator()
    matrices = {}
    for execution_backend, factory in (("spec", lambda: SpecTabletopEnv(mode="suction")),
                             ("arm", BookcaseShelvesArmEnv)):
        matrix = []
        for task in test_case.tasks:
            env = factory()
            try:
                env.reset(test_case.test_scene)
                traj = BookcaseShelvesOracle().run(env, task)
                fs = env.state()
                matrix.append([round(evaluator.score(traj, fs, t).score, 6) for t in test_case.tasks])
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
        matrices[execution_backend] = matrix
    assert matrices["spec"] == matrices["arm"]
    assert [matrices["arm"][i][i] for i in range(3)] == [1.0, 1.0, 1.0]


def test_raw_osc_release_snaps_to_the_nearest_hole():
    """Suction off with the board between two holes of a column seats it
    on the NEAREST hole (physical seat snap); scoring then decides what
    that hole is worth."""
    from vifbench.envs.bookcase_arm import BookcaseShelvesArmEnv
    from vifbench.families.bookcase_shelves import hard_render as H

    test_case = _hard(10002)
    env = BookcaseShelvesArmEnv()
    try:
        env.reset(test_case.test_scene)
        top = H._pile_center(H.N_PILE - 1)
        att = H._attach_of(top)
        hole = "pin_m04"
        seat = H._slot_world(hole)
        # aim 40% of a pitch ABOVE hole 4: nearest is still hole 4
        aim = seat + np.array([0.0, 0.0, 0.4 * L.HOLE_PITCH])
        seat_ee = H._attach_of(aim)
        stage = np.array([seat_ee[0], H.STAGE_Y, seat_ee[2]])

        def drive(point, grip, max_steps=300):
            # raw-OSC displacements integrate into the env's EE setpoint: command
            # against that setpoint, check arrival on the measured EE
            for _ in range(max_steps):
                if float(np.linalg.norm(np.asarray(point) - env.rig.ee())) < 0.004:
                    return
                sp = getattr(env, "_osc_setpoint", None)
                delta = np.asarray(point) - (env.rig.ee() if sp is None else sp)
                action = np.zeros(7)
                action[:3] = delta * 0.5
                action[6] = grip
                env.step({"osc": action})

        drive(att + [0, 0, 0.10], -1.0)
        drive(att, -1.0)
        on = np.zeros(7)
        on[6] = 1.0
        assert env.step({"osc": on})[2]["attached"] is not None
        drive(att + [0, 0, 0.10], 1.0)
        drive(stage, 1.0)
        drive(seat_ee, 1.0)
        off = np.zeros(7)
        off[6] = -1.0
        assert env.step({"osc": off})[2]["released"] is not None
        occ = env.state()["occupancy"]
        assert [h for h, v in occ.items() if v is not None] == [hole]
        assert np.allclose(env.rig.get_mocap(next(n for s, n in env._seated.items())), seat)
    finally:
        env.close()


def test_seen_split_samples_only_recorded_training_targets(monkeypatch):
    """Held-out scene samples only recorded training targets, never held-out targets."""
    from vifbench.eval.splits import _reference, mission_key

    seen = {L.target_key(t) for t in hard.seen_targets()}
    ref = set(_reference("bookcase_shelves", "hard")["mission_keys"])
    assert len(seen) >= 500
    assert not any(L.is_held_out(k.split("+")) for k in seen)
    monkeypatch.setenv("VIF_BOOKCASE_SPLIT", "heldout_scene")
    for seed in (11000, 11001):
        for m in _hard(seed).tasks:
            assert not L.is_held_out(m.mission["occupied_slots"])
            assert mission_key(m) in ref

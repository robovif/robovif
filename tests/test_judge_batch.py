"""The release, pour fill-band and loaded-crate rules and the touch contact rule, without physics."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.core.release import RELEASE_SETTLE_SECONDS, released_for_settle


@pytest.mark.parametrize("seconds,expected", [(RELEASE_SETTLE_SECONDS, True), (9., True), (.499, False),
                                              (float("nan"), False), (None, False), ("1", False)])
def test_release_needs_a_finger_free_settle(seconds, expected):
    assert released_for_settle(seconds) is expected


def test_organize_accepts_a_closed_empty_hand_and_rejects_finger_contact():
    from vifbench.families.organize.evaluator import released_and_still
    state = dict(gripper_released=False, finger_object_contact=False, robot_object_contact=False,
                 objects=[dict(linear_speed=0., angular_speed=0.)])
    assert released_and_still(state)
    assert not released_and_still(dict(state, finger_object_contact=True))
    assert not released_and_still(dict(state, robot_object_contact=True))
    missing = {k: v for k, v in state.items() if k != "finger_object_contact"}
    assert not released_and_still(missing)


def test_coloring_release_needs_the_settle_and_the_markers():
    from vifbench.families.coloring.evaluator import ColoringEvaluator
    from vifbench.envs.tabletop import Trajectory
    mission = dict(picture="cat", assignments={})
    from vifbench.families.coloring.catalog import regions
    state = dict(region_shades={r: None for r in regions("cat")}, physics_valid=True, settled_seconds=.5,
                 finger_free_seconds=.5, markers={str(i): dict(released=True, off_page=True) for i in range(8)})
    judge = ColoringEvaluator()
    assert judge.score(Trajectory(), state, mission).success
    assert not judge.score(Trajectory(), dict(state, finger_free_seconds=.3), mission).success
    assert not judge.score(Trajectory(), {k: v for k, v in state.items() if k != "finger_free_seconds"}, mission).success


def test_pour_progress_follows_the_judge_band():
    from vifbench.families.pour_manner.evaluator import FILL_MAX, FILL_MIN, cup_progress
    mission = dict(order=["a"], sides=["far"])
    row = dict(cup="a", side="far", first=0., last=1.)
    for count, expected in ((FILL_MIN, 1.), (FILL_MAX, 1.), (FILL_MIN-1, 0.), (FILL_MAX+1, 0.), (0, 0.), (24, 0.)):
        got = cup_progress(mission, ["a"], [count], [row], {0}, success=False)
        assert (got > 0) == bool(expected), count


def test_a_rocked_pot_is_not_carried_but_a_lifted_one_is():
    from vifbench.families.pour_manner.evaluator import airborne_frames
    times = np.arange(5)*.05
    home = np.zeros(3)
    pot = np.array([[0, 0, 0], [0, 0, .009], [.007, 0, 0], [0, 0, .02], [0, 0, 0]], float)
    # Frames 1 and 2 touch the table within their interval; frame 3 does not.
    got = airborne_frames(pot, home, times, [.04, .05, .09, .19])
    assert got.tolist() == [False, False, False, True, False]
    assert airborne_frames(pot, home, times, []).tolist() == [False, True, True, True, False]


def test_oracle_dose_stays_11_to_13_at_the_finish():
    from vifbench.families.pour_manner import prediction
    source = open(prediction.__file__).read()
    assert "dosed=all(11<=count<=13" in source


def _pose(x, y=0., z=0., tilt=0.):
    half = tilt/2
    return dict(xyz=[x, y, z], quat=[math.cos(half), math.sin(half), 0., 0.])


def test_cargo_tolerance_comes_from_the_car_geometry():
    from vifbench.families.train_cargo import design as d
    from vifbench.families.train_cargo.evaluator import (LOADED_TILT_RAD, LOADED_XY_TOL, LOADED_Z_TOL,
                                                         XY_TOL, Z_TOL, pose_close)
    assert LOADED_XY_TOL == pytest.approx(.007)
    assert LOADED_Z_TOL == pytest.approx(.005)
    # Margin against the nearest wrong positions: half to the next car and to the next level.
    assert LOADED_XY_TOL < (d.CAR_X[1]-d.CAR_X[0])/2 - .03
    assert LOADED_Z_TOL < d.CRATE[2]/2 - .005
    assert math.atan(d.GUIDE_HEIGHT/d.CRATE[1]) < LOADED_TILT_RAD
    target = [0., 0., d.DECK]
    loaded = dict(xy_tol=LOADED_XY_TOL, z_tol=LOADED_Z_TOL, tilt_tol=LOADED_TILT_RAD)
    # The report's example: 4.8 mm off centre, 2 mm high.
    assert pose_close(_pose(.0048, z=d.DECK+.002), target, **loaded)
    assert not pose_close(_pose(.0048, z=d.DECK+.002), target)
    # Riding one rail across the crate's width.
    assert pose_close(_pose(0., z=d.DECK+.002, tilt=math.atan(d.GUIDE_HEIGHT/d.CRATE[1])), target, **loaded)
    # Wrong car, wrong level, tipped.
    assert not pose_close(_pose(d.CAR_X[1]-d.CAR_X[0], z=d.DECK), target, **loaded)
    assert not pose_close(_pose(0., z=d.DECK+d.CRATE[2]), target, **loaded)
    assert not pose_close(_pose(0., z=d.DECK, tilt=math.radians(9)), target, **loaded)
    # An unused crate keeps the strict limits.
    assert (XY_TOL, Z_TOL) == (.003, .001)


def test_cargo_guide_rails_are_part_of_their_car():
    from vifbench.families.train_cargo.design import fixtures
    names = [g["name"] for g in fixtures((0., 0.)) if g.get("name") and "guide" in g["name"]]
    assert names and all(n.split("_")[0] in ("car1", "car2", "car3") for n in names)


def _touch_env(contacts, *, fingertips, parts, robot, toys):
    from vifbench.envs import robot as R
    names = {1: "gripper0_right_finger1_pad", 2: "gripper0_right_hand_collision", 3: "toy_p1", 4: "table", 5: "robot0_link7", 6: "other"}
    sim = SimpleNamespace(
        data=SimpleNamespace(ncon=len(contacts), contact=contacts, _data=None),
        model=SimpleNamespace(_model=None, geom_id2name=names.get))
    backend = SimpleNamespace(sim=sim, vif_fingertip_geom_ids=fingertips, vif_part_geom_ids=parts,
                              vif_table_geom_id=4, vif_robot_geom_ids=robot)
    return SimpleNamespace(_backend=backend, _toy_slides=toys, _require_backend=lambda: None), R


def _contact(a, b):
    return SimpleNamespace(geom1=a, geom2=b, dist=-1e-4, pos=np.array([.1, .2, .3]))


@pytest.mark.parametrize("pair,toys,expected", [
    ((1, 3), {"p1": (0, .01)}, ["1"]),      # fingertip on toy
    ((2, 3), {"p1": (0, .01)}, ["body"]),   # palm on toy
    ((3, 5), {"p1": (0, .01)}, ["body"]),   # arm link on toy
    ((2, 4), {"p1": (0, .01)}, []),         # palm on table: not a touch
    ((2, 6), {"p1": (0, .01)}, []),         # palm on anything else
    ((2, 3), {}, []),                       # other families keep fingertips only
    ((1, 4), {}, ["1"]),                    # fingertip on the table, as before
])
def test_touch_counts_any_robot_body_on_a_toy(monkeypatch, pair, toys, expected):
    import mujoco
    monkeypatch.setattr(mujoco, "mj_contactForce", lambda m, d, i, f: f.__setitem__(0, 1.))
    env, R = _touch_env([_contact(*pair)], fingertips={1}, parts={3: "p1"}, robot={1, 2, 5}, toys=toys)
    rows = R.RobotTabletopEnv._relevant_contacts(env)
    assert [row["finger_side"] for row in rows] == expected
    if expected:
        assert rows[0]["part_id"] == ("p1" if 3 in pair else None)

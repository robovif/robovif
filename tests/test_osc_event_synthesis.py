from __future__ import annotations

import numpy as np
import pytest

import vifbench.eval.runner as runner
from vifbench.envs.robot import RobotTabletopEnv
from vifbench.envs.robot_driver import RobotDriverEnv
from vifbench.envs.robot_gripper import RobotGripperEnv
from vifbench.envs.robot_pick_place import GripperOscEventDetector
from vifbench.envs.robot_stylus import RobotStylusEnv, stylus_command_transition
from vifbench.envs.robot_suction import (
    RobotSuctionEnv,
    suction_command_transition,
)
from vifbench.families.organize import (
    OrganizeEvaluator,
    OrganizeOracle,
    generate_test_case as generate_organize_test_case,
)
from vifbench.families.touch_in_order import generate_test_case


def test_suction_command_hysteresis_emits_only_threshold_crossings() -> None:
    active = False
    transitions = []
    for command in (0.0, 0.5, 0.51, 0.4, 0.3, 0.29, 0.4, 0.7):
        active, transition = suction_command_transition(active, command)
        transitions.append((active, transition))

    assert transitions == [
        (False, None),
        (False, None),
        (True, "engage"),
        (True, None),
        (True, None),
        (False, "release"),
        (False, None),
        (True, "engage"),
    ]


def test_suction_dialect_records_open_unheld_and_closed_held_channel() -> None:
    env = RobotSuctionEnv()
    action = np.zeros(7, dtype=np.float32)
    env._set_scripted_aux_action(action)
    assert action[6] == -1.0

    env._held_obj = "token"
    env._set_scripted_aux_action(action)
    assert action[6] == 1.0


def test_stylus_command_hysteresis_and_recorded_channel_follow_pen_state() -> None:
    active, transition = stylus_command_transition(False, 0.51)
    assert (active, transition) == (True, "down")
    assert stylus_command_transition(active, 0.3) == (True, None)
    assert stylus_command_transition(active, 0.29) == (False, "up")

    env = RobotStylusEnv()
    action = np.zeros(7, dtype=np.float32)
    env._set_scripted_aux_action(action)
    assert action[6] == -1.0
    env._pen_command = "down"
    env._set_scripted_aux_action(action)
    assert action[6] == 1.0


def test_touch_contact_latch_rearms_on_direct_part_identity_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = RobotTabletopEnv()
    env.scene = object()
    recorded: list[list[dict]] = []
    contacts = [
        [{"part_id": "a", "xy": np.zeros(2)}],
        [{"part_id": "a", "xy": np.zeros(2)}],
        [{"part_id": "b", "xy": np.zeros(2)}],
    ]
    monkeypatch.setattr(env, "_relevant_contacts", lambda: contacts.pop(0))
    monkeypatch.setattr(env, "_record_touch", lambda value: recorded.append(value))

    for _ in range(3):
        env._after_public_osc_step(np.zeros(7, dtype=np.float32))

    assert [[entry["part_id"] for entry in value] for value in recorded] == [
        ["a"],
        ["b"],
    ]


def _toy_press_env(monkeypatch: pytest.MonkeyPatch, ticks: list[tuple]) -> list[str]:
    """Drive the OSC touch synthesis over (contact part | None, slide q, eef z) ticks."""

    from types import SimpleNamespace

    env = RobotTabletopEnv()
    env.scene = object()
    qpos = np.zeros(1)
    env._backend = SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)))
    env._toy_slides = {"a": (0, 0.015), "b": (0, 0.015)}
    recorded: list[str] = []
    state: dict = {}
    monkeypatch.setattr(
        env,
        "_relevant_contacts",
        lambda: [] if state["part"] is None else [{"part_id": state["part"], "xy": np.zeros(2)}],
    )
    monkeypatch.setattr(env, "_eef_pos", lambda: np.asarray([0.0, 0.0, state["z"]]))
    monkeypatch.setattr(env, "_record_touch", lambda value: recorded.append(value[0]["part_id"]))
    for part, q, z in ticks:
        state.update(part=part, z=z)
        qpos[0] = q
        env._after_public_osc_step(np.zeros(7, dtype=np.float32))
    return recorded


def test_toy_press_contact_flicker_is_one_touch(monkeypatch: pytest.MonkeyPatch) -> None:
    # measured on a recorded oracle press (seed 10000 task 0, toy p0): the
    # slide is kicked away on the way down and its rebound catches the
    # retreating fingertip -- three contact edges, one press
    ticks = [
        ("a", -0.0052, 0.8640),
        (None, -0.0113, 0.8584),
        ("a", -0.0143, 0.8549),
        ("a", -0.0150, 0.8532),
        (None, -0.0137, 0.8553),
        ("a", -0.0117, 0.8573),
        (None, -0.0032, 0.8660),
        (None, 0.0015, 0.8725),
        # a genuine second press after the toy recovered and the tip lifted
        ("a", -0.0040, 0.8640),
    ]
    assert _toy_press_env(monkeypatch, ticks) == ["a", "a"]


def test_toy_press_latch_rearms_on_other_part(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = [
        ("a", -0.010, 0.86),
        ("b", -0.010, 0.85),
        ("a", -0.010, 0.85),
    ]
    assert _toy_press_env(monkeypatch, ticks) == ["a", "b", "a"]


def test_touch_contact_latch_uses_table_fallback_part_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = RobotTabletopEnv()
    env.scene = generate_test_case(61, "a3.b1.c1.d2").test_scene
    first, second = env.scene.parts[:2]

    def table_contacts(pose: dict) -> list[dict]:
        point = np.asarray(pose["xy"], dtype=float)
        return [
            {"part_id": None, "xy": point, "finger_side": "1"},
            {"part_id": None, "xy": point, "finger_side": "2"},
        ]

    sequence = [table_contacts(first[1]), table_contacts(second[1])]
    monkeypatch.setattr(env, "_relevant_contacts", lambda: sequence.pop(0))
    monkeypatch.setattr(env, "_eef_pos", lambda: np.asarray([0.0, 0.0, 0.8]))

    env._after_public_osc_step(np.zeros(7, dtype=np.float32))
    env._after_public_osc_step(np.zeros(7, dtype=np.float32))

    assert [event["part_id"] for event in env.trajectory.events] == [
        first[0]["id"],
        second[0]["id"],
    ]


@pytest.mark.parametrize(
    ("family", "env_type"),
    [
        ("touch_in_order", RobotTabletopEnv),
        ("winding_trace", RobotStylusEnv),
        ("fastener_press", RobotDriverEnv),
    ],
)
def test_pi05_families_are_gated_by_named_per_env_capability(
    family: str,
    env_type: type,
) -> None:
    assert runner.robot_env_class_for_family(family) is env_type
    assert runner.require_osc_event_synthesis(family) == (
        env_type.osc_event_synthesis_contract
    )


def test_pi05_gate_names_an_env_without_event_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MissingOscEvents:
        supports_osc_event_synthesis = False

    monkeypatch.setattr(
        runner,
        "robot_env_class_for_family",
        lambda _family, _end_effector=None: MissingOscEvents,
    )
    with pytest.raises(
        ValueError,
        match="MissingOscEvents lacks OSC event synthesis",
    ):
        runner.require_osc_event_synthesis("touch_in_order")


def test_organize_gripper_exposes_named_osc_event_synthesis() -> None:
    from vifbench.families.organize.env import OrganizeEnv
    assert runner.robot_env_class_for_family("organize") is OrganizeEnv
    assert runner.require_osc_event_synthesis(
        "organize"
    ) == OrganizeEnv.osc_event_synthesis_contract
    with pytest.raises(ValueError, match="only gripper"):
        runner.require_osc_event_synthesis("organize", "suction")


def test_block_build_uses_native_physical_state_contract() -> None:
    from vifbench.families.block_build.environment import BlockBuildEnv

    assert runner.robot_env_class_for_family("block_build") is BlockBuildEnv
    assert runner.require_osc_event_synthesis("block_build") == "block_build.physical_state.v1"
    with pytest.raises(ValueError, match="requires the Panda gripper"):
        runner.require_osc_event_synthesis("block_build", "suction")


def test_pi05_gate_refuses_family_without_robot_osc_env() -> None:
    with pytest.raises(ValueError, match="cloth_fold.*no robot OSC environment"):
        runner.require_osc_event_synthesis("cloth_fold")


def test_gripper_osc_capability_is_scoped_to_organize() -> None:
    assert RobotGripperEnv.supports_osc_event_synthesis
    assert RobotGripperEnv.osc_event_synthesis_families == ("organize",)
    assert RobotGripperEnv(slip_distance=0.02)._osc_event_detector.slip_distance_m == (
        pytest.approx(0.02)
    )


def test_gripper_detector_is_force_gated_hysteretic_and_settle_delayed() -> None:
    detector = GripperOscEventDetector(
        acquire_steps=3,
        carry_steps=2,
        release_steps=3,
        settle_min_steps=3,
        settle_stable_steps=2,
        minimum_closure_force_n=1.0,
        lift_threshold_m=0.01,
        settle_linear_speed_m_s=0.01,
        settle_angular_speed_rad_s=0.1,
    )
    position = {"token": [0.0, 0.0, 0.02]}

    def tick(
        *,
        command: float = 1.0,
        sides: tuple[str, ...] = ("1", "2"),
        forces: tuple[float, ...] = (-4.0, 4.0),
        z: float = 0.02,
        relative_z: float = 0.10,
        tool_x: float = 0.0,
        linear_speed: float = 0.0,
        angular_speed: float = 0.0,
    ) -> list[dict]:
        position["token"] = [0.0, 0.0, z]
        return detector.update(
            command=command,
            contact_sides={"token": sides} if sides else {},
            closure_forces_n=forces,
            tool_position=[tool_x, 0.0, z + relative_z],
            obj_positions=position,
            obj_orientations={"token": [1.0, 0.0, 0.0, 0.0]},
            relative_z_by_obj={"token": relative_z},
            linear_speeds_m_s={"token": linear_speed},
            angular_speeds_rad_s={"token": angular_speed},
        )

    assert tick(forces=(-0.2, 0.2)) == []
    assert tick() == []
    assert tick(sides=()) == []
    assert tick() == []
    assert tick() == []
    acquired = tick()
    assert [event["kind"] for event in acquired] == ["grasp_acquired"]

    assert tick(z=0.031) == []
    carried = tick(z=0.032)
    assert [event["kind"] for event in carried] == ["carry"]
    assert detector.phase == "carried"

    assert tick(command=-1.0, sides=(), tool_x=0.1) == []
    assert detector.release_in_progress
    assert tick(command=-1.0) == []
    assert tick(command=-1.0, sides=()) == []
    assert tick(command=-1.0, sides=()) == []
    released = tick(command=-1.0, sides=())
    assert [event["kind"] for event in released] == ["release"]
    assert detector.phase == "settling"
    assert released[0]["release_tool_position"][0] == pytest.approx(0.0)

    assert tick(command=1.0) == []
    assert tick(command=1.0) == []
    reacquired = tick(command=1.0)
    assert [event["kind"] for event in reacquired] == [
        "release_reacquired"
    ]
    assert detector.phase == "carried"

    assert tick(command=-1.0, sides=(), tool_x=0.1) == []
    assert tick(command=-1.0, sides=(), tool_x=0.2) == []
    released = tick(command=-1.0, sides=(), tool_x=0.3)
    assert [event["kind"] for event in released] == ["release"]
    assert released[0]["release_tool_position"][0] == pytest.approx(0.1)

    assert tick(command=1.0, sides=("1",)) == []
    assert tick(command=1.0, sides=("1",)) == []
    assert tick(command=1.0, sides=("1",)) == []
    assert detector.settle_steps == 0
    assert detector.phase == "settling"
    assert tick(
        command=-1.0,
        sides=(),
        linear_speed=0.03,
    ) == []
    assert tick(command=-1.0, sides=()) == []
    placed = tick(command=-1.0, sides=())
    assert [event["kind"] for event in placed] == ["placement"]
    assert detector.phase == "idle"
    assert tick(command=-1.0, sides=()) == []


def test_gripper_detector_treats_sustained_vertical_creep_as_release() -> None:
    detector = GripperOscEventDetector(
        acquire_steps=1,
        carry_steps=1,
        release_steps=2,
        settle_min_steps=1,
        settle_stable_steps=1,
        lift_threshold_m=0.01,
        slip_distance_m=0.01,
    )

    def tick(
        z: float,
        relative_z: float,
        *,
        sides: tuple[str, ...] = ("1", "2"),
        tool_x: float = 0.0,
    ) -> list[dict]:
        return detector.update(
            command=1.0,
            contact_sides={"token": sides} if sides else {},
            closure_forces_n=(-5.0, 5.0),
            tool_position=[tool_x, 0.0, z + relative_z],
            obj_positions={"token": [0.0, 0.0, z]},
            obj_orientations={"token": [1.0, 0.0, 0.0, 0.0]},
            relative_z_by_obj={"token": relative_z},
            linear_speeds_m_s={"token": 0.0},
            angular_speeds_rad_s={"token": 0.0},
        )

    assert [event["kind"] for event in tick(0.02, 0.10)] == [
        "grasp_acquired"
    ]
    assert [event["kind"] for event in tick(0.04, 0.10)] == ["carry"]
    assert tick(0.04, 0.112, tool_x=0.1) == []
    release = tick(0.04, 0.112, sides=(), tool_x=0.2)
    assert [event["kind"] for event in release] == ["release"]
    assert release[0]["trigger"] == "vertical_creep"
    assert release[0]["release_tool_position"][0] == pytest.approx(0.1)


def test_gripper_detector_preserves_next_grasp_during_prior_settle() -> None:
    detector = GripperOscEventDetector(
        acquire_steps=3,
        carry_steps=1,
        release_steps=1,
        settle_min_steps=3,
        settle_stable_steps=2,
        lift_threshold_m=0.01,
    )
    positions = {
        "a": [0.0, 0.0, 0.02],
        "b": [0.1, 0.0, 0.02],
    }
    orientations = {
        "a": [1.0, 0.0, 0.0, 0.0],
        "b": [1.0, 0.0, 0.0, 0.0],
    }

    def tick(
        contacts: dict[str, tuple[str, ...]],
        *,
        command: float,
        a_z: float = 0.02,
    ) -> list[dict]:
        positions["a"] = [0.0, 0.0, a_z]
        return detector.update(
            command=command,
            contact_sides=contacts,
            closure_forces_n=(-5.0, 5.0),
            tool_position=[0.0, 0.0, 0.12],
            obj_positions=positions,
            obj_orientations=orientations,
            relative_z_by_obj={
                obj_id: 0.12 - float(position[2])
                for obj_id, position in positions.items()
            },
            linear_speeds_m_s={"a": 0.0, "b": 0.0},
            angular_speeds_rad_s={"a": 0.0, "b": 0.0},
        )

    for _ in range(2):
        assert tick({"a": ("1", "2")}, command=1.0) == []
    assert [event["kind"] for event in tick(
        {"a": ("1", "2")}, command=1.0
    )] == ["grasp_acquired"]
    assert [event["kind"] for event in tick(
        {"a": ("1", "2")}, command=1.0, a_z=0.04
    )] == ["carry"]
    assert [event["kind"] for event in tick({}, command=-1.0)] == [
        "release"
    ]

    assert tick({"b": ("1", "2")}, command=1.0) == []
    assert tick({"b": ("1", "2")}, command=1.0) == []
    transitions = tick({"b": ("1", "2")}, command=1.0)
    assert [event["kind"] for event in transitions] == [
        "placement",
        "grasp_acquired",
    ]
    assert detector.phase == "acquired"
    assert detector.active_obj_id == "b"


def test_gripper_finalize_keeps_release_ticks_on_the_raw_detector_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = RobotGripperEnv()
    env._osc_event_detector.phase = "carried"
    env._osc_event_detector.obj_id = "token"
    env._osc_event_detector._release_requested = True
    updates: list[bool] = []

    monkeypatch.setattr(env, "_eef_pos", lambda: np.zeros(3, dtype=float))

    def servo(_target: np.ndarray, *, record_samples: bool) -> None:
        assert record_samples is False
        assert env._osc_public_step is True
        env._osc_event_detector.reset()

    monkeypatch.setattr(env, "_servo_once", servo)
    monkeypatch.setattr(
        env,
        "_update_osc_event_synthesis",
        lambda: updates.append(True),
    )

    env.finalize_osc_events()

    assert updates == [True]
    assert env._osc_public_step is False


@pytest.mark.remote_mujoco
def test_gripper_raw_osc_replay_matches_oracle_token_scoring_verdict() -> None:
    # Historical regression identifier; the public family now executes native
    # Household tasks, not the retired Token event-synthesis oracle.
    import copy
    from vifbench.families.organize.env import OrganizeEnv
    from vifbench.families.organize.budget import step_budget
    test_case=generate_organize_test_case(10000,"a1.b1.c1.d7",mission_type="copy_placement")
    task=test_case.tasks[0];oracle_env=OrganizeEnv(seed=test_case.test_scene.seed)
    try:
        oracle_env.reset(test_case.test_scene)
        OrganizeOracle().run(oracle_env,task)
        actions=copy.deepcopy(oracle_env.trajectory.actions)
        recorded_qpos=np.asarray(oracle_env.qpos_track).copy()
        oracle_state=oracle_env.state()
        oracle_verdict=OrganizeEvaluator().score(oracle_env.trajectory,oracle_state,task)
    finally:
        oracle_env.close()
    assert actions and len(actions)<=step_budget("copy_placement")
    assert oracle_verdict.success and oracle_state['physics_coverage_complete']
    assert oracle_state['max_penetration_m']<=.001
    replay=OrganizeEnv(seed=test_case.test_scene.seed)
    try:
        replay.reset(test_case.test_scene)
        for action in actions:replay.step(action)
        state=replay.state();verdict=OrganizeEvaluator().score(replay.trajectory,state,task)
        assert np.array_equal(np.asarray(replay.qpos_track),recorded_qpos)
        assert state['physics_coverage_complete'] and state['geometry_complete']
        assert state['physics_samples']==state['physics_expected_samples']==25*len(actions)
        assert verdict.success==oracle_verdict.success
        assert verdict.score==pytest.approx(oracle_verdict.score)
        assert verdict.factor_metrics==pytest.approx(oracle_verdict.factor_metrics)
    finally:
        replay.close()

"""full proprioception: layout, live command target, offline replay."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.test_planned_setpoint import controlled_env  # noqa: F401  (fixture)
from vifbench.action_contract import PANDA_MEMORY_ID, panda_contract
from vifbench.envs.planned_setpoint import PlannedSetpoint
from vifbench.proprioception import (PROPRIO_NAMES, PROPRIO_STATE_DIM, align_quaternions, full_state, proprio_schema, quaternion,
                                     replay_command_targets, with_full_state)
from vifbench.envs.robot_observation import control_state_schema
from vifbench.envs.setpoint_guard import SETPOINT_WINDUP_M, SETPOINT_WINDUP_RAD


def test_schema_is_contiguous_and_keeps_the_9d_prefix():
    schema = proprio_schema()
    assert schema[:3] == control_state_schema(9)
    assert [f["slice"] for f in schema] == [[0, 3], [3, 7], [7, 9], [9, 16], [16, 19], [19, 23], [23, 24]]
    assert [f["name"] for f in schema][3:] == ["arm_qpos", "command_eef_pos_xyz", "command_eef_quat_wxyz", "gripper_command"]
    assert len(PROPRIO_NAMES) == PROPRIO_STATE_DIM == 24


def test_command_quaternion_follows_the_measured_hemisphere():
    down = quaternion(Rotation.from_rotvec([np.pi, 0, 0]).as_matrix())  # w = 0: the sign is otherwise arbitrary
    measured = np.r_[0., 0., 1., -down, 0., 0.]
    state = full_state(SimpleNamespace(_native_qids=np.arange(7), _native_aux_on=False, data=SimpleNamespace(qpos=np.zeros(9)),
                                       _motion_setpoint=SimpleNamespace(pos=np.zeros(3), rot=Rotation.from_rotvec([np.pi, 0, 0]).as_matrix())),
                       measured)
    np.testing.assert_allclose(state[19:23], -down, atol=1e-7)
    np.testing.assert_allclose(align_quaternions([down, down], [down, -down]), [down, -down])


def _measured9(pos, rot):
    return np.r_[pos, quaternion(rot), .01, -.01]


@pytest.mark.parametrize("fingers", [False, True])
def test_command_target_equals_integrator_memory_after_clipped_and_windup_steps(controlled_env, fingers):
    """The arm is blocked (measured pose barely moves) while the actions are
    oversized: every step is clipped, and the setpoint winds up against the
    10 cm / 0.5 rad guard. The observed command target must equal the live
    PlannedSetpoint memory and the offline replay of the same actions."""
    from robosuite.models.grippers.panda_gripper import PandaGripper
    env = controlled_env
    sp = PlannedSetpoint(env)
    gripper = PandaGripper()
    gripper.current_action = np.array([.2, -.2]) if fingers else np.zeros(2)
    env._gripper_model = gripper if fingers else None
    env._pose_hold_active = lambda: not fingers
    initial = {"schema": PANDA_MEMORY_ID, "position": sp.pos.tolist(), "rotation": sp.rot.tolist()}
    if fingers:
        initial["gripper_current_action"] = gripper.current_action.tolist()
    plant = SimpleNamespace()
    plant._backend = SimpleNamespace(robots=[SimpleNamespace(_ref_joint_pos_indexes=np.arange(7))],
                                     sim=SimpleNamespace(data=SimpleNamespace(qpos=np.linspace(-1, 1, 9))))
    plant._motion_setpoint = sp
    plant._gripper_model = gripper
    plant._pose_hold_active = lambda: not fingers

    rng = np.random.default_rng(0)
    states, actions, observed = [], [], []
    clipped = wound_pos = wound_rot = 0
    for t in range(25):
        pos = np.array([.001 * t, 0., -.0005 * t])  # blocked arm: creeps while commands run away
        rot = Rotation.from_rotvec([0., 0., .004 * t]).as_matrix()
        env._eef_pos = lambda pos=pos: pos
        env._eef_matrix = lambda rot=rot: rot
        state9 = _measured9(pos, rot)
        obs = full_state(plant, state9)
        assert obs.shape == (24,) and obs.dtype == np.float32
        np.testing.assert_array_equal(obs[:9], state9.astype(np.float32))
        np.testing.assert_allclose(obs[16:19], sp.pos, atol=1e-7)
        np.testing.assert_allclose(Rotation.from_quat(obs[[20, 21, 22, 19]]).as_matrix(), sp.rot, atol=2e-7)
        assert obs[23] == np.float32(gripper.current_action[-1] if fingers else 0.)
        a = np.r_[rng.uniform(.05, .2) * np.array([1., -.5, -1.]), rng.uniform(.3, .8) * np.array([0., .3, 1.]),
                  rng.choice([-1., -0.4, 0., 0.4, 1.])].astype(np.float32)
        clipped += np.linalg.norm(a[:3]) > .05
        states.append(state9.astype(np.float32)); actions.append(a); observed.append(obs)
        cmd = sp.command(a, 7)
        if fingers:
            gripper.format_action(np.array([cmd[6]]))
        wound_pos += np.linalg.norm(sp.pos - pos) > SETPOINT_WINDUP_M - 1e-9
        err = np.linalg.norm(Rotation.from_matrix(sp.rot @ rot.T).as_rotvec())
        wound_rot += err > SETPOINT_WINDUP_RAD - 1e-9
    assert clipped == 25 and wound_pos >= 10 and wound_rot >= 5

    contract = panda_contract(fingers=fingers)
    pos, quat, grip = replay_command_targets(states, actions, contract, initial)
    observed = np.asarray(observed)
    np.testing.assert_allclose(pos, observed[:, 16:19], atol=2e-6)
    np.testing.assert_allclose(np.abs(np.sum(quat * observed[:, 19:23], 1)), 1., atol=1e-6)
    assert (np.sum(observed[:, 3:7] * observed[:, 19:23], 1) >= 0).all()  # same hemisphere as measured
    np.testing.assert_allclose(grip, observed[:, 23], atol=1e-7)


def test_block_build_replay_matches_its_own_integration_law():
    rot0 = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
    initial = {"position": [0., 0., 1.], "rotation": rot0.tolist(), "gripper": -.57}
    states = np.tile(_measured9([0., 0., 1.], rot0), (6, 1))
    actions = np.zeros((6, 7)); actions[:, 2] = -.2; actions[:, 5] = .9; actions[:, 6] = [2, 0, -3, .4, 0, 1]
    pos, quat, grip = replay_command_targets(states, actions, {"id": "block_build.continuous_v1"}, initial)
    assert grip.tolist() == pytest.approx([-.57, 1., 0., -1., .4, 0.])
    np.testing.assert_allclose(pos[1], [0, 0, .95]); np.testing.assert_allclose(pos[2:, 2], .9, atol=1e-12)  # windup 10 cm
    angles = [np.linalg.norm(Rotation.from_quat(q[[1, 2, 3, 0]]).as_rotvec() - Rotation.from_matrix(rot0).as_rotvec())
              for q in quat]
    assert angles[0] == pytest.approx(0, abs=1e-9)
    assert max(Rotation.from_matrix(Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix() @ rot0.T).magnitude()
               for q in quat) <= SETPOINT_WINDUP_RAD + 1e-9


LIVE = [("touch_in_order", "a1.b1.c2.d2", {}), ("organize", "a1.b1.c2.d7", {"mission_type": "desk_zones"}),
        ("coloring", "a1.b1.c2.d10", {}),
        ("block_build", "a1.b1.c2.d7", {"mission_type": "bridge"}), ("train_cargo", "a1.b1.c2.d7", {"mission_type": "load"})]


@pytest.mark.remote_mujoco
@pytest.mark.parametrize("family,cell,options", LIVE, ids=[x[0] for x in LIVE])
def test_live_observation_reports_command_memory_and_replays(monkeypatch, family, cell, options):
    """Real plants: obs[:9] is the recorder state, obs[16:24] is the live
    command memory, and replaying the sent actions from the reset memory gives
    the same targets. Rotations are oversized so they are clipped; clipped
    translations and windup are covered by the controller-level test above."""
    from vifbench.eval import family_registry
    from vifbench.eval.splits import generate_test_case
    if family in ("organize", "block_build"):
        key = {"organize": "VIF_ORGANIZE_MISSION_TYPE", "block_build": "VIF_BLOCK_BUILD_MISSION_TYPE"}[family]
        monkeypatch.setenv(key, options["mission_type"])
    if family == "touch_in_order":
        monkeypatch.setenv("VIF_TOUCH_LEVEL", "easy")
    tc = generate_test_case(family, 0 if family == "coloring" else 10000, cell, split="train", **options)
    env = family_registry.make_env(family, "robot", tc)
    try:
        from vifbench.envs.contact_mode import ContactMode
        if hasattr(env, "configure_contact_mode"):
            env.configure_contact_mode(ContactMode.POLICY_EVALUATION)  # as the runner does for learned policies
        env.reset(tc.test_scene)
        contract = env.action_contract() if hasattr(env, "action_contract") else None
        if family == "block_build":
            initial = {"position": env.pos.tolist(), "rotation": env.rot.tolist(), "gripper": env.grip}
            contract = {"id": "block_build.continuous_v1"}
        else:
            initial = env.command_memory()
        states, actions, observed = [], [], []
        for t in range(12):
            obs = with_full_state(env, env.policy_observation())  # exactly what the runner hands a policy
            state = np.asarray(obs["state"], np.float32)
            assert state.shape == (24,) and np.isfinite(state).all()
            states.append(state[:9]); observed.append(state)
            # Slow moves up and sideways, away from contact; the rotation is oversized (clipped).
            a = np.r_[.012 * (-1.) ** t, .006, .01 if t < 6 else 0., 0., 0., .3 * (-1.) ** (t // 3),
                      (-1.) ** (t // 4)].astype(np.float32)
            if family == "touch_in_order":  # touch resets with the target off the hand: walk it to the hand
                gap = state[:3] - state[16:19]
                a[:6] = np.r_[gap * min(1., .02 / max(np.linalg.norm(gap), 1e-9)), 0., 0., 0.]
            actions.append(a)
            env.step({"osc": a})
        pos, quat, grip = replay_command_targets(states, actions, contract, initial)
        observed = np.asarray(observed)
        np.testing.assert_allclose(pos, observed[:, 16:19], atol=1e-5)
        np.testing.assert_allclose(np.abs(np.sum(quat * observed[:, 19:23], 1)), 1., atol=1e-5)
        assert (np.sum(observed[:, 3:7] * observed[:, 19:23], 1) >= 0).all()
        np.testing.assert_allclose(grip, observed[:, 23], atol=1e-6)
        assert np.abs(observed[:, 9:16]).sum() > 0  # arm joints are real
    finally:
        if hasattr(env, "close"):
            env.close()


def test_runner_proxy_hands_policies_the_full_state():
    from vifbench.eval.runner import _PolicyEnv

    class Plant:
        _native_qids = np.arange(7)
        _native_aux_on = True
        _motion_setpoint = SimpleNamespace(pos=np.array([.1, .2, .3]), rot=np.eye(3))
        data = SimpleNamespace(qpos=np.arange(9.))

        def step(self, action):
            return {"state": np.r_[0., 0., 0., 1., 0., 0., 0., .01, .01].astype(np.float32), "image": None}, False, {}

    obs, _, _ = _PolicyEnv(Plant(), 5).step({"osc": [0.] * 7})
    assert obs["state"].shape == (24,)
    np.testing.assert_allclose(obs["state"][9:], np.r_[np.arange(7.), .1, .2, .3, 1., 0., 0., 0., 1.], atol=1e-7)
    unknown = {"state": np.zeros(9, np.float32)}
    assert with_full_state(object(), unknown) is unknown  # stand-in plants keep their 9-D state


FURNITURE = [("bookcase_shelves", "a1.b1.c2.d7", 10000), ("box_modules", "a1.b1.c2.d7", 13000),
             ("paper_cut", "a1.b1.c2.d3", 10001), ("desk_lamp", "a1.b1.c2.d7", 10000)]


@pytest.mark.remote_mujoco
@pytest.mark.parametrize("family,cell,seed", FURNITURE, ids=[x[0] for x in FURNITURE])
def test_furniture_plants_report_finite_full_state(family, cell, seed):
    """Furniture rigs are read, not tested for setpoint semantics: the state must be
    24-D and finite, keep the 9-D prefix, and survive a few small steps."""
    from vifbench.eval import family_registry
    from vifbench.eval.splits import generate_test_case
    tc = generate_test_case(family, seed, cell, split="train")
    env = family_registry.make_env(family, "robot", tc)
    try:
        env.reset(tc.test_scene)
        for t in range(3):
            raw = env.policy_observation()
            state = with_full_state(env, raw)["state"]
            assert state.shape == (24,) and np.isfinite(state).all()
            np.testing.assert_array_equal(state[:9], np.asarray(raw["state"], np.float32))
            env.step({"osc": np.r_[0., 0., .005, 0., 0., 0., 0.].astype(np.float32)})
    finally:
        if hasattr(env, "close"):
            env.close()

"""Strict data admission and scored policy contact use distinct modes."""
import copy
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest

from vifbench.envs.contact_mode import ContactMode, PolicyPhysicsError, require_strict_contact
from vifbench.envs.native_panda import NativePandaPlant, NativePhysicalActionError
from vifbench.eval import runner
from vifbench.core.instruction import Instruction
from vifbench.families.touch_in_order import generate_test_case
from vifbench.families.touch_in_order.evaluator import Evaluation
from vifbench.envs.tabletop import Trajectory
from tests.test_robot_geometric_guard import fixture as robot_fixture


def native_fixture(depth, mode):
    """Real box/box contacts exercise conservative depth, including half-depth native contacts."""
    env, model, data, _ = robot_fixture(depth)
    plant = NativePandaPlant()
    plant.configure_contact_mode(mode)
    plant.model, plant.data, plant._mj = model, data, mujoco
    plant._native_peak_penetration_m = plant._native_peak_geometric_penetration_m = 0.
    plant._native_peak_conservative_penetration_m = 0.
    plant._native_geometry_checked_contact_observations = 0
    plant._native_geometry_unavailable_contact_observations = 0
    plant._native_geometry_complete = True
    plant._native_depth_observations = 0
    plant._native_depth_phase_counts = {}
    plant._native_last_depth_observation = None
    plant._motion_substep_observed_steps = 0
    plant._reset_tick_contact_depths()
    return plant


@pytest.mark.parametrize('path', ['native', 'robot'])
@pytest.mark.parametrize('mode,depth,refuses', [
    (ContactMode.STRICT, .00101, True),
    (ContactMode.POLICY_EVALUATION, .005, False),
    (ContactMode.POLICY_EVALUATION, .020, False),
    (ContactMode.POLICY_EVALUATION, .02001, True),
])
def test_contact_limits_on_both_panda_paths(path, mode, depth, refuses):
    if path == 'native':
        env = native_fixture(depth, mode)
        tick = lambda: env._observe_contacts('before_control', notify=False)
    else:
        env, _, _, _ = robot_fixture(depth)
        # The fake backend is already constructed; select mode before exposing it.
        backend = env._backend; env._backend = None
        env.configure_contact_mode(mode); env._backend = backend
        tick = lambda: env._apply_osc_action(np.zeros(7), record_samples=False)
    if refuses:
        with pytest.raises(Exception) as error: tick()
        assert isinstance(error.value, runner.PhysicalActionIncompletableError)
        assert getattr(error.value, 'vif_status', None) == ('physics_invalid' if mode is ContactMode.POLICY_EVALUATION else None)
    else:
        tick()
    assert env._policy_max_penetration_m == pytest.approx(depth, abs=1e-10)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, 1001.])
@pytest.mark.parametrize('path', ['native', 'robot'])
def test_policy_numerical_blowup_is_scored(path, value):
    if path == 'native':
        env = native_fixture(.0001, ContactMode.POLICY_EVALUATION)
        env.data.qvel[0] = value
        tick = lambda: env._observe_contacts('before_control', notify=False)
    else:
        env, _, data, _ = robot_fixture(.0001)
        env._contact_mode = ContactMode.POLICY_EVALUATION
        data.qvel[0] = value
        tick = lambda: env._apply_osc_action(np.zeros(7), record_samples=False)
    with pytest.raises(PolicyPhysicsError):tick()


def test_mode_is_typed_and_cannot_change_on_a_live_plant():
    plant = NativePandaPlant()
    with pytest.raises(TypeError):plant.configure_contact_mode('policy_evaluation')
    plant.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    with pytest.raises(ValueError, match='STRICT'):require_strict_contact(plant)
    plant._native_ready = True
    with pytest.raises(RuntimeError, match='before resetting'):plant.configure_contact_mode(ContactMode.STRICT)


class OneStepPolicy:
    requires_pixels = False
    def reset(self, policy_input):pass
    def act(self, obs):return {'osc':[0.]*7, 'done':True}


@pytest.mark.parametrize('depth,blowup', [(.005, False), (.02001, False), (.0001, True)])
def test_runner_scores_contact_by_outcome_and_keeps_invalid_in_denominator(monkeypatch, depth, blowup):
    case = generate_test_case(18, 'a3.b1.c1.d2')
    class ContactEnv(NativePandaPlant):
        def reset(self, scene):
            plant = native_fixture(depth, self.contact_mode)
            self.__dict__.update(plant.__dict__)
            self.trajectory = Trajectory()
            return {}
        def step(self, action):
            if blowup:self.data.qpos[0] = np.nan
            self._observe_contacts('before_control', notify=False)
            self.trajectory.actions.append(copy.deepcopy(action))
            return {}, False, {}
        def state(self):return {'value':float(self.data.qpos[0])}
        def close(self):pass
        def replay_admission_state(self):return None
    class Judge:
        def score(self, trajectory, final_state, task):return Evaluation(True, 1.)
    monkeypatch.setattr(runner, '_env', lambda *a:ContactEnv())
    monkeypatch.setattr(runner, '_oracle_budget', lambda *a, **k:(3, 'test'))
    monkeypatch.setattr(runner, '_family_components', lambda *a:(None, Judge, None))
    report = runner.run_test_case(case, [Instruction(text='test')]*3, OneStepPolicy())
    expected = 'ok' if depth == .005 else 'physics_invalid'
    assert [i['status'] for i in report['run_info']] == [expected]*3
    assert report['infra_failure_counts'] == {}
    assert report['scoring_status'] == 'scored'
    assert sum(bool(report['confusion_matrix'][i][i]) for i in range(3)) == (3 if expected == 'ok' else 0)
    assert all(i['contact_mode'] == ContactMode.POLICY_EVALUATION.value for i in report['run_info'])
    if not blowup:assert all(i['max_penetration_m'] == pytest.approx(depth) for i in report['run_info'])


def test_native_public_replay_agreement_between_modes():
    from tests.test_native_panda import initialize, FingerTool, assert_same
    strict = initialize(FingerTool())
    policy = NativePandaPlant()
    policy.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    initialize(FingerTool(), plant=policy)
    try:
        for action in ([.001,0,0,0,0,0,-1], [0,.001,0,0,0,0,1], [0.]*7):
            strict.step({'osc':action}); policy.step({'osc':action})
            np.testing.assert_array_equal(strict.integration_state(), policy.integration_state())
            assert_same(strict.public_memory_state(), policy.public_memory_state())
    finally:
        strict.close(); policy.close()


def test_evaluation_preserves_the_measured_50mm_tool_step_guard(monkeypatch):
    from tests.test_native_panda import initialize, FingerTool
    plant = NativePandaPlant()
    plant.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    initialize(FingerTool(), plant=plant)
    position = plant._eef_pos
    monkeypatch.setattr(plant, '_eef_pos', lambda:position()+([.051,0,0] if plant.data.time>=.05 else np.zeros(3)))
    try:
        with pytest.raises(PolicyPhysicsError, match='50 mm'):
            runner._PolicyEnv(plant, 1).step({'osc':[0,0,0,0,0,0,-1]})
    finally:plant.close()


def test_runner_does_not_serialize_corrupted_native_sensors(monkeypatch):
    """Use the real coloring state that rejects a nonfinite gripper vector."""
    from vifbench.families.coloring import generate_test_case as make_case
    from vifbench.families.coloring.env import ColoringEnv
    case = make_case(600, 'a1.b1.c1.d10', split='validation')
    def blowup(self, action, record_samples=True):
        self.data.qpos[self._native_finger_qids[0]] = np.nan
        self._check_policy_physics(self.data)
    monkeypatch.setattr(ColoringEnv, '_apply_osc_action', blowup)
    report = runner.run_test_case(case, [Instruction(text='test')]*3, OneStepPolicy(), 'robot')
    assert report['failure_counts'] == {'physics_invalid':3}
    assert report['infra_failure_counts'] == {}
    assert report['scoring_status'] == 'scored'
    assert report['success_rate'] == 0.
    assert all(info['control_steps'] == 1 for info in report['run_info'])


def test_strict_oracle_rejects_evaluation_mode_through_the_runner_proxy():
    plant = NativePandaPlant()
    plant.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    with pytest.raises(ValueError, match='STRICT'):
        require_strict_contact(runner._PolicyEnv(plant, 1))


def test_evaluation_observer_does_not_require_the_planned_controller():
    env, _, _, _ = robot_fixture(.0001)
    env._contact_mode = ContactMode.POLICY_EVALUATION
    env._motion_setpoint = None
    env._motion_sim_step_originals = {}
    env._motion_sim_step_instance_attributes = {}
    env._backend.sim.step = lambda:None
    env._backend.sim.step2 = lambda:None
    env._install_motion_substep_observer()
    assert set(env._motion_sim_step_originals) == {'step','step2'}


def test_warning_is_checked_even_when_mujoco_resets_the_native_clock():
    env, _, data, _ = robot_fixture(.0001)
    env._contact_mode = ContactMode.POLICY_EVALUATION
    env._motion_substep_last_time = 1.
    data.time = .002
    data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 1
    with pytest.raises(PolicyPhysicsError, match='BADQACC'):
        env._observe_motion_touch_substep()


def test_incomplete_geometry_keeps_known_penetration_in_diagnostics(monkeypatch):
    env, _, _, _ = robot_fixture(.025)
    env._contact_mode = ContactMode.POLICY_EVALUATION
    from vifbench.motion.contact_observer import ContactDepthObserver
    observer = ContactDepthObserver(env._backend.sim.model)
    original = observer.observe_pair
    def incomplete(data):
        row = original(data)
        row.update(depth_m=None, geometry_complete=False)
        return row
    monkeypatch.setattr(observer,'observe_pair',incomplete)
    env._motion_depth_observer=observer
    with pytest.raises(runner.PhysicalActionIncompletableError):
        env._apply_osc_action(np.zeros(7), record_samples=False)
    assert env._policy_max_penetration_m == pytest.approx(.025)
    assert env._policy_penetration_complete is False


@pytest.mark.parametrize('depth,refuses', [(.005, False), (.025, True)])
@pytest.mark.parametrize('mode', [ContactMode.STRICT, ContactMode.POLICY_EVALUATION])
def test_native_unsupported_certificate_keeps_contacts_and_strict_admission(monkeypatch,depth,refuses,mode):
    from vifbench.motion import contact_depth as module
    from vifbench.motion.contact_depth import ContactDepth
    env = native_fixture(depth, mode)
    original = module.contact_depth
    monkeypatch.setattr(module, 'prepare_contact_normal_bounds', lambda *a, **k:(None,)*env.data.ncon)
    def unsupported(*args):
        observed = original(*args)
        return ContactDepth(observed.native_depth_m, observed.geometric_depth_m, observed.depth_m, False)
    monkeypatch.setattr(module, 'contact_depth', unsupported)
    if mode is ContactMode.STRICT or refuses:
        with pytest.raises(runner.PhysicalActionIncompletableError) as caught:
            env._observe_contacts('before_control', notify=False)
        if mode is ContactMode.POLICY_EVALUATION:
            assert caught.value.geometry_complete is False
            assert caught.value.diagnostics['geometry_checked'] is False
            assert caught.value.diagnostics['pair']
    else:
        sample = env._observe_contacts('before_control', notify=False)
        assert len(sample.contacts) == env.data.ncon > 0
        assert not sample.geometry_complete
        assert all(not contact.geometry_checked for contact in sample.contacts)
        assert all(contact.geometry_method == 'uncertified_contact_depth' for contact in sample.contacts)
    assert env._policy_penetration_complete is False


def test_policy_skips_unsupported_scratch_callback_without_calling_it(monkeypatch):
    env, _, _, _ = robot_fixture(.005)
    env._contact_mode = ContactMode.POLICY_EVALUATION
    calls = []
    def callback(*args):calls.append(args)
    monkeypatch.setattr(mujoco, 'get_mjcb_control', lambda:callback)
    env._apply_osc_action(np.zeros(7), record_samples=False)
    assert not calls
    assert env._policy_max_penetration_m == pytest.approx(.005)
    assert env._policy_penetration_complete is False


def test_nonfinite_cached_contact_is_still_a_policy_numerical_failure():
    plant = NativePandaPlant()
    plant.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    with pytest.raises(PolicyPhysicsError, match='nonfinite contact'):
        plant._known_policy_depth({'evaluations':[dict(native_depth_m=None,
            native_known_depth_m=0., geometric_known_depth_m=0.)]},data=None,observer=None)


def test_partial_geometry_cannot_hide_a_nonfinite_model_bound(monkeypatch):
    env, model, _, _ = robot_fixture(.005)
    env._contact_mode = ContactMode.POLICY_EVALUATION
    model.geom_rbound[1] = np.nan
    monkeypatch.setattr(mujoco, 'get_mjcb_control', lambda:lambda *args:None)
    with pytest.raises(PolicyPhysicsError, match='nonfinite contact geometry'):
        env._apply_osc_action(np.zeros(7), record_samples=False)


def test_partial_deep_contact_failure_does_not_certify_its_geometry(monkeypatch):
    env, _, _, _ = robot_fixture(.025)
    env._contact_mode = ContactMode.POLICY_EVALUATION
    monkeypatch.setattr(mujoco, 'get_mjcb_control', lambda:lambda *args:None)
    with pytest.raises(runner.PhysicalActionIncompletableError) as caught:
        env._apply_osc_action(np.zeros(7), record_samples=False)
    assert caught.value.geometry_complete is False
    assert env._policy_penetration_complete is False


def test_wand_primitive_admission_refuses_policy_mode_before_moving():
    from vifbench.families.wandwork.oracle import WandworkOracle
    plant = NativePandaPlant()
    plant.configure_contact_mode(ContactMode.POLICY_EVALUATION)
    with pytest.raises(ValueError, match='STRICT'):
        WandworkOracle().demonstrate_primitive(plant, 'N')


def test_organize_refuses_unguarded_legacy_policy_configuration():
    from vifbench.families.organize.env import OrganizeEnv
    env=OrganizeEnv(motion_solver=False)
    env.configure_contact_mode(ContactMode.STRICT)
    with pytest.raises(ValueError,match='shared Panda'):
        env.configure_contact_mode(ContactMode.POLICY_EVALUATION)


@pytest.mark.parametrize('budgeted', [False, True])
def test_finalization_fault_keeps_scored_failure_with_unreadable_snapshots(monkeypatch,budgeted):
    case=generate_test_case(18,'a3.b1.c1.d2')
    class DeferredEnv(NativePandaPlant):
        def reset(self,scene):self.broken=False;return {}
        def step(self,action):return {},False,{}
        def finalize_osc_events(self):
            self.broken=True
            raise PolicyPhysicsError('nonfinite state during finalization')
        @property
        def trajectory(self):
            if self.broken:raise ValueError('cannot serialize nonfinite sensor')
            return Trajectory()
        def state(self):raise AssertionError('must not read invalid sensors')
        def close(self):pass
    class BudgetPolicy(OneStepPolicy):
        def act(self,obs):return {'osc':[0.]*7,'done':False}
    monkeypatch.setattr(runner,'_env',lambda *a:DeferredEnv())
    monkeypatch.setattr(runner,'_oracle_budget',lambda *a,**k:(1,'test'))
    report=runner.run_test_case(case,[Instruction(text='test')]*3,BudgetPolicy() if budgeted else OneStepPolicy())
    assert report['scoring_status']=='scored'
    assert report['success_rate']==0.
    assert report['failure_counts']=={'physics_invalid':3}
    assert all('diagnostic_snapshot_error' in info for info in report['run_info'])


@pytest.mark.parametrize('kind,published',[('copy_placement',2085),('desk_zones',2735)])
def test_policy_runner_retains_the_published_organize_horizon_after_guard_transfer(kind,published):
    from vifbench.families.organize import generate_test_case as make_case
    case=make_case(10600,mission_type=kind,split='validation')
    budget,_=runner._oracle_budget(case,0,'robot',control_rate=True)
    assert budget==published

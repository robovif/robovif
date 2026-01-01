"""The explicit API retains both published native schedules and rejects leaks."""
import os

import pytest

from vifbench.eval import splits
from vifbench.families.wandwork.generator import generate_test_case, STEP_BUDGETS


@pytest.mark.parametrize('kind', ('circling', 'route'))
@pytest.mark.parametrize('mode,seed', (
    ('train',10000), ('validation',10600), ('heldout_scene',20000),
    ('unseen_combination',30000), ('heldout_mission',40000)))
def test_explicit_preserves_native_cases_and_type(monkeypatch,kind,mode,seed):
    monkeypatch.setenv('VIF_WANDWORK_SPLIT','invalid_inherited_value')
    monkeypatch.setenv('VIF_WANDWORK_MISSION_TYPE','route' if kind == 'circling' else 'circling')
    native_mode = splits.native_mode('wandwork',None,mode)
    native = generate_test_case(seed,'a1.b1.c1.d5',split=native_mode,mission_type=kind)
    case = splits.generate_test_case('wandwork',seed,'a1.b1.c1.d5',split=mode,mission_type=kind)
    assert case.uid == native.uid
    assert case.test_scene.to_dict() == native.test_scene.to_dict()
    assert [t.to_dict() for t in case.tasks] == [t.to_dict() for t in native.tasks]
    assert all(t.mission['step_budget'] == STEP_BUDGETS[kind] for t in case.tasks)
    assert case.split_selection['mission_type'] == kind
    assert case.split_selection['split'] == mode
    assert case.split_selection['membership_basis'] == 'published_seed_allocation'
    assert not case.split_selection['reference_sidecars_verified_at_audit']
    assert os.environ['VIF_WANDWORK_SPLIT'] == 'invalid_inherited_value'


@pytest.mark.parametrize('kind', ('circling', 'route'))
@pytest.mark.parametrize('mode,seed,wrong_mode,wrong_seed', (
    ('train',10000,'heldout_mission',40000),
    ('heldout_mission',40000,'train',10000),
    ('unseen_combination',30000,'train',10000)))
def test_rejects_wrong_missions_and_restores_environment(monkeypatch,kind,mode,seed,wrong_mode,wrong_seed):
    wrong = generate_test_case(wrong_seed,'a1.b1.c1.d5',split=wrong_mode,mission_type=kind)
    monkeypatch.setenv('VIF_WANDWORK_SPLIT','heldout_scene')
    with pytest.raises(ValueError,match='mission absent from published'):
        splits.generate_test_case('wandwork',seed,'a1.b1.c1.d5',split=mode,mission_type=kind,
                                 generator=lambda *args,**kwargs:wrong)
    assert os.environ['VIF_WANDWORK_SPLIT'] == 'heldout_scene'


@pytest.mark.parametrize('kind', ('circling', 'route'))
def test_provenance_uses_environment_type(monkeypatch,kind):
    monkeypatch.setenv('VIF_WANDWORK_MISSION_TYPE',kind)
    value = splits.selection_provenance('wandwork','validation')
    assert value['mission_type'] == kind
    assert (value['reference_allocation']['distinct_missions'] == 1800 if kind=='circling' else 0 < value['reference_allocation']['distinct_missions'] < 1800)
    assert value['checkpoint_selection_allowed']


@pytest.mark.parametrize('kind', ('circling', 'route'))
def test_parallel_worker_sets_native_oracle_rollout_seed(monkeypatch,kind):
    from vifbench.core.instruction import Instruction
    from vifbench.eval.reference import OracleAdapter
    from vifbench.eval import runner
    case = generate_test_case(10000,'a1.b1.c1.d5',split='train',mission_type=kind)
    policy = OracleAdapter()
    def observe_seed(case,index,instruction,adapter,backend):
        assert adapter._rollout_seed == 19
        raise RuntimeError('seed observed before native execution')
    monkeypatch.setattr(runner,'_execute_block_oracle_rollout',observe_seed)
    job = runner._RolloutJob(test_case=case,task_idx=0,instruction=Instruction(text='cast',c='c1_text'),
        policy=policy,execution_backend='robot',root_seed=41,rollout_seed=19,run_signature='merge-seed-test')
    with pytest.raises(RuntimeError,match='seed observed before native execution'):
        runner._run_rollout_job(job)

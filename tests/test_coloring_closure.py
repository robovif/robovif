"""Closure admission must reject a truncated public replay and own its split."""
import sys,types
import pytest


@pytest.mark.parametrize('actions,status,stop_reason,policy_stop,decisions,failure,accepted',[
    (12,'ok','fixed_horizon','policy_done',4,None,True),
    (11,'ok','fixed_horizon','policy_done',4,None,False),
    (12,'sim_unstable','fixed_horizon','policy_done',4,None,False),
    (12,'ok','policy_done','policy_done',4,None,False),
    (12,'ok','fixed_horizon','env_done',4,None,False),
    (12,'ok','fixed_horizon','policy_done',3,None,False),
    (12,'ok','fixed_horizon','policy_done',4,'execution',False),
    (12,'ok','fixed_horizon','policy_done',4,'scoring',False)])
def test_coloring_closure_requires_completed_replay(tmp_path,monkeypatch,actions,status,stop_reason,policy_stop,decisions,failure,accepted):
    from vifbench.render_contract import closure
    from vifbench.families.coloring import generator
    from vifbench.eval import runner
    splits=[]
    def generate(seed,cell,*,split):
        splits.append(split)
        assert seed==11000
        return types.SimpleNamespace()
    monkeypatch.setenv('VIF_COLORING_SPLIT','train')
    monkeypatch.setattr(generator,'generate_test_case',generate)
    monkeypatch.setitem(sys.modules,'furniture_replay_sanity',types.SimpleNamespace(test_case_generator=lambda _:('coloring',None)))
    monkeypatch.setattr(runner,'_materialize_one_instruction',lambda *a,**k:None)
    def execute(*args,**kwargs):
        if failure=='execution':raise ValueError('injected execution error')
        return types.SimpleNamespace(actions=[{}]*actions),{},dict(
            status=status,stop_reason=stop_reason,step_budget=12,
            policy_stop_reason=policy_stop,policy_decisions=decisions)
    monkeypatch.setattr(runner,'_execute_rollout_timed',execute)
    def public_run(*args,**kwargs):
        trajectory,state,_=runner._execute_rollout_timed(*args,**kwargs)
        if failure=='scoring':raise ValueError('injected scoring error')
        return trajectory,state,runner.Evaluation(success=False,score=0.)
    monkeypatch.setattr(runner,'run_rollout',public_run)
    if failure:
        with pytest.raises(ValueError,match='injected '+failure+' error'):
            closure('coloring',root=tmp_path)
    elif accepted:
        assert closure('coloring',root=tmp_path)==[]
    else:
        with pytest.raises(RuntimeError,match='did not complete its fixed horizon'):
            closure('coloring',root=tmp_path)
    assert splits==['heldout_scene','heldout_scene']
    assert runner._execute_rollout_timed is execute

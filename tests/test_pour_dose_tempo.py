"""A terminal timing search must restore configuration and retain strict plans."""
from types import SimpleNamespace
import pytest
from vifbench.families.pour_manner.oracle import PourMannerOracle
from vifbench.motion import MotionPlanningError


@pytest.mark.parametrize('condition',['accepted','quantity','underfill','reserve','side','planner','infrastructure','mutation'])
def test_terminal_timing_restores_both_options(monkeypatch,condition):
    from vifbench.families.pour_manner import prediction
    env=SimpleNamespace(inventory=['yellow'],marker='same')
    monkeypatch.setattr(prediction,'_digest',lambda target:target.marker)
    oracle=PourMannerOracle();monkeypatch.setattr(oracle,'search_note',lambda *args,**kw:None)
    predictor=SimpleNamespace(screen_proposals=True,retained_supply=11);oracle.predictor=predictor
    seen=[];plans=[];cut=SimpleNamespace(samples=['cut'])
    def plan(apex):
        result=SimpleNamespace(samples=[oracle.flow.time_stretch],apex=apex);plans.append(result);return result
    def forecast(*args):
        seen.append((oracle.flow.time_stretch,predictor.screen_proposals))
        assert predictor.screen_proposals is False
        if condition=='planner':raise MotionPlanningError('bounded private collision')
        if condition=='infrastructure':raise RuntimeError('dependency failed')
        if condition=='mutation':env.marker='changed'
        if condition=='reserve':predictor.retained_supply=10
        return (14 if condition=='quantity' else 10 if condition=='underfill' else 11),cut,condition!='side',(['pour side offset'] if condition=='side' else [])
    predictor.dose_cycle=forecast
    trials=[dict(apex_degrees=57.3,arrival_goal=4,count=12,reasons=[])]
    if condition in ('infrastructure','mutation'):
        with pytest.raises(RuntimeError,match='dependency failed|changed live state'):
            oracle._recover_dose_tempo(env,{},0,1,22,1,trials,plan,lambda target:[])
    else:
        result=oracle._recover_dose_tempo(env,{},0,1,22,1,trials,plan,lambda target:[])
        if condition=='accepted':
            assert result==(plans[0],cut,11,3) and plans[0].samples==[1.]
        else:assert result is None
    assert oracle.flow.time_stretch==1.1 and predictor.screen_proposals is True
    assert seen and all(stretch>=1. and screen is False for stretch,screen in seen)
    if condition!='mutation':assert env.marker=='same'

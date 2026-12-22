"""Terminal dose proposals must retain quantity, reserve and process checks."""
from types import SimpleNamespace
import pytest
from vifbench.families.pour_manner.oracle import PourMannerOracle
from vifbench.motion import MotionPlanningError


@pytest.mark.parametrize('failure',['overfill','underfill','side','reserve','supply','planner','live_mutation'])
def test_terminal_grid_rejects_unsafe_futures(monkeypatch,failure):
    from vifbench.families.pour_manner import prediction
    env=SimpleNamespace(inventory=['white'],marker='unchanged')
    monkeypatch.setattr(prediction,'_digest',lambda target:target.marker)
    oracle=PourMannerOracle();attempts=[]
    monkeypatch.setattr(oracle,'search_note',lambda *args,**kw:None)
    predictor=SimpleNamespace(retained_supply=12,screen_proposals=True)
    def forecast(*args):
        goal=args[8];attempts.append(goal)
        if len(attempts)>1:return 12,'safe_cutoff',True,[]
        if failure=='planner':raise MotionPlanningError('private candidate collision')
        if failure=='live_mutation':env.marker='mutated'
        if failure=='supply':predictor.retained_supply=10
        return (14 if failure=='overfill' else 10 if failure=='underfill' else 12), 'unsafe_cutoff', failure!='side', (['pour side offset'] if failure=='side' else [])
    predictor.dose_cycle=forecast;oracle.predictor=predictor
    trials=[dict(apex_degrees=57.2,arrival_goal=4,count=16,reasons=[])]
    # A 12-grain pour leaves 16 grains with available=28, above the permitted
    # remaining-cup reserve of 15. No such proposal may be selected.
    available=28 if failure=='reserve' else 24
    if failure=='live_mutation':
        with pytest.raises(RuntimeError,match='changed live state'):
            oracle._recover_dose_grid(env,{},0,1,available,1,trials,lambda a:a,lambda e:[])
        return
    result=oracle._recover_dose_grid(env,{},0,1,available,1,trials,lambda a:a,lambda e:[])
    if failure in ('reserve','supply'):assert result is None
    else:assert result==(57.2,'safe_cutoff',12,1) and attempts[:2]==[2,1]
    assert env.marker=='unchanged'


def test_terminal_grid_keeps_infrastructure_errors_visible(monkeypatch):
    from vifbench.families.pour_manner import prediction
    monkeypatch.setattr(prediction,'_digest',lambda env:'same')
    oracle=PourMannerOracle();monkeypatch.setattr(oracle,'search_note',lambda *args,**kw:None)
    def fail(*args):raise RuntimeError('dependency broke')
    oracle.predictor=SimpleNamespace(dose_cycle=fail)
    with pytest.raises(RuntimeError,match='dependency broke'):
        oracle._recover_dose_grid(SimpleNamespace(inventory=['white']),{},0,1,24,1,
            [dict(apex_degrees=57.,arrival_goal=4)],lambda a:a,lambda e:[])


@pytest.mark.parametrize('timing_succeeds',[True,False])
def test_old_timing_success_bypasses_grid(monkeypatch,timing_succeeds):
    from vifbench.families.pour_manner import prediction
    monkeypatch.setattr(prediction,'_digest',lambda env:'same')
    oracle=PourMannerOracle();monkeypatch.setattr(oracle,'search_note',lambda *args,**kw:None)
    calls=[];marker=object()
    monkeypatch.setattr(oracle,'_recover_dose_grid',lambda *args:calls.append('grid') or marker)
    oracle.predictor=SimpleNamespace(retained_supply=12,dose_cycle=lambda *args:(12,'cut',True,[]))
    trials=[dict(apex_degrees=57.,arrival_goal=4,count=10 if timing_succeeds else 16,reasons=[])]
    result=oracle._recover_dose_timing(SimpleNamespace(inventory=['white']),{},0,1,24,1,
        trials,lambda angle:angle,lambda env:[])
    if timing_succeeds:assert result==(57.,'cut',12,5) and not calls
    else:assert result is marker and calls==['grid']


def test_grid_can_select_lower_angle_after_earlier_cuts_fail(monkeypatch):
    from vifbench.families.pour_manner import prediction
    monkeypatch.setattr(prediction,'_digest',lambda env:'same')
    oracle=PourMannerOracle();monkeypatch.setattr(oracle,'search_note',lambda *args,**kw:None)
    seen=[]
    def forecast(*args):
        angle=args[1];goal=args[8];seen.append((angle,goal))
        return (12 if angle<57. else 15),'cut',True,[]
    oracle.predictor=SimpleNamespace(retained_supply=12,dose_cycle=forecast)
    trials=[dict(apex_degrees=57.2,arrival_goal=4,count=16,reasons=[])]
    result=oracle._recover_dose_grid(SimpleNamespace(inventory=['white']),{},0,1,24,1,
        trials,lambda angle:angle,lambda env:[])
    assert result==(56.7,'cut',12,4)
    assert seen==[(57.2,2),(57.2,1),(57.2,3),(56.7,4)]

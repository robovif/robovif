"""Recovery eligibility and iterator retention. Compute a simulator machine only."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.families.pour_manner.geometry import HOME
from vifbench.families.pour_manner import oracle as module
from vifbench.motion import KeyPose,MotionPlanningError


@pytest.mark.parametrize('condition',['eligible','normal','other_solver','pickup','released','away','retiming','timing_after_collision'])
def test_departure_recovery_keeps_goals_and_preserves_ineligible_failures(monkeypatch,condition):
    monkeypatch.setattr(module,'PourIK',lambda *args,**kwargs:None)
    expected=object();key=KeyPose([0.,0.,1.]);seen=[]
    error=MotionPlanningError('collision after 10 clearance replans',diagnostics={'collision_failures':1})
    class Solver:
        collision_margin=.01
        def plan(self,env,keys):
            assert tuple(keys)==(key,)
            if condition=='normal':return expected
            raise error
        def plan_with_initial_escape(self,env,keys,**kwargs):
            seen.append(tuple(keys));return expected
    solver=Solver();oracle=module.PourMannerOracle();oracle.carry=solver
    env=SimpleNamespace(phase='carry',_released_beads=set(),pot_id=0,
        data=SimpleNamespace(xpos=np.array([HOME.copy()])),_native_object_geoms={'pot':(1,2)})
    if condition=='other_solver':oracle.carry=object()
    if condition=='pickup':env.phase='pickup'
    if condition=='released':env._released_beads.add(0)
    if condition=='away':env.data.xpos[0,0]+=.00601
    if condition=='retiming':error.diagnostics={'angular_reference_bounds':{}}
    if condition=='timing_after_collision':
        error=MotionPlanningError('public target joint limits did not converge under bounded retiming',diagnostics={'collision_failures':1})
    if condition in ('eligible','normal'):
        assert oracle.plan(env,iter([key]),solver) is expected
        assert seen==([(key,)] if condition=='eligible' else [])
    else:
        with pytest.raises(MotionPlanningError) as caught:oracle.plan(env,iter([key]),solver)
        assert caught.value is error and not seen

"""Replay admission ends with recorded actions; judgement keeps its full budget."""
import numpy as np
import pytest
from vifbench.core.instruction import Instruction
from vifbench.core.oracle import PhysicalActionIncompletableError
from vifbench.core.failure_provenance import failure_provenance
from vifbench.envs.tabletop import Trajectory
from vifbench.families.train_cargo import generate_test_case
from vifbench.eval import runner


class Plant:
    public_observation_only=True
    def __init__(self,error=None):
        self.step_count=0;self.grip=-1.;self._native_fault=None
        self.trajectory=Trajectory();self.error=error
    def reset(self,scene):return self.policy_observation()
    def policy_observation(self):return dict(image=np.zeros((2,2,3),dtype=np.uint8),state=np.zeros(9))
    def step(self,action):
        if self.error is not None:
            self._native_fault='contact refusal';raise self.error
        self.step_count+=1;self.trajectory.actions.append(action)
        return self.policy_observation(),False,{}
    def state(self):return dict(completed_actions=self.step_count)
    def replay_admission_state(self):return dict(native_time=self.step_count*.05,completed_actions=self.step_count)
    def close(self):pass


class Stream:
    control_rate_budget=True
    def __init__(self,n):self.remaining=n
    def reset(self,policy_input):pass
    def act(self,obs):
        if self.remaining==0:return dict(done=True)
        self.remaining-=1
        return dict(osc=[0.,0.,0.,0.,0.,0.,-1.])


def test_terminal_replay_admission_precedes_fixed_judgement_padding(monkeypatch):
    case=generate_test_case(20000,'a1.b1.c1.d7');env=Plant()
    monkeypatch.setattr(runner,'_env',lambda *args:env)
    monkeypatch.setattr(runner,'_oracle_budget',lambda *args,**kwargs:(4,'synthetic fixed budget'))
    trajectory,state,info=runner._execute_rollout(case,0,Instruction(text='load',c=case.tasks[0].cell.c),Stream(1),'robot')
    assert info['status']==runner.STATUS_OK and state['completed_actions']==4
    assert len(trajectory.actions)==4 and trajectory.replay_admission_actions==1
    assert trajectory.replay_admission_state==dict(native_time=.05,completed_actions=1)


def test_physical_fault_during_padding_keeps_structured_details(monkeypatch):
    case=generate_test_case(20000,'a1.b1.c1.d7')
    error=PhysicalActionIncompletableError('synthetic missing contact-depth coverage')
    error.geometry_complete=False;error.native_observed_steps=0;error.diagnostics={'phase':'padding'}
    env=Plant(error)
    monkeypatch.setattr(runner,'_env',lambda *args:env)
    monkeypatch.setattr(runner,'_oracle_budget',lambda *args,**kwargs:(4,'synthetic fixed budget'))
    _,_,info=runner._execute_rollout(case,0,Instruction(text='load',c=case.tasks[0].cell.c),Stream(0),'robot')
    assert info['status']==runner.STATUS_ACTION_INVALID
    expected=failure_provenance(error)
    # Padding uses the same public control proxy as policy-issued actions.
    expected['exception_chain'].insert(0, runner._InvalidAction.__name__)
    assert info['failure_provenance']==expected

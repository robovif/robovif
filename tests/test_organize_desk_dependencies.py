"""An already-correct object can still need relocation to free pending work."""
import copy
from types import SimpleNamespace
import numpy as np


def test_parking_reopens_a_completed_dependency_before_returning_its_blocker(monkeypatch):
    from vifbench.families.organize import oracle as module
    from vifbench.families.organize import evaluator
    oracle=module.OrganizeOracle()
    targets={'mug':np.array([0.,-.1,.0035]),'paintbrush':np.array([.12,0.,.0035]),
             'sharpener':np.array([0.,0.,.0035])}
    objects={name:dict(id=name,pos=list(pos),rotation=np.eye(3).tolist()) for name,pos in
             [('mug',[-.14,-.1,.0035]),('paintbrush',[0.,0.,.0035]),('sharpener',[-.18,0.,.0035])]}
    calls=[];events=[]
    env=SimpleNamespace(scene=SimpleNamespace(table=dict(size=[.3,.3,.8],fixture_origin=[0.,0.])),
        mission=dict(assignment={'mug':'rear','paintbrush':'left','sharpener':'left'}),
        state=lambda:dict(objects=copy.deepcopy(list(objects.values()))),
        event=lambda phase,name,**extra:events.append((phase,name,extra)))
    def bounds(ob,kind):
        p=np.asarray(ob['pos']);return p+[-.01,-.01,0.],p+[.01,.01,.02]
    def hand(env,name,source,kind,position,rotation):
        # The paintbrush's source hand approach reaches toward the mug goal.
        p=np.asarray(position)+([0.,-.1,0.] if name=='paintbrush' else [0.,0.,0.])
        return [(p+[-.006,-.006,.01],p+[.006,.006,.05])]
    def place(env,name,target,kind,*,validate_destination=True):
        calls.append((name,validate_destination))
        assert len(calls)<9,'the blocker was returned repeatedly before freeing the dependent'
        objects[name]['pos']=list(target)
    def at_goal(state,scene,mission):
        ob=state['objects'][0];name=ob['id']
        # A zone allows multiple positions: the brush starts correct but
        # obstructs the sharpener. Its canonical position clears that approach.
        return name=='paintbrush' or np.linalg.norm(np.asarray(ob['pos'])[:2]-targets[name][:2])<1e-8
    monkeypatch.setattr(module,'object_bounds',bounds)
    monkeypatch.setattr(module,'local_bounds',lambda name,kind:(np.array([-.01,-.01,0.]),np.array([.01,.01,.02])))
    monkeypatch.setattr(module,'_placement_body_position',lambda name,kind,target,rotation:np.asarray(target))
    monkeypatch.setattr(module,'visible_bounds',lambda *args:True)
    monkeypatch.setattr(evaluator,'geometry_success',at_goal)
    monkeypatch.setattr(oracle,'landing_hand_bounds',hand)
    monkeypatch.setattr(oracle,'placement_obstacles',lambda env,name,kind:[
        dict(id=other,bounds=bounds(ob,kind)) for other,ob in objects.items() if other!=name])
    monkeypatch.setattr(oracle,'pick_place',place)
    oracle.arrange_desk(env,targets)
    assert all(np.allclose(objects[name]['pos'],target) for name,target in targets.items())
    park=calls.index(('mug',False))
    assert calls[park+1]==('paintbrush',True)
    assert len(calls)==5

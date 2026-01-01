"""Relocation is compatible; changes to physical or compiler inputs are not."""
from copy import deepcopy
import pytest
from vifbench.families.block_build.construction_budget import runtime_compatible


def runtime():
    return dict(python=[3,10],versions={'mujoco':'3.3.2'},robot_assets={'model.xml':'asset'},
        box_distance_fix=dict(library_sha256='a'*64,identity=dict(
            schema='block_build.scoped_box_collider.v1',engine_path='/old/mujoco/lib.so',link_directory='/old/mujoco',
            engine_sha256='e'*64,headers_sha256={'api.h':'header'},native_source_sha256={'box.c':'source'},
            compiler={'sha256':'compiler'},link_libraries={'libm':{'sha256':'libm'}},flags=['-O3'])))


def relocated():
    result=runtime();box=result['box_distance_fix']
    box['identity'].update(engine_path='/new/mujoco/lib.so',link_directory='/new/mujoco')
    box['library_sha256']='b'*64
    return result


def test_relocation_compares_all_build_inputs_without_mutating_receipts():
    before=runtime();after=relocated();saved=deepcopy((before,after))
    assert runtime_compatible(before,after)
    assert (before,after)==saved


@pytest.mark.parametrize('path,value',[
    (('versions','mujoco'),'3.4.0'),(('python',),[3,11]),(('robot_assets','model.xml'),'changed'),
    (('box_distance_fix','identity','engine_sha256'),'changed'),
    (('box_distance_fix','identity','headers_sha256','api.h'),'changed'),
    (('box_distance_fix','identity','native_source_sha256','box.c'),'changed'),
    (('box_distance_fix','identity','compiler','sha256'),'changed'),
    (('box_distance_fix','identity','link_libraries','libm','sha256'),'changed'),
    (('box_distance_fix','identity','flags'),['-ffast-math']),
    (('box_distance_fix','library_sha256'),None),
])
def test_relocation_does_not_hide_changed_physics_or_build_inputs(path,value):
    current=relocated();target=current
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value
    assert not runtime_compatible(runtime(),current)


def test_binary_change_at_the_same_installation_is_rejected():
    current=runtime();current['box_distance_fix']['library_sha256']='b'*64
    assert not runtime_compatible(runtime(),current)


def test_lookup_uses_the_relocation_rule_and_still_refuses_changed_physics(tmp_path, monkeypatch):
    import json
    from vifbench.families.block_build import construction_budget as budget
    sources={'oracle.py':'same'}
    receipt=dict(schema='block_build.construction_step_budget.v1',status='measured',
        mission_types=dict(bridge=dict(step_budget=3000,sample_count=240,oracle_length_p95=1000)),
        measurement_source_sha256=sources,measurement_runtime=runtime())
    (tmp_path/'construction_step_budget.json').write_text(json.dumps(receipt))
    monkeypatch.setattr(budget,'__file__',str(tmp_path/'construction_budget.py'))
    monkeypatch.setattr(budget,'source_hashes',lambda:sources)
    monkeypatch.setattr(budget,'runtime',relocated)
    assert budget.step_budget('bridge')==3000
    changed=relocated();changed['box_distance_fix']['identity']['engine_sha256']='changed'
    monkeypatch.setattr(budget,'runtime',lambda:changed)
    with pytest.raises(RuntimeError,match='runtime/model changed'):
        budget.step_budget('bridge')

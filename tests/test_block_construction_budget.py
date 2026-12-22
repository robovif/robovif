"""Construction deadlines use the prespecified cohort, not per-task lengths."""
import copy
import json
import pytest
from scripts import measure_block_construction_budget as publisher
from vifbench.families.block_build import construction_budget as budget


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setattr(publisher, 'measurement_source_hashes', lambda: {'execution.py': 'source'})
    monkeypatch.setattr(publisher, 'measurement_runtime', lambda: dict(python=[3, 10],
        versions={'mujoco': '3.3.2', 'mink': 'fixture'}, robot_assets={'model.xml': 'asset'}))
    cases = []
    for mt in publisher.MISSION_TYPES:
        for name, field in publisher.split.SCHEDULES.items():
            for case in publisher.split.allocation(mt)[field][:20]:
                cases.append(dict(mission_type=mt, split=name, seed=case['seed'],
                    finalized=True, calibration=True, rollouts=[dict(sibling=i,
                        completed=True, physics_qualified=True, transit_speed_qualified=True,
                        steps=100 if mt == 'bridge' else 200) for i in range(3)]))
    return dict(source_hashes={'execution.py': 'source'}, command='fixture calibration',
        runtime=dict(python='3.10.12 (fixture)', mujoco='3.3.2', mink='fixture',
                     robot_assets={'/fixture/models/assets/model.xml': 'asset'}), test_cases=cases)


def test_two_mission_types_have_independent_deadlines(report, tmp_path):
    path = tmp_path / 'input.json'; path.write_text(json.dumps(report))
    result = publisher.receipt(report, path)
    assert result['mission_types']['bridge']['step_budget'] == 300
    assert result['mission_types']['castle']['step_budget'] == 600
    assert result['mission_types']['bridge']['attempted'] == 240
    assert result['mission_types']['castle']['attempted'] == 300


def test_collider_binary_change_cannot_relabel_old_measurements(report, tmp_path):
    report['runtime']['box_distance_fix'] = {'library_sha256': 'different-native-code'}
    path = tmp_path / 'input.json'; path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='construction collider changed'):
        publisher.receipt(report, path)


def test_failed_attempt_stays_in_denominator(report, tmp_path):
    report['test_cases'][0]['rollouts'][0]['completed'] = False
    path = tmp_path / 'input.json'; path.write_text(json.dumps(report))
    row = publisher.receipt(report, path)['mission_types']['bridge']
    assert row['attempted'] == 240 and row['sample_count'] == 239


@pytest.mark.parametrize('mutation', ['missing_seed', 'duplicate_sibling', 'not_calibration'])
def test_rejects_replaced_or_incomplete_prefix(report, tmp_path, mutation):
    if mutation == 'missing_seed':
        report['test_cases'].pop(0)
    elif mutation == 'duplicate_sibling':
        report['test_cases'][0]['rollouts'][1]['sibling'] = 0
    else:
        report['test_cases'][0]['calibration'] = False
    path = tmp_path / 'input.json'; path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        publisher.receipt(report, path)


def test_loader_selects_type_and_rejects_stale_receipt(report, tmp_path, monkeypatch):
    path = tmp_path / 'input.json'; path.write_text(json.dumps(report))
    receipt = publisher.receipt(report, path)
    monkeypatch.setattr(budget, '__file__', str(tmp_path / 'construction_budget.py'))
    monkeypatch.setattr(budget, 'source_hashes', publisher.measurement_source_hashes)
    monkeypatch.setattr(budget, 'runtime', publisher.measurement_runtime)
    out = tmp_path / 'construction_step_budget.json'; out.write_text(json.dumps(receipt))
    assert budget.step_budget('bridge') == 300 and budget.step_budget('castle') == 600
    monkeypatch.setattr(budget, 'source_hashes', lambda: {'execution.py': 'changed'})
    with pytest.raises(RuntimeError, match='source changed'):
        budget.step_budget('bridge')
    monkeypatch.setattr(budget, 'source_hashes', publisher.measurement_source_hashes)
    receipt['mission_types']['castle']['step_budget'] = 601
    out.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='formula'):
        budget.step_budget('castle')


@pytest.mark.parametrize('duplicate',[False,True])
def test_cohort_merge_accepts_disjoint_cells_and_rejects_duplicate_cases(tmp_path,duplicate):
    from scripts.merge_block_construction_reports import merge
    runtime=dict(python='3.10.12 fixture',robot_assets={'/fixture/models/assets/model.xml':'asset'},
        **{name:'fixture' for name in ('mujoco','numpy','scipy','robosuite','mink','toppra','qpsolvers','quadprog')})
    sources={'source.py':'source'}
    def case(mt,name,seed):
        return dict(mission_type=mt,split=name,seed=seed,runtime=runtime,source_hashes=sources)
    first=dict(runtime=runtime,source_hashes=sources,command='first',
        test_cases=[case('bridge','train',10000),case('castle','heldout_mission',30000)])
    second=dict(runtime=runtime,source_hashes=sources,command='second',
        test_cases=[case('castle','heldout_mission',30000) if duplicate else case('castle','train',10000)])
    paths=[tmp_path/'first.json',tmp_path/'second.json']
    for path,value in zip(paths,[first,second]):path.write_text(json.dumps(value))
    if duplicate:
        with pytest.raises(ValueError,match='duplicate case'):merge(paths)
    else:
        result=merge(paths)
        assert len(result['test_cases'])==3 and len(result['execution_cohorts'])==2


def test_qualification_cell_assignment_and_resume_are_bound(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import sys
    from scripts import qualify_block_build as qualifier
    captured=[]
    class EmptyPool:
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def imap_unordered(self,worker,jobs):
            captured.extend(jobs)
            return iter(())
    monkeypatch.setattr(qualifier.mp,'get_context',lambda name:SimpleNamespace(Pool=lambda n:EmptyPool()))
    monkeypatch.setattr(qualifier,'summarize',lambda *args:None)
    argv=['qualify','--out',str(tmp_path/'cohort'),'--count','1','--processes','1',
          '--mission-types','bridge','castle','--splits','train','heldout_mission',
          '--calibration','--no-sheets','--exclude-cell','castle/train']
    monkeypatch.setattr(sys,'argv',argv)
    qualifier.main()
    assert {job[:3] for job in captured}=={('bridge','train',10000),('bridge','heldout_mission',30000),('castle','heldout_mission',30000)}
    run=json.loads((tmp_path/'cohort/RUN.json').read_text())
    assert run['exclude_cells']==['castle/train'] and len(run['expected_cases'])==3
    changed=argv[:-1]+['castle/heldout_mission','--resume']
    monkeypatch.setattr(sys,'argv',changed)
    with pytest.raises(RuntimeError,match='execution identity changed'):qualifier.main()


@pytest.mark.parametrize('corruption',['source','runtime'])
def test_fragment_merge_rejects_source_or_physics_runtime_corruption(tmp_path,corruption):
    from scripts.merge_block_construction_reports import merge
    runtime=dict(python='3.10.12 fixture',robot_assets={'/fixture/models/assets/model.xml':'asset'},
        **{name:'fixture' for name in ('mujoco','numpy','scipy','robosuite','mink','toppra','qpsolvers','quadprog')})
    first=dict(runtime=runtime,source_hashes={'source.py':'source'},command='first',test_cases=[])
    second=copy.deepcopy(first)
    if corruption=='source':second['source_hashes']['source.py']='changed'
    else:second['runtime']['mujoco']='changed'
    paths=[tmp_path/'first.json',tmp_path/'second.json']
    for path,value in zip(paths,[first,second]):path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='sources differ|runtimes/assets differ'):merge(paths)

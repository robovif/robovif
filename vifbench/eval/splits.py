"""One explicit split interface, with unchanged historical recording paths.

Evaluation uses ``generate_test_case(..., split=...)`` or runner ``split=``.
Native family APIs/env variables remain available to reconstruct old recordings;
in particular their legacy ``train`` can mean merely training-eligible. Never
infer a split from a seed alone. This module does not reallocate recorded data.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import importlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

SPLITS = ('train', 'validation', 'heldout_scene', 'unseen_combination', 'heldout_mission')
EVAL_SPLITS = ('validation', 'heldout_scene', 'unseen_combination', 'heldout_mission')
SPARE_SEEDS = 5
PRIMARY_COUNTS = {'validation': 30, 'heldout_scene': 50, 'unseen_combination': 50, 'heldout_mission': 50}
ENV = dict(jump_start='VIF_JUMP_START_SPLIT', touch_in_order='VIF_TOUCH_SPLIT', organize='VIF_ORGANIZE_SPLIT',
           coloring='VIF_COLORING_SPLIT', pour_manner='VIF_POUR_SPLIT',
           wandwork='VIF_WANDWORK_SPLIT', block_build='VIF_BLOCK_BUILD_SPLIT',
           train_cargo='VIF_TRAIN_CARGO_SPLIT', bookcase_shelves='VIF_BOOKCASE_SPLIT',
           box_modules='VIF_BOX_SPLIT', desk_lamp='VIF_LAMP_SPLIT', paper_cut='VIF_PAPER_SPLIT')
# Half-open ranges. Keep published cohorts; renumbering changes recorded data.
# every non-train evaluation split grows by +5 spare seeds at the upper
# end for replacing refused cases (first 30/50 remain the primary reported cohort).
RANGES = {
    'jump_start': ((10000,10900),(10900,10945),(20000,20100),None,(30000,30100)),
    'touch_in_order': ((10000,10600),(10600,10635),(11000,11055),None,(12000,12055)),
    'organize': ((10000,10600),(10600,10635),(20000,20055),(30000,30055),(40000,40055)),
    'coloring': ((0,600),(600,635),(11000,11055),(13000,13055),(12000,12055)),
    'pour_manner': ((0,600),(600,635),(1000,1055),(2000,2055),(3000,3055)),
    'wandwork': ((10000,10600),(10600,10635),(20000,20055),(30000,30055),(40000,40055)),
    'switchboard': ((10000,10600),(10600,10635),(11000,11055),(13000,13055),(12000,12055)),
    'bookcase_shelves': (((10000,10100),(10300,10400)),(10400,10435),(11000,11055),None,(12000,12055)),
    'box_modules': (((13000,13050),(13300,13350)),(13400,13435),(14000,14055),None,(12000,12055)),
    'desk_lamp': ((10000,10150),(10600,10635),(11000,11055),None,(12000,12055)),
    'paper_cut': ((10000,10100),(10600,10635),(14000,14055),None,(12000,12055)),
}


class CaseRefused(ValueError):
    """Generation refuses this environment seed for a stated reason (the seed is recorded as refused, not failed)."""


def normalize_split(value: str) -> str:
    # The plural was published by organize/pour/wandwork. Accept it only as a
    # compatibility alias; all new metadata and CLI output use the singular.
    result = {'unseen_combinations': 'unseen_combination'}.get(value, value)
    if result not in SPLITS:
        raise ValueError(f'split must be one of {SPLITS}, got {value!r}')
    return result


def _resolve(family: str, profile: str | None = None) -> tuple[str, str | None]:
    from .runner import split_family_id
    base, inferred = split_family_id(family)
    if profile is not None and inferred is not None and profile != inferred:
        raise ValueError('profile conflicts with the named family difficulty variant')
    chosen = profile if profile is not None else inferred
    if chosen is not None and base not in ('bookcase_shelves','box_modules','desk_lamp','paper_cut','jump_start','coloring'):
        raise ValueError('profile selects furniture difficulty only (plus the jump_start and coloring easy/hard levels); touch levels use VIF_TOUCH_LEVEL')
    if chosen is None:
        chosen = {'bookcase_shelves':'easy','box_modules':'hard',
                  'desk_lamp':'base','paper_cut':'hard','jump_start':'easy'}.get(base)
    return base, chosen


def _native_mission_type(family, mission_type=None):
    if family=='block_build':
        value=mission_type or os.environ.get('VIF_BLOCK_BUILD_MISSION_TYPE','bridge')
        if value not in ('bridge','castle'):raise ValueError('block_build mission type must be bridge or castle')
        return value
    if family=='train_cargo':
        if mission_type not in (None,'load'):raise ValueError('train_cargo mission type must be load')
        return 'load'
    return mission_type


@lru_cache(maxsize=None)
def _native_ranges(family,mode,mission_type):
    module=importlib.import_module(f'vifbench.families.{family}.split')
    allocation=module.allocation(mission_type) if family=='block_build' else module.allocation()
    entries=allocation[module.SCHEDULES[mode]]
    if not entries:raise ValueError(f'{family}/{mission_type}: no published reserved {mode} allocation')
    seeds=[entry['seed'] for entry in entries];start=module.STARTS[mode]
    if seeds!=list(range(start,start+len(seeds))):raise ValueError('native split allocation is not its declared contiguous schedule')
    extra = SPARE_SEEDS if mode in EVAL_SPLITS else 0
    return ((start,start+len(seeds)+extra),)


def seed_ranges(family: str, split: str, *, mission_type: str | None = None,
                profile: str | None = None) -> tuple[tuple[int, int], ...]:
    base, profile = _resolve(family, profile)
    mode = normalize_split(split)
    if base == 'jump_start':
        from vifbench.families.jump_start.split import ranges
        windows = ranges(profile)
        if mode not in windows:
            raise ValueError('jump_start has no reserved unseen-combination allocation')
        lo, hi = windows[mode]
        if mode in EVAL_SPLITS:
            min_hi = lo + PRIMARY_COUNTS[mode] + SPARE_SEEDS
            hi = max(hi, min_hi)
        return ((lo, hi),)
    if base in ('block_build','train_cargo'):
        return _native_ranges(base,mode,_native_mission_type(base,mission_type))
    if base not in RANGES:
        raise ValueError(f'{base}: no audited split contract')
    value = RANGES[base][SPLITS.index(mode)]
    if value is None:
        raise ValueError(f'{base}: no published reserved {mode} allocation; changing recorded training data requires coordinator decision')
    ranges = value if isinstance(value[0], tuple) else (value,)
    if mode == 'train' and base in ('bookcase_shelves','box_modules','desk_lamp','paper_cut'):
        extension = _reference(base, profile).get('extension_seed_ranges', [])
        ranges += tuple(tuple(span) for span in extension)
    return ranges


def primary_seed_ranges(family: str, split: str, *, mission_type: str | None = None,
                        profile: str | None = None) -> tuple[tuple[int, int], ...]:
    """Primary reported seed window (train unchanged; eval splits are first 30/50 seeds)."""
    mode = normalize_split(split)
    spans = seed_ranges(family, mode, mission_type=mission_type, profile=profile)
    if mode not in EVAL_SPLITS:
        return spans
    lo, hi = spans[0]
    return ((lo, min(hi, lo + PRIMARY_COUNTS[mode])),)


def backup_seeds(family: str, split: str, *, mission_type: str | None = None,
                 profile: str | None = None) -> tuple[int, ...]:
    """Deterministic spare seeds appended after the primary evaluation cohort."""
    mode = normalize_split(split)
    if mode not in EVAL_SPLITS:
        return ()
    lo, hi = seed_ranges(family, mode, mission_type=mission_type, profile=profile)[0]
    primary_hi = min(hi, lo + PRIMARY_COUNTS[mode])
    return tuple(range(primary_hi, hi))


def validate_window(family: str, split: str, seed: int, count: int = 1, *, mission_type: str | None = None,
                    profile: str | None = None) -> None:
    if count < 1:
        raise ValueError('test-case count must be positive')
    spans = seed_ranges(family, split, mission_type=mission_type, profile=profile)
    if not all(any(lo <= value < hi for lo, hi in spans) for value in range(seed, seed + count)):
        raise ValueError(f'{family} {normalize_split(split)} seeds must stay within {spans} (half-open); requested [{seed}, {seed+count})')


def validate_request(family: str, split: str, seed: int, count: int = 1, *, cell: Any = None,
                     profile: str | None = None, mission_type: str | None = None) -> None:
    """Check both the seed window and whether this source can meet the split."""
    validate_window(family,split,seed,count,mission_type=mission_type,profile=profile)
    if cell is not None:
        from vifbench.core.axes import Cell
        parsed=Cell.parse(cell) if isinstance(cell,str) else cell
        if parsed.c=='c4a_additive':
            raise ValueError('c4a uses a separate K4 allocation and held-out design; it is not certified by the common vif-full split contract. Native APIs remain available for historical reproduction; allocation changes require coordinator review')


def _validate_furniture_scene(case, family, profile, seed):
    """Check renderer-consumed allocation, not just a new Scene UID."""
    if family == 'desk_lamp':
        from vifbench.families.desk_lamp.common import evaluation_scheme
        expected = evaluation_scheme(seed)
        if case.test_scene.table['lamp']['scheme'] != expected or any(
                t.mission['schemes']['test'] != expected for t in case.tasks):
            raise ValueError('desk_lamp scene repeats a training instance; reserved evaluation scheme required')
    elif family == 'bookcase_shelves' and profile == 'hard':
        if case.test_scene.table.get('bookcase_hole_decimals') != 8:
            raise ValueError('bookcase_hard scene may repeat training XML; full-precision evaluation holes required')
        from vifbench.families.bookcase_shelves import hard_render as render
        heights = render.hole_z_for_seed(case.test_scene.seed)
        z = [value-render.SHELF_HALF[2] for column in heights.values() for value in column]
        # Every historical training marker is on the four-decimal grid.
        # A numerically identical spelling at higher precision is still refused.
        if all(float(f'{v:.8f}') == float(f'{v:.4f}') for v in z):
            raise ValueError('bookcase_hard evaluation holes repeat the training XML grid')


def native_mode(family: str, profile: str | None, split: str) -> str:
    mode = normalize_split(split)
    if family in ('organize', 'pour_manner', 'wandwork') and mode == 'unseen_combination':
        return 'unseen_combinations'
    if family == 'bookcase_shelves':
        if profile == 'hard' and mode in ('validation', 'heldout_scene'):
            # Scene-only evaluation uses whole source-trained missions. Train
            # is instead restricted to the original recorded seed windows,
            # preserving the original mission triples and scenes.
            return 'heldout_scene'
        if mode in ('validation', 'heldout_scene'):
            return mode
    if family == 'box_modules' and mode in ('validation', 'heldout_scene'):
        return mode
    return mode


def selection_provenance(family: str, split: str, profile: str | None = None, *,
                         mission_type: str | None = None) -> dict[str, Any]:
    base, profile = _resolve(family, profile)
    mode = normalize_split(split)
    if base in ('block_build','train_cargo'):mission_type=_native_mission_type(base,mission_type)
    ranges = seed_ranges(base, mode, mission_type=mission_type, profile=profile)
    if base == 'wandwork':
        mission_type = mission_type or os.environ.get('VIF_WANDWORK_MISSION_TYPE','circling')
    reference = _reference(base,mission_type if base == 'wandwork' else profile)
    source = ('available_successful_recording_sidecars' if base == 'paper_cut' else
              'filtered_or_kept_handoff_sidecars') if reference and base != 'wandwork' else 'published_seed_allocation'
    result = dict(schema='vifbench.split_selection.v1', split=mode, family=base,
                profile=profile, native_mode=native_mode(base,profile,mode),
                seed_ranges=[list(span) for span in ranges],
                membership_basis=source, reference_sidecars_verified_at_audit=bool(reference) and base != 'wandwork',
                checkpoint_training_dataset_verified=False,
                reference_allocation=(dict(path='vifbench/eval/split_reference.json',
                    sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
                    source_inventories=reference['source_inventories'],
                    distinct_missions=len(reference['mission_keys'])) if reference else None),
                scene_relation=('source training seed namespace; native reconstruction; full sidecar scene equality not asserted' if mode == 'train'
                                else 'separate_scene_seed_namespace'),
                checkpoint_selection_allowed=mode == 'validation',
                scene_design_limitation=None)
    if mode in ('validation', 'heldout_scene'):
        if base == 'desk_lamp':
            result['scene_relation'] = 'reserved lamp finishes; unchanged topology and plant'
        elif base == 'bookcase_shelves' and profile == 'hard':
            result['scene_relation'] = 'native hole shifts emitted at eight decimals; disjoint from training XML grid'
    if base in ('block_build','train_cargo','wandwork'):
        result['mission_type'] = mission_type
        result['scene_relation'] = ('published training scene cohort' if mode == 'train'
                                    else 'separate_scene_seed_namespace')
    return result


REFERENCE = Path(__file__).with_name('split_reference.json')


@lru_cache(maxsize=None)
def _reference(family: str, profile: str | None):
    if family == 'wandwork':
        mission_type = profile or os.environ.get('VIF_WANDWORK_MISSION_TYPE','circling')
        data = json.loads(REFERENCE.read_text())
        for allocation in data.get('published_allocations',[]):
            if allocation['family'] == family and allocation['mission_type'] == mission_type:
                for source in allocation['source_inventories']:
                    path = Path(__file__).resolve().parents[2] / source['path']
                    if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
                        raise ValueError('wandwork published allocation reference is stale: '+source['path'])
                return allocation
        raise ValueError(f'no published reference allocation for wandwork/{mission_type}')
    if family not in ('bookcase_shelves','box_modules','desk_lamp','paper_cut'):
        return None
    if profile is None:
        profile = {'bookcase_shelves':'easy','box_modules':'hard','desk_lamp':'base','paper_cut':'hard','jump_start':'easy'}[family]
    data = json.loads(REFERENCE.read_text())
    for allocation in data['allocations']:
        if allocation['family'] == family and allocation['profile'] == profile:
            return allocation
    raise ValueError(f'no retained reference allocation for {family}/{profile}')


@contextmanager
def _environment(values):
    saved = {name: os.environ.get(name) for name in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for name, value in saved.items():
            if value is None: os.environ.pop(name, None)
            else: os.environ[name] = value


def selected_environment(family, split, profile=None, *, mission_type=None):
    """Legacy selectors used internally during provenance and generation."""
    base, profile = _resolve(family,profile)
    values={ENV[base]:native_mode(base,profile,split)} if base in ENV else {}
    if base=='block_build':values['VIF_BLOCK_BUILD_MISSION_TYPE']=_native_mission_type(base,mission_type)
    return _environment(values)


def mission_key(task: Any) -> str:
    """Whole mission, never a bag of independently trained units."""
    m = task.mission
    family = m.get('family','touch_in_order')
    if family == 'bookcase_shelves': value = sorted(m['occupied_slots'])
    elif family == 'box_modules': value = sorted(m['occupied_cells'])
    elif family == 'paper_cut': value = m['placements']
    elif family == 'desk_lamp':
        from vifbench.families.desk_lamp.common import axis_from_azimuth_elevation
        goal = m['goal_head']
        axis = axis_from_azimuth_elevation(goal['azimuth_deg'], goal['elevation_deg'])
        value = [goal['height_mm'], [round(float(v),12) + 0.0 for v in axis]]
    elif family == 'touch_in_order':
        if m.get('level') == 'hard':
            poses = {spec['id']: pose['xy'] for spec, pose in task.test_scene.parts}
            value = [poses[p] for p in m['order']]
        else: value = [m['toys'][p] for p in m['order']]
    elif family == 'organize': value = [m['mission_type'],m['assignment']]
    elif family == 'wandwork': value = [m['mission_type'],m['route']]
    else:
        # These families enforce exact finite schedules inside their native
        # generators; no runtime legacy-membership filter is required.
        raise ValueError(f'{family}: membership belongs to its native allocation')
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _touch_video_violations(case):
    """Hard zone units are defined at actual shown positions, including jitter."""
    from vifbench.families.touch_in_order.split import hard_reserved_in
    problems=[]
    for task in case.tasks:
        for scene,script in zip(task.instruction_spec['instruction_scenes'],task.instruction_spec['scripts']):
            positions={part['spec']['id']:part['pose']['xy'] for part in scene['parts']}
            order=[row['part_id'] for row in script if row.get('touch') is True]
            reserved=hard_reserved_in(order,positions)
            if reserved:problems.append(reserved)
    return problems


def trained_mission_matches(task, reference):
    """paper identity includes its closed 20 mm success tolerance.

    Other discrete/source-goal allocations reuse exact nominal identities.
    Paper cutouts all have the same canonical upright yaw in these sources.
    """
    identity=mission_key(task)
    if identity in reference['mission_keys']:return True
    if task.mission.get('family')!='paper_cut':return False
    import math
    goal=task.mission['placements']
    for encoded in reference['mission_keys']:
        source=json.loads(encoded)
        if set(goal)!=set(source):continue
        if all(math.dist(goal[name],source[name])<=.020+1e-12 for name in goal):return True
    return False


def _touch_validation(seed, cell):
    """Fresh layouts with exact source missions; hard keeps seen toy kinds.

    This new cohort has no recorded predecessor. Native train/HS/HM generation
    remains byte-for-byte unchanged. Source selection uses the native mapping.
    """
    import numpy as np
    from vifbench.core.axes import Cell
    from vifbench.families.touch_in_order import generator as g, split as s
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    generator = g.TouchInOrderGenerator(parsed)
    source = s.heldout_scene_source_seed(seed)
    if s.level_mode() != 'hard':
        generator._require_mainline('validation')
        designs, selection, orders = g._order_family(np.random.default_rng(source), 'train')
        return generator._order_test_case(np.random.default_rng(seed),designs,selection,orders,
                    mode='train',seed=seed,extra_mission={'validation_source_seed':source})
    generator._require_hard()
    kind, positions, selection, orders = g._hard_family(np.random.default_rng(source), 'train')
    rng = np.random.default_rng(seed)
    count = max(int(rng.integers(g.HARD_COUNT[0], g.HARD_COUNT[1]+1)),len(selection)+1)
    others = [f'p{i}' for i in range(g.HARD_COUNT[1]+len(selection)) if f'p{i}' not in selection]
    ids = sorted([*selection,*others[:count-len(selection)]],key=lambda p:int(p[1:]))
    for _ in range(200):
        layout = g._sample_free_positions(rng,ids,spacing=g.HARD_MIN_SPACING,
                                         fixed={p:positions[p] for p in selection},box=g.HARD_BOX)
        if all(g.describe_order(layout,order,'robot') is not None for order in orders): break
    else: raise RuntimeError('no validation layout admitting trained hard orders')
    # This cohort is new, so safe jitter can be sampled without altering an
    # existing recording. Never resample or repair native recorded train cases.
    for _ in range(100):
        case=g._hard_test_case(parsed,rng,kind,layout,selection,orders,mode='train',seed=seed,
                              extra_mission={'validation_source_seed':source})
        if not _touch_video_violations(case):return case
    raise RuntimeError('no validation instruction jitter excluding reserved transitions')


def generate_test_case(family: str, seed: int, cell: Any, *, split: str,
                       profile: str | None = None, generator: Callable | None = None,
                       **options: Any) -> Any:
    """Uniform, explicit evaluation selection; process-local environment restored.

    Do not call concurrently in threads. Runner generation is serial in its
    parent process; rollout workers receive already generated cases. Explicit
    selection wins over inherited family env variables.
    """
    base, profile = _resolve(family,profile)
    mode = normalize_split(split)
    native_mission=_native_mission_type(base,options.get('mission_type')) if base in ('block_build','train_cargo') else None
    validate_request(base,mode,int(seed),cell=cell,profile=profile,mission_type=native_mission)
    legacy = native_mode(base,profile,mode)
    values = {ENV[base]:legacy} if base in ENV else {}
    with _environment(values):
        if base == 'touch_in_order' and mode == 'validation':
            case = _touch_validation(int(seed),cell)
            for task in case.tasks:
                task.mission['split']='validation'
                task.instruction_spec['split']='validation'
        else:
            if generator is None:
                module = importlib.import_module(f'vifbench.families.{base}')
                generator = module.generate_test_case
            if profile is not None: options['profile'] = profile
            if base in ('switchboard','block_build','train_cargo','jump_start'): options['split'] = legacy
            if base in ('block_build','train_cargo'):options['mission_type']=native_mission
            case = generator(int(seed),cell,**options)
        if mode in ('validation', 'heldout_scene'):
            _validate_furniture_scene(case, base, profile, int(seed))
        if base in ('bookcase_shelves','box_modules','desk_lamp','paper_cut') and mode in ('train','validation','heldout_scene'):
            reference = _reference(base,profile)
            if any(not trained_mission_matches(task,reference) for task in case.tasks):
                raise CaseRefused(f'{base} {mode}: mission absent from retained reference training allocation; the seed is refused')
        if base=='touch_in_order' and mode in ('train','validation','heldout_scene') and case.tasks[0].mission.get('level')=='hard':
            if _touch_video_violations(case):
                raise CaseRefused('hard touch instruction-coordinate reserved-transition leakage: a video instruction crosses a reserved zone transition; the seed is refused')
        # Metadata is outside Scene/Task so no recorded UID, input or render
        # contract changes. Runner records the same block at result level.
        if base == 'wandwork':
            mission_type = options.get('mission_type') or os.environ.get('VIF_WANDWORK_MISSION_TYPE','circling')
            reference = _reference(base,mission_type)
            if any(task.mission.get('mission_type') != mission_type for task in case.tasks):
                raise ValueError('wandwork generator returned a different mission type')
            pool_key = {'unseen_combination':'unseen_mission_keys',
                        'heldout_mission':'heldout_mission_keys'}.get(mode,'mission_keys')
            if any(mission_key(task) not in reference[pool_key] for task in case.tasks):
                raise ValueError(f'wandwork {mode}: mission absent from published {mission_type} allocation')
            case.split_selection = selection_provenance(base,mode,profile,mission_type=mission_type)
        else:
            case.split_selection = selection_provenance(base,mode,profile,mission_type=native_mission)
        return case


__all__ = ['SPLITS','CaseRefused','EVAL_SPLITS','SPARE_SEEDS','PRIMARY_COUNTS','normalize_split',
           'seed_ranges','primary_seed_ranges','backup_seeds','validate_window',
           'validate_request','selection_provenance','generate_test_case','mission_key']

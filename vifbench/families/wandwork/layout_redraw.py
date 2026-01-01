"""Circling and multimodal end targets away from the holder; layouts planner cannot draw are redrawn.

Rule (measured on the planner's 1,400-task qualification): a mission's first
target is at least 110 mm from the lift-off point and its last target at least 90 mm
from the holder. The slot nearest the holder sits 74 mm from it and the next 100 mm;
a first target at either slot was refused 17% and 15% of the time, a last target at
74 mm 14% and at 100 mm 4%. Under the rule 11 of 861 tasks were refused (1.3%), and
every case row of both products can satisfy it.

Redraws: a layout planner still cannot draw for every sibling (test scene and
instruction scene) is drawn again from the same seed, ``draw`` 1, 2, ... up to
MAX_REDRAWS. The planning check is too slow for the generator (5-30 s per case), so
an offline qualification script runs it once over every seed and commits the
chosen draw to ``layout_redraws.json``, bound to the planner sources' digest.
"""
import functools
import hashlib
import json
from pathlib import Path
import numpy as np

FIRST_FROM_LIFT_OFF_M = .110
LAST_FROM_HOLDER_M = .090
MAX_REDRAWS = 8
PLAN_ATTEMPTS = 4  # the oracle's own hand-seed retries in _cast_circling
TABLE = Path(__file__).with_name('layout_redraws.json')
# What decides whether a layout plans, including the layout itself.
PLANNER_FILES = ('generator.py', 'layout_redraw.py', 'templates.py', 'split.py', 'grammar.py',
                 'spline_strokes.py', 'room_strokes.py', 'oracle.py', 'paths_v2.py', 'path.py',
                 'topology.py', 'evaluator.py', 'circling_eval.py', 'holders.py', 'loop_lights.py',
                 'stroke_admission.py', 'geometry.py')


def draw_rng(seed, draw=0):
    """Draw 0 is the generator's original stream; a redraw uses its own stream of the same seed."""
    return np.random.default_rng(int(seed) if not draw else [int(seed), int(draw)])


@functools.lru_cache(maxsize=1)
def end_points():
    """(lift-off, holder) in board coordinates: where the wand leaves the socket and where the stroke returns."""
    from .holders import dock_positions, holder_rotations
    from .oracle import LIFT_AXIAL_M, circling_goal
    from .path import to_board
    source, _ = dock_positions('circling')
    axis = holder_rotations('circling')[1][:, 2]
    goal, _ = circling_goal()
    return np.asarray(to_board(source + axis * LIFT_AXIAL_M)[:2], float), np.asarray(goal, float)


def end_distances(positions, mission):
    """(first target to lift-off, last target to holder), in metres."""
    lift, holder = end_points()
    first = np.asarray(positions[mission[0][0]], float)
    last = np.asarray(positions[mission[-1][0]], float)
    return float(np.linalg.norm(first - lift)), float(np.linalg.norm(last - holder))


def ends_clear(positions, missions):
    """Whether every mission's first and last target keep the distances; positions map id to board xy."""
    for mission in missions:
        first, last = end_distances(positions, mission)
        if first < FIRST_FROM_LIFT_OFF_M or last < LAST_FROM_HOLDER_M:
            return False
    return True


def planner_digest():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for name in PLANNER_FILES:
        h.update(name.encode() + b'\0' + hashlib.sha256((root / name).read_bytes()).digest())
    return h.hexdigest()


def case_key(product, split, seed):
    return f'{product}/{split}/{int(seed)}'


@functools.lru_cache(maxsize=1)
def _table():
    return json.loads(TABLE.read_text()) if TABLE.exists() else {'cases': {}}


def recorded_draw(product, split, seed):
    """(draw, planned): the committed redraw for a case; seeds absent from the table plan at draw 0."""
    entry = _table()['cases'].get(case_key(product, split, seed))
    if entry is None:
        return 0, True
    return int(entry['draw']), bool(entry['planned'])


def planning_scenes(case):
    """Every (scene, route) the oracle draws for a case: each sibling in the test scene, and each instruction."""
    from vifbench.core.scene import Scene
    jobs, seen = [], set()
    for task in case.tasks:
        jobs.append(('test', case.test_scene, tuple(map(tuple, task.mission['route']))))
        spec = task.instruction_spec
        scene = Scene.from_dict(spec['instruction_scenes'][spec.get('instruction_scene_index', 0)])
        script = spec['scripts'][0][0]
        if script['kind'] == 'demonstrate_primitive':
            route = ((scene.parts[0][0]['id'], script['action']),)
        else:
            route = tuple(map(tuple, script['route']))
        if (scene.seed, route) not in seen:
            seen.add((scene.seed, route))
            jobs.append(('instruction', scene, route))
    return jobs


def unplanned(case):
    """The (kind, scene seed, route) planner refuses in geometry, with the oracle's seeds and an approximate preparation."""
    from vifbench.core.oracle import OracleIncompletableError
    from .paths_v2 import smooth_path
    refused = []
    for kind, scene, route in planning_scenes(case):
        centers = {s['id']: np.asarray(p['xy'], float) for s, p in scene.parts}
        for attempt in range(PLAN_ATTEMPTS):
            try:
                smooth_path(route, centers, int(scene.seed) * 104729 + attempt * 1299709)
                break
            except OracleIncompletableError:
                continue
        else:
            refused.append((kind, int(scene.seed), route))
    return refused

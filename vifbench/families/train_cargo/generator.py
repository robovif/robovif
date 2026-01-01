"""Deterministic translated train and loose-crate scenes."""
from __future__ import annotations
import copy
from dataclasses import dataclass
import itertools
import math
import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.scene import Scene
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.envs.tabletop_camera import fixed_tabletop_camera
from . import design as d, split as splits

DEMO_FPS = 20
TABLE = dict(size=[0.24, 0.20, 0.008], material="oak",
             start_marker=[-0.18, -0.15], mode="gripper", family="train_cargo")

def _supply(rng, pieces):
    """Free packing, long pieces first; rejected layouts restart deterministically.

    Geometric edge gaps include the open jaw envelope. Jitter is sampled in
    continuous space, with no slots or grid. No three centres may form a near
    horizontal, vertical or oblique row (relative to the available density).
    """
    order = sorted(pieces, key=lambda p: -p["size"][0] * p["size"][1])
    gap = 0.028
    for _restart in range(2000):
        placed = {}
        extents = {}
        for piece in order:
            sx, sy = piece["size"][:2]
            for _ in range(1200):
                yaw = float(rng.uniform(-math.radians(4), math.radians(4)))
                hx = (sx * abs(math.cos(yaw)) + sy * abs(math.sin(yaw))) / 2 + 0.001
                hy = (sy * abs(math.cos(yaw)) + sx * abs(math.sin(yaw))) / 2 + 0.001
                x = float(rng.uniform(-0.040 + hx, 0.235 - hx))
                y = float(rng.uniform(-0.190 + hy, -0.040))
                # Avoid the Panda's near-base region, including the palm.
                if math.hypot(x + 0.40, y) < 0.250:
                    continue
                ygap = 0.040
                if any(
                    abs(x - p[0]) < hx + extents[k][0] + gap
                    and abs(y - p[1]) < hy + extents[k][1] + ygap
                    for k, p in placed.items()
                ):
                    continue
                altitude = 0.006
                if any(
                    abs((a[0] - x) * (b[1] - y) - (a[1] - y) * (b[0] - x))
                    / max(
                        math.dist((x, y), a[:2]),
                        math.dist((x, y), b[:2]),
                        math.dist(a[:2], b[:2]),
                    )
                    < altitude
                    for a, b in itertools.combinations(placed.values(), 2)
                ):
                    continue
                placed[piece["id"]] = [x, y, 0.0, yaw]
                extents[piece["id"]] = (hx, hy)
                break
            else:
                break
        if len(placed) == len(pieces):
            return placed
    raise RuntimeError("could not pack an admissible loose crate supply")


def scene(seed, *, instruction_index=None, test_origin=None):
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(seed), 185, 0 if instruction_index is None else instruction_index + 1]))
    origin = [float(rng.uniform(-0.008, 0.012)),
              float(rng.uniform(0.100, 0.110) if instruction_index is None
                    else rng.uniform(0.145, 0.158))]
    if test_origin is not None and abs(origin[1] - test_origin[1]) < 0.032:
        raise AssertionError("instruction translation too small")
    pieces = d.inventory()
    initial = _supply(rng, pieces)
    table = copy.deepcopy(TABLE)
    table.update(mission_type="load",
                 build_frame=dict(origin=origin, yaw=0.0, table_yaw=0.0),
                 fixtures=d.fixtures(origin),
                 scene_stream=0 if instruction_index is None else instruction_index+1)
    return Scene(parts=[(p, dict(xy=initial[p["id"]][:2], z=0.0,
                                yaw=initial[p["id"]][3])) for p in pieces],
                 table=table, camera=fixed_tabletop_camera(), seed=int(seed))

@dataclass
class TrainCargoGenerator:
    cell: Cell
    split: str | None = None
    end_effector: str = "gripper"
    mission_type: str = "load"

    def __post_init__(self):
        if self.mission_type != "load":
            raise ValueError("train_cargo has one mission type: load")
        if (self.cell.a != "a1_co" or self.cell.b != "b1_transport"
                or self.cell.c not in ("c1_text", "c2_video", "c3_redundant")
                or self.cell.d != "d7_relational_structure"):
            raise ValueError("train_cargo supports a1.b1.c1/c2/c3.d7 only")
        if self.end_effector != "gripper":
            raise ValueError("train_cargo requires the Panda gripper")

    def generate(self, seed):
        split, parameters = splits.case(int(seed), self.split)
        test = scene(int(seed))
        tasks = []
        for i, p in enumerate(parameters):
            d.validate(p)
            if split == "train":
                splits.assert_training_mission(p)
            instruction_scene = scene(int(seed), instruction_index=i,
                                      test_origin=test.table["build_frame"]["origin"])
            mission = dict(family="train_cargo", mission_type="load", parameters=p,
                           selection=test.part_ids(),
                           classification=dict(instruction="process", subtype="sequence", execution="visible"))
            tasks.append(Task(mission=mission, cell=self.cell, test_scene=test,
                instruction_spec=dict(instruction_scenes=[instruction_scene.to_dict()],
                    scripts=[d.placements(p, instruction_scene.table["build_frame"]["origin"])],
                    text=d.instruction(p) if self.cell.c != "c2_video" else None,
                    technical_text=d.technical_instruction(p, test.table["build_frame"]["origin"]),
                    split=split)))
        tasks = shuffle_tasks(np.random.default_rng(np.random.SeedSequence([seed,154])), tasks)
        result = TestCase(test_scene=test, tasks=tasks, varying_mission_keys=("parameters",),
                          independent_instruction_scenes=True)
        result.validate()
        return result

def generate_test_case(seed, cell="a1.b1.c2.d7", *, split=None, end_effector="gripper", mission_type="load"):
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    return TrainCargoGenerator(parsed, split, end_effector, mission_type).generate(int(seed))

def materialize_instruction(task, render=True, **kwargs):
    from .render import materialize_instruction as materialize
    return materialize(task, render=render, **kwargs)

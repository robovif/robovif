"""Seed-consuming table-square scenes for the two settled result mission types."""

from __future__ import annotations
import copy
from dataclasses import dataclass
import itertools
import math
import os

import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.scene import Scene
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.envs.tabletop_camera import fixed_tabletop_camera
from . import design as d
from . import split as splits

TABLE = dict(
    size=[0.24, 0.20, 0.008],
    material="oak",
    start_marker=[-0.18, -0.15],
    mode="gripper",
    family="block_build",
)
DEMO_FPS = 20


def _construction_supply(rng, pieces, origin):
    """Continuous random rectangle packing; no supply slots or lattice.

    Relax overlaps from random starts. The asymmetric clearance allows the
    narrow open fingertips beside beams while keeping their approach axis
    clear. Physics admission checks remain authoritative.
    """
    from scipy.optimize import minimize

    count = len(pieces)
    size = np.array([p["size"][:2] for p in pieces])
    reach_radius = np.where(size[:, 0] > 0.1, 0.255, 0.315)
    ii, jj = np.triu_indices(count, 1)
    for _ in range(1024):
        yaw = np.zeros(count)  # Modular supplies stay square to the table.
        half = (
            size * np.abs(np.cos(yaw))[:, None]
            + size[:, ::-1] * np.abs(np.sin(yaw))[:, None]
        ) / 2 + 0.001
        low = np.array([-0.265, -0.265]) + half
        high = np.array([0.265, 0.025]) - half
        cube = np.array([p["id"].startswith("cube") for p in pieces])
        above = np.array(
            [
                isinstance(p["id"], str) and p["id"] in ("cube10", "cube11")
                for p in pieces
            ]
        )
        both_cubes = cube[ii] & cube[jj]
        is_bridge = not any(p["id"] == "lintel" for p in pieces)
        ypadding = np.where(
            both_cubes, 0.040, np.where(cube[ii] ^ cube[jj], 0.044, 0.040)
        )
        xpadding = (
            np.where(above[ii] & above[jj], 0.028, 0.016)
            if is_bridge
            else np.where(cube[ii] & cube[jj], 0.020, 0.024)
        )
        padding = np.column_stack([xpadding, ypadding])
        margin = half[ii] + half[jj] + padding
        # Selected coloured pieces are picked after the structure is built.
        # Keep their table supply clear of the tall assembly's palm envelope.
        for j, piece in enumerate(pieces):
            if not piece["id"].startswith("cube"):
                # Castle cap pickups occur beside an already raised assembly.
                # Keep the palm, not only the two finger pads, clear of it.
                high[j, 1] = -0.065 - half[j, 1]
        if not any(p["id"] == "lintel" for p in pieces):
            # Long beams and cubes form loose clouds beside one another.
            # Four cubes occupy the front of the supply; the remaining cubes
            # leave the tall build clear of the Panda palm. No fixed slots.
            for j, piece in enumerate(pieces):
                if piece["id"].startswith("cube"):
                    if int(piece["id"][4:]) < 4:
                        low[j, 1] = -0.055 + half[j, 1]
                    elif int(piece["id"][4:]) < 10:
                        low[j, 0] = 0.100
                        high[j, 1] = -0.035 - half[j, 1]
                    else:
                        low[j] = [
                            -0.080,
                            max(0.176, origin[1] + 0.028 + half[j, 1] + 0.004),
                        ]
                        high[j] = [0.160, 0.239 - half[j, 1]]
                else:
                    high[j, 0] = 0.080
        start = rng.uniform(low, high)

        def loss(flat):
            pos = flat.reshape(count, 2)
            diff = pos[ii] - pos[jj]
            overlap = margin - np.abs(diff)
            active = np.min(overlap, axis=1) > 0
            axis = np.argmin(overlap, axis=1)
            penetration = np.where(active, overlap[np.arange(len(ii)), axis], 0.0)
            grad = np.zeros_like(pos)
            force = -2 * penetration * np.sign(diff[np.arange(len(ii)), axis])
            np.add.at(grad, (ii, axis), force)
            np.add.at(grad, (jj, axis), -force)
            radial = pos - [-0.40, 0]
            distance = np.linalg.norm(radial, axis=1)
            violation = np.maximum(reach_radius - distance, 0.0)
            grad -= 2 * violation[:, None] * radial / distance[:, None]
            return (
                float(penetration @ penetration + violation @ violation),
                grad.ravel(),
            )

        result = minimize(
            loss,
            start.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(low.ravel(), high.ravel())),
            options=dict(maxiter=1500, ftol=1e-15, gtol=1e-9, maxls=40),
        )
        if result.fun > 1e-7:
            continue
        packed = result.x.reshape(count, 2)
        for _jitter in range(80):
            points = packed + rng.uniform(-0.0015, 0.0015, (count, 2))
            points = np.maximum(
                low + rng.uniform(0, 0.002, (count, 2)),
                np.minimum(high - rng.uniform(0, 0.002, (count, 2)), points),
            )
            diff = np.abs(points[ii] - points[jj])
            required = half[ii] + half[jj] + padding - [0.003, 0.004]
            if np.any(np.all(diff < required, axis=1)):
                continue
            if np.any(
                np.linalg.norm(points - [-0.40, 0], axis=1) < reach_radius - 0.002
            ):
                continue
            # Jitter every centre continuously; no authored rows or slots.
            if np.any(np.ptp(points, axis=0) < 0.08):
                continue
            return {
                piece["id"]: [float(xy[0]), float(xy[1]), 0.0, float(a)]
                for piece, xy, a in zip(pieces, points, yaw)
            }
    raise RuntimeError("no loose, reachable construction supply packing")


def _supply(rng, pieces, mission_type, origin):
    return _construction_supply(rng, pieces, origin)


def scene(seed, mission_type, *, instruction_index=None, test_origin=None):
    """Independent scene streams; structures translate without ever turning."""
    stream = np.random.SeedSequence(
        [
            int(seed),
            {"bridge": 1, "castle": 2}[mission_type],
            0 if instruction_index is None else instruction_index + 1,
        ]
    )
    rng = np.random.default_rng(stream)
    pieces = d.inventory(mission_type)
    # Translation rejection is an explicit position-replay guard: even the
    # closest instruction destination differs by more than 30 mm in y.
    if instruction_index is None:
        origin = [
            float(
                rng.uniform(0.038, 0.040)
                if mission_type == "bridge"
                else rng.uniform(-0.008, 0.012)
            ),
            float(rng.uniform(0.071, 0.080)),
        ]
    else:
        origin = [
            float(
                rng.uniform(0.038, 0.040)
                if mission_type == "bridge"
                else rng.uniform(-0.008, 0.012)
            ),
            float(rng.uniform(0.116, 0.129)),
        ]
    if test_origin is not None and abs(origin[1] - test_origin[1]) < 0.032:
        raise AssertionError("instruction translation too small")
    initial = _supply(rng, pieces, mission_type, origin)
    table = copy.deepcopy(TABLE)
    if mission_type in ("bridge", "castle"):
        table["size"] = [0.28, 0.28, 0.008]
    table.update(
        mission_type=mission_type,
        build_frame=dict(origin=origin, yaw=0.0, table_yaw=0.0),
        fixtures=d.fixtures(mission_type, origin),
        scene_stream=0 if instruction_index is None else instruction_index + 1,
    )
    return Scene(
        parts=[
            (p, dict(xy=initial[p["id"]][:2], z=0.0, yaw=initial[p["id"]][3]))
            for p in pieces
        ],
        table=table,
        camera=fixed_tabletop_camera(),
        seed=int(seed),
    )


@dataclass
class BlockBuildGenerator:
    cell: Cell
    mission_type: str = "bridge"
    split: str | None = None
    end_effector: str = "gripper"

    def __post_init__(self):
        if self.mission_type not in d.MISSION_TYPES:
            raise ValueError(f"unknown mission_type: {self.mission_type!r}")
        if (
            self.cell.a != "a1_co"
            or self.cell.b != "b1_transport"
            or self.cell.c not in ("c1_text", "c2_video", "c3_redundant")
            or self.cell.d != "d7_relational_structure"
        ):
            raise ValueError("settled block_build supports a1.b1.c1/c2/c3.d7 only")
        if self.end_effector != "gripper":
            raise ValueError("settled block_build requires the Panda gripper")

    def generate(self, seed):
        split, parameters = splits.case(seed, self.mission_type, self.split)
        test = scene(seed, self.mission_type)
        tasks = []
        for i, p in enumerate(parameters):
            instruction_scene = scene(
                seed,
                self.mission_type,
                instruction_index=i,
                test_origin=test.table["build_frame"]["origin"],
            )
            if split == "train" and d.heldout(self.mission_type, p):
                raise AssertionError(
                    "held-out unit in training episode or video instruction"
                )
            mission = dict(
                family="block_build",
                mission_type=self.mission_type,
                parameters=p,
                selection=test.part_ids(),
                classification=dict(instruction="result", execution="visible"),
            )
            tasks.append(
                Task(
                    mission=mission,
                    cell=self.cell,
                    test_scene=test,
                    instruction_spec=dict(
                        instruction_scenes=[instruction_scene.to_dict()],
                        scripts=[
                            d.placements(
                                self.mission_type,
                                p,
                                instruction_scene.table["build_frame"]["origin"],
                            )
                        ],
                        text=(
                            d.instruction(self.mission_type, p)
                            if self.cell.c != "c2_video"
                            else None
                        ),
                        split=split,
                    ),
                )
            )
        tasks = shuffle_tasks(
            np.random.default_rng(np.random.SeedSequence([seed, 154])), tasks
        )
        result = TestCase(
            test_scene=test,
            tasks=tasks,
            varying_mission_keys=("parameters",),
            independent_instruction_scenes=True,
        )
        result.validate()
        return result


def generate_test_case(
    seed, cell="a1.b1.c2.d7", *, mission_type=None, split=None, end_effector="gripper"
):
    mission_type = mission_type or os.environ.get(
        "VIF_BLOCK_BUILD_MISSION_TYPE", "bridge"
    )
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    return BlockBuildGenerator(parsed, mission_type, split, end_effector).generate(
        int(seed)
    )


def materialize_instruction(task, render=True, **kwargs):
    from .render import materialize_instruction as materialize

    return materialize(task, render=render, **kwargs)

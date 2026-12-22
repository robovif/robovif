"""Settled vif-full organize missions. No old relation/rule variants."""

import os
import copy
import numpy as np
from vifbench.core.axes import (
    Cell,
    a1_co,
    b1_transport,
    c1_text,
    c2_video,
    c3_redundant,
)
from vifbench.core.scene import Scene
from vifbench.core.test_case import TestCase, Task, shuffle_tasks
from vifbench.envs.tabletop_camera import fixed_tabletop_camera
from .geometry import RECTS, local_bounds, scatter, target_positions
from .receptacles import receptacle_style, receptacle_rest_height
from .split import (MISSION_TYPES, COPY_HOLD, COPY_RECEPTACLES,
                    COPY_RECEPTACLE_HOLD, schedule_row, heldout_units)
from .text import mission_text

DEFAULT_END_EFFECTOR = "gripper"
DEMO_FPS = 20
DEFAULT_CELL = "a1.b1.c2.d7"


def generate_scene(
    seed,
    mission,
    *,
    instruction_scene=False,
    layout_attempt=0,
    instruction_variant=0
):
    kind = mission["mission_type"]
    names = mission["selection"]
    rng = np.random.default_rng([seed, layout_attempt, instruction_variant])
    fixtures = []
    origin = [0.0, 0.0]
    if kind == "copy_placement":
        positions = np.array(
            [[-0.105, 0.005], [0.105, 0.005], [-0.105, -0.145], [0.105, -0.145]]
        )
        # Independent permutations, translations; structures remain square.
        positions = positions[rng.permutation(4)] + rng.uniform(-0.012, 0.012, (1, 2))
        receptacles = [n for n in (*COPY_RECEPTACLES, *sorted(COPY_RECEPTACLE_HOLD))
                       if n in mission["assignment"].values()]
        assert len(receptacles) == 4
        for dest, p in zip(receptacles, positions):
            style = receptacle_style(dest)
            r = 0.070
            r -= (
                style.get("rim_width", 0) + 0.0015
                if dest in ("shallow_bowl", "ceramic_plate")
                else style.get("wall_width", 0)
            )
            fixtures.append(
                dict(
                    id=dest,
                    xy=p.tolist(),
                    radius=r,
                    usable_radius=r,
                    footprint_radius=r,
                    visual_radius=r,
                    style=style,
                    support_z=receptacle_rest_height(style),
                )
            )
            if dest in COPY_RECEPTACLE_HOLD:
                # The placemat's usable edge is the inner edge of its sewn
                # hem. The board's handle is outside its main square surface.
                half = r - 0.003 if dest == "fabric_placemat" else r
                fixtures[-1]["usable_rect"] = [-half, half, -half, half]
        ps = scatter(names, kind, rng, [-0.205, 0.205], [0.150, 0.255])
        z = 0.0005
    else:
        origin = [-0.020, 0.018] if instruction_scene else [0.0, 0.0]
        # Translation only: reading direction is always cardinal pi.
        origin = (np.array(origin) + rng.uniform(-0.006, 0.006, 2)).tolist()
        fixtures = [
            dict(id=z, rect=r, origin=origin, support_z=0.003) for z, r in RECTS.items()
        ]
        # One object per printed zone, as in the settled desk mockup. The
        # initial arrangement moves between scenes and uses no held-out pair.
        from .split import DESK_HOLD

        zones = list(RECTS)
        for _ in range(100):
            rng.shuffle(zones)
            if all((n, z) not in DESK_HOLD for n, z in zip(names, zones)):
                break
        else:
            raise RuntimeError("desk starting layout exhausted")
        ps = []
        for name, zone in zip(names, zones):
            a, b, c, d = RECTS[zone]
            lo, hi = local_bounds(name, kind)
            half = (hi - lo)[:2] / 2
            local = rng.uniform(
                [a + half[0] + 0.006, c + half[1] + 0.006],
                [b - half[0] - 0.006, d - half[1] - 0.006],
            )
            ps.append(np.array(origin) - local)
        z = 0.0035
    parts = []
    for n, p in zip(names, ps):
        lo, hi = local_bounds(n, kind)
        parts.append(
            (
                dict(
                    id=n,
                    kind="Household",
                    height=float(hi[2] - lo[2]),
                    radius=float(np.linalg.norm((hi - lo)[:2]) / 2),
                ),
                dict(xy=np.asarray(p).tolist(), z=z, yaw=0.0),
            )
        )
    scene = Scene(
        parts=parts,
        seed=int(seed),
        camera=fixed_tabletop_camera(),
        table=dict(
            family="organize",
            mission_type=kind,
            size=[0.31, 0.30, 0.008],
            mode="gripper",
            material="oak",
            room_seed=101,
            physics_profile="organize_multiccd_planar_wells_v3",
            scene_seed=int(seed),
            instruction_scene=instruction_scene,
            instruction_variant=instruction_variant,
            layout_attempt=layout_attempt,
            fixtures=fixtures,
            fixture_origin=origin,
            start_marker=[-0.23, -0.20],
            start_marker_visible=False,
        ),
    )
    return scene


def replay_guard(test_scene, instruction_scene, missions):
    """Geometric endpoint and displacement-copy admission against every sibling."""
    from .evaluator import geometry_success

    for mission in missions:
        endpoints = target_positions(instruction_scene, mission)
        initial = {s["id"]: p for s, p in instruction_scene.parts}
        testinitial = {s["id"]: p for s, p in test_scene.parts}
        for displacement in (False, True):
            objects = []
            for name, point in endpoints.items():
                p = np.array(point)
                if displacement:
                    p += (
                        np.r_[testinitial[name]["xy"], testinitial[name]["z"]]
                        - np.r_[initial[name]["xy"], initial[name]["z"]]
                    )
                objects.append(
                    dict(id=name, pos=p.tolist(), rotation=np.eye(3).tolist())
                )
            state = dict(
                objects=objects,
                fixture_origin=test_scene.table["fixture_origin"],
            )
            if any(geometry_success(state, test_scene, m) for m in missions):
                return False
    return True


def generate_test_case(
    seed,
    cell=DEFAULT_CELL,
    *,
    mission_type=None,
    split=None,
    end_effector=DEFAULT_END_EFFECTOR
):
    mission_type = mission_type or os.environ.get(
        "VIF_ORGANIZE_MISSION_TYPE", "copy_placement"
    )
    if end_effector != "gripper":
        raise ValueError("organize uses the Panda gripper")
    cell = Cell.parse(cell) if isinstance(cell, str) else cell
    if (
        cell.a != a1_co
        or cell.b != b1_transport
        or cell.c not in (c1_text, c2_video, c3_redundant)
        or cell.d != "d7_relational_structure"
    ):
        raise ValueError("settled organize supports a1.b1.{c1,c2,c3}.d7 only")
    mode, row, missions = schedule_row(mission_type, int(seed), split)
    from .evaluator import geometry_success

    for attempt in range(100):
        scene = generate_scene(
            int(seed),
            missions[0],
            layout_attempt=attempt,
        )
        initial = dict(
            objects=[
                dict(id=s["id"], pos=[*p["xy"], p["z"]], rotation=np.eye(3).tolist())
                for s, p in scene.parts
            ],
            fixture_origin=scene.table["fixture_origin"],
        )
        if not any(geometry_success(initial, scene, m) for m in missions):
            break
    else:
        raise RuntimeError("test scene already fulfills a sibling")
    instructions = []
    for i in range(3):
        for attempt in range(100):
            ins = generate_scene(
                int(row["instruction_scene_seed"]),
                missions[i],
                instruction_scene=True,
                instruction_variant=i,
                layout_attempt=attempt,
                )
            if replay_guard(scene, ins, missions):
                break
        else:
            raise RuntimeError("instruction-scene replay guard exhausted")
        instructions.append(ins)
    tasks = [
        Task(
            m,
            cell,
            dict(
                instruction_scenes=[s.to_dict()],
                scripts=[[dict(assignment=m["assignment"])]],
                instruction_text=mission_text(m),
                text=(
                    mission_text(m)
                    if cell.c != c2_video
                    else None
                ),
                split=mode,
            ),
            scene,
        )
        for m, s in zip(missions, instructions)
    ]
    tasks = shuffle_tasks(np.random.default_rng([seed, 731]), tasks)
    instructions = [
        Scene.from_dict(t.instruction_spec["instruction_scenes"][0]) for t in tasks
    ]
    case = TestCase(scene, tasks, instructions, varying_mission_keys=("assignment",))
    case.validate()
    if mode == "train":
        assert all(not heldout_units(t.mission) for t in tasks)
        assert all(not (set(s.part_ids()) & COPY_HOLD) for s in [scene, *instructions])
        assert all(not any(f["id"] in COPY_RECEPTACLE_HOLD
                          or f.get("style", {}).get("kind") in COPY_RECEPTACLE_HOLD
                          for f in s.table["fixtures"])
                   for s in [scene, *instructions])
    # Packing is construction admission; physical admission is the oracle gate.
    for m in missions:
        target_positions(scene, m)
        for s in instructions:
            target_positions(s, m)
    return case


class OrganizeGenerator:
    def __init__(
        self,
        cell=DEFAULT_CELL,
        *,
        mission_type=None,
        split=None
    ):
        self.cell = Cell.parse(cell) if isinstance(cell, str) else cell
        if (
            self.cell.a != a1_co
            or self.cell.b != b1_transport
            or self.cell.c not in (c1_text, c2_video, c3_redundant)
            or self.cell.d != "d7_relational_structure"
        ):
            raise ValueError("settled organize supports a1.b1.{c1,c2,c3}.d7 only")
        self.mission_type = mission_type
        self.split = split

    def generate(self, seed):
        return generate_test_case(
            seed,
            self.cell,
            mission_type=self.mission_type,
            split=self.split,
        )


def materialize_instruction(task, *, goal_image_only=False, **kwargs):
    from vifbench.core.instruction import Instruction
    from .render import record_instruction

    if task.cell.c == c1_text:
        return Instruction(
            text=mission_text(
                task.mission,
            ),
            c=c1_text,
        )
    video = record_instruction(task, **kwargs)
    from vifbench.render_contract import contract

    meta = dict(
        fps=20,
        instruction_scene_uids=[
            Scene.from_dict(task.instruction_spec["instruction_scenes"][0]).uid
        ],
        demo_robots=["Panda"],
        demo_execution_settings=[
            dict(
                control_freq=20,
                action_semantics="ee_setpoint_delta",
                windup_guard=True,
                real_contact=True,
            )
        ],
        render_contracts=[contract("organize")],
    )
    if goal_image_only:
        return Instruction(
            videos=[np.asarray([video[-1]], dtype=np.uint8)],
            text=(
                mission_text(
                    task.mission,
                )
                if task.cell.c == c3_redundant
                else None
            ),
            meta=meta,
            c=task.cell.c,
        )
    return Instruction(
        videos=[video],
        text=(
            mission_text(
                task.mission,
            )
            if task.cell.c == c3_redundant
            else None
        ),
        meta=meta,
        c=task.cell.c,
    )

"""shared parking scene, role-exclusive siblings and shuffled demos."""
from dataclasses import dataclass
import os
import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task, TestCase, shuffle_tasks
from vifbench.envs.tabletop_camera import fixed_tabletop_camera
from .layout import NAMES, PARK
from . import split as splits

DEMO_FPS = 20
DEFAULT_CELL = 'a1.b1.c2.d7'


@dataclass
class JumpStartGenerator:
    cell: Cell = None
    level: str = 'easy'

    def __post_init__(self):
        self.cell = Cell.parse(self.cell or DEFAULT_CELL) if isinstance(self.cell, (str, type(None))) else self.cell
        if (self.level not in ('easy', 'hard') or self.cell.a != 'a1_co'
                or self.cell.b != 'b1_transport' or self.cell.c not in ('c1_text', 'c2_video', 'c3_redundant')
                or self.cell.format().split('.')[-1] != 'd7'):
            raise ValueError('jump_start supports easy/hard a1.b1.c1/c2/c3.d7')

    def generate(self, seed, split=None):
        seed = int(seed)
        split = splits.resolve(seed, split, self.level)
        index = seed - splits.RANGES[split][0]
        if self.level == 'easy':
            choices = tuple(sorted(splits.HELDOUT_PAIRS)) if split == 'heldout_mission' else splits.TRAIN_PAIRS
        else:
            choices = ((0, 1, 2),) if split == 'heldout_mission' else splits.TRAIN_TRIPLES
        palette_index, role_index = index % len(choices), index // len(choices)
        if self.level == 'hard' and split == 'validation' and index >= 2*len(choices):
            # Thirty cases cover all ten palettes: two cases each, then two
            # more for the first five. Every palette has complete role pairs.
            extra = index-2*len(choices)
            palette_index = extra % (len(choices)//2)
            role_index = 2+extra//(len(choices)//2)
        colours = list(choices[palette_index])
        n = len(colours)
        if n == 2:
            roles = [(0, 1), (1, 0)]
        else:
            # Consecutive occurrences of a palette cover all six roles:
            # AB, BA, AC / BC, CB, CA. Each case retains an opposite-role
            # anchor pair and a third exclusive mission. Scene RNG is separate.
            anchor = (role_index // 2) % 3
            a, b, c = anchor, (anchor+1)%3, (anchor+2)%3
            roles = ([(a,b), (b,a), (a,c)] if role_index % 2 == 0
                     else [(b,c), (c,b), (c,a)])
        rng = np.random.default_rng(np.random.SeedSequence([seed, 260]))
        template = int(rng.choice(splits.HELDOUT_TEMPLATES if split == 'heldout_scene' else splits.TRAIN_TEMPLATES))
        order = rng.permutation(n)
        demo_order = np.roll(order, 1)
        xs = np.array([-.115, .115] if n == 2 else [-.15, 0, .15])
        offset = [-.003, -.001, .001, .003, -.007, .007][template]

        def scene(instruction):
            # Separate deterministic stream; no role or sibling enters this RNG.
            # Fresh sealed pose draw for the accurate-friction cohort. The
            # epoch and this stream are independent of every role and order.
            noise = np.random.default_rng(np.random.SeedSequence([seed, 260, int(instruction), 1]))
            slots = np.empty(n)
            slots[demo_order if instruction else order] = xs + offset + noise.uniform(-.001, .001, n)
            park = PARK.copy()
            park[:, :2] += noise.uniform(-.001, .001, (4, 2))
            config = dict(level=self.level, colours=colours, slots=slots.tolist(),
                          park=park.tolist(), clamp_yaw=noise.uniform(-.16, .16, 4).tolist(),
                          template=template, instruction=instruction)
            return Scene(parts=[(dict(id=f'car{i}', kind='JumpStartCar', colour=NAMES[c]),
                                 dict(xy=[float(slots[i]), 0.], yaw=0.)) for i, c in enumerate(colours)],
                         table=dict(family='jump_start', mode='gripper', size=[.24, .20, .008],
                                    material='oak', start_marker=[-.20, -.15], start_marker_visible=False,
                                    jump_start=config), camera=fixed_tabletop_camera(), seed=seed)
        test, demo = scene(False), scene(True)
        tasks = []
        for flat, donor in roles:
            assert splits.heldout(colours, flat, donor) == (split == 'heldout_mission')
            mission = dict(family='jump_start', mission_type=self.level,
                           selection=[f'car{i}' for i in range(n)], flat=flat, donor=donor)
            text = f'Jump-start the {NAMES[colours[flat]]} car using the {NAMES[colours[donor]]} car as donor.'
            tasks.append(Task(mission, self.cell,
                dict(instruction_scenes=[demo.to_dict()], scripts=[[dict(flat=flat, donor=donor)]],
                     text=text, split=split), test))
        case = TestCase(test, shuffle_tasks(rng, tasks), [demo], varying_mission_keys=('flat', 'donor'))
        case.validate()
        return case


def generate_test_case(seed=10000, cell=None, *, level=None, mission_type=None, profile=None, split=None):
    chosen = profile or mission_type or level or os.environ.get('VIF_JUMP_START_LEVEL', 'easy')
    return JumpStartGenerator(cell, chosen).generate(seed, split)

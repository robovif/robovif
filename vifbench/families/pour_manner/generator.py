"""Seeded cup clusters, square tray, and exclusive scene-compatible siblings."""
from __future__ import annotations
from dataclasses import dataclass
import copy
import os
import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task, TestCase, shuffle_tasks
from vifbench.envs.tabletop_camera import fixed_tabletop_camera
from . import split as splits
from .text import ordinary, technical, multimodal

SITES = np.array([[-.155,-.060],[-.095,-.120],[-.015,-.085],[-.115,.020],[-.015,.015]])
INSTRUCTION_SITES = np.array([[-.155,.020],[-.150,-.075],[-.065,-.115],[.005,-.055],[-.055,.035]])
SLOTS = {1:[2],2:[0,3],3:[0,2,4],4:[0,1,3,4],5:list(range(5))}
TABLE = dict(size=[.27,.23,.008], material='oak', mode='gripper',
             start_marker_visible=False, tabletop_z=.76)


def sample_scene(seed, inventory, *, instruction=False):
    rng = np.random.default_rng(seed)
    inventory = list(inventory)
    if len(inventory) not in SLOTS or len(set(inventory)) != len(inventory):
        raise ValueError('scene needs one to five distinct cups')
    sites = (INSTRUCTION_SITES if instruction else SITES)[SLOTS[len(inventory)]].copy()
    shifts={1:[0.,0.],2:[.065,0.],3:[-.025,.005],4:[.065,0.],5:[.065,0.]}
    shift=np.array(shifts[len(inventory)] if instruction else [0.,0.])
    if instruction and len(inventory)==1:sites=np.array([[-.12,.025]])
    sites+=shift
    # Independent jitter, translation and identity permutation; never turn the tray.
    sites += rng.uniform(-.002,.002,sites.shape) + rng.uniform(-.003,.003,2)
    sites = sites[rng.permutation(len(sites))]
    parts = [(dict(id=c, kind='tea_cup', color=c), dict(xy=p.tolist(), yaw=0.))
             for c,p in zip(inventory,sites)]
    table=copy.deepcopy(TABLE);table['tray_shift']=shift.tolist()
    return Scene(parts=parts, table=table, camera=fixed_tabletop_camera(), seed=int(seed))


def position_replay_witness(test_scene,instruction_scene):
    """An instruction cup is separated from every test cup by at least 70 mm.

    This is a deterministic layout screen, not a substitute for physical
    action replay. It prevents coincident layouts entering video generation.
    """
    a=np.array([p['xy'] for _,p in instruction_scene.parts])
    b=np.array([p['xy'] for _,p in test_scene.parts])
    return float(np.max(np.min(np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2),axis=1)))


@dataclass
class PourMannerGenerator:
    cell: Cell
    split: str | None = None

    def __post_init__(self):
        if self.cell.a != 'a1_co' or self.cell.b != 'b1_transport' or self.cell.d != 'd2_order':
            raise ValueError('pour_manner supports the executing Panda and order/side missions')
        if self.cell.c not in ('c1_text','c2_video','c3_redundant','c4a_additive'):
            raise ValueError('unsupported instruction format')
        self.split = self.split or os.environ.get('VIF_POUR_SPLIT','train')
        if self.split not in splits.COUNTS: raise ValueError('unknown pour split')

    def generate_test_case(self, seed):
        if self.cell.c=='c4a_additive':
            from .multimodal import generate_case
            return generate_case(seed,self.cell,self.split)
        index = int(seed) - splits.STARTS[self.split]
        missions = splits.missions_for(self.split, index)
        inventory = missions[0]['selection']
        scene = sample_scene(seed,inventory)
        instruction = sample_scene(100000+seed,inventory,instruction=True)
        if position_replay_witness(scene,instruction)<.070:
            raise ValueError('instruction cluster has no geometric replay witness')
        tasks = []
        for m in missions:
            if self.split == 'train': splits.assert_training_pair(m,m)
            tasks.append(Task(m, self.cell, dict(instruction_scenes=[instruction.to_dict()],
                scripts=[[dict(op='pour_tea', mission=m)]],
                text=ordinary(m) if self.cell.c!='c2_video' else None, ordinary_text=ordinary(m),
                sibling_missions=missions,
                technical_text=technical(m)), scene))
        if self.split=='train':
            for task in tasks:
                splits.assert_training_pair(task.mission,task.instruction_spec['scripts'][0][0]['mission'])
        case = TestCase(scene,shuffle_tasks(np.random.default_rng(seed+163),tasks),
                        [instruction], ('order','sides'))
        case.validate()
        return case

    def multimodal_spec(self, mission, seed):
        from .multimodal import primitive_spec
        return primitive_spec(mission,seed)


def generate_test_case(seed, cell='a1.b1.c2.d2', **kwargs):
    parsed=Cell.parse(cell) if isinstance(cell,str) else cell
    return PourMannerGenerator(parsed,**kwargs).generate_test_case(seed)


def materialize_instruction(task, render=True, *, language="ordinary"):
    from vifbench.core.instruction import Instruction
    from .evaluator import evaluate
    if language not in ("ordinary", "technical"):
        raise ValueError("language must be 'ordinary' or 'technical'")
    if language == "technical" and task.cell.c != "c1_text":
        raise ValueError("technical language is a separate c1 instruction channel")
    if task.cell.c!='c1_text' and not render:
        raise ValueError('pour video instructions require rendering')
    if task.cell.c=='c4a_additive':
        spec=task.instruction_spec
        primitive=spec['scripts'][0][0]['mission']
        scene=Scene.from_dict(spec['instruction_scenes'][0])
        clip_task=Task(primitive,Cell.parse('a1.b1.c2.d2'),dict(spec,text=None,primitive_clip=True),scene)
        clip=materialize_instruction(clip_task)
        return Instruction(videos=clip.videos,text=spec['text'],c=task.cell.c,
            meta=dict(clip.meta,benchmark='vif-multi-modal',primitive_side=primitive['sides'][0],
                      primitive_mission=primitive))
    if task.cell.c=='c1_text':
        text_key = "technical_text" if language == "technical" else "text"
        return Instruction(text=task.instruction_spec[text_key],c=task.cell.c)
    from vifbench.families.pour_manner.env import PourMannerEnv
    from vifbench.families.pour_manner.oracle import PourMannerOracle
    from .visibility import result_witnesses,backdrop_check
    from vifbench.core.oracle import OracleIncompletableError
    scene=Scene.from_dict(task.instruction_spec['instruction_scenes'][0])
    env=PourMannerEnv()
    frames=[];states=[]
    try:
        env.reset(scene)
        frames.append(env.render());states.append(env.integration_state())
        def capture(timestamp,image):
            frames.append(np.asarray(image).copy());states.append(env.integration_state())
        env.set_frame_callback(capture)
        trace=PourMannerOracle().run(env,task)
        result=evaluate(trace,task.mission)
        if not result.success:
            from vifbench.core.oracle import OracleIncompletableError
            raise OracleIncompletableError(f'pour video oracle failed: {result.details}')
        readability=result_witnesses(env.model,states,trace,task.mission)
        backdrop=backdrop_check(env.model,env.data)
        replay=None
        if not task.instruction_spec.get('primitive_clip',False):
            from .replay_guard import instruction_replay
            replay=instruction_replay(task.test_scene,task.instruction_spec['sibling_missions'],trace['actions'])
            if not replay['pass_']:raise OracleIncompletableError(f'instruction replay fulfills a sibling: {replay}')
        if not readability['pass_'] or not backdrop['pass_']:
            raise OracleIncompletableError(f'pour clip admission failed: {readability}, {backdrop}')
    finally:env.close()
    return Instruction(videos=[np.stack(frames)],text=task.instruction_spec['text'],
                       c=task.cell.c,meta={'fps':20.,'family':'pour_manner','readability':readability,'backdrop':backdrop,'instruction_replay':replay})


def materialize_multimodal_instruction(mission,seed):
    """Render one neutral primitive and compose it with recipient text.

    The single primitive has one side, so this entry accepts missions with one
    common side; mixed-side full-video missions use the ordinary materializer.
    Normal CLI generation uses the separate, certified c4a allocation.
    """
    from vifbench.core.instruction import Instruction
    g=PourMannerGenerator(Cell.parse('a1.b1.c2.d2'))
    spec=g.multimodal_spec(mission,seed)
    scene=Scene.from_dict(spec['instruction_scenes'][0])
    return materialize_instruction(Task(mission,Cell.parse('a1.b1.c4a.d2'),spec,scene))


def generate_training_case(seed,cell='a1.b1.c2.d2',**kwargs):
    if kwargs.pop('split','train')!='train':raise ValueError('training sampler requires train split')
    return generate_test_case(seed,cell,split='train',**kwargs)

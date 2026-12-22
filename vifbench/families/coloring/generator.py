"""Seeded result missions (hard: four regions; easy: one or two) and three exclusive siblings."""
from dataclasses import dataclass
import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task,TestCase,shuffle_tasks
from vifbench.envs.tabletop_camera import fixed_tabletop_camera
from .catalog import PALETTES,regions,touch_point,region_at
from .split import split_mode,level_mode,case_goals,assert_training_safe,SEED_RANGES
from .text import ordinary_text,technical_text

DEFAULT_CELL='a1.b1.c2.d10'
DEMO_FPS=20
# 27 completed touch-activation calibration traces: p95=887.5 controls.
# Freeze max(300, ceil(3*p95)) before formal qualification; see speed_budget_final.json.
STEP_BUDGET=1455
BUDGET_CALIBRATED=True
# Easy level: its own fixed budget, max(300, ceil(3*p95))
# over 686 successful easy test-scene oracle runs (all five splits, 50 cases
# each, validation 30; p95 = 287.75 controls).
EASY_STEP_BUDGET=864
EASY_BUDGET_CALIBRATED=True


def step_budget(level='hard'):
    """(controls, calibrated) for a level; the hard level is unchanged."""
    if level_mode(level)=='easy':
        return EASY_STEP_BUDGET,EASY_BUDGET_CALIBRATED
    return STEP_BUDGET,BUDGET_CALIBRATED

def make_scene(seed,picture,palette,slot_shades,*,instruction=False):
    rng=np.random.default_rng(seed)
    page=[round(float(x),6) for x in np.array([.09,.065])+rng.uniform([-.012,-.012],[.012,.012])]
    holder=[round(float(x),6) for x in rng.uniform([-.006,-.006],[.006,.006])]
    camera=fixed_tabletop_camera()
    # Keep the 330 mm layout, fixed angles and 45 degree lens; frame the full jittered page.
    camera['pos']=(np.array(camera['pos'])+[.040,.025,.025]).tolist()
    camera['frame_pos']=(np.array(camera['frame_pos'])+[.040,.025,.025]).tolist()
    camera['framing']='coloring_330mm_v1'
    return Scene(seed=seed,parts=[({'kind':'ColoringRegion','id':r},{'xy':page,'yaw':0.}) for r in regions(picture)],camera=camera,
        table={'family':'coloring','mission_type':'color_regions','size':[.30,.24,.008], 'material':'oak',
               'start_marker_visible':False,'picture':picture,'palette':palette,'slot_shades':list(slot_shades),
               'page_xy':page,'holder_xy':holder,'page_yaw':0.,'holder_yaw':0.,'instruction':instruction})


def coordinate_copy_results(case):
    """Idealized copied slot/touch coordinates must fulfil no sibling.

    This is a construction check. Actual public action replay is a separate
    physical gate, because moved holders can also prevent the copied grasp.
    """
    results=[]
    for task in case.tasks:
        scene=case.instruction_scenes[task.instruction_spec['instruction_scene_index']]
        result={r:None for r in regions(task.mission['picture'])}
        for region,shade in sorted(task.mission['assignments'].items()):
            slot=scene.table['slot_shades'].index(shade)
            copied_shade=case.test_scene.table['slot_shades'][slot]
            copied_region=region_at(task.mission['picture'],case.test_scene.table['page_xy'],touch_point(scene,region)[:2])
            if copied_region is not None:result[copied_region]=copied_shade
        results.append(result)
    return results

@dataclass
class ColoringGenerator:
    cell: Cell=Cell.parse(DEFAULT_CELL)
    profile: str|None=None
    def __post_init__(self):
        if self.cell.a!='a1_co' or self.cell.b!='b1_transport' or self.cell.d!='d10_product_state' or self.cell.c not in ('c1_text','c2_video','c3_redundant'):
            raise ValueError('coloring supports Panda transport result missions (a1.b1.c1/c2/c3.d10)')
        if self.profile is not None:level_mode(self.profile)
    def sample_test_case(self,rng):
        mode=split_mode();lo,hi=SEED_RANGES[mode]
        return generate_test_case(int(rng.integers(lo,hi)),self.cell,split=mode,profile=self.profile)


def generate_test_case(seed,cell=DEFAULT_CELL,*,split=None,profile=None):
    cell=Cell.parse(cell) if isinstance(cell,str) else cell
    ColoringGenerator(cell)
    mode=split_mode(split)
    level=level_mode(profile)
    if level=='easy':
        return _generate_easy(seed,cell,mode)
    picture,palette,goals=case_goals(seed,mode)
    goals=[dict(goal) for goal in goals]
    rng=np.random.default_rng(seed)
    shades=np.array(PALETTES[palette])
    test_order=rng.permutation(shades)
    test=make_scene(seed,picture,palette,test_order)
    test.table['split']=mode
    instructions=[]
    for i in range(3):
        # A derangement means copying a holder slot always picks another shade.
        while True:
            order=rng.permutation(shades)
            if np.all(order!=test_order): break
        instructions.append(make_scene(200000+seed*3+i,picture,palette,order,instruction=True))
        instructions[-1].table['split']=mode
    tasks=[]
    for i,assignment in enumerate(goals):
        if mode=='train':
            assert_training_safe(test,assignment)
            for scene in instructions: assert_training_safe(scene,assignment)
        mission={'family':'coloring','mission_type':'color_regions','classification':'result','picture':picture,
                 'selection':sorted(assignment),'assignments':assignment,'step_budget':STEP_BUDGET}
        spec={'instruction_scenes':[s.to_dict() for s in instructions], 'instruction_scene_index':i,
              'scripts':[[{'kind':'color_region','region':r,'shade':s} for r,s in sorted(assignment.items())] for _ in instructions],
              'text':None if cell.c=='c2_video' else ordinary_text(assignment),
              'ordinary_text':ordinary_text(assignment),'technical_text':technical_text(test,assignment),
              'ordinary_language_best_effort':True,'split':mode,'fps':DEMO_FPS}
        tasks.append(Task(mission,cell,spec,test))
    case=TestCase(test,shuffle_tasks(rng,tasks),instructions,('selection','assignments'))
    case.validate()
    for copied in coordinate_copy_results(case):
        if any(all(copied[r]==t.mission['assignments'].get(r) for r in copied) for t in case.tasks):
            raise RuntimeError('copied instruction coordinates fulfil a sibling')
    return case


def _generate_easy(seed,cell,mode):
    """Easy level: the hard construction with 1-2 region goals and level tags.

    Scenes and missions carry ``level: 'easy'`` (absent at the hard level), so
    their uids never collide with the hard level's. If copied instruction
    coordinates would fulfil a sibling, the instruction slot orders are redrawn
    from the same seeded stream (deterministic).
    """
    picture,palette,goals=case_goals(seed,mode,'easy')
    goals=[dict(goal) for goal in goals]
    budget,_=step_budget('easy')
    rng=np.random.default_rng(seed)
    shades=np.array(PALETTES[palette])
    test_order=rng.permutation(shades)
    test=make_scene(seed,picture,palette,test_order)
    test.table['split']=mode;test.table['level']='easy'
    for attempt in range(64):
        instructions=[]
        for i in range(3):
            while True:
                order=rng.permutation(shades)
                if np.all(order!=test_order): break
            instructions.append(make_scene(200000+seed*3+i,picture,palette,order,instruction=True))
            instructions[-1].table['split']=mode;instructions[-1].table['level']='easy'
        tasks=[]
        for i,assignment in enumerate(goals):
            if mode=='train':
                assert_training_safe(test,assignment)
                for scene in instructions: assert_training_safe(scene,assignment)
            mission={'family':'coloring','mission_type':'color_regions','classification':'result','picture':picture,
                     'selection':sorted(assignment),'assignments':assignment,'step_budget':budget,'level':'easy'}
            spec={'instruction_scenes':[s.to_dict() for s in instructions], 'instruction_scene_index':i,
                  'scripts':[[{'kind':'color_region','region':r,'shade':s} for r,s in sorted(assignment.items())] for _ in instructions],
                  'text':None if cell.c=='c2_video' else ordinary_text(assignment),
                  'ordinary_text':ordinary_text(assignment),'technical_text':technical_text(test,assignment),
                  'ordinary_language_best_effort':True,'split':mode,'fps':DEMO_FPS,'level':'easy'}
            tasks.append(Task(mission,cell,spec,test))
        case=TestCase(test,shuffle_tasks(rng,tasks),instructions,('selection','assignments'))
        case.validate()
        if not any(any(all(copied[r]==t.mission['assignments'].get(r) for r in copied) for t in case.tasks)
                   for copied in coordinate_copy_results(case)):
            return case
    raise RuntimeError('copied instruction coordinates fulfil a sibling')


def materialize_instruction(task,render=True,*,goal_image_only=False,supersample=1,language="ordinary"):
    from vifbench.core.instruction import Instruction
    if language not in ("ordinary","technical"):
        raise ValueError('language must be ordinary or technical')
    if language=='technical' and task.cell.c!='c1_text':
        raise ValueError('technical language is a separate c1 instruction channel')
    index=task.instruction_spec['instruction_scene_index']
    scene=Scene.from_dict(task.instruction_spec['instruction_scenes'][index])
    frames=[]
    if task.cell.c!='c1_text':
        from .env import ColoringEnv
        from .oracle import ColoringOracle
        if not render:
            return Instruction(videos=[np.zeros((1,1,1,3),dtype=np.uint8)],text=task.instruction_spec['text'],c=task.cell.c,
                               meta={'needs_render':True,'fps':DEMO_FPS})
        env=ColoringEnv()
        readability=None
        try:
            env.reset(scene)
            frames.append(env.render())
            from .visual import ClipReadability
            monitor=ClipReadability(env,task)
            def capture(time,frame):
                frames.append(frame.copy())
                monitor.observe(env,len(frames)-1,frame)
            env.set_frame_callback(capture)
            ColoringOracle().execute(env,task)
            from .evaluator import ColoringEvaluator
            if not ColoringEvaluator().score(env.trajectory,env.state(),task).success:
                raise RuntimeError('coloring instruction oracle did not fulfil the mission')
            readability=monitor.finish(env)
            if not readability['passes']:
                raise RuntimeError(f'coloring instruction is not readable at 224 px: {readability}')
        finally:env.close()
    images=[]
    videos=[] if not frames else [np.array([frames[-1]] if goal_image_only else frames)]
    text=task.instruction_spec['technical_text' if language=='technical' else 'text']
    return Instruction(videos=videos,images=images,text=text,c=task.cell.c,
        meta={'fps':DEMO_FPS,'instruction_scene_uids':[scene.uid],'readability':readability if frames else None,
              'ordinary_language_best_effort':True,
              'render_backend':'egl' if __import__('os').environ.get('MUJOCO_GL')=='egl' else 'osmesa'})

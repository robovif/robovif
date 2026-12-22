"""Seeded square-to-table boards, rearranged runes, and exclusive route siblings."""
from dataclasses import dataclass
import os
import numpy as np
from vifbench.core.axes import Cell
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task,TestCase
from vifbench.core.oracle import OracleIncompletableError,PhysicalActionIncompletableError
from .camera import board_camera
from .split import split_mode,case_row,SEED_RANGES,assert_training_safe,copied_route
from .path import TEMPLATES
from .text import ordinary_text,technical_text,multimodal_text

DEFAULT_CELL='a1.b1.c2.d5'
DEMO_FPS=20
BUDGET_CALIBRATED = True  # circling and multimodal: 3 x p95 of the spline planner's passing rollouts (587 and 790; refused cases excluded); route unchanged
STEP_BUDGETS = {"circling": 2711, "route": 708, "repeat_primitive": 2987}

class InstructionAdmissionError(OracleIncompletableError):
    """The physical demonstration or its measured visibility is inadmissible."""

def make_scene(seed,inventory,template,*,positions=None,instruction=False,mission_type="circling",missions=None,draw=0):
    """``missions``: keep their end targets away from the holder; ``draw``: a redraw of the same seed."""
    from .layout_redraw import draw_rng,ends_clear
    rng=draw_rng(seed,draw)
    if positions is None:
        if mission_type=='route':
            from .route_topo import arrangement
            positions=arrangement(len(inventory),template)
        else:
            from .templates import arrangement
            positions=np.array(list(arrangement(len(inventory),template).values()))
        positions+=rng.uniform(-.002,.002,positions.shape)
        slots=positions
        for _ in range(1000):
            positions=slots[rng.permutation(len(inventory))]
            if missions is None or ends_clear(dict(zip(inventory,positions)),missions):break
        else:raise ValueError('no layout keeps every end target away from the holder')
    if mission_type!='route':
        from .loop_lights import DISK_RADIUS_M
        p=np.asarray(positions);gaps=np.linalg.norm(p[:,None]-p[None],axis=2)[np.triu_indices(len(p),1)]
        if gaps.min()<2*DISK_RADIUS_M:raise ValueError(f'stones {gaps.min()*1000:.1f} mm apart: their turn disks would overlap')
    return Scene(seed=seed,camera=board_camera(mission_type),parts=[
        ({'kind':'RuneStone','id':str(i)},{'xy':np.round(p,7).tolist(),'yaw':0.}) for i,p in zip(inventory,positions)],
        table={'family':'wandwork','mission_type':mission_type,'size':[.30,.25,.008],
               'material':'oak','start_marker_visible':False,'holder_protocol':'opposite_ends_brass_to_ceramic.v2' if mission_type=='route' else 'single.v1','board_angle_deg':45.,'board_yaw':0.,
               'template':template,'instruction':instruction,'render_style':'cozy'})

@dataclass
class WandworkGenerator:
    cell: Cell=Cell.parse(DEFAULT_CELL)
    mission_type: str | None=None
    def __post_init__(self):
        self.mission_type=self.mission_type or os.environ.get('VIF_WANDWORK_MISSION_TYPE','circling')
        if self.mission_type not in ('circling','route'):raise ValueError('unknown wandwork mission type')
        if isinstance(self.cell,str):self.cell=Cell.parse(self.cell)
        if self.mission_type=='route' and self.cell.c=='c4a_additive':raise ValueError('multimodal wandwork uses circling')
        if (self.cell.a!='a1_co' or self.cell.b!='b1_transport' or self.cell.d!='d5_topology' or
            self.cell.c not in ('c1_text','c2_video','c3_redundant','c4a_additive')):
            raise ValueError('wandwork supports a1.b1.c1/c2/c3/c4a.d5')
    def sample_test_case(self,rng):
        mode=split_mode();lo,hi=SEED_RANGES[mode]
        return generate_test_case(int(rng.integers(lo,hi)),self.cell,split=mode,mission_type=self.mission_type)

def generate_test_case(seed,cell=DEFAULT_CELL,*,split=None,mission_type=None,draw=None):
    """``draw``: force a layout draw; by default circling and multimodal use the committed one."""
    cell=Cell.parse(cell) if isinstance(cell,str) else cell
    mission_type=mission_type or os.environ.get('VIF_WANDWORK_MISSION_TYPE','circling')
    if mission_type not in ('circling','route'):raise ValueError('unknown wandwork mission type')
    if cell.c=='c4a_additive' and mission_type!='circling':raise ValueError('multimodal wandwork uses circling')
    WandworkGenerator(cell,mission_type)
    mode=split_mode(split);row=case_row(seed,mode,mission_type)
    if cell.c=='c4a_additive':return generate_multimodal_test_case(seed,cell,split=mode,draw=draw)
    from .layout_redraw import draw_rng,ends_clear,recorded_draw
    circling=mission_type!='route';planned=True
    if circling and draw is None:draw,planned=recorded_draw('circling',mode,seed)
    draw=int(draw or 0);rng=draw_rng(seed,draw)
    test=make_scene(seed,row['inventory'],row['template'],mission_type=mission_type,
                    missions=row['missions'] if circling else None,draw=draw)
    test.table['split']=mode
    if circling:_record_draw(test,draw,planned)
    positions=np.array([p['xy'] for _,p in test.parts])
    scenes=[]
    for j in range(3):
        for attempt in range(1000):
            order=rng.permutation(len(positions))
            distance=.060 if mission_type=='route' else .10
            if (np.all(order!=np.arange(len(positions))) and np.min(np.linalg.norm(positions[order]-positions,axis=1))>distance
                    and copied_route(row['missions'][j],row['inventory'],order) not in row['missions']
                    and (not circling or ends_clear(dict(zip(row['inventory'],positions[order])),[row['missions'][j]]))):break
        else:raise RuntimeError('no sufficiently displaced rune derangement')
        own_seed=1000000+10*seed+j
        shifted=positions[order]+rng.uniform(-.001,.001,positions.shape)
        scene=make_scene(own_seed,row['inventory'],row['template'],positions=shifted,instruction=True,mission_type=mission_type)
        scene.table['split']=mode;scenes.append(scene)
    tasks=[]
    missions=list(row['missions'])
    for j,route in enumerate(missions):
        if mode=='train':
            assert_training_safe(test,route,mission_type=mission_type)
            assert_training_safe(scenes[j],route,mission_type=mission_type)
        mission={'family':'wandwork','mission_type':mission_type,
                 'protocol':'wandwork.two_types.v2','classification':'process','dynamics':'unknown','selection':sorted(i for i,_ in route),
                 'route':[list(x) for x in route],'step_budget':STEP_BUDGETS[mission_type]}
        if mission_type=='route':mission['protocol']='wandwork.path_topology.v1'
        text=ordinary_text(route,mission_type)
        spec={'instruction_scenes':[scenes[j].to_dict()],'instruction_scene_index':0,
              'scripts':[[{'kind':mission_type,'route':[list(x) for x in route]}]],
              'text':None if cell.c=='c2_video' else text,'ordinary_text':ordinary_text(route,mission_type),
              'technical_text':technical_text(test,route,mission_type),'split':mode,'fps':DEMO_FPS,
              'ordinary_language_best_effort':True}
        tasks.append(Task(mission,cell,spec,test))
    order=rng.permutation(3)
    tasks=[tasks[int(j)] for j in order];scenes=[scenes[int(j)] for j in order]
    # TestCase validates the one independently rearranged instruction scene per
    # sibling as well as the common test scene and common selected stone set.
    case=TestCase(test,tasks,scenes,('route',))
    case.validate()
    return case

def _record_draw(scene,draw,planned):
    scene.table['layout_redraws']=int(draw)
    if not planned:scene.table['layout_unplannable']=True

def generate_multimodal_test_case(seed,cell='a1.b1.c4a.d5',*,split=None,draw=None):
    """Product: two demonstrated primitives x two textual stone orders.

    K=4 is confined to this side benchmark: neither channel alone identifies
    the task. Vif-full retains K=3. Repeating a circle on 3–6 stones is allowed
    here. Circling supports zero, one, or two full loops at each recipient.
    """
    from .split import multimodal_allocation
    cell=Cell.parse(cell) if isinstance(cell,str) else cell
    if cell.c!='c4a_additive':raise ValueError('multimodal cases require c4a')
    mode=split_mode(split);case_row(seed,mode)
    lo,_=SEED_RANGES[mode];row=multimodal_allocation()[mode][seed-lo]
    template=('held_' if mode=='heldout_scene' else 'train_')+str(seed%6)
    from .layout_redraw import draw_rng,ends_clear,recorded_draw
    planned=True
    if draw is None:draw,planned=recorded_draw('multimodal',mode,seed)
    draw=int(draw or 0);inventory=row['inventory']
    missions=[tuple((i,a) for i in order) for a in row['actions'] for order in row['orders']]
    test=make_scene(seed,inventory,template,missions=missions,draw=draw)
    test.table['split']=mode;_record_draw(test,draw,planned)
    positions=np.array([p['xy'] for _,p in test.parts]);rng=draw_rng(seed,draw)
    # The instruction demonstrates the primitive on the first inventory stone alone.
    primitive=[((inventory[0],row['actions'][0]),)]
    for _ in range(1000):
        order=rng.permutation(len(positions))
        if (np.min(np.linalg.norm(positions[order]-positions,axis=1))>.10
                and ends_clear(dict(zip(inventory,positions[order])),primitive)):break
    else:raise RuntimeError('multimodal instruction derangement exhausted')
    instruction=make_scene(1000000+10*seed,row['inventory'],template,positions=positions[order],instruction=True)
    instruction.table['split']=mode
    tasks=[_multimodal_task(test,instruction,cell,mode,order,action)
           for action in row['actions'] for order in row['orders']]
    if mode=='train':
        for task in tasks:
            assert_training_safe(test,task.mission['route'],primitive=True)
            assert_training_safe(instruction,task.mission['route'],primitive=True)
    tasks=[tasks[int(i)] for i in rng.permutation(4)]
    case=TestCase(test,tasks,[instruction],('route',));case.validate()
    return case

def _multimodal_task(scene,instruction,cell,mode,order,action):
    from vifbench.core.c4a import split_record
    route=tuple((i,action) for i in order)
    mission={'family':'wandwork','mission_type':'repeat_primitive','protocol':'wandwork.two_types.v2','classification':'process','dynamics':'unknown',
             'selection':sorted(order),'route':[list(x) for x in route],'step_budget':STEP_BUDGETS['repeat_primitive']}
    text=multimodal_text(route)
    spec={'instruction_scenes':[instruction.to_dict()],'scripts':[[{'kind':'demonstrate_primitive','action':action}]],
          'primitive_action':action,'text':text,'ordinary_text':text,'technical_text':technical_text(scene,route),
          'split':mode,'fps':20,'ordinary_language_best_effort':True,
          'c4a':split_record(video_factor='primitive_action',text_factor='ordered_runes',video_value=action,text_value=list(order))}
    return Task(mission,cell,spec,scene)

def c4a_certificate(case):
    from vifbench.core.c4a import certify_text_video
    def decode(case,task):return task.instruction_spec['scripts'][0][0]['action']
    def bank(case):
        orders={tuple(i for i,_ in t.mission['route']) for t in case.tasks}
        return [(list(o),multimodal_text([(i,'A') for i in o])) for o in sorted(orders)]
    def compose(case,action,order):return {'route':[[i,action] for i in order]}
    return certify_text_video(case,decode_video=decode,text_bank=bank,compose=compose)

def materialize_instruction(task,render=True,*,language='ordinary',goal_image_only=False):
    from vifbench.core.instruction import Instruction
    if language not in ('ordinary','technical'):raise ValueError('invalid language')
    if language=='technical' and task.cell.c!='c1_text':raise ValueError('technical instructions require c1')
    scene=Scene.from_dict(task.instruction_spec['instruction_scenes'][0])
    frames=[];readability=None;native_binding=None
    if task.cell.c!='c1_text':
        if not render:raise ValueError('video instructions require rendering; no placeholder video is admitted')
        from .env import WandworkEnv
        from .oracle import WandworkOracle
        env=WandworkEnv()
        monitor=None
        try:
            env.reset(scene);frames.append(env.render())
            from .visual import ClipReadability
            identities=([scene.parts[0][0]['id']] if task.cell.c=='c4a_additive' else task.mission['selection'])
            monitor=ClipReadability(env,identities,require_crystal=task.cell.c!='c4a_additive')
            monitor.observe(env,0,frames[0])
            def capture(time,image):
                frames.append(image.copy());monitor.observe(env,len(frames)-1,image)
            env.set_frame_callback(capture)
            if task.cell.c=='c4a_additive':
                WandworkOracle().demonstrate_primitive(env,task.instruction_spec['primitive_action'])
            else:
                WandworkOracle().execute(env,task)
                from .evaluator import WandworkEvaluator
                from dataclasses import replace
                if not WandworkEvaluator().score(env.trajectory,env.state(),replace(task,test_scene=scene)).success:
                    raise InstructionAdmissionError('instruction oracle failed')
            readability=monitor.finish()
            if not readability['passes']:raise InstructionAdmissionError(f'instruction is not readable at 224 pixels: {readability}')
            from .visual import gl_context_binding
            native_binding={'model_xml_sha256':env.model_xml_sha256,'model_asset_sha256':env.asset_bindings,
                'controls':len(env.trajectory.actions),'native_samples':len(env.trajectory.tool_extra['wandwork_native']),
                'final_state':env.state(),'gl_context':gl_context_binding(env._renderer)}
        except (OracleIncompletableError,PhysicalActionIncompletableError) as error:
            if isinstance(error,InstructionAdmissionError):raise
            raise InstructionAdmissionError(str(error)) from error
        finally:
            if monitor is not None:monitor.close()
            env.close()
    text=task.instruction_spec['technical_text' if language=='technical' else 'text']
    return Instruction(videos=[np.asarray([frames[-1]] if goal_image_only else frames)] if frames else [],text=text,
                       c=task.cell.c,meta={'fps':20,'ordinary_language_best_effort':True,'instruction_scene_uids':[scene.uid],
                                         'readability':readability,'native_binding':native_binding})

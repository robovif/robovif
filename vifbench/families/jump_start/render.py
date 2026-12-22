"""Production public instructions: physical executions, one EGL render path."""
import numpy as np
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene

FPS = 20


def materialize_instruction(task, render=True, *, render_video=None, goal_image_only=False):
    from .environment import JumpStartEnv
    from .oracle import JumpStartOracle
    from .evaluator import JumpStartEvaluator
    if render_video is not None:
        render = render_video
    videos = []
    if task.cell.c != 'c1_text':
        if not render:
            raise ValueError('jump_start video instructions require a physical execution')
        env = JumpStartEnv(record=True)
        try:
            env.reset(Scene.from_dict(task.instruction_spec['instruction_scenes'][0]))
            JumpStartOracle().run(env, task)
            if not JumpStartEvaluator().score(env.trajectory, task).success:
                raise RuntimeError('production instruction failed its judge')
            states = [env.initial_physics]+env.states
            frames = [env._render_state(env.model, state) for state in (states[-1:] if goal_image_only else states)]
            videos = [np.stack(frames)]
        finally:
            env.close()
    return Instruction(videos=videos, text=task.instruction_spec['text'] if task.cell.c != 'c2_video' else None,
                       meta=dict(demo_fps=FPS, needs_render=False), c=task.cell.c)

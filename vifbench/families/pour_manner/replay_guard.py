"""Physical instruction-action replay against the rearranged test scene."""
from vifbench.core.oracle import OracleIncompletableError
from .env import PourMannerEnv
from .evaluator import evaluate


def instruction_replay(test_scene,missions,actions):
    env=PourMannerEnv();error=None
    try:
        env.reset(test_scene)
        try:
            for action in actions:env.step({'osc':action})
        except OracleIncompletableError as caught:
            error=dict(type=type(caught).__name__,message=str(caught))
        scores=[evaluate(env.trace(),m) for m in missions]
        return dict(pass_=not any(s.success for s in scores),cross_score=[s.success for s in scores],
                    error=error,control_steps=len(env.actions),
                    maximum_visual_depth_m=env.maximum_visual_depth_m)
    finally:env.close()

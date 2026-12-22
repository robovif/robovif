"""Symmetric jump-start with physical spring clamps."""
from .generator import JumpStartGenerator, generate_test_case
from .evaluator import JumpStartEvaluator, Evaluation

__all__ = ['JumpStartGenerator', 'JumpStartEvaluator', 'JumpStartOracle',
           'generate_test_case', 'oracle_rollout', 'materialize_instruction', 'Evaluation']


def materialize_instruction(task, render=True, *, render_video=None, goal_image_only=False):
    from .render import materialize_instruction as materialize
    return materialize(task, render, render_video=render_video, goal_image_only=goal_image_only)


def __getattr__(name):
    if name in ('JumpStartOracle', 'oracle_rollout'):
        from . import oracle
        return getattr(oracle, name)
    raise AttributeError(name)

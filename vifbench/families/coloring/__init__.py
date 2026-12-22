"""Coloring: a marker-tip contact gives a whole region its shade."""
from .generator import ColoringGenerator,generate_test_case
from .evaluator import ColoringEvaluator

__all__=['ColoringGenerator','generate_test_case','ColoringEvaluator','ColoringOracle','ColoringEnv','materialize_instruction']
from .generator import materialize_instruction


def __getattr__(name):
    if name=='ColoringOracle':
        from .oracle import ColoringOracle
        return ColoringOracle
    if name=='ColoringEnv':
        from .env import ColoringEnv
        return ColoringEnv
    raise AttributeError(name)

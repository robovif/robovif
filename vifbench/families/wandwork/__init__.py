"""Wandwork: projected route topology and contact-held wand manipulation."""
from .generator import WandworkGenerator, generate_test_case, materialize_instruction, c4a_certificate
from .evaluator import WandworkEvaluator

__all__=['WandworkGenerator','generate_test_case','materialize_instruction',
         'WandworkEvaluator','WandworkEnv','WandworkOracle']

def __getattr__(name):
    if name=='WandworkEnv':
        from .env import WandworkEnv
        return WandworkEnv
    if name=='WandworkOracle':
        from .oracle import WandworkOracle
        return WandworkOracle
    raise AttributeError(name)

"""Tea pouring: a Process / Sequence family."""
from .generator import PourMannerGenerator, generate_test_case, materialize_instruction, materialize_multimodal_instruction
from .evaluator import PourMannerEvaluator, evaluate
from .multimodal import c4a_certificate


def __getattr__(name):
    if name == 'PourMannerOracle':
        from .oracle import PourMannerOracle
        return PourMannerOracle
    raise AttributeError(name)


def make_oracle():
    from .oracle import PourMannerOracle
    return PourMannerOracle()

"""Top-labelled wooden crates on named train cars."""
from .generator import TrainCargoGenerator, generate_test_case, materialize_instruction
from .evaluator import TrainCargoEvaluator
from .oracle import TrainCargoOracle, oracle_rollout
from .design import MISSION_TYPES

DEFAULT_END_EFFECTOR = "gripper"
__all__ = ["TrainCargoGenerator", "TrainCargoEvaluator", "TrainCargoOracle",
           "generate_test_case", "materialize_instruction", "oracle_rollout",
           "MISSION_TYPES", "DEFAULT_END_EFFECTOR"]

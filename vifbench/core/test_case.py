from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any

from .axes import Cell
from .scene import Scene, canonical_json, canonicalize


def _selection(mission: dict[str, Any]) -> list[str]:
    value = mission.get("selection")
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise ValueError("task mission requires a non-empty string-list selection")
    if len(value) != len(set(value)):
        raise ValueError("selection must be a set represented without duplicates")
    return value


def _scenes_from_spec(spec: dict[str, Any]) -> list[Scene] | None:
    raw = spec.get("instruction_scenes")
    if raw is None and "instruction_scene" in spec:
        raw = [spec["instruction_scene"]]
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError("instruction_scenes must be a non-empty list")
    return [value if isinstance(value, Scene) else Scene.from_dict(value) for value in raw]


@dataclass
class Task:
    mission: dict[str, Any]
    cell: Cell
    instruction_spec: dict[str, Any]
    test_scene: Scene | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mission, dict) or not isinstance(self.instruction_spec, dict):
            raise TypeError("mission and instruction_spec must be dictionaries")
        self.mission = canonicalize(self.mission, "mission")
        self.instruction_spec = canonicalize(self.instruction_spec, "instruction_spec")

    def to_dict(self) -> dict[str, Any]:
        result = {
            "mission": copy.deepcopy(self.mission),
            "cell": self.cell.to_dict(),
            "instruction_spec": copy.deepcopy(self.instruction_spec),
        }
        if self.test_scene is not None:
            result["test_scene"] = self.test_scene.to_dict()
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Task:
        scene = value.get("test_scene")
        return cls(
            mission=value["mission"],
            cell=Cell.from_dict(value["cell"]),
            instruction_spec=value["instruction_spec"],
            test_scene=Scene.from_dict(scene) if scene is not None else None,
        )


@dataclass
class TestCase:
    __test__ = False

    test_scene: Scene
    tasks: list[Task]
    instruction_scenes: list[Scene] = field(default_factory=list)
    varying_mission_keys: tuple[str, ...] = ("order",)
    independent_instruction_scenes: bool = False

    def __post_init__(self) -> None:
        if type(self.independent_instruction_scenes) is not bool:
            raise TypeError("independent_instruction_scenes must be bool")
        if not self.instruction_scenes and self.tasks:
            self.instruction_scenes = _scenes_from_spec(self.tasks[0].instruction_spec) or []
        self.instruction_scenes = [
            scene if isinstance(scene, Scene) else Scene.from_dict(scene)
            for scene in self.instruction_scenes
        ]
        self.varying_mission_keys = tuple(self.varying_mission_keys)
        for task in self.tasks:
            if task.test_scene is None:
                task.test_scene = self.test_scene

    @property
    def k(self) -> int:
        return len(self.tasks)

    @property
    def uid(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:16]

    def validate(self) -> None:
        jump_easy = (len(self.tasks) == 2 and all(
            task.mission.get("family") == "jump_start" and task.mission.get("mission_type") == "easy"
            for task in self.tasks) and {(task.mission.get("flat"), task.mission.get("donor"))
                                       for task in self.tasks} == {(0, 1), (1, 0)})
        if len(self.tasks) < 3 and not jump_easy:
            raise ValueError("test cases require K >= 3")
        if not self.varying_mission_keys or len(set(self.varying_mission_keys)) != len(self.varying_mission_keys):
            raise ValueError("varying_mission_keys must be non-empty and unique")
        test_scene_json = self.test_scene.canonical_json()
        scene_part_ids = set(self.test_scene.part_ids())
        reference_cell = self.tasks[0].cell
        reference_keys = set(self.tasks[0].mission)
        if not set(self.varying_mission_keys).issubset(reference_keys):
            raise ValueError("every varying_mission_key must be present in mission")
        fixed_mission_keys = reference_keys.difference(self.varying_mission_keys)
        reference_fixed_mission = canonical_json(
            {key: self.tasks[0].mission[key] for key in sorted(fixed_mission_keys)}
        )
        reference_selection = set(_selection(self.tasks[0].mission))
        if not reference_selection.issubset(scene_part_ids):
            raise ValueError("selection must be a subset of test-scene parts")
        selection_values: list[str] = []
        varying_mission_values: list[str] = []
        expected_video_instruction = [scene.canonical_json() for scene in self.instruction_scenes]
        if not expected_video_instruction:
            raise ValueError("test case requires at least one shared instruction scene")

        independent_scene_sets: set[tuple[str, ...]] = set()
        for task_index, task in enumerate(self.tasks):
            if (
                task.test_scene is None
                or task.test_scene.canonical_json() != test_scene_json
            ):
                raise ValueError("tasks must share one byte-identical test scene")
            if task.cell != reference_cell:
                raise ValueError("tasks must share one cell")
            if set(task.mission) != reference_keys:
                raise ValueError("tasks must use identical mission keys")
            task_selection = set(_selection(task.mission))
            if not task_selection.issubset(scene_part_ids):
                raise ValueError("selection must be a subset of test-scene parts")
            if (
                "selection" not in self.varying_mission_keys
                and task_selection != reference_selection
            ):
                raise ValueError("tasks must share the selected part set")
            selection_values.append(canonical_json(sorted(task_selection)))
            candidate_fixed_mission = canonical_json(
                {key: task.mission[key] for key in sorted(fixed_mission_keys)}
            )
            if candidate_fixed_mission != reference_fixed_mission:
                raise ValueError("mission may vary on declared varying_mission_keys only")
            varying_mission_values.append(
                canonical_json({key: task.mission[key] for key in sorted(self.varying_mission_keys)})
            )
            task_video_instruction = _scenes_from_spec(task.instruction_spec)
            if task_video_instruction is None:
                raise ValueError("every task instruction requires instruction scenes")
            candidate_video_instruction = [scene.canonical_json() for scene in task_video_instruction]
            if self.independent_instruction_scenes:
                identity = tuple(candidate_video_instruction)
                if test_scene_json in identity or identity in independent_scene_sets:
                    raise ValueError("independent instruction scenes must differ from the test and siblings")
                independent_scene_sets.add(identity)
            own_scene = (len(self.instruction_scenes) == self.k
                         and candidate_video_instruction == [expected_video_instruction[task_index]])
            if (not self.independent_instruction_scenes
                    and candidate_video_instruction != expected_video_instruction and not own_scene):
                raise ValueError("instruction scenes must match shared clips or the task’s own scene")
            scripts = task.instruction_spec.get("scripts")
            if not isinstance(scripts, list) or not scripts:
                raise ValueError(
                    "every task instruction requires a non-empty scripts list"
                )
            if len(scripts) != len(task_video_instruction):
                raise ValueError(
                    "instruction script count must equal instruction scene count"
                )
        if len(set(varying_mission_values)) != len(varying_mission_values):
            raise ValueError("task mission values must be pairwise distinct on varying_mission_keys")
        if (
            "selection" in self.varying_mission_keys
            and len(set(selection_values)) != len(selection_values)
        ):
            raise ValueError(
                "task selections must be pairwise distinct when selection is a varying_mission_key"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_scene": self.test_scene.to_dict(),
            "instruction_scenes": [scene.to_dict() for scene in self.instruction_scenes],
            "varying_mission_keys": list(self.varying_mission_keys),
            **({"independent_instruction_scenes": True} if self.independent_instruction_scenes else {}),
            "tasks": [task.to_dict() for task in self.tasks],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TestCase:
        return cls(
            test_scene=Scene.from_dict(value["test_scene"]),
            instruction_scenes=[Scene.from_dict(scene) for scene in value["instruction_scenes"]],
            varying_mission_keys=tuple(value["varying_mission_keys"]),
            independent_instruction_scenes=value.get("independent_instruction_scenes", False),
            tasks=[Task.from_dict(task) for task in value["tasks"]],
        )

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())


def shuffle_tasks(rng: Any, tasks: list[Task]) -> list[Task]:
    """Detach task order from construction order.

    Generators enumerate rule/relation/correction banks in a fixed order; if
    tasks were emitted in that order, the episode index itself would encode
    the target and a stateless episode-counter policy could pass strict
    controllability without reading any instruction.  Every generator must
    shuffle tasks with the test case rng before assembling the TestCase.
    """

    order = rng.permutation(len(tasks))
    return [tasks[int(index)] for index in order]


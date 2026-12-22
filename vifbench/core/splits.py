"""Training, held-out-scene and held-out-mission splits for tabletop families.

The serialized modes are ``train``, ``heldout_scene`` and ``heldout_mission``.
The validation split is for checkpoint selection using seen missions in scenes
from extra seeds past the training range. Its seed range is separate work;
existing ``train`` evaluation still reuses training scenes. Training recordings
must use ``train``. Each family selects its mode through an explicit
argument or its unchanged ``VIF_<FAMILY>_SPLIT`` environment variable; see the
family's ``split.py`` and ``docs/splits.md``.

A mission is described by held-out units, such as an object/receptacle pairing,
an ordered step, or a selected set. Each family fixes a salted hash or a pinned
list that identifies held-out units. A held-out mission contains at least one
held-out unit. The split guarantees are checked on every generated test case:

- ``train``: no task mission, or video instruction shown to the policy, contains
  a held-out unit.
- ``heldout_scene``: the same restriction holds, every mission unit occurs in
  the training test cases for the same cell, and the scene seed is outside the
  declared training seeds.
- ``heldout_mission``: every task mission, including siblings, contains a
  held-out unit.

Sampling draws complete test cases from the family's unchanged generator on
one ``np.random.default_rng(seed)`` stream and returns the first admissible
case. A returned case is an unmodified generator output; a seed whose initial
case already satisfies the split returns that case. With no selected split,
the generator uses its direct seeded path.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

SPLIT_MODES = ("train", "heldout_scene", "heldout_mission")
TRAIN_SEEDS_ENV = "VIF_SPLIT_TRAIN_SEEDS"
# The furniture recipe: training test_cases at 10000-10099, held-out scene evaluation at
# 11000+, held-out evaluation at 12000+.
DEFAULT_TRAIN_SEEDS = "10000-10099"
HELDOUT_SCENE_SEED_START = 11000
HELDOUT_MISSION_SEED_START = 12000
MAX_ATTEMPTS = 5000


def parse_seed_ranges(text: str) -> tuple[int, ...]:
    """'10000-10099,10300-10399' -> the sorted seeds (inclusive ranges)."""

    seeds: set[int] = set()
    for chunk in str(text).replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            low, high = (int(value) for value in chunk.split("-", 1))
            if high < low:
                raise ValueError(f"empty seed range {chunk!r}")
            seeds.update(range(low, high + 1))
        else:
            seeds.add(int(chunk))
    if not seeds:
        raise ValueError(f"no seeds in {text!r}")
    return tuple(sorted(seeds))


def train_seeds() -> tuple[int, ...]:
    """The recorded training seeds (VIF_SPLIT_TRAIN_SEEDS, default 10000-10099)."""

    return parse_seed_ranges(os.environ.get(TRAIN_SEEDS_ENV, "").strip() or DEFAULT_TRAIN_SEEDS)


def resolve_mode(split: str | None, env_var: str) -> str:
    """'' (no split: the original generator path), 'train', 'heldout_scene' or
    'heldout_mission'.  An explicit argument wins over the environment variable."""

    value = os.environ.get(env_var, "") if split is None else split
    mode = str(value).strip().lower()
    if mode not in ("", *SPLIT_MODES):
        raise ValueError(
            f"{env_var} / split must be '', 'train', 'heldout_scene' or 'heldout_mission', got {value!r}"
        )
    return mode


def hash_permille(salt: bytes, heldout_unit: str) -> int:
    """Position of an heldout_unit in the 0..999 hash lattice (bookcase_hard precedent)."""

    digest = hashlib.sha256(salt + heldout_unit.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 1000


@dataclass(frozen=True)
class SplitRule:
    """The fixed held-out rule of one family at one D level.

    Exactly one of ``permille`` (salted hash: an heldout_unit is held out when its hash
    position is below permille), ``pinned`` (an explicit heldout_unit list) or
    ``unsplittable`` (why no held-out split exists) is used.
    """

    family: str
    level: str
    heldout_unit: str
    salt: bytes = b""
    permille: int = 0
    pinned: frozenset[str] = frozenset()
    unsplittable: str | None = None

    def __post_init__(self) -> None:
        kinds = [bool(self.permille), bool(self.pinned), self.unsplittable is not None]
        if sum(kinds) != 1:
            raise ValueError(f"{self.family} {self.level}: a rule is hashed, pinned or unsplittable")
        if self.permille and not self.salt:
            raise ValueError(f"{self.family} {self.level}: a hashed rule needs a salt")

    @property
    def splittable(self) -> bool:
        return self.unsplittable is None

    @property
    def has_heldout(self) -> bool:
        return self.unsplittable is None

    def is_held_out(self, heldout_unit: str) -> bool:
        if self.unsplittable is not None:
            return False
        if self.pinned:
            return heldout_unit in self.pinned
        return hash_permille(self.salt, heldout_unit) < self.permille

    def target_held_out(self, heldout_units: Iterable[str]) -> bool:
        return any(self.is_held_out(heldout_unit) for heldout_unit in heldout_units)

    def describe(self) -> dict[str, Any]:
        if self.unsplittable is not None:
            rule = {"kind": "none", "reason": self.unsplittable}
        elif self.pinned:
            rule = {"kind": "pinned", "held_out_heldout_units": sorted(self.pinned)}
        else:
            rule = {
                "kind": "hashed",
                "formula": "sha256(salt + heldout_unit) first 8 bytes big-endian % 1000 < permille",
                "salt": self.salt.decode(),
                "permille": self.permille,
            }
        return {"family": self.family, "level": self.level, "heldout_unit": self.heldout_unit, **rule}


@dataclass(frozen=True)
class TestCaseHeldoutUnits:
    """Split view of one test_case: per task (in test_case order) its full target key
    and its heldout_units, plus the heldout_units of every video instruction the policy is shown."""

    __test__ = False

    targets: tuple[str, ...]
    tasks: tuple[frozenset[str], ...]
    shown: frozenset[str] = field(default_factory=frozenset)


def shows_video_instruction(cell: Any) -> bool:
    """c1 instructions carry text only; every other modality shows the demo clips."""

    from .axes import c1_text

    return cell.c != c1_text


def split_violations(
    mode: str,
    rule: SplitRule,
    heldout_units: TestCaseHeldoutUnits,
    covered: frozenset[str] | None = None,
) -> list[str]:
    """Why a test_case does not belong to ``mode`` (an empty list: it belongs)."""

    problems: list[str] = []
    if mode in ("train", "heldout_scene"):
        for index, task in enumerate(heldout_units.tasks):
            held = sorted(heldout_unit for heldout_unit in task if rule.is_held_out(heldout_unit))
            if held:
                problems.append(f"task {index} target has held-out units {held}")
        shown = sorted(heldout_unit for heldout_unit in heldout_units.shown if rule.is_held_out(heldout_unit))
        if shown:
            problems.append(f"a shown video instruction has held-out units {shown}")
        if mode == "heldout_scene" and covered is not None:
            for index, task in enumerate(heldout_units.tasks):
                missing = sorted(task - covered)
                if missing:
                    problems.append(f"task {index} heldout_units never trained on: {missing}")
    elif mode == "heldout_mission":
        for index, task in enumerate(heldout_units.tasks):
            if not rule.target_held_out(task):
                problems.append(f"task {index} target has no held-out unit")
    else:
        raise ValueError(f"unknown split mode {mode!r}")
    return problems


_COVERED: dict[tuple[Any, ...], frozenset[str]] = {}


def covered_heldout_units(
    key: tuple[Any, ...],
    generate_train: Callable[[int], Any],
    heldout_units_of: Callable[[Any], TestCaseHeldoutUnits],
) -> frozenset[str]:
    """Atoms of the task targets of the training test_cases (``train`` mode at
    the training seeds), computed once per process per (key, seeds)."""

    seeds = train_seeds()
    cache_key = (*key, seeds)
    if cache_key not in _COVERED:
        heldout_units: set[str] = set()
        for seed in seeds:
            for task in heldout_units_of(generate_train(seed)).tasks:
                heldout_units.update(task)
        _COVERED[cache_key] = frozenset(heldout_units)
    return _COVERED[cache_key]


def sample_split_test_case(
    *,
    sample: Callable[[np.random.Generator], Any],
    seed: int,
    mode: str,
    rule: SplitRule,
    heldout_units_of: Callable[[Any], TestCaseHeldoutUnits],
    covered: Callable[[], frozenset[str]] | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> Any:
    """First test_case on the seed's rng stream that belongs to ``mode``.

    A RuntimeError from the generator is a construction failure of that draw
    (the generators' convention); the stream simply moves on.  Anything else
    propagates.
    """

    if mode not in SPLIT_MODES:
        raise ValueError(f"unknown split mode {mode!r}")
    if mode == "heldout_mission" and not rule.has_heldout:
        raise ValueError(
            f"{rule.family} {rule.level} has no held-out split: "
            f"{rule.unsplittable}"
        )
    if mode == "heldout_scene" and int(seed) in set(train_seeds()):
        raise ValueError(
            f"seed {seed} is a training seed ({TRAIN_SEEDS_ENV}); held-out scene test_cases "
            f"use unrecorded seeds (convention: {HELDOUT_SCENE_SEED_START}+)"
        )
    # Coverage applies at every level, splittable or not: a level without a
    # held-out rule can still vary its targets (touch d1 c4b, route b2 d2).
    covered_set = covered() if (mode == "heldout_scene" and covered) else None
    rng = np.random.default_rng(seed)
    construction_failures = 0
    for _ in range(max_attempts):
        try:
            test_case = sample(rng)
        except RuntimeError:
            construction_failures += 1
            continue
        if not split_violations(mode, rule, heldout_units_of(test_case), covered_set):
            return test_case
    raise RuntimeError(
        f"{rule.family} {rule.level}: no {mode} test_case within {max_attempts} draws "
        f"from seed {seed} ({construction_failures} construction failures)"
    )


def generate_split(
    *,
    key: tuple[Any, ...],
    sample: Callable[[np.random.Generator], Any],
    seed: int,
    mode: str,
    rule: SplitRule,
    heldout_units_of: Callable[[Any], TestCaseHeldoutUnits],
) -> Any:
    """One split test_case; ``key`` identifies the cell and generator options for
    the held-out scene coverage cache (the training test_cases of the same cell)."""

    def train_test_case(train_seed: int) -> Any:
        return sample_split_test_case(
            sample=sample, seed=train_seed, mode="train", rule=rule, heldout_units_of=heldout_units_of
        )

    return sample_split_test_case(
        sample=sample,
        seed=seed,
        mode=mode,
        rule=rule,
        heldout_units_of=heldout_units_of,
        covered=lambda: covered_heldout_units(key, train_test_case, heldout_units_of),
    )


def part_identity(spec: dict[str, Any]) -> str:
    """What a viewer can tell parts apart by: kind, material, size, legend."""

    kind = str(spec["kind"])
    if kind == "BezelButton":
        size = f"r{1000 * float(spec['radius']):.2f}mm"
    elif kind == "HexBolt":
        size = f"head{1000 * float(spec['head_radius']):.2f}mm"
    elif kind == "Token":
        size = f"{int(spec['sides'])}-gon r{1000 * float(spec['radius']):.2f}mm"
    elif kind == "LatchedPanel":
        size = f"{1000 * float(spec['width']):.1f}x{1000 * float(spec['height']):.1f}mm"
    else:
        size = ""
    fields = [kind, str(spec.get("material", "")), size]
    if spec.get("legend"):
        fields.append(f"legend:{spec['legend']}")
    return " ".join(value for value in fields if value)


def script_touches(script: list[dict[str, Any]]) -> list[str]:
    """Part ids a touch/press script touches, in order."""

    return [str(step["part_id"]) for step in script if step.get("touch") is True]


def step_heldout_units(sequence: list[str]) -> frozenset[str]:
    """Order heldout_units: 'START > a' for the first step and 'a > b' for each next one."""

    previous = ["START", *sequence[:-1]]
    return frozenset(f"{left} > {right}" for left, right in zip(previous, sequence))


__all__ = [
    "DEFAULT_TRAIN_SEEDS",
    "TestCaseHeldoutUnits",
    "HELDOUT_MISSION_SEED_START",
    "MAX_ATTEMPTS",
    "HELDOUT_SCENE_SEED_START",
    "SPLIT_MODES",
    "SplitRule",
    "TRAIN_SEEDS_ENV",
    "covered_heldout_units",
    "generate_split",
    "hash_permille",
    "parse_seed_ranges",
    "part_identity",
    "resolve_mode",
    "sample_split_test_case",
    "script_touches",
    "shows_video_instruction",
    "split_violations",
    "step_heldout_units",
    "train_seeds",
]

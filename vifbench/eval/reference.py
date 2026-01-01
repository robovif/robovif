"""Validity controls: ceiling, chance, floor, and shortcut probes.

Nothing in this module is a baseline. These policies differ in which part of
the instruction they may read, not in algorithm, and three of them compute nothing:
the oracle reads the mission, RandomTaskPolicy reads a sibling's, and
InstructionBlindPolicy reads none of it. Their job is to show that a cell is
well posed -- a cell the blind policy can pass is broken, and a cell the oracle
cannot pass means the harness is broken. A method that competes on this
benchmark lives in mllm_planner.py and its successors.

``HeuristicVideoReader`` is a shortcut probe, not a method: hand-written
pixel rules for the A3 ghost cursor, with a branch per family it understands
(``touch_in_order`` appearances, and the ``winding_trace`` crossing word). It
does not read text and does not receive a instruction scene, script, instruction
metadata, test_case sibling, or mission label. Where it scores well that is a
statement about how directly the video channel encodes the goal. Probe rates
must be remeasured over the current scene space; no historical saturation
claim applies to seeded pillar counts, colouring and double loops.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from vifbench.core.test_case import TestCase, Task
from vifbench.families.touch_in_order import TouchInOrderOracle

from .mllm_planner import MLLMPlannerPolicy


def _oracle_for(test_case: TestCase) -> Any:
    if test_case.tasks[0].mission.get("family") == "wandwork":
        from vifbench.families.wandwork import WandworkOracle
        return WandworkOracle()
    if test_case.tasks[0].mission.get("family") == "coloring":
        from vifbench.families.coloring import ColoringOracle

        return ColoringOracle()
    family = str(test_case.tasks[0].mission.get("family", "touch_in_order"))
    if family == "jump_start":
        from vifbench.families.jump_start import JumpStartOracle
        return JumpStartOracle()
    if family == "switchboard":
        from vifbench.families.switchboard import SwitchboardOracle
        return SwitchboardOracle()
    if family == "pour_manner":
        from vifbench.families.pour_manner import make_oracle
        return make_oracle()
    if family in ("tv_channel", "tv_volume"):
        from vifbench.families.tv_remote import TVRemoteOracle

        return TVRemoteOracle()
    if family == "organize":
        from vifbench.families.organize import OrganizeOracle

        return OrganizeOracle()
    if family == "winding_trace":
        from vifbench.families.winding_trace import WindingTraceOracle

        return WindingTraceOracle()
    if family == "fastener_press":
        from vifbench.families.fastener_pattern.press import FastenerPressOracle

        return FastenerPressOracle()
    if family == "train_cargo":
        from vifbench.families.train_cargo import TrainCargoOracle
        return TrainCargoOracle()
    if family == "block_build":
        from vifbench.families.block_build import BlockBuildOracle

        return BlockBuildOracle()
    if family == "cloth_fold":
        from vifbench.families.cloth_fold import ClothFoldOracle

        return ClothFoldOracle()
    if family == "paper_cut":
        from vifbench.families.paper_cut import PaperCutOracle

        return PaperCutOracle()
    if family == "box_modules":
        from vifbench.families.box_modules import BoxModulesOracle

        return BoxModulesOracle()
    if family == "bookcase_shelves":
        from vifbench.families.bookcase_shelves import BookcaseShelvesOracle

        return BookcaseShelvesOracle()
    if family == "desk_lamp":
        from vifbench.families.desk_lamp import DeskLampOracle

        return DeskLampOracle()
    if family == "touch_in_order":
        return TouchInOrderOracle()
    raise ValueError(f"unknown benchmark family: {family!r}")


@dataclass
class OracleAdapter:
    """Cheating upper bound bound to the private target task by the runner."""

    cheating = True
    requires_pixels = False
    _task: Task | None = field(default=None, init=False, repr=False)
    _rollout_seed: int = field(default=0,init=False,repr=False)

    def set_rollout_seed(self,rollout_seed: int) -> None:
        self._rollout_seed=int(rollout_seed)

    def _bind_rollout(self, test_case: TestCase, task_idx: int, execution_backend: str) -> None:
        del execution_backend
        self._task = test_case.tasks[task_idx]

    def plan(self, policy_input: Mapping[str, Any], env: Any) -> None:
        del policy_input
        if self._task is None:
            raise RuntimeError("OracleAdapter was not bound to an rollout")
        family = str(self._task.mission.get("family", "touch_in_order"))
        if family == "wandwork":
            from vifbench.families.wandwork import WandworkOracle
            WandworkOracle(seed=self._rollout_seed).run(env, self._task)
            return
        if family == "coloring":
            from vifbench.families.coloring import ColoringOracle

            ColoringOracle().run(env, self._task)
            return
        if family == "switchboard":
            from vifbench.families.switchboard import SwitchboardOracle
            SwitchboardOracle().run(env,self._task)
        elif family == "pour_manner":
            from vifbench.families.pour_manner import PourMannerOracle
            PourMannerOracle().run(env,self._task)
        elif family in ("tv_channel", "tv_volume"):
            from vifbench.families.tv_remote import TVRemoteOracle

            TVRemoteOracle().run(env, self._task)
        elif family == "organize":
            from vifbench.families.organize import OrganizeOracle

            OrganizeOracle().run(env, self._task)
        elif family == "winding_trace":
            from vifbench.families.winding_trace import WindingTraceOracle

            WindingTraceOracle().run(env, self._task)
        elif family == "fastener_press":
            from vifbench.families.fastener_pattern.press import FastenerPressOracle

            FastenerPressOracle().run(env, self._task)
        elif family == "train_cargo":
            from vifbench.families.train_cargo import TrainCargoOracle
            TrainCargoOracle().run(env, self._task)
        elif family == "block_build":
            from vifbench.families.block_build import BlockBuildOracle

            BlockBuildOracle().run(env, self._task)
        elif family == "cloth_fold":
            from vifbench.families.cloth_fold import ClothFoldOracle

            ClothFoldOracle().run(env, self._task)
        elif family == "paper_cut":
            from vifbench.families.paper_cut import PaperCutOracle

            PaperCutOracle().run(env, self._task)
        elif family == "box_modules":
            from vifbench.families.box_modules import BoxModulesOracle

            BoxModulesOracle().run(env, self._task)
        elif family == "bookcase_shelves":
            from vifbench.families.bookcase_shelves import BookcaseShelvesOracle

            BookcaseShelvesOracle().run(env, self._task)
        elif family == "desk_lamp":
            from vifbench.families.desk_lamp import DeskLampOracle

            DeskLampOracle().run(env, self._task)
        elif family == "touch_in_order":
            TouchInOrderOracle().run(env, self._task)
        else:
            raise ValueError(f"unknown benchmark family: {family!r}")


@dataclass
class RandomTaskPolicy:
    """Cheating instruction-blind control: sample a sibling task and run its oracle."""

    seed: int = 0
    cheating = True
    requires_pixels = False
    _rng: np.random.Generator = field(init=False, repr=False)
    _test_case: TestCase | None = field(default=None, init=False, repr=False)
    last_sampled_idx: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _bind_rollout(self, test_case: TestCase, task_idx: int, execution_backend: str) -> None:
        del task_idx, execution_backend
        self._test_case = test_case

    def plan(self, policy_input: Mapping[str, Any], env: Any) -> None:
        del policy_input
        if self._test_case is None:
            raise RuntimeError("RandomTaskPolicy was not bound to an rollout")
        index = int(self._rng.integers(self._test_case.k))
        self.last_sampled_idx = index
        _oracle_for(self._test_case).run(env, self._test_case.tasks[index])


@dataclass
class InstructionBlindPolicy:
    """Non-cheating control that deterministically touches every target part."""

    cheating = False
    requires_pixels = False

    def plan(self, policy_input: Mapping[str, Any], env: Any) -> None:
        # The instruction key is deliberately never read.  Touching every part
        # guarantees an instruction-blind failure whenever selection is a
        # strict subset and still supplies a reproducible behavior trace.
        if policy_input["test_obs"].get("family") == "coloring":
            env.step({"osc": [0., 0., 0., 0., 0., 0., -1.]})
            return
        if policy_input["test_obs"].get("family") == "cloth_fold":
            # A fixed, valid fold is a meaningful D2 floor: it succeeds for at
            # most the matching sibling instead of failing trivially through
            # an unsupported tabletop action.
            from vifbench.families.cloth_fold.common import (
                ORDER_BANK,
                execute_script,
                script_for_order,
            )

            execute_script(
                env,
                script_for_order(ORDER_BANK["left_right_bottom"]),
            )
            return
        if policy_input["test_obs"].get("family") == "desk_lamp":
            # A fixed mid-range pose is a meaningful pose floor: it is a
            # valid, deterministic manipulation that never inspects the
            # instruction.
            from vifbench.families.desk_lamp.common import RANGES_DEG, STAGE_ORDER

            for joint in STAGE_ORDER:
                low, high = RANGES_DEG[joint]
                env.step({"nudge": [joint, round((low + high) / 2.0, 6)]})
            return
        parts = policy_input["test_obs"]["parts"]
        if "objects" in policy_input["test_obs"]:
            # An empty board is a deterministic failure for every complete
            # TokenArrange assignment and does not inspect the instruction.
            return
        for part in sorted(parts, key=lambda value: str(value["id"])):
            env.step({"goto": list(part["pose"]["xy"])})
            env.step({"touch": True})


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    remaining = {tuple(value) for value in np.argwhere(mask)}
    result: list[list[tuple[int, int]]] = []
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        component = [seed]
        while stack:
            row, column = stack.pop()
            for neighbor in (
                (row - 1, column - 1),
                (row - 1, column),
                (row - 1, column + 1),
                (row, column - 1),
                (row, column + 1),
                (row + 1, column - 1),
                (row + 1, column),
                (row + 1, column + 1),
            ):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
                    component.append(neighbor)
        result.append(component)
    return result


def _pixel_scale(
    shape: tuple[int, ...],
    *,
    base_width: int,
    base_height: int,
) -> float:
    height, width = int(shape[0]), int(shape[1])
    return min(width / float(base_width), height / float(base_height))


def _cursor_track(video: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Track the known magenta A3 cursor against a temporal-median clean plate."""

    if not isinstance(video, np.ndarray) or video.ndim != 4 or video.shape[-1] != 3:
        raise TypeError("video reader expects a uint8 THW3 array")
    if len(video) < 9:
        raise ValueError("video is too short to contain an A3 touch cycle")
    frames = video.astype(np.int16)
    background = np.median(frames, axis=0)
    scale = _pixel_scale(
        video.shape[1:3], base_width=320, base_height=256
    )
    minimum_component = max(2, int(round(5 * scale**2)))
    minimum_cursor_component = max(2, int(round(2 * scale**2)))
    cursor_rgb = np.asarray([[[242, 20, 217]]], dtype=np.uint8)
    cursor_signature = _hue_saturation_image(cursor_rgb)[0, 0]
    cursor_hue = cursor_signature[:2]
    maximum_hue_distance = 0.65
    track: list[np.ndarray] = []
    valid: list[bool] = []
    for frame in frames:
        difference = np.max(np.abs(frame - background), axis=2)
        moving_mask = difference > 18
        if int(moving_mask.sum()) < minimum_component:
            track.append(np.asarray([np.nan, np.nan]))
            valid.append(False)
            continue
        # Track only the known magenta cursor, not the merged moving residual:
        # cast shadows and specular flicker move with the cursor but keep the
        # board/part hues, and no generated asset is magenta.  The cursor is a
        # benchmark-controlled opaque asset, so a tight channel gate is the
        # honest detector (measured: a mid-press frame has a few hundred such
        # pixels, all on the cursor).
        red = frame[..., 0]
        green = frame[..., 1]
        blue = frame[..., 2]
        cursor_mask = (
            moving_mask
            & (red > 150)
            & (blue > 120)
            & (green.astype(np.int16) < np.minimum(red, blue) - 60)
        )
        components = [
            value
            for value in _components(cursor_mask)
            if len(value) >= minimum_cursor_component
        ]
        if not components:
            track.append(np.asarray([np.nan, np.nan]))
            valid.append(False)
            continue
        component = max(components, key=len)
        center = np.mean(np.asarray(component, dtype=float), axis=0)
        track.append(np.asarray([center[1], center[0]]))
        valid.append(True)
    result = np.asarray(track, dtype=float)
    good = np.flatnonzero(valid)
    if len(good) < len(video) // 2:
        raise ValueError("could not track the known A3 cursor")
    for axis in (0, 1):
        result[:, axis] = np.interp(np.arange(len(result)), good, result[good, axis])
    return np.rint(background).clip(0, 255).astype(np.uint8), result


def _touch_peaks(
    track: np.ndarray, frame_shape: tuple[int, ...]
) -> list[int]:
    """Find half-second down/up loops in the cursor's image-y coordinate."""

    # A3 video instructions are fixed at 8 fps and each complete touch lasts 1 s.
    half_cycle = 4
    scale = _pixel_scale(
        frame_shape, base_width=320, base_height=256
    )
    candidates: list[tuple[float, int]] = []
    for index in range(half_cycle, len(track) - half_cycle):
        before = track[index - half_cycle]
        after = track[index + half_cycle]
        baseline = (before + after) / 2.0
        return_error = float(np.linalg.norm(before - after))
        excursion = float(np.linalg.norm(track[index] - baseline))
        score = excursion - 0.35 * return_error
        direction_ok = (
            float(track[index, 1] - baseline[1]) >= 3.5 * scale
            or excursion >= 25.0 * scale
        )
        if (
            direction_ok
            and excursion >= 3.5 * scale
            and return_error <= 8.0 * scale
            and score >= 2.5 * scale
        ):
            candidates.append((score, index))
    selected: list[int] = []
    for _, index in sorted(candidates, reverse=True):
        if all(abs(index - other) >= 6 for other in selected):
            selected.append(index)
    selected.sort()
    if not 1 <= len(selected) <= 8:
        raise ValueError(f"decoded an implausible number of touches: {len(selected)}")
    return selected


_MATERIAL_RGB = {
    "powder_teal": (38, 118, 128),
    "powder_red": (168, 52, 44),
    "powder_sand": (206, 186, 148),
    "alu": (132, 132, 137),
    "oak": (168, 128, 88),
}

_BOARD_SIZE_METERS = (0.24, 0.20)
_SINGLE_CANDIDATE_CONFIDENCE = 1_000_000.0


@dataclass(frozen=True)
class _AppearanceResult:
    material: str
    kind: str
    areas: dict[str, int]
    signature: np.ndarray
    material_distance: float
    material_distances: dict[str, float]
    material_margin: float
    saturation: float
    low_saturation_threshold: float
    luminance_ratio: float | None
    low_saturation_match: bool


@dataclass(frozen=True)
class _SelectionResult:
    part: dict[str, Any]
    confidence: float
    margin: float
    used_size_tiebreak: bool
    candidates: int


def _hue_saturation_image(image: np.ndarray) -> np.ndarray:
    pixels = image.astype(float) / 255.0
    red = pixels[..., 0]
    green = pixels[..., 1]
    blue = pixels[..., 2]
    maximum = pixels.max(axis=-1)
    minimum = pixels.min(axis=-1)
    chroma = maximum - minimum
    saturation = np.zeros_like(maximum)
    visible = maximum > 0.0
    saturation[visible] = chroma[visible] / maximum[visible]

    hue = np.zeros_like(maximum)
    colored = chroma > 1e-12
    channel = np.argmax(pixels, axis=-1)
    red_max = colored & (channel == 0)
    green_max = colored & (channel == 1)
    blue_max = colored & (channel == 2)
    hue[red_max] = np.mod(
        (green[red_max] - blue[red_max]) / chroma[red_max], 6.0
    )
    hue[green_max] = (
        (blue[green_max] - red[green_max]) / chroma[green_max] + 2.0
    )
    hue[blue_max] = (
        (red[blue_max] - green[blue_max]) / chroma[blue_max] + 4.0
    )

    angle = hue * (np.pi / 3.0)
    return np.stack([np.cos(angle), np.sin(angle), saturation], axis=-1)


def _signature_from_samples(signatures: np.ndarray) -> np.ndarray:
    samples = signatures.reshape(-1, 3)
    if len(samples) == 0:
        return np.asarray([1.0, 0.0, 0.0], dtype=float)
    saturation = samples[:, 2]
    cutoff = float(np.percentile(saturation, 50.0))
    selected = samples[saturation >= cutoff]
    if len(selected) == 0:
        selected = samples
    weights = selected[:, 2]
    weight_sum = float(weights.sum())
    if weight_sum <= 1e-12:
        hue = np.asarray([1.0, 0.0], dtype=float)
    else:
        hue = np.average(selected[:, :2], axis=0, weights=weights)
        norm = float(np.linalg.norm(hue))
        if norm <= 1e-12:
            hue = np.asarray([1.0, 0.0], dtype=float)
        else:
            hue = hue / norm
    return np.asarray(
        [hue[0], hue[1], float(np.percentile(saturation, 75.0))],
        dtype=float,
    )


def _material_signature(material: str) -> np.ndarray:
    if material not in _MATERIAL_RGB:
        raise ValueError(f"unknown video-reader material: {material!r}")
    rgb = np.asarray(_MATERIAL_RGB[material], dtype=np.uint8).reshape(1, 1, 3)
    return _signature_from_samples(_hue_saturation_image(rgb))


def _rgb_luminance(rgb: tuple[int, int, int]) -> float:
    red, green, blue = (float(value) for value in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _material_luminance_ratio(material: str) -> float:
    return _rgb_luminance(_MATERIAL_RGB[material]) / max(
        _rgb_luminance(_MATERIAL_RGB["oak"]), 1.0
    )


def _luminance_image(image: np.ndarray) -> np.ndarray:
    pixels = image.astype(float)
    return (
        0.2126 * pixels[..., 0]
        + 0.7152 * pixels[..., 1]
        + 0.0722 * pixels[..., 2]
    )


def _low_saturation_split(
    material_signatures: dict[str, np.ndarray],
) -> tuple[float, set[str]]:
    observed = sorted(
        (float(signature[2]), material)
        for material, signature in material_signatures.items()
    )
    if not observed:
        return 0.0, set()
    if len(observed) == 1:
        saturation, material = observed[0]
        if saturation <= 0.45:
            return min(1.0, saturation + 0.06), {material}
        return 0.0, set()

    gap, index = max(
        (observed[i + 1][0] - observed[i][0], i)
        for i in range(len(observed) - 1)
    )
    low_cluster = observed[: index + 1]
    threshold = (observed[index][0] + observed[index + 1][0]) / 2.0
    if gap >= 0.08 and low_cluster[-1][0] <= 0.45:
        return threshold, {material for _, material in low_cluster}

    fallback = [
        (saturation, material)
        for saturation, material in observed
        if saturation <= 0.35
    ]
    if not fallback:
        return 0.0, set()
    high = [saturation for saturation, _ in observed if saturation > fallback[-1][0]]
    next_high = high[0] if high else fallback[-1][0] + 0.12
    return (fallback[-1][0] + next_high) / 2.0, {
        material for _, material in fallback
    }


def _signature_distances(signatures: np.ndarray, target: np.ndarray) -> np.ndarray:
    hue_delta = np.linalg.norm(signatures[..., :2] - target[:2], axis=-1)
    hue_weight = np.sqrt(
        np.maximum(signatures[..., 2], 0.0) * max(float(target[2]), 0.0)
    )
    saturation_delta = np.abs(signatures[..., 2] - float(target[2]))
    return np.sqrt((hue_delta * hue_weight) ** 2 + saturation_delta**2)


def _signature_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        _signature_distances(
            np.asarray(left, dtype=float), np.asarray(right, dtype=float)
        )
    )


def _signature_spread(signatures: list[np.ndarray]) -> float:
    distances = []
    for left, right in itertools.combinations(signatures, 2):
        distance = _signature_distance(left, right)
        if distance > 1e-12:
            distances.append(distance)
    return min(distances) if distances else 1.0


def _distance_margin(distances: dict[str, float]) -> float:
    ordered = sorted(float(value) for value in distances.values())
    if len(ordered) < 2:
        return _SINGLE_CANDIDATE_CONFIDENCE
    return max(0.0, ordered[1] - ordered[0])


def _local_luminance_ratio(
    image: np.ndarray,
    signatures: np.ndarray,
    point: np.ndarray,
    patch_radius: int,
) -> float:
    luminance = _luminance_image(image)
    x, y = (int(round(value)) for value in point)
    patch_x0, patch_x1 = (
        max(0, x - patch_radius),
        min(image.shape[1], x + patch_radius + 1),
    )
    patch_y0, patch_y1 = (
        max(0, y - patch_radius),
        min(image.shape[0], y + patch_radius + 1),
    )
    patch_values = luminance[patch_y0:patch_y1, patch_x0:patch_x1]
    patch_luminance = float(
        np.median(patch_values) if patch_values.size else np.median(luminance)
    )

    inner_radius = max(patch_radius + 1, int(round(2.25 * patch_radius)))
    outer_radius = max(inner_radius + 1, int(round(6.0 * patch_radius)))
    x0, x1 = max(0, x - outer_radius), min(image.shape[1], x + outer_radius + 1)
    y0, y1 = max(0, y - outer_radius), min(image.shape[0], y + outer_radius + 1)
    window_luminance = luminance[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    annulus = (distance >= inner_radius) & (distance <= outer_radius)
    if not np.any(annulus):
        return patch_luminance / max(float(np.median(luminance)), 1.0)

    board_distances = _signature_distances(
        signatures[y0:y1, x0:x1], _material_signature("oak")
    )
    board_like = annulus & (board_distances <= 0.24)
    minimum_board_pixels = max(
        8,
        int(round(6 * _pixel_scale(image.shape, base_width=320, base_height=256))),
    )
    if int(board_like.sum()) >= minimum_board_pixels:
        board_values = window_luminance[board_like]
    else:
        board_values = window_luminance[annulus]
    board_luminance = float(np.percentile(board_values, 35.0))
    return patch_luminance / max(board_luminance, 1.0)


def _material_match(
    background: np.ndarray,
    background_signatures: np.ndarray,
    point: np.ndarray,
    touch_signature: np.ndarray,
    material_signatures: dict[str, np.ndarray],
    local_radius: int,
) -> tuple[str, dict[str, float], float, float, float | None, bool]:
    hue_distances = {
        material: _signature_distance(touch_signature, signature)
        for material, signature in material_signatures.items()
    }
    threshold, low_materials = _low_saturation_split(material_signatures)
    saturation = float(touch_signature[2])
    if low_materials and saturation <= threshold:
        luminance_ratio = _local_luminance_ratio(
            background, background_signatures, point, local_radius
        )
        luminance_distances = {
            material: abs(
                math.log(
                    max(luminance_ratio, 1e-6)
                    / max(_material_luminance_ratio(material), 1e-6)
                )
            )
            for material in low_materials
        }
        material = min(
            luminance_distances,
            key=lambda value: (luminance_distances[value], value),
        )
        return (
            material,
            luminance_distances,
            _distance_margin(luminance_distances),
            threshold,
            luminance_ratio,
            True,
        )

    material = min(hue_distances, key=lambda value: (hue_distances[value], value))
    return (
        material,
        hue_distances,
        _distance_margin(hue_distances),
        threshold,
        None,
        False,
    )


def _signature_mask(
    signatures: np.ndarray, target: np.ndarray, spread: float
) -> np.ndarray:
    return _signature_distances(signatures, target) <= 0.50 * spread


def _appearance_masks(
    signatures: np.ndarray,
    material_signatures: dict[str, np.ndarray],
    spread: float,
) -> dict[str, np.ndarray]:
    return {
        material: _signature_mask(signatures, signature, spread)
        for material, signature in material_signatures.items()
    }


def _component_area(
    mask: np.ndarray, point: np.ndarray, radius: int | None = None
) -> int:
    """Area of the local material component nearest a touched pixel."""

    scale = _pixel_scale(mask.shape, base_width=320, base_height=256)
    selected_radius = (
        max(1, int(round(30 * scale))) if radius is None else int(radius)
    )
    x, y = (int(round(value)) for value in point)
    x0, x1 = (
        max(0, x - selected_radius),
        min(mask.shape[1], x + selected_radius + 1),
    )
    y0, y1 = (
        max(0, y - selected_radius),
        min(mask.shape[0], y + selected_radius + 1),
    )
    local = mask[y0:y1, x0:x1]
    minimum_area = max(2, int(round(2 * scale**2)))
    components = [
        value for value in _components(local) if len(value) >= minimum_area
    ]
    if not components:
        return 0
    center = np.asarray([y - y0, x - x0])
    selected = min(
        components,
        key=lambda value: float(
            np.linalg.norm(np.mean(np.asarray(value), axis=0) - center)
        ),
    )
    return len(selected)


def _component_boundary_ratio(
    mask: np.ndarray, point: np.ndarray, radius: int | None = None
) -> float:
    scale = _pixel_scale(mask.shape, base_width=320, base_height=256)
    selected_radius = (
        max(1, int(round(30 * scale))) if radius is None else int(radius)
    )
    x, y = (int(round(value)) for value in point)
    x0, x1 = (
        max(0, x - selected_radius),
        min(mask.shape[1], x + selected_radius + 1),
    )
    y0, y1 = (
        max(0, y - selected_radius),
        min(mask.shape[0], y + selected_radius + 1),
    )
    minimum_area = max(2, int(round(2 * scale**2)))
    components = [
        value
        for value in _components(mask[y0:y1, x0:x1])
        if len(value) >= minimum_area
    ]
    if not components:
        return 0.0
    center = np.asarray([y - y0, x - x0])
    selected = min(
        components,
        key=lambda value: float(
            np.linalg.norm(np.mean(np.asarray(value), axis=0) - center)
        ),
    )
    pixels = set(selected)
    boundary = sum(
        any(
            (row + delta_row, column + delta_column) not in pixels
            for delta_row, delta_column in ((-1, 0), (1, 0), (0, -1), (0, 1))
        )
        for row, column in pixels
    )
    return boundary / len(pixels)


def _patch_signature(
    signatures: np.ndarray, point: np.ndarray, radius: int
) -> np.ndarray:
    x, y = (int(round(value)) for value in point)
    x0, x1 = (
        max(0, x - radius),
        min(signatures.shape[1], x + radius + 1),
    )
    y0, y1 = (
        max(0, y - radius),
        min(signatures.shape[0], y + radius + 1),
    )
    return _signature_from_samples(signatures[y0:y1, x0:x1])


def _appearance(
    background: np.ndarray,
    background_signatures: np.ndarray,
    point: np.ndarray,
    material_signatures: dict[str, np.ndarray],
    spread: float,
) -> _AppearanceResult:
    scale = _pixel_scale(
        background.shape, base_width=320, base_height=256
    )
    area_scale = scale**2
    local_radius = max(1, int(round(7 * scale)))
    touch_signature = _patch_signature(background_signatures, point, local_radius)
    (
        material,
        material_distances,
        material_margin,
        low_saturation_threshold,
        luminance_ratio,
        low_saturation_match,
    ) = _material_match(
        background,
        background_signatures,
        point,
        touch_signature,
        material_signatures,
        local_radius,
    )
    masks = _appearance_masks(background_signatures, material_signatures, spread)
    areas = {name: _component_area(mask, point) for name, mask in masks.items()}
    touch_mask = _signature_mask(background_signatures, touch_signature, spread)
    shape_mask = touch_mask
    area = _component_area(shape_mask, point)
    if area <= 0 or low_saturation_match:
        shape_mask = masks[material]
        area = areas[material]
    areas["matched_patch"] = area
    if material == "powder_red":
        boundary_ratio = _component_boundary_ratio(shape_mask, point)
        kind = (
            "BezelButton"
            if area >= 280 * area_scale
            or (
                25 * area_scale <= area <= 65 * area_scale
                and boundary_ratio >= 0.28 / max(scale, 1.0)
            )
            else "Token"
        )
    elif material == "powder_teal":
        kind = (
            "LatchedPanel"
            if area >= 350 * area_scale
            else "BezelButton"
        )
    elif material == "powder_sand":
        kind = (
            "LatchedPanel"
            if area >= 120 * area_scale
            else "HexBolt"
        )
    else:
        # A flat aluminium token presents one large white facet; a bolt is a
        # collection of smaller, differently lit facets.
        kind = "Token" if area >= 55 * area_scale else "HexBolt"
    return _AppearanceResult(
        material=material,
        kind=kind,
        areas=areas,
        signature=touch_signature,
        material_distance=material_distances[material],
        material_distances=material_distances,
        material_margin=material_margin,
        saturation=float(touch_signature[2]),
        low_saturation_threshold=low_saturation_threshold,
        luminance_ratio=luminance_ratio,
        low_saturation_match=low_saturation_match,
    )


def _part_footprint_radius(spec: dict[str, Any]) -> float:
    kind = str(spec["kind"])
    if kind == "BezelButton":
        return float(spec.get("radius", 0.024))
    if kind == "HexBolt":
        return float(spec.get("washer_radius", 0.016))
    if kind == "Token":
        return float(spec.get("radius", 0.020))
    if kind == "LatchedPanel":
        width = float(spec.get("width", 0.064))
        height = float(spec.get("height", 0.048))
        return math.hypot(width / 2.0 + 0.003, height / 2.0 + 0.003)
    raise ValueError(f"unknown assetgen part kind: {kind!r}")


def _board_pixels_per_meter(shape: tuple[int, ...]) -> float:
    height, width = int(shape[0]), int(shape[1])
    return min(
        width / _BOARD_SIZE_METERS[0],
        height / _BOARD_SIZE_METERS[1],
    )


def _expected_footprint_area(part: dict[str, Any], shape: tuple[int, ...]) -> float:
    radius = float(part["footprint_radius"])
    pixels_per_meter = _board_pixels_per_meter(shape)
    return math.pi * (radius * pixels_per_meter) ** 2


def _area_match_distance(observed_area: int, expected_area: float) -> float:
    return abs(math.log((float(observed_area) + 1.0) / (expected_area + 1.0)))


def _select_test_part(
    public_parts: list[dict[str, Any]],
    used: set[str],
    signature: np.ndarray,
    kind: str,
    spread: float,
    material: str,
    observed_area: int,
    frame_shape: tuple[int, ...],
) -> _SelectionResult:
    remaining = [part for part in public_parts if part["id"] not in used]
    if not remaining:
        raise ValueError("decoded more touches than public target parts")
    material_remaining = [
        part
        for part in remaining
        if str(part["spec"].get("material")) == material
    ]
    search_parts = material_remaining or remaining
    distances = [
        (_signature_distance(signature, part["signature"]), part)
        for part in search_parts
    ]
    distances.sort(key=lambda value: (value[0], str(value[1]["id"])))
    best_distance = distances[0][0]
    color_slack = 0.25 * spread
    color_near = [
        (distance, part)
        for distance, part in distances
        if distance <= best_distance + color_slack
    ]
    if observed_area > 0 and len(color_near) > 1:
        size_ranked = sorted(
            (
                _area_match_distance(
                    observed_area, _expected_footprint_area(part, frame_shape)
                ),
                distance,
                0 if part["spec"].get("kind") == kind else 1,
                str(part["id"]),
                part,
            )
            for distance, part in color_near
        )
        margin = (
            _SINGLE_CANDIDATE_CONFIDENCE
            if len(size_ranked) < 2
            else max(0.0, size_ranked[1][0] - size_ranked[0][0])
        )
        return _SelectionResult(
            part=size_ranked[0][4],
            confidence=margin,
            margin=margin,
            used_size_tiebreak=True,
            candidates=len(color_near),
        )

    kind_near = [
        (distance, part)
        for distance, part in color_near
        if part["spec"].get("kind") == kind
    ]
    candidates = kind_near or color_near
    candidates.sort(key=lambda value: (value[0], str(value[1]["id"])))
    if len(candidates) >= 2:
        margin = max(0.0, candidates[1][0] - candidates[0][0])
    elif len(distances) >= 2:
        margin = max(0.0, distances[1][0] - distances[0][0])
    else:
        margin = _SINGLE_CANDIDATE_CONFIDENCE
    return _SelectionResult(
        part=candidates[0][1],
        confidence=margin,
        margin=margin,
        used_size_tiebreak=False,
        candidates=len(candidates),
    )


def decode_a3_touch_order(
    video: np.ndarray, test_parts: Any
) -> tuple[list[str], list[list[float]], list[dict[str, Any]]]:
    """Decode cursor touches and ground them to test-scene identities by appearance."""

    background, track = _cursor_track(video)
    background_signatures = _hue_saturation_image(background)
    peaks = _touch_peaks(track, video.shape[1:3])
    public_parts = [
        {
            "id": str(part["id"]),
            "spec": dict(part["spec"]),
            "pose": dict(part["pose"]),
            "signature": _material_signature(str(part["spec"].get("material"))),
            "footprint_radius": _part_footprint_radius(dict(part["spec"])),
        }
        for part in test_parts
    ]
    material_signatures: dict[str, np.ndarray] = {}
    for part in public_parts:
        material = str(part["spec"].get("material"))
        material_signatures.setdefault(material, part["signature"])
    spread = _signature_spread([part["signature"] for part in public_parts])
    pending: list[dict[str, Any]] = []
    for index, peak in enumerate(peaks):
        point = track[peak]
        appearance = _appearance(
            background,
            background_signatures,
            point,
            material_signatures,
            spread,
        )
        preview = _select_test_part(
            public_parts,
            set(),
            appearance.signature,
            appearance.kind,
            spread,
            appearance.material,
            appearance.areas["matched_patch"],
            background.shape,
        )
        pending.append(
            {
                "index": index,
                "frame": peak,
                "point": point,
                "appearance": appearance,
                "confidence": min(preview.confidence, appearance.material_margin),
            }
        )

    used: set[str] = set()
    for item in sorted(
        pending,
        key=lambda value: (-float(value["confidence"]), int(value["index"])),
    ):
        appearance = item["appearance"]
        selection = _select_test_part(
            public_parts,
            used,
            appearance.signature,
            appearance.kind,
            spread,
            appearance.material,
            appearance.areas["matched_patch"],
            background.shape,
        )
        used.add(selection.part["id"])
        item["selection"] = selection

    order: list[str] = []
    appearances: list[dict[str, Any]] = []
    for item in sorted(pending, key=lambda value: int(value["index"])):
        appearance = item["appearance"]
        selection = item["selection"]
        selected = selection.part
        order.append(selected["id"])
        appearances.append(
            {
                "frame": item["frame"],
                "pixel_xy": item["point"].tolist(),
                "material": appearance.material,
                "kind": appearance.kind,
                "component_areas": appearance.areas,
                "hue_sat_signature": appearance.signature.tolist(),
                "material_distance": appearance.material_distance,
                "material_distances": appearance.material_distances,
                "material_margin": appearance.material_margin,
                "patch_saturation": appearance.saturation,
                "low_saturation_threshold": appearance.low_saturation_threshold,
                "luminance_ratio": appearance.luminance_ratio,
                "low_saturation_match": appearance.low_saturation_match,
                "signature_spread": spread,
                "match_confidence": min(
                    selection.confidence, appearance.material_margin
                ),
                "selection_margin": selection.margin,
                "used_size_tiebreak": selection.used_size_tiebreak,
                "selection_candidates": selection.candidates,
                "part_id": selected["id"],
            }
        )
    return order, [track[index].tolist() for index in peaks], appearances


def _winding_pillar_pixels(frame: np.ndarray, count: int) -> list[list[float]]:
    """Locate red/teal pillars from the first frame, before any cyan trail.

    The red start token precedes every pillar in the visible stroke direction,
    so remove the leftmost red component. This uses image evidence alone.
    """

    pixels = frame.astype(np.int16)
    red, green, blue = (pixels[..., index] for index in range(3))
    teal_mask = (green > red + 20) & (blue > red + 20) & (pixels.max(axis=2) < 220)
    red_mask = (red > green + 40) & (red > blue + 40) & (green < 125) & (blue < 125)
    red_components = _components(red_mask)
    if red_components:
        start = min(red_components, key=lambda component: float(np.mean(np.asarray(component)[:, 1])))
        red_components.remove(start)
    components = sorted([*_components(teal_mask), *red_components], key=len, reverse=True)
    if len(components) < count:
        raise ValueError(f"found {len(components)} red/teal pillar components, expected {count}")
    centroids = [np.mean(np.asarray(component, dtype=float), axis=0) for component in components[:count]]
    return sorted(([float(center[1]), float(center[0])] for center in centroids), key=lambda value: value[0])


def _maneuvers_from_word(word: list[str], n_pillars: int) -> list[str]:
    """Invert a decoded crossing word to one maneuver per pillar.

    Unrecognized per-pillar letter test_cases (decode noise outside the maneuver
    image) degrade to 'under' so the policy still produces a legal stroke.
    """

    signs: list[list[str]] = [[] for _ in range(n_pillars)]
    for letter in word:
        index = int(letter[:-1]) - 1
        if 0 <= index < n_pillars:
            signs[index].append(letter[-1])
    lookup = {
        (): "under", ("+",): "over", ("+", "+"): "loop_over", ("-",): "loop_under",
        ("+", "+", "+"): "loop_over_twice", ("-", "-"): "loop_under_twice",
    }
    return [lookup.get(tuple(test_case), "under") for test_case in signs]


@dataclass
class HeuristicVideoReader:
    """Pixels-only A3/c2 touch-order reader for the family's current assets.

    The video yields touched video instruction identities as illumination-normalized
    hue/saturation patch signatures plus a local shape kind.  Those signatures
    are matched to signatures derived from the public target observation's part
    specs; the instruction scene and its camera/poses are never supplied.  This is
    valid for current A3, B1 videos because every generated part has a unique
    material/kind pair.  It is not valid for A1/A2 occluding arms, B2 rule
    induction, arbitrary assets, or any text-dependent correction (C4c).
    """

    cheating = False
    requires_pixels = True
    last_decoded_order: list[str] = field(default_factory=list, init=False)
    last_touch_pixels: list[list[float]] = field(default_factory=list, init=False)
    last_appearances: list[dict[str, Any]] = field(default_factory=list, init=False)

    def plan(self, policy_input: Mapping[str, Any], env: Any) -> None:
        instruction = policy_input["instruction"]
        videos = instruction["videos"]
        if not videos:
            raise ValueError("HeuristicVideoReader requires a video instruction")
        parts = policy_input["test_obs"]["parts"]
        if any(str(part["id"]).startswith("pillar_") for part in parts):
            self._plan_winding(np.asarray(videos[0]), parts, env)
            return
        if any(part["spec"]["kind"] == "Workpiece" for part in parts):
            # Declared, not accidental: the appearance decoder grounds touched
            # targets by material/kind identity, and fastener_press studs are
            # identical by design — appearance carries zero bits there. A
            # geometric cross-instance decoder is future work.
            raise ValueError(
                "HeuristicVideoReader grounds targets by appearance identity; "
                "fastener_press fasteners are deliberately identical, so this "
                "reader is undefined for it and RandomTaskPolicy is the "
                "instruction-blind reference"
            )
        if any(str(part["id"]).startswith("cut_") for part in parts):
            # Declared, not accidental: this reader decodes touched identities
            # from a touch-order video. paper_cut demos are pick-carry-place
            # transport to continuous free positions; there is no touch order
            # to decode, so the reader is undefined for it.
            raise ValueError(
                "HeuristicVideoReader decodes touch order; paper_cut demos "
                "are continuous free placement, so this reader is undefined "
                "for it and RandomTaskPolicy is the instruction-blind reference"
            )
        order, pixels, appearances = decode_a3_touch_order(videos[0], parts)
        self.last_decoded_order = order
        self.last_touch_pixels = pixels
        self.last_appearances = appearances
        positions = {str(part["id"]): part["pose"]["xy"] for part in parts}
        for part_id in order:
            env.step({"goto": list(positions[part_id])})
            env.step({"touch": True})

    def _plan_winding(
        self, video: np.ndarray, parts: list[dict[str, Any]], env: Any
    ) -> None:
        """Pixels-only winding_trace reader: decode the crossing word.

        The winding class is projective-stable enough to read in image space:
        track the magenta cursor, locate the red/teal pillars in the FIRST frame
        (no trail has been drawn yet), and run the same signed-ray/reduction
        word computer on pixel coordinates with the row axis negated (image
        rows grow downward).  The decoded word inverts to one maneuver per
        pillar, which is re-grounded on the public target layout.
        """

        from vifbench.families.winding_trace.generator import route_waypoints
        from vifbench.families.winding_trace.words import crossing_word

        pillar_parts = sorted(
            (part for part in parts if str(part["id"]).startswith("pillar_")),
            key=lambda part: float(part["pose"]["xy"][0]),
        )
        n_pillars = len(pillar_parts)
        pillar_pixels = _winding_pillar_pixels(
            np.asarray(video[0], dtype=np.uint8), n_pillars
        )
        _background, track = _cursor_track(video)
        path = np.stack([track[:, 0], -track[:, 1]], axis=1)
        centers = [[float(x), -float(y)] for x, y in pillar_pixels]
        word = crossing_word(path, centers)
        maneuvers = _maneuvers_from_word(word, n_pillars)
        self.last_decoded_order = list(word)
        self.last_touch_pixels = [list(map(float, value)) for value in pillar_pixels]
        self.last_appearances = [{"maneuvers": list(maneuvers)}]
        positions = {str(part["id"]): list(part["pose"]["xy"]) for part in parts}
        points = route_waypoints(
            positions["start"],
            positions["goal"],
            [positions[str(part["id"])] for part in pillar_parts],
            maneuvers,
        )
        env.step({"goto": points[0], "speed": 0.24})
        env.step({"pen": "down"})
        for point in points[1:]:
            env.step({"goto": point, "speed": 0.24})


def _visible_color_components(
    image: np.ndarray,
    rgb: list[int],
    palette: list[list[int]],
) -> tuple[np.ndarray, np.ndarray]:
    scale = _pixel_scale(
        image.shape, base_width=160, base_height=128
    )
    area_scale = scale**2
    pixels = image.astype(float)
    shifted = pixels - pixels.min(axis=2, keepdims=True)
    chroma = shifted / np.maximum(
        np.linalg.norm(shifted, axis=2, keepdims=True), 1.0
    )
    expected = np.asarray(palette, dtype=float)
    expected -= expected.min(axis=1, keepdims=True)
    expected /= np.maximum(
        np.linalg.norm(expected, axis=1, keepdims=True), 1.0
    )
    distances = np.linalg.norm(chroma[..., None, :] - expected[None, None, :, :], axis=3)
    target_index = next(
        index for index, value in enumerate(palette) if list(value) == list(rgb)
    )
    saturation = pixels.max(axis=2) - pixels.min(axis=2)
    mask = (
        (np.argmin(distances, axis=2) == target_index)
        & (distances[..., target_index] <= 0.50)
        & (pixels.max(axis=2) >= 100.0)
        & (saturation >= 40.0)
    )
    components = [
        np.asarray(value, dtype=float)
        for value in _components(mask)
        if max(2, int(round(2 * area_scale)))
        <= len(value)
        <= int(round(250 * area_scale))
    ]
    if not components:
        raise ValueError(
            f"goal-image color {rgb} is not visibly grounded"
        )

    def span(component: np.ndarray) -> float:
        return float(np.ptp(component[:, 0]) + np.ptp(component[:, 1]))

    ring_index = max(
        range(len(components)),
        key=lambda index: (span(components[index]), len(components[index])),
    )
    ring_points = components.pop(ring_index)
    if not components:
        # A same-color object placed in its same-color ring can join the two
        # supports into one component.  Their intended centers then coincide.
        center = np.mean(ring_points, axis=0)
        xy = np.asarray([center[1], center[0]], dtype=float)
        return xy.copy(), xy.copy()
    marker_points = max(components, key=lambda value: len(value))
    ring_center = np.mean(ring_points, axis=0)
    marker_center = np.mean(marker_points, axis=0)
    return (
        np.asarray([marker_center[1], marker_center[0]], dtype=float),
        np.asarray([ring_center[1], ring_center[0]], dtype=float),
    )


@dataclass
class GoalImageMatcher:
    """Pixels-only organize image-instruction heuristic.

    The policy reads only the goal image from the supplied video.  Saturated identity
    marks ground primitive objects and ring colors ground receptacles. Realistic
    objects use the publicly declared catalog's rendered shape/texture
    appearances, matched to object pixels inside visible receptacle borders.
    Minimum-cost matching recovers the demonstrated end-state correspondence.
    It then transfers that correspondence to the public test observation.
    """

    cheating = False
    requires_pixels = True
    last_assignment: dict[str, str] = field(default_factory=dict, init=False)
    last_obj_pixels: dict[str, list[float]] = field(default_factory=dict, init=False)
    last_receptacle_pixels: dict[str, list[float]] = field(default_factory=dict, init=False)
    last_appearance_costs: dict[str, dict[str, float]] = field(default_factory=dict, init=False)

    def plan(self, policy_input: Mapping[str, Any], env: Any) -> None:
        instruction = policy_input["instruction"]
        videos = instruction["videos"]
        if not videos or not len(videos[-1]):
            raise ValueError("GoalImageMatcher requires a video frame")
        image = np.asarray(videos[-1][-1])
        test_obs = policy_input["test_obs"]
        if any(
            str(obj["id"]).startswith("cut_")
            for obj in test_obs.get("objects", ())
        ):
            # Declared, not accidental: paper_cut's terminal frame does carry
            # the full answer, but this decoder recovers an object-to-receptacle
            # assignment and paper_cut places at continuous receptacle-free
            # positions. A geometric free-placement matcher is future work.
            raise ValueError(
                "GoalImageMatcher recovers object-to-receptacle assignments; "
                "paper_cut places at continuous receptacle-free positions, so this "
                "matcher is undefined for it"
            )
        if "objects" not in test_obs or "receptacles" not in test_obs:
            # Declared, not accidental: this policy reads the demonstrated
            # terminal state. touch_in_order leaves the scene
            # unchanged, so every task of a test case shares one terminal frame
            # and an image-instruction policy carries zero bits about which task it
            # was given. Its accuracy there is chance by construction, which
            # RandomTaskPolicy already measures; running it would report a
            # number that looks empirical but is a tautology.
            raise ValueError(
                "GoalImageMatcher is defined only for families whose terminal "
                "state differs across tasks (organize); terminal states "
                "are identical in this family, so an image-instruction policy is "
                "structurally blind and RandomTaskPolicy is the chance "
                "reference"
            )
        objects = [
            {
                "id": str(obj["id"]),
                "spec": dict(obj["spec"]),
                "pose": dict(obj["pose"]),
            }
            for obj in test_obs["objects"]
        ]
        receptacles = [dict(receptacle) for receptacle in test_obs["receptacles"]]
        if any(obj["spec"].get("asset_ref") for obj in objects):
            from .goal_image_assets import realistic_goal_assignment

            assignment, obj_pixels, receptacle_pixels, costs = realistic_goal_assignment(image, objects, receptacles)
            self.last_assignment = assignment
            self.last_obj_pixels = obj_pixels
            self.last_receptacle_pixels = receptacle_pixels
            self.last_appearance_costs = costs
            self._place_assignment(env, objects, receptacles, assignment)
            return
        self.last_appearance_costs = {}
        image = np.asarray(image, dtype=np.uint8)
        obj_colors = [list(obj["spec"]["identity_rgb"]) for obj in objects]
        receptacle_colors = [list(receptacle["rgb"]) for receptacle in receptacles]
        if len({tuple(value) for value in obj_colors}) != len(obj_colors):
            raise ValueError("GoalImageMatcher requires unique object identity colors")
        if len({tuple(value) for value in receptacle_colors}) != len(receptacle_colors):
            raise ValueError("GoalImageMatcher requires unique receptacle identity colors")
        palette = []
        for value in [*obj_colors, *receptacle_colors]:
            if value not in palette:
                palette.append(value)
        visible = {
            tuple(rgb): _visible_color_components(image, rgb, palette)
            for rgb in palette
        }
        obj_pixels = {
            obj["id"]: visible[tuple(obj["spec"]["identity_rgb"])][0]
            for obj in objects
        }
        receptacle_pixels = {
            str(receptacle["id"]): visible[tuple(receptacle["rgb"])][1]
            for receptacle in receptacles
        }
        ordered_objects = sorted(obj_pixels)
        ordered_receptacles = sorted(receptacle_pixels)
        best: tuple[float, tuple[str, ...]] | None = None
        for permutation in itertools.permutations(ordered_receptacles):
            cost = sum(
                float(
                    np.linalg.norm(
                        obj_pixels[obj_id] - receptacle_pixels[receptacle_id]
                    )
                )
                for obj_id, receptacle_id in zip(ordered_objects, permutation)
            )
            candidate = (cost, tuple(permutation))
            if best is None or candidate < best:
                best = candidate
        assert best is not None
        assignment = {
            obj_id: receptacle_id
            for obj_id, receptacle_id in zip(ordered_objects, best[1])
        }
        self.last_assignment = assignment
        self.last_obj_pixels = {
            key: value.tolist() for key, value in obj_pixels.items()
        }
        self.last_receptacle_pixels = {
            key: value.tolist() for key, value in receptacle_pixels.items()
        }
        self._place_assignment(env, objects, receptacles, assignment)

    @staticmethod
    def _place_assignment(env: Any, objects: list[dict], receptacles: list[dict], assignment: dict[str, str]) -> None:
        test_objects = {obj["id"]: obj for obj in objects}
        test_receptacles = {str(receptacle["id"]): receptacle for receptacle in receptacles}
        for obj_id in sorted(assignment):
            env.step({"goto": list(test_objects[obj_id]["pose"]["xy"])})
            env.step({"pick": True})
            env.step({"goto": list(test_receptacles[assignment[obj_id]]["xy"])})
            env.step({"place": True})


__all__ = [
    "GoalImageMatcher",
    "HeuristicVideoReader",
    "InstructionBlindPolicy",
    "MLLMPlannerPolicy",
    "OracleAdapter",
    "RandomTaskPolicy",
    "decode_a3_touch_order",
]

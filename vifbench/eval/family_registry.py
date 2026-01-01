"""Task routing shared by the evaluation runner and the audit entry points.

The runner (:mod:`vifbench.eval.runner`) is the source of truth for which
environment, oracle, evaluator and materializer a family uses on a execution_backend.
``scripts/audit_sweep.py`` and ``scripts/sim_check.py`` used to carry their own
nine-family tables that hard-coded ``SpecTabletopEnv`` / ``render_demo_result``
and silently omitted cloth_fold, bookcase_shelves, box_modules and desk_lamp.
This module exposes the runner's routing to those scripts so an
audit exercises the same environment the evaluation would, and so a family that
the runner supports but an audit forgets is a test failure, not a quiet gap.

Nothing here changes evaluator thresholds, controllers, assets or recorder
semantics; it only resolves *which* objects evaluation uses.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

from vifbench.core.axes import Cell, a1_co, c1_text

# Literal registry, kept in sync with scripts/eval_run.py, scripts/sim_check.py
# and scripts/preview_family.py (scripts/inventory_source.py reads those literals
# by AST; tests assert equality so the copies cannot drift).
VARIANT_MISSION_TYPES = {
    "jump_start": {"d7"},
    "wandwork": {"d5"},
    "pour_manner": {"d2"},
    "coloring": {"d10"},
    "touch_in_order": {"d1", "d2", "d6", "d7"},
    "organize": {"d7"},
    "block_build": {"d7"},
    "train_cargo": {"d7"},
    "paper_cut": {"d3"},
    "box_modules": {"d7"},
    "bookcase_shelves": {"d7"},
    "desk_lamp": {"d7"},
}

# A family is a kind of operation; registry keys select its success criteria.
FAMILY_VARIANTS: dict[str, tuple[str, ...]] = {
    "jump_start": ("jump_start",),
    "wandwork": ("wandwork",),
    "pour_manner": ("pour_manner",),
    "coloring": ("coloring",),
    # kept as is
    "touch_in_order": ("touch_in_order",),
    "paper_cut": ("paper_cut",),
    "box_modules": ("box_modules",),
    "bookcase_shelves": ("bookcase_shelves",),
    "desk_lamp": ("desk_lamp",),

    # WP-TV-REMOTE

    # WP-WINDING (renamed from cable_harness)

    # WP-FASTENER

    # WP-ORGANIZE
    "organize": ("organize",),

    # WP-BLOCK-LARGE
    "block_build": ("block_build",),
    "train_cargo": ("train_cargo",),
}

# Python package of a registry key, when it is not ``vifbench.families.<key>``
# (the Tasks of a merged Family live in the Family's package).
VARIANT_PACKAGES: dict[str, str] = {
    # WP-TV-REMOTE


    # WP-FASTENER

    # WP-ORGANIZE
    "organize": "vifbench.families.organize",
}


def family_package(family: str) -> str:
    """Dotted module path of a registry key's package."""

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family}")
    return VARIANT_PACKAGES.get(family, f"vifbench.families.{family}")


EXECUTION_BACKENDS = ("spec", "robot")

# How a family's video instruction media are produced.  ``script_replay`` families
# render video instruction scripts through ``vifbench.envs.demo_video.render_demo_result``
# (the tabletop family).  ``family_materializer`` families own their demo renderer
# and do not call render_demo_result (box_modules/bookcase_shelves/desk_lamp/
# paper_cut v2 realistic room renders, cloth_fold's own renderer).
DEMO_MODES = {
    "jump_start": "family_materializer",
    "wandwork": "family_materializer",
    "pour_manner": "family_materializer",
    "coloring": "family_materializer",
    "touch_in_order": "script_replay",
    "organize": "family_materializer",
    "block_build": "family_materializer",
    "train_cargo": "family_materializer",
    "paper_cut": "family_materializer",
    "box_modules": "family_materializer",
    "bookcase_shelves": "family_materializer",
    "desk_lamp": "family_materializer",
}

# Generator dataclass per family. Constructing it runs only the family's declared
# cell guards (``__post_init__``), so a family/cell combination can be validated
# before any sampling, calibration or rendering. A ValueError raised *here* is
# a declared exclusion; a ValueError raised later, during generation, is not.
GENERATOR_CLASSES = {
    "jump_start": "JumpStartGenerator",
    "wandwork": "WandworkGenerator",
    "pour_manner": "PourMannerGenerator",
    "coloring": "ColoringGenerator",
    "touch_in_order": "TouchInOrderGenerator",
    "organize": "OrganizeGenerator",
    "block_build": "BlockBuildGenerator",
    "train_cargo": "TrainCargoGenerator",
    "paper_cut": "PaperCutGenerator",
    "box_modules": "BoxModulesGenerator",
    "bookcase_shelves": "BookcaseShelvesGenerator",
    "desk_lamp": "DeskLampGenerator",
}

# The evaluation runner gates cloth_fold only on oracle-measured calibrated
# test_cases (runner._require_calibrated_cloth); every other family gates the plain
# generator output.
GATE_GENERATORS = {family: "generate_test_case" for family in VARIANT_MISSION_TYPES}


@dataclass(frozen=True)
class ExecutionBackendSupport:
    """Whether ``execution_backend`` is a real, distinct execution path for a family/cell."""

    family: str
    cell: str
    execution_backend: str
    supported: bool
    reason: str | None
    # True when the execution_backend name is accepted but resolves to the *same*
    # environment as the other execution_backend.  Such rows must never be reported as a
    # separate robot qualification.  (No live family uses it since the
    # 2026-10-12 consolidation archived rope_route; audits still honour it.)
    alias_of: str | None = None


def family_names() -> tuple[str, ...]:
    return tuple(VARIANT_MISSION_TYPES)


def mission_types(family: str) -> tuple[str, ...]:
    try:
        return tuple(sorted(VARIANT_MISSION_TYPES[family]))
    except KeyError as exc:
        raise ValueError(f"unknown benchmark family: {family!r}") from exc


def _stub_test_case(family: str, cell: Cell | str | None = None, seed: int = 0) -> Any:
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    task = SimpleNamespace(mission={"family": family}, cell=parsed)
    table = {"mode": "gripper"} if family == "organize" else {}
    return SimpleNamespace(tasks=[task], test_scene=SimpleNamespace(seed=seed, table=table))


def components(family: str) -> tuple[Any, Any, Callable[..., Any]]:
    """(oracle class, evaluator class, materializer) exactly as the runner resolves them."""

    from vifbench.eval import runner

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    return runner._family_components(_stub_test_case(family))


def _touch_mainline_axis_error(cell: Cell) -> str | None:
    # These axes are not supported by the touch parser of this release.
    if cell.a == "a2h_human":
        return "touch_in_order a2h is not supported in this release"
    return None


def generate_touch_mainline(seed: int, cell: Cell | str, **kwargs: Any) -> Any:
    """Use the owned touch generator with its current supported axes."""

    import importlib

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    axis_error = _touch_mainline_axis_error(parsed)
    if axis_error is not None:
        raise ValueError(axis_error)
    if "split" in kwargs:
        raise ValueError("touch_in_order does not support a split argument")
    module = importlib.import_module(family_package("touch_in_order"))
    return module.generate_test_case(seed, cell, **kwargs)


def gate_generator(family: str) -> Callable[..., Any]:
    """The test_case generator the runner evaluates against (calibrated for cloth)."""

    import importlib

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if family == "touch_in_order":
        return generate_touch_mainline
    module = importlib.import_module(family_package(family))
    return getattr(module, GATE_GENERATORS[family])


# Tasks whose c4a cells are the text + video split (vifbench.core.c4a); each
# package exports ``c4a_certificate(test_case)``.
C4A_TEXT_VIDEO_FAMILIES = ("fastener_press", "pour_manner", "wandwork")



def c4a_label(family: str) -> str | None:
    """How a family's c4a cells are reported: "c4a", or None (no c4a)."""

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if family in C4A_TEXT_VIDEO_FAMILIES:
        return "c4a"
    return None


def c4a_certifier(family: str) -> Callable[[Any], dict[str, Any]] | None:
    """The family's text + video c4a certificate, or None when it has none."""

    import importlib

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if family not in C4A_TEXT_VIDEO_FAMILIES:
        return None
    return getattr(importlib.import_module(family_package(family)), "c4a_certificate")


def demo_mode(family: str) -> str:
    try:
        return DEMO_MODES[family]
    except KeyError as exc:
        raise ValueError(f"unknown benchmark family: {family!r}") from exc


@dataclass(frozen=True)
class CellSupport:
    """Result of the family's own declared cell guards, evaluated without sampling."""

    family: str
    cell: str
    supported: bool
    reason: str | None


def declared_cell_support(family: str, cell: Cell | str, **generation_kwargs: Any) -> CellSupport:
    """Run the family's declared cell guards (generator ``__post_init__``) only.

    ``generation_kwargs`` are the opt-in style keywords the generator's
    dataclass accepts (``object_style``). No test_case is sampled.
    """

    import importlib

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    mission_type = parsed.format().rsplit(".", 1)[-1]
    if mission_type not in VARIANT_MISSION_TYPES[family]:
        return CellSupport(family, parsed.format(), False, f"{family} does not register mission type {mission_type}")
    # CONS-D2: retain main's touch axis contract at the integration boundary.
    if family == "touch_in_order":
        axis_error = _touch_mainline_axis_error(parsed)
        if axis_error is not None:
            return CellSupport(family, parsed.format(), False, axis_error)
    module = importlib.import_module(f"{family_package(family)}.generator")
    generator_class = getattr(module, GENERATOR_CLASSES[family])
    try:
        generator_class(parsed, **generation_kwargs)
    except ValueError as exc:
        return CellSupport(family, parsed.format(), False, str(exc))
    return CellSupport(family, parsed.format(), True, None)


def materializer_support(family: str, cell: Cell | str) -> CellSupport:
    """Modalities a family's materializer declares unsupported.

    Anything not listed here that fails inside the materializer is a render
    failure, never an exclusion.
    """

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    return CellSupport(family, parsed.format(), True, None)


def execution_backend_support(family: str, cell: Cell | str, execution_backend: str) -> ExecutionBackendSupport:
    """Describe the runner's execution_backend routing for one family/cell without building an env.

    The rules restate ``vifbench.eval.runner._env`` / ``robot_env_class_for_family``;
    ``tests/test_family_registry.py`` checks them against the runner with fake
    environment classes so the two cannot diverge silently.
    """

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if execution_backend not in EXECUTION_BACKENDS:
        raise ValueError("execution_backend must be 'spec' or 'robot'")
    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    text = parsed.format()
    if family == "jump_start" and execution_backend == "spec":
        return ExecutionBackendSupport(family,text,execution_backend,False,
                                       "jump_start requires native robot physics")
    if family == "switchboard" and execution_backend == "spec":
        return ExecutionBackendSupport(family,text,execution_backend,False,
                                       "switchboard requires native robot physics")
    if family in ("coloring", "wandwork") and execution_backend != "robot":
        return ExecutionBackendSupport(family, text, execution_backend, False, f"{family} requires the physical robot execution backend")
    if family == "pour_manner" and execution_backend == "spec":
        return ExecutionBackendSupport(family, text, execution_backend, False, "pour_manner requires native robot execution")
    if family == "cloth_fold":
        if execution_backend == "spec":
            return ExecutionBackendSupport(family, text, execution_backend, True, None)
        return ExecutionBackendSupport(family, text, execution_backend, False, "cloth_fold Stage 1 supports only the MuJoCo spec execution_backend")
    if family == "organize" and execution_backend == "spec":
        return ExecutionBackendSupport(family,text,execution_backend,False,"settled organize requires robot execution")
    if execution_backend == "spec":
        return ExecutionBackendSupport(family, text, execution_backend, family not in ("block_build", "train_cargo"),
            "block_build requires physical Panda execution" if family in ("block_build", "train_cargo") else None)
    from vifbench.eval import runner

    if runner.robot_env_class_for_family(family) is None:
        return ExecutionBackendSupport(family, text, execution_backend, False, f"{family} has no robot environment")
    return ExecutionBackendSupport(family, text, execution_backend, True, None)


def spec_env_name(family: str, cell: Cell | str) -> str:
    """Name of the spec-execution_backend environment class the runner would construct."""

    parsed = Cell.parse(cell) if isinstance(cell, str) else cell
    if family == "cloth_fold":
        return "ClothFoldEnv"
    if family == "desk_lamp":
        return "LampSpecEnv"
    return "SpecTabletopEnv"


def env_class_name(family: str, cell: Cell | str, execution_backend: str, test_case: Any | None = None) -> str | None:
    """Class name the runner would construct, without constructing it (None if unsupported)."""

    from vifbench.eval import runner

    support = execution_backend_support(family, cell, execution_backend)
    if not support.supported:
        return None
    if execution_backend == "spec" or support.alias_of == "spec":
        return spec_env_name(family, cell)
    end_effector = None
    if family in ("organize", "block_build", "train_cargo") and test_case is not None:
        # Mirror runner._env exactly: a generated scene resolves its mode with
        # a "suction" fallback; without a test_case the runner default applies.
        table = getattr(getattr(test_case, "test_scene", None), "table", None) or {}
        end_effector = str(table.get("mode", "gripper" if family in ("organize", "block_build", "train_cargo") else "suction"))
    env_type = runner.robot_env_class_for_family(family, end_effector)
    return None if env_type is None else env_type.__name__


def demo_fps(family: str) -> tuple[float, str]:
    """Frame rate of the videos a family materializer returns, and where it is declared.

    box_modules / bookcase_shelves / desk_lamp / paper_cut own renderers declaring FPS=20;
    the tabletop family renders at ``vifbench.envs.tabletop.VIDEO_FPS``; cloth
    renders one frame per executed step and declares no rate, so the tabletop
    rate is an assumption for export only, stated as such.
    """

    import importlib

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if family == "wandwork":
        return 20., "vifbench.families.wandwork.generator.DEMO_FPS"
    if family == "coloring":
        return 20., "vifbench.families.coloring.generator.DEMO_FPS"
    if family in ("box_modules", "bookcase_shelves", "desk_lamp", "paper_cut", "block_build", "train_cargo"):
        render = importlib.import_module(f"vifbench.families.{family}.render")
        return float(render.FPS), f"vifbench.families.{family}.render.FPS"
    if family in ("pour_manner", "switchboard", "jump_start"):
        return 20., f"{family} native control frequency"
    if family == "organize":
        return 20.0, "vifbench.families.organize.render.FPS"
    if family == "touch_in_order":
        from vifbench.families.touch_in_order.generator import DEMO_FPS

        return float(DEMO_FPS), "vifbench.families.touch_in_order.generator.DEMO_FPS"
    from vifbench.envs.tabletop import VIDEO_FPS

    if family == "cloth_fold":
        return float(VIDEO_FPS), "assumed vifbench.envs.tabletop.VIDEO_FPS; cloth materializer declares no frame rate"
    return float(VIDEO_FPS), "vifbench.envs.tabletop.VIDEO_FPS"


def generation_provenance(family: str, seed: int, cell: Cell | str) -> dict[str, Any] | None:
    """What a gate generation depends on besides the seed (cloth calibration cache).

    Returns None for families whose generator is a pure function of the seed.
    For cloth_fold it reports whether the calibrated artefact already existed,
    so a determinism pass can be read for what it is: equality of a cached
    test_case on reload, not fresh calibration repeatability.
    """

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if family != "cloth_fold":
        return None
    from vifbench.families.cloth_fold.generator import calibration_cache_path

    path = calibration_cache_path(seed, cell)
    return {
        "calibration_cache_path": str(path),
        "cache_hit_before_generation": path.exists(),
        "determinism_note": (
            "cloth determinism compares the calibrated test_case across regeneration; with a cache hit "
            "both sides reload the same artefact, so this is not independent calibration reproducibility"
        ),
    }


def make_env(family: str, execution_backend: str, test_case: Any, *, camera_size: int | None = None) -> Any:
    """Construct the environment evaluation would use for ``test_case`` on ``execution_backend``.

    Delegates to ``runner._env`` so audits exercise the runner's routing. When
    ``camera_size`` is given and the resolved robot class accepts
    ``camera_width``/``camera_height`` (the tabletop robot family), the env is
    built with that reduced camera exactly as sim_check historically did; other
    environments ignore it.
    """

    from vifbench.eval import runner

    if family not in VARIANT_MISSION_TYPES:
        raise ValueError(f"unknown benchmark family: {family!r}")
    if camera_size is not None and execution_backend == "robot":
        support = execution_backend_support(family, test_case.tasks[0].cell, execution_backend)
        if support.supported and support.alias_of is None and family not in ("box_modules", "desk_lamp"):
            end_effector = (
                str(test_case.test_scene.table.get("mode", "gripper" if family in ("block_build", "train_cargo") else "suction"))
                if family in ("organize", "block_build", "train_cargo")
                else None
            )
            env_type = runner.robot_env_class_for_family(family, end_effector)
            params = inspect.signature(env_type.__init__).parameters if env_type is not None else {}
            if "camera_width" in params and "camera_height" in params:
                return env_type(seed=test_case.test_scene.seed, camera_width=camera_size, camera_height=camera_size)
    return runner._env(execution_backend, test_case)


def env_factory(family: str, execution_backend: str, test_case: Any, *, camera_size: int | None = None) -> Callable[[], Any]:
    """Zero-argument factory for ``vifbench.core.gates`` that routes like evaluation."""

    return lambda: make_env(family, execution_backend, test_case, camera_size=camera_size)


__all__ = [
    "EXECUTION_BACKENDS",
    "ExecutionBackendSupport",
    "C4A_TEXT_VIDEO_FAMILIES",
    "CellSupport",
    "GENERATOR_CLASSES",
    "DEMO_MODES",
    "GATE_GENERATORS",
    "VARIANT_MISSION_TYPES",
    "VARIANT_PACKAGES",
    "execution_backend_support",
    "c4a_certifier",
    "c4a_label",
    "components",
    "declared_cell_support",
    "demo_fps",
    "demo_mode",
    "env_class_name",
    "env_factory",
    "mission_types",
    "gate_generator",
    "generation_provenance",
    "make_env",
    "materializer_support",
    "spec_env_name",
    "family_names",
    "family_package",
]


ARCHIVED_FAMILIES = ("switchboard",)

def mainline_family_names():
    """Keeps archived routing available without including it in new cohorts."""
    return tuple(name for name in family_names() if name not in ARCHIVED_FAMILIES)

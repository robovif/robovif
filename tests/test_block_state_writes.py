from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK_FAMILY_ROOT = ROOT / "vifbench" / "families" / "block_build"
SCANNED_PATHS = tuple(sorted(BLOCK_FAMILY_ROOT.glob("*.py")))
BLOCK_ORACLE_PATH = BLOCK_FAMILY_ROOT / "oracle.py"
DIRECT_MUJOCO_STATE_ATTRIBUTES = {"qpos", "qvel", "xpos"}
BLOCK_STATE_KEYS = {
    "pose",
    "xy",
    "z",
    "yaw",
    "held",
    "support_set",
    "stable",
    "toppled",
}
STATE_LIKE_NAMES = {"block", "part", "token", "semantic_token", "semantic_part"}


def _contains_direct_mujoco_state_attribute(target: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Attribute) and node.attr in DIRECT_MUJOCO_STATE_ATTRIBUTES
        for node in ast.walk(target)
    )


def _constant_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _subscript_keys(target: ast.AST) -> set[str]:
    keys: set[str] = set()
    for node in ast.walk(target):
        if isinstance(node, ast.Subscript):
            key = _constant_key(node.slice)
            if key is not None:
                keys.add(key)
    return keys


def _base_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(target):
        if isinstance(node, ast.Name):
            names.add(node.id)
    return names


def _assignment_targets(tree: ast.AST) -> list[ast.AST]:
    targets: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets.extend(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets.append(node.target)
        elif isinstance(node, ast.AugAssign):
            targets.append(node.target)
    return targets


def test_block_family_does_not_write_direct_mujoco_block_state():
    violations: list[str] = []
    for path in SCANNED_PATHS:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        # The family now owns the simulator. Reset may set the initial arm
        # posture; IK may pose scratch data. Execution methods may only apply
        # torques, so no object state can be written after reset.
        for function in (
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            if path.name == "environment.py" and function.name in {"reset", "_ik"}:
                continue
            if path.name == "oracle.py" and function.name in {
                "_grasp",
                "_cube_destination_rotation",
                "_ingress_clear",
            }:
                # Collision planning uses a separate MjData, never env.data.
                for target in _assignment_targets(function):
                    if _contains_direct_mujoco_state_attribute(target):
                        segment = ast.get_source_segment(source, target) or ""
                        assert segment.startswith("scratch.")
                continue
            for target in _assignment_targets(function):
                if _contains_direct_mujoco_state_attribute(target):
                    violations.append(
                        f"{path.name}:{target.lineno}:{ast.get_source_segment(source, target)}"
                    )
    assert violations == []


def test_block_oracle_does_not_mutate_block_state_after_reset():
    source = BLOCK_ORACLE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(BLOCK_ORACLE_PATH))
    violations: list[str] = []
    for target in _assignment_targets(tree):
        keys = _subscript_keys(target)
        if not keys.intersection(BLOCK_STATE_KEYS):
            continue
        if not _base_names(target).intersection(STATE_LIKE_NAMES):
            continue
        segment = ast.get_source_segment(source, target) or "<unknown>"
        violations.append(
            f"{BLOCK_ORACLE_PATH.relative_to(ROOT)}:{target.lineno}:{segment}"
        )

    assert violations == []

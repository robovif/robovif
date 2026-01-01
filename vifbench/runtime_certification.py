"""Whether this process runs in the certified runtime (the image built from ``env/``).

Step budgets and validation receipts were measured in one runtime: Python, MuJoCo, robosuite and the robot assets
named in each receipt. Outside that runtime the receipts' runtime fields differ.

* For ``block_build``, if only the host C compiler/binutils/libc toolchain differs while the native collider C sources,
  MuJoCo engine binary/headers, compiler flags, Python/package versions and robot assets all match, the run defaults to
  a one-time warning and stamps every result ``"certified_runtime": false`` (set ``VIF_STRICT_TOOLCHAIN_RECEIPT=1`` to
  require an identical host C toolchain).
* For all other runtime mismatches (or under ``VIF_STRICT_TOOLCHAIN_RECEIPT=1``), loading refuses by default. With
  ``VIF_UNCERTIFIED_RUNTIME=1`` (``robovif-eval --uncertified-runtime``) the mismatch is reported once per receipt, the
  run continues, and every result written by the run is stamped ``"certified_runtime": false``, whether or not this
  subfamily's receipts noticed a difference: only the image is certified. A changed *source* hash is always an error.
"""
from __future__ import annotations

from copy import deepcopy
import os
import warnings

VARIABLE = "VIF_UNCERTIFIED_RUNTIME"
STRICT_TOOLCHAIN_VARIABLE = "VIF_STRICT_TOOLCHAIN_RECEIPT"
_TOOLCHAIN_FIELDS = (
    "engine_path",
    "link_directory",
    "compiler",
    "compile_dependencies_sha256",
    "build_environment",
    "link_libraries",
)
_MISMATCHES: list[str] = []


def allowed() -> bool:
    return os.environ.get(VARIABLE) == "1"


def strict_toolchain() -> bool:
    return os.environ.get(STRICT_TOOLCHAIN_VARIABLE, "").strip() == "1"


def warn_uncertified(message: str) -> None:
    """Warn once and remember that this run is uncertified (stamping certified_runtime=false)."""
    if message not in _MISMATCHES:
        _MISMATCHES.append(message)
        warnings.warn(f"uncertified runtime: {message}; results are stamped certified_runtime=false", stacklevel=2)


def runtime_mismatch(message: str) -> None:
    """Raise, or (with the uncertified-runtime flag) warn and remember that this run is uncertified."""
    if not allowed():
        raise RuntimeError(f"{message} (run inside the image built from env/, or pass --uncertified-runtime)")
    warn_uncertified(message)


def toolchain_only_mismatch(recorded, current) -> bool:
    """True when two block_build runtime receipts differ only in host C toolchain / install path."""
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    left, right = deepcopy(recorded), deepcopy(current)
    first, second = left.get("box_distance_fix"), right.get("box_distance_fix")
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    first_identity, second_identity = first.get("identity"), second.get("identity")
    if not isinstance(first_identity, dict) or not isinstance(second_identity, dict):
        return False
    if any(identity.get("schema") != "block_build.scoped_box_collider.v1"
           for identity in (first_identity, second_identity)):
        return False
    for box in (first, second):
        digest = box.get("library_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return False
    for box, identity in ((first, first_identity), (second, second_identity)):
        for key in _TOOLCHAIN_FIELDS:
            identity.pop(key, None)
        box.pop("library_sha256", None)
    return left == right


def block_build_runtime_mismatch(recorded, current, message: str) -> None:
    """Warn and stamp uncertified on host C toolchain mismatch; otherwise enforce runtime_mismatch."""
    if not strict_toolchain() and toolchain_only_mismatch(recorded, current):
        warn_uncertified(
            f"{message} (host C toolchain differs; set {STRICT_TOOLCHAIN_VARIABLE}=1 "
            "to require an identical host gcc/binutils/libc toolchain)"
        )
        return
    runtime_mismatch(message)


def mismatches() -> list[str]:
    return list(_MISMATCHES)


def certified() -> bool:
    """False for every result of a run started with the uncertified-runtime flag or any runtime mismatch."""
    return not allowed() and not _MISMATCHES

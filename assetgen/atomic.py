from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable


def atomic_write_if_missing(path: str | Path, writer: Callable[[Path], None]) -> bool:
    target = Path(path)
    if target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=target.suffix,
        dir=target.parent,
    )
    os.close(fd)
    temporary_path: Path | None = Path(temporary)
    try:
        if target.exists():
            return False
        writer(temporary_path)
        if target.exists():
            return False
        os.replace(temporary_path, target)
        temporary_path = None
        return True
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def atomic_write_text_if_missing(path: str | Path, text: str) -> bool:
    return atomic_write_if_missing(
        path,
        lambda temporary: temporary.write_text(text),
    )

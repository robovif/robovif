from __future__ import annotations

from typing import Any

from vifbench.core.axes import c2_video, c4c_corrective

def shape_text(heights: tuple[int, ...]) -> str:
    """The column heights spelled out left to right: compact, but the
    honest verbal cost of naming the arrangement still shows (the listener
    must count columns and hold one digit per column). The column count is
    the episode's own -- five on hard, three on easy -- so the sentence
    never contradicts the scene it describes."""
    listed = ", ".join(str(h) for h in heights)
    return (
        f"Restack the boxes so the {len(heights)} columns are {listed} boxes tall, "
        "from left to right (0 means that column ends up empty)."
    )


def corrective_text(heights: tuple[int, ...]) -> str:
    body = shape_text(heights)
    return "The video is only a default arrangement. Instead, " + body[0].lower() + body[1:]


def compile_text(cell: Any, heights: tuple[int, ...]) -> str | None:
    if cell.c == c2_video:
        return None
    if cell.c == c4c_corrective:
        return corrective_text(heights)
    return shape_text(heights)


__all__ = ["compile_text", "corrective_text", "shape_text"]

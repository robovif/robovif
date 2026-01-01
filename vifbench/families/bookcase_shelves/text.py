from __future__ import annotations

from typing import Any

from vifbench.core.axes import c2_video, c4c_corrective

from .common import ROWS_PER_COLUMN, parse_slot


def _ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(n, f"{n}th")


_COLUMN_NAME = {"l": "left", "r": "right"}


def slots_text(target_slots: list[str]) -> str:
    """Slots spelled out as column + ordinal-from-bottom: the honest cost
    of naming positions in language when the two columns' heights are
    offset (a bare height would be ambiguous; a bare row index would not
    transfer across columns)."""
    phrases = []
    for name in sorted(target_slots):
        column, row = parse_slot(name)
        phrases.append(
            f"the {_COLUMN_NAME[column]} column's {_ordinal(row + 1)} slot from the bottom"
        )
    body = phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + f", and {phrases[-1]}"
    return (
        f"Install {len(target_slots)} shelf boards into the bookcase: {body} "
        f"(each column has {ROWS_PER_COLUMN} slots; the two columns' slot "
        "heights are offset, so matching heights across columns is not possible)."
    )


def corrective_text(target_slots: list[str]) -> str:
    body = slots_text(target_slots)
    return "The video is only a default arrangement. Instead, " + body[0].lower() + body[1:]


def compile_text(cell: Any, target_slots: list[str]) -> str | None:
    if cell.c == c2_video:
        return None
    if cell.c == c4c_corrective:
        return corrective_text(target_slots)
    return slots_text(target_slots)


__all__ = ["compile_text", "corrective_text", "slots_text"]

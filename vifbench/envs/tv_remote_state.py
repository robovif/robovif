"""Shared TV state and display updates for the fingertip and cursor backends."""
from __future__ import annotations

import copy
from typing import Any


SEGMENTS = {
    0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc",
    5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg",
}


class MechanicalPressLatch:
    """Disarm a key through contact chatter until a physical 10 mm lift."""

    def __init__(self) -> None:
        self.release_heights: dict[str, float] = {}

    def observe(self, eef_z: float, contact_id: str | None) -> None:
        for key_id, height in list(self.release_heights.items()):
            if contact_id != key_id and eef_z > height:
                del self.release_heights[key_id]

    def consume(self, key_id: str, cap_top_z: float, eef_z: float) -> bool:
        if key_id in self.release_heights:
            return False
        # Some robot grippers expose an EE site above the finger pads. Anchor
        # release to its realized first-contact height as well as the key top
        # so losing contact at the same height never rearms a key.
        self.release_heights[key_id] = max(cap_top_z, eef_z) + 0.010
        return True


def initial_state(table: dict[str, Any]) -> dict[str, Any] | None:
    config = table.get("tv_remote")
    if config is None:
        return None
    state = copy.deepcopy(config)
    state.update(presses=[], invalid_presses=0)
    return state


def record_press(state: dict[str, Any] | None, part_id: str | None) -> dict[str, Any]:
    """Apply one actually attributed touch, never the authored part-id hint."""
    if state is None:
        return {}
    from vifbench.families.tv_remote.state import transition

    key = next((key for key in state["keys"] if key["id"] == part_id), None)
    valid = key is not None and not key.get("broken", False)
    press = {"id": part_id, "label": None if key is None else key["label"], "valid": valid}
    state["presses"].append(press)
    if valid:
        state["channel"], state["volume"] = transition(
            int(state["channel"]), int(state["volume"]), str(key["label"])
        )
    else:
        state["invalid_presses"] += 1
    return {"tv_remote_press": copy.deepcopy(press)}


def display_ids(model: Any, state: dict[str, Any] | None, *, robot: bool) -> tuple[list[int], list[int]]:
    if state is None:
        return [], []
    import mujoco

    display = state["display"]
    def ids(part_id: str, count: int) -> list[int]:
        prefix = f"vif_part_{part_id}_solid_" if robot else f"geom_{part_id}_"
        result = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{i}") for i in range(count)]
        if any(value < 0 for value in result):
            raise RuntimeError(f"TV readout is missing preallocated geoms for {part_id}")
        return result
    return ids(display["segment_part_id"], 7), ids(display["led_part_id"], 10)


def update_display(model: Any, state: dict[str, Any] | None, ids: tuple[list[int], list[int]]) -> None:
    if state is None:
        return
    active = SEGMENTS[int(state["channel"])]
    for segment, geom_id in zip("abcdefg", ids[0]):
        model.geom_rgba[geom_id] = [0.30, 1.0, 0.46, 1.0] if segment in active else [0.025, 0.07, 0.04, 1.0]
    for index, geom_id in enumerate(ids[1]):
        model.geom_rgba[geom_id] = [0.24, 0.72, 1.0, 1.0] if index < int(state["volume"]) else [0.025, 0.055, 0.08, 1.0]


def script_state_at(scene: Any, script: list[dict[str, Any]], time: float) -> dict[str, Any] | None:
    """Cursor display replay with the spec execution backend's spatial attribution."""
    state = initial_state(scene.table)
    if state is None:
        return None
    import math
    from .tabletop import footprint_radius

    xy = scene.table.get("start_marker", [-0.20, -0.15])
    previous_time = 0.0
    for row in script:
        end_time = float(row["t"])
        is_touch = row.get("touch") is True or row.get("event") == "touch"
        duration = max(end_time - previous_time, 0.0)
        if is_touch and "goto" not in row and "xy" not in row:
            press_offset = duration / 2.0
            if "hold" in row:
                hold = max(0.0, float(row["hold"]))
                press_offset = min(0.25, max((duration - hold) / 2.0, 0.0))
            if previous_time + press_offset > time:
                break
        elif end_time > time:
            break
        if "goto" in row or "xy" in row:
            xy = row.get("goto", row.get("xy"))
        if is_touch:
            candidates = []
            for spec, pose in scene.parts:
                if spec.get("collision") is False:
                    continue
                distance = math.hypot(xy[0] - pose["xy"][0], xy[1] - pose["xy"][1])
                if distance <= footprint_radius(spec):
                    candidates.append((distance, str(spec["id"])))
            part_id = min(candidates, default=(math.inf, None), key=lambda item: (item[0], item[1]))[1]
            record_press(state, part_id)
        if end_time > time:
            break
        previous_time = end_time
    return state

"""Deterministic 2D top-down schematic instruction renderer for Touch Spatial.

Draws every toy on the table as a circle seen from above, marks the robot's side
at the bottom, numbers the target toys in press order, and connects consecutive
targets with arrows. Requires only Pillow and NumPy (no MuJoCo simulator).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_SIZE = 224
DEFAULT_TABLE_HALF_EXTENTS = (0.24, 0.20)  # (hx along +x away from robot, hy along +y to robot's left)

# Palette aligned with the paper's schematic protocol (Appendix: Schematic Instructions).
_BG_RGB = (255, 255, 255)
_TABLE_FILL = (247, 248, 250)
_TABLE_OUTLINE = (196, 203, 211)
_DISTRACTOR_FILL = (239, 242, 245)
_DISTRACTOR_OUTLINE = (183, 191, 200)
_TARGET_FILL = (239, 245, 250)
_TARGET_OUTLINE = (35, 82, 122)
_NUMBER_RGB = (26, 58, 87)
_ARROW_RGB = (75, 100, 122)
_LABEL_RGB = (83, 96, 108)


def _load_font(pixel_size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[Path] = []
    try:
        import matplotlib

        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        candidates.append(font_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except Exception:
        pass
    system_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates.extend([
        Path("/usr/share/fonts/truetype/dejavu") / system_name,
        Path("/usr/share/fonts/dejavu") / system_name,
    ])
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=pixel_size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=pixel_size)
    except TypeError:
        return ImageFont.load_default()


def _extract_scene_poses(scene: Any) -> tuple[dict[str, tuple[float, float]], tuple[float, float]]:
    if isinstance(scene, Mapping):
        raw_parts = scene.get("parts", ())
        table = scene.get("table", {})
        positions: dict[str, tuple[float, float]] = {}
        for item in raw_parts:
            spec = item["spec"]
            xy = item["pose"]["xy"]
            positions[str(spec["id"])] = (float(xy[0]), float(xy[1]))
    else:
        raw_parts = getattr(scene, "parts", ())
        table = getattr(scene, "table", {}) or {}
        positions = {}
        for spec, pose in raw_parts:
            xy = pose["xy"]
            positions[str(spec["id"])] = (float(xy[0]), float(xy[1]))
    raw_size = table.get("size", DEFAULT_TABLE_HALF_EXTENTS)
    table_size = (float(raw_size[0]), float(raw_size[1]))
    return positions, table_size


def render_schematic_from_poses(
    positions: Mapping[str, tuple[float, float]],
    order: Sequence[str],
    *,
    table_size: tuple[float, float] = DEFAULT_TABLE_HALF_EXTENTS,
    size: int = DEFAULT_SIZE,
    supersample: int = 4,
) -> np.ndarray:
    """Render a deterministic ``uint8[size, size, 3]`` top-down schematic from toy ``(x, y)`` poses.

    Table frame convention: ``+x`` points away from the robot (top of image) and
    ``+y`` points to the robot's left (left of image). ``table_size`` gives the
    table half-extents ``(hx, hy)`` in metres.
    """
    if size < 32:
        raise ValueError("size must be at least 32")
    if supersample < 1:
        raise ValueError("supersample must be at least 1")
    hx, hy = float(table_size[0]), float(table_size[1])
    if hx <= 0.0 or hy <= 0.0:
        raise ValueError("table_size half-extents must be positive")
    order_list = [str(part_id) for part_id in order]
    missing = [part_id for part_id in order_list if part_id not in positions]
    if missing:
        raise ValueError(f"target ids missing from scene positions: {missing}")

    scale = int(supersample)
    canvas_px = int(size) * scale
    image = Image.new("RGB", (canvas_px, canvas_px), _BG_RGB)
    draw = ImageDraw.Draw(image)

    # Isotropic 1:1 metric table rectangle centered horizontally, leaving room at bottom for "ROBOT SIDE".
    top_margin = 0.032 * canvas_px
    bottom_reserve = 0.125 * canvas_px
    table_h = canvas_px - top_margin - bottom_reserve
    table_w = table_h * (hy / hx)
    if table_w > 0.92 * canvas_px:
        table_w = 0.92 * canvas_px
        table_h = table_w * (hx / hy)
    x0 = 0.5 * (canvas_px - table_w)
    y0 = top_margin
    x1 = x0 + table_w
    y1 = y0 + table_h

    corner_r = max(2, int(round(0.032 * canvas_px)))
    border_w = max(1, int(round(0.006 * canvas_px)))
    draw.rounded_rectangle([x0, y0, x1, y1], radius=corner_r, fill=_TABLE_FILL, outline=_TABLE_OUTLINE, width=border_w)

    def to_pixel(xy: tuple[float, float]) -> tuple[float, float]:
        x, y = float(xy[0]), float(xy[1])
        u = (-y + hy) / (2.0 * hy)
        v = (hx - x) / (2.0 * hx)
        return x0 + u * table_w, y0 + v * table_h

    centers = {str(part_id): to_pixel(xy) for part_id, xy in positions.items()}
    target_set = set(order_list)

    r_distractor = 0.044 * canvas_px
    r_target = 0.056 * canvas_px
    distractor_w = max(1, int(round(0.006 * canvas_px)))
    target_w = max(2, int(round(0.011 * canvas_px)))

    # 1. Distractor toys (unnumbered circles).
    for part_id in sorted(centers):
        if part_id in target_set:
            continue
        cx, cy = centers[part_id]
        draw.ellipse(
            [cx - r_distractor, cy - r_distractor, cx + r_distractor, cy + r_distractor],
            fill=_DISTRACTOR_FILL,
            outline=_DISTRACTOR_OUTLINE,
            width=distractor_w,
        )

    # 2. Directed arrows joining consecutive targets in press order.
    arrow_w = max(1, int(round(0.0085 * canvas_px)))
    head_len = 0.038 * canvas_px
    head_half_w = 0.022 * canvas_px
    gap = 0.009 * canvas_px
    for src_id, dst_id in zip(order_list[:-1], order_list[1:]):
        sx, sy = centers[src_id]
        dx_pt, dy_pt = centers[dst_id]
        vx, vy = dx_pt - sx, dy_pt - sy
        dist = math.hypot(vx, vy)
        if dist <= 1e-6:
            continue
        ux, uy = vx / dist, vy / dist
        start_x = sx + ux * (r_target + gap * 0.5)
        start_y = sy + uy * (r_target + gap * 0.5)
        tip_x = dx_pt - ux * (r_target + gap)
        tip_y = dy_pt - uy * (r_target + gap)
        span = math.hypot(tip_x - start_x, tip_y - start_y)
        if span <= 1e-6:
            continue
        eff_head_len = min(head_len, span * 0.65)
        eff_head_w = head_half_w * (eff_head_len / head_len)
        base_x = tip_x - ux * eff_head_len
        base_y = tip_y - uy * eff_head_len
        if span > eff_head_len:
            draw.line([(start_x, start_y), (base_x, base_y)], fill=_ARROW_RGB, width=arrow_w)
        px_perp, py_perp = -uy, ux
        triangle = [
            (tip_x, tip_y),
            (base_x + px_perp * eff_head_w, base_y + py_perp * eff_head_w),
            (base_x - px_perp * eff_head_w, base_y - py_perp * eff_head_w),
        ]
        draw.polygon(triangle, fill=_ARROW_RGB)

    # 3. Numbered target circles drawn on top of arrow shafts.
    num_font = _load_font(max(8, int(round(0.068 * canvas_px))), bold=True)
    for step_idx, part_id in enumerate(order_list, start=1):
        cx, cy = centers[part_id]
        draw.ellipse(
            [cx - r_target, cy - r_target, cx + r_target, cy + r_target],
            fill=_TARGET_FILL,
            outline=_TARGET_OUTLINE,
            width=target_w,
        )
        label = str(step_idx)
        bbox = draw.textbbox((0, 0), label, font=num_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = cx - 0.5 * tw - bbox[0]
        ty = cy - 0.5 * th - bbox[1]
        draw.text((tx, ty), label, fill=_NUMBER_RGB, font=num_font)

    # 4. Bottom orientation label.
    side_font = _load_font(max(8, int(round(0.056 * canvas_px))), bold=False)
    side_text = "ROBOT SIDE"
    sb = draw.textbbox((0, 0), side_text, font=side_font)
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]
    sx = 0.5 * canvas_px - 0.5 * sw - sb[0]
    sy = y1 + 0.5 * (canvas_px - y1) - 0.5 * sh - sb[1]
    draw.text((sx, sy), side_text, fill=_LABEL_RGB, font=side_font)

    if scale > 1:
        image = image.resize((int(size), int(size)), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def render_schematic(
    task: Any,
    *,
    size: int = DEFAULT_SIZE,
    source: str = "instruction",
    supersample: int = 4,
) -> np.ndarray:
    """Render the 224 x 224 top-down schematic instruction for a ``touch_in_order/spatial`` Task.

    By default (``source="instruction"``), toy coordinates are read from the task's
    instruction scene (matching the paper protocol); pass ``source="test"`` to draw
    the test environment's coordinates directly.
    """
    if source == "instruction":
        scenes = task.instruction_spec.get("instruction_scenes") or ()
        if not scenes:
            raise ValueError("task has no instruction_scenes; pass source='test' to use test_scene")
        scene = scenes[0]
    elif source == "test":
        scene = task.test_scene
    else:
        raise ValueError("source must be 'instruction' or 'test'")
    order = task.mission.get("order")
    if not order:
        raise ValueError("task.mission has no 'order' sequence")
    positions, table_size = _extract_scene_poses(scene)
    return render_schematic_from_poses(
        positions,
        order,
        table_size=table_size,
        size=size,
        supersample=supersample,
    )


__all__ = ["DEFAULT_SIZE", "render_schematic", "render_schematic_from_poses"]

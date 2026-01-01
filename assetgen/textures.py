"""Deterministic procedural material textures (numpy → PNG).

Every generator takes an explicit seed; identical (params, seed) must give
byte-identical pixels — appearance is a controlled experimental factor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from assetgen.atomic import atomic_write_if_missing


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _save(path: str | Path, arr: np.ndarray) -> None:
    image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    atomic_write_if_missing(path, image.save)


def brushed_metal(seed: int = 0, size: int = 512, base: float = 132.0, contrast: float = 46.0) -> np.ndarray:
    g = _rng(seed)
    streaks = np.cumsum(g.normal(0, 1, (size, 1)), axis=0)
    streaks = (streaks - streaks.min()) / (np.ptp(streaks) + 1e-9) * contrast
    fine = np.cumsum(g.normal(0, 6, (size, size)), axis=1) / np.sqrt(np.arange(1, size + 1))
    v = np.clip(base + streaks + fine, base - contrast, base + contrast + 20)
    return np.stack([v, v, v * 1.04], -1)


def wood(seed: int = 0, size: int = 512, rings: float = 16.0, tint=(168, 128, 88)) -> np.ndarray:
    g = _rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    warp = np.sin(yy * 14 + np.cumsum(g.normal(0, 0.03, size))[:, None]) * 0.3
    ring = np.sin((xx * rings + warp + yy * 0.6) * np.pi * 2)
    grain = np.cumsum(g.normal(0, 0.05, (size, size)), axis=0) * 0.02
    v = (ring * 0.5 + 0.5) * 0.10 + 0.62 + grain
    return np.stack([v * tint[0], v * tint[1], v * tint[2]], -1)


def powder_coat(seed: int = 0, size: int = 512, rgb=(38, 118, 128)) -> np.ndarray:
    g = _rng(seed)
    noise = g.normal(0, 6, (size, size, 1))
    speck = (g.random((size, size, 1)) > 0.995) * g.uniform(18, 40)
    return np.asarray(rgb)[None, None, :] + noise + speck


def _rubber_cap_luminance(seed: int, size: int) -> np.ndarray:
    g = _rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    rr = np.sqrt((yy - size / 2) ** 2 + (xx - size / 2) ** 2) / (size / 2)
    return 30 + 70 * np.exp(-rr * 2.2) + g.normal(0, 3, (size, size))


def rubber_cap(seed: int = 0, size: int = 512, rgb_scale=(1.1, 0.35, 0.3)) -> np.ndarray:
    v = _rubber_cap_luminance(seed, size)
    return np.stack([v * s for s in rgb_scale], -1)


MATERIAL_BASE_RGB = {
    "alu": (132, 132, 137),
    "oak": (168, 128, 88),
    "powder_teal": (38, 118, 128),
    "powder_red": (168, 52, 44),
    "powder_sand": (206, 186, 148),
}

CAP_TINT_SCALE = 0.55
CAP_TEXTURE_PREFIX = "rubber_cap_"


def cap_texture_name(material: str) -> str:
    return f"{CAP_TEXTURE_PREFIX}{material}"


def is_cap_texture(name: str) -> bool:
    return name.startswith(CAP_TEXTURE_PREFIX)


def material_rubber_cap(
    seed: int = 0,
    size: int = 512,
    rgb=(38, 118, 128),
    tint_scale: float = CAP_TINT_SCALE,
) -> np.ndarray:
    v = _rubber_cap_luminance(seed, size) / 100.0
    tint = np.asarray(rgb)[None, None, :] * tint_scale
    return tint * v[:, :, None]


def _material_rubber_cap_generator(rgb):
    return lambda seed=0, size=512: material_rubber_cap(seed, size, rgb=rgb)


GENERATORS = {
    "alu": brushed_metal,
    "oak": wood,
    "powder_teal": lambda seed=0: powder_coat(
        seed, rgb=MATERIAL_BASE_RGB["powder_teal"]
    ),
    "powder_red": lambda seed=0: powder_coat(
        seed, rgb=MATERIAL_BASE_RGB["powder_red"]
    ),
    "powder_sand": lambda seed=0: powder_coat(
        seed, rgb=MATERIAL_BASE_RGB["powder_sand"]
    ),
    "rubber_cap": rubber_cap,
}

GENERATORS.update(
    {
        cap_texture_name(material): _material_rubber_cap_generator(rgb)
        for material, rgb in MATERIAL_BASE_RGB.items()
    }
)


def render_bank(out_dir: str | Path, seed: int = 0, names: list[str] | None = None) -> dict[str, str]:
    """Write the texture bank; returns material name -> filename."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name in names or sorted(GENERATORS):
        arr = GENERATORS[name](seed=seed)
        fn = f"{name}_{seed}.png"
        _save(out / fn, arr)
        written[name] = fn
    return written

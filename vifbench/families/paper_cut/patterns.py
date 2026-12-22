"""Procedural chuanghua (window paper-cut) patterns for `paper_cut` v2.

Connectivity is BY CONSTRUCTION: every family carries a protected symmetric
skeleton (fold-line spokes, rim band, centre disc, body outline) that cuts
may not enter, and randomized families are rejection-sampled until the red
region is a single 4-connected component.  The verifier only verifies -- it
never repairs (no hairline bridges; owner decision 2026-08-22).

The family ships four fixed motifs (`MOTIFS`): a 6-fold doily, a 12-fold
doily, a fish and a bold-cut 福.  Their masks are cached in
`assets/chuanghua_masks.npz` (bit-packed, ~40 KB each) so the benchmark
never needs a CJK font at run time; `family_masks` reads the cache.  The
generators are kept for regeneration and for dev-time exploration
(`python -m vifbench.families.paper_cut.patterns --write-cache`), and they
depend only on numpy and Pillow.  The 福 glyph needs a CJK font
(`VIF_CJK_FONT`, or one of `FONT_CANDIDATES`).

Ported from the approved 2026-08-22 concept generator (`chuanghua_patterns.py`);
the cached masks reproduce it bit-for-bit (see tests/test_paper_cut_assets.py).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = 560                                  # mask resolution (pixels per side)
ASSET_DIR = Path(__file__).resolve().parent / "assets"
CACHE = ASSET_DIR / "chuanghua_masks.npz"
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)

# The four family motifs: id -> (family, kwargs).  Order = cutout index.
MOTIFS: dict[str, tuple[str, dict]] = {
    "doily6": ("doily", {"seed": 31, "folds": 6}),
    "doily12": ("doily", {"seed": 54, "folds": 12}),
    "fish": ("fish", {"seed": 3}),
    "fu": ("char_yang", {"ch": "福"}),
}
MOTIF_IDS = tuple(MOTIFS)


# --------------------------------------------------------------- primitives
def _grid():
    yy, xx = np.mgrid[0:S, 0:S]
    x = (xx - S / 2) / (S / 2)
    y = -(yy - S / 2) / (S / 2)
    return x, y


def _ellipse(x, y, cx, cy, a, b, rot=0.0):
    dx, dy = x - cx, y - cy
    u = dx * math.cos(rot) + dy * math.sin(rot)
    v = -dx * math.sin(rot) + dy * math.cos(rot)
    return (u / a) ** 2 + (v / b) ** 2 < 1


def _tri(x, y, p1, p2, p3):
    def half(pa, pb):
        return (pb[0] - pa[0]) * (y - pa[1]) - (pb[1] - pa[1]) * (x - pa[0])

    d1, d2, d3 = half(p1, p2), half(p2, p3), half(p3, p1)
    return ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))


def _seg(x, y, p1, p2, w):
    px, py = p2[0] - p1[0], p2[1] - p1[1]
    L2 = px * px + py * py
    t = np.clip(((x - p1[0]) * px + (y - p1[1]) * py) / L2, 0, 1)
    return (x - p1[0] - t * px) ** 2 + (y - p1[1] - t * py) ** 2 < w * w


# ------------------------------------------------------- connectivity tools
def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected component labels (0 = background), numpy + Pillow only.
    Same semantics as scipy.ndimage.label with the default cross structure."""
    m = np.asarray(mask) > 0.5
    im = Image.fromarray(m.astype(np.int32), mode="I")   # 32-bit so labels never wrap
    labels = np.zeros(m.shape, np.int32)
    n = 0
    remaining = m.copy()
    while True:
        idx = np.argwhere(remaining)
        if len(idx) == 0:
            break
        r, c = int(idx[0][0]), int(idx[0][1])
        n += 1
        fill_value = n + 1                          # distinct from 0/1
        ImageDraw.floodfill(im, (c, r), fill_value)  # 4-connected
        filled = np.asarray(im) == fill_value
        labels[filled] = n
        remaining &= ~filled
    return labels, n


def n_components(mask: np.ndarray) -> int:
    return label_components(mask)[1]


def despeckle(mask: np.ndarray, min_px: int = 30) -> np.ndarray:
    """Drop sub-30px aliasing specks (invisible; not a structural repair)."""
    m = np.asarray(mask) > 0.5
    labels, n = label_components(m)
    if n <= 1:
        return m.astype(float)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_px
    keep[0] = False
    return keep[labels].astype(float)


def _dilate_cross(m: np.ndarray, iterations: int) -> np.ndarray:
    """Binary dilation with the 3x3 cross (scipy's default structure)."""
    out = m.copy()
    for _ in range(iterations):
        d = out.copy()
        d[1:, :] |= out[:-1, :]
        d[:-1, :] |= out[1:, :]
        d[:, 1:] |= out[:, :-1]
        d[:, :-1] |= out[:, 1:]
        out = d
    return out


def _sample_connected(fn: Callable[[int], np.ndarray], seed: int, tries: int = 60) -> np.ndarray:
    for k in range(tries):
        m = despeckle(fn(seed + 1000 * k))
        if n_components(m) == 1:
            return m
    raise RuntimeError(f"no single-component sample after {tries} tries (seed {seed})")


# ----------------------------------------------------------------- families
def doily(seed: int, folds: int = 8) -> np.ndarray:
    def gen(sd):
        rng = np.random.default_rng(sd)
        x, y = _grid()
        r = np.sqrt(x * x + y * y)
        th = np.arctan2(y, x) % (2 * math.pi)
        sector = 2 * math.pi / folds
        tf = th % sector
        tf = np.minimum(tf, sector - tf)
        n_scal = rng.integers(2, 4)
        r_out = 0.92 - 0.06 * np.cos(tf / sector * 2 * math.pi * n_scal)
        paper = r < r_out
        skel = (tf < 0.05) | (r > r_out - 0.10) | (r < 0.14)
        cuts = np.zeros_like(paper)
        fx, fy = r * np.cos(tf), r * np.sin(tf)
        for _ in range(rng.integers(6, 10)):
            rr_ = rng.uniform(0.18, 0.80)
            ta = rng.uniform(0.03, sector / 2)
            cx, cy = rr_ * math.cos(ta), rr_ * math.sin(ta)
            w = rng.uniform(0.03, 0.10)
            h = w * rng.uniform(0.5, 2.0)
            rot = rng.uniform(0, math.pi)
            dx, dy = fx - cx, fy - cy
            u = dx * math.cos(rot) + dy * math.sin(rot)
            v = -dx * math.sin(rot) + dy * math.cos(rot)
            cuts |= (u / w) ** 2 + (v / h) ** 2 < 1
        for _ in range(rng.integers(1, 3)):
            rc = rng.uniform(0.28, 0.72)
            wd = rng.uniform(0.012, 0.028)
            cuts |= np.abs(r - rc) < wd
        return (paper & ~(cuts & ~skel)).astype(float)

    return _sample_connected(gen, seed)


def square_flower(seed: int) -> np.ndarray:
    def gen(sd):
        rng = np.random.default_rng(sd)
        x, y = _grid()
        a, b = np.abs(x), np.abs(y)
        u, v = np.maximum(a, b), np.minimum(a, b)
        n_saw = rng.integers(3, 6)
        edge = 0.88 - 0.05 * np.abs(np.sin(v / (u + 1e-6) * n_saw * math.pi))
        paper = u < edge
        skel = (v < 0.045) | (u - v < 0.045) | (u > edge - 0.09) | (u < 0.13)
        cuts = np.zeros_like(paper)
        for _ in range(rng.integers(6, 11)):
            cu = rng.uniform(0.16, 0.72)
            cv = rng.uniform(0.02, cu * 0.9)
            w = rng.uniform(0.03, 0.09)
            h = w * rng.uniform(0.5, 1.8)
            rot = rng.uniform(0, math.pi)
            du, dv = u - cu, v - cv
            uu = du * math.cos(rot) + dv * math.sin(rot)
            vv = -du * math.sin(rot) + dv * math.cos(rot)
            cuts |= (uu / w) ** 2 + (vv / h) ** 2 < 1
        rc = rng.uniform(0.35, 0.55)
        cuts |= np.abs(np.sqrt(x * x + y * y) - rc) < rng.uniform(0.012, 0.022)
        return (paper & ~(cuts & ~skel)).astype(float)

    return _sample_connected(gen, seed)


def fish(seed: int) -> np.ndarray:
    def gen(sd):
        rng = np.random.default_rng(sd)
        x, y = _grid()
        body = _ellipse(x, y, -0.15, 0, 0.52, 0.30)
        tail = _tri(x, y, (0.28, 0), (0.85, 0.40), (0.66, 0.02)) |\
            _tri(x, y, (0.28, 0), (0.85, -0.40), (0.66, -0.02))
        dorsal = _tri(x, y, (-0.38, 0.24), (0.10, 0.24), (-0.10, 0.48))
        belly = _tri(x, y, (-0.28, -0.26), (0.06, -0.26), (-0.08, -0.44))
        m = body | tail | dorsal | belly
        eye = _ellipse(x, y, -0.45, 0.07, 0.055, 0.055) &\
            ~_ellipse(x, y, -0.47, 0.09, 0.042, 0.042)
        m &= ~eye
        gill = _ellipse(x, y, -0.30, 0, 0.30, 0.24) & ~_ellipse(x, y, -0.36, 0, 0.30, 0.24)\
            & (np.abs(y) < 0.20)
        m &= ~gill
        for i in range(3):
            for j in range(4 + (i % 2)):
                cx = -0.18 + j * 0.13 - (i % 2) * 0.06
                cy = 0.16 - i * 0.15
                if (cx + 0.15) ** 2 / 0.44 ** 2 + cy ** 2 / 0.24 ** 2 < 1:
                    cres = _ellipse(x, y, cx, cy, 0.05, 0.05) &\
                        ~_ellipse(x, y, cx - 0.02, cy + 0.02, 0.05, 0.05)
                    m &= ~cres
        tailcut = _ellipse(x, y, 0.62, 0, 0.09, 0.14, rot=0.4) |\
            _ellipse(x, y, 0.62, 0, 0.09, 0.14, rot=-0.4)
        m &= ~tailcut
        if rng.uniform() < 0.5:
            m = m[:, ::-1]
        return m.astype(float)

    return _sample_connected(gen, seed)


def butterfly(seed: int) -> np.ndarray:
    def gen(sd):
        rng = np.random.default_rng(sd)
        x, y = _grid()
        ax = np.abs(x)
        uw = _ellipse(ax, y, 0.36, 0.16, 0.36, 0.28, rot=-0.35)
        lw = _ellipse(ax, y, 0.26, -0.30, 0.24, 0.20, rot=0.25)
        body = _ellipse(x, y, 0, -0.02, 0.055, 0.30)
        head = _ellipse(x, y, 0, 0.32, 0.07, 0.07)
        ant = _seg(x, y, (0.03, 0.36), (0.16, 0.58), 0.016) |\
            _seg(x, y, (-0.03, 0.36), (-0.16, 0.58), 0.016)
        m = uw | lw | body | head | ant
        skel = _ellipse(x, y, 0, -0.02, 0.10, 0.34) |\
            (_ellipse(ax, y, 0.36, 0.16, 0.36, 0.28, rot=-0.35) &
             ~_ellipse(ax, y, 0.34, 0.15, 0.31, 0.23, rot=-0.35)) |\
            (_ellipse(ax, y, 0.26, -0.30, 0.24, 0.20, rot=0.25) &
             ~_ellipse(ax, y, 0.25, -0.29, 0.20, 0.16, rot=0.25))
        cuts = np.zeros_like(m)
        for _ in range(rng.integers(3, 6)):
            cx = rng.uniform(0.18, 0.55)
            cy = rng.uniform(-0.42, 0.36)
            w = rng.uniform(0.03, 0.085)
            h = w * rng.uniform(0.6, 1.6)
            rot = rng.uniform(0, math.pi)
            cuts |= _ellipse(ax, y, cx, cy, w, h, rot)
        return (m & ~(cuts & ~skel)).astype(float)

    return _sample_connected(gen, seed)


def lantern(seed: int) -> np.ndarray:
    def gen(sd):
        x, y = _grid()
        body = (np.abs(x / 0.55) ** 2.4 + np.abs((y - 0.02) / 0.40) ** 2.4) < 1
        cap = (np.abs(x) < 0.30) & (y > 0.38) & (y < 0.54)
        base = (np.abs(x) < 0.30) & (y < -0.34) & (y > -0.50)
        hang = (np.abs(x) < 0.022) & (y > 0.50) & (y < 0.70)
        tas = (np.abs(x) < 0.018) & (y < -0.46) & (y > -0.70)
        knot = _ellipse(x, y, 0, -0.70, 0.05, 0.05)
        m = body | cap | base | hang | tas | knot
        rib_zone = body & (np.abs(y - 0.02) < 0.30)
        for xi in (-0.324, -0.162, 0.0, 0.162, 0.324):
            m &= ~((np.abs(x - xi) < 0.016) & rib_zone)
        return m.astype(float)

    return _sample_connected(gen, seed)


def cjk_font_path() -> str | None:
    env = os.environ.get("VIF_CJK_FONT")
    if env and Path(env).is_file():
        return env
    for cand in FONT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return None


def _glyph(ch: str, frac: float = 0.52) -> np.ndarray:
    font = cjk_font_path()
    if font is None:
        raise RuntimeError(
            "character motifs need a CJK font: set VIF_CJK_FONT to a .otf/.ttf/.ttc "
            "(the shipped cache in assets/chuanghua_masks.npz does not need one)")
    im = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(im)
    f = ImageFont.truetype(font, int(S * frac))
    bb = dr.textbbox((0, 0), ch, font=f)
    dr.text((S / 2 - (bb[0] + bb[2]) / 2, S / 2 - (bb[1] + bb[3]) / 2), ch, font=f, fill=255)
    return np.asarray(im) > 128


def char_yang(ch: str, frac: float = 0.60) -> np.ndarray:
    """Positive-cut character: dilate (cross structure) until the strokes
    merge naturally into one piece."""
    m = _glyph(ch, frac)
    for _ in range(16):
        if n_components(m.astype(float)) == 1:
            break
        m = _dilate_cross(m, 2)
    if n_components(m.astype(float)) != 1:
        raise RuntimeError(f"character {ch!r} did not merge into one component")
    return despeckle(m.astype(float))


FAMILIES: dict[str, Callable[..., np.ndarray]] = {
    "doily": doily,
    "square_flower": square_flower,
    "fish": fish,
    "butterfly": butterfly,
    "lantern": lantern,
    "char_yang": char_yang,
}


# ------------------------------------------------------------- family motifs
def generate_motif(motif_id: str) -> np.ndarray:
    family, kwargs = MOTIFS[motif_id]
    mask = FAMILIES[family](**kwargs)
    if n_components(mask) != 1:
        raise RuntimeError(f"motif {motif_id}: not a single component")
    return mask


def write_cache(path: Path = CACHE) -> dict[str, np.ndarray]:
    masks = {k: generate_motif(k) for k in MOTIF_IDS}
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = {k: np.packbits(v > 0.5, axis=None) for k, v in masks.items()}
    np.savez_compressed(path, shape=np.array([S, S]), **packed)
    return masks


def family_masks(path: Path = CACHE) -> dict[str, np.ndarray]:
    """The four shipped motif masks (float 0/1, S x S), from the cache."""
    with np.load(path) as mission:
        shape = tuple(int(v) for v in mission["shape"])
        out = {}
        for k in MOTIF_IDS:
            bits = np.unpackbits(mission[k])[: shape[0] * shape[1]]
            out[k] = bits.reshape(shape).astype(float)
    return out


# ---------------------------------------------------------- shape overlap
_LOWRES: dict[str, np.ndarray] = {}
OVERLAP_PX_M = 0.0025                     # raster pitch of the overlap test (m)


def _lowres(motif_id: str, size_m: float, gap_m: float = 0.0) -> np.ndarray:
    """Boolean raster of a motif at `size_m`, dilated by `gap_m` (cached)."""
    from PIL import ImageFilter

    key = f"{motif_id}:{size_m:.4f}:{gap_m:.4f}"
    if key not in _LOWRES:
        if "__masks" not in _LOWRES:
            _LOWRES["__masks"] = family_masks()  # type: ignore[assignment]
        n = max(2, int(round(size_m / OVERLAP_PX_M)))
        im = Image.fromarray((_LOWRES["__masks"][motif_id] > 0.5).astype(np.uint8) * 255).resize((n, n), Image.BOX)
        arr = np.asarray(im) > 60
        if gap_m > 0:
            g = int(round(gap_m / OVERLAP_PX_M))
            arr = np.asarray(Image.fromarray(arr.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * g + 1))) > 0
        _LOWRES[key] = arr
    return _LOWRES[key]


def motifs_overlap(a: str, xy_a, size_a: float, b: str, xy_b, size_b: float, gap_m: float = 0.01) -> bool:
    """True when the two motifs' actual red areas (a dilated by `gap_m`)
    intersect when centred at xy_a / xy_b (metres, x right, y up).  Shape
    aware: a round doily's bounding-box corners are air, so this admits
    tighter packings than an AABB test."""
    A = _lowres(a, size_a, gap_m)
    B = _lowres(b, size_b, 0.0)
    px = OVERLAP_PX_M
    ca = (int(round(xy_a[0] / px)), int(round(-xy_a[1] / px)))   # raster rows go down
    cb = (int(round(xy_b[0] / px)), int(round(-xy_b[1] / px)))
    ax0, ay0 = ca[0] - A.shape[1] // 2, ca[1] - A.shape[0] // 2
    bx0, by0 = cb[0] - B.shape[1] // 2, cb[1] - B.shape[0] // 2
    x0, x1 = max(ax0, bx0), min(ax0 + A.shape[1], bx0 + B.shape[1])
    y0, y1 = max(ay0, by0), min(ay0 + A.shape[0], by0 + B.shape[0])
    if x0 >= x1 or y0 >= y1:
        return False
    return bool((A[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0] & B[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]).any())


def coverage(mask: np.ndarray) -> float:
    """Red-area fraction of the S x S square (a cheap shape signature)."""
    return float((np.asarray(mask) > 0.5).mean())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-cache", action="store_true", help="regenerate assets/chuanghua_masks.npz")
    ap.add_argument("--out", type=Path, default=CACHE)
    args = ap.parse_args()
    if args.write_cache:
        masks = write_cache(args.out)
        for k, v in masks.items():
            print(f"{k}: coverage {coverage(v):.3f}, components {n_components(v)}")
        print("wrote", args.out, f"({args.out.stat().st_size} bytes)")
    else:
        for k, v in family_masks().items():
            print(f"{k}: coverage {coverage(v):.3f}, components {n_components(v)}")

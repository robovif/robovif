"""The approved round-three artwork, shade identities, and region pairing rule."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ASSETS = Path(__file__).with_name('assets')
CATALOG = json.loads((ASSETS / 'catalog.json').read_text())
PICTURES = tuple(CATALOG['pictures'])
SHADES = CATALOG['shades']
PALETTES = CATALOG['palettes']
FAMILIES = ('blues', 'greens', 'reds_pinks', 'yellows_oranges', 'purples', 'browns_greys')
PAGE_SIZE = .330
PAGE_Z = .010
FILL_SECONDS = .30


def regions(picture):
    return tuple(CATALOG['pictures'][picture]['regions'])


def heldout_units():
    return tuple((picture, region, f'{family}_{(p+r)%8}')
        for p,picture in enumerate(PICTURES) for r,region in enumerate(regions(picture))
        for family in FAMILIES)

RESERVED = frozenset(heldout_units())


def novel_pairs(picture, assignments):
    return {(picture, r, s) for r,s in assignments.items()} & RESERVED


@lru_cache(maxsize=7)
def artwork(picture):
    labels = np.array(Image.open(ASSETS / f'{picture}_regions.png'), dtype=np.uint8)
    lines = np.array(Image.open(ASSETS / f'{picture}_lines.png'), dtype=np.uint8)
    labels.flags.writeable = lines.flags.writeable = False
    return labels, lines


def region_at(picture, page_xy, world_xy):
    """Top-surface contact point -> semantic region; outlines/background -> None."""
    uv = np.array([.5,.5]) + (np.asarray(world_xy)-page_xy)/PAGE_SIZE * [-1,1]
    if not np.isfinite(uv).all() or np.any(uv<0) or np.any(uv>=1):
        return None
    labels,_ = artwork(picture)
    col,row = np.floor(uv * labels.shape[0]).astype(int)
    value = int(labels[row,col])
    return regions(picture)[value-1] if value else None


@lru_cache(maxsize=42)
def touch_pixel(picture, region):
    labels,_ = artwork(picture)
    depth = distance_transform_edt(labels == regions(picture).index(region)+1)
    row,col = np.unravel_index(np.argmax(depth),depth.shape)
    return (int(col),int(row),float(depth[row,col])*PAGE_SIZE/labels.shape[0])


def touch_point(scene, region):
    col,row,_ = touch_pixel(scene.table['picture'], region)
    n = artwork(scene.table['picture'])[0].shape[0]
    return np.r_[np.asarray(scene.table['page_xy']) + (np.array([col+.5,row+.5])/n-.5)*[-PAGE_SIZE,PAGE_SIZE], PAGE_Z]


def rgb(shade):
    value=SHADES[shade]
    return np.array([int(value[i:i+2],16) for i in (1,3,5)],dtype=np.uint8)

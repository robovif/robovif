"""Shared wooden-piece palette and geometry primitives (metres)."""

COLORS = ("red", "blue", "yellow", "green", "orange", "purple")
HELDOUT_PAIRS = tuple(zip(COLORS, COLORS[1:]))  # lower -> upper / reading order
RGBA = dict(
    zip(
        COLORS,
        (
            (0.83, 0.12, 0.12, 1),
            (0.08, 0.30, 0.77, 1),
            (0.98, 0.83, 0.12, 1),
            (0.10, 0.58, 0.27, 1),
            (0.96, 0.39, 0.04, 1),
            (0.53, 0.18, 0.69, 1),
        ),
    )
)
RGBA.update(
    wood=(0.66, 0.46, 0.27, 1),
    cream=(0.88, 0.82, 0.68, 1),
    dark=(0.055, 0.058, 0.06, 1),
    mat=(0.43, 0.56, 0.45, 1),
    roof=(0.30, 0.24, 0.19, 1),
    path=(0.73, 0.63, 0.48, 1),
)

def box(size, xyz=None, color="wood", *, visual=False, name=None):
    return dict(
        type="box",
        size=list(size),
        xyz=list(xyz or (0, 0, size[2] / 2)),
        rgba=list(RGBA[color]),
        visual=visual,
        name=name,
    )


def crate_geoms(label, size=(.060,.038,.030)):
    """Option B: identical neutral battens; identity is only top-face paint."""
    length,width,height=size
    geoms=[box(size,color="wood"),
           box([.048,.026,.00004],[0,0,height+.00002],label,visual=True,name="top_label")]
    for side in (-1,1):
        for x in (-.021,0,.021):
            geoms.append(box([.002,.0004,.024],[x,side*width/2,height/2],"cream",visual=True))
    return geoms

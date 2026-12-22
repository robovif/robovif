"""MuJoCo preview adapter for compiled part bundles (verification only).

This is the one simulator-touching module, used to eyeball and regression-
render bundles; benchmark integration lives in the (future) v2 repo.
Requires MUJOCO_GL configured by the caller (osmesa on headless boxes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .parts import Part
from .textures import render_bank


def preview_scene(
    parts: list[tuple[Part, tuple[float, float], float]],
    out_png: str | Path,
    seed: int = 0,
    size: tuple[int, int] = (560, 460),
    table_material: str = "oak",
) -> np.ndarray:
    """Render parts ((part, (x, y), yaw_deg)) on a table; returns the frame."""
    import mujoco

    work = Path(out_png).parent / "_preview_assets"
    work.mkdir(parents=True, exist_ok=True)
    needed = sorted({table_material} | {p.material for p, _, _ in parts}
                    | {getattr(p, "cap_material") for p, _, _ in parts if hasattr(p, "cap_material")})
    textures = render_bank(work, seed=seed, names=needed)

    assets, bodies = [], []
    for name, fn in textures.items():
        specular, shininess, reflect = (0.9, 0.8, 0.25) if name == "alu" else (0.4, 0.45, 0.0)
        assets.append(
            f'<texture name="{name}" type="2d" file="{fn}"/>'
            f'<material name="{name}" texture="{name}" specular="{specular}" '
            f'shininess="{shininess}" reflectance="{reflect}"/>'
        )
    for i, (part, (x, y), yaw) in enumerate(parts):
        bundle = part.compile(work, f"part_{i}")
        assets.append(f'<mesh name="m{i}" file="{bundle["obj"]}"/>')
        bodies.append(f'<body pos="{x} {y} 0.0"><geom type="mesh" mesh="m{i}" material="{part.material}" euler="0 0 {yaw}"/></body>')

    xml = f"""
    <mujoco>
      <compiler meshdir="{work}" texturedir="{work}"/>
      <visual>
        <global offwidth="{size[0]}" offheight="{size[1]}"/>
        <headlight ambient="0.35 0.35 0.35" diffuse="0.7 0.7 0.68"/>
        <quality shadowsize="4096"/>
      </visual>
      <asset>{''.join(assets)}</asset>
      <worldbody>
        <light pos="0.5 -0.4 0.9" dir="-0.5 0.4 -0.9" diffuse="0.85 0.83 0.78" castshadow="true"/>
        <light pos="-0.4 0.3 0.7" dir="0.4 -0.3 -0.7" diffuse="0.28 0.30 0.34"/>
        <geom type="box" size="0.24 0.20 0.008" pos="0 0 -0.008" material="{table_material}"/>
        {''.join(bodies)}
        <camera name="hero" pos="0.32 -0.42 0.42" xyaxes="0.8 0.6 0 -0.27 0.36 0.89"/>
      </worldbody>
    </mujoco>"""

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=size[1], width=size[0])
    renderer.update_scene(data, camera="hero")
    frame = renderer.render().copy()
    renderer.close()

    from PIL import Image

    Image.fromarray(frame).save(out_png)
    return frame

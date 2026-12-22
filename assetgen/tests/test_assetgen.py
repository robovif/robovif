from __future__ import annotations

import json

import numpy as np
import pytest

from assetgen.parts import (
    PART_TYPES,
    BezelButton,
    Block,
    HexBolt,
    LatchedPanel,
    Token,
    part_from_spec,
    write_obj,
)
from assetgen.textures import GENERATORS, render_bank


def _closed_mesh_checks(verts: np.ndarray, faces: np.ndarray) -> None:
    assert verts.ndim == 2 and verts.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert faces.min() >= 0 and faces.max() < len(verts)
    # every edge of a closed 2-manifold-with-duplicated-verts mesh appears
    # an even number of times (each prism piece is independently closed)
    from collections import Counter

    edges = Counter()
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            edges[tuple(sorted(e))] += 1
    assert all(count % 2 == 0 for count in edges.values()), "open edge found"
    # non-degenerate triangles
    tri = verts[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert (areas > 1e-12).all()


@pytest.mark.parametrize("part", [HexBolt(), BezelButton(), LatchedPanel(), Token(), Block()])
def test_meshes_are_closed_and_nondegenerate(part):
    _closed_mesh_checks(*part.mesh())


def test_identity_parameters_change_geometry():
    small, large = HexBolt(head_radius=0.008), HexBolt(head_radius=0.014)
    assert not np.allclose(small.mesh()[0], large.mesh()[0])
    diag, four = LatchedPanel(posts="diagonal"), LatchedPanel(posts="four")
    assert len(four.mesh()[0]) > len(diag.mesh()[0])
    assert len(Token(sides=3).mesh()[0]) < len(Token(sides=8).mesh()[0])
    assert np.ptp(Block(width=0.030).mesh()[0][:, 0]) < np.ptp(
        Block(width=0.050).mesh()[0][:, 0]
    )


def test_spec_round_trip():
    for part in (
        HexBolt(head_radius=0.0123),
        LatchedPanel(posts="four"),
        Token(sides=5),
        Block(width=0.035, mark=3),
    ):
        clone = part_from_spec(json.loads(json.dumps(part.spec())))
        assert type(clone) is type(part)
        assert np.allclose(clone.mesh()[0], part.mesh()[0])
    assert set(PART_TYPES) == {"HexBolt", "BezelButton", "LatchedPanel", "Token", "Block"}


def test_compile_bundle(tmp_path):
    bundle = BezelButton().compile(tmp_path, "b0")
    assert (tmp_path / "b0.obj").exists() and (tmp_path / "b0.json").exists()
    text = (tmp_path / "b0.obj").read_text()
    assert text.startswith("v ") and " f " not in text.split("\n")[0]
    assert bundle["spec"]["kind"] == "BezelButton"


def test_obj_writer_format(tmp_path):
    verts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2]])
    write_obj(tmp_path / "t.obj", verts, faces)
    lines = (tmp_path / "t.obj").read_text().strip().split("\n")
    assert lines[-1] == "f 1 2 3"  # 1-indexed


def test_textures_deterministic_and_complete(tmp_path):
    for name, gen in GENERATORS.items():
        a, b = gen(seed=3), gen(seed=3)
        assert np.array_equal(a, b), f"{name} not deterministic"
        assert not np.array_equal(gen(seed=3), gen(seed=4)), f"{name} ignores seed"
    written = render_bank(tmp_path, seed=1)
    assert set(written) == set(GENERATORS)
    assert all((tmp_path / fn).exists() for fn in written.values())


def test_preview_renders(tmp_path):
    import os

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    pytest.importorskip("mujoco")
    from assetgen.preview import preview_scene

    frame = preview_scene(
        [
            (HexBolt(), (-0.1, 0.05), 15.0),
            (BezelButton(), (0.05, 0.1), 0.0),
            (LatchedPanel(posts="four"), (0.12, -0.08), 30.0),
            (Token(sides=5), (-0.12, -0.1), 0.0),
            (Block(mark=2), (0.0, 0.0), 0.0),
        ],
        tmp_path / "preview.png",
    )
    assert frame.shape == (460, 560, 3) and frame.std() > 10  # non-blank

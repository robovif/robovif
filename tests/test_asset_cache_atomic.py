from __future__ import annotations

import numpy as np
import pytest

from assetgen.atomic import atomic_write_if_missing
from assetgen.parts import write_obj
from assetgen.textures import render_bank


def test_existing_cache_files_are_not_rewritten(tmp_path):
    obj = tmp_path / "part_0.obj"
    obj.write_text("existing obj\n")
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])

    write_obj(obj, verts, faces)
    assert obj.read_text() == "existing obj\n"

    png = tmp_path / "oak_11.png"
    png.write_bytes(b"existing png")
    render_bank(tmp_path, seed=11, names=["oak"])
    assert png.read_bytes() == b"existing png"


def test_partial_temp_file_never_becomes_final_name(tmp_path):
    final = tmp_path / "texture.png"

    def interrupted_writer(temporary):
        temporary.write_bytes(b"partial png")
        assert not final.exists()
        raise RuntimeError("simulated interrupted cache write")

    with pytest.raises(RuntimeError):
        atomic_write_if_missing(final, interrupted_writer)

    assert not final.exists()
    assert list(tmp_path.iterdir()) == []

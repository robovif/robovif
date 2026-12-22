from vifbench.envs.render_style import COZY, write_birch_texture


def test_cozy_texture_repairs_existing_stale_or_corrupt_bytes(tmp_path):
    path = tmp_path / "birch.png"
    write_birch_texture(path, COZY["table_top_rgb"], size=32)
    expected = path.read_bytes()
    for stale in (b"corrupt PNG", b"old style texture"):
        path.write_bytes(stale)
        write_birch_texture(path, COZY["table_top_rgb"], size=32)
        assert path.read_bytes() == expected


def test_cozy_texture_cache_validates_requested_parameters(tmp_path):
    path = tmp_path / "birch.png"
    write_birch_texture(path, (0.1, 0.2, 0.3), size=32)
    other_style = path.read_bytes()
    write_birch_texture(path, COZY["table_top_rgb"], size=32)
    assert path.read_bytes() != other_style
    expected = path.read_bytes()
    write_birch_texture(path, COZY["table_top_rgb"], size=32)
    assert path.read_bytes() == expected

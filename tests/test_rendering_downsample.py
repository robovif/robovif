"""area_downsample_rgb (strided integer adds) is bit-identical to the reshape + reduce it replaced."""
import numpy as np
import pytest

from vifbench.envs.rendering import area_downsample_rgb


def _reference(pixels, width, height, scale):
    n = scale * scale
    sums = pixels.reshape(height, scale, width, scale, 3).sum(axis=(1, 3), dtype=np.uint64)
    return ((sums + n // 2) // n).astype(np.uint8)


@pytest.mark.parametrize("scale", [1, 2, 3, 4, 5, 16, 17])
def test_downsample_bit_identical_to_reduce(scale):
    rng = np.random.default_rng(scale)
    height, width = 7, 9
    pixels = rng.integers(0, 256, (height * scale, width * scale, 3), dtype=np.uint8)
    pixels[:scale, :scale] = 255  # saturated block: accumulator headroom (uint16 up to 16x16)
    pixels[-scale:, -scale:] = 0
    got = area_downsample_rgb(pixels, width=width, height=height, supersample=scale)
    assert got.dtype == np.uint8 and got.flags.c_contiguous
    np.testing.assert_array_equal(got, _reference(pixels, width, height, scale))


def test_downsample_full_size_frame():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (1024, 1280, 3), dtype=np.uint8)
    np.testing.assert_array_equal(area_downsample_rgb(pixels, width=640, height=512, supersample=2),
                                  _reference(pixels, 640, 512, 2))

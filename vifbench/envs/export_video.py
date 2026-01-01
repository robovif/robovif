"""Video encodings for training data: lossless until export, then encoded once.

Live serving hands a policy raw native renders. A training frame should differ from
that as little as storage allows, so recordings stay lossless and the LeRobot export
is the only lossy step. Instruction videos are unaffected: a policy decodes the
same published file at training and at test time.
"""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from functools import wraps
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# RGB is stored directly, so a recording decodes byte-identically to the render.
RECORDING_VIDEO = dict(codec='libx264rgb', pix_fmt='rgb24', crf=0, preset='ultrafast', g=20)

# 4:4:4 keeps full-resolution chroma, which 4:2:0 smears at coloured object edges: at
# CRF 10 and a two-frame GOP, 4:2:0 still averages 40.2 dB. A one-second GOP is about a
# third of the size of g=2 and no worse, at the cost of decoding more frames per seek.
EXPORT_VIDEO = dict(codec='libx264', pix_fmt='yuv444p', crf=10, preset='medium', g=20)
EXPORT_VIDEO_ID = 'vifbench.export_video.v1'
MIN_EXPORT_PSNR_DB = 40.0


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    """RGB PSNR over everything given; identical arrays report infinity."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f'shapes differ: {a.shape} and {b.shape}')
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float('inf') if mse == 0 else 10 * float(np.log10(255 ** 2 / mse))


def open_lossless_writer(path: Path, fps: int) -> Any:
    """An imageio writer whose stream decodes to exactly the frames appended."""
    import imageio.v2 as imageio

    v = RECORDING_VIDEO
    return imageio.get_writer(
        path, fps=fps, codec=v['codec'], pixelformat=v['pix_fmt'], macro_block_size=1,
        quality=None, ffmpeg_params=['-crf', str(v['crf']), '-preset', v['preset'], '-g', str(v['g'])])


class ExportEncoder:
    """Encode RGB frames with the export settings, one stream per file."""

    def __init__(self, path: Path, *, fps: int = 20, threads: int = 1, settings: dict = EXPORT_VIDEO):
        import av

        self._av = av
        self.frames = 0
        self._container = av.open(str(path), 'w', format='mp4', options={'movflags': '+faststart'})
        self._stream = self._container.add_stream(settings['codec'], fps, options={
            'crf': str(settings['crf']), 'preset': settings['preset'], 'g': str(settings['g']),
            'threads': str(threads)})
        self._stream.pix_fmt = settings['pix_fmt']
        # Kept separately: the muxer rewrites the stream's time base after the header.
        self._time_base = Fraction(1, fps)
        self._stream.time_base = self._time_base
        self._opened = False

    def write(self, frame: np.ndarray) -> None:
        if not self._opened:
            self._stream.height, self._stream.width = frame.shape[:2]
            self._opened = True
        video = self._av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format='rgb24')
        video.pts, video.time_base = self.frames, self._time_base
        self._container.mux(self._stream.encode(video))
        self.frames += 1

    def close(self) -> None:
        self._container.mux(self._stream.encode())
        self._container.close()


@contextmanager
def lerobot_export_encoding() -> Iterator[dict[str, Any]]:
    """Make the LeRobot writer use the export settings; its create exposes only the codec.

    Yields the settings for the dataset's provenance. Encoding happens in this process
    because a single-camera save_episode does not use its process pool.
    """
    from lerobot.datasets import lerobot_dataset

    native = lerobot_dataset.encode_video_frames
    v = EXPORT_VIDEO

    @wraps(native)
    def encode(*args, **kwargs):
        # LeRobot passes no x264 preset, which leaves FFmpeg's default, 'medium'.
        kwargs.update(vcodec='h264', pix_fmt=v['pix_fmt'], crf=v['crf'], g=v['g'])
        return native(*args, **kwargs)

    lerobot_dataset.encode_video_frames = encode
    try:
        yield dict(schema=EXPORT_VIDEO_ID, **v)
    finally:
        lerobot_dataset.encode_video_frames = native

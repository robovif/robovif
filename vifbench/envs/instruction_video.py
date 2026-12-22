"""Shared 20 Hz video encoding, decoded contact sheets and visibility masks."""
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw
FPS = 20

def resize224(frame):
    import cv2

    return cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)


def contact_sheet(frames, path, *, times=None):
    """Eight evenly spaced decoded video frames, with the actual last frame."""
    indices = np.rint(np.linspace(0, len(frames) - 1, 8)).astype(int)
    width, height = frames[0].shape[1], frames[0].shape[0]
    sheet = Image.new("RGB", (4 * width, 2 * (height + 24)), (238, 232, 220))
    draw = ImageDraw.Draw(sheet)
    for j, index in enumerate(indices):
        x = (j % 4) * width
        y = (j // 4) * (height + 24)
        sheet.paste(Image.fromarray(frames[index]), (x, y + 24))
        draw.text(
            (x + 4, y + 4),
            f"{(times[index] if times is not None else index/FPS):.2f} s",
            fill="black",
        )
    sheet.save(path)


class VideoWriter:
    def __init__(self, path, width, height):
        self.path = Path(path)
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
        self.count = 0

    def write(self, frame):
        self.process.stdin.write(frame.tobytes())
        self.count += 1

    def close(self):
        error=None
        try:
            self.process.stdin.close()
        except Exception as exc:
            error=exc
        try:
            status=self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            raise RuntimeError(f"ffmpeg did not close for {self.path}")
        if error is not None:
            raise error
        if status!=0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")


def decode_sheet(path, stem):
    import cv2

    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if abs(actual_fps - FPS) > 1e-6:
        raise RuntimeError(f"incorrect encoded frame rate: {actual_fps}")
    indices = np.rint(np.linspace(0, n - 1, 8)).astype(int)
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"cannot decode {path} frame {index}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    contact_sheet(frames, str(stem) + "_contact.jpg", times=indices / FPS)
    Image.fromarray(frames[-1]).save(str(stem) + "_goal.png")
    return dict(
        frame_count=n, fps=actual_fps, decoded_last_frame=str(stem) + "_goal.png"
    )


def visible_object_areas(env, selected):
    """Visible 224-pixel object area, a proxy rather than recognition accuracy."""
    import cv2
    import mujoco

    seg = env.render(segmentation=True)
    areas = {}
    combined = np.zeros((224, 224), dtype=bool)
    for pid, bid in env.objects.items():
        gids = np.flatnonzero(
            (env.model.geom_bodyid == bid) & (env.model.geom_group == 1)
        )
        mask = np.isin(seg[:, :, 0], gids) & (
            seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        )
        small = cv2.resize(
            mask.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA
        )
        occupied = small >= 0.5
        yy, xx = np.where(occupied)
        areas[pid] = dict(
            pixels=int(occupied.sum()),
            equivalent_area=float(small.sum()),
            bbox=(
                [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())]
                if len(xx)
                else None
            ),
            touches_frame=bool(
                len(xx)
                and (
                    xx.min() == 0 or xx.max() == 223 or yy.min() == 0 or yy.max() == 223
                )
            ),
        )
        if pid in selected:
            combined |= occupied
    return areas, combined

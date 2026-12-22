"""Oracle video instructions: one renderer entry point, 20 fps at both sizes."""

from __future__ import annotations
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task
from .environment import BlockBuildEnv
from .evaluator import BlockBuildEvaluator
from .oracle import BlockBuildOracle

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
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-profile:v",
                "high",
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
        self.process.stdin.close()
        if self.process.wait() != 0:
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


def record_instruction(task, out):
    """Stream both resolutions without retaining the full video in memory."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
    env = BlockBuildEnv(seed=scene.seed, enforce_budget=False)
    large = small = None
    try:
        env.reset(scene)
        large = VideoWriter(out / "instruction.mp4", 640, 512)
        small = VideoWriter(out / "instruction_224.mp4", 224, 224)

        def frame_callback(_t, frame):
            large.write(frame)
            small.write(resize224(frame))

        # Frame zero plus one frame per 20 Hz action; no cursor resampling.
        frame_callback(0.0, env.render())
        env.set_frame_callback(frame_callback)
        BlockBuildOracle().run(env, task)
        result = BlockBuildEvaluator(require_budget=False).score(
            env.trajectory, env.state(), replace(task, test_scene=scene)
        )
        if not result.success:
            raise RuntimeError(f"instruction oracle failed: {result.notes}")
        steps = env.execution_steps
        visibility = room = None
        if task.mission["mission_type"] in ("bridge", "castle"):
            from .visibility import final_visibility, backdrop_audit
            visibility = final_visibility(env, [p["id"] for p in env.piece_steps])
            room = backdrop_audit(env)
    finally:
        if large:
            large.close()
        if small:
            small.close()
        env.close()
    receipt = dict(
        steps=steps,
        final_visibility=visibility,
        backdrop_audit=room,
        large=decode_sheet(out / "instruction.mp4", out / "instruction"),
        small=decode_sheet(out / "instruction_224.mp4", out / "instruction_224"),
    )
    if (
        receipt["large"]["frame_count"] != steps + 1
        or receipt["small"]["frame_count"] != steps + 1
    ):
        raise RuntimeError("video/control frame count mismatch")
    from vifbench.render_contract import contract
    from vifbench.render_backend import contract_backend

    receipt.update(
        render_contract=contract("block_build"), render_backend=contract_backend()
    )
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if visibility is not None and not (visibility["passed"] and room["passed"]):
        raise RuntimeError("instruction visual admission failed; see receipt.json")
    return receipt


def materialize_instruction(task, render=True, *, goal_image_only=False, **kwargs):
    if task.cell.c == "c1_text":
        return Instruction(text=task.instruction_spec["text"], c=task.cell.c)
    if not render:
        raise ValueError("non-c1 instructions require materialized videos")
    scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
    frames = []
    env = BlockBuildEnv(seed=scene.seed, enforce_budget=False)
    try:
        env.reset(scene)
        frames.append(env.render())
        env.set_frame_callback(lambda _t, frame: frames.append(frame))
        BlockBuildOracle().run(env, task)
        score = BlockBuildEvaluator(require_budget=False).score(
            env.trajectory, env.state(), replace(task, test_scene=scene)
        )
        if not score.success:
            raise RuntimeError(f"instruction oracle failed: {score.notes}")
        if task.mission["mission_type"] in ("bridge", "castle"):
            from .visibility import final_visibility, backdrop_audit
            if not (final_visibility(env, [p["id"] for p in env.piece_steps])["passed"]
                    and backdrop_audit(env)["passed"]):
                raise RuntimeError("construction instruction failed visual admission")
    finally:
        env.close()
    selected = frames[-1:] if goal_image_only else frames
    return Instruction(
        videos=[np.asarray(selected, dtype=np.uint8)],
        text=task.instruction_spec["text"] if task.cell.c == "c3_redundant" else None,
        c=task.cell.c,
        meta=dict(fps=FPS, demonstrator="Panda", camera="tabletop_fixed_v1"),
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

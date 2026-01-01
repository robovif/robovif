"""Oracle video instructions: one renderer entry point, 20 fps at both sizes."""

from __future__ import annotations
import json
import gzip
import hashlib
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from vifbench.core.instruction import Instruction
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task
from .environment import TrainCargoEnv
from .evaluator import TrainCargoEvaluator
from .oracle import TrainCargoOracle

FPS = 20


from vifbench.envs.instruction_video import resize224, contact_sheet, VideoWriter, decode_sheet, visible_object_areas


def record_instruction(task, out):
    """Stream both resolutions without retaining the full video in memory."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
    env = TrainCargoEnv(seed=scene.seed, enforce_budget=False)
    large = small = None
    from .visibility import PlacementVisibilityAudit
    visibility = PlacementVisibilityAudit()
    env._visibility_parameters = task.mission["parameters"]
    native_states=[];initial_state=None;initial_command=None
    from .budget import source_hashes
    from vifbench.envs.measurement import panda_runtime
    execution_sources=source_hashes()
    runtime=panda_runtime()
    try:
        env.reset(scene)
        initial_state=env.integration_state().copy()
        initial_command=env.command_memory()
        large = VideoWriter(out / "instruction.mp4", 640, 512)
        small = VideoWriter(out / "instruction_224.mp4", 224, 224)

        def frame_callback(_t, frame):
            native_states.append(env.integration_state().copy())
            large.write(frame)
            small.write(resize224(frame))
            if env.events:
                visibility.observe(env,frame)

        # Frame zero plus one frame per 20 Hz action; no cursor resampling.
        frame_callback(0.0, env.render())
        env.set_frame_callback(frame_callback, interval=.05)
        TrainCargoOracle().run(env, task)
        result = TrainCargoEvaluator(require_budget=False).score(
            env.trajectory, env.state(), replace(task, test_scene=scene)
        )
        if not result.success:
            raise RuntimeError(f"instruction oracle failed: {result.notes}")
        steps = env.execution_steps
        visibility_result = visibility.result(env)
        if visibility.images:
            images = list(visibility.images.values())
            witness_times = [visibility.rows[key]["witness_step"] / FPS for key in visibility.images]
            contact_sheet([resize224(im) for im in images], out / "placement_witnesses_224.jpg", times=witness_times)
    finally:
        primary=sys.exc_info()[1]
        cleanup=[]
        for writer in (large,small):
            if writer is not None:
                try:writer.close()
                except Exception as error:cleanup.append(error)
        try:
            if initial_state is not None:
                with gzip.open(out / "rollout.json.gz", "wt") as stream:
                    json.dump(dict(trajectory=env.trajectory.to_dict(),state=env.state(),
                                   task=replace(task,test_scene=scene).to_dict(),terminal_native_tick=env._native_last_tick),
                              stream,separators=(",",":"))
                np.savez_compressed(out / "actions_states.npz",
                                   actions=np.asarray([a["osc"] for a in env.trajectory.actions],dtype=np.float32),
                                   native_states=np.asarray(native_states),initial=initial_state,
                                   terminal=env.integration_state().copy(),
                                   terminal_command_json=json.dumps(env.command_memory(),sort_keys=True),
                                   initial_command_json=json.dumps(initial_command,sort_keys=True))
        except Exception as error:cleanup.append(error)
        try:env.close()
        except Exception as error:cleanup.append(error)
        if cleanup:
            if primary is not None:
                primary.cleanup_errors=[str(error) for error in cleanup]
            else:
                raise RuntimeError("instruction cleanup failed: "+"; ".join(map(str,cleanup))) from cleanup[0]
    if source_hashes()!=execution_sources or panda_runtime()!=runtime:
        raise RuntimeError("instruction source/runtime changed while recording")
    receipt = dict(
        admitted=bool(visibility_result["passes"]),
        execution_source_sha256=execution_sources,
        runtime=runtime,
        visibility=visibility_result,
        steps=steps,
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
        render_contract=contract("train_cargo"), render_backend=contract_backend()
    )
    receipt["files_sha256"]={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(out.iterdir()) if path.is_file() and path.name!="receipt.json"}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def materialize_instruction(task, render=True, **kwargs):
    language=kwargs.pop("language","ordinary")
    if language not in ("ordinary","technical"):
        raise ValueError("language must be ordinary or technical")
    text=task.instruction_spec["technical_text"] if language=="technical" else task.instruction_spec["text"]
    if task.cell.c == "c1_text":
        return Instruction(text=text,c=task.cell.c)
    if not render:
        raise ValueError("non-c1 instructions require materialized videos")
    scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
    frames = []
    env = TrainCargoEnv(seed=scene.seed, enforce_budget=False)
    from .visibility import PlacementVisibilityAudit
    visibility=PlacementVisibilityAudit()
    env._visibility_parameters=task.mission["parameters"]
    try:
        env.reset(scene)
        frames.append(env.render())
        def capture(_t,frame):
            frames.append(frame)
            visibility.observe(env,frame)
        env.set_frame_callback(capture,interval=.05)
        TrainCargoOracle().run(env, task)
        score = TrainCargoEvaluator(require_budget=False).score(
            env.trajectory, env.state(), replace(task, test_scene=scene)
        )
        if not score.success:
            raise RuntimeError(f"instruction oracle failed: {score.notes}")
        if not visibility.result(env)["passes"]:
            raise RuntimeError("instruction rejected: a placement or final label is occluded at 224px")
    finally:
        env.close()
    return Instruction(
        videos=[np.asarray(frames, dtype=np.uint8)],
        text=text if task.cell.c == "c3_redundant" else None,
        c=task.cell.c,
        meta=dict(fps=FPS, demonstrator="Panda", camera="tabletop_fixed_v1"),
    )

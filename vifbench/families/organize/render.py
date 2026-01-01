"""One render path for osmesa CI and the later EGL recording pass."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task
from .env import OrganizeEnv
from .oracle import OrganizeOracle
from .evaluator import OrganizeEvaluator

FPS = 20


def _source_epoch_ns(root):
    """Source must predate this interpreter, or the verified exporter bootstrap."""
    import os
    import sys
    import time

    main = sys.modules.get("__main__")
    bootstrap = getattr(main, "snapshot_verified_at_ns", None)
    if (
        bootstrap is not None
        and Path(getattr(main, "__file__", "")).resolve()
        == root / "scripts/export_organize_instruction.py"
    ):
        return bootstrap
    try:
        fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
        start_ns = int(fields[19]) * 1_000_000_000 // os.sysconf("SC_CLK_TCK")
        return time.time_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME) + start_ns
    except (OSError, AttributeError, ValueError) as exc:
        raise RuntimeError("record in a fresh Linux source snapshot process") from exc


def _check_source_epoch(root, paths, epoch):
    # ctime catches replacements even when tar/copy preserves the old mtime.
    if any((root / path).stat().st_ctime_ns > epoch for path in paths):
        raise RuntimeError(
            "source changed since interpreter startup; restart from a frozen snapshot"
        )


def recording_binding():
    """Bind a recording to locked source bytes, including contract identity."""
    import hashlib
    import json
    import os
    import shutil
    import imageio_ffmpeg
    from importlib.metadata import version
    from vifbench import render_contract as rc

    root = Path(__file__).resolve().parents[3]
    paths = {
        path for key in ("shared", "organize") for path in rc.contract_files(root, key)
    }
    paths |= {
        "vifbench/render_contract.py",
        "vifbench/render_contract.lock.json",
    }
    _check_source_epoch(root, paths, _source_epoch_ns(root))
    lock = json.loads((root / "vifbench/render_contract.lock.json").read_text())
    keys = {}
    for key in ("shared", "organize"):
        digest = rc.files_sha256(root, key)
        entry = lock["keys"][key]
        contract_version = rc.RENDER_CONTRACT_VERSION[key]
        if digest != entry["files_sha256"] or contract_version != entry["version"]:
            raise RuntimeError("recording requires locked organize/shared source")
        keys[key] = dict(version=contract_version, files_sha256=digest)
    identity = {
        name: hashlib.sha256((root / "vifbench" / name).read_bytes()).hexdigest()
        for name in ("render_contract.py", "render_contract.lock.json")
    }
    encoder = imageio_ffmpeg.get_ffmpeg_exe()
    encoder = Path(shutil.which(encoder) or encoder).resolve()
    from vifbench.envs.robot import RobotTabletopEnv
    planned = hasattr(RobotTabletopEnv, '_move_planned')
    packages=("mujoco", "numpy", "robosuite", "scipy", "Pillow", "imageio", "imageio-ffmpeg")
    if planned:
        packages += ("mink", "toppra", "qpsolvers", "quadprog")
    return dict(
        keys=keys,
        identity=identity,
        backend=os.environ.get("MUJOCO_GL"),
        versions={name: version(name) for name in packages},
        oracle_motion='mink_toppra' if planned else 'cartesian_diagnostic',
        encoder=dict(
            path=str(encoder), sha256=hashlib.sha256(encoder.read_bytes()).hexdigest()
        ),
    )


def record_instruction(
    task,
    *,
    resolution=224,
    output=None,
    supersample=2,
    progress=None,
    expected_binding=None,
):
    binding = recording_binding()
    if expected_binding is not None and binding != expected_binding:
        raise RuntimeError("recording source changed before execution")
    from contextlib import ExitStack

    def record():
        return _record_instruction(
            task,
            resolution=resolution,
            output=output,
            supersample=supersample,
            progress=progress,
            binding=binding,
        )

    if output is None:
        return record()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive placeholders claim this prefix before expensive work. Cleanup
    # only removes files this invocation owns, including partial encodings.
    with ExitStack() as cleanup:
        for suffix in ("_640.mp4", "_224.mp4", "_contact.png", "_witness.json",
                       "_actions.npz", "_terminal.json"):
            path = Path(str(output) + suffix)
            with path.open("xb"):
                pass
            cleanup.callback(path.unlink, missing_ok=True)
        result = record()
        cleanup.pop_all()
        return result


def _record_instruction(task, *, resolution, output, supersample, progress, binding):
    scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
    instruction_task = Task(task.mission, task.cell, task.instruction_spec, scene)
    frames = []
    env = OrganizeEnv(seed=scene.seed, supersample=supersample)
    try:
        env.reset(scene)
        import hashlib
        model_sha=hashlib.sha256(env._backend.model.get_xml().encode()).hexdigest()
        contract=env.action_contract() if hasattr(env,'action_contract') else None
        command_memory=env.command_memory() if contract is not None else None
        frames.append(env.render())

        def capture(t, im):
            if env._max_penetration > 0.001:
                raise RuntimeError(
                    "instruction oracle exceeded the physical contact limit"
                )
            frames.append(im.copy())
            if progress is not None:
                progress(t, len(frames))

        env.set_frame_callback(capture, interval=1 / FPS)
        trajectory = OrganizeOracle().run(env, instruction_task)
        if env._physics_ticks < len(trajectory.actions) or env._max_penetration > 0.001:
            raise RuntimeError("instruction oracle exceeded the physical contact limit")
        if (
            not OrganizeEvaluator()
            .score(trajectory, env.state(), instruction_task)
            .success
        ):
            raise RuntimeError("instruction oracle failed; video is not admissible")
        if recording_binding() != binding:
            raise RuntimeError("recording source changed during execution")
        from .visibility import clear_witness
        witness = clear_witness(env)
        if not witness['clear']:
            raise RuntimeError('instruction final arrangement is hidden by the arm')
        final=env.state()
        if final.get('physics_coverage_complete') is False or final.get('geometry_complete') is False:
            raise RuntimeError('instruction physics observer coverage is incomplete')
        actions=np.asarray([a['osc'] for a in trajectory.actions],dtype=np.float32)
        qpos=np.asarray(env.qpos_track).copy()
        terminal=trajectory.tool_extra['simulator_states'][-12:]
        receipt = dict(clear_witness=witness, steps=len(trajectory.actions),
                       max_penetration_m=final['max_penetration_m'],
                       max_native_penetration_m=env._max_penetration,
                       physics_samples=env._physics_ticks, binding=binding,
                       native_contact_diagnostics=getattr(env,'_motion_substep_diagnostics',{}),
                       contact_depth_methods=dict(getattr(getattr(env,'_motion_depth_observer',None),'method_counts',{})),
                       model_xml_sha256=model_sha, action_contract=contract,
                       initial_command_memory=command_memory,
                       instruction_scene_uid=scene.uid)
    finally:
        env.close()
    if recording_binding() != binding:
        raise RuntimeError("recording source changed during execution")
    replay=OrganizeEnv(seed=scene.seed,supersample=supersample)
    try:
        replay.reset(scene)
        for action in actions:
            replay.step({'osc': action})
        exact=bool(np.array_equal(np.asarray(replay.qpos_track),qpos)
                   and replay.state()['max_penetration_m']==receipt['max_penetration_m']
                   and OrganizeEvaluator().score(replay.trajectory,replay.state(),instruction_task).success)
        if not exact:
            raise RuntimeError('instruction public-action replay differs from the oracle')
        receipt['action_replay_exact']=True
        receipt['replay_scope']='All recorded full-qpos control samples, cumulative maximum depth and terminal evaluator; not unrecorded native integration state.'
    finally:
        replay.close()
    raw = np.stack(frames)
    small = np.stack(
        [
            np.asarray(Image.fromarray(im).resize((224, 224), Image.Resampling.BOX))
            for im in frames
        ]
    )
    if output is None and recording_binding() != binding:
        raise RuntimeError("recording source changed during frame processing")
    if output is not None:
        import imageio.v2 as iio

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        paths = [
            Path(str(output) + suffix)
            for suffix in ("_640.mp4", "_224.mp4", "_contact.png")
        ]
        encoding = dict(fps=FPS, macro_block_size=1, codec='libx264',
                        pixelformat='yuv420p', ffmpeg_params=[
                            '-profile:v', 'high', '-movflags', '+faststart', '-crf', '18'])
        iio.mimwrite(str(paths[0]), raw, **encoding)
        iio.mimwrite(str(paths[1]), small, **encoding)
        contact_sheet(frames, paths[2])
        import json
        Path(str(output)+'_witness.json').write_text(json.dumps(receipt, indent=2)+'\n')
        np.savez_compressed(str(output)+'_actions.npz',actions=actions,qpos=qpos)
        Path(str(output)+'_terminal.json').write_text(json.dumps(terminal,indent=2)+'\n')
        if recording_binding() != binding:
            raise RuntimeError("recording source changed during encoding")
    return raw if resolution == 640 else small


def contact_sheet(frames, path, *, times=None):
    ids = np.linspace(0, len(frames) - 1, 8).round().astype(int)
    sheet = Image.new("RGB", (224 * 4, 179 * 2 + 40), "white")
    draw = ImageDraw.Draw(sheet)
    for j, i in enumerate(ids):
        x = (j % 4) * 224
        y = (j // 4) * 199
        sheet.paste(Image.fromarray(frames[i]).resize((224, 179)), (x, y))
        draw.text(
            (x + 4, y + 180),
            f"{(i/20 if times is None else times[i]):.2f}s",
            fill="black",
        )
    sheet.save(path)

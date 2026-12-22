"""Kinematic human-hand press and pointing instruction renderers for Touch in Order.

Reuses the CC0 MakeHuman arm mesh (``assets/human_arm/arm_right.npz``) and analytic
arm IK from ``vifbench.envs.human_hand``. Provides:

* :class:`HumanTouchRenderer` — ``mode="press"`` (finger presses and squashes each
  toy) or ``mode="point"`` (finger stops 18 mm clear above each toy). Pass
  ``press_glow=False`` to :func:`render_human_hand_instruction` to disable the
  toy press-glow cue while keeping identical hand motion.
* :class:`HumanPointRenderer` — non-contact open-air pointing styles ``"A"``
  (reach and hold), ``"B"`` (air count), and ``"C"`` (conversational arc), with
  no toy glow or squash.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import map_coordinates

from vifbench.core.scene import Scene
from vifbench.envs.human_hand import (
    FINGERS,
    FORE,
    POINT_PARAMETERS,
    UPPER,
    _finger,
    _thumb,
    hand_frame,
    load_arm_model,
    point_local,
    set_pose,
)
from vifbench.envs.rendering import SupersampledRenderer
from vifbench.envs.robot import TABLE_TOP_Z, build_robot_arena
from vifbench.envs.tabletop import _set_obj_mocaps
from vifbench.envs.touch_toys import ToyPressSync
from vifbench.envs.toys import SQUISH_XY
from vifbench.families.touch_in_order.press_cue import press_cue_render_mode

CONTRACT = "embodiment_hand_v1"
POINT_CONTRACT = "embodiment_hand_point_v2"
FPS = 20
POINT_GAP = 0.018
SKIN = (0.72, 0.54, 0.43, 1.0)
SLEEVE = (0.27, 0.34, 0.37, 1.0)

POINT_STYLES = {
    "A": ("Reach and hold", "Reach toward each toy, hold the point a few centimetres short of it, then move on."),
    "B": ("Air count", "Give each toy one short air jab, pause, and pull back before the next."),
    "C": ("Conversational arc", "Show this one, then that one, with a lifted wrist-led arc between pauses."),
}
POINT_STYLE_PARAMS = {
    "A": {"pitch": 25.0, "hold": 0.07},
    "B": {"pitch": 30.0, "ready": 0.14, "jab": 0.06},
    "C": {"pitch": 20.0, "hold": 0.08},
}
MIN_POINT_CLEARANCE = 0.02


def smooth(t: float | np.ndarray) -> float | np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def relaxed_point_local() -> dict[str, np.ndarray]:
    """Pointing hand pose with index extended and relaxed curled other digits."""
    local = point_local()
    for digit in ("middle", "ring", "little"):
        local.update(_finger(digit, tuple(0.5 * a for a in POINT_PARAMETERS[digit])))
    local.update(_thumb(*(0.5 * a for a in POINT_PARAMETERS["thumb"])))
    return local


def _sleeved_arm_xml(arm: Any) -> tuple[ET.Element, ET.Element, ET.Element, np.ndarray, np.ndarray]:
    assets, bodies, deformable = arm.mjcf("eh")
    asset = ET.fromstring(f"<asset>{assets}</asset>")
    asset.find("material").set("rgba", " ".join(map(str, SKIN)))
    ET.SubElement(
        asset,
        "material",
        name="eh_sleeve",
        rgba=" ".join(map(str, SLEEVE)),
        specular="0.04",
        shininess="0.05",
    )
    deform = ET.fromstring(deformable)
    sleeve = ET.fromstring(ET.tostring(deform.find("skin"), encoding="unicode"))
    sleeve.set("name", "eh_sleeve")
    sleeve.set("material", "eh_sleeve")
    elbow, wrist = arm.elbow0, arm.wrist0
    axis = (wrist - elbow) / arm.fore_length
    along = (arm.vertices - elbow) @ axis
    dominant = arm.influence_bones[:, 0]
    upper = np.isin(dominant, [arm.index[n] for n in UPPER])
    covered = upper | (np.isin(dominant, [arm.index[n] for n in FORE]) & (along < 0.65 * arm.fore_length))
    centre = elbow + np.clip(along, 0, arm.fore_length)[:, None] * axis
    centre[upper] = arm.shoulder0 + np.clip(
        (arm.vertices[upper] - arm.shoulder0) @ ((elbow - arm.shoulder0) / arm.upper_length),
        0,
        arm.upper_length,
    )[:, None] * ((elbow - arm.shoulder0) / arm.upper_length)
    expanded = arm.vertices + 0.065 * (arm.vertices - centre)
    sleeve.set("vertex", " ".join(f"{v:.7g}" for v in expanded.ravel()))
    faces = arm.triangles[np.all(covered[arm.triangles], axis=1)]
    sleeve.set("face", " ".join(map(str, faces.ravel())))
    deform.append(sleeve)
    return asset, ET.fromstring(f"<worldbody>{bodies}</worldbody>"), deform, expanded, faces


class FingerIK:
    """Analytic two-link arm IK with exact skinned fingertip placement."""

    def __init__(self, model: Any, data: Any) -> None:
        self.arm = arm = load_arm_model()
        self.local = relaxed_point_local()
        self.tip_ids = arm.bone_vertices[FINGERS["index"][-1]]
        camera = data.cam_xpos[model.camera("frontview").id]
        away = -camera[:2] / np.linalg.norm(camera[:2])
        right = data.cam_xmat[model.camera("frontview").id].reshape(3, 3)[:2, 0]
        direction = 0.65 * away + 0.76 * right
        direction /= np.linalg.norm(direction)
        self.station = np.array([*(direction * 0.64), TABLE_TOP_Z + 0.52])
        self.shoulder_direction = np.array([*direction, 0.85])
        self.shoulder_direction /= np.linalg.norm(self.shoulder_direction)
        facing = -direction
        self.pole = np.array([facing[1], -facing[0], -0.7])
        self.pole /= np.linalg.norm(self.pole)
        self.length = arm.upper_length + arm.fore_length

    def reach_fraction(self, target: np.ndarray) -> float:
        distance = np.linalg.norm(target[:2] - self.station[:2])
        return 0.925 + 0.025 * float(smooth(np.clip(distance / 0.90, 0.0, 1.0)))

    def solve(self, target: np.ndarray) -> tuple[Any, np.ndarray]:
        arm = self.arm
        delta = target[:2] - 1.25 * self.station[:2]
        heading = math.atan2(*delta[::-1])
        frame = hand_frame(heading, math.radians(61), math.radians(-12))
        rotation = arm.wrist_rotation(frame)
        hand = arm.hand_pose(rotation, np.zeros(3), self.local)
        tips = arm.skin(hand, self.tip_ids)
        lowest = tips[np.argmin(tips[:, 2])]
        wrist = np.asarray(target) - lowest
        shoulder = wrist + self.reach_fraction(target) * self.length * self.shoulder_direction
        pose = arm.arm_pose(shoulder, wrist, rotation, self.local, self.pole)
        return pose, arm.skin(pose)


@dataclass
class Frame:
    tip: np.ndarray
    phase: str
    part_id: str | None = None
    compression: float = 0.0
    chosen: bool = False


class HumanTouchRenderer:
    """Render kinematic human-hand press or near-contact point videos in Touch in Order."""

    def __init__(self, scene: Scene) -> None:
        import mujoco

        self.scene = scene
        self.arm = load_arm_model()
        arena = build_robot_arena(scene, camera_name="frontview")
        compiler = arena.root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(arena.root, "compiler")
        compiler.attrib.update(angle="radian", inertiagrouprange="0 0", autolimits="true")
        assets, bodies, deform, self.sleeve_vertices, self.sleeve_faces = _sleeved_arm_xml(self.arm)
        for child in assets:
            arena.asset.append(child)
        for child in bodies:
            arena.worldbody.append(child)
        arena.root.append(deform)
        xml = ET.tostring(arena.root, encoding="unicode")
        self.mjcf_sha256 = hashlib.sha256(xml.encode()).hexdigest()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        _set_obj_mocaps(self.model, self.data, scene)
        mujoco.mj_forward(self.model, self.data)
        self.ik = FingerIK(self.model, self.data)
        self.sync = ToyPressSync(self.model)
        self.renderer = SupersampledRenderer(self.model, width=640, height=512, supersample=1)
        self.toy_geom_ids = {pid: item["geoms"] for pid, item in self.sync.toys.items()}
        self.fields = self._heightfields()
        self.targets = {pid: self._target(pid) for pid in self.fields}

    def _heightfields(self) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        import mujoco

        model, data = self.model, self.data
        original = model.geom_group.copy()
        model.geom_group[:] = 5
        ids = [g for geoms in self.toy_geom_ids.values() for g in geoms]
        model.geom_group[ids] = 1
        result = {}
        try:
            for pid, geoms in self.toy_geom_ids.items():
                origin = data.xpos[self.sync.toys[pid]["body"]].copy()
                radius = max(
                    np.linalg.norm(data.geom_xpos[g][:2] - origin[:2]) + model.geom_rbound[g] for g in geoms
                )
                grid = np.arange(-radius - 0.003, radius + 0.004, 0.001)
                heights = np.full((len(grid), len(grid)), TABLE_TOP_Z)
                hit = np.zeros(1, dtype=np.int32)
                for i, x in enumerate(grid):
                    for j, y in enumerate(grid):
                        start = np.array([origin[0] + x, origin[1] + y, TABLE_TOP_Z + 0.4])
                        distance = mujoco.mj_ray(
                            model,
                            data,
                            start,
                            np.array([0.0, 0.0, -1.0]),
                            np.array([0, 1, 0, 0, 0, 0], np.uint8),
                            1,
                            -1,
                            hit,
                        )
                        if hit[0] in geoms and distance >= 0:
                            heights[i, j] = start[2] - distance
                result[pid] = (origin, grid, heights)
        finally:
            model.geom_group[:] = original
        return result

    def _target(self, pid: str) -> np.ndarray:
        origin, grid, heights = self.fields[pid]
        xx, yy = np.meshgrid(grid, grid, indexing="ij")
        central = xx**2 + yy**2 <= 0.020**2
        i, j = np.unravel_index(np.argmax(np.where(central, heights, -np.inf)), heights.shape)
        return np.array([origin[0] + grid[i], origin[1] + grid[j], heights[i, j]])

    def timeline(self, order: list[str], mode: str) -> list[Frame]:
        if mode not in ("press", "point"):
            raise ValueError("mode must be 'press' or 'point'")
        park = np.array([*self.ik.station[:2], TABLE_TOP_Z + 0.36])
        frames = [Frame(park.copy(), "initial") for _ in range(10)]
        current = park.copy()

        def move(target: np.ndarray, seconds: float, phase: str, pid: str | None = None, arch: float = 0.0) -> None:
            nonlocal current
            start = current.copy()
            steps = max(2, round(seconds * FPS))
            for tick in range(1, steps + 1):
                u = float(smooth(tick / steps))
                point = start + u * (target - start)
                point[2] += arch * 16 * u * u * (1 - u) * (1 - u)
                frames.append(Frame(point, phase, pid))
            current = target.copy()

        for pid in order:
            surface = self.targets[pid]
            above = surface + [0.0, 0.0, 0.09]
            duration = max(0.95, np.linalg.norm(above - current) * 1.875 / 0.38)
            move(above, duration, "approach", pid, arch=0.035)
            gap = POINT_GAP if mode == "point" else 0.0003
            contact = surface + [0.0, 0.0, gap]
            move(contact, 0.55, "lower", pid)
            for tick in range(18):
                compression = 0.45 * float(smooth(min(tick / 6, (17 - tick) / 6))) if mode == "press" else 0.0
                sz = 1.0 - 0.25 * compression
                point = contact.copy()
                base = self.fields[pid][0]
                sxy = min(SQUISH_XY, 1.0 / math.sqrt(sz))
                point[:2] = base[:2] + (surface[:2] - base[:2]) * sxy
                point[2] = base[2] + (surface[2] - base[2]) * sz + gap
                frames.append(Frame(point, mode, pid, compression, chosen=tick == 4))
            current = frames[-1].tip.copy()
            toward = self.ik.station[:2] - current[:2]
            toward /= np.linalg.norm(toward)
            lift = above + [*(toward * 0.035), 0.025]
            move(lift, 0.65, "lift", pid)
            for _ in range(8):
                frames.append(Frame(lift.copy(), "reveal", pid))
        move(park, max(1.0, np.linalg.norm(park - current) * 1.875 / 0.38), "return", arch=0.025)
        frames.extend(Frame(park.copy(), "final") for _ in range(20))
        return frames

    def clearance(self, vertices: np.ndarray, active: str | None = None, compression: float = 0.0) -> float:
        table = np.asarray(self.scene.table["size"])
        over_table = np.all(np.abs(vertices[:, :2]) <= table[:2], axis=1)
        minimum = float(np.min(vertices[over_table, 2] - TABLE_TOP_Z)) if over_table.any() else 1.0
        for pid, (origin, grid, heights) in self.fields.items():
            level = compression if pid == active else 0.0
            sz = 1.0 - 0.25 * level
            sxy = min(SQUISH_XY, 1.0 / math.sqrt(sz))
            xy = origin[:2] + (vertices[:, :2] - origin[:2]) / sxy
            coords = (xy - origin[:2] - grid[0]) / 0.001
            inside = np.all((coords >= 0) & (coords <= len(grid) - 1), axis=1)
            if not inside.any():
                continue
            top = map_coordinates(heights, coords[inside].T, order=1, mode="nearest")
            top = origin[2] + (top - origin[2]) * sz
            minimum = min(minimum, float(np.min(vertices[inside, 2] - top)))
        return minimum

    def render(self, frame: Frame, index: int) -> tuple[np.ndarray, dict[str, Any]]:
        import mujoco

        pose, vertices = self.ik.solve(frame.tip)
        set_pose(self.model, self.data, self.arm, pose, prefix="eh")
        self.data.time = index / FPS
        for pid, item in self.sync.toys.items():
            item["level"] = frame.compression if frame.part_id == pid else 0.0
        if frame.chosen:
            self.sync.accept_touch(frame.part_id, self.data.time)
        mujoco.mj_forward(self.model, self.data)
        rgb = self.renderer.render(self.data, camera="frontview", scene_transform=self.decorate_scene)
        delta = np.einsum("bij,bkj->bik", pose.rotations, self.arm.rest)
        offsets = pose.positions - np.einsum("bij,bj->bi", delta, self.arm.heads)
        bones, weights = self.arm.influence_bones, self.arm.influence_weights
        moved = np.einsum("nkij,nj->nki", delta[bones], self.sleeve_vertices) + offsets[bones]
        sleeve = np.einsum("nk,nki->ni", weights, moved)[np.unique(self.sleeve_faces)]
        triangles = vertices[self.arm.triangles]
        samples = [vertices, triangles.mean(axis=1), sleeve]
        samples.extend((triangles[:, k] + triangles[:, (k + 1) % 3]) * 0.5 for k in range(3))
        clearance = self.clearance(np.vstack(samples), frame.part_id, frame.compression)
        return rgb, {
            "clearance_m": clearance,
            "wrist_swing_deg": math.degrees(self.arm.wrist_swing(pose)),
            "tip": frame.tip.tolist(),
            "phase": frame.phase,
            "part_id": frame.part_id,
            "chosen": frame.chosen,
            "compression": frame.compression,
        }

    def decorate_scene(self, scene: Any, data: Any) -> None:
        import mujoco

        self.sync.deform_scene(scene, data)
        for geom in scene.geoms[: scene.ngeom]:
            if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_SKIN):
                geom.category = mujoco.mjtCatBit.mjCAT_DECOR

    def close(self) -> None:
        self.renderer.close()


@dataclass
class PointFrame(Frame):
    heading: float = 0.0
    pitch: float = math.radians(61)
    roll: float = math.radians(-12)


class PointIK(FingerIK):
    def __init__(self, model: Any, data: Any) -> None:
        super().__init__(model, data)
        self.heading = 0.0
        self.pitch = math.radians(61)
        self.roll = math.radians(-12)

    def hand(self, heading: float, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rotation = self.arm.wrist_rotation(hand_frame(heading, pitch, self.roll))
        pose = self.arm.hand_pose(rotation, np.zeros(3), self.local)
        tips = self.arm.skin(pose, self.tip_ids)
        tip = tips[np.argmin(tips[:, 2])]
        bone = self.arm.index[FINGERS["index"][-1]]
        axis = pose.rotations[bone] @ np.array([0.0, 1.0, 0.0])
        return rotation, tip, axis

    def solve(self, target: np.ndarray) -> tuple[Any, np.ndarray]:
        arm = self.arm
        rotation, tip, _ = self.hand(self.heading, self.pitch)
        wrist = np.asarray(target) - tip
        shoulder = wrist + self.reach_fraction(target) * self.length * self.shoulder_direction
        pose = arm.arm_pose(shoulder, wrist, rotation, self.local, self.pole)
        return pose, arm.skin(pose)


class HumanPointRenderer(HumanTouchRenderer):
    """Non-contact open-air pointing renderer (styles ``'A'``, ``'B'``, ``'C'``)."""

    def __init__(self, scene: Scene) -> None:
        super().__init__(scene)
        self.ik = PointIK(self.model, self.data)

    def timeline(self, order: list[str], style: str = "A") -> list[PointFrame]:
        if style not in POINT_STYLES:
            raise ValueError(f"unknown pointing style: {style!r}; expected one of {tuple(POINT_STYLES)}")
        params = POINT_STYLE_PARAMS[style]
        pitch = math.radians(params["pitch"])

        def point(pid: str, distance: float, phase: str = "point") -> PointFrame:
            surface = self.targets[pid]
            heading = math.atan2(*(surface[:2] - 1.25 * self.ik.station[:2])[::-1])
            _, _, axis = self.ik.hand(heading, pitch)
            return PointFrame(surface - distance * axis, phase, pid, heading=heading, pitch=pitch)

        first = point(order[0], params.get("hold", params.get("ready")))
        park = PointFrame(
            np.array([*self.ik.station[:2], TABLE_TOP_Z + 0.48]),
            "initial",
            heading=first.heading,
            pitch=pitch,
        )
        frames = [replace(park) for _ in range(8)]
        current = park

        def move(target: PointFrame, seconds: float, phase: str, arch: float = 0.0) -> None:
            nonlocal current
            start = current
            count = max(2, round(seconds * FPS))
            angle = (target.heading - start.heading + math.pi) % (2 * math.pi) - math.pi
            for tick in range(1, count + 1):
                u = float(smooth(tick / count))
                tip = start.tip + u * (target.tip - start.tip)
                tip[2] += arch * 16 * u * u * (1 - u) * (1 - u)
                frames.append(
                    PointFrame(
                        tip,
                        phase,
                        target.part_id,
                        heading=start.heading + u * angle,
                        pitch=start.pitch + u * (target.pitch - start.pitch),
                    )
                )
            current = target

        def hold(target: PointFrame, seconds: float) -> None:
            nonlocal current
            count = round(seconds * FPS)
            frames.extend(replace(target, phase="point", chosen=tick == count // 2) for tick in range(count))
            current = target

        for pid in order:
            if style == "A":
                target = point(pid, params["hold"])
                seconds = max(0.70, np.linalg.norm(target.tip - current.tip) * 1.875 / 0.42)
                move(target, seconds, "reach", arch=0.018)
                hold(target, 0.75)
            elif style == "B":
                ready, target = point(pid, params["ready"]), point(pid, params["jab"])
                seconds = max(0.55, np.linalg.norm(ready.tip - current.tip) * 1.875 / 0.44)
                move(ready, seconds, "ready", arch=0.018)
                move(target, 0.25, "air jab")
                hold(target, 0.45)
                move(ready, 0.30, "pull back")
            else:
                target = point(pid, params["hold"])
                seconds = max(0.80, np.linalg.norm(target.tip - current.tip) * 1.875 / 0.40)
                move(target, seconds, "arc", arch=0.065)
                hold(target, 0.65)
        move(
            replace(park, heading=current.heading),
            max(0.9, np.linalg.norm(park.tip - current.tip) * 1.875 / 0.42),
            "leave",
            arch=0.025,
        )
        frames.extend(replace(frames[-1], phase="final", part_id=None) for _ in range(16))
        return frames

    def render(self, frame: PointFrame, index: int) -> tuple[np.ndarray, dict[str, Any]]:
        self.ik.heading, self.ik.pitch = frame.heading, frame.pitch
        self.ik.roll = frame.roll
        rgb, record = super().render(replace(frame, chosen=False), index)
        record["chosen"] = frame.chosen
        return rgb, record

    def decorate_scene(self, scene: Any, data: Any) -> None:
        import mujoco

        for geom in scene.geoms[: scene.ngeom]:
            if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_SKIN):
                geom.category = mujoco.mjtCatBit.mjCAT_DECOR


def render_human_hand_instruction(
    task: Any,
    *,
    mode: str = "press",
    press_glow: bool = True,
    style: str = "A",
    policy_frame: bool = True,
    stride: int = 1,
) -> np.ndarray:
    """Render a human-hand video instruction for a ``touch_in_order`` Task.

    Parameters
    ----------
    task:
        A ``touch_in_order/object`` or ``touch_in_order/spatial`` Task.
    mode:
        ``"press"`` (contact press with toy squash), ``"point"`` (18 mm hover
        with optional press glow), or ``"air_point"`` (non-contact open-air
        pointing using ``style`` in ``{"A", "B", "C"}``, no glow or squash).
    press_glow:
        For ``"press"`` and ``"point"``, set ``False`` to suppress the lit
        press-glow cue while keeping identical hand motion.
    style:
        Pointing style (``"A"``, ``"B"``, or ``"C"``) used when ``mode="air_point"``.
    policy_frame:
        If ``True`` (default), crop/resize frames to the ``224 x 224`` policy view;
        if ``False``, return native ``640 x 512`` renders.
    stride:
        Render every ``stride``-th timeline tick (default ``1`` = full 20 fps clip).
    """
    if mode not in ("press", "point", "air_point"):
        raise ValueError("mode must be 'press', 'point', or 'air_point'")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    scene = Scene.from_dict(task.instruction_spec["instruction_scenes"][0])
    order = list(task.mission["order"])
    renderer: HumanTouchRenderer = HumanPointRenderer(scene) if mode == "air_point" else HumanTouchRenderer(scene)
    try:
        timeline = renderer.timeline(order, style) if mode == "air_point" else renderer.timeline(order, mode)
        from vifbench.interface.suite import to_policy_frame

        key = "touch_in_order/spatial" if task.mission.get("level") == "hard" else "touch_in_order/object"
        frames: list[np.ndarray] = []
        cue_mode = "glow" if press_glow else "off"
        with press_cue_render_mode(cue_mode):
            for idx, frame in enumerate(timeline):
                if idx % stride == 0:
                    rgb, _ = renderer.render(frame, idx)
                    frames.append(to_policy_frame(key, rgb) if policy_frame else rgb)
                elif mode != "air_point" and frame.chosen:
                    # Preserve accepted-touch glow state on skipped frames.
                    renderer.sync.accept_touch(frame.part_id, idx / FPS)
        return np.asarray(frames, dtype=np.uint8)
    finally:
        renderer.close()


__all__ = [
    "CONTRACT",
    "FPS",
    "Frame",
    "FingerIK",
    "HumanPointRenderer",
    "HumanTouchRenderer",
    "POINT_CONTRACT",
    "POINT_STYLES",
    "PointFrame",
    "PointIK",
    "render_human_hand_instruction",
]

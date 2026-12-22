"""Kinematic human arm for the A2-human (``a2h``) demonstrator.

The asset is the right arm of the MakeHuman/MPFB2 hm08 base mesh (CC0, see
``assets/human_arm/``), skinned to 24 bones of the MPFB2 ``default`` rig.
Nothing here is simulated: every bone is a MuJoCo mocap body whose world pose
is computed in numpy each frame, and the mesh is a visual-only MuJoCo
``<skin>`` (linear blend skinning).  The same skinning is reproduced in numpy
(:meth:`ArmModel.skin`) so that release gates can measure the rendered surface
exactly.

Frames: the asset frame is MPFB2's armature frame (metres, z up, the figure
faces -y).  A bone's rest rotation has the bone direction as its local y axis
(Blender convention).  Posing composes local rotations in each bone's rest
frame: ``R_child = R_parent @ R_rest_parent.T @ R_rest_child @ R_local``.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "human_arm"
ASSET_PATH = ASSET_DIR / "arm_right.npz"

UPPER = ("upperarm01.R", "upperarm02.R")
FORE = ("lowerarm01.R", "lowerarm02.R")
WRIST = "wrist.R"
FINGERS = {
    "thumb": ("finger1-1.R", "finger1-2.R", "finger1-3.R"),
    "index": ("finger2-1.R", "finger2-2.R", "finger2-3.R"),
    "middle": ("finger3-1.R", "finger3-2.R", "finger3-3.R"),
    "ring": ("finger4-1.R", "finger4-2.R", "finger4-3.R"),
    "little": ("finger5-1.R", "finger5-2.R", "finger5-3.R"),
}
# Share of the forearm pronation carried by each forearm bone; the wrist bone
# carries all of it.  Skin near the elbow therefore barely twists.
FOREARM_TWIST_SHARE = {"lowerarm01.R": 0.30, "lowerarm02.R": 0.75}

SKIN_RGBA = (0.80, 0.60, 0.49, 1.0)


def rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-15 or angle == 0.0:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrix to a unit quaternion (w, x, y, z) with w >= 0."""

    m = np.asarray(matrix, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    quat = np.asarray(q, dtype=float)
    quat /= np.linalg.norm(quat)
    return -quat if quat[0] < 0.0 else quat


@dataclass
class ArmPose:
    """World rotation and head position of every bone."""

    rotations: np.ndarray  # (B, 3, 3)
    positions: np.ndarray  # (B, 3)


@dataclass
class ArmModel:
    vertices: np.ndarray
    triangles: np.ndarray
    influence_bones: np.ndarray
    influence_weights: np.ndarray
    bone_names: tuple[str, ...]
    parents: np.ndarray
    heads: np.ndarray
    tails: np.ndarray
    rest: np.ndarray
    finger_tips: np.ndarray
    cut_boundary: np.ndarray
    index: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index = {name: i for i, name in enumerate(self.bone_names)}
        shoulder = self.heads[self.index[UPPER[0]]]
        elbow = self.heads[self.index[FORE[0]]]
        wrist = self.heads[self.index[WRIST]]
        self.shoulder0 = shoulder
        self.elbow0 = elbow
        self.wrist0 = wrist
        self.upper_length = float(np.linalg.norm(elbow - shoulder))
        self.fore_length = float(np.linalg.norm(wrist - elbow))
        dominant = self.influence_bones[:, 0]
        self.bone_vertices = {
            name: np.flatnonzero(
                (dominant == i) & (self.influence_weights[:, 0] >= 0.5)
            )
            for name, i in self.index.items()
        }
        # Rest hand frame: columns are forward (wrist -> knuckles), radial
        # (little -> index knuckle) and dorsal (back of the hand).
        knuckles = np.array(
            [self.heads[self.index[FINGERS[f][0]]] for f in ("index", "middle", "ring", "little")]
        )
        forward = knuckles.mean(axis=0) - wrist
        forward /= np.linalg.norm(forward)
        radial = knuckles[0] - knuckles[3]
        radial -= (radial @ forward) * forward
        radial /= np.linalg.norm(radial)
        dorsal = np.cross(forward, radial)
        self.hand_rest_frame = np.column_stack([forward, radial, dorsal])
        # Hand-local helpers are expressed in this frame with origin at the
        # wrist joint.
        self.hand_bones = tuple(
            name for name in self.bone_names if name not in UPPER + FORE
        )

    # -- forward kinematics -------------------------------------------------
    def rest_pose(self) -> ArmPose:
        return ArmPose(self.rest.copy(), self.heads.copy())

    def hand_pose(
        self,
        wrist_rotation: np.ndarray,
        wrist_position: np.ndarray,
        local: Mapping[str, np.ndarray],
        pose: ArmPose | None = None,
    ) -> ArmPose:
        """Pose the wrist bone and propagate finger rotations down the hand.

        ``wrist_rotation`` is the world rotation of the wrist *bone* (not the
        hand frame); ``local`` maps bone name to its local rotation.
        """

        result = pose if pose is not None else self.rest_pose()
        w = self.index[WRIST]
        result.rotations[w] = wrist_rotation
        result.positions[w] = wrist_position
        for name in self.hand_bones:
            i = self.index[name]
            if i == w:
                continue
            parent = int(self.parents[i])
            parent_rotation = result.rotations[parent]
            to_parent = parent_rotation @ self.rest[parent].T
            result.positions[i] = result.positions[parent] + to_parent @ (
                self.heads[i] - self.heads[parent]
            )
            rotation = to_parent @ self.rest[i]
            if name in local:
                rotation = rotation @ local[name]
            result.rotations[i] = rotation
        return result

    def skin(self, pose: ArmPose, vertex_ids: np.ndarray | None = None) -> np.ndarray:
        """Linear blend skinning identical to MuJoCo's skin update."""

        ids = np.arange(len(self.vertices)) if vertex_ids is None else vertex_ids
        deltas = np.einsum("bij,bkj->bik", pose.rotations, self.rest)
        offsets = pose.positions - np.einsum("bij,bj->bi", deltas, self.heads)
        bones = self.influence_bones[ids]
        weights = self.influence_weights[ids]
        rest = self.vertices[ids]
        moved = np.einsum("nkij,nj->nki", deltas[bones], rest) + offsets[bones]
        return np.einsum("nk,nki->ni", weights, moved)

    def wrist_rotation(self, frame: np.ndarray) -> np.ndarray:
        """World rotation of the wrist bone that realises a world hand frame."""

        return frame @ self.hand_rest_frame.T @ self.rest[self.index[WRIST]]

    def hand_frame_of(self, wrist_rotation: np.ndarray) -> np.ndarray:
        return wrist_rotation @ self.rest[self.index[WRIST]].T @ self.hand_rest_frame

    def elbow(self, shoulder: np.ndarray, wrist: np.ndarray, pole: np.ndarray) -> np.ndarray:
        """Two-link elbow position; ``pole`` biases the bend direction."""

        reach = wrist - shoulder
        distance = float(np.linalg.norm(reach))
        upper, fore = self.upper_length, self.fore_length
        distance = float(np.clip(distance, abs(upper - fore) + 1e-6, upper + fore - 1e-9))
        axis = reach / max(float(np.linalg.norm(reach)), 1e-12)
        along = (upper**2 - fore**2 + distance**2) / (2.0 * distance)
        height = math.sqrt(max(upper**2 - along**2, 0.0))
        bend = pole - (pole @ axis) * axis
        bend /= max(float(np.linalg.norm(bend)), 1e-12)
        return shoulder + along * axis + height * bend

    def segment_rotations(
        self, shoulder: np.ndarray, wrist: np.ndarray, pole: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Elbow position and the world delta rotations (rest -> posed) of
        the rigid upper arm and of the forearm before pronation."""

        pole = np.asarray(pole, dtype=float)
        elbow = self.elbow(shoulder, wrist, pole)
        u = (elbow - shoulder) / self.upper_length
        f = (wrist - elbow) / max(float(np.linalg.norm(wrist - elbow)), 1e-12)
        normal = np.cross(u, f)
        if float(np.linalg.norm(normal)) < 1e-6:
            normal = np.cross(pole, u)
        normal /= np.linalg.norm(normal)
        u0 = (self.elbow0 - self.shoulder0) / self.upper_length
        f0 = (self.wrist0 - self.elbow0) / self.fore_length
        n0 = np.cross(u0, f0)
        n0 /= np.linalg.norm(n0)
        upper = np.column_stack([u, normal, np.cross(u, normal)]) @ np.column_stack(
            [u0, n0, np.cross(u0, n0)]
        ).T
        fore = np.column_stack([f, normal, np.cross(f, normal)]) @ np.column_stack(
            [f0, n0, np.cross(f0, n0)]
        ).T
        return elbow, upper, fore

    def cut_points(self, shoulder: np.ndarray, wrist: np.ndarray, pole: np.ndarray) -> np.ndarray:
        """World positions of the open shoulder-cut loop (rigid with the upper
        arm: every cut vertex is weighted to the upper-arm bones)."""

        _, upper, _ = self.segment_rotations(np.asarray(shoulder, dtype=float), np.asarray(wrist, dtype=float), pole)
        return shoulder + (self.vertices[self.cut_boundary] - self.shoulder0) @ upper.T

    def arm_pose(
        self,
        shoulder: np.ndarray,
        wrist_position: np.ndarray,
        wrist_rotation: np.ndarray,
        local: Mapping[str, np.ndarray],
        pole: np.ndarray,
    ) -> ArmPose:
        """Full arm pose: two-link IK to the wrist, then the posed hand.

        The shoulder must lie within reach; callers place it so.  Upper arm
        and forearm are rigid; forearm pronation is shared between the two
        forearm bones (``FOREARM_TWIST_SHARE``) so the skin twists gradually.
        """

        shoulder = np.asarray(shoulder, dtype=float)
        wrist_position = np.asarray(wrist_position, dtype=float)
        elbow, upper_delta, fore_delta = self.segment_rotations(shoulder, wrist_position, pole)
        f = (wrist_position - elbow) / max(float(np.linalg.norm(wrist_position - elbow)), 1e-12)
        carried = fore_delta @ self.rest[self.index[WRIST]]
        twist = twist_about(wrist_rotation @ carried.T, f)
        pose = self.rest_pose()
        for name in UPPER:
            i = self.index[name]
            pose.rotations[i] = upper_delta @ self.rest[i]
            pose.positions[i] = shoulder + upper_delta @ (self.heads[i] - self.shoulder0)
        for name in FORE:
            i = self.index[name]
            delta = rotation_about(f, FOREARM_TWIST_SHARE[name] * twist) @ fore_delta
            pose.rotations[i] = delta @ self.rest[i]
            pose.positions[i] = elbow + fore_delta @ (self.heads[i] - self.elbow0)
        return self.hand_pose(wrist_rotation, wrist_position, local, pose)

    def wrist_swing(self, pose: ArmPose) -> float:
        """Angle (rad) between forearm-carried and actual hand, twist removed."""

        f = pose.positions[self.index[WRIST]] - pose.positions[self.index[FORE[0]]]
        f /= np.linalg.norm(f)
        i = self.index[FORE[1]]
        carried = pose.rotations[i] @ self.rest[i].T @ self.rest[self.index[WRIST]]
        delta = pose.rotations[self.index[WRIST]] @ carried.T
        twist = twist_about(delta, f)
        swing = rotation_about(f, -twist) @ delta
        return float(math.acos(np.clip((np.trace(swing) - 1.0) / 2.0, -1.0, 1.0)))

    # -- MJCF ---------------------------------------------------------------
    def mjcf(self, prefix: str = "a2h") -> tuple[str, str, str]:
        """Return (asset, worldbody, deformable) XML fragments."""

        material = f"{prefix}_skin_material"
        assets = (
            f'<material name="{material}" rgba="'
            + " ".join(f"{v:.3g}" for v in SKIN_RGBA)
            + '" specular="0.18" shininess="0.22" reflectance="0"/>'
        )
        bodies = []
        bones = []
        for i, name in enumerate(self.bone_names):
            body = f"{prefix}_bone_{i:02d}"
            quat = matrix_to_quat(self.rest[i])
            head = self.heads[i]
            bodies.append(
                f'<body name="{body}" mocap="true" '
                f'pos="{head[0]:.9g} {head[1]:.9g} {head[2]:.9g}" '
                f'quat="{quat[0]:.9g} {quat[1]:.9g} {quat[2]:.9g} {quat[3]:.9g}"/>'
            )
            ids = []
            weights = []
            for k in range(self.influence_bones.shape[1]):
                mask = (self.influence_bones[:, k] == i) & (self.influence_weights[:, k] > 0.0)
                ids.append(np.flatnonzero(mask))
                weights.append(self.influence_weights[mask, k])
            vertex_ids = np.concatenate(ids)
            order = np.argsort(vertex_ids, kind="stable")
            vertex_ids = vertex_ids[order]
            vertex_weights = np.concatenate(weights)[order]
            if len(vertex_ids) == 0:
                continue
            bones.append(
                f'<bone body="{body}" '
                f'bindpos="{head[0]:.9g} {head[1]:.9g} {head[2]:.9g}" '
                f'bindquat="{quat[0]:.9g} {quat[1]:.9g} {quat[2]:.9g} {quat[3]:.9g}" '
                f'vertid="{" ".join(str(int(v)) for v in vertex_ids)}" '
                f'vertweight="{" ".join(f"{w:.6g}" for w in vertex_weights)}"/>'
            )
        vertex = " ".join(f"{v:.7g}" for v in self.vertices.ravel())
        face = " ".join(str(int(v)) for v in self.triangles.ravel())
        deformable = (
            f'<deformable><skin name="{prefix}_skin" material="{html.escape(material)}" '
            f'vertex="{vertex}" face="{face}">{"".join(bones)}</skin></deformable>'
        )
        return assets, "".join(bodies), deformable

    def body_names(self, prefix: str = "a2h") -> list[str]:
        return [f"{prefix}_bone_{i:02d}" for i in range(len(self.bone_names))]


# -- grip library ---------------------------------------------------------
# Local rotations are flexion about each finger bone's local x axis (positive
# curls toward the palm; verified against renders).  The thumb's first bone
# also takes palmar abduction (local z) and axial rotation (local y).

def _x(angle: float) -> np.ndarray:
    return rotation_about((1.0, 0.0, 0.0), angle)


def _finger(name: str, angles: tuple[float, float, float]) -> dict[str, np.ndarray]:
    return {bone: _x(angle) for bone, angle in zip(FINGERS[name], angles)}


def _thumb(cmc_x: float, cmc_z: float, cmc_y: float, mcp: float, ip: float) -> dict[str, np.ndarray]:
    bones = FINGERS["thumb"]
    return {
        bones[0]: rotation_about((0.0, 0.0, 1.0), cmc_z)
        @ rotation_about((0.0, 1.0, 0.0), cmc_y)
        @ _x(cmc_x),
        bones[1]: _x(mcp),
        bones[2]: _x(ip),
    }


POINT_PARAMETERS = {
    "index": (0.06, 0.10, 0.06),
    "middle": (1.35, 1.55, 0.95),
    "ring": (1.40, 1.55, 0.95),
    "little": (1.45, 1.50, 0.90),
    "thumb": (0.55, -0.15, 0.0, 0.45, 0.35),
}


def point_local() -> dict[str, np.ndarray]:
    local: dict[str, np.ndarray] = {}
    for name in ("index", "middle", "ring", "little"):
        local.update(_finger(name, POINT_PARAMETERS[name]))
    local.update(_thumb(*POINT_PARAMETERS["thumb"]))
    return local


# Pinch family: a top-down tip pinch, thumb on the near side of the object
# and index on the far side.  Each keyframe is (thumb CMC flexion x, CMC
# abduction z, CMC axial rotation y, thumb MCP, thumb IP, index MCP, index
# PIP, curl scale of the other three fingers, hand pitch); index DIP is
# 0.65 * PIP.  Keyframes were fitted offline (scripts/fit_human_pinch.py):
# at the keyframe's hand pitch and zero roll the index tip points down and
# slightly back, the thumb tip down and forward, the pads face each other
# across a horizontal line, and nothing hangs more than 8 mm below the pads.
# They run from closed (pads ~8 mm apart) to open (~110 mm); the renderer
# finds the closure for a separation by bisection, so the apertures listed
# here are nominal.
PINCH_APERTURES = (0.008, 0.03, 0.055, 0.08, 0.11)
PINCH_KEYS = (
    (0.9510, -1.4707, -0.6444, 0.2881, -0.2000, 1.0595, 0.2209, 1.1035, 0.3768),
    (0.9039, -1.6000, -0.7295, 0.2271, -0.2000, 0.9995, 0.0602, 1.1031, 0.4408),
    (0.7172, -1.6000, -0.7966, 0.1922, -0.1084, 0.8367, 0.0607, 1.1028, 0.4753),
    (0.5394, -1.6000, -0.9456, 0.1466, 0.0748, 0.5405, 0.1989, 1.1025, 0.4887),
    (0.2260, -1.6000, -1.0320, 0.0520, 0.3180, 0.3540, 0.2980, 1.1020, 0.4370),
)
PINCH_REST_CURL = {
    "middle": (0.55, 0.75, 0.45),
    "ring": (0.70, 0.85, 0.50),
    "little": (0.85, 0.90, 0.50),
}


def pinch_local(closure: float) -> dict[str, np.ndarray]:
    """Pinch pose for ``closure`` in [0, 1]: 0 the widest keyframe, 1 closed."""

    closure = float(np.clip(closure, 0.0, 1.0))
    position = (1.0 - closure) * (len(PINCH_KEYS) - 1)
    lower = min(int(math.floor(position)), len(PINCH_KEYS) - 2)
    fraction = position - lower
    key = (1.0 - fraction) * np.asarray(PINCH_KEYS[lower]) + fraction * np.asarray(
        PINCH_KEYS[lower + 1]
    )
    cmc_x, cmc_z, cmc_y, thumb_mcp, thumb_ip, index_mcp, index_pip, curl = (float(v) for v in key[:8])
    local = _thumb(cmc_x, cmc_z, cmc_y, thumb_mcp, thumb_ip)
    local.update(_finger("index", (index_mcp, index_pip, 0.65 * index_pip)))
    for name, angles in PINCH_REST_CURL.items():
        local.update(_finger(name, tuple(curl * a for a in angles)))
    return local


def pinch_pitch(closure: float) -> float:
    """Hand pitch (rad) at which the pinch keyframes were fitted."""

    closure = float(np.clip(closure, 0.0, 1.0))
    position = (1.0 - closure) * (len(PINCH_KEYS) - 1)
    lower = min(int(math.floor(position)), len(PINCH_KEYS) - 2)
    fraction = position - lower
    return float((1.0 - fraction) * PINCH_KEYS[lower][8] + fraction * PINCH_KEYS[lower + 1][8])


def hand_frame(heading: float, pitch: float, roll: float) -> np.ndarray:
    """World hand frame: columns forward, radial, dorsal.

    ``pitch`` tilts the fingers below the horizon; ``roll`` turns the radial
    (thumb) side upward about the forward axis.  Zero roll is palm down.
    """

    forward = np.array(
        [math.cos(pitch) * math.cos(heading), math.cos(pitch) * math.sin(heading), -math.sin(pitch)]
    )
    left = np.array([-math.sin(heading), math.cos(heading), 0.0])
    up = np.cross(forward, left)
    radial = left * math.cos(roll) + up * math.sin(roll)
    dorsal = -left * math.sin(roll) + up * math.cos(roll)
    return np.column_stack([forward, radial, dorsal])


def twist_about(rotation: np.ndarray, axis: np.ndarray) -> float:
    """Signed twist angle of ``rotation`` about unit ``axis`` (swing-twist)."""

    quat = matrix_to_quat(rotation)
    along = float(quat[1:] @ axis)
    return 2.0 * math.atan2(along, quat[0])


@lru_cache(maxsize=1)
def load_arm_model(path: str = str(ASSET_PATH)) -> ArmModel:
    with np.load(path, allow_pickle=False) as data:
        return ArmModel(
            vertices=data["vertices"].astype(float),
            triangles=data["triangles"].astype(np.int32),
            influence_bones=data["influence_bones"].astype(np.int64),
            influence_weights=data["influence_weights"].astype(float),
            bone_names=tuple(str(name) for name in data["bone_names"]),
            parents=data["bone_parents"].astype(np.int64),
            heads=data["bone_heads"].astype(float),
            tails=data["bone_tails"].astype(float),
            rest=data["bone_rest"].astype(float),
            finger_tips=data["finger_tips"].astype(float),
            cut_boundary=data["cut_boundary"].astype(np.int64),
        )


def set_pose(model, data, arm: ArmModel, pose: ArmPose, prefix: str = "a2h") -> None:
    """Write an arm pose into the mocap slots of a compiled MuJoCo model."""

    import mujoco

    for i, body in enumerate(arm.body_names(prefix)):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        mocap = int(model.body_mocapid[body_id])
        data.mocap_pos[mocap] = pose.positions[i]
        data.mocap_quat[mocap] = matrix_to_quat(pose.rotations[i])

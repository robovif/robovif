"""Robot-execution backend environment for paper_cut v2: the contract render rig as an
OSC end effector with a suction cup (the bookcase_shelves/box_modules
pattern).

The pi0.5 bridge speaks OSC chunks (n, 7) against a 9-dim control state and
a scene camera.  This env wraps the SAME rig, geometry and validated motion
primitives as the demo renderer (render.execute_pick / execute_carry /
execute_press are shared verbatim), so a policy is evaluated in the world
the demos were filmed in.

Two action dialects, one rig:

- semantic ``{"goto"} / {"pick"} / {"place"}`` -- the SpecTabletopEnv
  dialect, so the existing PaperCutOracle drives this env unchanged.
  goto remembers the abstract target (a kit cell or a pane point); pick
  ARMS the cutout under the cup (abstract pick event; no motion -- since
  the 2026-09-24 oracle smoothing the approach runs once, below); the
  following goto onto the pane plans the wrist yaw for that destination
  (render.plan_pick_phi -- the yaw the cup grabs with fixes the wrist yaw
  needed to hold the motif upright there, so the physical attach waits
  until the destination is known), runs the validated approach (one joint
  transit through the hover) - attach - carry (one joint transit through
  lift and safe waypoint) to the pre-point, and place runs the corridor
  press, converge, seat glide and release.  Each control frame emits one
  (state, action) sample whose action is the measured per-frame EE
  displacement plus the commanded suction channel (pi0.5 training pairs).
- raw ``{"osc": [7]}`` -- the policy's dialect (uniform Furniture
  contract): action[:3] displaces the EE setpoint (per-step clamp 50 mm);
  action[3:6] is a world-frame left-composed rotation vector of the commanded
  tool frame (``R_cmd <- exp(cap(a[3:6], 0.25)) @ R_cmd``); action[6] drives
  the suction (>0.5 on, <-0.5 off).  When the incremental IK stalls (a joint
  branch from which the commanded pose is unreachable) the controller re-plans
  a configuration and walks to it in joint space -- a planner fallback, as a
  real robot's controller has; recoveries are counted.

Setpoint convention (uniform Furniture contract): action[:3] (clamped at
50 mm) is integrated into an EE setpoint with NO leash to the measured EE;
action[3:6] (clamped at 0.25 rad) is left-composed into the world-frame
commanded tool orientation ``_cmd_rot``; the setpoint is re-anchored on
reset, when switching from public OSC to a semantic plan, and after a
recovery transit. Consecutive oracle events retain command memory without
settles.

Oracle frames (semantic dialect) are DRIVEN through the raw-OSC dialect
(OSC contract v2, an earlier revision), so the recorded commands replay open-loop.
Since the plan sandbox also rejects plans whose
dialect execution needs a recovery, has a stuck frame or reverses the EE
direction outside the grip legs, and re-plans them (render.plan_piece);
each episode's motion audit (frames, path, reversals, stuck frames,
recoveries, fallbacks) is in render_metrics["motion"] / motion_audit and
in the recorded sidecar.

Attach/release semantics are ENV-AUTHORITATIVE (kinematic benchmark stage,
not a contact simulation): suction ON with the cup within ATTACH_TOL_M of
a kit cutout's top centre attaches it (it rides the cup, turning upright
as the wrist turns); suction OFF releases it -- it sticks flat to the
pane if its centre is within RELEASE_Y_TOL_M of the glass and inside the
pane, otherwise it drops where it is.  Every attach/release appends an
honest pick/place event at that moment (contract
``kinematic_suction_attach_release_v1``).  Free placement never "receptacles":
place events carry success=False / slotted=False by design and the
evaluator scores final poses (paper_cut).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable

import numpy as np

from vifbench.envs.robot_observation import (CONTROL_STATE_DIM,
                                             OSC_ACTION_DIM,
                                             control_state_vector)
from vifbench.envs.tabletop import Trajectory
from vifbench.families.paper_cut import render as R
from vifbench.families.paper_cut.common import (KIT_CELLS, PANE_HALF_X,
                                              PANE_HALF_Y, PARKING_SLOT,
                                              kit_cells, kit_transform,
                                              parking_slot)

OSC_STEP_CLAMP_M = 0.050      # per-control-step EE displacement cap (uniform Furniture)
STALL_ERR_M = 0.025           # EE tracking error that counts as a stall ...
STALL_FRAMES = 5              # ... for this many consecutive control frames -> recovery
ATTACH_TOL_M = 0.030          # cup-to-cutout-top distance that reads as suction
RELEASE_Y_TOL_M = 0.030       # cutout centre this close to the glass sticks
GOTO_TOL_M = 0.030            # abstract goto xy -> kit cell matching
SUCTION_ON = 0.5
SUCTION_OFF = -0.5
Z_DOWN = np.array([0.0, 0.0, -1.0])
Z_WALL = np.array([0.0, 1.0, 0.0])
CLOSE_TOL_M = 0.0005
CLOSE_EXACT_M = 1e-6        # the arm sits this close to its setpoint when a semantic step re-anchors it
OSC_ROT_CLAMP_RAD = 0.25      # per-control-step cap on world-frame tool rotation (uniform Furniture)
OSC_IK_RATE = 0.10   # per-frame joint rate cap of the raw-OSC IK step (the 0.012 rad/frame^2 acceleration clamp still binds)


def _rotvec_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation vector taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    axis = np.cross(a, b)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        if c > 0:
            return np.zeros(3)
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return perp / np.linalg.norm(perp) * math.pi
    return axis / n * math.atan2(n, c)


def _rot_exp(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _rot_log(Rm: np.ndarray) -> np.ndarray:
    c = min(1.0, max(-1.0, (float(np.trace(Rm)) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
    if math.sin(th) < 1e-6:          # ~pi: axis from the symmetric part
        Bm = (Rm + np.eye(3)) / 2.0
        k = np.sqrt(np.maximum(np.diag(Bm), 0.0))
        return k / max(np.linalg.norm(k), 1e-12) * th
    return w / (2 * math.sin(th)) * th


def _project_so3(Rm: np.ndarray) -> np.ndarray:
    u, _sv, vt = np.linalg.svd(Rm)
    R_out = u @ vt
    if np.linalg.det(R_out) < 0.0:
        u[:, -1] *= -1.0
        R_out = u @ vt
    return R_out


def osc_setpoint_mode() -> bool:
    """Always True: the integrated EE setpoint (owner rulings 2026-09-24/25,
    the bookcase/box convention of PR #20). The legacy relative mode and its
    VIF_FURNITURE_OSC_SETPOINT switch were removed 2026-10-05."""
    return True


_osc_setpoint_mode = osc_setpoint_mode   # pre-lane-F name


def _mujoco_forward(rig) -> None:
    import mujoco
    mujoco.mj_forward(rig.m, rig.d)


def _inplane_yaw_deg(quat: np.ndarray) -> float:
    """In-plane rotation of a cutout about the pane normal, relative to the
    upright target orientation (R.R_UPRIGHT), in degrees (-180, 180]."""
    return R.inplane_yaw_deg(quat)


def _pane_xy_of(world: np.ndarray) -> list[float]:
    return [float(world[0] - R.PANE_C[0]), float(world[2] - R.PANE_C[2])]


class _SampledRig(R._Rig):
    """The render rig with snap repurposed as the control-sample clock:
    no implicit rendering (frames render only on demand), one recorded
    (state, action) pair per control frame."""

    def __init__(self, xml: str, env: "PaperCutArmEnv") -> None:
        self._env: "PaperCutArmEnv" | None = None
        super().__init__(xml)
        self._env = env
        self._ee_last = self.ee()
        self._R_last = self.R().copy()
        self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])

    _R_ref = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    # the oracle's transit time law keeps the per-frame world rotation
    # (what action[3:6] commands) at 75% of the clamp
    RESID_STEP = 0.75 * OSC_ROT_CLAMP_RAD

    def residual_offsets(self, ees, Rs):
        del ees
        return [np.asarray(Rm, float) for Rm in Rs]

    def measured_action(self) -> np.ndarray:
        """This frame's measured control action under world-frame law:
        action[:3] = EE displacement, action[3:6] = world-frame rotation vector
        log(R_now @ R_last^T), action[6] = suction command."""
        env = self._env
        ee_now = self.ee()
        R_now = self.R()
        action = np.zeros(OSC_ACTION_DIM, dtype=np.float32)
        action[:3] = ee_now - self._ee_last
        action[3:6] = _rot_log(R_now @ self._R_last.T)
        action[6] = env._suction_command if env is not None else -1.0
        self._ee_last = ee_now
        self._R_last = R_now.copy()
        return action

    def _drive_command(self, env: "PaperCutArmEnv") -> np.ndarray:
        """OSC-DRIVEN oracle frame (paper_cut OSC contract v2): the shared
        primitive has just moved the rig to the configuration it wants for
        this frame.  Read that intent as an EE position + tool axis, put the
        rig back where the frame started, and reach the intent THROUGH the
        raw-OSC dialect (``_apply_osc_action``) with the command
        dpos = intent - setpoint, action[3:6] = the axis-residual rotation
        that makes the dialect's commanded axis equal the intended one.
        The frame's joints are therefore produced by exactly the code a
        policy's command runs through, so replaying the recorded commands
        from the same reset reproduces the video instruction (open-loop replay
        control); the primitives are feedback loops and read the achieved
        state on the next frame."""
        ref = getattr(self, "_ref", None)
        self._ref = None
        if ref is not None:
            # the primitive's own reference for this frame (not where its
            # IK step happened to land): the dialect is asked for exactly
            # what the primitive asked for, so a target the dialect cannot
            # reach shows up as tracking error and triggers its recovery
            p_int = ref[0]
            if ref[1] is not None:
                R_int = ref[1]
            else:
                R_int = self.R()
                if ref[2] is not None:
                    # axis-only reference: keep the achieved yaw, take the axis
                    z = ref[2] / np.linalg.norm(ref[2])
                    R_int = _rot_exp(_rotvec_between(R_int[:, 2], z)) @ R_int
        else:
            p_int = self.ee()
            R_int = self.R()
        R_int = np.array(R_int, float)
        for a, v in zip(self.qadr, self._q_frame):
            self.d.qpos[a] = v
        _mujoco_forward(self)
        sp = env._osc_sp if env._osc_sp is not None else self.ee()
        cmd = np.zeros(OSC_ACTION_DIM, dtype=np.float64)
        dpos = p_int - sp
        n = float(np.linalg.norm(dpos))
        cap = R.P_STEP_CAP if getattr(self, "_p_loop", False) else OSC_STEP_CLAMP_M
        if n > cap:
            dpos *= cap / n
        cmd[:3] = dpos
        rv = _rot_log(R_int @ env._cmd_rot.T)
        rn = float(np.linalg.norm(rv))
        if rn > OSC_ROT_CLAMP_RAD:
            rv *= OSC_ROT_CLAMP_RAD / rn
        cmd[3:6] = rv
        cmd[6] = (1.0 if self._tool_edge[0] else -1.0) if self._tool_edge is not None else env._suction_command
        return cmd.astype(np.float32)

    def _sandbox_drive_snap(self) -> None:
        """A sandbox frame under OSC drive: the REAL dialect step
        (class-level _apply_osc_action, so no recorder wrapper, no
        samples), so a sandboxed plan fails exactly where execution would."""
        env = self._env
        action = self._drive_command(env)
        type(env)._apply_osc_action(env, action, record_samples=False)
        self._track_step()
        self._apply_carry()
        self.log_frame(action)
        self._ee_last = self.ee()
        self._R_last = self.R().copy()
        self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])
        self._sandbox_frames += 1
        if self.carry is not None:
            pos, _ = self.get_mocap(self.carry[0])
            if self.carry_clamp is None and pos[1] > R.PANE_FRONT_Y - R.CARRY_PANE_GUARD:
                raise RuntimeError("sandbox: carry intrusion")
            if pos[1] - R.CUT_STICK_Y > R.MAX_PANE_DEPTH:
                raise RuntimeError("sandbox: pane depth")
        if self._sandbox_frames > self._sandbox_budget:
            raise RuntimeError("sandbox: frame budget")

    def snap(self) -> None:  # one control frame boundary
        if getattr(self, "_sandbox", False):
            if self._env is not None and self._env._osc_drive:
                return self._sandbox_drive_snap()
            return self._sandbox_snap()
        env = self._env
        drive = env is not None and env._osc_drive
        if drive:
            action = self._drive_command(env)
            # the recorder's instance-level wrapper (if installed) captures
            # the pre-action observation, applies and records `action`
            env._serve_cached = False
            env._apply_osc_action(action, record_samples=True)
        self._track_step()
        self._apply_carry()
        if env is None:
            return
        env._sim_time += 1.0 / R.FPS
        self.log_frame(action if drive else env._last_osc_cmd)
        env._last_osc_cmd = None
        if drive:
            self._ee_last = self.ee()
            self._R_last = self.R().copy()
            self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])
            frame_index = env._maybe_capture()
            if env._control_sample_callback is not None:
                env._control_sample_callback({"timestamp": float(env._sim_time), "action": action,
                                              "state": env._control_state(), "frame_index": frame_index})
            return
        measured = self.measured_action()
        action = measured if env._raw_action is None else env._raw_action.copy()
        self._q_frame = np.array([self.d.qpos[a] for a in self.qadr])
        # pre-action recorder contract (pi0.5 data contract v2): when
        # record_training_episodes has installed its instance-level _apply_osc_action
        # wrapper, every control frame is ECHOED through that choke point
        # with the observation functions serving the PREVIOUS frame's
        # cached obs.  Without the wrapper this path is skipped.
        if "_apply_osc_action" in vars(env) and env._raw_action is None:
            if env._obs_cache is not None:
                env._serve_cached = True
                env._echo_frame = True
                try:
                    env._apply_osc_action(action, record_samples=True)
                finally:
                    env._echo_frame = False
                    env._serve_cached = False
            env._obs_cache = (self.render_frame(), env._control_state())
        frame_index = env._maybe_capture()
        if env._control_sample_callback is not None:
            env._control_sample_callback(
                {
                    "timestamp": float(env._sim_time),
                    "action": action,
                    "state": env._control_state(),
                    "frame_index": frame_index,
                }
            )

    def suction(self, on: bool) -> None:
        # the recorded gripper channel flips WHEN the cup engages/releases
        super().suction(on)
        if self._env is not None:
            self._env._suction_on = bool(on)
            self._env._suction_command = 1.0 if on else -1.0

    def render_frame(self) -> np.ndarray:
        return self.render_now()


class PaperCutArmEnv:
    """Kinematic suction-arm execution backend for paper_cut v2 (module doc)."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("paper_cut",)
    osc_event_synthesis_contract = "kinematic_suction_attach_release_v1"

    # DART (recorder contract v3, transport phase only): the recorder reads the
    # EE height above the desk and this phase flag; free travel within 6 cm
    # of the room-side glass is not transport.
    table_surface_z = R.DESK_TOP
    DART_PANE_CLEARANCE_M = 0.06

    def _eef_pos(self):
        return self._require_reset().ee()

    @property
    def dart_phase(self) -> str:
        rig = self.rig
        if rig is None:
            return "task_event"
        return "transport" if float(rig.ee()[1]) < R.PANE_FRONT_Y - self.DART_PANE_CLEARANCE_M else "task_event"

    def __init__(self, seed: int = 0) -> None:
        del seed  # deterministic stage
        self.rig: _SampledRig | None = None
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._control_sample_callback: Callable[[dict[str, Any]], None] | None = None
        self._capture_callback: Callable[[float, np.ndarray], None] | None = None
        self._capture_interval: float | None = None
        self._stuck_yaw: dict[str, float] = {}
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._suction_command = -1.0
        self._suction_on = False
        self._last_tool_info: dict[str, Any] = {}
        self._raw_action: np.ndarray | None = None
        self._kit: dict[str, int] = {}          # cutout id -> kit cell (still on the tray)
        self._kit_xy: dict[str, np.ndarray] = {}  # cutout id -> spec kit xy
        self._stuck: dict[str, list[float]] = {}  # cutout id -> pane xy (spec)
        self._loose: dict[str, list[float]] = {}  # dropped cutouts, spec xy
        self._held: str | None = None
        self._armed: str | None = None          # semantic pick taken, attach pending
        self._plan: dict[str, Any] | None = None
        self._carried_to: list[float] | None = None
        self._pending: tuple[str, Any] | None = None
        self._tool_xy = np.array([-0.44, -0.34])
        self._metrics = R.new_metrics()
        self._rel_grab: tuple[np.ndarray, np.ndarray] | None = None
        self._stall = 0
        self._transit: list[np.ndarray] | None = None   # recovery joint path
        self._recoveries = 0
        self._obs_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._serve_cached = False
        self._echo_frame = False
        self._cmd_rot = np.eye(3)               # raw-OSC world-frame commanded tool orientation
        self._osc_sp: np.ndarray | None = None  # raw-OSC integrated EE setpoint
        self._osc_setpoint_on = osc_setpoint_mode()
        self._osc_drive = False                 # semantic (oracle) frames are driven through the OSC dialect
        self._last_osc_cmd: np.ndarray | None = None   # the raw-OSC command of the current policy frame (motion log)

    def close_semantic_step(self) -> None:
        """Continue the public setpoint across semantic event boundaries.

        No intermediate settle or stillness frames are emitted. Keeping the
        integrated command memory makes the same raw actions replay without
        a hidden semantic re-anchor.
        """

    def prepare_oracle_recording(self) -> None:
        """Prime the first pre-action observation without adding idle ticks."""
        self._obs_cache = (self.render(), self._control_state().copy())

    def finish_oracle(self) -> None:
        rig = self._require_reset()
        self._osc_drive = True
        try:
            R.finish_oracle(rig, self._metrics)
        finally:
            self._osc_drive = False

    def _reanchor_semantic(self, keep_ok: bool) -> None:
        """The semantic-step re-anchor (setpoint convention: around every
        semantic step), made invisible to an open-loop replay (2026-09-27).  A replay of the recorded commands never re-anchors, so
        a re-anchor that MOVES the setpoint shifts every later frame of the
        replay: measured on data_v4 (clean hard 10163 m2), the closing hold
        ran its 20 frames 4.7e-5 m short of CLOSE_EXACT_M and the replay
        deviated by up to 1.9e-4 m from there on (4 DART episodes likewise).
        So, on the semantic dialect's own path (``keep_ok``: the setpoint was
        integrated by the drive frames of semantic steps -- the closing hold,
        the end of a semantic step, the start of a semantic step that follows
        one): where the arm sits within CLOSE_EXACT_M of the setpoint (every
        other data_v4 episode), re-anchor as before; where it is still within
        CLOSE_TOL_M, KEEP the integrated setpoint (the pull toward it is below
        the settle tolerance, and the replay stays exact); beyond that,
        re-anchor (a stale setpoint would pull), counted in
        metrics['semantic_reanchor_jumps'].  A semantic step after raw-OSC
        policy steps (``keep_ok`` False) re-anchors unconditionally, as the
        convention states."""
        sp = self._osc_sp
        if sp is None or not self._osc_setpoint_on or self.rig is None or not keep_ok:
            self._osc_sp = None
            return
        gap = float(np.linalg.norm(self.rig.ee() - sp))
        if gap <= CLOSE_EXACT_M:
            self._osc_sp = None
        elif gap <= CLOSE_TOL_M:
            if not getattr(self.rig, "_sandbox", False):
                self._metrics["semantic_setpoint_kept"] = self._metrics.get("semantic_setpoint_kept", 0) + 1
        else:
            if not getattr(self.rig, "_sandbox", False):
                self._metrics["semantic_reanchor_jumps"] = self._metrics.get("semantic_reanchor_jumps", 0) + 1
            self._osc_sp = None

    def _commanded_frame(self) -> np.ndarray:
        """The world tool frame the dialect currently commands (zero rotation
        channels keep it)."""
        self._require_reset()
        return self._cmd_rot.copy()

    def action_contract(self) -> dict[str, Any]:
        from vifbench.action_contract import furniture_contract
        return furniture_contract(rotation=True, auxiliary="suction")

    def dialect_state(self) -> dict[str, Any]:
        """Public controller, tool ownership and events for scratch execution."""
        state = {"_osc_sp": None if self._osc_sp is None else self._osc_sp.copy(),
                 "_cmd_rot": self._cmd_rot.copy(), "_stall": self._stall,
                 "_transit": copy.deepcopy(self._transit), "_recoveries": self._recoveries,
                 "_sim_time": self._sim_time, "_suction_on": self._suction_on,
                 "_suction_command": self._suction_command,
                 "raw_recoveries": self._metrics.get("raw_recoveries"),
                 "__events": copy.deepcopy(self._trajectory.events)}
        for name in ("_held", "_armed", "_kit", "_stuck", "_stuck_yaw", "_loose",
                     "_rel_grab", "_last_tool_info", "_raw_action"):
            state[name] = copy.deepcopy(getattr(self, name))
        return state

    def load_dialect_state(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            if name == "raw_recoveries":
                if value is None:
                    self._metrics.pop("raw_recoveries", None)
                else:
                    self._metrics["raw_recoveries"] = value
            elif name == "__events":
                self._trajectory.events[:] = copy.deepcopy(value)
            else:
                setattr(self, name, copy.deepcopy(value))

    # ------------------------------------------------------------ setup

    def reset(self, scene_value: Any) -> dict[str, Any]:
        if hasattr(scene_value, "parts") and not isinstance(scene_value, dict):
            parts = [(str(spec["id"]), np.asarray(pose["xy"], float))
                     for spec, pose in scene_value.parts]
            table = scene_value.table
        else:
            parts = [(str(p["id"]), np.asarray(p["pose"]["xy"], float))
                     for p in scene_value["parts"]]
            table = scene_value["table"] if "table" in scene_value else scene_value
        # the scene part list IS the roster (difficulty rides on the scene): the hard
        # row carries all four motifs, paper_cut_easy two. render.reset_kit parks the
        # motif bodies an episode does not use below the floor.
        roster = [pid for pid, _ in parts]
        if not roster or len(set(roster)) != len(roster) or not set(roster) <= set(R.MOTIF_IDS):
            raise ValueError(
                f"paper_cut arm env expects distinct cutouts drawn from {tuple(R.MOTIF_IDS)}, got {roster}")
        # the episode's rigid-kit jitter comes off the SCENE, never off a
        # module constant: the cells this env matches against are the ones
        # the generator actually realised for this episode
        self._scale, self._translate = kit_transform(table)
        episode_cells = kit_cells(self._scale, self._translate)
        self._parking_xy = [
            float(v) for v in parking_slot(self._scale, self._translate)["xy"]
        ]
        cells = {}
        for pid, xy in parts:
            cell = min(range(len(episode_cells)), key=lambda c: np.linalg.norm(np.asarray(episode_cells[c]) - xy))
            if np.linalg.norm(np.asarray(episode_cells[cell]) - xy) > 1e-6:
                raise ValueError(f"paper_cut arm env: {pid} does not start on a kit cell")
            cells[pid] = cell
        # an n-cutout kit fills the FIRST n cells (the generator and render.reset_kit agree)
        if sorted(cells.values()) != list(range(len(parts))):
            raise ValueError("paper_cut arm env: kit cells are not a permutation of the first n cells")
        if self.rig is not None:
            self.rig.close()
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._suction_command = -1.0
        self._suction_on = False
        self._last_tool_info = {}
        self._raw_action = None
        self._kit = cells
        self._kit_xy = {pid: xy.copy() for pid, xy in parts}
        self._stuck = {}
        self._stuck_yaw = {}
        self._loose = {}
        self._held = None
        self._armed = None
        self._plan = None
        self._carried_to = None
        self._pending = None
        self._tool_xy = np.asarray(table.get("start_marker", [-0.44, -0.34]), float)
        self._metrics = R.new_metrics()
        self._rel_grab = None
        self._stall = 0
        self._transit = None
        self._recoveries = 0
        self._obs_cache = None
        self._serve_cached = False
        self._echo_frame = False
        self._cmd_rot = np.eye(3)
        self.rig = _SampledRig(R.build_scene_xml(self._scale, self._translate), self)
        order = [pid for pid, _c in sorted(cells.items(), key=lambda kv: kv[1])]
        R.reset_kit(self.rig, order, self._scale, self._translate)
        R._warmup(self.rig)
        self.rig.hold(0.3)
        self.rig._R_ref = self.rig.R().copy()      # the reset (cup-down) tool frame
        self.rig._R_last = self.rig.R().copy()
        self._cmd_rot = self.rig.R().copy()
        self._osc_sp = None
        self._osc_setpoint_on = osc_setpoint_mode()
        self._last_step_semantic = False
        self.rig._q_frame = R._snapshot(self.rig)
        # motion log, row 0 = the reset pose (the recorder's states[0])
        self.rig._motion_log = [(self.rig.ee(), None, False, None, R._quat(self.rig.R()))]
        self._last_osc_cmd = None
        return self.state()

    def close(self) -> None:
        if self.rig is not None:
            self.rig.close()
            self.rig = None

    def _require_reset(self) -> _SampledRig:
        if self.rig is None:
            raise RuntimeError("PaperCutArmEnv.reset must run before use")
        return self.rig

    def kit_pick_points(self) -> list[list[float]]:
        """World EE attach point for each PICK INDEX: pick k takes the
        cutout in kit cell k, which reset_kit laid on top of the stack.

        Derived from THIS episode's kit transform, so a jittered tray
        moves them -- which is the point. The cup face sits on the
        cutout's top surface (render.CUP_GAP is 0), so the point is the
        cell's cutout centre raised by the scaled half thickness."""
        self._require_reset()
        top = len(self._kit) - 1
        return [
            (
                R.tray_world(cell, layer=top - cell,
                             scale=self._scale, translate=self._translate)
                + np.array([0.0, 0.0, R.CUT_T * self._scale])
            ).tolist()
            for cell in range(len(self._kit))
        ]

    # ------------------------------------------------------ observations

    def state(self) -> dict[str, Any]:
        self._require_reset()
        parts = []
        for pid in sorted(self._kit_xy):
            held = pid == self._held
            actual_yaw = 0.0
            if pid in self._stuck or pid in self._loose or held:
                position, quaternion = self._require_reset().get_mocap(pid)
                xy = _pane_xy_of(position)
                actual_yaw = _inplane_yaw_deg(quaternion)
            else:
                xy = [float(v) for v in self._kit_xy[pid]]
            parts.append({"id": pid, "pose": {"xy": [float(v) for v in xy],
                          "yaw": actual_yaw},
                          "held": bool(held), "moving": pid in self._require_reset()._seating})
        return {
            "family": "paper_cut",
            "parts": parts,
            "receptacles": [{"id": PARKING_SLOT["id"], "xy": list(self._parking_xy)}],
            "occupancy": {PARKING_SLOT["id"]: None},
            "held_obj": self._held,
            "stuck": dict(self._stuck),
            "kit": {pid: cell for pid, cell in self._kit.items()},
            "tool_xy": [float(v) for v in self._tool_xy],
        }

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    @property
    def render_metrics(self) -> dict[str, Any]:
        if self.rig is not None:
            self._metrics["motion"] = self.motion_audit()
        return self._metrics

    def motion_audit(self) -> dict[str, Any]:
        """Per-episode motion statistics: frames, EE
        path length, direction reversals (all / outside the grip legs),
        stuck frames (commanded > 10 mm, realised < 2 mm), the dialect's
        stall recoveries and the pieces whose plan search found no
        recovery-free candidate; since the owner review of data_v4
        (2026-09-26) also the tool rotation per suction segment
        (excess_rotation_deg_max / _total: integrated minus geodesic).
        Written into the recorded sidecar."""
        rig = self._require_reset()
        out = R.audit_log(getattr(rig, "_motion_log", None) or [])
        out.pop("reversal_frames", None)
        out["raw_recoveries"] = int(self._recoveries)
        out["motion_fallbacks"] = int(self._metrics.get("motion_fallbacks", 0))
        out["motion_replans"] = int(self._metrics.get("motion_replans", 0))
        return out

    def _control_state(self) -> np.ndarray:
        rig = self._require_reset()
        flag = 1.0 if self._suction_on else 0.0
        return control_state_vector(rig.ee(), R._quat(rig.R()), (flag, flag)).astype(np.float32)

    def render(self) -> np.ndarray:
        if self._serve_cached and self._obs_cache is not None:
            return self._obs_cache[0]
        return self._require_reset().render_frame()

    lazy_policy_frames: bool = False

    def policy_observation(self) -> dict[str, Any]:
        if self._serve_cached and self._obs_cache is not None:
            frame, state = self._obs_cache
            return {"image": frame, "state": state.copy()}
        state = self._control_state()
        if state.shape != (CONTROL_STATE_DIM,):
            raise RuntimeError("paper_cut control state must be 9-dim")
        if self.lazy_policy_frames:
            from vifbench.envs.robot import LazyFrame

            return {"image": LazyFrame(self.render), "state": state.copy()}
        return {"image": self.render(), "state": state.copy()}

    # ------------------------------------------------------- recording

    def set_control_sample_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        self._control_sample_callback = callback

    def set_frame_callback(self, callback: Callable[[float, np.ndarray], None] | None, *,
                           interval: float | None = None) -> None:
        if interval is not None and interval <= 0.0:
            raise ValueError("capture interval must be positive")
        self._capture_callback = callback
        self._capture_interval = interval
        self._next_capture_time = self._sim_time + (interval or 0.0)

    def _maybe_capture(self) -> int | None:
        if self._capture_callback is None:
            return None
        if self._capture_interval is not None and self._sim_time + 1e-12 < self._next_capture_time:
            return None
        self._capture_frame_index += 1
        self._capture_callback(self._sim_time, self.render())
        if self._capture_interval is not None:
            while self._next_capture_time <= self._sim_time + 1e-12:
                self._next_capture_time += self._capture_interval
        return self._capture_frame_index

    # ----------------------------------------------------------- action

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        rig = self._require_reset()
        if not isinstance(action, dict):
            raise ValueError(f"unsupported paper_cut action: {action!r}")
        if "goto" in action or "pick" in action or "place" in action:
            # setpoint convention (bookcase/box, PR #20): a semantic step
            # re-anchors the setpoint, so neither its own frames nor a raw-OSC
            # step after it are pulled toward a setpoint left behind earlier
            # (exactly: see _reanchor_semantic)
            if not self._last_step_semantic:
                self._reanchor_semantic(keep_ok=False)
            self._last_step_semantic = True
            n0 = len(rig._motion_log)
            self._osc_drive = True
            try:
                if "goto" in action:
                    out = self._step_goto(rig, action["goto"])
                elif "pick" in action:
                    out = self._step_pick(rig)
                else:
                    out = self._step_place(rig)
                if len(rig._motion_log) > n0:
                    self.close_semantic_step()
                return out
            finally:
                self._osc_drive = False
        if "osc" in action:
            self._last_step_semantic = False
            return self._step_osc(rig, action["osc"])
        raise ValueError(f"unsupported paper_cut action: {action!r}")

    def _record_event(self, kind: str, pid: str | None, ok: bool, **extra: Any) -> dict[str, Any]:
        event = {"kind": kind, "obj_id": pid, "success": bool(ok), "t": float(self._sim_time)}
        event.update(extra)
        self._trajectory.events.append(event)
        return event

    # ----- semantic dialect (the SpecTabletopEnv rows; oracle-driven)

    def _step_goto(self, rig: _SampledRig, xy: Any) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        point = np.asarray(xy, dtype=float).reshape(-1)
        if point.shape != (2,):
            raise ValueError("goto must contain two numbers")
        self._tool_xy = point.copy()
        self._pending = None
        best = GOTO_TOL_M
        for pid in self._kit:
            dist = float(np.linalg.norm(self._kit_xy[pid] - point))
            if dist < best:
                best, self._pending = dist, ("part", pid)
        if self._pending is None and abs(point[0]) <= PANE_HALF_X and abs(point[1]) <= PANE_HALF_Y:
            self._pending = ("pane", [float(point[0]), float(point[1])])
        self._trajectory.actions.append({"goto": [float(v) for v in point]})
        self._trajectory.times.append(float(self._sim_time))
        info: dict[str, Any] = {"target": self._pending}
        if self._armed is not None and self._pending is not None and self._pending[0] == "pane":
            # destination known: plan the wrist yaw, attach for real, carry
            name = self._armed
            plan = R.plan_piece(rig, name, tuple(self._pending[1]))
            if plan["residual"] > 0.02:
                info["carry"] = f"unreachable ({plan['residual'] * 1000:.1f} mm)"
            else:
                self._metrics["motion_fallbacks"] = self._metrics.get("motion_fallbacks", 0) + int(bool(plan.get("motion_fallback")))
                self._metrics["motion_replans"] = self._metrics.get("motion_replans", 0) + int(bool(plan.get("replanned")))
                R.execute_pick(rig, name, self._metrics, phi=plan["phi"], plan=plan)
                R.execute_carry(rig, name, tuple(self._pending[1]), self._metrics, plan)
                self._held, self._armed = name, None
                self._plan = plan
                self._carried_to = list(self._pending[1])
                info["carry"] = name
        return self.state(), False, info

    def _step_pick(self, rig: _SampledRig) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        self._trajectory.actions.append({"pick": True})
        self._trajectory.times.append(float(self._sim_time))
        pending = self._pending
        if self._held is not None or self._armed is not None or pending is None or pending[0] != "part":
            event = self._record_event("pick", None, False, reason="cup busy or no cutout under goto")
            return self.state(), False, {"picked": event, "event": event}
        pid = pending[1]
        # oracle-smooth (2026-09-24): no motion here.  This step used to
        # move the cup over the cutout with the RESTING yaw, and then the
        # following goto-to-pane (execute_pick, once the destination fixes
        # the grab yaw phi) re-planned the hover with yaw + phi and
        # transited to it again: measured, a 16+ frame in-place wrist spin
        # at the hover per cutout plus two stop-and-go boundaries.  The
        # whole approach now runs once, in execute_pick, exactly as the
        # demo renderer runs it (both dialects: one approach per cutout).
        self._armed = pid
        event = {"kind": "reservation", "obj_id": pid, "success": True,
                 "deferred_attach": True, "t": float(self._sim_time)}
        return self.state(), False, {"picked": event, "event": event}

    def _step_place(self, rig: _SampledRig) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        self._trajectory.actions.append({"place": True})
        self._trajectory.times.append(float(self._sim_time))
        pending = self._pending
        pid = self._held or self._armed
        if pid is None or pending is None or pending[0] != "pane" or self._held is None or self._plan is None:
            event = self._record_event("place", pid, False, reason="empty cup or no pane target")
            return self.state(), False, {"placed": event, "event": event}
        xy = tuple(self._carried_to) if self._carried_to is not None else tuple(pending[1])
        R.execute_press(rig, pid, xy, self._metrics, self._plan)
        # Public release owns the stuck/loose classification. Read current
        # mocap poses through state; never relabel an off-pane drop here.
        self._held, self._plan, self._carried_to = None, None, None
        event = next(event for event in reversed(self._trajectory.events)
                     if event.get("kind") == "place" and event.get("obj_id") == pid)
        return self.state(), False, {"placed": event, "event": event}

    # ------------------------------------------- raw OSC (policy dialect)

    def _apply_osc_action(self, action: Any, *, record_samples: bool) -> bool:
        """One public tick: arm, suction edge, carry and seating, in that order.

        Both semantic oracle frames and raw policy commands use this method.
        The optional legacy echo path only captures an already applied tick.
        """
        del record_samples
        if self._echo_frame:
            return True
        rig = self._require_reset()
        vec = np.asarray(action, dtype=np.float64).reshape(-1)
        if vec.shape != (OSC_ACTION_DIM,) or not np.isfinite(vec).all():
            raise ValueError(f"osc action must be {OSC_ACTION_DIM} finite values")
        dpos = vec[:3].copy()
        norm = float(np.linalg.norm(dpos))
        if norm > OSC_STEP_CLAMP_M:
            dpos *= OSC_STEP_CLAMP_M / norm
        if self._transit:
            # recovery in progress: walk the planned joint path (the policy's
            # displacement is absorbed; its next observation shows the move)
            q_next = self._transit.pop(0)
            rig._commit(R._snapshot(rig), q_next, rate=0.06)
            rig._apply_carry()
            self._osc_sp = None          # re-anchor the setpoint where the walk leaves the arm
            self._apply_tool_command(rig, float(vec[6]))
            return True
        # position: the commanded displacements are integrated into an EE
        # SETPOINT, so the IK's per-frame tracking lag is recovered instead
        # of accumulating (replaying recorded actions re-anchored at the
        # measured EE drifted ~0.4 mm per frame).  PURE integration, the
        # bookcase/box convention (PR #20, owner-approved 2026-09-26): no
        # leash to the measured EE (the 30 mm anti-windup of an earlier revision is
        # gone; the 30 mm step clamp stays).  Re-anchored (None: the next
        # step integrates from the measured EE) on reset, around every
        # semantic step and after a recovery transit.
        ee_now = rig.ee()
        if self._osc_sp is None or not self._osc_setpoint_on:
            # legacy relative mode: every command re-anchored at the measured EE
            self._osc_sp = ee_now.copy()
        sp = self._osc_sp + dpos
        self._osc_sp = sp
        target = sp.copy()
        # action[3:6]: world-frame left-composed rotation of the commanded tool
        # frame (uniform Furniture contract): R_cmd <- exp(cap(a, 0.25)) @ R_cmd.
        rv = vec[3:6].astype(np.float64)
        rn = float(np.linalg.norm(rv))
        if rn > OSC_ROT_CLAMP_RAD:
            rv *= OSC_ROT_CLAMP_RAD / rn
        if rn > 0.0:
            self._cmd_rot = _project_so3(_rot_exp(rv) @ self._cmd_rot)
        rot_kw = {"Rdes": self._cmd_rot}
        zdes = self._cmd_rot[:, 2]
        # carried-motif blend: by how far the commanded axis has turned
        # from "down" toward "square to the pane"
        ang = math.acos(float(np.clip(np.dot(zdes, Z_DOWN), -1.0, 1.0)))
        tb = min(1.0, max(0.0, ang / (math.pi / 2)))
        s = tb * tb * (3 - 2 * tb)
        # no null-space pull: with the small per-step references a policy
        # commands, the pull toward NEUTRAL balances the position gradient
        # into a ~10 mm viscous floor (the demo landing disables it too).
        # Joint rate = the oracle's own transit commit rate (OSC_IK_RATE).
        self._osc_ik(rig, target, rot_kw, s)
        # The rig owns the same measured attachment alignment for semantic
        # execution, rendering, and these public actions.
        rig._apply_carry()
        err = float(np.linalg.norm(rig.ee() - target))
        self._stall = self._stall + 1 if err > STALL_ERR_M else 0
        if self._stall >= STALL_FRAMES:
            self._recover(rig, target, rot_kw)
        self._apply_tool_command(rig, float(vec[6]))
        return True

    def _osc_ik(self, rig: _SampledRig, target: np.ndarray, rot_kw: dict[str, np.ndarray], s: float) -> None:
        """The dialect's IK step: DLS on position + tool frame, no
        null-space pull, joint rate OSC_IK_RATE, then the rig's usual
        acceleration clamp and joint-limit braking."""
        del s
        rig.ik_step(target, ns_gain=0.0, rate=OSC_IK_RATE, **rot_kw)

    def _recover(self, rig: _SampledRig, target: np.ndarray, rot_kw: dict[str, np.ndarray]) -> None:
        """The incremental DLS step has stalled (typically a joint branch from
        which the commanded pose is unreachable).  Like a real controller with
        a planner fallback, rehearse a configuration that reaches the
        commanded pose (several IK seeds) and schedule a min-jerk joint path
        to it over the next frames.  The recovery is counted in the metrics."""
        self._stall = 0
        q_cur = R._snapshot(rig)
        saved = R._save_anchors(rig)
        # rehearse under the rig's DEFAULT null-space posture: the shared
        # primitives temporarily set rig.NEUTRAL to a plan configuration,
        # and a recovery must plan the same whether it runs inside an
        # oracle frame or in a replay of the recorded commands
        neutral0 = rig.NEUTRAL
        rig.NEUTRAL = R._Rig.NEUTRAL
        best = (float("inf"), q_cur)
        for _name, seed_entry in R._seeds(rig, q_cur):
            q_seed = R._seed_value(seed_entry)     # the park seed is a thunk
            axis_only = "zdes" in rot_kw
            res, (q_goal,) = R._rehearse_pose(rig, [(np.asarray(target, float), rot_kw["zdes"] if axis_only else rot_kw["Rdes"])],
                                              q_seed, axis_only=axis_only)
            if res < best[0]:
                best = (res, q_goal)
            if res < 0.006:
                break
        rig.NEUTRAL = neutral0
        R._restore(rig, q_cur)
        R._load_anchors(rig, saved)
        res, q_goal = best
        if res > 0.03:
            return                                  # nothing better is known; keep tracking
        dq = float(np.abs(q_goal - q_cur).max())
        self._transit = rig.joint_path(q_goal, seconds=max(0.5, dq / 0.9))   # EE-step-bounded
        if getattr(rig, "_sandbox", False) and getattr(rig, "_sbx_recovery_q", None) is not None:
            rig._sbx_recovery_q.append((int(rig._sandbox_frames), getattr(rig, "_segment", None), q_cur.copy(),
                                        np.asarray(q_goal, float).copy()))
        self._recoveries += 1
        self._metrics.setdefault("raw_recoveries", 0)
        self._metrics["raw_recoveries"] = self._recoveries

    def _step_osc(self, rig: _SampledRig, raw: Any) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        if vec.shape != (OSC_ACTION_DIM,) or not np.isfinite(vec).all():
            raise ValueError(f"osc action must be {OSC_ACTION_DIM} finite values")
        self._last_osc_cmd = vec[:3].copy()
        self._raw_action = vec.copy()
        try:
            self._serve_cached = False
            self._apply_osc_action(vec, record_samples=True)
            info: dict[str, Any] = {"rotation_ignored": False,
                                   "world_rotation": bool(np.any(np.abs(vec[3:6]) > 1e-9))}
            info.update(self._last_tool_info)
            self._trajectory.actions.append({"osc": [float(v) for v in vec]})
            self._trajectory.times.append(float(self._sim_time))
            rig.snap()
            return self.policy_observation(), False, info
        finally:
            self._raw_action = None

    def _try_attach(self, rig: _SampledRig, info: dict[str, Any]) -> None:
        if self._held is not None:
            return
        ee = rig.ee()
        best = None
        for pid in list(self._kit) + list(self._loose):
            pos, _q = rig.get_mocap(pid)
            top = pos + np.array([0.0, 0.0, R.CUT_T])
            dist = float(np.linalg.norm(ee - top))
            if dist < ATTACH_TOL_M and (best is None or dist < best[0]):
                best = (dist, pid)
        if best is None:
            self._record_event("pick", None, False, reason="suction on air", synthesized=True)
            info["attached"] = None
            return
        _dist, pid = best
        rig.attach(pid)
        self._rel_grab = (rig.carry[1].copy(), rig.carry[2].copy())
        self._held = pid
        if self._armed == pid:
            self._armed = None
        self._kit.pop(pid, None)
        self._loose.pop(pid, None)
        event = self._record_event("pick", pid, True, synthesized=True)
        info["attached"] = pid

    def _apply_tool_command(self, rig: _SampledRig, grip: float) -> None:
        """Apply the edge after arm motion, then advance objects one tick."""
        info: dict[str, Any] = {}
        if grip > SUCTION_ON and not self._suction_on:
            rig.suction(True)
            info["suction"] = "on"
            self._try_attach(rig, info)
        elif grip < SUCTION_OFF and self._suction_on:
            rig.suction(False)
            info["suction"] = "off"
            self._try_release(rig, info)
        self._suction_command = 1.0 if self._suction_on else -1.0
        rig._tool_edge = None
        rig._apply_carry()
        rig._advance_seating()
        self._last_tool_info = info

    def _try_release(self, rig: _SampledRig, info: dict[str, Any]) -> None:
        pid = self._held
        if pid is None:
            return
        release = rig.begin_release()
        if release is None or release["name"] != pid:
            raise RuntimeError("paper_cut public ownership and carried body disagree")
        self._rel_grab = None
        self._held = None
        if release["on_pane"]:
            self._stuck[pid] = _pane_xy_of(release["target"])
            self._stuck_yaw[pid] = _inplane_yaw_deg(release["target_quaternion"])
            self._record_event("place", pid, False, slotted=False, stuck=True,
                               synthesized=True, xy=self._stuck[pid])
        else:
            self._loose[pid] = _pane_xy_of(release["target"])
            self._record_event("place", pid, False, slotted=False, stuck=False,
                               reason="released off the pane", synthesized=True)
        info["released"] = pid

    def finalize_osc_events(self) -> None:
        """Events are emitted at attach/release time from env-measured
        geometry (contract kinematic_suction_attach_release_v1); nothing to
        reconstruct."""


__all__ = ["PaperCutArmEnv"]

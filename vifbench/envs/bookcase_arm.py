"""Robot-execution backend environment for bookcase_shelves v2: the contract render
rig as an OSC end effector with a suction cup (the box_modules/box_arm
pattern; suction instead of a pinch).

The pi0.5 bridge speaks OSC chunks (n, 7) against a 9-dim control state
and a scene camera. This env wraps the SAME rig, geometry and validated
motion primitives as the demo renderer (render.execute_pick /
execute_place are shared verbatim), so a policy is evaluated in the
world the demos were filmed in.

Two action dialects, one rig:

- semantic ``{"goto"} / {"pick"} / {"place"}`` -- the SpecTabletopEnv
  dialect, so the existing BookcaseShelvesOracle drives this env
  unchanged. goto remembers the abstract target (a pile board's kit xy
  or a slot xy); pick runs the validated approach-converge-attach on the
  pile's TOP board (the abstract ids are assigned top-down, matching the
  renderer's pile order, so the oracle's sorted-id plan is exactly the
  pile order); place runs the validated stage-insert-seat-release into
  the remembered slot. Each control frame emits one (state, action)
  sample whose action is the measured per-frame EE displacement plus
  the commanded suction channel, so ``record_training_episodes`` gets pi0.5-ready
  training pairs.
- raw ``{"osc": [7]}`` -- the policy's dialect: action[:3] displaces the
  EE setpoint (per-step clamp 50mm),
  rotation channels are accepted and inert
  (the vertical tool orientation is held; declared, not hidden),
  action[6] drives the suction (>0.5 on, <-0.5 off -- the
  channel7_suction_hysteresis convention).

Attach/release semantics are ENV-AUTHORITATIVE (kinematic benchmark
stage, not a contact simulation): suction ON with the cup within
ATTACH_TOL of the pile top's attach point (or a loose board's) attaches
that board (it rides the cup); suction OFF releases it -- the board seats
into a slot if its centre is within SEAT tolerance of an EMPTY slot's
seat pose, otherwise it drops where it is and occupies nothing. Every
attach/release appends an honest pick/place event at that moment
(contract ``kinematic_suction_attach_release_v1``).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from vifbench.envs.robot_observation import (CONTROL_STATE_DIM,
                                             OSC_ACTION_DIM,
                                             control_state_vector)
from vifbench.envs.tabletop import Trajectory
from vifbench.families.bookcase_shelves import render as R
from vifbench.families.bookcase_shelves.common import all_slot_ids

OSC_STEP_CLAMP_M = 0.050      # per-control-step EE displacement cap: above
                              # this pipeline's peak recorded frame
                              # displacement (v3 clean 42.8mm, DART 48.0mm
                              # over 300+300 episodes). The earlier 30mm was
                              # box_arm's peak and truncated 163/300 clean
                              # recordings; in setpoint mode the truncated
                              # excess is lost for good (constant ~15mm
                              # offset, failed replays; 2026-09-26)
ATTACH_TOL_M = 0.030          # cup-to-attach-point distance that reads as
                              # suction (attach converge tolerance is 20mm;
                              # a policy gets a 10mm grace band)
SEAT_XZ_TOL_M = 0.040         # release-over-slot tolerance in x and z
SEAT_Y_MIN_M = 0.050          # board centre must be at least this far
                              # past the case front plane to count as seated
GOTO_TOL_M = 0.030            # abstract goto xy -> part / slot matching
SUCTION_ON = 0.5              # action[6] thresholds
SUCTION_OFF = -0.5



# Opt-in OSC setpoint integration (env var VIF_FURNITURE_OSC_SETPOINT=1).
# Default (unset/0) keeps the historical relative semantics
# ``ik_step(ee_now + dpos)``: every command is re-anchored at the MEASURED
# end-effector, so the rate/acceleration-clamped IK's per-frame tracking
# lag is never recovered and accumulates (measured on recorded oracle
# episodes: a replay of the recorded actions drifts 170 mm by frame 100
# and fails every pick). In setpoint mode (the default) the commanded displacements are
# integrated into an EE setpoint, ``ik_step(setpoint)``, so replaying the
# recorded displacements tracks the recorded path. The setpoint is tracked
# by the rig's stop-safe tracker (``ik_step(setpoint, feedforward=dpos)``,
# render._Rig.ik_step): the plain dead-beat ik_step under the joint
# acceleration clamp overshoots and rings for tens of frames when a fast
# segment stops (measured on recorded replays: up to 50mm x/y ringing at a
# pick, suction on air). Clamp: OSC_STEP_CLAMP_M in setpoint mode,
# (the legacy relative mode was removed 2026-10-05).
def osc_setpoint_mode() -> bool:
    """Always True: the commanded displacements are integrated into an EE
    setpoint (owner ruling 2026-09-25; the legacy relative mode and its
    VIF_FURNITURE_OSC_SETPOINT switch were removed 2026-10-05)."""
    return True

class _SampledRig(R._Rig):
    """The render rig with snap repurposed as the control-sample clock:
    no implicit rendering (frames render only on demand), one recorded
    (state, action) pair per control frame."""

    def __init__(self, xml: str, env: "BookcaseShelvesArmEnv") -> None:
        self._env: "BookcaseShelvesArmEnv" | None = None
        super().__init__(xml)
        self._env = env
        self._ee_last = self.ee()

    def snap(self) -> None:  # one control frame boundary
        self.before_control_step()
        self._track_step()
        env = self._env
        if env is None:
            return
        env._sim_time += 1.0 / R.FPS
        ee_now = self.ee()
        dpos = ee_now - self._ee_last
        from vifbench.families.furniture_echo_dart import label_override
        clean = label_override(self, self._ee_last)
        if clean is not None:  # DART: oracle's clean counterfactual label
            dpos = clean
        self._ee_last = ee_now
        action = np.zeros(OSC_ACTION_DIM, dtype=np.float32)
        action[:3] = dpos
        action[6] = env._suction_command
        # pre-action recorder contract (pi0.5 data contract v2): when
        # record_training_episodes has installed its instance-level _apply_osc_action
        # wrapper, every control frame is ECHOED through that choke point
        # with the observation functions serving the PREVIOUS frame's
        # cached obs. Without the wrapper this path is skipped (sweeps
        # stay render-free).
        if "_apply_osc_action" in vars(env):
            if env._obs_cache is not None:
                env._serve_cached = True
                env._echo_frame = True
                try:
                    env._apply_osc_action(action, record_samples=True)
                finally:
                    env._echo_frame = False
                    env._serve_cached = False
            env._obs_cache = (self.render_frame(), env._control_state())
            # the recorder's scene-video capture of THIS frame is the same
            # camera on the same state: serve the frame just rendered instead
            # of rendering it a second time (byte-identical, half the
            # software-GL cost of a recording)
            env._serve_cached = True
            try:
                frame_index = env._maybe_capture()
            finally:
                env._serve_cached = False
        else:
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

    def before_control_step(self) -> None:
        env = self._env
        if env is not None and env._control_step_guard is not None:
            env._control_step_guard()

    def suction(self, on: bool) -> None:
        # the recorded gripper channel flips WHEN the cup engages/releases
        if self._env is not None:
            self._env._suction_on = bool(on)
            self._env._suction_command = 1.0 if on else -1.0

    def render_frame(self) -> np.ndarray:
        import mujoco
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="maincam",
                                   scene_option=self.scene_option)
        return self.renderer.render().copy()


class BookcaseShelvesArmEnv:
    """Kinematic suction-arm execution backend for bookcase_shelves (module doc)."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("bookcase_shelves",)
    osc_event_synthesis_contract = "kinematic_suction_attach_release_v1"

    def __init__(self, seed: int = 0) -> None:
        del seed  # deterministic stage
        self.rig: _SampledRig | None = None
        self._G: Any = R                       # geometry module (render / hard_render)
        self._hard = False
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._control_step_guard: Callable[[], None] | None = None
        self._control_sample_callback: (
            Callable[[dict[str, Any]], None] | None
        ) = None
        self._capture_callback: (
            Callable[[float, np.ndarray], None] | None
        ) = None
        self._capture_interval: float | None = None
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._suction_command = -1.0
        self._suction_on = False
        self._held: str | None = None          # render name
        self._held_off: np.ndarray | None = None
        self._held_off0: np.ndarray | None = None
        self._held_src: np.ndarray | None = None
        self._pile: list[str] = []             # render names, bottom..top
        self._seated: dict[str, str] = {}      # slot id -> render name
        self._loose: dict[str, np.ndarray] = {}
        self._abstract: dict[str, str] = {}    # render name -> abstract id
        self._part_xy: dict[str, np.ndarray] = {}
        self._slot_xy: dict[str, np.ndarray] = {}
        self._pending: tuple[str, str] | None = None
        self._tool_xy = np.array([0.0, -0.32])
        self._obs_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._serve_cached = False
        self._echo_frame = False

    # ------------------------------------------------------------ setup

    def reset(self, scene_value: Any) -> dict[str, Any]:
        self._control_step_guard = None
        self._osc_setpoint: np.ndarray | None = None
        self._osc_setpoint_mode = osc_setpoint_mode()
        if hasattr(scene_value, "parts") and not isinstance(scene_value, dict):
            parts = [(str(spec["id"]), np.asarray(pose["xy"], float))
                     for spec, pose in scene_value.parts]
            table = scene_value.table
        else:
            parts = [(str(p["id"]), np.asarray(p["pose"]["xy"], float))
                     for p in scene_value["parts"]]
            table = scene_value["table"] if "table" in scene_value else scene_value
        slots = table["receptacles"]
        # difficulty row: the scene profile picks the case geometry
        self._hard = table.get("bookcase_profile") == "hard"
        if self._hard:
            from vifbench.families.bookcase_shelves import hard_render as _HR

            self._G = _HR
        else:
            self._G = R
        if len(parts) != self._G.N_PILE:
            raise ValueError("bookcase_shelves arm env expects one board per pile slot")
        if self.rig is not None:
            self.rig.close()
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._suction_command = -1.0
        self._suction_on = False
        self._held = None
        self._held_off = None
        self._held_off0 = None
        self._held_src = None
        self._seated = {}
        self._loose = {}
        self._pending = None
        self._tool_xy = np.asarray(table.get("start_marker", [0.0, -0.32]), float)
        self._obs_cache = None
        self._serve_cached = False
        self._echo_frame = False
        # abstract ids sorted == pile order top-down (the oracle's sorted
        # plan is then exactly the physical pile order, as in render_slots)
        ordered = sorted(parts, key=lambda item: item[0])
        self._pile = [f"shelf{k}" for k in range(self._G.N_PILE)]
        self._abstract = {
            f"shelf{self._G.N_PILE - 1 - j}": pid for j, (pid, _xy) in enumerate(ordered)
        }
        self._part_xy = {pid: xy for pid, xy in parts}
        self._slot_xy = {str(s["id"]): np.asarray(s["xy"], float) for s in slots}
        if set(self._slot_xy) != set(self._slot_ids()):
            raise ValueError("bookcase_shelves arm env: scene slots do not match the case")
        scene_seed = getattr(scene_value, "seed", None)
        if scene_seed is None and isinstance(scene_value, dict):
            scene_seed = scene_value.get("seed")
        scene_seed = None if scene_seed is None else int(scene_seed)
        if self._hard:
            self._G.apply_scene_seed(scene_seed,
                hole_decimals=int(table.get('bookcase_hole_decimals', 4)))
        else:
            self._G.apply_scene_seed(scene_seed)
        self.rig = _SampledRig(self._G._build_scene(), self)
        self._G._reset_pile(self.rig)
        self._G._warmup(self.rig)
        self.rig._ee_last = self.rig.ee().copy()
        return self.state()

    def _slot_ids(self) -> list[str]:
        if self._hard:
            from vifbench.families.bookcase_shelves.hard_layout import all_hole_ids

            return all_hole_ids()
        return all_slot_ids()

    def close(self) -> None:
        if self.rig is not None:
            self.rig.close()
            self.rig = None

    def _require_reset(self) -> _SampledRig:
        if self.rig is None:
            raise RuntimeError("BookcaseShelvesArmEnv.reset must run before use")
        return self.rig

    # ------------------------------------------------------ observations

    def state(self) -> dict[str, Any]:
        self._require_reset()
        occupancy = {slot: None for slot in self._slot_ids()}
        for slot, name in self._seated.items():
            occupancy[slot] = self._abstract[name]
        part_pose = dict(self._part_xy)
        for slot, name in self._seated.items():
            part_pose[self._abstract[name]] = self._slot_xy[slot]
        parts = [
            {"id": pid, "pose": {"xy": [float(v) for v in xy], "yaw": 0.0}}
            for pid, xy in sorted(part_pose.items())
        ]
        return {
            "family": "bookcase_shelves",
            "parts": parts,
            "receptacles": [
                {"id": slot, "xy": [float(v) for v in xy]}
                for slot, xy in self._slot_xy.items()
            ],
            "occupancy": occupancy,
            "held_obj": self._abstract[self._held] if self._held else None,
            "loose_boards": sorted(self._abstract[n] for n in self._loose),
            "pile": [self._abstract[n] for n in self._pile],
            "tool_xy": [float(v) for v in self._tool_xy],
        }

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    def _control_state(self) -> np.ndarray:
        rig = self._require_reset()
        flag = 1.0 if self._suction_on else 0.0
        return control_state_vector(
            rig.ee(), (1.0, 0.0, 0.0, 0.0), (flag, flag)
        ).astype(np.float32)

    def render(self) -> np.ndarray:
        if self._serve_cached and self._obs_cache is not None:
            return self._obs_cache[0]
        rig = self._require_reset()
        return rig.render_frame()

    # When True (the runner sets it for act-protocol policies), policy
    # observations carry a LazyFrame that renders only if the policy reads
    # the image -- a chunked pi0.5 policy reads one frame per chunk, so
    # this removes most software renders per episode (RobotTabletopEnv's
    # convention). Off by default so recorders keep eager frames.
    lazy_policy_frames: bool = False

    def policy_observation(self) -> dict[str, Any]:
        if self._serve_cached and self._obs_cache is not None:
            frame, state = self._obs_cache
            return {"image": frame, "state": state.copy()}
        state = self._control_state()
        if state.shape != (CONTROL_STATE_DIM,):
            raise RuntimeError("bookcase_shelves control state must be 9-dim")
        if self.lazy_policy_frames:
            from vifbench.envs.robot import LazyFrame

            return {"image": LazyFrame(self.render), "state": state.copy()}
        return {"image": self.render(), "state": state.copy()}

    # ------------------------------------------------------- recording

    def prepare_oracle_recording(self) -> None:
        self._obs_cache = (self.render(), self._control_state().copy())

    def set_control_sample_callback(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        self._control_sample_callback = callback

    def set_control_step_guard(self, guard: Callable[[], None] | None) -> None:
        """Opt-in evaluation deadline, checked before each native frame write."""
        self._control_step_guard = guard

    def set_frame_callback(
        self,
        callback: Callable[[float, np.ndarray], None] | None,
        *,
        interval: float | None = None,
    ) -> None:
        if interval is not None and interval <= 0.0:
            raise ValueError("capture interval must be positive")
        self._capture_callback = callback
        self._capture_interval = interval
        self._next_capture_time = self._sim_time + (interval or 0.0)

    def _maybe_capture(self) -> int | None:
        if self._capture_callback is None:
            return None
        if (
            self._capture_interval is not None
            and self._sim_time + 1e-12 < self._next_capture_time
        ):
            return None
        self._capture_frame_index += 1
        self._capture_callback(self._sim_time, self.render())
        if self._capture_interval is not None:
            while self._next_capture_time <= self._sim_time + 1e-12:
                self._next_capture_time += self._capture_interval
        return self._capture_frame_index

    # ----------------------------------------------------------- action

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        rig = self._require_reset()
        if not isinstance(action, dict):
            raise ValueError(f"unsupported bookcase_shelves action: {action!r}")
        if "osc" not in action:
            # a semantic step moves the arm outside the setpoint integrator:
            # re-anchor so the next raw-OSC step starts from the measured EE
            # (setpoint convention, docs/BASELINES.md) instead of pulling the
            # arm back to where the last OSC step left its setpoint
            self._osc_setpoint = None
        if "goto" in action:
            return self._step_goto(action["goto"])
        if "pick" in action:
            return self._step_pick(rig)
        if "place" in action:
            return self._step_place(rig)
        if "osc" in action:
            return self._step_osc(rig, action["osc"])
        raise ValueError(f"unsupported bookcase_shelves action: {action!r}")

    # ----- semantic dialect (the SpecTabletopEnv rows; oracle-driven)

    def _step_goto(
        self, xy: Any
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        point = np.asarray(xy, dtype=float).reshape(-1)
        if point.shape != (2,):
            raise ValueError("goto must contain two numbers")
        self._tool_xy = point.copy()
        self._pending = None
        best = GOTO_TOL_M
        for pid, pxy in self._part_xy.items():
            dist = float(np.linalg.norm(pxy - point))
            if dist < best:
                best, self._pending = dist, ("part", pid)
        for slot, sxy in self._slot_xy.items():
            dist = float(np.linalg.norm(sxy - point))
            if dist < best:
                best, self._pending = dist, ("slot", slot)
        self._trajectory.actions.append({"goto": [float(v) for v in point]})
        self._trajectory.times.append(float(self._sim_time))
        return self.state(), False, {"target": self._pending}

    def _record_event(self, kind: str, name: str | None, slot: str | None,
                      ok: bool, **extra: Any) -> dict[str, Any]:
        event = {
            "kind": kind,
            "obj_id": self._abstract[name] if name else None,
            "slot": slot,
            "success": bool(ok),
            "t": float(self._sim_time),
        }
        event.update(extra)
        self._trajectory.events.append(event)
        return event

    def _step_pick(
        self, rig: _SampledRig
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        self._trajectory.actions.append({"pick": True})
        self._trajectory.times.append(float(self._sim_time))
        pending = self._pending
        if self._held is not None or pending is None or pending[0] != "part":
            event = self._record_event("pick", None, None, False,
                                       reason="held or no board under goto")
            return self.state(), False, {"picked": None, "event": event}
        top = self._pile[-1] if self._pile else None
        if top is None or self._abstract[top] != pending[1]:
            event = self._record_event("pick", None, None, False,
                                       reason="board is not the pile top")
            return self.state(), False, {"picked": None, "event": event}
        src_world, off, off0 = self._G.execute_pick(rig, top)
        self._suction_on = True
        self._suction_command = 1.0
        self._held = top
        self._held_off = off
        self._held_off0 = off0
        self._held_src = src_world
        self._pile.pop()
        event = self._record_event("pick", top, None, True)
        return self.state(), False, {"picked": event["obj_id"], "event": event}

    def _step_place(
        self, rig: _SampledRig
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        self._trajectory.actions.append({"place": True})
        self._trajectory.times.append(float(self._sim_time))
        pending = self._pending
        name = self._held
        if name is None or pending is None or pending[0] != "slot":
            event = self._record_event("place", name, None, False,
                                       reason="empty cup or no slot under goto")
            return self.state(), False, {"placed": None, "event": event}
        slot = pending[1]
        if slot in self._seated:
            event = self._record_event("place", name, slot, False,
                                       reason="slot already occupied")
            return self.state(), False, {"placed": None, "event": event}
        self._G.execute_place(rig, name, slot, self._held_src, self._held_off,
                        self._held_off0)
        self._suction_on = False
        self._suction_command = -1.0
        self._seated[slot] = name
        self._held = None
        self._held_off = None
        event = self._record_event("place", name, slot, True)
        return self.state(), False, {"placed": event["obj_id"], "event": event}

    # ------------------------------------------- raw OSC (policy dialect)

    def _apply_osc_action(
        self, action: Any, *, record_samples: bool
    ) -> bool:
        """THE control-step choke point (pi0.5 data contract v2). In echo
        mode (oracle-driven frames, motion already executed by the shared
        primitives) this is a no-op the recorder wraps for its pre-action
        capture; in policy mode it applies one raw OSC displacement."""
        del record_samples
        if self._echo_frame:
            return True
        rig = self._require_reset()
        vec = np.asarray(action, dtype=np.float64).reshape(-1)
        if vec.shape != (OSC_ACTION_DIM,) or not np.isfinite(vec).all():
            raise ValueError(
                f"osc action must be {OSC_ACTION_DIM} finite values"
            )
        dpos = vec[:3].copy()
        cap = OSC_STEP_CLAMP_M
        norm = float(np.linalg.norm(dpos))
        if norm > cap:
            dpos *= cap / norm
        if getattr(self, "_osc_setpoint", None) is None:
            self._osc_setpoint = rig.ee().copy()
        self._osc_setpoint = self._osc_setpoint + dpos
        rig.ik_step(self._osc_setpoint, zdes=R.ZDN, feedforward=dpos)
        if self._held is not None:
            rig.set_mocap(self._held, pos=rig._carried_pos(self._held_off))
        return True

    def _step_osc(
        self, rig: _SampledRig, raw: Any
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        if vec.shape != (OSC_ACTION_DIM,) or not np.isfinite(vec).all():
            raise ValueError(
                f"osc action must be {OSC_ACTION_DIM} finite values"
            )
        type(self)._apply_osc_action(self, vec, record_samples=True)
        info: dict[str, Any] = {
            "rotation_ignored": bool(np.any(np.abs(vec[3:6]) > 1e-9)),
        }
        grip = float(vec[6])
        if grip > SUCTION_ON and not self._suction_on:
            self._suction_on = True
            self._suction_command = 1.0
            info["suction"] = "on"
            self._try_attach(rig, info)
        elif grip < SUCTION_OFF and self._suction_on:
            self._suction_on = False
            self._suction_command = -1.0
            info["suction"] = "off"
            self._try_release(rig, info)
        else:
            self._suction_command = 1.0 if self._suction_on else -1.0
        self._trajectory.actions.append({"osc": [float(v) for v in vec]})
        self._trajectory.times.append(float(self._sim_time))
        rig.snap()
        return self.policy_observation(), False, info

    def _try_attach(self, rig: _SampledRig, info: dict[str, Any]) -> None:
        if self._held is not None:
            return
        ee = rig.ee()
        best = None
        candidates = []
        if self._pile:
            candidates.append((self._pile[-1], "pile"))
        candidates.extend((name, "loose") for name in self._loose)
        for name, where in candidates:
            att = self._G._attach_of(rig.get_mocap(name))
            dist = float(np.linalg.norm(ee - att))
            if dist < ATTACH_TOL_M and (best is None or dist < best[0]):
                best = (dist, name, where)
        if best is None:
            self._record_event("pick", None, None, False,
                               reason="suction on air", synthesized=True)
            info["attached"] = None
            return
        _dist, name, where = best
        src_world = rig.get_mocap(name)
        self._held = name
        self._held_off = src_world - self._G._attach_of(src_world)
        self._held_src = src_world
        self._held_off0 = src_world - rig.ee()
        if where == "pile":
            self._pile.pop()
        else:
            del self._loose[name]
        event = self._record_event("pick", name, None, True, synthesized=True)
        info["attached"] = event["obj_id"]

    def _try_release(self, rig: _SampledRig, info: dict[str, Any]) -> None:
        name = self._held
        if name is None:
            return
        pos = rig.get_mocap(name)
        self._held = None
        self._held_off = None
        best = None
        if self._hard:
            best = self._nearest_free_hole(pos)
        for slot in ([] if self._hard else self._slot_ids()):
            if slot in self._seated:
                continue
            seat = self._G._slot_world(slot)
            dx = abs(float(pos[0] - seat[0]))
            dz = abs(float(pos[2] - seat[2]))
            if (
                dx < SEAT_XZ_TOL_M and dz < SEAT_XZ_TOL_M
                and float(pos[1]) >= self._G.FRONT_Y + SEAT_Y_MIN_M
            ):
                score = dx + dz
                if best is None or score < best[0]:
                    best = (score, slot, seat)
        if best is not None:
            _score, slot, seat = best
            self._seat_released(rig, name, seat, info)
            self._seated[slot] = name
            event = self._record_event("place", name, slot, True,
                                       synthesized=True)
            info["released"] = event["obj_id"]
            return
        drop = pos.copy()
        inside = (
            abs(float(pos[0]) - self._G.CX) < self._G.WID / 2
            and self._G.FRONT_Y < float(pos[1]) < self._G.BACK_Y
        )
        floor = (self._G.CASE_LIFT + self._G.PANEL_T) if inside else self._G.RUG_TOP
        drop[2] = floor + self._G.SHELF_HALF[2]
        self._seat_released(rig, name, drop, info, seconds=0.2)
        self._loose[name] = drop
        event = self._record_event("place", name, None, False,
                                   reason="released off-slot",
                                   synthesized=True)
        info["released"] = event["obj_id"]

    def _seat_released(self, rig: _SampledRig, name: str, dest: Any,
                       info: dict[str, Any], **kwargs: Any) -> None:
        try:
            rig.seat(name, dest, **kwargs)
        except Exception as exc:
            if not getattr(exc, "vif_step_budget_exceeded", False):
                raise
            self._loose[name] = rig.get_mocap(name)
            event = self._record_event("place", name, None, False,
                                       reason="deadline during seating", synthesized=True)
            info["released"] = event["obj_id"]
            raise

    def _nearest_free_hole(self, pos: np.ndarray):
        """bookcase_hard seat rule: a board released inside a column
        (centre within SEAT_XZ_TOL_M of the column axis in x, at least
        SEAT_Y_MIN_M past the case front) snaps to the NEAREST pin hole of
        that column -- a physical seat snap, so a board is seated on SOME
        hole even when it is off target; scoring decides what that hole is
        worth. A hole is unavailable when a seated board would intersect
        the new one (|dz| < board thickness + 2 mm); then the next nearest
        hole within SEAT_XZ_TOL_M in z is taken, else nothing seats."""
        G = self._G
        if float(pos[1]) < G.FRONT_Y + SEAT_Y_MIN_M:
            return None
        from vifbench.families.bookcase_shelves.hard_layout import hole_id

        cols = [c for c in G.COLUMNS if abs(float(pos[0]) - G.COL_X[c]) < SEAT_XZ_TOL_M]
        if not cols:
            return None
        column = min(cols, key=lambda c: abs(float(pos[0]) - G.COL_X[c]))
        seated_z = [float(G._slot_world(s)[2]) for s in self._seated
                    if s.startswith(f"pin_{column}")]
        clear = 2.0 * G.SHELF_HALF[2] + 0.002
        cands = []
        for k, z in enumerate(G.HOLE_Z[column]):
            dz = abs(float(pos[2]) - float(z))
            if dz >= SEAT_XZ_TOL_M:
                continue
            if any(abs(float(z) - zs) < clear for zs in seated_z):
                continue
            cands.append((dz, hole_id(column, k)))
        if not cands:
            return None
        dz, slot = min(cands)
        return dz, slot, G._slot_world(slot)

    def action_contract(self) -> dict[str, Any]:
        from vifbench.action_contract import furniture_contract
        return furniture_contract(rotation=False, auxiliary="suction")

    def finalize_osc_events(self) -> None:
        """Events are emitted at attach/release time from env-measured
        geometry (contract kinematic_suction_attach_release_v1); nothing to
        reconstruct."""

    def finish_oracle(self) -> None:
        if self._held is not None:
            raise RuntimeError("cannot finish the bookcase oracle with a held board")
        self._G.finish_oracle(self._require_reset())
        self._osc_setpoint = None


__all__ = ["BookcaseShelvesArmEnv"]

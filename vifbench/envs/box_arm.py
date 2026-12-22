"""Robot-execution backend environment for box_modules: the v3 kinematic arm rig as
an OSC end effector (the desk_lamp/lamp_ball pattern).

The pi0.5 bridge speaks OSC chunks (n, 7) against a 9-dim control state
and a scene camera. This env wraps the SAME rig, geometry, and validated
motion primitives as the demo renderer (render.execute_move is shared
verbatim), so a policy is evaluated in the world the demos were filmed
in.

Two action dialects, one rig:

- semantic ``{"goto"} / {"pick"} / {"place"}`` -- the SpecTabletopEnv
  dialect, so the existing BoxModulesOracle drives this env unchanged.
  goto remembers the target cell (abstract slot xy map back to
  (col, layer) exactly); pick runs the validated approach-converge-pinch
  on the remembered column's TOP box; place runs the validated
  carry-descend-seat into the remembered cell. Each control frame emits
  one (state, action) sample whose action is the measured per-frame EE
  displacement plus the commanded gripper channel, so ``record_training_episodes``
  gets pi0.5-ready training pairs.
- raw ``{"osc": [7]}`` -- the policy's dialect: action[:3] displaces the
  EE setpoint (per-step clamp 50mm),
  rotation channels are accepted and inert (the pinch orientation is
  held; declared, not hidden), action[6] drives the gripper (>0.5
  close, <-0.5 open).

Difficulty rows: the env is GRID-AWARE the way render.py is. reset
derives the episode's Grid from the scene's own initial height profile
(``grid_of_heights``: length = columns, sum = boxes), so the hard row
(5 columns / 10 boxes) and the easy row (3 / 6) run the same code with
no extra argument for a caller to forget. Everything that used to read
the module constants COLS / BOX_COUNT -- the scene build, the cell
world poses, the abstract slot table, the slot-xy inversion, the height
vector and the seat test -- reads ``self._grid`` instead. The module
constants remain as the hard row's defaults, so its behaviour is
unchanged.

Per-episode JITTER (2026-09-21): the env also honours the episode's
rigid-kit transform. Until now the jitter reached the abstract scoring
plane and the demo video and stopped at the surface the robot actually
acts in -- the demo showed a jittered kit while the policy manipulated
a straight one, and 150 re-recorded "jittered" video instructions were in
fact filmed against nominal geometry. reset now reads
``common.render_transform(table)`` -- the SAME call
``generator.materialize_instruction`` makes to film the demo -- into a
``render.Geom``, and threads it through the scene build, every cell
world pose, the shared pick/place primitives, the rim grasp, the seat
test, and the abstract slot table ``state`` reports. An episode
without a jitter block yields the identity transform and therefore the
pre-jitter behaviour, bit for bit.

What does NOT scale, here as in render.py: everything that belongs to
the ROBOT. ATTACH_TOL_M, SEAT_XY_TOL_M, OSC_STEP_CLAMP_M and the finger
widths are fixed numbers, and they are part of what bounds the usable
jitter range.

Grasp semantics are ENV-AUTHORITATIVE (the owner's ruling: this is a
kinematic benchmark stage, not a contact simulation): a CLOSE with the
EE within ATTACH_TOL of some resting box's rim grasp point attaches
that box (it rides the gripper); an OPEN releases it -- the box seats
into the cell it hovers over if its centre is within SEAT_XY_TOL of the
column axis and lands on that column's current top, otherwise it is
left where it was dropped and occupies nothing. Every attach/release
appends an honest pick/place event, so raw-OSC episodes need no
after-the-fact event reconstruction (contract
``kinematic_pinch_attach_release_v1``: events are recorded AT the
attach/release moment from env-measured geometry).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from vifbench.envs.robot_observation import (CONTROL_STATE_DIM,
                                             OSC_ACTION_DIM,
                                             control_state_vector)
from vifbench.envs.tabletop import Trajectory
from vifbench.families.box_modules import render as R
from vifbench.families.box_modules.common import (CELL_PITCH, COLS, HARD_GRID,
                                               MAX_LAYERS, Grid, cell_id,
                                               cell_slots, grid_of_heights,
                                               initial_cell_assignment,
                                               render_transform)

IDENTITY_TRANSFORM = (1.0, 0.0, 0.0)   # (scale, tx, ty): the unjittered kit

OSC_STEP_CLAMP_M = 0.050      # per-control-step EE displacement cap in
                              # setpoint mode: above this pipeline's peak
                              # recorded frame displacement (hard clean
                              # 34.4mm, hard DART 38.7mm, easy clean 35.8mm,
                              # easy DART 37.3mm over 150 episodes each).
                              # The earlier 30mm truncated 22/150 hard and
                              # 21/150 easy clean recordings; in setpoint
                              # mode the excess is lost for good (
                              # 2026-09-27; same rule as bookcase_arm, #25)
ATTACH_TOL_M = 0.030          # close-to-rim distance that reads as a pinch
                              # (grasp converge tolerance is 20mm; a policy
                              # gets a 10mm grace band)
SEAT_XY_TOL_M = 0.045         # release-over-column tolerance (half the
                              # 35mm place tolerance's diagonal, rounded to
                              # the concept's half-gap margin)
GRIP_CLOSE = 0.5              # action[6] thresholds (RobotGripperEnv's
GRIP_OPEN = -0.5              # hysteresis convention)
_CLOSED_W = 0.013
_OPEN_W = 0.08


def _slot_xy_to_cell(xy, cols: int = COLS,
                     max_layers: int = MAX_LAYERS,
                     transform: tuple[float, float, float] =
                     IDENTITY_TRANSFORM) -> tuple[int, int]:
    """Invert common.cell_slots: abstract slot xy -> (col, layer).

    ``cols``/``max_layers`` are the EPISODE's own grid extents (the
    render module's ``_cell_world`` takes ``cols`` the same way): the
    abstract lattice is centred on the row, so the column index depends
    on how many columns the episode has.

    ``transform`` is the episode's own rigid-kit jitter as
    ``common.render_transform`` reports it -- the SAME (scale, dx, dy)
    that cell_slots drew the lattice with, because the scale is
    dimensionless and the translation is the same displacement in
    metres on both planes. Inverting it EXACTLY (rather than trusting
    the rounding to absorb it) is what keeps this correct when the
    jitter amplitudes rise: unjittered, the worst-case index error was
    (s-1)*k + dx/CELL_PITCH <= 0.42 against a 0.5 rounding threshold,
    i.e. margin, not design. Defaults reproduce the unjittered hard
    five-column row exactly."""
    scale, dx, dy = (float(transform[0]), float(transform[1]),
                     float(transform[2]))
    pitch = scale * CELL_PITCH
    col = int(round((float(xy[0]) - dx) / pitch + (cols - 1) / 2.0))
    layer = int(round((float(xy[1]) - dy) / pitch))
    if not (0 <= col < cols and 0 <= layer < max_layers):
        raise ValueError(f"abstract xy {xy!r} is not a box_modules slot")
    return col, layer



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
# acceleration clamp overshoots and rings when a fast segment stops. Clamp:
# OSC_STEP_CLAMP_M (the legacy relative mode was removed 2026-10-05;
# relative mode (historical 30mm).
def osc_setpoint_mode() -> bool:
    """Always True: the commanded displacements are integrated into an EE
    setpoint (owner ruling 2026-09-25; the legacy relative mode and its
    VIF_FURNITURE_OSC_SETPOINT switch were removed 2026-10-05)."""
    return True

class _SampledRig(R._Rig):
    """The render rig with snap repurposed as the control-sample clock:
    no implicit rendering (frames render only on demand), one recorded
    (state, action) pair per control frame."""

    def __init__(self, xml: str, env: "BoxModulesArmEnv") -> None:
        self._env: "BoxModulesArmEnv" | None = None  # during super.__init__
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
        action[6] = env._grip_command
        # pre-action recorder contract: when record_training_episodes has installed
        # its instance-level _apply_osc_action wrapper, every control
        # frame is ECHOED through that choke point with the observation
        # functions serving the PREVIOUS frame's cached obs -- exact
        # "pre-action observation predicts next action" alignment with
        # the validated motion untouched. Without the wrapper this path
        # is skipped entirely (sweeps stay render-free).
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

    def render_frame(self) -> np.ndarray:
        # forward before rendering: mocap writes are not visible to the
        # renderer until mj_forward (same fix as the render rig's snap)
        import mujoco
        mujoco.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera="maincam")
        return self.renderer.render().copy()

    def fingers(self, width: float, seconds: float = 0.3) -> None:
        # the grip training label flips WHEN the fingers actually move
        # (first cut set it at intent time: the whole approach was
        # mislabeled close and the retract mislabeled closed -- measured
        # on the first recorded episode's action channel)
        if self._env is not None:
            self._env._grip_command = 1.0 if width < 0.05 else -1.0
        super().fingers(width, seconds)


class BoxModulesArmEnv:
    """Kinematic arm execution backend for box_modules (see module docstring)."""

    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("box_modules",)
    osc_event_synthesis_contract = "kinematic_pinch_attach_release_v1"

    def __init__(self, seed: int = 0) -> None:
        del seed  # deterministic stage
        self.rig: _SampledRig | None = None
        # the episode's own grid (columns / boxes / layers). reset
        # derives it from the scene's initial profile, exactly as
        # render.render_shape does (grid_of_heights); the hard row's
        # grid is the module default, so nothing about it moves.
        self._grid: Grid = HARD_GRID
        # the episode's own rigid-kit jitter. reset reads it off the
        # scene with common.render_transform, exactly as
        # generator.materialize_instruction does when it films the demo, so
        # the abstract slot table, the demo video's kit and the kit the
        # policy acts in are ONE geometry.
        self._transform: tuple[float, float, float] = IDENTITY_TRANSFORM
        self._geom: R.Geom = R.BASE_GEOM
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
        self._grip_command = -1.0
        self._grip_closed = False
        self._held: str | None = None
        self._held_off: np.ndarray | None = None
        self._at_cell: dict[tuple[int, int], str] = {}
        self._loose: dict[str, np.ndarray] = {}
        self._pending_cell: tuple[int, int] | None = None
        self._obs_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._serve_cached = False
        self._echo_frame = False
        self._R_pinch = R._rotate_z90(R._make_R((0, 0.22, -1), (0, 1, 0)))

    # ------------------------------------------------------------ setup

    def reset(self, scene_value: Any) -> dict[str, Any]:
        self._control_step_guard = None
        self._osc_setpoint: np.ndarray | None = None
        self._osc_setpoint_mode = osc_setpoint_mode()
        table = (
            scene_value.table
            if hasattr(scene_value, "table")
            else scene_value["table"]
        )
        initial = tuple(int(v) for v in table["initial_heights"])
        # the profile itself declares the grid: length = columns,
        # sum = boxes (render.render_shape's idiom, verbatim). Nothing
        # is passed in, so no caller has to remember a new argument.
        grid = grid_of_heights(initial)
        self._grid = grid
        # the episode's own rigid-kit transform, read back off the scene
        # spec -- the same call generator.materialize_instruction makes to
        # film the demo (common.render_transform). An episode with no
        # jitter block yields the identity, i.e. the pre-jitter kit.
        transform = tuple(float(v) for v in render_transform(table))
        self._transform = transform  # type: ignore[assignment]
        geom = R.geom_for(transform)
        self._geom = geom
        if self.rig is not None:
            self.rig.close()
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._grip_command = -1.0
        self._grip_closed = False
        self._held = None
        self._held_off = None
        self._loose = {}
        self._pending_cell = None
        self._obs_cache = None
        self._serve_cached = False
        self._echo_frame = False
        self.rig = _SampledRig(R._build_scene(grid.box_count, geom), self)
        layout = R._initial_layout(initial)
        self._at_cell = {cell: name for name, cell in layout.items()}
        for name, (col, layer) in layout.items():
            self.rig.set_mocap(
                name, pos=R._cell_world(col, layer, grid.cols, geom),
                quat=(1, 0, 0, 0))
        # The lattice this env plans and seats against must be the one the
        # generator actually REALISED for this episode -- checked
        # metrically, not by index. (PaperCutArmEnv.reset does the same
        # thing with kit_cells: every part must start on an episode cell
        # to within 1e-6, or the episode is refused.) An index check
        # alone passes as long as the error stays under half a pitch,
        # which is exactly the margin this change is meant to stop
        # relying on.
        episode_slots = cell_slots(grid, transform[0],
                                   (transform[1], transform[2]))
        scene_xy = {str(s["id"]): np.asarray(s["xy"], dtype=float)
                    for s in table["receptacles"]}
        if set(scene_xy) != {str(s["id"]) for s in episode_slots}:
            raise RuntimeError(
                "box_modules arm env: the scene's slot ids are not this "
                "episode's lattice")
        for slot in episode_slots:
            err = float(np.max(np.abs(
                np.asarray(slot["xy"], dtype=float)
                - scene_xy[str(slot["id"])])))
            if err > 1e-6:
                raise RuntimeError(
                    "box_modules arm env: slot "
                    f"{slot['id']} is {err * 1000:.4f} mm off the episode's "
                    f"own lattice (transform {transform})")
        # abstract-id consistency: box_{k} in the Scene is render box{k}
        assignment = initial_cell_assignment(initial, grid.box_count)
        for box_id, cell in assignment.items():
            render_name = "box" + box_id.split("_")[1]
            col, layer = _slot_xy_to_cell(
                _slot_lookup(scene_value, cell), grid.cols, grid.max_layers,
                transform
            )
            if self._at_cell.get((col, layer)) != render_name:
                raise RuntimeError(
                    "box_modules arm env: scene occupancy does not match "
                    "the render layout"
                )
        return self.state()

    def finish_oracle(self) -> None:
        R.finish_oracle(self._require_reset(), self._R_pinch, self._geom)

    def close(self) -> None:
        if self.rig is not None:
            self.rig.close()
            self.rig = None

    def _require_reset(self) -> _SampledRig:
        if self.rig is None:
            raise RuntimeError("BoxModulesArmEnv.reset must run before use")
        return self.rig

    # ------------------------------------------------------ observations

    def _heights(self) -> list[int]:
        heights = [0] * self._grid.cols
        for (col, layer) in self._at_cell:
            heights[col] = max(heights[col], layer + 1)
        return heights

    def state(self) -> dict[str, Any]:
        self._require_reset()
        occupancy = {
            cell_id(col, layer): None
            for col in range(self._grid.cols)
            for layer in range(self._grid.max_layers)
        }
        for (col, layer), name in self._at_cell.items():
            occupancy[cell_id(col, layer)] = "box_" + name[len("box"):]
        return {
            "family": "box_modules",
            "occupancy": occupancy,
            "held_obj": (
                "box_" + self._held[len("box"):] if self._held else None
            ),
            "loose_boxes": sorted(self._loose),
            "heights": self._heights(),
            # the oracle's script planner reads the abstract slot table and
            # a tool position from state (SpecTabletopEnv parity)
            # the episode's OWN lattice, jitter included: this is what
            # the oracle's script planner plans against, so it has to be
            # the same lattice the scene spec drew and the kit now sits
            # on (verified per episode by the reset cross-check above)
            "receptacles": cell_slots(
                self._grid, self._transform[0],
                (self._transform[1], self._transform[2]),
            ),
            "tool_xy": [0.0, -0.44],
        }

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    def _control_state(self) -> np.ndarray:
        rig = self._require_reset()
        width = _CLOSED_W if self._grip_closed else _OPEN_W
        half = width / 2.0
        return control_state_vector(
            rig.ee(), (1.0, 0.0, 0.0, 0.0), (half, -half)
        ).astype(np.float32)

    def render(self) -> np.ndarray:
        if self._serve_cached and self._obs_cache is not None:
            return self._obs_cache[0]
        rig = self._require_reset()
        return rig.render_frame()

    lazy_policy_frames: bool = False

    def policy_observation(self) -> dict[str, Any]:
        if self._serve_cached and self._obs_cache is not None:
            frame, state = self._obs_cache
            return {"image": frame, "state": state.copy()}
        state = self._control_state()
        if state.shape != (CONTROL_STATE_DIM,):
            raise RuntimeError("box_modules control state must be 9-dim")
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
            raise ValueError(f"unsupported box_modules action: {action!r}")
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
        raise ValueError(f"unsupported box_modules action: {action!r}")

    # ----- semantic dialect (the SpecTabletopEnv rows; oracle-driven)

    def _step_goto(
        self, xy: Any
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        point = np.asarray(xy, dtype=float).reshape(-1)
        if point.shape != (2,):
            raise ValueError("goto must contain two numbers")
        try:
            self._pending_cell = _slot_xy_to_cell(
                point, self._grid.cols, self._grid.max_layers,
                self._transform
            )
        except ValueError:
            self._pending_cell = None  # start marker / off-grid park
        self._trajectory.actions.append({"goto": [float(v) for v in point]})
        self._trajectory.times.append(float(self._sim_time))
        return self.state(), False, {"cell": self._pending_cell}

    def _record_event(self, kind: str, name: str | None, cell, ok: bool,
                      **extra: Any) -> dict[str, Any]:
        event = {
            "kind": kind,
            "obj_id": ("box_" + name[len("box"):]) if name else None,
            "cell": None if cell is None else cell_id(*cell),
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
        cell = self._pending_cell
        if self._held is not None or cell is None:
            event = self._record_event("pick", None, cell, False,
                                       reason="held or no goto cell")
            return self.state(), False, {"picked": None, "event": event}
        col, layer = cell
        top = max((l for (c, l) in self._at_cell if c == col), default=None)
        name = self._at_cell.get((col, layer))
        if name is None or layer != top:
            event = self._record_event("pick", None, cell, False,
                                       reason="cell empty or not column top")
            return self.state(), False, {"picked": None, "event": event}
        src_world, off, off0 = R.execute_pick(rig, name, self._R_pinch,
                                              self._geom)
        self._grip_closed = True
        self._held = name
        self._held_off = off
        self._held_off0 = off0
        self._held_src = src_world
        del self._at_cell[(col, layer)]
        event = self._record_event("pick", name, cell, True)
        return self.state(), False, {"picked": event["obj_id"],
                                     "event": event}

    def _step_place(
        self, rig: _SampledRig
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        self._trajectory.actions.append({"place": True})
        self._trajectory.times.append(float(self._sim_time))
        cell = self._pending_cell
        name = self._held
        if name is None or cell is None:
            event = self._record_event("place", None, cell, False,
                                       reason="empty hand or no goto cell")
            return self.state(), False, {"placed": None, "event": event}
        col, layer = cell
        support = max((l for (c, l) in self._at_cell if c == col), default=-1)
        if layer != support + 1 or layer >= self._grid.max_layers:
            event = self._record_event("place", name, cell, False,
                                       reason="cell is not the column's "
                                              "next free layer")
            return self.state(), False, {"placed": None, "event": event}
        dest = R._cell_world(col, layer, self._grid.cols, self._geom)
        R.execute_place(rig, name, dest, self._R_pinch,
                        self._held_src, self._held_off, self._held_off0,
                        self._geom)
        self._grip_closed = False
        self._at_cell[(col, layer)] = name
        self._held = None
        self._held_off = None
        event = self._record_event("place", name, cell, True)
        return self.state(), False, {"placed": event["obj_id"],
                                     "event": event}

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
        rig.ik_step(self._osc_setpoint, Rdes=self._R_pinch,
                    feedforward=dpos)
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
        if grip > GRIP_CLOSE and not self._grip_closed:
            self._grip_closed = True
            self._grip_command = 1.0
            rig.fingers(_CLOSED_W, seconds=0.15)
            info["grip"] = "close"
            self._try_attach(rig, info)
        elif grip < GRIP_OPEN and self._grip_closed:
            self._grip_closed = False
            self._grip_command = -1.0
            rig.fingers(_OPEN_W, seconds=0.15)
            info["grip"] = "open"
            self._try_release(rig, info)
        else:
            self._grip_command = 1.0 if self._grip_closed else -1.0
        self._trajectory.actions.append({"osc": [float(v) for v in vec]})
        self._trajectory.times.append(float(self._sim_time))
        rig.snap()
        return self.policy_observation(), False, info

    def _try_attach(self, rig: _SampledRig, info: dict[str, Any]) -> None:
        if self._held is not None:
            return
        ee = rig.ee()
        rim = self._geom.rim   # the grasped wall scales with the kit
        best = None
        for (col, layer), name in self._at_cell.items():
            top = max(l for (c, l) in self._at_cell if c == col)
            if layer != top:
                continue
            grasp = rig.get_mocap(name) + rim
            dist = float(np.linalg.norm(ee - grasp))
            if dist < ATTACH_TOL_M and (best is None or dist < best[0]):
                best = (dist, name, (col, layer))
        for name, pos in self._loose.items():
            grasp = pos + rim
            dist = float(np.linalg.norm(ee - grasp))
            if dist < ATTACH_TOL_M and (best is None or dist < best[0]):
                best = (dist, name, None)
        if best is None:
            self._record_event("pick", None, None, False,
                               reason="closed on air", synthesized=True)
            info["attached"] = None
            return
        _dist, name, cell = best
        src_world = rig.get_mocap(name)
        self._held = name
        self._held_off = src_world - (src_world + rim)
        self._held_src = src_world
        self._held_off0 = src_world - rig.ee()
        if cell is not None:
            del self._at_cell[cell]
        else:
            del self._loose[name]
        event = self._record_event("pick", name, cell, True,
                                   synthesized=True)
        info["attached"] = event["obj_id"]

    def _try_release(self, rig: _SampledRig, info: dict[str, Any]) -> None:
        name = self._held
        if name is None:
            return
        pos = rig.get_mocap(name)
        self._held = None
        self._held_off = None
        cols = self._grid.cols
        geom = self._geom
        # the seat test lives on the episode's kit: the column axes have
        # translated by geom.tx and the pitch has scaled. The TOLERANCES
        # (SEAT_XY_TOL_M) belong to the robot and do not scale.
        col = int(round((float(pos[0]) - geom.tx) / geom.pitch
                        + (cols - 1) / 2.0))
        seated = False
        if 0 <= col < cols:
            axis_err = abs(float(pos[0])
                           - R._cell_world(col, 0, cols, geom)[0])
            row_err = abs(float(pos[1]) - geom.row_y)
            support = max(
                (l for (c, l) in self._at_cell if c == col), default=-1
            )
            layer = support + 1
            if (
                axis_err < SEAT_XY_TOL_M
                and row_err < SEAT_XY_TOL_M
                and layer < self._grid.max_layers
                and float(pos[2])
                >= R._cell_world(col, layer, cols, geom)[2] - geom.half_z
            ):
                dest = R._cell_world(col, layer, cols, geom)
                self._seat_released(rig, name, dest, info)
                self._at_cell[(col, layer)] = name
                event = self._record_event("place", name, (col, layer), True,
                                           synthesized=True)
                info["released"] = event["obj_id"]
                seated = True
        if not seated:
            drop = pos.copy()
            drop[2] = geom.bz0
            self._seat_released(rig, name, drop, info, seconds=0.2)
            self._loose[name] = drop
            event = self._record_event("place", name, None, False,
                                       reason="released off-column",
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

    def action_contract(self) -> dict[str, Any]:
        from vifbench.action_contract import furniture_contract
        return furniture_contract(rotation=False, auxiliary="fingers")

    def finalize_osc_events(self) -> None:
        """Events are emitted at attach/release time from env-measured
        geometry (contract kinematic_pinch_attach_release_v1); nothing to
        reconstruct."""


def _slot_lookup(scene_value: Any, receptacle_id: str):
    table = (
        scene_value.table
        if hasattr(scene_value, "table")
        else scene_value["table"]
    )
    for slot in table["receptacles"]:
        if str(slot["id"]) == receptacle_id:
            return slot["xy"]
    raise KeyError(receptacle_id)


__all__ = ["BoxModulesArmEnv"]

"""Native desk-lamp pointer ball with one public 20 Hz OSC plant.

The seven-dimensional action carries relative XYZ displacement (50 mm
norm cap under uniform Furniture contract); rotation and gripper channels
are explicitly declared inert for an isotropic ball.
The default solver plant interpolates XYZ over 25 native 2 ms steps and
checks a 1 mm depth cap before, immediately after, and after correction of
each native integration. Contact torques alone choose which lamp detent
yields; the other hinges retain the existing held-joint friction proxy.

The oracle's semantic nudge plans contacts and emits those same public
actions. It never passes a hinge goal into the physical actuator. Recorded
requested actions replay through raw env.step. motion_solver=False keeps
the historical 20 Hz endpoint actuator and 4 mm barrier for old evidence.

Raw nudge-event synthesis is unchanged: events describe measured contact
segments, while the evaluator scores the final head pose.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from vifbench.envs.robot_observation import (CONTROL_STATE_DIM,
                                             OSC_ACTION_DIM,
                                             control_state_vector)
from vifbench.envs.tabletop import Trajectory
from vifbench.families.desk_lamp.common import (INIT_DEG, JOINTS, PROFILE_BASE,
                                             RANGES_DEG, _lamp_config,
                                             locked_joints, ranges_for, stop_ranges_for,
                                             base_transform_of, scene_profile)
from vifbench.families.desk_lamp import render as R

OSC_STEP_CLAMP_M = 0.050      # per-control-step ball displacement cap (
                              # uniform Furniture contract; existing recordings
                              # peak at ~24 mm/frame, so replays are unchanged;
                              # depth safety is the rollback barrier's job)
# GRADED detent-joint plant: joints stiffen from the head down to the
# base (as a real friction lamp does), and at most ONE joint -- the one
# whose contact torque exceeds its own detent by the largest RATIO, with
# a clear margin -- yields at a time. This is what makes a single-contact
# pusher viable: a light press on the upper arm trips the elbow detent
# before the (stiffer) shoulder detent, a firm press on the lower bar
# trips the shoulder, and incidental cross-torques can never drift a
# held joint. Measured dead ends that forced this design: any SCALAR
# stiction fails (0.10 collapsed the shoulder, 0.30 froze the yaw), and
# absolute-torque dominance can never release the elbow (every arm2
# contact has a longer lever to the shoulder).
TAU_DETENT = (0.22, 0.45, 0.10, 0.03, 0.08)   # per-joint yield torque, N*m
TAU_DOMINANCE = 1.3           # winner's ratio must beat the runner-up by this
TAU_HYSTERESIS = 0.6          # stay released while ratio holds above this
RELEASED_DAMPING = 0.60       # a released joint moves against heavy viscous
                              # damping (a real detent joint is stiff even
                              # when yielding) -- without it the 0.02-damped
                              # joint runs away the instant its detent trips
                              # (measured: a single pitch press flying -54 deg)
CONTACT_EPS_M = 0.0005        # "in contact" threshold for event synthesis
EVENT_MIN_DEG = 1.0           # contact segments that moved less are brushes


class _SampledRig(R._BallRig):
    """One contact-driven detent plant for semantic and raw actions.

    Writes to free from the oracle do not select a hinge: the current
    physical contact-torque ratios select at most one released hinge.
    snap is only the sample/capture clock, with no implicit rendering.
    """

    plant_constant_velcap = True   # the vel cap is plant, not control
    # the oracle's push probe must not leave its hypothetical hold_q in the
    # live plant (render._probe; D-lamp-exact-replay)
    live_hold_after_probe = True
    _probe_hold: np.ndarray | None = None
    _in_probe = False

    def __init__(self, xml: str, th0_deg, env: "DeskLampBallEnv",
                 locked: tuple[int, ...] = ()) -> None:
        super().__init__(xml, th0_deg)
        self._env = env
        self.depth_hard = .001 if env.motion_solver else R.DEPTH_HARD
        self.depth_target = .0007 if env.motion_solver else R.DEPTH_TARGET
        self.guard_geoms = [g for g in range(self.m.ngeom) if g != self.ball_g
                            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
        if env.motion_solver:
            # The strict plant uses a shorter contact response time so the
            # unchanged detents can yield without the former 1.8mm press.
            # Set both contact partners; equal-priority MuJoCo geoms mix solref.
            self.m.geom_solref[[self.ball_g, *self.lamp_g], 0] = .006
        self._last_ball = self.ball()
        self._released: int | None = None
        # a difficulty profile's LOCKED joints have an infinite detent:
        # they are never the released joint, so a press that would have
        # given way on them is spent on a free joint instead. The XML
        # weld is the model-level half of the same lock; both are needed
        # because the probe substeps re-run this release decision.
        self._locked = tuple(int(k) for k in locked)

    @property
    def free(self) -> np.ndarray:
        mask = np.zeros(5, dtype=bool)
        if self._released is not None:
            mask[self._released] = True
        return mask     # fresh array: the machinery's pin writes vanish

    @free.setter
    def free(self, _value) -> None:
        pass

    def hold_angles(self) -> None:
        super().hold_angles()
        if not self._in_probe:
            # an earlier revision overwrote the probe's leaked hold_q here as well
            self._probe_hold = None

    def _contact_torques(self) -> np.ndarray:
        """Contact torque on each lamp joint, measured by one pinned
        probe substep (pins absorb contacts; qfrc_constraint reports the
        generalized contact load on every dof)."""
        if self._env.motion_solver:
            # The pinned torque query is counterfactual. Evaluate exactly the
            # same law on scratch data so it never advances or penetrates the
            # live public plant. Each call starts from the full live state.
            specification = self._mj.mjtState.mjSTATE_INTEGRATION
            state = np.empty(self._mj.mj_stateSize(self.m, specification))
            self._mj.mj_getState(self.m, self.d, state, specification)
            probe = getattr(self, "_torque_probe_data", None)
            if probe is None:
                probe = self._mj.MjData(self.m)
                self._torque_probe_data = probe
            self._mj.mj_setState(self.m, probe, state, specification)
            for k in range(5):
                probe.qpos[self.lj_q[k]] = self.hold_q[k]
                probe.qvel[self.lj_d[k]] = 0.
            self._mj.mj_forward(self.m, probe)
            def distance():
                return min(float(self._mj.mj_geomDistance(
                    self.m, probe, self.ball_g, geom, .1, None))
                    for geom in self.guard_geoms)
            before = distance()
            self._mj.mj_step(self.m, probe)
            torques = np.array([abs(float(probe.qfrc_constraint[dof])) for dof in self.lj_d])
            self._mj.mj_forward(self.m, probe)
            self._last_scratch_torque_min_distance = min(before, distance())
            # The legacy method forwarded the restored live state. Preserve
            # that cache update after the mocap target changed.
            self._mj.mj_forward(self.m, self.d)
            # Forward can update warmstart by roundoff; counterfactual queries
            # must preserve all live integration fields exactly.
            self._mj.mj_setState(self.m, self.d, state, specification)
            return torques
        # Recorded plant (default): the an earlier revision save/step/restore/forward,
        # which advances the clock and refreshes solver caches on the live
        # data (the plant every v4 bank and demo was recorded on).
        q_save = self.d.qpos.copy()
        v_save = self.d.qvel.copy()
        w_save = self.d.qacc_warmstart.copy()
        for k in range(5):
            self.d.qpos[self.lj_q[k]] = self.hold_q[k]
            self.d.qvel[self.lj_d[k]] = 0.0
        self._mj.mj_step(self.m, self.d)
        torques = np.array(
            [abs(float(self.d.qfrc_constraint[dof])) for dof in self.lj_d]
        )
        self.d.qpos[:] = q_save
        self.d.qvel[:] = v_save
        self.d.qacc_warmstart[:] = w_save
        self._mj.mj_forward(self.m, self.d)
        return torques

    def _update_detent(self) -> None:
        """Choose the released joint from current physical contact only."""
        if not self._in_probe:
            # a live frame: the oracle's carried hypothetical hold_q (see
            # render._probe) is stale from here on, as it was on an earlier revision
            self._probe_hold = None
        # damping is a pure function of the CURRENT release state and must
        # be applied before the torque probe: setting it after the release
        # decision left probe-perturbed damping visible to the next frame's
        # measurement on the semantic side only (measured replay drift)
        for k in range(5):
            self.m.dof_damping[self.lj_d[k]] = (
                RELEASED_DAMPING if k == self._released else 0.10)
        self.hold_q[:] = np.where(self.free, self.lamp_th(), self.hold_q)
        torques = self._contact_torques()
        ratios = torques / np.asarray(TAU_DETENT)
        for k in self._locked:
            ratios[k] = 0.0
        order = np.argsort(ratios)
        top, second = int(order[-1]), float(ratios[order[-2]])
        peak = float(ratios[top])
        keep = (
            self._released is not None
            and ratios[self._released] >= TAU_HYSTERESIS * max(peak, 1e-9)
            and ratios[self._released] >= 1.0
        )
        if keep:
            pass
        elif peak >= 1.0 and peak >= TAU_DOMINANCE * max(second, 1e-9):
            self._released = top
        else:
            self._released = None
        for k in range(5):
            self.m.dof_damping[self.lj_d[k]] = (
                RELEASED_DAMPING if k == self._released else 0.10)
        self.hold_q[:] = np.where(self.free, self.hold_q, self.lamp_th())
    def step_frame(self) -> None:
        """Legacy frame integration, also used by unrecorded push probes."""
        self._update_detent()
        super().step_frame()

    def _continuous_frame(self, start, target) -> bool:
        """Integrate one public XYZ command over its 25 native substeps.

        No semantic hinge target enters this actuator. Detent selection uses
        the current native contacts. Each distance entry bounds both the
        pre-integration and post-integration state of that native substep.
        """
        self._frame_min_distance = self.measure()
        self._frame_substep_distances = [self._frame_min_distance]
        if self._frame_min_distance < -self.depth_hard - 1e-9:
            return False
        for index in range(R.N_SUB):
            self.set_ball(start + (target-start) * ((index+1) / R.N_SUB))
            self._mj.mj_forward(self.m, self.d)
            before = self.measure()
            if before < -self.depth_hard - 1e-9:
                return False
            self._update_detent()
            for k in range(5):
                if not self.free[k]:
                    self.d.qpos[self.lj_q[k]] = self.hold_q[k]
                    self.d.qvel[self.lj_d[k]] = 0.
            self._mj.mj_step(self.m, self.d)
            # Certify the raw native result before the existing detent hold
            # correction can change any pose (not just the corrected state).
            self._mj.mj_forward(self.m, self.d)
            raw_after = self.measure()
            for k in range(5):
                if not self.free[k]:
                    self.d.qpos[self.lj_q[k]] = self.hold_q[k]
                    self.d.qvel[self.lj_d[k]] = 0.
                else:
                    self.d.qvel[self.lj_d[k]] = np.clip(
                        self.d.qvel[self.lj_d[k]], -self.vel_cap, self.vel_cap)
            self._mj.mj_forward(self.m, self.d)
            after = self.measure()
            minimum = min(before, raw_after, after)
            self._frame_substep_distances.append(minimum)
            self._frame_min_distance = min(self._frame_min_distance, minimum)
            if minimum < -self.depth_hard - 1e-9:
                return False
        return True

    def _continuous_guarded(self, target) -> bool:
        """Strict public actuator, deterministic from state and XYZ action.

        Failed trial integrations are counterfactual and fully restored.
        The accepted trajectory checks every native pre/post state and
        always advances all 25 physical substeps, including a zero action.
        """
        start = self.ball()
        target = np.asarray(target, dtype=float)
        delta = target-start
        length = float(np.linalg.norm(delta))
        if length > OSC_STEP_CLAMP_M:
            delta *= OSC_STEP_CLAMP_M / length
        target = start+delta
        specification = self._mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(self._mj.mj_stateSize(self.m, specification))
        self._mj.mj_getState(self.m, self.d, state, specification)
        hold = self.hold_q.copy()
        damping = self.m.dof_damping.copy()
        released = self._released
        probe_hold = None if self._probe_hold is None else self._probe_hold.copy()
        diagnostics = {name: getattr(self,name) for name in (
            "_frame_min_distance", "_frame_substep_distances",
            "_last_scratch_torque_min_distance") if hasattr(self,name)}
        def restore():
            self._mj.mj_setState(self.m, self.d, state, specification)
            self.hold_q[:] = hold
            self.m.dof_damping[:] = damping
            self._released = released
            self._probe_hold = None if probe_hold is None else probe_hold.copy()
            self._mj.mj_forward(self.m, self.d)
            self._mj.mj_setState(self.m, self.d, state, specification)
            for name in ("_frame_min_distance", "_frame_substep_distances",
                         "_last_scratch_torque_min_distance"):
                if name in diagnostics:
                    setattr(self,name,diagnostics[name])
                elif hasattr(self,name):
                    delattr(self,name)
        live = self.d
        trial = self._mj.MjData(self.m)
        def safe(fraction):
            # Counterfactual barrier trials never integrate live data.
            self.d = trial
            try:
                restore()
                return self._continuous_frame(start, start+delta*fraction)
            finally:
                self.d = live
                restore()
        full = safe(1.)
        accepted = 1. if full else None
        if not full:
            lo, hi = 0., 1.
            for _ in range(R.BARRIER_CLAMP_ITERS):
                mid = (lo+hi)/2
                if safe(mid):
                    lo, accepted = mid, mid
                else:
                    hi = mid
        if accepted is None:
            # A stationary ball still has a physical frame. If the lamp
            # itself enters the barrier, refuse before live integration.
            accepted = 0.
            if not safe(accepted):
                self._frame_min_distance = self.measure()
                self._frame_substep_distances = [self._frame_min_distance]
                raise R.ContactSafetyRefusal("continuous native contact has no safe 1mm action prefix")
        try:
            final_safe = self._continuous_frame(start, start+delta*accepted)
        except BaseException:
            restore()
            raise
        if not final_safe:
            restore()
            self._frame_min_distance = self.measure()
            self._frame_substep_distances = [self._frame_min_distance]
            raise RuntimeError("continuous native certified live re-run exceeded 1mm")
        self.last_cmd_dpos = delta*accepted
        self.pen_min = min(self.pen_min, self._frame_min_distance)
        return full

    def measure(self) -> float:
        if not self._env.motion_solver:
            return super().measure()
        return min(float(self._mj.mj_geomDistance(self.m, self.d, self.ball_g, g, .1, None))
                   for g in self.guard_geoms)

    def guarded(self, target, phys: bool = False) -> bool:
        """Route every control-frame step through the env's OSC hook so
        the v2 pre-action recorder (which wraps _apply_osc_action) sees
        each commanded action with its pre-action observation. Probes call
        step_frame directly and stay invisible to recording."""
        if not phys:
            return super().guarded(target, phys=False)
        b = self.ball()
        step_v = np.asarray(target, float) - b
        n = float(np.linalg.norm(step_v))
        if n > 0.025:
            step_v = step_v * (0.025 / n)
        action = np.zeros(OSC_ACTION_DIM, dtype=np.float32)
        action[:3] = step_v
        return self._env._apply_osc_action(action, record_samples=True)

    def snap(self) -> None:  # frame boundary: legacy capture channel only
        self._last_ball = self.ball().copy()
        self.last_cmd_dpos = np.zeros(3)
        self._env._maybe_capture()


class DeskLampBallEnv:
    supports_osc_event_synthesis = True
    osc_event_synthesis_families = ("desk_lamp",)
    osc_event_synthesis_contract = "pointer_ball_contact_nudge_v1"
    # DART (recorder contract v3): only planned free-space transit samples are
    # transport (vifbench.motion.lamp_ball.transit sets this); the pointer
    # ball has no tool, so the gripper-channel phase test does not apply.
    dart_phase = "task_event"
    _dart_toolless = True
    table_surface_z = 0.72  # desk_lamp.render.DESK_TOP

    def _eef_pos(self):
        return self._require_reset().ball()

    def __init__(self, seed: int = 0, *, motion_solver: bool = True) -> None:
        self.motion_solver = bool(motion_solver)
        self.lazy_policy_frames = False
        self.motion_diagnostics = []
        self.seed = int(seed)
        self.rig: _SampledRig | None = None
        self.scheme = 0
        self.profile = PROFILE_BASE
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._control_sample_callback: Callable[[dict[str, Any]], None] | None = None
        self._capture_callback: Callable[[float, np.ndarray], None] | None = None
        self._capture_interval: float | None = None
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._osc_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------ setup

    def reset(self, scene_value: Any) -> dict[str, Any]:
        lamp = _lamp_config(scene_value)
        self.scheme = int(lamp["scheme"])
        init = [float(v) for v in lamp["init_deg"]]
        if len(init) != len(JOINTS):
            raise ValueError("desk_lamp scene must carry five init angles")
        self.profile = scene_profile(scene_value)
        # demo-scene transform base_v1 (None: the unchanged room)
        self.base_transform = base_transform_of(scene_value)
        locked = locked_joints(self.profile)
        if self.rig is not None:
            self.rig.close()
        self.rig = _SampledRig(
            R.scene_xml(self.scheme, self.profile, base_transform=self.base_transform), init, self, locked
        )
        self._trajectory = Trajectory()
        self._sim_time = 0.0
        self._next_capture_time = 0.0
        self._capture_frame_index = -1
        self._osc_log = []
        self.motion_diagnostics = []
        return self.state()

    def close(self) -> None:
        if self.rig is not None:
            self.rig.close()
            self.rig = None

    def _require_reset(self) -> _SampledRig:
        if self.rig is None:
            raise RuntimeError("DeskLampBallEnv.reset must run before use")
        return self.rig

    # ------------------------------------------------------ observations

    def state(self) -> dict[str, Any]:
        rig = self._require_reset()
        joints = np.degrees(rig.lamp_th())
        state = {
            "family": "desk_lamp",
            "joints_deg": [round(float(v), 6) for v in joints],
            "scheme": int(self.scheme),
        }
        if getattr(self, "base_transform", None):
            state["base_transform"] = dict(self.base_transform)
        return state

    @property
    def trajectory(self) -> Trajectory:
        return self._trajectory

    def _control_state(self) -> np.ndarray:
        rig = self._require_reset()
        return control_state_vector(
            rig.ball(), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0)
        ).astype(np.float32)

    def render(self) -> np.ndarray:
        rig = self._require_reset()
        rig.renderer.update_scene(rig.d, camera="maincam")
        return rig.renderer.render()

    def policy_observation(self) -> dict[str, Any]:
        """Front RGB frame plus the recorder-identical 9-dim state."""
        state = self._control_state()
        if state.shape != (CONTROL_STATE_DIM,):
            raise RuntimeError("desk_lamp control state must be 9-dim")
        if self.lazy_policy_frames:
            from vifbench.envs.robot import LazyFrame
            return {"image": LazyFrame(self.render), "state": state.copy()}
        return {"image": self.render(), "state": state.copy()}

    # ------------------------------------------------------- recording

    def set_control_sample_callback(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        self._control_sample_callback = callback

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
        if "nudge" in action:
            return self._step_nudge(rig, action["nudge"])
        if "osc" in action:
            return self._step_osc(rig, action["osc"])
        raise ValueError(f"unsupported desk_lamp action: {action!r}")

    def _step_nudge(
        self, rig: _SampledRig, nudge: Any
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        if not isinstance(nudge, (list, tuple)) or len(nudge) != 2:
            raise ValueError(f"nudge must be [joint, target_deg], got {nudge!r}")
        joint = int(nudge[0])
        if not 0 <= joint < len(JOINTS):
            raise ValueError(f"desk_lamp joint index out of range: {joint}")
        target = float(nudge[1])
        low, high = (stop_ranges_for(self.profile) if self.motion_solver else ranges_for(self.profile))[joint]
        clamped = min(max(target, low), high)
        goal_rad = rig.lamp_th()
        goal_rad[joint] = math.radians(clamped)
        action_start = len(self._trajectory.actions)
        time_start = len(self._trajectory.times)
        transit = None
        if self.motion_solver:
            from vifbench.motion.lamp_ball import transit as planned_transit
            transit = lambda _rig, target: planned_transit(self, target)
        residual = R._stage(rig, joint, goal_rad, transit=transit)
        # polish once at the final pose if the stage stalled (render_pose's
        # measured lesson: mid-episode geometry can bury a corridor)
        if residual > math.radians(R.STAGE_ACCEPT_DEG):
            residual = R._stage(rig, joint, goal_rad, transit=transit)
        measured = float(np.degrees(rig.lamp_th()[joint]))
        if self.motion_solver:
            # Public solver ticks remain in the control recorder. This semantic
            # command records exactly one nudge, as before; avoid nesting its
            # internal OSC transit actions beside the enclosing nudge.
            del self._trajectory.actions[action_start:]
            del self._trajectory.times[time_start:]
        self._trajectory.actions.append({"nudge": [joint, target]})
        self._trajectory.times.append(float(self._sim_time))
        self._trajectory.events.append(
            {
                "kind": "nudge",
                "joint": joint,
                "joint_name": JOINTS[joint],
                "target_deg": clamped,
                "measured_deg": round(measured, 6),
                "residual_deg": round(float(np.degrees(residual)), 6),
                "clamped": bool(clamped != target),
            }
        )
        info = {"joint": joint, "target_deg": clamped, "measured_deg": measured}
        return self.state(), False, info

    def _apply_osc_action(
        self, action: Any, *, record_samples: bool
    ) -> bool:
        """THE control-step choke point (pi0.5 data contract v2): one
        7-dim OSC command -> one physical control frame. The pre-action
        recorder wraps this method to capture the observation each
        recorded action was chosen from."""
        rig = self._require_reset()
        vec = np.asarray(action, dtype=np.float64).reshape(-1)
        if vec.shape != (OSC_ACTION_DIM,) or not np.isfinite(vec).all():
            raise ValueError(
                f"osc action must be {OSC_ACTION_DIM} finite values"
            )
        dpos = vec[:3].copy()
        norm = float(np.linalg.norm(dpos))
        if norm > OSC_STEP_CLAMP_M:
            dpos *= OSC_STEP_CLAMP_M / norm
        ok = (rig._continuous_guarded(rig.ball() + dpos) if self.motion_solver
              else R._BallRig.guarded(rig, rig.ball() + dpos, phys=True))
        self._sim_time += 1.0 / R.FPS
        if record_samples and self._control_sample_callback is not None:
            sample_action = np.zeros(OSC_ACTION_DIM, dtype=np.float32)
            sample_action[:3] = dpos if self.motion_solver else rig.last_cmd_dpos
            self._control_sample_callback(
                {
                    "timestamp": float(self._sim_time),
                    "action": sample_action,
                    "state": self._control_state(),
                    "frame_index": None,
                }
            )
        return ok

    def _step_osc(
        self, rig: _SampledRig, raw: Any
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)
        if vec.shape != (OSC_ACTION_DIM,) or not np.isfinite(vec).all():
            raise ValueError(
                f"osc action must be {OSC_ACTION_DIM} finite values"
            )
        before = np.degrees(rig.lamp_th())
        self._apply_osc_action(vec, record_samples=True)
        rig.snap()
        after = np.degrees(rig.lamp_th())
        contact = float(rig.measure())
        self._osc_log.append(
            {
                "t": float(self._sim_time),
                "contact_m": contact,
                "joints_deg": [float(v) for v in after],
            }
        )
        self._trajectory.actions.append(
            {"osc": [float(v) for v in vec]}
        )
        self._trajectory.times.append(float(self._sim_time))
        info = {
            "contact_m": contact,
            "moved_deg": [round(float(b - a), 6) for a, b in zip(before, after)],
            "rotation_ignored": bool(np.any(np.abs(vec[3:6]) > 1e-9)),
            "gripper_ignored": bool(abs(vec[6]) > 1e-9),
        }
        return self.policy_observation(), False, info

    # ------------------------------------------------- event synthesis

    def action_contract(self) -> dict[str, Any]:
        from vifbench.action_contract import furniture_contract
        return furniture_contract(rotation=False, auxiliary="inert")

    def finalize_osc_events(self) -> None:
        """Reconstruct nudge events from measured contact segments of the
        raw-OSC episode (contract pointer_ball_contact_nudge_v1)."""
        if not self._osc_log:
            return
        segments: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for row in self._osc_log:
            if row["contact_m"] <= CONTACT_EPS_M:
                current.append(row)
            elif current:
                segments.append(current)
                current = []
        if current:
            segments.append(current)
        for segment in segments:
            start = np.asarray(segment[0]["joints_deg"])
            end = np.asarray(segment[-1]["joints_deg"])
            delta = end - start
            joint = int(np.argmax(np.abs(delta)))
            if abs(float(delta[joint])) < EVENT_MIN_DEG:
                continue
            self._trajectory.events.append(
                {
                    "kind": "nudge",
                    "joint": joint,
                    "joint_name": JOINTS[joint],
                    "target_deg": round(float(end[joint]), 6),
                    "moved_deg": round(float(delta[joint]), 6),
                    "synthesized": True,
                    "contract": self.osc_event_synthesis_contract,
                    "t_start": float(segment[0]["t"]),
                    "t_end": float(segment[-1]["t"]),
                }
            )
        self._osc_log = []


__all__ = ["DeskLampBallEnv"]

"""DART for the furniture echo rigs (bookcase_shelves, box_modules).

These rigs execute shared-solver joint trajectories and echo each control
frame's EE displacement as the recorded action, so the recorder's generic DART
controller (which perturbs the executed OSC action) changes nothing there.
This controller perturbs the rig itself instead, inside the trajectory sample
loop (solver_motion.execute_joint_keyposes):

* only while the tool is empty and open, on non-vertical free transit
  samples away from both ends of a trajectory (DART contract v3: transport
  phase only), a burst starts with probability ``prob`` per eligible sample,
  lasts ``steps`` samples and displaces the EE by one random offset of at
  most ``magnitude_m`` (default 1 cm) from the planned pose;
* the stored action label is the oracle's clean counterfactual: the planned
  EE position at this sample minus the actual EE position at the previous
  observation. Observations (images, 9-D/24-D state) follow the executed,
  perturbed trajectory, and the plan recovers by construction because it is
  time indexed: after a burst the next sample is planned again.

Instruction videos never use this controller: it is attached only to the
query env built by the training recorder.
"""
from __future__ import annotations

import numpy as np

CONTRACT = "furniture_echo_dart_v1"


class EchoDart:
    def __init__(self, rng_seed: int, *, prob: float = .05, magnitude_m: float = .01, steps: int = 3,
                 end_margin: int = 5, max_vertical_fraction: float = .5):
        self.rng_seed = int(rng_seed)
        self.rng = np.random.default_rng(self.rng_seed)
        self.prob, self.magnitude_m, self.steps = float(prob), float(magnitude_m), int(steps)
        self.end_margin, self.max_vertical_fraction = int(end_margin), float(max_vertical_fraction)
        self.left = 0
        self.offset = np.zeros(3)
        self.events: list[dict] = []
        self.bursts = 0
        self.processed = 0
        self.eligible = 0
        self.max_residual_m = 0.

    def _tool_free(self, env) -> bool:
        if env is None:
            return False
        if getattr(env, "_held", None) is not None:
            return False
        grip = getattr(env, "_grip_command", getattr(env, "_suction_command", 1.0))
        return float(grip) < 0

    def sample(self, rig, index: int, count: int, previous_q, next_q) -> None:
        """Called after the planned configuration of sample ``index`` (1-based
        of ``count``) is forwarded and the carry callback ran; may displace the
        rig. Sets ``rig._echo_dart_nominal`` when the pose is displaced."""
        import mujoco

        self.processed += 1
        nominal = rig.ee().copy()
        eligible = self._tool_free(getattr(rig, "_env", None)) and\
            self.end_margin < index <= count - self.end_margin
        if eligible:
            # planned EE direction at this sample (FK of neighbours)
            scratch = mujoco.MjData(rig.m)
            scratch.qpos[:] = rig.d.qpos
            scratch.qpos[rig.qadr] = previous_q
            mujoco.mj_forward(rig.m, scratch)
            before = scratch.site_xpos[rig.sid].copy()
            step = nominal - before
            norm = float(np.linalg.norm(step))
            eligible = norm > 1e-4 and abs(step[2]) <= self.max_vertical_fraction * norm
        if not eligible:
            self.left = 0
            return
        self.eligible += 1
        if self.left == 0 and self.rng.random() < self.prob:
            self.left = self.steps
            self.bursts += 1
            direction = self.rng.normal(size=3)
            direction /= np.linalg.norm(direction) + 1e-12
            self.offset = direction * self.rng.uniform(.4, 1.) * self.magnitude_m
        if self.left == 0:
            return
        self.left -= 1
        target = nominal + self.offset
        q = np.asarray(rig.d.qpos[rig.qadr], dtype=float).copy()
        lo = np.array([rig.m.jnt_range[j][0] for j in rig.jids])
        hi = np.array([rig.m.jnt_range[j][1] for j in rig.jids])
        jac = np.zeros((3, rig.m.nv))
        for _ in range(8):  # position-only damped least squares, orientation drift is sub-degree at 1 cm
            mujoco.mj_jacSite(rig.m, rig.d, jac, None, rig.sid)
            J = jac[:, rig.dadr]
            err = target - rig.ee()
            if np.linalg.norm(err) < 2e-4:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
            q = np.clip(q + dq, lo, hi)
            rig.d.qpos[rig.qadr] = q
            mujoco.mj_forward(rig.m, rig.d)
        residual = float(np.linalg.norm(target - rig.ee()))
        self.max_residual_m = max(self.max_residual_m, residual)
        rig._echo_dart_nominal = nominal
        self.events.append({"sample_index": int(index), "burst_index": int(self.bursts - 1),
                            "offset_m": [float(v) for v in self.offset],
                            "achieved_offset_m": float(np.linalg.norm(rig.ee() - nominal)),
                            "residual_m": residual})

    def metadata(self) -> dict:
        return {"contract": CONTRACT, "rng_seed": self.rng_seed, "prob": self.prob,
                "magnitude_m": self.magnitude_m, "steps": self.steps, "end_margin": self.end_margin,
                "label": "oracle_clean_counterfactual (planned EE at t minus actual EE at t-1)",
                "processed_sample_count": self.processed, "eligible_sample_count": self.eligible,
                "applied_burst_count": self.bursts, "applied_step_count": len(self.events),
                "max_ik_residual_m": self.max_residual_m, "events": self.events}


def label_override(rig, ee_prev):
    """Return the clean label displacement for this control frame, or None."""
    nominal = getattr(rig, "_echo_dart_nominal", None)
    if nominal is None:
        return None
    rig._echo_dart_nominal = None
    return np.asarray(nominal) - np.asarray(ee_prev)

"""Adapt the public policy protocol to the runner's control-rate protocol."""
from __future__ import annotations

from collections import deque
from time import perf_counter

import numpy as np

from .contracts import Instruction, Observation, PolicyOutputInvalid, validate_chunk


TRACE_STATE_EVERY = 100


class RunnerBridge:
    control_rate_budget = True
    requires_pixels = True

    def __init__(self, factory, *, key, frames=None, text=None, step_budget,
                 policy_seed, use_rollout_seed=False, on_reset=None, keep_trace=False):
        self.factory = factory
        self.key = key
        self.frames, self.text = frames, text
        self.step_budget = step_budget
        self.policy_seed = policy_seed
        self.use_rollout_seed = use_rollout_seed
        self.on_reset = on_reset
        self.keep_trace = keep_trace
        self.rollout_seed = None
        self.policy = None
        self.factory_error = None
        self._clear()

    def _clear(self):
        self._queue = deque()
        self._stop_at = None
        self._stopped = False
        self.control_index = 0
        self._decisions = 0
        self._policy_seconds = 0.0
        self._clipped_values = 0
        self._rows_received = 0
        self._trace_commands, self._trace_states, self._trace_last_state = [], {}, None

    def set_rollout_seed(self, seed):
        self.rollout_seed = seed

    def reset(self, policy_input):
        from vifbench.action_contract import _materialize, family_action_contract
        from .suite import SUBFAMILIES

        self._clear()
        raw_contract = policy_input["test_obs"].get("action_contract")
        if raw_contract is None and self.key in SUBFAMILIES:
            raw_contract = family_action_contract(SUBFAMILIES[self.key]["family"])
        action_contract = _materialize(raw_contract)
        self.factory_error = None
        try:
            self.policy = self.factory()
        except Exception as exc:
            self.factory_error = exc
            raise
        instruction = Instruction(frames=self.frames, text=self.text,
                                  step_budget=self.step_budget,
                                  action_contract=action_contract)
        seed = self.rollout_seed if self.use_rollout_seed else self.policy_seed
        self.policy.reset(instruction, seed)
        if self.on_reset is not None:
            self.on_reset()

    def trace(self):
        """Executed commands and sparse states (every TRACE_STATE_EVERY controls), for --save-traces."""
        return {"commands": self._trace_commands, "states": self._trace_states,
                "last_state": self._trace_last_state, "state_every": TRACE_STATE_EVERY}

    def act(self, raw):
        if self.keep_trace:
            state = np.asarray(raw["state"]).tolist()
            if self.control_index % TRACE_STATE_EVERY == 0:
                self._trace_states.setdefault(str(self.control_index), state)
            self._trace_last_state = state
        if self._stopped:
            return {"done": True}
        if not self._queue:
            if self._stop_at is not None:
                self._stopped = True
                return {"done": True}
            from vifbench.action_contract import _materialize

            from .camera import policy_image

            obs = Observation(policy_image(self.key, raw["image"]), raw["state"], self.control_index,
                              self.step_budget - self.control_index,
                              _materialize(raw.get("command_memory")))
            self._decisions += 1
            started = perf_counter()
            try:
                try:
                    chunk = self.policy.act(obs)
                finally:
                    self._policy_seconds += perf_counter() - started
                rows, clipped, self._stop_at = validate_chunk(chunk)
            except PolicyOutputInvalid as exc:
                from vifbench.eval.runner import _InvalidAction

                raise _InvalidAction(str(exc)) from exc
            self._clipped_values += clipped
            self._rows_received += np.asarray(chunk.actions).shape[0]
            self._queue.extend(rows)
            if not self._queue:
                self._stopped = True
                return {"done": True}
        row = self._queue.popleft()
        self.control_index += 1
        if self.keep_trace:
            self._trace_commands.append(row.tolist())
        return {"osc": row.tolist(), "done": False}

    def diagnostics(self):
        return {"decisions": self._decisions,
                "policy_seconds": self._policy_seconds,
                "clipped_values": self._clipped_values,
                "rows_received": self._rows_received,
                "rows_executed": self.control_index}

    def close(self):
        close = getattr(self.policy, "close", None)
        if callable(close):
            close()

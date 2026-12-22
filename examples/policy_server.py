"""Template: serve your own policy over `vif-policy/1`.

Run the model wherever it needs to run (a GPU machine, its own Python environment) and point `robovif-eval --server`
at it. Only this file and `vifbench.interface` (numpy and Pillow, no simulator) are needed on the serving side.

    python examples/policy_server.py --port 8710                               # the template policy below
    python examples/policy_server.py --policy examples.random_policy:RandomPolicy --port 8710
    robovif-eval --server http://127.0.0.1:8710 --families touch_in_order/object --splits heldout_scene \\
        --cases 1 --rollout-seeds 0 --cases-dir test_cases --allow-generated --out results/served

The server keeps one policy object per rollout session and runs each session on its own thread: a model shared
between sessions must be thread-safe or lock.
"""
from __future__ import annotations

import argparse
import json
import threading

import numpy as np

from vifbench.interface import ActionChunk, Instruction, Observation, uniform
from vifbench.interface.remote import load_factory, policy_identity, serve_policy


class TemplatePolicy:
    """Replace the three marked places with your model. This version reads the clip and the image, then holds still."""

    _model_lock = threading.Lock()  # one shared model, many sessions

    def __init__(self, num_frames: int = 16, chunk: int = 50, execute: int = 10):
        self.num_frames, self.chunk, self.execute = num_frames, chunk, execute
        # (1) load or attach to your model here (once per session; share heavy weights through a module global)
        self.identity = {"name": "template", "sampler": f"uniform_with_ends:{num_frames}",
                         "chunk": chunk, "execute": execute}

    def reset(self, instruction: Instruction, seed: int) -> None:
        # (2) encode the instruction. Frame selection is the policy's choice; record it in `identity`.
        if instruction.frames is not None:
            frames, indices = uniform(instruction.frames, self.num_frames)
            self.context = frames.astype(np.float32) / 255.0
            self.text = None
        else:
            self.context = None
            self.text = instruction.text
        self.budget = instruction.step_budget
        self.contract = instruction.action_contract
        self.rng = np.random.default_rng(seed)  # the only randomness a policy may use

    def act(self, obs: Observation) -> ActionChunk:
        image = obs.image                       # uint8 [224, 224, 3]
        state = obs.state                       # float32 [24], see docs/interface.md
        with self._model_lock:
            # (3) run your model on (self.context, image, state) and return [L, 7] actions
            actions = np.zeros((self.chunk, 7), np.float32)
        return ActionChunk(actions, execute=min(self.execute, self.chunk))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--policy", default="examples.policy_server:TemplatePolicy", help="pkg.module:factory")
    parser.add_argument("--policy-arg", action="append", nargs="+", default=[], metavar="K=V")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8710)
    parser.add_argument("--deterministic", action="store_true",
                        help="declare that the policy's output depends only on its inputs and the seed")
    args = parser.parse_args()
    factory = load_factory(args.policy, [item for group in args.policy_arg for item in group])
    serve_policy(factory, host=args.host, port=args.port, model=policy_identity(factory),
                 deterministic=args.deterministic,
                 ready=lambda server: print(json.dumps({"listening": f"http://{args.host}:{args.port}"}), flush=True))


if __name__ == "__main__":
    main()

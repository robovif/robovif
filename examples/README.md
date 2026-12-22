# Examples

Runnable reference policies, adapters, HTTP server templates, and case-inspection utilities for `robovif-eval`
(see [docs/AGENT_QUICKSTART.md](../docs/AGENT_QUICKSTART.md) and [docs/interface.md](../docs/interface.md) for the
complete 24-D observation, 7-D action, and `vif-policy/1` wire specification).

| File | Description |
|---|---|
| [`random_policy.py`](random_policy.py) | `RandomPolicy` (instruction-blind random chunks seeded by rollout seed) and `StillPolicy` (immediate stop); minimal smoke policies for `robovif-eval --policy` |
| [`policy_server.py`](policy_server.py) | HTTP `vif-policy/1` server template wrapping any `pkg.module:factory` or external model without simulator dependencies |
| [`show_case.py`](show_case.py) | Prints one test case from its environment seed (objects, sibling missions, step budget; `--render` also renders instruction clips) |
| [`adapters/custom_policy_adapter.py`](adapters/custom_policy_adapter.py) | Contract-compliant `vifbench.interface.Policy` adapter template inspecting `instruction.action_contract` |
| [`adapters/minimal_pytorch_policy.py`](adapters/minimal_pytorch_policy.py) | Minimal PyTorch GPU/CPU adapter illustrating frame sampling (`uniform`), tensor preprocessing, and `ActionChunk` output |

For a full fine-tuned VLA baseline, see [`baselines/pi05_openpi/`](../baselines/pi05_openpi/README.md).

## Smoke commands

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa

# Inspect a test case without rendering
python examples/show_case.py touch_in_order/object heldout_scene 11000

# In-process evaluation
robovif-eval --policy examples.random_policy:RandomPolicy \
    --families touch_in_order/object --splits heldout_scene \
    --cases 1 --rollout-seeds 0 --allow-generated --out results/random

# Cross-process HTTP vif-policy/1 evaluation
python examples/policy_server.py --policy examples.random_policy:RandomPolicy --port 8710 &
robovif-eval --server http://127.0.0.1:8710 \
    --families touch_in_order/object --splits heldout_scene \
    --cases 1 --rollout-seeds 0 --allow-generated --out results/served
```

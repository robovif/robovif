# Examples

| File | What |
|---|---|
| `random_policy.py` | `RandomPolicy` (instruction-blind random chunks, seeded by the rollout seed) and `StillPolicy` (stops at once): the smallest policies `robovif-eval --policy` can run |
| `policy_server.py` | a template for serving your own model over `vif-policy/1`; also serves any `pkg.module:factory` |
| `show_case.py` | prints one test case from its environment seed: objects, sibling missions, step budget |
| `adapters/custom_policy_adapter.py` | contract-compliant adapter template wrapping a custom model or RPC client behind `vifbench.interface.Policy` |
| `adapters/minimal_pytorch_policy.py` | minimal PyTorch GPU policy adapter showing tensor preprocessing, instruction sampling, and `ActionChunk` return |

The pi0.5 baseline is in [baselines/pi05_openpi/](../baselines/pi05_openpi/README.md).

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
# in-process
robovif-eval --policy examples.random_policy:RandomPolicy --subfamilies touch_in_order/object \
    --splits heldout_scene --cases 1 --rollout-seeds 0 --allow-generated --out results/random
# over the network
python examples/policy_server.py --policy examples.random_policy:RandomPolicy --port 8710 &
robovif-eval --server http://127.0.0.1:8710 --subfamilies touch_in_order/object \
    --splits heldout_scene --cases 1 --rollout-seeds 0 --allow-generated --out results/served
```

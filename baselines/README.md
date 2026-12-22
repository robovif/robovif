# Baselines

| Path | Description |
|---|---|
| [`pi05_openpi/`](pi05_openpi/README.md) | Reference $\pi_{0.5}$ baseline: upstream `openpi` fine-tuned per family with LeRobot v3.0 conversion, training, websocket serving, `robovif-eval` adapter, and CPU smoke test |

Any external policy integrates with `robovif-eval` through the unified contract in
[docs/interface.md](../docs/interface.md) (see also [docs/AGENT_QUICKSTART.md](../docs/AGENT_QUICKSTART.md) and
[examples/adapters/](../examples/README.md)), either in-process (`robovif-eval --policy pkg.module:factory`) or over
HTTP (`robovif-eval --server URL`).

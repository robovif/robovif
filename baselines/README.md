# baselines/

| Path | What |
|---|---|
| [`pi05_openpi/`](pi05_openpi/README.md) | the pi0.5 baseline: upstream openpi fine-tuned per subfamily, with dataset conversion, training, serving, the `robovif-eval` policy and a CPU smoke test |

Other baselines of the paper are not part of this release. Any policy plugs into the evaluation through the interface
in [docs/interface.md](../docs/interface.md), either in process (`robovif-eval --policy pkg.module:factory`) or as a server
(`robovif-eval --server URL`).

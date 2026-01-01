"""pi0.5 (upstream openpi, JAX) fine-tuned on one VIF subfamily. See README.md in this directory.

Two conditions:
  video - the main benchmark. Prompt = the release's neutral sentence; images = the front camera plus K uniform frames
          of the video instruction (both ends included), each one more SigLIP image. By default the instruction-frame
          tokens are 2x2 average-pooled (64 per frame) and no vision gradient flows back through them.
  text  - the language side benchmark. Prompt = the episode's mission sentence; one image (front camera).

Run in the openpi environment:
  python pi05.py stats  --data DIR --assets DIR
  python pi05.py train  --data DIR --assets DIR --cond video --exp NAME --steps N [--fsdp 2] [--batch 64]
  python pi05.py serve  --data DIR --assets DIR --cond video --ckpt CHECKPOINT_STEP_DIR --port 8000
DIR for --data is the output of build_dataset.py. train and serve must get the same model options.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import pathlib

import numpy as np

from pi05_data import NEUTRAL, VifDataset, VifInputs, VifOutputs, image_keys


def install_image_keys(keys: tuple[str, ...]) -> None:
    """openpi hard-codes three camera slots; make the slot list configurable (train and serve must agree)."""
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models import pi0_config

    _model.IMAGE_KEYS = keys
    original = _model.preprocess_observation.__wrapped__ if hasattr(_model.preprocess_observation, "__wrapped__")\
        else _model.preprocess_observation

    @functools.wraps(original)
    def preprocess(rng, observation, *, train=False, image_keys=None, image_resolution=_model.IMAGE_RESOLUTION):
        return original(rng, observation, train=train, image_keys=keys, image_resolution=image_resolution)

    _model.preprocess_observation = preprocess

    def inputs_spec(self, *, batch_size: int = 1):
        from openpi.shared import array_typing as at
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        with at.disable_typechecking():
            obs = _model.Observation(
                images={k: image_spec for k in keys}, image_masks={k: mask_spec for k in keys},
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        return obs, jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

    pi0_config.Pi0Config.inputs_spec = inputs_spec


def install_instr_pool(pool: int, stopgrad: bool = False) -> None:
    """Average-pool the SigLIP tokens of instruction frames (16x16 grid -> 16/pool squared); the live front image
    keeps all 256 tokens. stopgrad: no gradient into SigLIP through instruction frames (the live image still trains
    it). pool=1 and stopgrad=False leave the model unchanged."""
    if pool == 1 and not stopgrad:
        return
    import einops
    import jax
    import jax.numpy as jnp
    from openpi.models import pi0

    def embed_prefix(self, obs):
        input_mask, ar_mask, tokens = [], [], []
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            if name.startswith("instr_") and stopgrad:
                image_tokens = jax.lax.stop_gradient(image_tokens)
            if name.startswith("instr_") and pool > 1:
                b, n, d = image_tokens.shape
                side = int(round(n ** 0.5))
                grid = image_tokens.reshape(b, side // pool, pool, side // pool, pool, d)
                image_tokens = grid.mean(axis=(2, 4)).reshape(b, -1, d)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]
        if obs.tokenized_prompt is not None:
            tokens.append(self.PaliGemma.llm(obs.tokenized_prompt, method="embed"))
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * obs.tokenized_prompt.shape[1]
        return jnp.concatenate(tokens, axis=1), jnp.concatenate(input_mask, axis=1), jnp.array(ar_mask)

    pi0.Pi0.embed_prefix = embed_prefix


def train_config(a):
    from openpi.models import pi0_config
    from openpi.training import config as C
    from openpi.training import optimizer as _optimizer
    from openpi.training import weight_loaders
    from openpi import transforms as _transforms

    cond, k = a.cond, a.frames
    inputs, outputs = VifInputs(cond, k), VifOutputs()

    @dataclasses.dataclass(frozen=True)
    class VifDataConfig(C.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            return dataclasses.replace(
                self.create_base_config(assets_dirs, model_config),
                data_transforms=_transforms.Group(inputs=[inputs], outputs=[outputs]),
                model_transforms=C.ModelTransformFactory()(model_config),
            )

    variant = {"paligemma_variant": "dummy", "action_expert_variant": "dummy"} if a.variant == "dummy" else {}
    model = pi0_config.Pi0Config(pi05=True, action_horizon=a.horizon, discrete_state_input=False,
                                 max_token_len=a.max_tokens, **variant)
    # dummy: a tiny random-weight model for smoke tests only; it learns nothing useful
    weights = weight_loaders.NoOpWeightLoader() if a.variant == "dummy" else weight_loaders.CheckpointWeightLoader(a.base)
    return C.TrainConfig(
        name=f"vif_{cond}", exp_name=a.exp, project_name="vif_pi05",
        model=model,
        data=VifDataConfig(repo_id=f"vif:{a.data}", assets=C.AssetsConfig(assets_dir=a.assets, asset_id="vif"),
                           base_config=C.DataConfig(prompt_from_task=False)),
        batch_size=a.batch,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=a.warmup, peak_lr=a.lr,
                                                   decay_steps=a.decay_steps or 1_000_000,
                                                   decay_lr=a.decay_lr if a.decay_lr is not None else a.lr),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weights,
        num_train_steps=a.steps, save_interval=a.save_every, keep_period=a.keep_every, log_interval=50,
        num_workers=a.workers, checkpoint_base_dir=a.ckpt_dir, assets_base_dir=a.assets,
        fsdp_devices=a.fsdp, wandb_enabled=False, overwrite=a.overwrite, resume=a.resume, seed=a.seed,
    )


def install_dataset(cond: str, k: int) -> None:
    from openpi.training import data_loader as D

    original = D.create_torch_dataset

    def create(data_config, action_horizon, model_config):
        if data_config.repo_id and data_config.repo_id.startswith("vif:"):
            return VifDataset(data_config.repo_id[4:], action_horizon, cond, k)
        return original(data_config, action_horizon, model_config)

    D.create_torch_dataset = create


def cmd_stats(a):
    from openpi.shared import normalize

    root = pathlib.Path(a.data)
    state, action = np.load(root / "state.npy"), np.load(root / "action.npy")

    def stats(x):
        return normalize.NormStats(mean=x.mean(0), std=x.std(0), q01=np.quantile(x, 0.01, axis=0),
                                   q99=np.quantile(x, 0.99, axis=0))

    normalize.save(pathlib.Path(a.assets) / "vif", {"state": stats(state), "actions": stats(action)})
    for name, x in (("state", state), ("actions", action)):
        s = stats(x)
        print(name, "q01", np.round(s.q01, 5).tolist(), "\n", name, "q99", np.round(s.q99, 5).tolist())


def _openpi_root() -> pathlib.Path:
    """The openpi checkout that provides the installed package (src layout: <root>/src/openpi)."""
    import openpi
    root = pathlib.Path(openpi.__file__).resolve().parents[2]
    if not (root / "scripts/train.py").is_file():
        raise SystemExit(f"cannot find openpi's scripts/train.py under {root}; pass --openpi <checkout>")
    return root


def cmd_train(a):
    install_image_keys(image_keys(a.cond, a.frames))
    install_instr_pool(a.pool, a.instr_stopgrad)
    install_dataset(a.cond, a.frames)
    import importlib.util
    openpi_root = pathlib.Path(a.openpi) if a.openpi else _openpi_root()
    spec = importlib.util.spec_from_file_location("openpi_train", openpi_root / "scripts/train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    train.main(train_config(a))


def cmd_serve(a):
    install_image_keys(image_keys(a.cond, a.frames))
    install_instr_pool(a.pool, a.instr_stopgrad)
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    cfg = train_config(a)
    policy = policy_config.create_trained_policy(cfg, a.ckpt)
    # Compile before listening: a first call takes about a minute, and clients that connect meanwhile time out.
    warm = {"image": np.zeros((224, 224, 3), np.uint8), "state": np.zeros(24, np.float32),
            "prompt": "warm-up" if a.cond == "text" else NEUTRAL}
    if a.cond == "video":
        warm["instr"] = np.zeros((a.frames, 224, 224, 3), np.uint8)
    for _ in range(2):
        policy.infer(warm)
    meta = {"cond": a.cond, "frames": a.frames, "pool": a.pool, "instr_stopgrad": a.instr_stopgrad,
            "horizon": a.horizon, "variant": a.variant, "ckpt": str(a.ckpt)}
    logging.info("serving %s", meta)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=a.port, metadata=meta).serve_forever()


def main():
    logging.basicConfig(level=logging.INFO, force=True)
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["stats", "train", "serve"])
    p.add_argument("--data", required=True)
    p.add_argument("--assets", required=True)
    p.add_argument("--cond", choices=["text", "video"], default="text")
    p.add_argument("--frames", type=int, default=8, help="video: instruction frames per sample (uniform, both ends)")
    p.add_argument("--pool", type=int, default=2, help="video: average-pool instruction-frame tokens by this factor per side")
    p.add_argument("--instr-stopgrad", action=argparse.BooleanOptionalAction, default=True,
                   help="video: no vision gradient through instruction frames")
    p.add_argument("--horizon", type=int, default=10, help="actions predicted per call")
    p.add_argument("--max-tokens", type=int, default=None, help="prompt tokens (default 64 text, 32 video)")
    p.add_argument("--variant", choices=["full", "dummy"], default="full", help="dummy: tiny random model for smoke tests")
    p.add_argument("--exp", default="run")
    p.add_argument("--steps", type=int, default=9_000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--decay-steps", type=int, default=None)
    p.add_argument("--decay-lr", type=float, default=None)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--keep-every", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fsdp", type=int, default=1, help="devices per FSDP group; full fine-tuning needs 2 x 80 GB")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base", default="gs://openpi-assets/checkpoints/pi05_base/params")
    p.add_argument("--ckpt-dir", default="./checkpoints")
    p.add_argument("--openpi", default=None, help="openpi checkout (default: the one the package was installed from)")
    p.add_argument("--ckpt", default=None, help="serve: a checkpoint step directory")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.max_tokens is None:
        a.max_tokens = 64 if a.cond == "text" else 32
    if a.cond == "text":
        a.pool, a.instr_stopgrad = 1, False
    {"stats": cmd_stats, "train": cmd_train, "serve": cmd_serve}[a.cmd](a)


if __name__ == "__main__":
    main()

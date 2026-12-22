# Third-party notices

The RoboVIF benchmark code is MIT ([LICENSE](LICENSE)) and the data created by the project is CC BY 4.0
([LICENSE-DATA.md](LICENSE-DATA.md)). Copyright (c) 2026 RoboVIF Contributors. The following components come from third
parties and keep their own terms.

## Vendored code

| What | Where | License |
|---|---|---|
| MuJoCo 3.3.2 box collider, with the face-distance correction from MuJoCo 3.4.0 | `vifbench/families/block_build/native_box/engine/` | Apache-2.0, [native_box/LICENSE](vifbench/families/block_build/native_box/LICENSE); provenance in [native_box/README.md](vifbench/families/block_build/native_box/README.md) |

## Installed runtime dependencies (not redistributed in git)

The full list of pinned packages is `env/requirements-bench.lock`. Key dependency notices:

- **MuJoCo 3.3.2**: Apache-2.0 (includes its own `LICENSES_THIRD_PARTY.md` and engine bitmap font data).
- **robosuite 1.5.2**: MIT license (with an appended notice regarding Apache-2.0 MuJoCo-derived portions). The Franka
  Panda arm, PandaGripper, RethinkMount, and TableArena XML/mesh assets are consumed from the installed `robosuite`
  package rather than redistributed in this repository.
- **FFmpeg / `imageio-ffmpeg`**: `imageio` and `imageio-ffmpeg` are BSD-2-Clause wrapper packages, while the static
  FFmpeg binary bundled inside `imageio-ffmpeg` (and system `ffmpeg` in `env/Dockerfile`) is built with `--enable-gpl`
  and `--enable-version3` under **GPLv3 or later** (see https://ffmpeg.org/legal.html). Neither FFmpeg binary is
  redistributed in this git repository; if you publish or redistribute a built Docker image, preserve `/usr/share/doc/`
  copyright notices and satisfy GPLv3 source-offer obligations for included GPL packages.
- **Pillow, NumPy, PyOpenGL, OSMesa**: installed from PyPI/system packages under their respective licenses (Pillow
  MIT-CMU, whose default-font path embeds Aileron Regular declared "No Rights Reserved"; NumPy BSD; PyOpenGL BSD;
  Mesa/OSMesa MIT/per-file terms in `/usr/share/doc/libosmesa6/copyright`).

## Optional baseline model weights (`baselines/pi05_openpi/`)

- **openpi** (`Physical-Intelligence/openpi`): Apache-2.0.
- **PaliGemma / Gemma base weights & tokenizer**: `baselines/pi05_openpi/` downloads
  `gs://openpi-assets/checkpoints/pi05_base/params` and `gs://big_vision/paligemma_tokenizer.model` on first use.
  PaliGemma/Gemma weights and tokenizer are governed by **Google's Gemma Terms of Use** (not MIT or Apache-2.0); users
  must review and accept those terms before downloading or using the weights.

## 3D models

Third-party 3D models are sourced from Sketchfab under CC BY terms (see [LICENSES/CC-BY-4.0.txt](LICENSES/CC-BY-4.0.txt))
and converted to simulator meshes. For `assets/backdrop_props/`, the 39 background models carry raw Objathor `by`
license declarations normalized to CC BY with creator names and Sketchfab source URIs preserved in
[assets/backdrop_props/ASSETS.md](assets/backdrop_props/ASSETS.md) (verify version-specific upstream CC BY 3.0/4.0
records when redistributing independently). Each model's author, source URL, and license are listed beside it:

| Collection | Use | Attribution |
|---|---|---|
| `assets/objects/` | everyday objects that the robot handles (Organize and others) | [assets/objects/ASSETS.md](assets/objects/ASSETS.md) and one `ASSETS.md` per model |
| `assets/backdrop_props/` | room backdrop props in the background, visual only (39 Sketchfab models via Objathor `by` attribution) | [assets/backdrop_props/ASSETS.md](assets/backdrop_props/ASSETS.md) |
| `assets/human_arm/` | right-arm mesh & rig derived from MakeHuman / MPFB2 (`arm_right.npz`) for human-hand (`a2h_human`) pointer/demonstration videos | CC0 1.0 Universal; [assets/human_arm/LICENSE.md](assets/human_arm/LICENSE.md), [assets/human_arm/README.md](assets/human_arm/README.md), and [assets/human_arm/provenance.json](assets/human_arm/provenance.json) |

## Project-created content

The coloring pictures (`vifbench/families/coloring/assets/`), the paper-cut motifs
(`vifbench/families/paper_cut/assets/chuanghua_masks.npz`), the toys, blocks, cars, rune stones and other
procedurally generated objects were made for this benchmark and are covered by the project's licenses. The paper-cut
character motif was drawn once from a CJK system font (Noto Serif CJK, SIL Open Font License 1.1); no font file is
included.

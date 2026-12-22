# human_arm: right arm for the a2h (human-hand) demonstrator

`arm_right.npz` is the right arm (shoulder cut to finger tips) of the
MakeHuman hm08 base mesh as shipped with MPFB2, skinned to the 24 right-arm
bones of MPFB2's `default` rig. It is consumed by `vifbench/envs/human_hand.py`
and rendered as a visual-only MuJoCo `<skin>`.

## Licence

CC0 1.0 Universal (public-domain dedication), inherited from the MPFB2 assets;
full text in `LICENSE.md`. MPFB2's `LICENSE.md` (section D) states that the
MakeHuman team "makes no claim whatsoever over output such as exports to files
... renderings ... screenshots", so both this derived mesh and every video
rendered from it can be redistributed without conditions. Attribution is not
required; we give it anyway: MakeHuman / MPFB2, makehumancommunity.org.

## Provenance

| item | value |
|---|---|
| source | https://github.com/makehumancommunity/mpfb2 |
| commit | `afb9f530a7c2741dedb8df0ebae2e0b183caec21` (2026-09-29) |
| `src/mpfb/data/3dobjs/base.obj` | sha256 `8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c` |
| `src/mpfb/data/rigs/standard/rig.default.json` | sha256 `8b949de35c2dd70dbb5094e57a8586c3b9a9f650775a293212581a8f67be6797` |
| `src/mpfb/data/rigs/standard/weights.default.json` | sha256 `154b866774a8c2b055a8e86419f22a87b76c60440fdcb70bcb78345f00924e89` |
| `src/mpfb/data/mesh_metadata/basemesh_vertex_groups.json` | sha256 `8cb1417bc55ae5ec8aa99f90734e81ed5fbb556511ff6a2c00e0534b70911444` |
| `LICENSE.md` / `LICENSE.ASSETS.md` | sha256 `5cefb606…ce04d` / `f6089cba…6d2c` |
| output `arm_right.npz` | see `provenance.json` (`output_sha256`) |

Rebuild (verifies the input hashes, then writes the npz and `provenance.json`):

```bash
for p in src/mpfb/data/3dobjs/base.obj src/mpfb/data/rigs/standard/rig.default.json \
         src/mpfb/data/rigs/standard/weights.default.json \
         src/mpfb/data/mesh_metadata/basemesh_vertex_groups.json; do
  gh api -H "Accept: application/vnd.github.raw" \
    "repos/makehumancommunity/mpfb2/contents/$p?ref=afb9f530a7c2741dedb8df0ebae2e0b183caec21" > src/$(basename $p)
done
python scripts/build_human_arm_asset.py --source src --out assets/human_arm
```

## What the build changes relative to the source

1. Coordinates: MakeHuman decimetres, y-up -> metres, z-up (MPFB2's Blender
   frame, figure facing -y).
2. Selection: body vertices whose skin weight is at least half on the right
   arm chain; residual shoulder/torso weight is folded onto `upperarm01.R`;
   top four influences per vertex.
3. One Catmull-Clark subdivision step (positions and weights), 8453 vertices,
   16840 triangles.
4. Segment lengths: the raw hm08 arm is short for its 0.177 m hand
   (shoulder-elbow 0.228 m, elbow-wrist 0.226 m). The upper arm is lengthened
   x1.25 and the forearm x1.10 along their rest axes by skin-weighted
   displacement; the hand is unchanged.

No texture is used; the skin is a single material (`human_hand.SKIN_RGBA`).

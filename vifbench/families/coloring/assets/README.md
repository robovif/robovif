Approved design round-three assets, exported from the design prototype. `catalog.json` preserves source-order region IDs, all 48
exact sRGB shades, and all twelve recipes. Each 1200 × 1200 region PNG is an
integer label image (0 = outline/background; 1–6 = source-order region).
The line PNG is the original charcoal stroke mask. Nested regions are cut out
before labeling; decorative detail strokes remain unselectable.

The export uses `common.pictures()` and `art.artwork()` in the design code,
without geometric changes. Production fill colours the complete labeled
interior, preserving every outline pixel. Neither missions nor target shades
are embedded in these assets.

The seven SVGs are the unchanged editable 330 mm originals from that commit.

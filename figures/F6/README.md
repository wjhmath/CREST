# Figure 6 — Aorta single-cell proteomics

`reproduced.pdf` independently redraws six panels using the original v14 plotting code. The workflow checks the v13 manifest and its file hashes before loading frozen coordinates, marker statistics for 21 clusters, heatmaps, observed protein values, and saved paired effects. The figure retains 232 heatmap cell positions and 54 batch effects that meet the display criteria. The report checks 398 text elements and records zero beyond the expected bounds.

The renderer uses the original 600 dpi setting and Liberation Sans. Matplotlib exports with the saved PDF creation time and Asia/Shanghai time zone. The output is byte-identical to the final PDF, with SHA-256 `c08282571893a1b8d0c9041e98eb86748c53bb1177ab26217b6aed8b5422418e`. Page dimensions, content streams, and image digests agree. All 984,244 pixels compared at 144 dpi match. `verification.json` records the file and image checks.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify F6` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/F6.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

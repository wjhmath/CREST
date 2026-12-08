# Figure 6 — Aorta single-cell proteomics

`reproduced.pdf` independently redraws six panels using the original v14 plotting code. The workflow checks the v13 manifest and its file hashes before loading frozen coordinates, marker statistics for 21 clusters, heatmaps, observed protein values, and saved paired effects. The figure retains 232 heatmap cell positions and 54 batch effects that meet the display criteria. The report checks 398 text elements and records zero beyond the expected bounds.

The renderer uses the original 600 dpi setting and Liberation Sans. Matplotlib exports with the saved PDF creation time and Asia/Shanghai time zone. The output is byte-identical to the final PDF, with SHA-256 `c08282571893a1b8d0c9041e98eb86748c53bb1177ab26217b6aed8b5422418e`. Page dimensions, content streams, and image digests agree. All 984,244 pixels compared at 144 dpi match. `verification.json` records the file and image checks.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify F6` to launch the [renderer](../renderers/figure_06_proteomics.py).
The new run contains `F6/reproduced.pdf` and records 1 checked page in `validation.json`.
The renderer saves its native PDF at `F6/terminal_run/figures/Marfan_Aorta/layout_v14/run_05b58639e713/Figure6_Fig45style_v14.pdf`.
Use `./crest show F6` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/F6.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

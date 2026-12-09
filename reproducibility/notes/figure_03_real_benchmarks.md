# Figure 3 — Real-data benchmark and retina UMAP

`reproduced.pdf` uses the historical v11 vector layout and the November 28 source workbook to redraw panel a. It contains 11 × 8 method summary positions and 20 × 11 heatmap positions. Detection scores use cells with reference labels. Missing entries have blank marks, and the metric is labeled κ. Panel b uses the saved v12 twelve-panel background that matched the manuscript's lower half pixel for pixel at 72 dpi. The renderer uses the same workbook values and saved coordinates for the two versions.

The independent version in `independent.pdf` and `panel_b_independent.pdf` reads the same 41,582 cells and frozen UMAP coordinates. It shows the reference, eight methods with saved predictions, and background coordinates for three other methods. All 32 TP, FP, FN, and TN values matched the archived prediction records. The independently reconstructed layout, point sizes, and legends differ visually in some details. `stage03_numeric.json` records per-method checks, and `comparison.json` records the full-page and panel b image comparisons.

`verify_vector.py` checks 88 score locations and 220 heatmap positions in the manuscript and reproduced PDFs. It identifies 79 positive bar widths consistent with the workbook, eight missing positions, and one negative-value mark. `vector_checks.tsv` stores the per-object measurements.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify F3` to launch the [renderer](../renderers/figure_03_real_benchmarks.py).
The new run contains `F3/reproduced.pdf` and records 1 checked page in `validation.json`.
Use `./crest show F3` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/F3.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

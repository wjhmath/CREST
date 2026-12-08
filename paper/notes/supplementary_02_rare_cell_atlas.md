# Supplementary Figure S2 — Seven-page rare-population recall atlas

`reproduced.pdf` redraws seven pages with the historical atlas layout. It matches 347 rare reference populations to 11 methods using the manuscript worksheet. All 3,817 frozen matrix positions match, including 2,917 numerical values and 900 existing missing entries. In the final manuscript, T0166 is labeled Macrophage in UUO kidney. Saved matrices drive the redraws and the manuscript PDF provides the reference for visual checks and label placement.

`stage03_numeric.json` records the row count, missing entries, and historical label correction. `comparison.json` records each page's dimensions, text frequencies, vector objects, and pixel comparisons. Font availability and rendering backend can affect text rasterization. The original manuscript fingerprint is recorded separately.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify S2` to launch the [renderer](../renderers/supplementary_02_rare_cell_atlas.py).
The new run contains `S2/reproduced.pdf` and records 7 checked pages in `validation.json`.
Use `./crest show S2` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/S2.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

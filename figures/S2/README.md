# Supplementary Figure S2 — Seven-page rare-population recall atlas

`reproduced.pdf` redraws seven pages with the historical atlas layout. It matches 347 rare reference populations to 11 methods using the manuscript worksheet. All 3,817 frozen matrix positions match, including 2,917 numerical values and 900 existing missing entries. In the final manuscript, T0166 is labeled Macrophage in UUO kidney. Saved matrices drive the redraws and the manuscript PDF provides the reference for visual checks and label placement.

`stage03_numeric.json` records the row count, missing entries, and historical label correction. `comparison.json` records each page's dimensions, text frequencies, vector objects, and pixel comparisons. Font availability and rendering backend can affect text rasterization. The original manuscript fingerprint is recorded separately.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify S2` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/S2.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

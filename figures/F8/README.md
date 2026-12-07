# Figure 8 — Melanoma clone recovery

The replay executes the v22 input checks and rendering functions using saved inputs. The verified source `scripts/figure8_v22_dense.py` has SHA-256 `daae8166e4466d4d98bb2f2a139668bea84d0c832b69ea0309393e97f5d1d56c`. The workflow verifies 15 inputs against the historical `INPUT_SHA256.json` before loading them. Versions v18/v19 supply the frozen coordinates, markers, and effects, v20 supplies the clone order, and v21 supplies the saved baseline and endpoint program scores. The enlarged views of marker genes read the existing expression matrix.

| Panel | Replay and check |
|---|---|
| a | Saved coordinates and frozen clusters for 7,226 baseline cells. C11, C12, and C13 contain 355, 188, and 181 cells, respectively. |
| b, c | Six programs across 16 clusters and 18 genes across 16 clusters. Detection and expression colors follow the v22 rules. |
| d | Frozen order of 816 clones in four groups of 575, 153, 60, and 28. State, program, RNA, and 4,896 treatment recovery marks use the same order. |
| e, f | 21 saved recovery effects with intervals and 108 comparisons of baseline, endpoint, and differences. Endpoint values use clones with measured recovery under the corresponding treatment. |

Four labels use the American spellings in the final manuscript. The vertical “Program z” label in panel d follows the manuscript position. The reproduced and manuscript PDFs are pixel-identical at MuPDF 144 dpi and 288 dpi and at Poppler 144 dpi. All 17 raster-object fingerprints agree. The independently rendered PDF and manuscript fingerprints are recorded in `qa.json`.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify F8` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/F8.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

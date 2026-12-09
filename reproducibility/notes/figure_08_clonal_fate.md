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

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify F8` to launch the [renderer](../renderers/figure_08_clonal_fate.py).
The new run contains `F8/F8.pdf` and records 1 checked page in `validation.json`.
Use `./crest show F8` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/F8.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

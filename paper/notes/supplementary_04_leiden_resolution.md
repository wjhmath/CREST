# Supplementary Figure S4 — Leiden resolution on a shared fusion embedding

`S4.pdf` and `S4.svg` redraw the eight panels from 270 frozen scores. The program aligns the saved and manuscript workbook records by dataset, replicate, method, and resolution. It averages three replicates within each dataset before averaging the ten datasets equally. Panels a–g show F1, Precision, MCC, FP, NMI, ARI, and Recall. Panel d uses thousands of cells and shows the overall curve. Panel h selects the single resolution that maximizes detection F1 for each dataset.

`geometry.json` checks 84 objects, comprising seven overall curves, 60 dataset curves, seven consensus baselines, and ten best-resolution points. The maximum coordinate difference is less than 0.00012 PDF points. A separate full-page comparison records pixel differences with two PDF engines. The two-panel and six-panel scripts document earlier layouts. The renderer is the eight-panel entry and identifies the frozen CSV and manuscript PDF used for data and layout.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify S4` to launch the [renderer](../renderers/supplementary_04_leiden_resolution.py).
The new run contains `S4/S4.pdf` and records 1 checked page in `validation.json`.
Use `./crest show S4` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/S4.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

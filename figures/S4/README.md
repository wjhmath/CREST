# Supplementary Figure S4 — Leiden resolution on a shared fusion embedding

`S4.pdf` and `S4.svg` redraw the eight panels from 270 frozen scores. The program aligns the saved and manuscript workbook records by dataset, replicate, method, and resolution. It averages three replicates within each dataset before averaging the ten datasets equally. Panels a–g show F1, Precision, MCC, FP, NMI, ARI, and Recall. Panel d uses thousands of cells and shows the overall curve. Panel h selects the single resolution that maximizes detection F1 for each dataset.

`geometry.json` checks 84 objects, comprising seven overall curves, 60 dataset curves, seven consensus baselines, and ten best-resolution points. The maximum coordinate difference is less than 0.00012 PDF points. A separate full-page comparison records pixel differences with two PDF engines. The two-panel and six-panel scripts document earlier layouts. `rebuild.py` is the eight-panel entry and identifies the frozen CSV and manuscript PDF used for data and layout.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify S4` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/S4.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

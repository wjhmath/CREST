# Figure 4 — Human pancreas

`reproduced.pdf` redraws the eight panels with the v5 reader and v84 renderer, using frozen v3 coordinates, expression matrices, and marker-gene columns. The beta-cell programs, differential expression, pathways, and leave-one-out results use frozen v4 statistics. The program checks cell identifiers, the R3/R12 correspondence, matrix order, and the v3 plotting code fingerprint. It retains eight pathways and 24 representative genes. The model outputs, coordinates, and differential expression results were saved during the original analysis.

The final panel c labels are CREST and Unselected cells. Panel g uses OXPHOS (GO) and OXPHOS (Hallmark). The redraw matches the November 28 manuscript in page size, extracted text lines, and embedded-image content hashes. At 144 dpi, 364 of 938,299 pixels differ. All differences fall within the labels Unselected cells (30 pixels) and OXPHOS (Hallmark) (334 pixels). The two PDF files have different byte hashes.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify F4` to launch the [renderer](../renderers/figure_04_pancreas.py).
The new run contains `F4/reproduced.pdf` and records 1 checked page in `validation.json`.
The renderer saves its native PDF at `F4/terminal_run/figures/Figure4_Pancreas_AH_v82.pdf`.
Use `./crest show F4` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/F4.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

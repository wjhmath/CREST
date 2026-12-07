# Figure 4 — Human pancreas

`reproduced.pdf` redraws the eight panels with the v5 reader and v84 renderer, using frozen v3 coordinates, expression matrices, and marker-gene columns. The beta-cell programs, differential expression, pathways, and leave-one-out results use frozen v4 statistics. The program checks cell identifiers, the R3/R12 correspondence, matrix order, and the v3 plotting code fingerprint. It retains eight pathways and 24 representative genes. The model outputs, coordinates, and differential expression results were saved during the original analysis.

The final panel c labels are CREST and Unselected cells. Panel g uses OXPHOS (GO) and OXPHOS (Hallmark). The redraw matches the November 28 manuscript in page size, extracted text lines, and embedded-image content hashes. At 144 dpi, 364 of 938,299 pixels differ. All differences fall within the labels Unselected cells (30 pixels) and OXPHOS (Hallmark) (334 pixels). The two PDF files have different byte hashes.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify F4` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/F4.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

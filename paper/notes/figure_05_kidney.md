# Figure 5 — Kidney injury, external RNA, and Xenium projection

`reproduced.pdf` redraws all seven panels through the historical v7 entry and its frozen v3, v4, and v8 inputs. It uses six sections, 50,175 saved t-SNE coordinates for nuclei, marker expression, discovery and validation cohort library fractions, frozen Day14R calibration, and Day14L/R neighborhood statistics. The program verifies the SHA-256 fingerprints of the 30 v7 inputs and three reader files, including the v3 renderer and v4 coordinates. The reproduced 30-item input manifest is byte-identical to the original.

Panel c uses the 24 mouse gene names from the final manuscript. Panel g uses the spelling “neighborhood.” Extracted text lines and page dimensions match the manuscript. The PDF and SVG contain vector graphics, the PDF has zero raster objects, and the SVG contains 174 editable text elements. At 144 dpi, 548 of 1,493,723 pixels differ, all within the panel c marker-gene labels. The mean absolute difference across channels is 0.01073/255. The two PDF files have different byte hashes.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify F5` to launch the [renderer](../renderers/figure_05_kidney.py).
The new run contains `F5/reproduced.pdf` and records 1 checked page in `validation.json`.
The renderer saves its native PDF at `F5/terminal_run/figures/Figure5_F_ENLARGED_tSNE.pdf`.
Use `./crest show F5` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/F5.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

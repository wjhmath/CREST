# Figure 5 — Kidney injury, external RNA, and Xenium projection

`reproduced.pdf` redraws all seven panels through the historical v7 entry and its frozen v3, v4, and v8 inputs. It uses six sections, 50,175 saved t-SNE coordinates for nuclei, marker expression, discovery and validation cohort library fractions, frozen Day14R calibration, and Day14L/R neighborhood statistics. The program verifies the SHA-256 fingerprints of the 30 v7 inputs and three reader files, including the v3 renderer and v4 coordinates. The reproduced 30-item input manifest is byte-identical to the original.

Panel c uses the 24 mouse gene names from the final manuscript. Panel g uses the spelling “neighborhood.” Extracted text lines and page dimensions match the manuscript. The PDF and SVG contain vector graphics, the PDF has zero raster objects, and the SVG contains 174 editable text elements. At 144 dpi, 548 of 1,493,723 pixels differ, all within the panel c marker-gene labels. The mean absolute difference across channels is 0.01073/255. The two PDF files have different byte hashes.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify F5` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/F5.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

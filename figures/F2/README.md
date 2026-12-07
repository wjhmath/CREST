# Figure 2 — Six-scenario simulation benchmark

`reproduced.pdf` redraws the complete figure. The `render.py` entry uses the historical v5 layout and the November 28 manuscript workbook. Panels a and c read 660 frozen detection records. Panel b aggregates means and sample SEM from 330 per-type records. Panel d uses 420 partitions and their corresponding detection results. The final workbook applies the empty-prediction rule to six CellSIUS per-type values for `dataset_006` and `dataset_007`, giving zero scores. The black outlines in panel d are added after the independent redraw.

`rendered_bars.tsv` records the geometry check of 66 bars in panel a, 33 bars in panel b, and 99 SEM error bars. Values recovered from the vector geometry using the zero and one axis marks differed by less than 10⁻⁶. `comparison.json` reports page dimensions, text counts, and 72 and 144 dpi pixel comparisons with the manuscript figure.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify F2` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/F2.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

# Figure 2 — Six-scenario simulation benchmark

`reproduced.pdf` redraws the complete figure. The renderer uses the historical v5 layout and the November 28 manuscript workbook. Panels a and c read 660 frozen detection records. Panel b aggregates means and sample SEM from 330 per-type records. Panel d uses 420 partitions and their corresponding detection results. The final workbook applies the empty-prediction rule to six CellSIUS per-type values for `dataset_006` and `dataset_007`, giving zero scores. The black outlines in panel d are added after the independent redraw.

`rendered_bars.tsv` records the geometry check of 66 bars in panel a, 33 bars in panel b, and 99 SEM error bars. Values recovered from the vector geometry using the zero and one axis marks differed by less than 10⁻⁶. `comparison.json` reports page dimensions, text counts, and 72 and 144 dpi pixel comparisons with the manuscript figure.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify F2` to launch the [renderer](../renderers/figure_02_simulation.py).
The new run contains `F2/reproduced.pdf` and records 1 checked page in `validation.json`.
Use `./crest show F2` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/F2.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

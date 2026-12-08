# Supplementary Figure S1 — Detection and partitioning in real datasets

`reproduced.pdf` redraws all seven panels from the Supp. Fig. 1a–g worksheets while preserving the historical layout. Panels a–d each show 189 available dataset–method combinations and indicate the sample size for each method. Panel e shows 169 comparisons paired within datasets, with the comparator value minus CREST. Panels f and g each use 70 saved partitions. Center points are dataset-weighted means with equal weight per dataset, and line segments show the interquartile range. All means, quartiles, and sample sizes are recomputed and checked from the saved per-run inputs.

`stage03_numeric.json` records sample coverage for the seven panels. `comparison.json` records manuscript word counts, vector objects, and pixel differences. Small pixel differences reflect the available Liberation Sans fonts and Matplotlib version.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify S1` to launch the [renderer](../renderers/supplementary_01_real_benchmarks.py).
The new run contains `S1/reproduced.pdf` and records 1 checked page in `validation.json`.
Use `./crest show S1` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/S1.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

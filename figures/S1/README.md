# Supplementary Figure S1 — Detection and partitioning in real datasets

`reproduced.pdf` redraws all seven panels from the Supp. Fig. 1a–g worksheets while preserving the historical layout. Panels a–d each show 189 available dataset–method combinations and indicate the sample size for each method. Panel e shows 169 comparisons paired within datasets, with the comparator value minus CREST. Panels f and g each use 70 saved partitions. Center points are dataset-weighted means with equal weight per dataset, and line segments show the interquartile range. All means, quartiles, and sample sizes are recomputed and checked from the saved per-run inputs.

`stage03_numeric.json` records sample coverage for the seven panels. `comparison.json` records manuscript word counts, vector objects, and pixel differences. Small pixel differences reflect the available Liberation Sans fonts and Matplotlib version.

## Verify this figure

Configure the data and runtime as described in the [main README](../../README.md),
then run `./crest verify S1` from the repository root. See the
[frozen input manifest](../../config/frozen_inputs.tsv) for the file fingerprints and
[the accepted PDF](../../publication/figures/S1.pdf) for the archived redraw.
The detailed figure evidence is included in the
[verified reproduction bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

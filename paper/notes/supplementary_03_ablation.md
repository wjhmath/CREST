# Supplementary Figure S3 — Pruning and random-group mixing ablation

The November 28 manuscript has one panel and ten bars. The saved `plot_SF05_ablation.py` scoring and aggregation functions recalculate equal-weight differences across five datasets from the frozen `ALL_METRICS.csv` evaluation table. The table SHA-256 is `4490be9252a16b1bf64eb60e62d2c299d14f0db2f6e7dd87e52b6ffd729df8ff`. Each dataset has three seeds and three experiment arms, for a total of 45 records. The calculation aggregates within each dataset first and then averages the five dataset-level results equally. `bar_values.tsv` records all ten values.

The redraw follows the manuscript layout. F1, MCC, Precision, NMI, and ARI are shown as percentage-point differences between the full model and the ablation arm. Values recovered from the ten vector bar heights differ by at most 4.86 × 10⁻⁷ percentage points. `paper_10_bars.tsv` records the vector checks.

The page dimensions, lettering, and colors match the manuscript. At MuPDF 144 dpi, 1,248 of 383,136 pixels have a channel difference. The mean absolute channel difference is 0.00698/255 and the maximum is 12/255. The largest differences are at antialiased vector and glyph edges. The replay uses Matplotlib 3.9.4, while the manuscript records 3.10.8. `qa.json` records the comparison with the manuscript.

## Verify this figure

Set the data root, output root, and runtime as described in the [replay guide](../README.md).
Run `./crest verify S3` to launch the [renderer](../renderers/supplementary_03_ablation.py).
The new run contains `S3/S3.pdf` and records 1 checked page in `validation.json`.
Use `./crest show S3` for input paths, fingerprints, and the manuscript page index.
See the [source-data index](../source-data.md) for worksheet and frozen table mappings,
and the [accepted PDF](../reference/S3.pdf) for the redraw comparison target.
The [verification criteria](../README.md#reproduce-all-experimental-figures)
apply to this run. The [reference evidence](../reference/verification/) records
the original manuscript comparison.

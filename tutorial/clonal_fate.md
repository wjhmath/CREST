# Melanoma clone recovery

Compare saved recovery differences for three clone groups across six treatments using the [GSE279162](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279162) case from Figure 8.

## 1. Read the locked effect table

Follow the [CPU environment and archive setup](README.md). Open the [Notebook](clonal_fate.ipynb) or run from the checkout.

```bash
archive="/path/to/CREST_experimental_reproduction_20261208.tar.gz"
python -I -B tutorial/run_example.py clonal-fate --archive "$archive" --output outputs/tutorials/clonal-fate
```

The runner verifies `ALL_SIX_TREATMENT_EFFECTS.csv` against its [frozen SHA-256](../paper/manifests/frozen_inputs.tsv) and checks all 18 group-treatment pairs.

## 2. Read the differences and intervals

Open `plot.png`. Each panel compares one clone group (C11 only, C12 only or both) with the neither group. The points show saved differences in recovery, in percentage points. Horizontal lines show the saved bootstrap intervals, and the vertical zero line is the reference for no difference. These are the six-treatment estimates.

`summary.csv` contains the saved estimates and interval bounds, and `validation.json` records the input and output hashes. [Figure 8e](../paper/reference/F8.pdf) also includes a separate MAPK contrast. Use the [Figure 8 replay](../paper/notes/figure_08_clonal_fate.md) for the full figure and additional inputs.

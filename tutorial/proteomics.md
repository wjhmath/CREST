# Aorta single-cell proteomics

Compare protein detection and standardized expression across the 21 saved CREST cell clusters from Figure 6.

## 1. Read the locked marker table

Follow the [CPU environment and archive setup](README.md). Open the [Notebook](proteomics.ipynb) or run from the checkout.

```bash
archive="/path/to/CREST_experimental_reproduction_20261208.tar.gz"
python -I -B tutorial/run_example.py proteomics --archive "$archive" --output outputs/tutorials/proteomics
```

The runner verifies `B_ALL_CLUSTER_DOTS.csv` against its [frozen SHA-256](../paper/manifests/frozen_inputs.tsv) and checks that the 21 clusters and 20 displayed proteins give 420 unique pairs.

## 2. Read the dot plot

In `plot.png`, rows are cell clusters and columns are proteins. Dot size increases with the saved fraction of cells in which the protein was detected. Dot color encodes the saved mean observed protein z-score. Pairs without an observed mean are blank. The labels C15 and C20 are highlighted for comparison.

`summary.csv` reports the number of displayed proteins and their mean detection fraction for each cluster. `validation.json` records the input and output hashes. Compare the tutorial plot with [Figure 6b](../paper/reference/F6.pdf). The [Figure 6 replay](../paper/notes/figure_06_proteomics.md) covers the whole figure.

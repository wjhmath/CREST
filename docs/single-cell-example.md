# Human pancreas scRNA-seq

Inspect saved CREST calls in the [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133) pancreas dataset, then locate the R3 and R12 beta-cell groups on the saved t-SNE coordinates.

## 1. Choose a workflow

This worked case uses the frozen Figure 4 table. Follow the [CPU environment and archive setup](../tutorial/README.md). Open the [Notebook](../tutorial/pancreas.ipynb) in that environment, or run this from the checkout.

```bash
archive="/path/to/CREST_experimental_reproduction_20261208.tar.gz"
python -I -B tutorial/run_example.py pancreas --archive "$archive" --output outputs/tutorials/pancreas
```

## 2. Check the cell-level input

The runner verifies the [locked SHA-256](../paper/manifests/frozen_inputs.tsv) of `cell_coordinates_and_labels.csv.gz` before loading it. The source table gives a cell ID, a reference annotation, a saved CREST cluster and rare-cell flag, a display alias and two t-SNE coordinates for each of 8,569 cells.

## 3. Interpret the results

| Group | Cells | Reference beta cells | Saved rare calls |
| --- | ---: | ---: | ---: |
| All cells | 8,569 | 2,525 | 3,017 |
| R3 | 375 | 374 | 375 |
| R12 | 176 | 175 | 176 |
| Other cells | 8,018 | 1,976 | 2,466 |

Open `plot.png` for the all-cell overview and the beta-cell subset. The left panel colors saved rare calls and the right highlights R3 and R12 within reference beta cells. The 3,017 calls cover the full dataset. The R3 and R12 row counts describe two saved display groups. Use `summary.csv` for the counts and `validation.json` for the input and output hashes.

See [Figure 4](../paper/reference/F4.pdf) for the full pancreas analysis and the [Figure 4 replay](../paper/notes/figure_04_pancreas.md) for its inputs. The [real-data benchmark](../paper/notes/figure_03_real_benchmarks.md) includes the mouse retina case.

## Run CREST on your own counts

Use the [method installation](../README.md#install). In your H5AD, put unnormalized counts in `.X`, with cells in rows and genes in columns. Preserve the original cell IDs in `.obs_names` and gene IDs in `.var_names`. The CPU preflight checks that the file and metadata match the method's input contract.

```bash
input="/path/to/counts.h5ad"
python -m crest --check-input --input "$input"
```

To fit the model to that input on a CUDA GPU, run the command below. Use `cell_id_obs` to join the resulting `predicted_cluster` and `is_rare_pred` columns back to your observations.

```bash
python -m crest my_sample --input "$input" --output-dir results
head -n 5 results/my_sample/result.csv
```

The [method guide](method.md) describes optional reference labels, supported inputs and outputs.

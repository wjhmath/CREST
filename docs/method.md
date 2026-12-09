# Run CREST on a new dataset

The method takes a single-cell count matrix and returns cluster assignments and a rare-cell flag. Use the [repository README](../README.md) for the paper replay workflow with frozen predictions.

## Inputs

- Use an AnnData H5AD file with cells in rows and genes in columns. Put finite, nonnegative raw counts in `.X`. CREST selects genes, normalizes the selected counts, applies `log1p` and standardizes features during the method run. Dense and SciPy sparse count matrices are supported.
- Use stable cell IDs in `.obs_names` and unique gene IDs in `.var_names`. Each result row follows the original observation order.
- Reference cell types are optional. The method looks for `.obs['cell_type']`, `.obs['level1class']`, then `.obs['celltype']`. If none are present, it uses the first observation column containing `type` or `class` in its name. These labels are used for evaluation and result annotation. Without a reference column, `true_label` is `unknown`.
- Optional `.obs['is_rare']` values must be binary (`0` or `1`). They are used as reference labels for rare-cell metrics. When they are omitted and a cell-type column is available, the method treats reference groups with fewer than 5% of cells as rare for evaluation. The separate `--rare_threshold` option controls predicted rarity.
- An optional companion CSV can supply a second set of IDs. Beside `sample.h5ad`, the reader looks for `sample_labels.csv`, `sample_labels_full.csv`, `labels.csv`, then `labels_full.csv`. The first readable CSV must contain `cell_id` and one row per observation to be used. Keep its rows in AnnData observation order. Otherwise the method uses `.obs_names` for result IDs.

## Check an input

Follow the [environment guide](environment.md) to prepare Python. Set `CREST_ENV_PREFIX` to that environment and run from the repository root.

```bash
export PYTHONPATH="$PWD/src"
"$CREST_ENV_PREFIX/bin/python" -B -m crest --check-input --input "/path/to/sample.h5ad"
```

The check reads `.X` in backed mode and summarizes dimensions, reference labels and the source of result IDs. It scans the stored counts for invalid values and flags fractional counts for review. This is a read-only CPU check.

## Run the method

The method runs on CUDA device 0 within the visible NVIDIA GPU set. Use the GPU allocation of your job, or let the launcher select GPU 0 when no device is specified. Memory usage depends on the number of cells and genes, including dense arrays created during preprocessing.

```bash
"$CREST_ENV_PREFIX/bin/python" -B -m crest sample_run \
  --input "/path/to/sample.h5ad" \
  --output-dir "/path/to/method-results"
```

Use `python -B -m crest --help` to inspect the parameters. The path options also accept `--data_path` and `--save_dir`. The default output root is `save_dir` relative to the current directory. Results are written to `<output-dir>/<experiment>/`.

One recorded environment uses Python 3.9.23 on Linux x86_64, PyTorch 1.13.1+cu117 (CUDA build 11.7), and an NVIDIA RTX A6000 (49,140 MiB, driver 535.146.02). Relevant installed versions were Scanpy 1.10.3, AnnData 0.10.9, NumPy 1.24.4, SciPy 1.13.1, pandas 2.3.1, scikit-learn 1.6.1, scikit-misc 0.3.1, h5py 3.14.0, Munkres 1.1.4, igraph 0.10.4 and leidenalg 0.10.2.

## Run parameters

| Parameter | Default | Role |
| --- | --- | --- |
| `--phase1_epochs`, `--phase2_epochs` | 30, 30 | Epochs for Stage 1 and Stage 2 contrastive training |
| `--batch_size`, `--lr` | 256, 0.2 | Mini-batch size and initial learning rate |
| `--temperature`, `--tag_num` | 0.5, 50 | Contrastive temperature and number of random groups for Stage 2 mixing |
| `--seed`, `--num_workers` | 42, 0 | Random seed and data-loader worker count |
| `--n_hvg`, `--n_gini` | 2000, 0 | Requested highly variable and high-Gini gene counts |
| `--z_dim`, `--mask_prob` | 128, 0.3 | Embedding dimensions and feature masking probability |
| `--prune_percent`, `--random_prune_percent` | 0.75, 0 | Magnitude and random pruning fractions |
| `--rare_threshold` | 0.05 | Fraction threshold for predicted rarity |
| `--print_freq` | 10 | Stage 1 progress interval in batches |
| `--save_freq` | 30 | Accepted legacy argument; checkpoints are written at phase boundaries |
| `--output-dir` | `save_dir` | Output root for experiment directories |

Use the [recorded experiment settings](../paper/method-settings.md) to check
the values used for specific paper results.

## Outputs

| File | Contents |
|---|---|
| `result.csv`, `<experiment>_result.csv` | One row per cell with `cell_id`, `cell_id_obs`, `predicted_cluster`, `is_rare_pred`, `predicted_label` and `true_label`. `cell_id_obs` comes from AnnData. `predicted_label` mirrors the cluster assignment. |
| `predictions.npy`, `is_rare_pred.npy` | Cluster assignments and rare-cell flags in input order. |
| `embeddings_cl.npy`, `embeddings_fused.npy` | Contrastive and fused representations in input order. |
| `metrics.json` | Clustering metrics, applicable rare-cell evaluation metrics, counts and timings. Reference-based metrics are only interpretable when suitable reference labels are available. |
| `phase1.pt`, `phase2.pt` | Model checkpoints at the end of the two training phases. |
| `log.txt`, `runtime_log.json` | Run settings, progress and runtime summaries. |

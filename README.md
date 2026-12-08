# CREST

CREST identifies rare cell populations in single-cell RNA sequencing data. It takes an AnnData count matrix and returns a cluster assignment and a rare-cell call for each cell.

## Install

Use Linux x86-64, Python 3.9 and a CUDA-capable NVIDIA GPU for a full method run. Input preflight runs on CPU.

```bash
git clone https://github.com/wjhmath/CREST.git
cd CREST
conda create -n crest python=3.9 pip -y
conda activate crest
python -m pip install 'torch==1.13.1+cu117' --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r environment/method.txt
python -m pip install --no-deps .
python -m crest --help
```

## Run CREST on scRNA-seq counts

Set `input` to your H5AD file. Put raw, nonnegative counts in `.X`, with cells in rows and genes in columns. Use unique cell IDs in `.obs_names` and unique gene IDs in `.var_names`. Reference labels are optional.

```bash
input="/path/to/sample.h5ad"

# Check counts, dimensions and cell IDs on CPU.
python -m crest --check-input --input "$input"

# Fit CREST and write cell-level results on the allocated GPU.
python -m crest sample --input "$input" --output-dir results
```

Open `results/sample/result.csv`. The key columns are `cell_id_obs` (AnnData cell ID), `predicted_cluster` (cluster assignment) and `is_rare_pred` (rare-cell flag). See the [method guide](docs/method.md) for reference labels, parameters and other output files.

## Examples and paper figures

- [Single-cell RNA-seq tutorial](docs/single-cell-example.md) · inspect saved rare-cell calls and the R3/R12 beta-cell groups in human pancreas.
- [Paper reproduction](paper/README.md) · redraw and verify the 11 experimental figures from the frozen [release bundle](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).
- [All tutorials](tutorial/README.md) · human pancreas scRNA-seq, aorta single-cell proteomics, mouse brain Xenium, and melanoma clone recovery.

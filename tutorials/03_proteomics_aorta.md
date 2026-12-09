# Tutorial 3: Single-Cell Mass-Spectrometry Proteomics (Mouse Aortic Root)

This tutorial demonstrates how to run **CREST** on label-free single-cell mass-spectrometry proteomics data (wild-type and Marfan syndrome mouse aortic root, MassIVE `MSV000097486`; 3,475 cells and 2,421 quantified proteins; corresponding to **Figure 6** in the manuscript).

Under `modality="proteomics"`, CREST automatically performs log2 transformation of positive finite intensities, cell-wise median/MAD normalization, coverage and cross-cell MAD filtering, and standardized imputation prior to representation learning.

## 1. Importing packages and loading raw protein intensities

Load the single-cell proteomics matrix (`adata.X` containing raw protein intensities with missing entries encoded as 0 or NaN).

```python
import torch
import scanpy as sc
from crest import CREST

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
adata = sc.read_h5ad("./data/aorta_proteomics.h5ad")
print(adata)
```

## 2. Running CREST with proteomics preprocessing

Set `modality="proteomics"` to activate cell-wise median/MAD normalization and protein coverage filtering.

```python
model = CREST(
    adata,
    modality="proteomics",
    device=device,
    phase1_epochs=30,
    phase2_epochs=30,
    rare_threshold=0.05,
    seed=42,
    verbose=False,
)
adata = model.fit_predict()

summary = (
    adata.obs.groupby("crest_cluster", observed=True)["crest_is_rare"]
    .agg(n_cells="size", rare_fraction="mean")
    .sort_values("n_cells")
)
print(summary.head(10))
```

## 3. Expected output and downstream unimputed protein validation

All downstream feature maps, dot plots, and within-batch coverage-matched comparisons are evaluated strictly on directly observed (unimputed) protein intensities, resolving rare adipocyte-like cells (`Ucp1+`, `Fabp4+`) and a distinct smooth muscle state.

```python
sc.pp.neighbors(adata, use_rep="X_crest", n_neighbors=15)
sc.tl.umap(adata, random_state=42)
sc.pl.umap(adata, color=["crest_cluster", "crest_is_rare"], wspace=0.35)
```

<p align="center">
  <img src="figures/t3_proteomics_results.png" alt="Aortic root single-cell proteomics results" width="95%">
</p>

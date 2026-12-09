# Tutorial 1: scRNA-seq Quickstart (PBMC 3k)

This tutorial provides a fast, end-to-end quickstart for **CREST** on the 10x Genomics human PBMC 3k scRNA-seq dataset (2,638 cells). In under one minute on a single GPU, CREST simultaneously identifies rare immune populations (dendritic cells and megakaryocytes) and recovers coherent global lymphoid and myeloid lineages.

## 1. Importing packages

```python
import torch
import scanpy as sc
import matplotlib.pyplot as plt
from crest import CREST, evaluate_clustering, evaluate_detection

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sc.settings.set_figure_params(dpi=130, frameon=False, fontsize=10)
print(f"Using device: {device}")
```

**Output:**

```text
Using device: cuda
```

## 2. Reading data

Load raw scRNA-seq counts into an `AnnData` object (`.X` containing nonnegative counts).

```python
adata = sc.read_h5ad("./data/PBMC3k.h5ad")
adata.var_names_make_unique()
print(adata)
```

**Output:**

```text
AnnData object with n_obs × n_vars = 2638 × 13714
    obs: 'cell_type'
```

## 3. Defining and running CREST

CREST runs completely unsupervised: it selects 2,000 highly variable genes, learns rare-sensitive representations via two-stage contrastive training, adaptively fuses them with global principal components, and aggregates multi-resolution Leiden votes via Otsu thresholding.

```python
model = CREST(
    adata,
    modality="rna",
    device=device,
    n_hvg=2000,
    phase1_epochs=30,
    phase2_epochs=30,
    rare_threshold=0.05,
    seed=42,
    verbose=False,
)
adata = model.fit_predict()

info = adata.uns["crest"]
print("Selected fusion: CL={}d + PCA={}d | Clusters: {} | Predicted rare: {}/{} | Time: {:.1f}s".format(
    info["cl_dim"], info["pca_dim"], info["n_clusters"], info["n_pred_rare"], adata.n_obs, info["time_sec"]["total"]
))
```

**Output:**

```text
Selected fusion: CL=30d + PCA=20d | Clusters: 9 | Predicted rare: 48/2638 | Time: 49.7s
```

## 4. Visualization on UMAP

Compute UMAP on the adaptively fused embedding (`adata.obsm["X_crest"]`) to inspect global clusters and consensus rare-cell calls side by side.

```python
sc.pp.neighbors(adata, use_rep="X_crest", n_neighbors=15)
sc.tl.umap(adata, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)
sc.pl.umap(adata, color="cell_type", ax=axes[0], show=False, title="Reference cell types", legend_fontsize=8)
sc.pl.umap(adata, color="crest_cluster", ax=axes[1], show=False, title="CREST global clusters", legend_loc="on data", legend_fontsize=9)
sc.pl.umap(adata, color="crest_is_rare", ax=axes[2], show=False, title="CREST consensus rare calls", palette=["#d9e2ec", "#d62728"])
plt.tight_layout()
plt.show()
```

<p align="center">
  <img src="figures/t1_pbmc3k_umap.png" alt="PBMC3k UMAP comparison" width="95%">
</p>

## 5. Marker gene validation

Inspect canonical immune lineage and rare-cell markers (`FCER1A`, `CST3` for dendritic cells; `PPBP` for megakaryocytes) across CREST clusters.

```python
adata_norm = adata.copy()
sc.pp.normalize_total(adata_norm, target_sum=1e4)
sc.pp.log1p(adata_norm)

markers = ["IL7R", "CD14", "LYZ", "MS4A1", "CD8A", "GNLY", "NKG7", "FCGR3A", "FCER1A", "CST3", "PPBP"]
sc.pl.dotplot(adata_norm, var_names=markers, groupby="crest_cluster", standard_scale="var")
```

<p align="center">
  <img src="figures/t1_pbmc3k_markers.png" alt="PBMC3k marker gene dot plot" width="95%">
</p>

## 6. Quantitative evaluation (F1 and BPMS)

When reference annotations are available, evaluate both binary rare-cell detection and global partition quality (including BPMS).

```python
counts = adata.obs["cell_type"].value_counts()
rare_types = set(counts[counts < 0.05 * adata.n_obs].index)
is_rare_true = adata.obs["cell_type"].isin(rare_types).astype(int).values

det = evaluate_detection(is_rare_true, adata.obs["crest_is_rare"].astype(int).values)
clu = evaluate_clustering(adata.obs["cell_type"].values, adata.obs["crest_cluster"].values)

print("Rare-cell detection:", {k: round(v, 4) for k, v in det.items()})
print("Global clustering:  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in clu.items()})
```

**Output:**

```text
Rare-cell detection: {F1: 0.9000, Precision: 0.9375, Recall: 0.8654, MCC: 0.8988, G_mean: 0.9297, Kappa: 0.8981}
Global clustering:   {BPMS: 0.6770, NMI: 0.6959, AMI: 0.6938, ARI: 0.5360, Purity: 0.8033, n_clusters: 9}
```

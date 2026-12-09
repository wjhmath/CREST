# Tutorial 2: Rare Cell Types and Functional States in Human Pancreas

This tutorial applies **CREST** to the human pancreas scRNA-seq atlas (`GSE84133`, Baron et al., 8,569 cells across 14 annotated cell types; corresponding to **Figure 4** in the manuscript). CREST simultaneously recovers canonical rare pancreatic populations (gamma, epsilon, mast, endothelial, macrophage, and Schwann cells) and resolves an intra-lineage endoplasmic reticulum (ER)-stressed beta-cell functional state.

## 1. Importing packages and loading data

Download `GSE84133` from GEO and load the raw-count `.h5ad` matrix.

```python
import torch
import scanpy as sc
import matplotlib.pyplot as plt
from crest import CREST

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sc.settings.set_figure_params(dpi=130, frameon=False, fontsize=10)

adata = sc.read_h5ad("./data/GSE84133.h5ad")
adata.var_names_make_unique()
print(adata)
```

**Output:**

```text
AnnData object with n_obs × n_vars = 8569 × 20125
    obs: 'cell_type', 'batch'
```

## 2. Running CREST

Fit CREST with default unsupervised hyperparameters without providing cell-type labels or batch annotations.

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
print("Selected fusion: CL={}d + PCA={}d | Clusters: {}".format(info["cl_dim"], info["pca_dim"], info["n_clusters"]))
```

**Output:**

```text
Selected fusion: CL=30d + PCA=20d | Clusters: 21
```

## 3. UMAP visualization of rare identities and beta-cell states

Project cells using the fused embedding (`adata.obsm["X_crest"]`) to compare reference identities, CREST global clusters, and consensus rare-cell calls.

```python
sc.pp.neighbors(adata, use_rep="X_crest", n_neighbors=15)
sc.tl.umap(adata, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)
sc.pl.umap(adata, color="cell_type", ax=axes[0], show=False, title="Reference cell types", legend_fontsize=7)
sc.pl.umap(adata, color="crest_cluster", ax=axes[1], show=False, title="CREST global clusters", legend_loc="on data", legend_fontsize=8)
sc.pl.umap(adata, color="crest_is_rare", ax=axes[2], show=False, title="CREST consensus rare calls", palette=["#d9e2ec", "#d62728"])
plt.tight_layout()
plt.show()
```

<p align="center">
  <img src="figures/t2_pancreas_umap.png" alt="Human pancreas UMAP comparison" width="95%">
</p>

## 4. Marker gene characterization

Visualize canonical markers of major endocrine lineages (`INS`, `GCG`, `SST`), canonical rare pancreatic populations (`PPY`, `GHRL`, `TPSAB1`, `PLVAP`, `SOX10`), and unfolded protein response (UPR) / ER-stress markers (`HSPA5`, `DNAJB9`) across CREST clusters.

```python
adata_norm = adata.copy()
sc.pp.normalize_total(adata_norm, target_sum=1e4)
sc.pp.log1p(adata_norm)

markers = ["INS", "GCG", "SST", "PPY", "GHRL", "TPSAB1", "PLVAP", "SOX10", "HSPA5", "DNAJB9"]
sc.pl.dotplot(adata_norm, var_names=markers, groupby="crest_cluster", standard_scale="var")
```

<p align="center">
  <img src="figures/t2_pancreas_markers.png" alt="Human pancreas marker dot plot" width="95%">
</p>

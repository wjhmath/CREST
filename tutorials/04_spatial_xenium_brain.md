# Tutorial 4: Spatial Transcriptomics (10x Xenium Prime 5K Mouse Brain)

This tutorial illustrates expression-only rare population discovery with **CREST** on imaging-based spatial transcriptomics data (10x Genomics Xenium Prime 5K mouse brain coronal hemisection, 62,455 retained cells across 5,006 genes; corresponding to **Figure 7** in the manuscript).

Under `modality="spatial"`, CREST removes negative-control probes and blank codewords, fits the model strictly from gene expression without spatial coordinate leakage, and maps consensus rare populations back onto native tissue anatomy.

## 1. Loading Xenium data and applying QC

Load the cell-by-gene count matrix with physical coordinates stored in `adata.obsm["spatial"]` and filter cells with >= 100 transcripts and >= 50 detected genes.

```python
import torch
import scanpy as sc
import matplotlib.pyplot as plt
from crest import CREST

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
adata = sc.read_h5ad("./data/xenium_mouse_brain.h5ad")

sc.pp.filter_cells(adata, min_counts=100)
sc.pp.filter_cells(adata, min_genes=50)
print(adata)
```

## 2. Fitting CREST without spatial coordinates

Run CREST using `modality="spatial"`. Spatial coordinates in `adata.obsm["spatial"]` are withheld during model fitting.

```python
model = CREST(
    adata,
    modality="spatial",
    device=device,
    n_hvg=2000,
    phase1_epochs=30,
    phase2_epochs=30,
    rare_threshold=0.05,
    seed=42,
    verbose=False,
)
adata = model.fit_predict()
```

## 3. Mapping rare populations onto native tissue anatomy

Project CREST clusters back onto physical coordinates to recover anatomically restricted populations such as `Car3 Glut` neurons (`Nr4a2+`) and choroid plexus epithelium (`Folr1+`), and quantify near-versus-far spatial neighborhoods.

```python
coords = adata.obsm["spatial"]
is_rare = adata.obs["crest_is_rare"].values

fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
ax.scatter(coords[~is_rare, 0], coords[~is_rare, 1], s=0.4, c="#d9e2ec", label="Common", rasterized=True)
ax.scatter(coords[is_rare, 0], coords[is_rare, 1], s=1.2, c="#d62728", label="CREST rare", rasterized=True)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.legend(markerscale=6, frameon=False)
ax.axis("off")
plt.tight_layout()
plt.show()
```

<p align="center">
  <img src="figures/t4_spatial_xenium_results.png" alt="Mouse brain Xenium spatial transcriptomics results" width="95%">
</p>

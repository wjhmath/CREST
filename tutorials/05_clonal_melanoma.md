# Tutorial 5: Pretreatment Rare States and Clonal Recovery (Melanoma)

This tutorial demonstrates how to identify rare pretreatment functional states in lineage-barcoded scRNA-seq data (untreated WM989 human melanoma cells, `GSE279162`, 7,226 cells; corresponding to **Figure 8** in the manuscript) and link pretreatment rare states to post-treatment clonal recovery under MAPK inhibition.

## 1. Loading pretreatment melanoma scRNA-seq data and running CREST

Fit CREST directly on the untreated baseline scRNA-seq matrix without using clonal barcode labels.

```python
import torch
import scanpy as sc
from crest import CREST

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
adata = sc.read_h5ad("./data/GSE279162_pretreatment.h5ad")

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
```

## 2. Aligning rare states with clonal barcodes

Aggregate CREST rare-state membership across multi-cell baseline clones (`clone_size >= 2`) and examine biological program enrichment and post-treatment recovery.

```python
sc.pp.neighbors(adata, use_rep="X_crest", n_neighbors=15)
sc.tl.umap(adata, random_state=42)
sc.pl.umap(adata, color=["crest_cluster", "crest_is_rare"], wspace=0.35)

if "clone_id" in adata.obs.columns:
    clone_summary = (
        adata.obs.dropna(subset=["clone_id"])
        .groupby("clone_id")
        .agg(
            clone_size=("crest_is_rare", "size"),
            n_rare_cells=("crest_is_rare", "sum"),
            rare_fraction=("crest_is_rare", "mean"),
        )
    )
    print(clone_summary[clone_summary["clone_size"] >= 2].head(10))
```

<p align="center">
  <img src="figures/t5_clonal_melanoma_results.png" alt="Melanoma pretreatment rare states and clonal recovery" width="95%">
</p>

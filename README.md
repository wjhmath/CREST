# CREST

**CREST** (*Complementary representation fusion and ensemble consensus for rare cell population identification*) is an unsupervised deep learning framework that jointly resolves **complete global cell clustering** and **rare cell populations** (< 5% abundance) across single-cell transcriptomics, spatial transcriptomics, and single-cell mass-spectrometry proteomics.

<p align="center">
  <img src="assets/crest_overview.png" alt="Overview of the CREST framework" width="95%">
</p>

## Installation

We recommend creating a dedicated Conda environment (Linux with NVIDIA CUDA GPU recommended; CPU is also supported):

```bash
conda create -n crest python=3.9 -y
conda activate crest

# Install PyTorch (match your CUDA version, or install CPU-only PyTorch)
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117

# Install CREST
git clone https://github.com/wjhmath/CREST.git
cd CREST
pip install -r requirements.txt
pip install --no-deps .
```

## Quick Start

```python
import scanpy as sc
from crest import CREST

# 1. Load unlabeled raw-count AnnData (.h5ad)
adata = sc.read_h5ad("sample.h5ad")

# 2. Fit CREST (modality: "rna", "spatial", or "proteomics")
model = CREST(adata, modality="rna", device="auto", seed=42)
adata = model.fit_predict()

# 3. View complete clustering and identified rare clusters
print(model.cluster_summary())

# 4. Visualize global clusters and highlighted rare clusters
sc.pp.neighbors(adata, use_rep="X_crest")
sc.tl.umap(adata)
sc.pl.umap(adata, color=["crest_cluster", "crest_rare_cluster"])
```

### Outputs stored on `adata`

| Field | Description |
| --- | --- |
| `adata.obs["crest_cluster"]` | Complete global cluster assignment for all cells |
| `adata.obs["crest_rare_cluster"]` | Identified rare clusters (e.g., `Rare_C7`, `Rare_C8`) with abundant cells labeled `Major` |
| `adata.obs["crest_is_rare"]` | Per-cell boolean rare indicator |
| `adata.obsm["X_crest"]` | Adaptively fused embedding (contrastive + PCA) for UMAP and downstream analysis |
| `model.cluster_summary()` | Summary table listing every cluster, cell count, proportion (%), and `Rare` / `Major` status |

## Tutorials & Documentation

Interactive documentation website: **[https://wjhmath.github.io/CREST/](https://wjhmath.github.io/CREST/)**

Step-by-step tutorials demonstrating how to identify and characterize rare cell clusters:

1. **[Tutorial 1: scRNA-seq Quickstart (PBMC 3k)](tutorials/01_scrnaseq_pbmc3k.ipynb)** — complete clustering, rare cluster identification, UMAP visualization, and rare-cluster marker discovery.
2. **[Tutorial 2: Human Pancreas scRNA-seq (`GSE84133`)](tutorials/02_scrnaseq_pancreas.ipynb)** — resolving canonical rare pancreatic populations and low-abundance functional states.
3. **[Tutorial 3: Spatial Transcriptomics & Single-Cell Proteomics](tutorials/03_spatial_and_proteomics.ipynb)** — running CREST on 10x Xenium spatial data (`modality="spatial"`) and label-free single-cell proteomics (`modality="proteomics"`).

## Paper Figure Reproduction

Frozen inputs and reference figures for reproducing the manuscript experiments are provided in Release [`reproduction-2026-12-08`](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

## Citation

If you use CREST in your research, please cite:

> Wang, J., Zhang, Y., Wu, Y., Wu, Q., Li, J. & Li, Y. CREST: Complementary representation fusion and ensemble consensus for rare cell population identification. (2026).

```bibtex
@article{wang2026crest,
  title   = {CREST: Complementary representation fusion and ensemble consensus for rare cell population identification},
  author  = {Wang, Jiahe and Zhang, Yapu and Wu, Yan and Wu, Qiuqin and Li, Jingxian and Li, Yang},
  year    = {2026}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

# CREST

**CREST** (*Complementary representation fusion and ensemble consensus for rare cell population identification*) is a self-supervised deep learning framework for identifying rare cell types and low-abundance functional states while preserving global tissue organization across single-cell transcriptomics, single-cell mass-spectrometry proteomics, and high-resolution spatial transcriptomics.

<p align="center">
  <img src="assets/crest_overview.png" alt="Overview of the CREST framework" width="95%">
</p>

## Overview

Rare cell populations (comprising < 5% of profiled cells) are routinely masked by dominant lineages and technical noise in standard dimensionality reduction and clustering workflows. CREST resolves this trade-off in three unified stages without requiring cell-type labels, pre-specified cluster numbers, or spatial coordinates:

1. **Two-stage imbalanced contrastive learning**: Stage 1 contrasts a full encoder against a dynamically 75%-weight-pruned pathway to amplify rare-cell gradients; Stage 2 aligns random-group representation means across masked views to enrich rare neighborhood support.
2. **Adaptive complementary representation fusion**: Automatically selects and concatenates normalized contrastive and PCA components across nine candidate dimension pairs using four unsupervised cluster-separability criteria.
3. **Multi-resolution ensemble consensus**: Aggregates small-cluster (< 5%) memberships across 15 Leiden configurations and applies adaptive Otsu thresholding to jointly output binary rare-cell calls and a coherent global partition.

## System Requirements

- **OS**: Linux (tested on x86_64; macOS/Windows supported on CPU)
- **Python**: >= 3.9
- **Hardware**: NVIDIA CUDA GPU recommended for large atlases (> 20,000 cells); CPU is supported for small datasets and testing.
- Core dependencies are listed in [`requirements.txt`](requirements.txt) (exact locked versions used in the manuscript are provided in [`environment/method.txt`](environment/method.txt)).

## Installation

We recommend creating a dedicated Conda environment:

```bash
conda create -n crest python=3.9 -y
conda activate crest

# Install PyTorch (adjust CUDA version for your GPU, or install CPU-only PyTorch)
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117

# Clone and install CREST
git clone https://github.com/wjhmath/CREST.git
cd CREST
pip install -r requirements.txt
pip install --no-deps .
```

## Quick Start

### Python API (Recommended)

CREST integrates directly with `AnnData` and `Scanpy`:

```python
import scanpy as sc
from crest import CREST

# 1. Load raw-count AnnData (.h5ad)
adata = sc.read_h5ad("sample.h5ad")

# 2. Fit CREST (modality: "rna", "spatial", or "proteomics")
model = CREST(adata, modality="rna", device="auto", seed=42)
adata = model.fit_predict()

# 3. Inspect outputs stored on adata
#   adata.obs["crest_cluster"]  -> consensus global clusters
#   adata.obs["crest_is_rare"]  -> binary rare-cell indicator
#   adata.obsm["X_crest"]       -> adaptively fused embedding (CL + PCA)
sc.pp.neighbors(adata, use_rep="X_crest")
sc.tl.umap(adata)
sc.pl.umap(adata, color=["crest_cluster", "crest_is_rare"])
```

### Command-Line Interface

```bash
# Check input file integrity on CPU
crest --check-input --input sample.h5ad

# Run CREST and save result.csv, embeddings, and logs
crest sample_run --input sample.h5ad --modality rna --output-dir results
```

## Tutorials

Step-by-step standalone tutorials with code and rendered figures are available in [`tutorials/`](tutorials/) (click any tutorial to open its dedicated page):

| # | Tutorial | Notebook | Modality |
| --- | --- | --- | --- |
| 1 | [scRNA-seq Quickstart (PBMC 3k)](tutorials/01_pbmc3k_quickstart.md) | [`.ipynb`](tutorials/01_pbmc3k_quickstart.ipynb) | scRNA-seq |
| 2 | [Rare Cell Types & Functional States (Human Pancreas)](tutorials/02_pancreas_scrnaseq.md) | [`.ipynb`](tutorials/02_pancreas_scrnaseq.ipynb) | scRNA-seq |
| 3 | [Single-Cell Mass-Spectrometry Proteomics (Mouse Aortic Root)](tutorials/03_proteomics_aorta.md) | [`.ipynb`](tutorials/03_proteomics_aorta.ipynb) | Single-cell proteomics |
| 4 | [Spatial Transcriptomics (10x Xenium Mouse Brain)](tutorials/04_spatial_xenium_brain.md) | [`.ipynb`](tutorials/04_spatial_xenium_brain.ipynb) | Spatial transcriptomics |
| 5 | [Pretreatment Rare States & Clonal Recovery (Melanoma)](tutorials/05_clonal_melanoma.md) | [`.ipynb`](tutorials/05_clonal_melanoma.ipynb) | Lineage-barcoded scRNA-seq |

## Paper Figure Reproduction

Scripts, manifests, and source-data mappings for reproducing Figures 2–8 and Supplementary Figures S1–S4 from the frozen manuscript outputs are organized under [`reproducibility/`](reproducibility/README.md). The frozen reproduction archive and reference PDFs are hosted in the GitHub Release [`reproduction-2026-12-08`](https://github.com/wjhmath/CREST/releases/tag/reproduction-2026-12-08).

## Repository Structure

```text
CREST/
├── assets/            # Framework diagram for documentation
├── docs/              # Method parameters and environment notes
├── environment/       # Pinned dependency specifications
├── reproducibility/   # Manuscript figure rendering scripts and manifests
├── src/crest/         # Core CREST Python package (API, preprocessing, training, metrics, CLI)
├── tutorials/         # Standalone end-to-end Jupyter tutorials
├── LICENSE            # MIT License
├── pyproject.toml     # Package metadata and entry points
├── README.md          # Project overview and quickstart
└── requirements.txt   # Core Python dependencies
```

## Citation

If you find CREST useful in your research, please cite:

> *CREST: Complementary representation fusion and ensemble consensus for rare cell population identification.* (Manuscript in preparation, 2026).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

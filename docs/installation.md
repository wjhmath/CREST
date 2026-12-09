# Installation

## System Requirements

- **OS**: Linux (tested on x86_64; macOS/Windows supported on CPU)
- **Python**: `>= 3.9`
- **Hardware**: NVIDIA CUDA GPU recommended for large atlases; CPU is supported for small datasets.

## Install with Conda (Recommended)

```bash
conda create -n crest python=3.9 -y
conda activate crest

# Install PyTorch (match your CUDA version, or install CPU-only PyTorch)
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117

# Clone and install CREST
git clone https://github.com/wjhmath/CREST.git
cd CREST
pip install -r requirements.txt
pip install --no-deps .
```

## Quick Verification

```python
import scanpy as sc
from crest import CREST

adata = sc.read_h5ad("sample.h5ad")
model = CREST(adata, modality="rna", device="auto", seed=42)
adata = model.fit_predict()

# View complete clustering and identified rare clusters
print(model.cluster_summary())
```

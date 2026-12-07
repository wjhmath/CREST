"""
Load and preprocess single-cell data for scRareCell.

The dataset performs the following steps.
  - Read h5ad files.
  - Select the union of Scanpy highly variable genes and GiniClust3 genes.
  - Apply normalize_total, log1p, and StandardScaler in order.
  - Augment expression by masking genes (mask_prob=0.3).
  - Disable augmentation in evaluation mode.

Implementation sources
  - giniIndexCalculation is copied from lines 21–27 of GiniClust3 gini.py.
  - HVG selection uses scanpy.pp.highly_variable_genes.
  - Normalization follows normalize() in scDeepCluster preprocess.py.
  - The pair of augmentation transforms follows ConMix cifar10.py.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import scanpy as sc
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings

warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════════
# Gini coefficient calculation from lines 21–27 of GiniClust3 gini.py.
# ════════════════════════════════════════════════════════

def giniIndexCalculation(array):
    """
    Calculate Gini index for a 1D array.
    From GiniClust3: github.com/rdong08/GiniClust3
    gini.py lines 21-27, zero modification.
    
    G(g) = Σ_i (2i - n - 1) · x_(i) / (n · Σ_i x_(i))
    where x_(i) is the sorted expression values in ascending order.
    """
    array = np.array(array, dtype=np.float64)
    array = np.sort(array)
    n = len(array)
    index = np.arange(1, n + 1)
    return (np.sum((2 * index - n - 1) * array)) / (n * np.sum(array)) if np.sum(array) > 0 else 0


# ════════════════════════════════════════════════════════
# Select the union of highly variable genes and Gini-selected genes.
# ════════════════════════════════════════════════════════

def select_genes(adata, n_hvg=2000, n_gini=0):
    """
    Select genes using HVG (scanpy) ∪ Gini (GiniClust3).
    
    Args:
        adata: AnnData object (raw counts, will be copied internally)
        n_hvg: number of highly variable genes (scanpy seurat_v3)
        n_gini: number of top Gini genes (0 = disabled, v15 default)
    
    Returns:
        list of selected gene names (sorted, deterministic order)
    """
    adata = adata.copy()
    
    # Ensure we have raw counts for HVG selection
    if sp.issparse(adata.X):
        X = np.array(adata.X.todense(), dtype=np.float32)
    else:
        X = np.array(adata.X, dtype=np.float32)
    
    selected = set()
    
    # HVG selection (scanpy)
    if n_hvg > 0:
        try:
            sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvg, adata.n_vars),
                                         flavor='seurat_v3')
            hvg_genes = adata.var_names[adata.var['highly_variable']].tolist()
            selected.update(hvg_genes)
        except Exception as e:
            # Fallback: use variance-based selection
            variances = np.var(X, axis=0)
            top_idx = np.argsort(variances)[-n_hvg:]
            hvg_genes = adata.var_names[top_idx].tolist()
            selected.update(hvg_genes)
    
    # Gini gene selection (GiniClust3)
    if n_gini > 0:
        gini_scores = np.zeros(adata.n_vars)
        for j in range(adata.n_vars):
            col = X[:, j]
            if np.sum(col) > 0:
                gini_scores[j] = giniIndexCalculation(col)
        
        top_gini_idx = np.argsort(gini_scores)[-n_gini:]
        gini_genes = adata.var_names[top_gini_idx].tolist()
        selected.update(gini_genes)
    
    # Sort for deterministic order
    all_genes = adata.var_names.tolist()
    selected_sorted = [g for g in all_genes if g in selected]
    
    return selected_sorted


# ════════════════════════════════════════════════════════
# Data augmentation
# ════════════════════════════════════════════════════════

def augment(x, mask_prob=0.3, noise_sigma=0.0):
    """
    Data augmentation for scRNA-seq.
    
    Args:
        x: torch.Tensor [n_genes], preprocessed expression
        mask_prob: probability of masking each gene (simulates dropout)
        noise_sigma: std of Gaussian noise (0.0 = disabled, v15 default)
    
    Returns:
        augmented tensor [n_genes]
    """
    x_aug = x.clone()
    
    # Gene masking: randomly zero out mask_prob fraction of genes
    if mask_prob > 0:
        mask = torch.rand(x_aug.shape) > mask_prob  # True = keep
        x_aug = x_aug * mask.float()
    
    # Gaussian noise (disabled in v15, noise_sigma=0.0)
    if noise_sigma > 0:
        noise = torch.randn_like(x_aug) * noise_sigma
        x_aug = x_aug + noise
    
    return x_aug


# ════════════════════════════════════════════════════════
# ScDataset
# ════════════════════════════════════════════════════════

class ScDataset(Dataset):
    """
    Single-cell RNA-seq dataset for contrastive learning.
    
    Each __getitem__ call returns two independently augmented views
    of the same cell (matching ConMix cifar10.py dual transform).
    
    Args:
        data_path: path to .h5ad file
        n_hvg: number of HVG genes (default 2000)
        n_gini: number of Gini genes (default 0, disabled in v15)
        mask_prob: gene masking probability (default 0.3)
        noise_sigma: Gaussian noise std (default 0.0, disabled in v15)
        cell_type_col: column name for cell type labels (default 'cell_type')
    """
    
    def __init__(self, data_path, n_hvg=2000, n_gini=0, 
                 mask_prob=0.3, noise_sigma=0.0, cell_type_col=None):
        super().__init__()
        
        self.mask_prob = mask_prob
        self.noise_sigma = noise_sigma
        self.eval_mode = False  # Evaluation mode disables augmentation.
        
        # ── Read h5ad ──
        adata = sc.read_h5ad(data_path)
        
        # ── Auto-detect cell type column ──
        if cell_type_col is None:
            if 'cell_type' in adata.obs.columns:
                cell_type_col = 'cell_type'
            elif 'level1class' in adata.obs.columns:
                cell_type_col = 'level1class'  # GSE60361
            elif 'celltype' in adata.obs.columns:
                cell_type_col = 'celltype'
            else:
                # Try to find any column with "type" or "class" in name
                candidates = [c for c in adata.obs.columns 
                             if 'type' in c.lower() or 'class' in c.lower()]
                if candidates:
                    cell_type_col = candidates[0]
                else:
                    cell_type_col = None
        
        # ── Gene selection ──
        selected_genes = select_genes(adata, n_hvg=n_hvg, n_gini=n_gini)
        adata = adata[:, selected_genes]
        self.n_genes = len(selected_genes)
        self.gene_names = selected_genes
        
        n_hvg_actual = min(n_hvg, self.n_genes) if n_hvg > 0 else 0
        if n_gini > 0:
            print(f"Selected {self.n_genes} genes (HVG={n_hvg_actual} ∪ Gini={n_gini})")
        else:
            print(f"Selected {self.n_genes} genes (HVG={n_hvg_actual})")
        
        # ── Preprocessing (from scDeepCluster preprocess.py normalize()) ──
        # normalize_total → log1p → StandardScaler
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        
        if sp.issparse(adata.X):
            X = np.array(adata.X.todense(), dtype=np.float32)
        else:
            X = np.array(adata.X, dtype=np.float32)
        
        # StandardScaler centers each gene and divides by its standard deviation.
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)
        
        self.data = torch.FloatTensor(X)
        
        # ── Labels ──
        if cell_type_col is not None and cell_type_col in adata.obs.columns:
            cell_types = adata.obs[cell_type_col].values.astype(str)
            self.label_encoder = LabelEncoder()
            self.targets = torch.LongTensor(self.label_encoder.fit_transform(cell_types))
            self.n_classes = len(self.label_encoder.classes_)
            self.cell_type_names = list(self.label_encoder.classes_)
            
            # Print cell type distribution
            from collections import Counter
            type_counts = Counter(cell_types)
            n_cells = len(cell_types)
            print(f"Loaded {n_cells} cells, {self.n_classes} cell types")
            for ct in sorted(type_counts.keys(), key=lambda x: -type_counts[x]):
                cnt = type_counts[ct]
                pct = cnt / n_cells * 100
                rare_flag = " ← rare" if pct < 5.0 else ""
                print(f"  {ct}: {cnt} ({pct:.1f}%){rare_flag}")
        else:
            # No cell type labels available
            self.targets = torch.zeros(len(X), dtype=torch.long)
            self.label_encoder = LabelEncoder()
            self.label_encoder.classes_ = np.array(['unknown'])
            self.n_classes = 1
            self.cell_type_names = ['unknown']
            print(f"Loaded {len(X)} cells (no cell type labels found)")
        
        # ── is_rare labels (for evaluation) ──
        if 'is_rare' in adata.obs.columns:
            self.is_rare = torch.LongTensor(adata.obs['is_rare'].values.astype(int))
        else:
            # Auto-infer: cell types with < 5% are rare
            if cell_type_col is not None and cell_type_col in adata.obs.columns:
                cell_types = adata.obs[cell_type_col].values.astype(str)
                from collections import Counter
                type_counts = Counter(cell_types)
                n_cells = len(cell_types)
                rare_types = {ct for ct, cnt in type_counts.items() 
                             if cnt < n_cells * 0.05}
                is_rare = np.array([1 if ct in rare_types else 0 
                                   for ct in cell_types], dtype=np.int64)
                self.is_rare = torch.LongTensor(is_rare)
                if sum(is_rare) > 0:
                    print(f"Auto-inferred {sum(is_rare)} rare cells "
                          f"({sum(is_rare)/n_cells*100:.1f}%) from {len(rare_types)} types")
            else:
                self.is_rare = torch.zeros(len(X), dtype=torch.long)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Returns:
            views: torch.Tensor [2, n_genes] - two augmented views stacked
            target: int - encoded cell type label
            idx: int - sample index
        
        In eval_mode, returns unaugmented data (deterministic output).
        """
        x = self.data[idx]
        
        if self.eval_mode:
            # Disable augmentation in evaluation mode for deterministic output.
            view1 = x
            view2 = x
        else:
            # Apply two independent transforms, as in ConMix cifar10.py.
            view1 = augment(x, mask_prob=self.mask_prob, noise_sigma=self.noise_sigma)
            view2 = augment(x, mask_prob=self.mask_prob, noise_sigma=self.noise_sigma)
        
        views = torch.stack([view1, view2], dim=0)  # [2, n_genes]
        
        return views, self.targets[idx], idx
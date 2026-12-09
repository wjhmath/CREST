"""Modality-adaptive preprocessing for scRNA-seq, spatial transcriptomics, and proteomics."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

DEFAULT_SPATIAL_CONTROL_PREFIXES: Tuple[str, ...] = (
    "NegControl",
    "BLANK",
    "Unassigned",
    "Deprecated",
    "antisense",
)


def _to_dense_float32(X) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float32)
    return np.asarray(X, dtype=np.float32)


def preprocess_rna(
    adata: ad.AnnData,
    n_hvg: int = 2000,
    target_sum: float = 1e4,
) -> Tuple[np.ndarray, list[str]]:
    """Select HVGs (seurat_v3), library-size normalize, log1p, and standardize."""
    work = adata.copy()
    n_top = min(int(n_hvg), work.n_vars)
    if n_top < work.n_vars:
        try:
            sc.pp.highly_variable_genes(work, n_top_genes=n_top, flavor="seurat_v3")
            selected = set(work.var_names[work.var["highly_variable"]].tolist())
        except Exception:
            X_tmp = _to_dense_float32(work.X)
            top_idx = np.argsort(np.var(X_tmp, axis=0))[-n_top:]
            selected = set(work.var_names[top_idx].tolist())
        selected_genes = [g for g in work.var_names.tolist() if g in selected]
    else:
        selected_genes = work.var_names.tolist()

    work = work[:, selected_genes].copy()
    sc.pp.normalize_total(work, target_sum=target_sum)
    sc.pp.log1p(work)

    X = _to_dense_float32(work.X)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    return X, selected_genes


def preprocess_spatial(
    adata: ad.AnnData,
    n_hvg: int = 2000,
    target_sum: float = 1e4,
    control_prefixes: Sequence[str] = DEFAULT_SPATIAL_CONTROL_PREFIXES,
) -> Tuple[np.ndarray, list[str]]:
    """Filter negative-control/blank probes, then apply RNA preprocessing (coordinates withheld)."""
    lower_prefixes = tuple(p.lower() for p in control_prefixes)
    keep_mask = np.array(
        [not str(name).lower().startswith(lower_prefixes) for name in adata.var_names],
        dtype=bool,
    )
    return preprocess_rna(adata[:, keep_mask].copy(), n_hvg=n_hvg, target_sum=target_sum)


def preprocess_proteomics(
    adata: ad.AnnData,
    min_cells: int = 35,
    min_fraction: float = 0.01,
    min_mad: float = 1e-7,
) -> Tuple[np.ndarray, list[str]]:
    """Cell-wise median/MAD normalization, coverage/MAD filtering, median imputation, and scaling."""
    raw = _to_dense_float32(adata.X).astype(np.float64)
    n_cells, n_prots = raw.shape

    observed = np.isfinite(raw) & (raw > 0)
    log2_x = np.full_like(raw, np.nan, dtype=np.float64)
    log2_x[observed] = np.log2(raw[observed])

    norm_x = np.full_like(log2_x, np.nan, dtype=np.float64)
    for i in range(n_cells):
        vals = log2_x[i, observed[i]]
        if vals.size == 0:
            continue
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        if not np.isfinite(mad) or mad <= min_mad:
            mad = 1.0
        norm_x[i, observed[i]] = (vals - med) / mad

    obs_counts = observed.sum(axis=0)
    min_obs = max(int(min_cells), math.ceil(float(min_fraction) * n_cells))
    keep = np.zeros(n_prots, dtype=bool)
    for j in range(n_prots):
        if obs_counts[j] < min_obs:
            continue
        vals = norm_x[observed[:, j], j]
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        if np.isfinite(mad) and mad > min_mad:
            keep[j] = True

    if not np.any(keep):
        raise ValueError("No proteins passed coverage and MAD filtering.")

    kept_names = adata.var_names[keep].astype(str).tolist()
    sub = norm_x[:, keep]
    sub_obs = observed[:, keep]
    for j in range(sub.shape[1]):
        med = np.median(sub[sub_obs[:, j], j])
        sub[~sub_obs[:, j], j] = med

    X = StandardScaler().fit_transform(sub).astype(np.float32)
    return X, kept_names


def _mask_view(x: torch.Tensor, mask_prob: float) -> torch.Tensor:
    x_aug = x.clone()
    if mask_prob > 0:
        mask = torch.rand(x_aug.shape) > mask_prob
        x_aug = x_aug * mask.float()
    return x_aug


class PairedViewDataset(Dataset):
    """Dataset returning two independently masked views per cell."""

    def __init__(self, X: np.ndarray, mask_prob: float = 0.3):
        self.data = torch.FloatTensor(np.asarray(X, dtype=np.float32))
        self.mask_prob = float(mask_prob)
        self.eval_mode = False
        self.n_features = int(self.data.shape[1])

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int):
        x = self.data[idx]
        if self.eval_mode:
            v1, v2 = x, x
        else:
            v1 = _mask_view(x, self.mask_prob)
            v2 = _mask_view(x, self.mask_prob)
        return torch.stack([v1, v2], dim=0), 0, idx

"""Modality-adaptive preprocessing for CREST.

Implements the three preprocessing workflows described in the CREST manuscript:
  1. Single-cell / single-nucleus RNA-seq (`preprocess_rna`)
  2. High-resolution imaging-based spatial transcriptomics (`preprocess_spatial`)
  3. Label-free single-cell mass-spectrometry proteomics (`preprocess_proteomics`)
"""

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

from .dataset import augment, select_genes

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
    n_gini: int = 0,
    target_sum: float = 1e4,
) -> Tuple[np.ndarray, list[str]]:
    """Preprocess scRNA-seq / snRNA-seq counts into a standardized matrix.

    Steps:
      1. Select top ``n_hvg`` highly variable genes via Scanpy ``seurat_v3``
         (retaining all genes when ``adata.n_vars <= n_hvg``).
      2. Library-size normalize each cell to ``target_sum`` over selected genes.
      3. Apply ``log1p`` transformation.
      4. Standardize each gene across cells to zero mean and unit variance.
    """
    work = adata.copy()
    n_hvg_actual = min(int(n_hvg), work.n_vars)
    selected_genes = select_genes(work, n_hvg=n_hvg_actual, n_gini=int(n_gini))
    work = work[:, selected_genes].copy()

    sc.pp.normalize_total(work, target_sum=target_sum)
    sc.pp.log1p(work)

    X = _to_dense_float32(work.X)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    return X, selected_genes


def preprocess_spatial(
    adata: ad.AnnData,
    n_hvg: int = 2000,
    n_gini: int = 0,
    target_sum: float = 1e4,
    control_prefixes: Sequence[str] = DEFAULT_SPATIAL_CONTROL_PREFIXES,
) -> Tuple[np.ndarray, list[str]]:
    """Preprocess imaging-based spatial transcriptomics (e.g., 10x Xenium).

    Negative-control probes, blank codewords, and non-gene targets are removed
    before applying the RNA preprocessing workflow. Physical coordinates in
    ``adata.obsm`` are never used during model fitting.
    """
    var_names = adata.var_names.astype(str)
    keep_mask = np.ones(adata.n_vars, dtype=bool)
    lower_prefixes = tuple(p.lower() for p in control_prefixes)
    for idx, name in enumerate(var_names):
        if name.lower().startswith(lower_prefixes):
            keep_mask[idx] = False

    filtered = adata[:, keep_mask].copy()
    return preprocess_rna(
        filtered,
        n_hvg=n_hvg,
        n_gini=n_gini,
        target_sum=target_sum,
    )


def preprocess_proteomics(
    adata: ad.AnnData,
    min_cells: int = 35,
    min_fraction: float = 0.01,
    min_mad: float = 1e-7,
) -> Tuple[np.ndarray, list[str]]:
    """Preprocess label-free single-cell mass-spectrometry proteomics intensities.

    Follows Methods Eq. (1):
      1. Positive finite intensities ``I > 0`` are ``log2``-transformed; zero or
         non-finite entries are treated as unobserved (NaN).
      2. Each cell is normalized by its median and median absolute deviation
         (MAD) across directly observed proteins.
      3. Proteins observed in at least ``max(min_cells, ceil(min_fraction * N))``
         cells with cross-cell ``MAD > min_mad`` are retained.
      4. Unobserved entries are median-imputed per protein and standardized to
         zero mean and unit variance across cells.
    """
    raw = _to_dense_float32(adata.X).astype(np.float64)
    n_cells, _ = raw.shape

    observed = np.isfinite(raw) & (raw > 0)
    log2_x = np.full_like(raw, np.nan, dtype=np.float64)
    log2_x[observed] = np.log2(raw[observed])

    # Cell-wise median / MAD normalization across observed proteins.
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

    # Protein filtering by observation coverage and cross-cell MAD.
    obs_counts = observed.sum(axis=0)
    min_obs = max(int(min_cells), math.ceil(float(min_fraction) * n_cells))
    keep = np.zeros(raw.shape[1], dtype=bool)
    for j in range(raw.shape[1]):
        if obs_counts[j] < min_obs:
            continue
        vals = norm_x[observed[:, j], j]
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        if np.isfinite(mad) and mad > min_mad:
            keep[j] = True

    if not np.any(keep):
        raise ValueError(
            "No proteins passed coverage and MAD filtering. "
            "Check that adata.X contains raw positive intensities or adjust min_cells/min_fraction."
        )

    kept_names = adata.var_names[keep].astype(str).tolist()
    sub = norm_x[:, keep]
    sub_obs = observed[:, keep]

    # Median-impute unobserved entries per protein, then standardize.
    for j in range(sub.shape[1]):
        med = np.median(sub[sub_obs[:, j], j])
        sub[~sub_obs[:, j], j] = med

    X = StandardScaler().fit_transform(sub).astype(np.float32)
    return X, kept_names


class MatrixDataset(Dataset):
    """In-memory paired-view dataset for CREST contrastive training."""

    def __init__(self, X: np.ndarray, mask_prob: float = 0.3, noise_sigma: float = 0.0):
        self.data = torch.as_tensor(np.asarray(X, dtype=np.float32))
        self.mask_prob = float(mask_prob)
        self.noise_sigma = float(noise_sigma)
        self.eval_mode = False
        self.n_genes = int(self.data.shape[1])

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int):
        x = self.data[idx]
        if self.eval_mode:
            view1, view2 = x, x
        else:
            view1 = augment(x, mask_prob=self.mask_prob, noise_sigma=self.noise_sigma)
            view2 = augment(x, mask_prob=self.mask_prob, noise_sigma=self.noise_sigma)
        views = torch.stack([view1, view2], dim=0)
        return views, 0, idx

"""User-facing CREST class for global clustering and rare cell cluster identification."""

from __future__ import annotations

import os
import time
from typing import Literal, Optional

os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import anndata as ad
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .model import ScEncoder
from .preprocess import (
    PairedViewDataset,
    preprocess_proteomics,
    preprocess_rna,
    preprocess_spatial,
)
from .utils import (
    adaptive_dim_fusion,
    ensemble_leiden_consensus,
    extract_embeddings,
    setup_seed,
    train_mixing_epoch,
    train_pruning_epoch,
)

Modality = Literal["rna", "spatial", "proteomics", "precomputed"]


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class CREST:
    """CREST: Unsupervised global clustering and rare cell population identification.

    Parameters
    ----------
    adata : anndata.AnnData
        Input single-cell or spatial omics dataset (cells in rows, features in columns).
    modality : {"rna", "spatial", "proteomics", "precomputed"}, default="rna"
        Input omics modality controlling preprocessing.
    device : {"auto", "cuda", "cpu"} or torch.device, default="auto"
        Compute device. Uses CUDA when available under ``"auto"``.
    n_hvg : int, default=2000
        Number of highly variable genes for ``"rna"`` and ``"spatial"`` modalities.
    phase1_epochs : int, default=30
        Epochs for Stage 1 (pruning-guided contrastive learning).
    phase2_epochs : int, default=30
        Epochs for Stage 2 (representation-level contrastive mixing).
    batch_size : int, default=256
        Mini-batch size.
    lr : float, default=0.2
        Initial SGD learning rate with cosine annealing.
    temperature : float, default=0.5
        Contrastive temperature.
    tag_num : int, default=50
        Number of random groups in Stage 2 mixing.
    prune_percent : float, default=0.75
        Weight magnitude pruning fraction in Stage 1.
    z_dim : int, default=128
        Contrastive embedding dimension.
    mask_prob : float, default=0.3
        Random feature masking probability.
    rare_threshold : float, default=0.05
        Cluster-size fraction threshold defining rare clusters (< 5% by default).
    seed : int, default=42
        Random seed.
    """

    def __init__(
        self,
        adata: ad.AnnData,
        modality: Modality = "rna",
        device: str | torch.device = "auto",
        n_hvg: int = 2000,
        phase1_epochs: int = 30,
        phase2_epochs: int = 30,
        batch_size: int = 256,
        lr: float = 0.2,
        temperature: float = 0.5,
        tag_num: int = 50,
        prune_percent: float = 0.75,
        z_dim: int = 128,
        mask_prob: float = 0.3,
        rare_threshold: float = 0.05,
        seed: int = 42,
    ):
        self.adata = adata
        self.modality = modality
        self.device = _resolve_device(device)
        self.n_hvg = n_hvg
        self.phase1_epochs = phase1_epochs
        self.phase2_epochs = phase2_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.temperature = temperature
        self.tag_num = tag_num
        self.prune_percent = prune_percent
        self.z_dim = z_dim
        self.mask_prob = mask_prob
        self.rare_threshold = rare_threshold
        self.seed = seed
        self._summary: Optional[pd.DataFrame] = None

    def _preprocess(self) -> np.ndarray:
        if self.modality == "rna":
            X, _ = preprocess_rna(self.adata, n_hvg=self.n_hvg)
        elif self.modality == "spatial":
            X, _ = preprocess_spatial(self.adata, n_hvg=self.n_hvg)
        elif self.modality == "proteomics":
            X, _ = preprocess_proteomics(self.adata)
        elif self.modality == "precomputed":
            X = np.asarray(self.adata.X, dtype=np.float32)
        else:
            raise ValueError(
                f"Unknown modality {self.modality!r}. "
                "Choose from rna, spatial, proteomics, or precomputed."
            )
        return X

    def fit_predict(self, copy: bool = False) -> ad.AnnData:
        """Fit CREST and store complete clusters, highlighted rare clusters, and embeddings.

        Writes to ``adata``:
          - ``adata.obs["crest_cluster"]``: complete global cluster partition (all cells)
          - ``adata.obs["crest_rare_cluster"]``: rare cluster IDs (e.g. ``"Rare_C7"``) with
            abundant cells labeled ``"Major"`` for direct visualization
          - ``adata.obs["crest_is_rare"]``: boolean rare-cell indicator
          - ``adata.obsm["X_crest"]``: adaptively fused (CL + PCA) embedding
          - ``adata.obsm["X_crest_cl"]``: 128-d contrastive embedding
          - ``adata.uns["crest"]``: summary metadata (fusion dims, rare cluster IDs, runtime)
        """
        adata_out = self.adata.copy() if copy else self.adata
        t0 = time.time()
        setup_seed(self.seed)

        X_proc = self._preprocess()
        dataset = PairedViewDataset(X_proc, mask_prob=self.mask_prob)
        pin = self.device.type == "cuda"
        train_loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, num_workers=0, pin_memory=pin
        )
        eval_loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, num_workers=0
        )

        model = ScEncoder(input_dim=dataset.n_features, z_dim=self.z_dim).to(self.device)

        # Stage 1: Pruning-guided contrastive learning
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr, weight_decay=1e-4, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.phase1_epochs * len(train_loader)), eta_min=1e-6
        )
        for _ in range(self.phase1_epochs):
            train_pruning_epoch(
                train_loader, model, optimizer, scheduler,
                prune_percent=self.prune_percent, temperature=self.temperature,
            )

        # Stage 2: Representation-level contrastive mixing
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr, weight_decay=1e-4, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.phase2_epochs * len(train_loader)), eta_min=1e-6
        )
        for _ in range(self.phase2_epochs):
            train_mixing_epoch(
                train_loader, model, optimizer, scheduler,
                tag_num=self.tag_num, temperature=self.temperature,
            )

        # Stage 3: Adaptive dual-space fusion & multi-resolution Leiden consensus
        Z_cl = extract_embeddings(model, eval_loader)
        Z_fused, cl_dim, pca_dim = adaptive_dim_fusion(Z_cl, X_proc.copy())
        is_rare_pred, pred_labels = ensemble_leiden_consensus(
            Z_fused, rare_threshold=self.rare_threshold
        )

        # Build clear user-facing cluster and rare-cluster annotations
        cluster_str = pred_labels.astype(str)
        is_rare_bool = is_rare_pred.astype(bool)
        rare_cluster_labels = np.array([f"Rare_C{c}" if r else "Major" for c, r in zip(cluster_str, is_rare_bool)])

        # Summarize every cluster (sorted by size so rare clusters appear first)
        n_total = len(pred_labels)
        rows = []
        for cid in sorted(set(pred_labels.tolist())):
            mask = pred_labels == cid
            n_c = int(mask.sum())
            n_rare_c = int(is_rare_bool[mask].sum())
            is_rare_c = (n_rare_c >= 0.5 * n_c) and (n_rare_c > 0)
            rows.append(
                {
                    "cluster": str(cid),
                    "n_cells": n_c,
                    "proportion_pct": round(100.0 * n_c / n_total, 2),
                    "n_rare_cells": n_rare_c,
                    "status": "Rare" if is_rare_c else "Major",
                }
            )
        summary_df = pd.DataFrame(rows).sort_values("n_cells").reset_index(drop=True)
        self._summary = summary_df
        rare_cluster_ids = summary_df.loc[summary_df["status"] == "Rare", "cluster"].tolist()

        adata_out.obs["crest_cluster"] = pd.Categorical(cluster_str)
        adata_out.obs["crest_is_rare"] = is_rare_bool
        rare_cats = ["Major"] + sorted({x for x in rare_cluster_labels if x != "Major"})
        adata_out.obs["crest_rare_cluster"] = pd.Categorical(rare_cluster_labels, categories=rare_cats)
        adata_out.obsm["X_crest"] = Z_fused.astype(np.float32)
        adata_out.obsm["X_crest_cl"] = Z_cl.astype(np.float32)
        adata_out.uns["crest"] = {
            "modality": self.modality,
            "n_features": int(dataset.n_features),
            "cl_dim": int(cl_dim),
            "pca_dim": int(pca_dim),
            "n_clusters": int(len(rows)),
            "rare_clusters": rare_cluster_ids,
            "n_rare_cells": int(is_rare_bool.sum()),
            "rare_threshold": float(self.rare_threshold),
            "seed": int(self.seed),
            "time_sec": round(time.time() - t0, 2),
        }
        return adata_out

    def cluster_summary(self) -> pd.DataFrame:
        """Return a table of all clusters with cell counts, proportions, and Rare/Major status."""
        if self._summary is None:
            raise RuntimeError("Call fit_predict() before cluster_summary().")
        return self._summary.copy()

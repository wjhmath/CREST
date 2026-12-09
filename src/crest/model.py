"""High-level AnnData interface for CREST."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Literal, Optional

# Guard MKL/OpenBLAS threading before heavy numerical calls.
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import anndata as ad
import numpy as np
import torch
from torch.utils.data import DataLoader

from .mixing_cl import train_mixing
from .encoder import ScEncoder
from .preprocess import (
    MatrixDataset,
    preprocess_proteomics,
    preprocess_rna,
    preprocess_spatial,
)
from .pruning_cl import train_prune
from .train import (
    adaptive_dim_fusion,
    extract_cl_embeddings,
    unsupervised_leiden_t5,
)
from .training_utils import setup_seed

Modality = Literal["rna", "spatial", "proteomics", "precomputed"]


class _SilentLogger:
    """Minimal logger matching the interface expected by train_prune."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def info(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class CREST:
    """Complementary representation fusion and ensemble consensus for rare cell identification.

    Parameters
    ----------
    adata : anndata.AnnData
        Input single-cell or spatial omics dataset (cells in rows, features in columns).
    modality : {"rna", "spatial", "proteomics", "precomputed"}, default="rna"
        Input modality controlling preprocessing. Use ``"precomputed"`` if
        ``adata.X`` is already standardized.
    device : {"auto", "cuda", "cpu"} or torch.device, default="auto"
        Compute device. Uses CUDA when available under ``"auto"``.
    n_hvg : int, default=2000
        Number of highly variable genes for ``"rna"`` and ``"spatial"`` modalities.
    phase1_epochs : int, default=30
        Number of Stage 1 (pruning-guided contrastive learning) epochs.
    phase2_epochs : int, default=30
        Number of Stage 2 (representation-level contrastive mixing) epochs.
    batch_size : int, default=256
        Mini-batch size for contrastive training.
    lr : float, default=0.2
        Initial SGD learning rate with cosine annealing.
    temperature : float, default=0.5
        NT-Xent contrastive temperature.
    tag_num : int, default=50
        Number of random groups for Stage 2 representation mixing.
    prune_percent : float, default=0.75
        Global weight magnitude pruning fraction in Stage 1.
    z_dim : int, default=128
        Contrastive encoder output dimension.
    mask_prob : float, default=0.3
        Random feature masking probability for augmented views.
    rare_threshold : float, default=0.05
        Cluster-size fraction threshold defining candidate rare communities.
    seed : int, default=42
        Random seed for reproducibility.
    verbose : bool, default=True
        Whether to print stage progress.
    """

    def __init__(
        self,
        adata: ad.AnnData,
        modality: Modality = "rna",
        device: str | torch.device = "auto",
        n_hvg: int = 2000,
        n_gini: int = 0,
        phase1_epochs: int = 30,
        phase2_epochs: int = 30,
        batch_size: int = 256,
        lr: float = 0.2,
        temperature: float = 0.5,
        tag_num: int = 50,
        prune_percent: float = 0.75,
        random_prune_percent: float = 0.0,
        z_dim: int = 128,
        mask_prob: float = 0.3,
        rare_threshold: float = 0.05,
        seed: int = 42,
        num_workers: int = 0,
        verbose: bool = True,
    ):
        self.adata = adata
        self.modality = modality
        self.device = _resolve_device(device)
        self.n_hvg = n_hvg
        self.n_gini = n_gini
        self.phase1_epochs = phase1_epochs
        self.phase2_epochs = phase2_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.temperature = temperature
        self.tag_num = tag_num
        self.prune_percent = prune_percent
        self.random_prune_percent = random_prune_percent
        self.z_dim = z_dim
        self.mask_prob = mask_prob
        self.rare_threshold = rare_threshold
        self.seed = seed
        self.num_workers = num_workers
        self.verbose = verbose
        self.model_: Optional[ScEncoder] = None
        self.selected_features_: Optional[list[str]] = None

    def _preprocess(self) -> np.ndarray:
        if self.modality == "rna":
            X, feats = preprocess_rna(self.adata, n_hvg=self.n_hvg, n_gini=self.n_gini)
        elif self.modality == "spatial":
            X, feats = preprocess_spatial(self.adata, n_hvg=self.n_hvg, n_gini=self.n_gini)
        elif self.modality == "proteomics":
            X, feats = preprocess_proteomics(self.adata)
        elif self.modality == "precomputed":
            X = np.asarray(self.adata.X, dtype=np.float32)
            feats = self.adata.var_names.astype(str).tolist()
        else:
            raise ValueError(
                f"Unknown modality {self.modality!r}. "
                "Choose from rna, spatial, proteomics, or precomputed."
            )
        self.selected_features_ = feats
        return X

    def fit_predict(self, copy: bool = False) -> ad.AnnData:
        """Fit CREST on ``adata`` and write rare-cell calls and embeddings.

        Adds the following fields to ``adata``:
          - ``adata.obs["crest_cluster"]``: consensus global cluster label
          - ``adata.obs["crest_is_rare"]``: boolean rare-cell indicator
          - ``adata.obsm["X_crest_cl"]``: 128-d contrastive embedding
          - ``adata.obsm["X_crest"]``: adaptively fused (CL + PCA) embedding
          - ``adata.uns["crest"]``: run metadata and selected fusion dimensions
        """
        adata_out = self.adata.copy() if copy else self.adata
        log = _SilentLogger(verbose=self.verbose)
        setup_seed(self.seed)

        t0 = time.time()
        X_proc = self._preprocess()
        dataset = MatrixDataset(X_proc, mask_prob=self.mask_prob)
        pin = self.device.type == "cuda"
        train_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=pin,
        )
        eval_loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

        model = ScEncoder(input_dim=dataset.n_genes, z_dim=self.z_dim).to(self.device)
        args = SimpleNamespace(
            prune_percent=self.prune_percent,
            random_prune_percent=self.random_prune_percent,
            temperature=self.temperature,
            tag_num=self.tag_num,
            print_freq=max(1, len(train_loader)),
            rare_threshold=self.rare_threshold,
        )

        # Stage 1: Pruning-guided contrastive learning
        log.info(
            f"[CREST] Stage 1/3: Pruning-guided contrastive learning "
            f"({self.phase1_epochs} epochs on {self.device})"
        )
        t_p1 = time.time()
        optimizer = torch.optim.SGD(
            model.parameters(), lr=self.lr, weight_decay=1e-4, momentum=0.9
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.phase1_epochs * len(train_loader)),
            eta_min=1e-6,
        )
        for epoch in range(1, self.phase1_epochs + 1):
            train_prune(train_loader, model, optimizer, scheduler, epoch, log, args=args)
        phase1_sec = time.time() - t_p1

        # Stage 2: Representation-level contrastive mixing
        log.info(
            f"[CREST] Stage 2/3: Representation-level contrastive mixing "
            f"({self.phase2_epochs} epochs on {self.device})"
        )
        t_p2 = time.time()
        optimizer = torch.optim.SGD(
            model.parameters(), lr=self.lr, weight_decay=1e-4, momentum=0.9
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.phase2_epochs * len(train_loader)),
            eta_min=1e-6,
        )
        total_epochs = self.phase1_epochs + self.phase2_epochs
        for epoch in range(self.phase1_epochs + 1, total_epochs + 1):
            train_mixing(
                train_loader,
                model,
                optimizer,
                epoch,
                args=args,
                updateLR=True,
                scheduler=scheduler,
            )
        phase2_sec = time.time() - t_p2

        # Stage 3: Adaptive complementary fusion + ensemble Leiden consensus
        log.info("[CREST] Stage 3/3: Adaptive fusion and ensemble consensus")
        t_p3 = time.time()
        Z_cl = extract_cl_embeddings(model, eval_loader)
        Z_fused, cl_dim, pca_dim = adaptive_dim_fusion(Z_cl, X_proc.copy(), log=log)
        is_rare_pred, pred_labels = unsupervised_leiden_t5(
            Z_fused, rare_threshold=self.rare_threshold, log=log
        )
        phase3_sec = time.time() - t_p3

        self.model_ = model
        adata_out.obs["crest_cluster"] = pred_labels.astype(str)
        adata_out.obs["crest_cluster"] = adata_out.obs["crest_cluster"].astype("category")
        adata_out.obs["crest_is_rare"] = is_rare_pred.astype(bool)
        adata_out.obsm["X_crest_cl"] = Z_cl.astype(np.float32)
        adata_out.obsm["X_crest"] = Z_fused.astype(np.float32)
        adata_out.uns["crest"] = {
            "modality": self.modality,
            "n_features": int(dataset.n_genes),
            "cl_dim": int(cl_dim),
            "pca_dim": int(pca_dim),
            "n_clusters": int(len(set(pred_labels.tolist()))),
            "n_pred_rare": int(is_rare_pred.sum()),
            "rare_threshold": float(self.rare_threshold),
            "seed": int(self.seed),
            "time_sec": {
                "stage1": round(phase1_sec, 2),
                "stage2": round(phase2_sec, 2),
                "stage3": round(phase3_sec, 2),
                "total": round(time.time() - t0, 2),
            },
        }
        return adata_out


def run_crest(adata: ad.AnnData, **kwargs) -> ad.AnnData:
    """Convenience wrapper around ``CREST(adata, **kwargs).fit_predict()``."""
    return CREST(adata, **kwargs).fit_predict()

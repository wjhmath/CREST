"""Core training losses, adaptive dual-space fusion, and multi-resolution Leiden consensus."""

from __future__ import annotations

import random
from collections import Counter

import anndata as ad
import numpy as np
import scanpy as sc
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_score,
)

from .model import WeightPruner


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True


def _negative_mask(batch_size: int, device: torch.device) -> torch.Tensor:
    mask = np.ones((batch_size, 2 * batch_size), dtype=bool)
    for i in range(batch_size):
        mask[i, i] = False
        mask[i, i + batch_size] = False
    mask = torch.cat((torch.tensor(mask), torch.tensor(mask)), dim=0)
    return mask.to(device)


def nt_xent(x1: torch.Tensor, x2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """Symmetric normalized temperature-scaled cross-entropy (NT-Xent) loss."""
    batch_size = x1.shape[0]
    out_1 = F.normalize(x1, dim=-1)
    out_2 = F.normalize(x2, dim=-1)
    out = torch.cat([out_1, out_2], dim=0)

    neg = torch.exp(torch.mm(out, out.t().contiguous()) / temperature)
    mask = _negative_mask(batch_size, x1.device)
    neg = neg.masked_select(mask).view(2 * batch_size, -1)

    pos = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)
    pos = torch.cat([pos, pos], dim=0)

    ng = neg.sum(dim=-1)
    return (-torch.log(pos / (pos + ng))).mean()


def train_pruning_epoch(
    train_loader,
    model,
    optimizer,
    scheduler,
    prune_percent: float = 0.75,
    temperature: float = 0.5,
) -> None:
    """One epoch of Stage 1: pruning-guided contrastive learning."""
    pruner = WeightPruner(model)
    pruner.apply_magnitude_pruning(prune_percent)
    device = next(model.parameters()).device
    non_blocking = device.type == "cuda"

    for inputs, _, _ in train_loader:
        scheduler.step()
        inputs = inputs.to(device, non_blocking=non_blocking)
        x1, x2 = inputs[:, 0, ...], inputs[:, 1, ...]

        model.train()
        optimizer.zero_grad()

        # Pass 1: full branch against detached pruned branch
        with torch.no_grad():
            model.set_prune_flag(True)
            f2_no_grad = model(x2).detach()
        model.set_prune_flag(False)
        f1 = model(x1)
        nt_xent(f1, f2_no_grad, temperature=temperature).backward()

        # Pass 2: pruned branch against detached full branch
        f1_no_grad = f1.detach()
        model.set_prune_flag(True)
        f2 = model(x2)
        nt_xent(f1_no_grad, f2, temperature=temperature).backward()

        optimizer.step()


def _group_mixing_loss(
    f1: torch.Tensor,
    f2: torch.Tensor,
    random_groups: torch.Tensor,
    temperature: float,
    tag_num: int,
) -> torch.Tensor:
    n_samples = len(random_groups)
    weight = torch.zeros((tag_num, n_samples), device=f1.device)
    weight[random_groups, torch.arange(n_samples)] = 1.0
    weight = weight[weight.sum(dim=1) != 0]
    weight = F.normalize(weight, p=1, dim=1)
    mix1 = F.normalize(torch.mm(weight, f1), dim=-1)
    mix2 = F.normalize(torch.mm(weight, f2), dim=-1)
    return nt_xent(mix1, mix2, temperature=temperature)


def train_mixing_epoch(
    train_loader,
    model,
    optimizer,
    scheduler,
    tag_num: int = 50,
    temperature: float = 0.5,
) -> None:
    """One epoch of Stage 2: representation-level random-group contrastive mixing."""
    device = next(model.parameters()).device
    non_blocking = device.type == "cuda"

    for inputs, _, idx in train_loader:
        scheduler.step()
        inputs = inputs.to(device, non_blocking=non_blocking)
        x1, x2 = inputs[:, 0, ...], inputs[:, 1, ...]

        model.train()
        optimizer.zero_grad()
        model.set_prune_flag(False)

        random_groups = torch.randint(low=0, high=len(idx) * 0 + tag_num, size=(len(idx),), dtype=torch.int64)

        with torch.no_grad():
            f1_no_grad = F.normalize(model(x1).detach(), dim=-1)
        f2 = F.normalize(model(x2), dim=-1)
        _group_mixing_loss(f1_no_grad, f2, random_groups, temperature, tag_num).backward()

        f1 = F.normalize(model(x1), dim=-1)
        _group_mixing_loss(f1, f2.detach(), random_groups, temperature, tag_num).backward()

        optimizer.step()


def extract_embeddings(model, eval_loader) -> np.ndarray:
    """Extract L2-normalized contrastive embeddings through the full encoder pathway."""
    model.eval()
    device = next(model.parameters()).device
    chunks = []
    with torch.no_grad():
        model.set_prune_flag(False)
        for inputs, _, _ in eval_loader:
            z = model(inputs[:, 0, ...].to(device))
            chunks.append(F.normalize(z, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def adaptive_dim_fusion(Z_cl: np.ndarray, X_proc: np.ndarray):
    """Select and concatenate normalized contrastive and PCA components across 9 pairs."""
    N = Z_cl.shape[0]
    candidates = []

    for cl_dim in (30, 50, 80):
        cl_d = min(cl_dim, Z_cl.shape[1], N - 1)
        Z_cl_r = PCA(n_components=cl_d).fit_transform(Z_cl.copy())

        for pca_dim in (20, 30, 50):
            pca_d = min(pca_dim, X_proc.shape[1], N - 1)
            Z_pca_r = PCA(n_components=pca_d).fit_transform(X_proc.copy())

            cl_l2 = Z_cl_r / (np.linalg.norm(Z_cl_r, axis=1, keepdims=True) + 1e-8)
            pca_l2 = Z_pca_r / (np.linalg.norm(Z_pca_r, axis=1, keepdims=True) + 1e-8)
            Z = np.concatenate([cl_l2, pca_l2], axis=1)

            adata_tmp = ad.AnnData(X=Z)
            sc.pp.neighbors(adata_tmp, use_rep="X", n_neighbors=10)
            sc.tl.leiden(adata_tmp, resolution=0.5)
            labels = adata_tmp.obs["leiden"].values.astype(int)
            if len(set(labels)) < 2:
                continue

            try:
                centers = {}
                intra = 0.0
                for c in set(labels):
                    mask = labels == c
                    centers[c] = Z[mask].mean(axis=0)
                    intra += float(np.mean(np.linalg.norm(Z[mask] - centers[c], axis=1)))
                intra /= len(centers)

                c_list = list(centers.keys())
                inter = 0.0
                for ci in range(len(c_list)):
                    for cj in range(ci + 1, len(c_list)):
                        inter += float(np.linalg.norm(centers[c_list[ci]] - centers[c_list[cj]]))
                inter /= max(1.0, len(c_list) * (len(c_list) - 1) / 2.0)
                q = inter / (intra + 1e-8)

                sample_n = min(N, 2000)
                idx = np.random.choice(N, sample_n, replace=False) if N > sample_n else np.arange(N)
                sil = float(silhouette_score(Z[idx], labels[idx]))
                ch = float(calinski_harabasz_score(Z, labels))
                db = -float(davies_bouldin_score(Z, labels))
                candidates.append((cl_d, pca_d, Z, q, sil, ch, db))
            except Exception:
                pass

    if not candidates:
        cl_d = min(30, Z_cl.shape[1], N - 1)
        pca_d = min(20, X_proc.shape[1], N - 1)
        Z_cl_r = PCA(n_components=cl_d).fit_transform(Z_cl.copy())
        Z_pca_r = PCA(n_components=pca_d).fit_transform(X_proc.copy())
        cl_l2 = Z_cl_r / (np.linalg.norm(Z_cl_r, axis=1, keepdims=True) + 1e-8)
        pca_l2 = Z_pca_r / (np.linalg.norm(Z_pca_r, axis=1, keepdims=True) + 1e-8)
        return np.concatenate([cl_l2, pca_l2], axis=1), cl_d, pca_d

    ranks = np.zeros(len(candidates))
    for mi in (3, 4, 5, 6):
        order = np.argsort([c[mi] for c in candidates])[::-1]
        for rank, idx in enumerate(order):
            ranks[idx] += rank

    best = candidates[int(np.argmin(ranks))]
    return best[2], best[0], best[1]


def ensemble_leiden_consensus(Z: np.ndarray, rare_threshold: float = 0.05):
    """Multi-resolution Leiden voting (15 configs) with adaptive Otsu thresholding."""
    N = len(Z)
    all_runs = []

    for nn in (5, 10, 15):
        for res in (0.1, 0.2, 0.3, 0.5, 0.8):
            adata_tmp = ad.AnnData(X=Z.copy())
            sc.pp.neighbors(adata_tmp, use_rep="X", n_neighbors=nn)
            sc.tl.leiden(adata_tmp, resolution=res)
            labels = adata_tmp.obs["leiden"].values.astype(int)
            counts = Counter(labels.tolist())
            small = {k for k, v in counts.items() if v < N * rare_threshold}
            rp = np.array([1 if labels[i] in small else 0 for i in range(N)], dtype=int)
            all_runs.append({"rp": rp, "labels": labels, "counts": counts, "n_small": len(small)})

    valid_runs = [r for r in all_runs if r["n_small"] > 0]
    if not valid_runs:
        best_sil, best_run = -2.0, all_runs[0]
        for r in all_runs:
            if len(r["counts"]) >= 2:
                try:
                    sample_n = min(N, 2000)
                    idx = np.random.choice(N, sample_n, replace=False) if N > sample_n else np.arange(N)
                    sil = float(silhouette_score(Z[idx], r["labels"][idx]))
                    if sil > best_sil:
                        best_sil, best_run = sil, r
                except Exception:
                    pass
        return best_run["rp"], best_run["labels"]

    rare_pct = sum(r["rp"] for r in valid_runs) / float(len(valid_runs))

    best_var, best_thresh = -1.0, 0.5
    for thresh in np.arange(0.05, 0.95, 0.05):
        c0 = rare_pct[rare_pct < thresh]
        c1 = rare_pct[rare_pct >= thresh]
        if len(c0) == 0 or len(c1) == 0:
            continue
        var = (len(c0) / N) * (len(c1) / N) * ((c0.mean() - c1.mean()) ** 2)
        if var > best_var:
            best_var, best_thresh = float(var), float(thresh)

    is_rare_pred = (rare_pct >= best_thresh).astype(int)

    best_agreement, best_labels = -1.0, all_runs[0]["labels"]
    for r in all_runs:
        if is_rare_pred.sum() > 0 and r["rp"].sum() > 0:
            agreement = float(f1_score(is_rare_pred, r["rp"], zero_division=0))
        elif is_rare_pred.sum() == 0 and r["rp"].sum() == 0:
            agreement = 1.0
        else:
            agreement = 0.0
        if agreement > best_agreement:
            best_agreement, best_labels = agreement, r["labels"]

    return is_rare_pred, best_labels

# -*- coding: utf-8 -*-
"""
Run the unsupervised scRareCell v7 pipeline with the MKL threading fix.

Pipeline:
  Phase 1 — SDCLR self-damage contrastive learning (30 epochs).
  Phase 2 — ConMix representation-space Mixup (30 epochs).
  Phase 3 — CL and PCA fusion, unsupervised Leiden clustering, and rare-cell detection.

Version 7 omits the KL and soft clustering phase and the oracle Leiden search from v6.
The training and inference pipeline is unsupervised.

The MKL thread settings and explicit copies address a threading deadlock and PyTorch shared-memory issues.
"""

# ═══════════════════════════════════════════════════════
# Apply the MKL deadlock fix before importing numerical libraries.
# ═══════════════════════════════════════════════════════
import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import time
import torch
# torch.set_num_threads(1)

import numpy as np
import torch.nn.functional as F
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.metrics import (normalized_mutual_info_score, adjusted_rand_score,
    f1_score, precision_score, recall_score, matthews_corrcoef,
    cohen_kappa_score, silhouette_score)
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder as LE
from scipy.optimize import linear_sum_assignment
import scanpy as sc
import anndata as ad

from models.sc_encoder import ScEncoder
from data.sc_dataset import ScDataset
from ConMix import train_ConMix, generateLoss
from prune.prune_simCLR import train_prune
from utils import *

parser = argparse.ArgumentParser(description='scRareCell')
parser.add_argument('experiment', type=str)
parser.add_argument('--save_dir', default='save_dir', type=str)
parser.add_argument('--data_path', type=str, required=True)
parser.add_argument('--phase1_epochs', type=int, default=30)
parser.add_argument('--phase2_epochs', type=int, default=30)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--lr', default=0.2, type=float)
parser.add_argument('--temperature', default=0.5, type=float)
parser.add_argument('--tag_num', default=50, type=int)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--n_hvg', type=int, default=2000)
parser.add_argument('--n_gini', type=int, default=0)
parser.add_argument('--z_dim', type=int, default=128)
parser.add_argument('--mask_prob', type=float, default=0.3)
parser.add_argument('--prune_percent', type=float, default=0.75)
parser.add_argument('--random_prune_percent', type=float, default=0)
parser.add_argument('--rare_threshold', type=float, default=0.05,
                    help='Fraction threshold for rare cluster definition')
parser.add_argument('--print_freq', default=10, type=int)
parser.add_argument('--save_freq', default=30, type=int)


# ═══════════════════════════════════════════════════════
# Phase 3 — unsupervised inference
# ═══════════════════════════════════════════════════════

def extract_cl_embeddings(model, eval_loader):
    """Extract L2-normalized contrastive embeddings."""
    model.eval()
    all_z = []
    with torch.no_grad():
        model.set_prune_flag(False)
        for inputs, _, _ in eval_loader:
            z = model(inputs[:, 0, ...].cuda())
            z = F.normalize(z, dim=1)
            all_z.append(z.cpu().numpy())
    return np.concatenate(all_z)


def adaptive_dim_fusion(Z_cl, X_proc, log=None):
    """
    Choose dimensions adaptively using the C5 criteria.
    Reduce the CL and PCA inputs separately and use clustering quality to choose their dimensions.
    """
    from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                                  davies_bouldin_score)
    N = Z_cl.shape[0]
    candidates = []

    for cl_dim in [30, 50, 80]:
        cl_d = min(cl_dim, Z_cl.shape[1], N - 1)
        Z_cl_r = PCA(n_components=cl_d).fit_transform(Z_cl.copy())

        for pca_dim in [20, 30, 50]:
            pca_d = min(pca_dim, X_proc.shape[1], N - 1)
            Z_pca_r = PCA(n_components=pca_d).fit_transform(X_proc.copy())

            # Concatenate the L2-normalized components.
            cl_l2 = Z_cl_r / (np.linalg.norm(Z_cl_r, axis=1, keepdims=True) + 1e-8)
            pca_l2 = Z_pca_r / (np.linalg.norm(Z_pca_r, axis=1, keepdims=True) + 1e-8)
            Z = np.concatenate([cl_l2, pca_l2], axis=1)

            # Evaluate the candidate with a short Leiden run.
            adata_tmp = ad.AnnData(X=Z)
            sc.pp.neighbors(adata_tmp, use_rep='X', n_neighbors=10)
            sc.tl.leiden(adata_tmp, resolution=0.5)
            labels = adata_tmp.obs['leiden'].values.astype(int)
            n_clusters = len(set(labels))
            if n_clusters < 2:
                continue

            try:
                # Evaluate four unsupervised metrics.
                centers = {}; intra = 0; cnt = 0
                for c in set(labels):
                    mask = (labels == c)
                    centers[c] = Z[mask].mean(axis=0)
                    intra += np.mean(np.linalg.norm(Z[mask] - centers[c], axis=1))
                    cnt += 1
                intra /= cnt
                inter = 0; c_list = list(centers.keys())
                for ci in range(len(c_list)):
                    for cj in range(ci + 1, len(c_list)):
                        inter += np.linalg.norm(centers[c_list[ci]] - centers[c_list[cj]])
                inter /= max(1, len(c_list) * (len(c_list) - 1) / 2)
                q = inter / (intra + 1e-8)

                sample_n = min(N, 2000)
                idx = np.random.choice(N, sample_n, replace=False) if N > sample_n else np.arange(N)
                sil = silhouette_score(Z[idx], labels[idx])
                ch = calinski_harabasz_score(Z, labels)
                db = -davies_bouldin_score(Z, labels)

                candidates.append((cl_d, pca_d, Z, q, sil, ch, db))
            except:
                pass

    if not candidates:
        cl_d = min(30, Z_cl.shape[1], N - 1)
        pca_d = min(20, X_proc.shape[1], N - 1)
        Z_cl_r = PCA(n_components=cl_d).fit_transform(Z_cl.copy())
        Z_pca_r = PCA(n_components=pca_d).fit_transform(X_proc.copy())
        cl_l2 = Z_cl_r / (np.linalg.norm(Z_cl_r, axis=1, keepdims=True) + 1e-8)
        pca_l2 = Z_pca_r / (np.linalg.norm(Z_pca_r, axis=1, keepdims=True) + 1e-8)
        Z = np.concatenate([cl_l2, pca_l2], axis=1)
        if log: log.info(f"  C5 fallback: CL=30d + PCA=20d = {Z.shape[1]}d")
        return Z, 30, 20

    # Combine metric ranks.
    n = len(candidates)
    ranks = np.zeros(n)
    for mi in [3, 4, 5, 6]:
        vals = [c[mi] for c in candidates]
        order = np.argsort(vals)[::-1]
        for rank, idx in enumerate(order):
            ranks[idx] += rank

    best_idx = np.argmin(ranks)
    best = candidates[best_idx]
    if log:
        log.info(f"  C5 selected: CL={best[0]}d + PCA={best[1]}d = {best[2].shape[1]}d "
                 f"(Q={best[3]:.3f}, Sil={best[4]:.3f}, CH={best[5]:.0f})")
    return best[2], best[0], best[1]


def unsupervised_leiden_t5(Z, rare_threshold=0.05, log=None):
    """
    Combine the S6 parameter votes and separate the results with Otsu's threshold.
    """
    N = len(Z)

    all_runs = []
    for nn in [5, 10, 15]:
        for res in [0.1, 0.2, 0.3, 0.5, 0.8]:
            adata_tmp = ad.AnnData(X=Z.copy())
            sc.pp.neighbors(adata_tmp, use_rep='X', n_neighbors=nn)
            sc.tl.leiden(adata_tmp, resolution=res)
            labels = adata_tmp.obs['leiden'].values.astype(int)
            counts = Counter(labels.tolist())
            rc = {k for k, v in counts.items() if v < N * rare_threshold}
            rp = np.array([1 if labels[i] in rc else 0 for i in range(N)])
            n_small = sum(1 for v in counts.values() if v < N * rare_threshold)
            all_runs.append({
                'rp': rp, 'labels': labels, 'counts': counts,
                'nn': nn, 'res': res, 'n_small': n_small
            })

    runs_with_small = [r for r in all_runs if r['n_small'] > 0]
    n_valid = len(runs_with_small)

    if log:
        log.info(f"  T5: {n_valid}/{len(all_runs)} runs with small clusters")

    if n_valid == 0:
        best_sil = -2; best_run = all_runs[0]
        for r in all_runs:
            n_clusters = len(r['counts'])
            if n_clusters >= 2:
                try:
                    sample_n = min(N, 2000)
                    idx = np.random.choice(N, sample_n, replace=False) if N > sample_n else np.arange(N)
                    sil = silhouette_score(Z[idx], r['labels'][idx])
                    if sil > best_sil:
                        best_sil = sil; best_run = r
                except:
                    pass
        if log: log.info(f"  T5: no small clusters, fallback to Sil best")
        return best_run['rp'], best_run['labels']

    rare_count = np.zeros(N)
    for r in runs_with_small:
        rare_count += r['rp']
    rare_pct = rare_count / n_valid

    best_var = -1; best_thresh = 0.5
    for thresh in np.arange(0.05, 0.95, 0.05):
        c0 = rare_pct[rare_pct < thresh]
        c1 = rare_pct[rare_pct >= thresh]
        if len(c0) == 0 or len(c1) == 0:
            continue
        w0 = len(c0) / N; w1 = len(c1) / N
        var = w0 * w1 * (c0.mean() - c1.mean()) ** 2
        if var > best_var:
            best_var = var; best_thresh = thresh

    rp_final = (rare_pct >= best_thresh).astype(int)

    if log:
        log.info(f"  T5: Otsu thresh={best_thresh:.2f}, "
                 f"pred_rare={rp_final.sum()}/{N} ({rp_final.sum()/N*100:.1f}%)")

    best_agreement = -1; best_labels = all_runs[0]['labels']
    for r in all_runs:
        if rp_final.sum() > 0 and r['rp'].sum() > 0:
            agreement = f1_score(rp_final, r['rp'], zero_division=0)
        elif rp_final.sum() == 0 and r['rp'].sum() == 0:
            agreement = 1.0
        else:
            agreement = 0.0
        if agreement > best_agreement:
            best_agreement = agreement
            best_labels = r['labels']

    return rp_final, best_labels


# ═══════════════════════════════════════════════════════
# Evaluation functions
# ═══════════════════════════════════════════════════════

def purity_score(true_labels, pred_labels):
    true_str = np.array(true_labels).astype(str)
    pred_str = np.array(pred_labels).astype(str)
    total = 0
    for cluster in set(pred_str):
        mask = (pred_str == cluster)
        counts = Counter(true_str[mask])
        total += max(counts.values())
    return total / len(true_str)


def caa_score(y_true, y_pred):
    le_t = LE().fit(y_true); le_p = LE().fit(y_pred)
    t = le_t.transform(y_true); p = le_p.transform(y_pred)
    cost = np.zeros((len(le_t.classes_), len(le_p.classes_)), dtype=np.int64)
    for ti, pi in zip(t, p):
        cost[ti, pi] += 1
    ri, ci = linear_sum_assignment(-cost)
    cc = np.bincount(t, minlength=len(le_t.classes_))
    return float(np.mean([cost[r, c] / cc[r] for r, c in zip(ri, ci) if cc[r] > 0]))


def gmean_score(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    TP = ((y_pred == 1) & (y_true == 1)).sum()
    TN = ((y_pred == 0) & (y_true == 0)).sum()
    FP = ((y_pred == 1) & (y_true == 0)).sum()
    FN = ((y_pred == 0) & (y_true == 1)).sum()
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0
    spec = TN / (TN + FP) if (TN + FP) > 0 else 0
    return float(np.sqrt(sens * spec))


def save_checkpoint(state, filename):
    torch.save(state, filename)


# ═══════════════════════════════════════════════════════
# Main program
# ═══════════════════════════════════════════════════════

def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    args = parser.parse_args()
    t_start = time.time()
    phase_times = {}

    save_dir = os.path.join(args.save_dir, args.experiment)
    os.makedirs(save_dir, exist_ok=True)
    log = logger(path=save_dir, local_rank=0, log_name='log.txt')
    log.info(str(args))

    setup_seed(args.seed)

    # Load data.
    dataset = ScDataset(args.data_path, n_hvg=args.n_hvg, n_gini=args.n_gini,
                        mask_prob=args.mask_prob)
    y_true = np.array([int(dataset.targets[i]) for i in range(len(dataset))])
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True)
    eval_loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers)

    input_dim = dataset.n_genes
    log.info(f"Input dim: {input_dim}, Cells: {len(dataset)}, Classes: {dataset.n_classes}")

    # Initialize the model.
    model = ScEncoder(input_dim=input_dim, z_dim=args.z_dim).cuda()
    log.info(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    total_epochs = args.phase1_epochs + args.phase2_epochs
    log.info(f"Phase 1 (SDCLR):  epoch 1 ~ {args.phase1_epochs}")
    log.info(f"Phase 2 (ConMix): epoch {args.phase1_epochs + 1} ~ {total_epochs}")

    # ════════════════════════════════════════════════════
    # Phase 1: SDCLR
    # ════════════════════════════════════════════════════
    log.info("=" * 50)
    log.info(f"Phase 1: SDCLR, {args.phase1_epochs} epochs")
    t_p1 = time.time()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                weight_decay=1e-4, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.phase1_epochs * len(train_loader), eta_min=1e-6)

    for epoch in range(1, args.phase1_epochs + 1):
        train_prune(train_loader, model, optimizer, scheduler, epoch, log, args=args)

    phase_times['phase1'] = time.time() - t_p1
    log.info(f"Phase 1 done ({phase_times['phase1']:.1f}s)")
    save_checkpoint({'epoch': args.phase1_epochs, 'state_dict': model.state_dict()},
                    os.path.join(save_dir, 'phase1.pt'))

    # ════════════════════════════════════════════════════
    # Phase 2: ConMix
    # ════════════════════════════════════════════════════
    log.info("=" * 50)
    log.info(f"Phase 2: ConMix, {args.phase2_epochs} epochs")
    t_p2 = time.time()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                weight_decay=1e-4, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.phase2_epochs * len(train_loader), eta_min=1e-6)

    for epoch in range(args.phase1_epochs + 1, total_epochs + 1):
        train_ConMix(train_loader, model, optimizer, epoch, args=args,
                     updateLR=True, scheduler=scheduler)

    phase_times['phase2'] = time.time() - t_p2
    log.info(f"Phase 2 done ({phase_times['phase2']:.1f}s)")
    save_checkpoint({'epoch': total_epochs, 'state_dict': model.state_dict()},
                    os.path.join(save_dir, 'phase2.pt'))

    # ════════════════════════════════════════════════════
    # Phase 3 — inference
    # ════════════════════════════════════════════════════
    log.info("=" * 50)
    log.info("Phase 3: Unsupervised inference")
    t_p3 = time.time()

    # Step 3.1 — extract contrastive embeddings using the current eval_mode setting.
    Z_cl = extract_cl_embeddings(model, eval_loader)
    log.info(f"  CL embeddings: {Z_cl.shape}")

    # Step 3.2 — copy the preprocessed PCA input out of PyTorch shared memory.
    dataset.eval_mode = True
    X_proc = dataset.data.numpy().copy()
    dataset.eval_mode = False
    log.info(f"  Gene matrix: {X_proc.shape}")

    # Step 3.3 — adaptively fuse dimensions using all nine C5 combinations.
    Z_fused, cl_dim, pca_dim = adaptive_dim_fusion(Z_cl, X_proc, log=log)
    log.info(f"  Fused: CL={cl_dim}d + PCA={pca_dim}d = {Z_fused.shape[1]}d")

    # Step 3.4 — run all 15 T5 Leiden settings and detect rare cells.
    is_rare_pred, pred_labels = unsupervised_leiden_t5(
        Z_fused, rare_threshold=args.rare_threshold, log=log)
    log.info(f"  Clusters: {len(set(pred_labels.tolist()))}, "
             f"Predicted rare: {is_rare_pred.sum()}/{len(is_rare_pred)}")

    phase_times['phase3'] = time.time() - t_p3
    log.info(f"  Phase 3 time: {phase_times['phase3']:.1f}s")

    # ════════════════════════════════════════════════════
    # Evaluate the results.
    # ════════════════════════════════════════════════════
    log.info("=" * 50)
    log.info("Evaluation")

    N = len(pred_labels)
    counts = Counter(pred_labels.tolist())
    rare_clusters = {k for k, v in counts.items() if v < N * args.rare_threshold}

    nmi = normalized_mutual_info_score(y_true, pred_labels)
    ari = adjusted_rand_score(y_true, pred_labels)
    pur = purity_score(y_true, pred_labels)
    cell_types = dataset.label_encoder.inverse_transform(y_true)
    caa = caa_score(y_true, pred_labels)

    log.info("=== Clustering ===")
    log.info(f"  NMI:    {nmi:.4f}")
    log.info(f"  ARI:    {ari:.4f}")
    log.info(f"  Purity: {pur:.4f}")
    log.info(f"  CAA:    {caa:.4f}")

    # Prefer the h5ad is_rare column and fall back to the dataset's inferred mask.
    adata_eval = sc.read_h5ad(args.data_path)
    if 'is_rare' in adata_eval.obs.columns:
        is_rare_true = adata_eval.obs['is_rare'].values.astype(int)
        has_rare_label = True
    elif hasattr(dataset, 'is_rare') and dataset.is_rare.sum() > 0:
        is_rare_true = dataset.is_rare.numpy().astype(int)
        has_rare_label = True
    else:
        has_rare_label = False

    total_time = time.time() - t_start
    results = {
        'NMI': round(float(nmi), 6),
        'ARI': round(float(ari), 6),
        'Purity': round(float(pur), 6),
        'CAA': round(caa, 6),
        'n_clusters': len(set(pred_labels.tolist())),
        'n_rare_clusters': len(rare_clusters),
        'n_pred_rare': int(is_rare_pred.sum()),
        'n_cells': N,
        'cl_dim': cl_dim,
        'pca_dim': pca_dim,
        'fused_dim': Z_fused.shape[1],
        'time_sec': round(total_time, 1),
        'phase1_time': round(phase_times['phase1'], 1),
        'phase2_time': round(phase_times['phase2'], 1),
        'phase3_time': round(phase_times['phase3'], 1),
        'status': 'OK',
    }

    if has_rare_label:
        f1 = f1_score(is_rare_true, is_rare_pred, zero_division=0)
        prec = precision_score(is_rare_true, is_rare_pred, zero_division=0)
        rec = recall_score(is_rare_true, is_rare_pred, zero_division=0)
        mcc = matthews_corrcoef(is_rare_true, is_rare_pred)
        gm = gmean_score(is_rare_true, is_rare_pred)
        kappa = cohen_kappa_score(is_rare_true, is_rare_pred)

        log.info("=== Rare Cell Detection ===")
        log.info(f"  F1:        {f1:.4f}")
        log.info(f"  Precision: {prec:.4f}")
        log.info(f"  Recall:    {rec:.4f}")
        log.info(f"  MCC:       {mcc:.4f}")
        log.info(f"  G-mean:    {gm:.4f}")
        log.info(f"  Kappa:     {kappa:.4f}")
        log.info(f"  n_true_rare: {is_rare_true.sum()}")
        log.info(f"  n_pred_rare: {is_rare_pred.sum()}")

        results.update({
            'F1': round(f1, 6), 'Precision': round(prec, 6),
            'Recall': round(rec, 6), 'MCC': round(mcc, 6),
            'G_mean': round(gm, 6), 'Kappa': round(kappa, 6),
            'n_true_rare': int(is_rare_true.sum()),
        })

    # Summarize cluster sizes.
    log.info("=== Cluster Distribution ===")
    for k in sorted(counts.keys()):
        flag = " <- RARE" if k in rare_clusters else ""
        log.info(f"  Cluster {k}: {counts[k]} ({counts[k]/N*100:.1f}%){flag}")

    if rare_clusters:
        log.info("=== Rare Cluster Composition ===")
        for k in sorted(rare_clusters):
            mask = (pred_labels == k)
            types = Counter(cell_types[mask])
            log.info(f"  Cluster {k} ({counts[k]} cells):")
            for ct, cnt in types.most_common():
                log.info(f"    {ct}: {cnt}")

        # Summarize detection rates by reference cell type.
        if has_rare_label:
            log.info("=== Per-Type Rare Detection ===")
            type_counts = Counter(cell_types)
            rare_detection = {}
            for ct in sorted(type_counts.keys(), key=lambda x: type_counts[x]):
                ct_total = type_counts[ct]
                if ct_total < N * args.rare_threshold:
                    ct_mask = (cell_types == ct)
                    ct_detected = (is_rare_pred[ct_mask] == 1).sum()
                    rate = ct_detected / ct_total if ct_total > 0 else 0
                    rare_detection[ct] = round(rate, 4)
                    log.info(f"  {ct}: {ct_detected}/{ct_total} ({rate*100:.1f}%)")
            results['rare_detection'] = rare_detection

    # ════════════════════════════════════════════════════
    # Save the results.
    # ════════════════════════════════════════════════════
    log.info("=" * 50)
    log.info("Saving outputs")

    with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    np.save(os.path.join(save_dir, 'embeddings_cl.npy'), Z_cl)
    np.save(os.path.join(save_dir, 'embeddings_fused.npy'), Z_fused)
    np.save(os.path.join(save_dir, 'predictions.npy'), pred_labels)
    np.save(os.path.join(save_dir, 'is_rare_pred.npy'), is_rare_pred)

    # Write result.csv for benchmark evaluation and case studies.
    import pandas as pd
    from pathlib import Path
    data_path_obj = Path(args.data_path)

    try:
        _adata = ad.read_h5ad(str(data_path_obj), backed='r')
        obs_ids = [str(x) for x in _adata.obs_names.tolist()]
        try: _adata.file.close()
        except: pass
    except:
        obs_ids = [f"cell_{i}" for i in range(N)]
    if len(obs_ids) != N:
        obs_ids = [f"cell_{i}" for i in range(N)]

    label_ids = None
    for lf in [data_path_obj.with_name(f"{data_path_obj.stem}_labels.csv"),
               data_path_obj.with_name(f"{data_path_obj.stem}_labels_full.csv"),
               data_path_obj.with_name("labels.csv"),
               data_path_obj.with_name("labels_full.csv")]:
        if lf.exists():
            try:
                _lab = pd.read_csv(lf)
                if "cell_id" in _lab.columns and len(_lab) == N:
                    label_ids = _lab["cell_id"].astype(str).tolist()
                break
            except: pass
    if label_ids is None:
        label_ids = obs_ids

    result_df = pd.DataFrame({
        'cell_id': label_ids,
        'cell_id_obs': obs_ids,
        'predicted_cluster': pred_labels,
        'is_rare_pred': is_rare_pred.astype(int),
        'predicted_label': pred_labels,
        'true_label': cell_types,
    })
    result_df.to_csv(os.path.join(save_dir, 'result.csv'), index=False)

    safe_name = str(getattr(args, 'experiment', 'scRareCell')).replace('/', '_')
    result_df.to_csv(os.path.join(save_dir, f'{safe_name}_result.csv'), index=False)

    # runtime_log.json
    with open(os.path.join(save_dir, 'runtime_log.json'), 'w') as f:
        json.dump({
            'status': 'OK', 'method': 'scRareCell',
            'experiment_name': safe_name,
            'data_path': str(args.data_path),
            'save_dir': save_dir,
            'n_cells': int(N),
            'n_pred_rare': int(is_rare_pred.sum()),
            'time_sec': round(total_time, 1),
            'phase1_time': round(phase_times['phase1'], 1),
            'phase2_time': round(phase_times['phase2'], 1),
            'phase3_time': round(phase_times['phase3'], 1),
            'seed': args.seed, 'z_dim': args.z_dim,
            'n_hvg': args.n_hvg, 'rare_threshold': args.rare_threshold,
        }, f, indent=2)

    log.info(f"Total time: {total_time:.1f}s")
    log.info(f"Results saved to {save_dir}/")
    log.info("Done!")


if __name__ == '__main__':
    main()
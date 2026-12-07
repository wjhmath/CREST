#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基于 68kPBMC 的 MarsGT-style 稀有细胞模拟数据生成。

设计逻辑：
1. 从真实 68kPBMC 数据中按细胞类型抽样；
2. 主细胞类型按原始比例采样；
3. 稀有细胞类型按固定数量采样；
4. 每一类稀有细胞均 <5%；
5. 输出 h5ad、labels.csv、R格式 counts/genes/cells。

输出：
/home/liyang/BioJiaheWang/RARECELL/data/simulated2

运行：
python notebooks/generate_simulated_data_68k.py --n_datasets 10
python notebooks/generate_simulated_data_68k.py --n_datasets 50
"""

import os
import json
import random
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


INPUT_PATH = "/home/liyang/BioJiaheWang/RARECELL/data/chuli/68kPBMC.h5ad"
OUTPUT_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/simulated2"
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def create_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def select_top_variable_genes(adata, n_genes=3000):
    """为了控制 68kPBMC 输出体积，只保留 top variance genes。"""
    print(f"\n[INFO] 选择 top {n_genes} variable genes ...")

    X = adata.X
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
        var = mean_sq - mean ** 2
    else:
        X = np.asarray(X)
        var = X.var(axis=0)

    n_genes = min(n_genes, adata.n_vars)
    top_idx = np.argsort(var)[::-1][:n_genes]
    adata_sub = adata[:, top_idx].copy()

    print(f"[INFO] gene subset: {adata.n_vars} -> {adata_sub.n_vars}")
    return adata_sub


def sample_proportional(cell_type_indices, major_types, rare_types,
                        total_cells, rare_counts, seed=None):
    """
    MarsGT-style:
    major cells 按原始比例采样；
    rare cells 按固定数量采样。
    不允许 replacement，避免重复细胞导致图结构异常。
    """
    if seed is not None:
        set_seed(seed)

    sampled_indices = []
    sampled_labels = []

    n_rare_total = sum(rare_counts.values())
    n_major_total = total_cells - n_rare_total

    major_orig = {ct: len(cell_type_indices[ct]) for ct in major_types}
    total_orig = sum(major_orig.values())

    major_sample = {}
    for ct in major_types:
        major_sample[ct] = int(n_major_total * major_orig[ct] / total_orig)

    diff = n_major_total - sum(major_sample.values())
    if diff != 0:
        max_type = max(major_sample, key=major_sample.get)
        major_sample[max_type] += diff

    for ct in major_types:
        n = major_sample[ct]
        available = cell_type_indices[ct]
        if len(available) < n:
            raise ValueError(f"Major type {ct} only has {len(available)} cells, need {n}.")
        selected = np.random.choice(available, n, replace=False)
        sampled_indices.extend(selected.tolist())
        sampled_labels.extend([ct] * n)

    for ct in rare_types:
        n = rare_counts[ct]
        available = cell_type_indices[ct]
        if len(available) < n:
            raise ValueError(f"Rare type {ct} only has {len(available)} cells, need {n}.")
        selected = np.random.choice(available, n, replace=False)
        sampled_indices.extend(selected.tolist())
        sampled_labels.extend([ct] * n)

    return np.array(sampled_indices), np.array(sampled_labels), major_sample


def save_dataset(adata, indices, labels, output_dir, dataset_id, rare_types, meta):
    sub_adata = adata[indices].copy()

    # 统一 cell_id，避免 R/Python 方法 ID 不一致
    old_names = sub_adata.obs_names.astype(str).tolist()
    new_names = [f"cell_{i}" for i in range(sub_adata.n_obs)]
    sub_adata.obs_names = new_names

    sub_adata.obs["true_label"] = labels
    sub_adata.obs["cell_type"] = labels
    sub_adata.obs["is_rare"] = [1 if x in rare_types else 0 for x in labels]
    sub_adata.obs["cell_id_alt"] = old_names
    sub_adata.uns["rare_types"] = list(rare_types)
    sub_adata.uns["simulation_meta"] = meta

    prefix = f"dataset_{dataset_id:03d}"
    output_dir = Path(output_dir)

    sub_adata.write_h5ad(output_dir / f"{prefix}.h5ad")

    if sparse.issparse(sub_adata.X):
        expr_matrix = sub_adata.X.toarray()
    else:
        expr_matrix = np.asarray(sub_adata.X)

    expr_matrix = np.rint(expr_matrix).astype(np.int32)
    expr_matrix[expr_matrix < 0] = 0

    labels_df = pd.DataFrame({
        "cell_id": new_names,
        "cell_id_alt": old_names,
        "true_label": labels,
        "cell_type": labels,
        "is_rare": sub_adata.obs["is_rare"].astype(int).values
    })

    labels_df.to_csv(output_dir / f"{prefix}_labels.csv", index=False)
    labels_df.to_csv(output_dir / f"{prefix}_labels_full.csv", index=False)
    labels_df[["cell_id", "true_label", "is_rare"]].to_csv(
        output_dir / f"{prefix}_labels_cellN.csv", index=False
    )
    labels_df[["cell_id", "cell_id_alt", "true_label", "is_rare"]].to_csv(
        output_dir / f"{prefix}_labels_barcode.csv", index=False
    )

    # R 格式
    r_dir = Path(create_dir(output_dir / f"{prefix}_R"))
    np.savetxt(r_dir / "counts.txt", expr_matrix.T, fmt="%d", delimiter="\t")

    with open(r_dir / "labels.txt", "w") as f:
        for label in labels:
            f.write(f"{label}\n")

    with open(r_dir / "is_rare.txt", "w") as f:
        for ir in sub_adata.obs["is_rare"].astype(int).values:
            f.write(f"{int(ir)}\n")

    with open(r_dir / "genes.txt", "w") as f:
        for gene in sub_adata.var_names:
            f.write(f"{gene}\n")

    with open(r_dir / "cells.txt", "w") as f:
        for cell in new_names:
            f.write(f"{cell}\n")

    return sub_adata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=INPUT_PATH)
    parser.add_argument("--output", default=OUTPUT_DIR)
    parser.add_argument("--n_datasets", type=int, default=10)
    parser.add_argument("--n_genes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)

    print("=" * 70)
    print("68kPBMC MarsGT-style simulated2 generation")
    print("=" * 70)
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"N datasets per scenario: {args.n_datasets}")
    print(f"N genes: {args.n_genes}")
    print("=" * 70)

    create_dir(args.output)

    adata = sc.read_h5ad(args.input)
    adata.obs["cell_type"] = adata.obs["cell_type"].astype(str)
    print(f"\n原始数据: {adata.n_obs} cells × {adata.n_vars} genes")

    adata = select_top_variable_genes(adata, n_genes=args.n_genes)

    cell_types = adata.obs["cell_type"].values
    type_counts = Counter(cell_types)
    sorted_types = [x[0] for x in sorted(type_counts.items(), key=lambda x: x[1], reverse=True)]

    print("\n细胞类型分布:")
    for ct in sorted_types:
        n = type_counts[ct]
        print(f"{ct:<35} {n:>8} ({n / adata.n_obs * 100:5.2f}%)")

    cell_type_indices = {
        ct: np.where(cell_types == ct)[0].tolist()
        for ct in sorted_types
    }

    # 根据 68kPBMC 实际标签固定设计
    # 不用 CD4+ T Helper2，因为只有 19 个
    scenarios = {
        "Sim2-PBMC-1": {
            "desc": "4 major + 1 rare, CD34+ rare = 3%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 150}
        },

        "Sim2-PBMC-2": {
            "desc": "8 major + 1 rare, CD34+ rare = 3%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B",
                "CD14+ Monocyte",
                "CD4+/CD45RO+ Memory",
                "CD4+/CD45RA+/CD25- Naive T"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 150}
        },

        "Sim2-PBMC-3": {
            "desc": "6 major + 3 rare, each rare <5%, total rare = 4.5%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B",
                "CD4+/CD45RO+ Memory"
            ],
            "rare": ["CD34+", "Dendritic", "CD14+ Monocyte"],
            "rare_counts": {
                "CD34+": 75,
                "Dendritic": 75,
                "CD14+ Monocyte": 75
            }
        },

        "Sim2-Ratio-1": {
            "desc": "5 major + 1 rare, CD34+ rare = 1%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 50}
        },

        "Sim2-Ratio-2": {
            "desc": "5 major + 1 rare, CD34+ rare = 2%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 100}
        },

        "Sim2-Ratio-3": {
            "desc": "5 major + 1 rare, CD34+ rare = 3%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 150}
        },

        "Sim2-Ratio-4": {
            "desc": "5 major + 1 rare, CD34+ rare = 4%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 200}
        },

        "Sim2-Hard-DCMono": {
            "desc": "hard case: Dendritic rare with Monocyte in major cells",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD14+ Monocyte"
            ],
            "rare": ["Dendritic"],
            "rare_counts": {"Dendritic": 150}
        },

        "Sim2-Hard-Complex1": {
            "desc": "8 major + 1 rare, CD34+ rare = 1%",
            "total": 5000,
            "major": [
                "CD8+/CD45RA+ Naive Cytotoxic",
                "CD4+/CD25 T Reg",
                "CD8+ Cytotoxic T",
                "CD56+ NK",
                "CD19+ B",
                "CD14+ Monocyte",
                "CD4+/CD45RO+ Memory",
                "CD4+/CD45RA+/CD25- Naive T"
            ],
            "rare": ["CD34+"],
            "rare_counts": {"CD34+": 50}
        },
    }

    # 检查所有类型是否存在
    for name, cfg in scenarios.items():
        for ct in cfg["major"] + cfg["rare"]:
            if ct not in cell_type_indices:
                raise ValueError(f"{name}: cell type not found: {ct}")
        for rt, rn in cfg["rare_counts"].items():
            if len(cell_type_indices[rt]) < rn:
                raise ValueError(f"{name}: rare type {rt} has {len(cell_type_indices[rt])}, need {rn}")

    all_meta = {}

    for scenario_name, cfg in scenarios.items():
        print(f"\n>>> {scenario_name}: {cfg['desc']}")
        scenario_dir = create_dir(Path(args.output) / scenario_name)

        dataset_meta = []

        for i in tqdm(range(args.n_datasets), desc="生成"):
            seed = args.seed + i
            indices, labels, major_sample = sample_proportional(
                cell_type_indices=cell_type_indices,
                major_types=cfg["major"],
                rare_types=cfg["rare"],
                total_cells=cfg["total"],
                rare_counts=cfg["rare_counts"],
                seed=seed
            )

            shuffle_idx = np.random.permutation(len(indices))
            indices = indices[shuffle_idx]
            labels = labels[shuffle_idx]

            meta = {
                "scenario": scenario_name,
                "desc": cfg["desc"],
                "total_cells": cfg["total"],
                "major_types": cfg["major"],
                "rare_types": cfg["rare"],
                "rare_counts": cfg["rare_counts"],
                "major_sample_counts": major_sample,
                "seed": seed
            }

            sub = save_dataset(
                adata=adata,
                indices=indices,
                labels=labels,
                output_dir=scenario_dir,
                dataset_id=i,
                rare_types=cfg["rare"],
                meta=meta
            )

            dataset_meta.append({
                "dataset": f"dataset_{i:03d}",
                "n_cells": int(sub.n_obs),
                "n_rare": int(sub.obs["is_rare"].sum()),
                "rare_fraction": float(sub.obs["is_rare"].mean()),
                "seed": seed
            })

        scenario_meta = {
            "name": scenario_name,
            "desc": cfg["desc"],
            "total_cells": cfg["total"],
            "major_types": cfg["major"],
            "rare_types": cfg["rare"],
            "rare_counts": cfg["rare_counts"],
            "n_datasets": args.n_datasets,
            "datasets": dataset_meta
        }

        with open(Path(scenario_dir) / "meta.json", "w") as f:
            json.dump(scenario_meta, f, indent=2, ensure_ascii=False)

        all_meta[scenario_name] = scenario_meta
        print("完成")

    with open(Path(args.output) / "all_scenarios.json", "w") as f:
        json.dump(all_meta, f, indent=2, ensure_ascii=False)

    summary_rows = []
    for name, meta in all_meta.items():
        rare_total = sum(meta["rare_counts"].values())
        summary_rows.append({
            "scenario": name,
            "total_cells": meta["total_cells"],
            "n_major_types": len(meta["major_types"]),
            "n_rare_types": len(meta["rare_types"]),
            "rare_total": rare_total,
            "rare_fraction": rare_total / meta["total_cells"],
            "rare_types": ";".join(meta["rare_types"]),
            "desc": meta["desc"]
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(Path(args.output) / "simulated2_summary.csv", index=False)

    print("\n" + "=" * 70)
    print("模拟数据生成完成")
    print("=" * 70)
    print(summary.to_string(index=False))
    print(f"\n输出: {args.output}")


if __name__ == "__main__":
    main()

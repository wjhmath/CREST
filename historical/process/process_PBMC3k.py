#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理PBMC3k数据集 - 9种细胞类型
从pbmc3k_processed获取标签，用CCR7拆分CD4 T为Naive/Memory
"""

import scanpy as sc
import numpy as np
from scipy.sparse import csr_matrix
import os

DATA_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/PBMC3k/filtered_gene_bc_matrices/hg19"
OUTPUT_PATH = "/home/liyang/BioJiaheWang/RARECELL/data/chuli/PBMC3k.h5ad"

print("=" * 60)
print("处理PBMC3k数据集 - 9种细胞类型")
print("=" * 60)

# 1. 加载原始数据
print("\n[1/4] 加载原始数据...")
adata_raw = sc.datasets.pbmc3k()
print(f"  原始: {adata_raw.shape[0]} cells × {adata_raw.shape[1]} genes")

# 2. 加载processed获取标签
print("\n[2/4] 加载pbmc3k_processed获取标签...")
adata_proc = sc.datasets.pbmc3k_processed()
label_map = adata_proc.obs['louvain'].to_dict()

# 3. 映射标签到原始数据
print("\n[3/4] 映射标签...")
common_cells = [bc for bc in adata_raw.obs_names if bc in label_map]
adata = adata_raw[common_cells, :].copy()
adata.obs['cell_type'] = [str(label_map[bc]) for bc in adata.obs_names]
print(f"  匹配: {len(common_cells)} cells")

# 4. 拆分CD4 T cells为Naive和Memory (用CCR7)
print("\n[4/4] 拆分CD4 T cells...")

# 标准化用于marker基因判断
adata_norm = adata.copy()
sc.pp.normalize_total(adata_norm, target_sum=1e4)
sc.pp.log1p(adata_norm)

# 获取CCR7表达
cd4_mask = adata.obs['cell_type'] == 'CD4 T cells'
cd4_cells = adata.obs_names[cd4_mask]

if 'CCR7' in adata_norm.var_names:
    ccr7_expr = adata_norm[cd4_cells, 'CCR7'].X
    if hasattr(ccr7_expr, 'toarray'):
        ccr7_expr = ccr7_expr.toarray().flatten()
    
    # CCR7高表达 -> Naive, 低表达 -> Memory
    ccr7_median = np.median(ccr7_expr[ccr7_expr > 0]) if np.any(ccr7_expr > 0) else 0.5
    
    for i, bc in enumerate(cd4_cells):
        if ccr7_expr[i] > ccr7_median:
            adata.obs.loc[bc, 'cell_type'] = 'Naive CD4 T'
        else:
            adata.obs.loc[bc, 'cell_type'] = 'Memory CD4 T'
    
    print(f"  CCR7阈值: {ccr7_median:.3f}")

# 确保稀疏矩阵
if not isinstance(adata.X, csr_matrix):
    adata.X = csr_matrix(adata.X)

# 统计
print("\n细胞类型分布:")
print("-" * 45)
cell_counts = adata.obs['cell_type'].value_counts()
for ct in cell_counts.index:
    cnt = cell_counts[ct]
    pct = cnt / len(adata) * 100
    rare = "⭐稀有" if pct < 5 else ""
    print(f"  {ct}: {cnt} ({pct:.2f}%) {rare}")

# 保存
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
adata.write(OUTPUT_PATH)

print(f"\n✅ 保存到: {OUTPUT_PATH}")
print(f"   {adata.shape[0]} cells × {adata.shape[1]} genes")
print(f"   {adata.obs['cell_type'].nunique()} 种细胞类型")

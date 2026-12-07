#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
步骤2: 合并原始PBMC3k数据与Seurat官方标签
生成最终的h5ad文件 (原始counts + 9种细胞类型)
"""

import scanpy as sc
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
import os

# 配置路径
DATA_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/PBMC3k/filtered_gene_bc_matrices/hg19"
LABEL_CSV = "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/PBMC3k/pbmc3k_seurat_annotations.csv"
OUTPUT_PATH = "/home/liyang/BioJiaheWang/RARECELL/data/chuli/PBMC3k.h5ad"

print("=" * 60)
print("步骤2: 合并原始数据与Seurat官方标签")
print("=" * 60)

# 1. 读取原始10x数据
print("\n[1/3] 读取原始10x数据...")
adata = sc.read_10x_mtx(DATA_DIR, var_names='gene_symbols', cache=False)
adata.var_names_make_unique()
print(f"  原始: {adata.shape[0]} cells × {adata.shape[1]} genes")

# 2. 读取Seurat官方标签
print("\n[2/3] 读取Seurat官方标签...")
labels_df = pd.read_csv(LABEL_CSV)
print(f"  标签数: {len(labels_df)}")

# 统计
print("\n  Seurat官方细胞类型分布:")
for ct, cnt in labels_df['cell_type'].value_counts().items():
    print(f"    {ct}: {cnt}")

# 创建barcode到cell_type的映射
label_map = dict(zip(labels_df['barcode'], labels_df['cell_type']))

# 3. 合并数据
print("\n[3/3] 合并数据...")

# 筛选有标签的细胞
common_cells = [bc for bc in adata.obs_names if bc in label_map]
print(f"  匹配细胞: {len(common_cells)}")

adata = adata[common_cells, :].copy()
adata.obs['cell_type'] = [label_map[bc] for bc in adata.obs_names]

# 确保稀疏矩阵
if not isinstance(adata.X, csr_matrix):
    adata.X = csr_matrix(adata.X)

# 统计
print("\n最终细胞类型分布:")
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
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 GSE115469 (MacParland) 数据集
人类肝脏单细胞图谱
"""

import scanpy as sc
import pandas as pd
import numpy as np
import os
from scipy.sparse import csr_matrix

# ============ 路径设置 ============
BASE_DIR = "/home/liyang/BioJiaheWang/RARECELL/data"
RAW_DIR = os.path.join(BASE_DIR, "yuanshi/GSE115469")
DATA_FILE = os.path.join(RAW_DIR, "GSE115469_Data.csv.gz")
ANNO_FILE = os.path.join(RAW_DIR, "GSE115469_CellClusterType.txt.gz")
OUTPUT_FILE = os.path.join(BASE_DIR, "chuli/GSE115469.h5ad")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("="*60)
print("处理 GSE115469 (MacParland) 数据集")
print("人类肝脏单细胞图谱")
print("="*60)

# ============ 1. 读取注释文件 ============
print("\n[Step 1] 读取注释文件...")
anno = pd.read_csv(ANNO_FILE, sep='\t', compression='gzip', index_col='CellName')
print(f"注释: {anno.shape[0]} cells")
print(f"列名: {anno.columns.tolist()}")
print(f"\n细胞类型分布:\n{anno['CellType'].value_counts()}")

# ============ 2. 读取表达矩阵 ============
print("\n[Step 2] 读取表达矩阵 (这可能需要1-2分钟)...")
df = pd.read_csv(DATA_FILE, index_col=0, compression='gzip')
print(f"表达矩阵: {df.shape[0]} genes × {df.shape[1]} cells")

# ============ 3. 匹配细胞 ============
print("\n[Step 3] 匹配细胞...")
common_cells = df.columns.intersection(anno.index)
print(f"匹配: {len(common_cells)} / {anno.shape[0]} cells ({100*len(common_cells)/anno.shape[0]:.1f}%)")

# 过滤并对齐
df = df[list(common_cells)]
anno = anno.loc[list(common_cells)]

# ============ 4. 创建AnnData ============
print("\n[Step 4] 创建AnnData...")

# 转置: Gene × Cell -> Cell × Gene，转为稀疏矩阵
X_sparse = csr_matrix(df.values.T.astype(np.float32))

adata = sc.AnnData(X=X_sparse)
adata.obs_names = df.columns.tolist()
adata.var_names = df.index.tolist()

# 添加注释
for col in anno.columns:
    adata.obs[col] = anno[col].values

adata.obs['cell_type'] = adata.obs['CellType']

print(f"AnnData: {adata.shape[0]} cells × {adata.shape[1]} genes")

# ============ 5. 质量控制 ============
print("\n[Step 5] 质量控制...")
adata.obs['n_genes'] = np.asarray((adata.X > 0).sum(axis=1)).flatten()
adata.obs['n_counts'] = np.asarray(adata.X.sum(axis=1)).flatten()

sc.pp.filter_genes(adata, min_cells=3)
print(f"过滤后: {adata.shape[0]} cells × {adata.shape[1]} genes")

# ============ 6. 保存 ============
print(f"\n[Step 6] 保存...")

adata.uns['dataset_info'] = {
    'name': 'MacParland',
    'GEO': 'GSE115469',
    'organism': 'Homo sapiens',
    'tissue': 'Liver',
    'technology': '10X Genomics',
    'reference': 'MacParland et al. Nat Commun 2018',
    'PMID': '30348985'
}

adata.write(OUTPUT_FILE)

print("\n" + "="*60)
print("处理完成!")
print("="*60)
print(f"输出: {OUTPUT_FILE}")
print(f"细胞数: {adata.shape[0]}")
print(f"基因数: {adata.shape[1]}")
print(f"细胞类型数: {adata.obs['cell_type'].nunique()}")
print("\n细胞类型分布:")
print(adata.obs['cell_type'].value_counts())
print("="*60)
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 GSE103322 (HNSCC/Puram) 数据集
只保留非恶性细胞 (non-malignant cells)，与scCAD论文一致
"""

import scanpy as sc
import pandas as pd
import numpy as np
import os
from scipy.sparse import csr_matrix

# ============ 路径设置 ============
BASE_DIR = "/home/liyang/BioJiaheWang/RARECELL/data"
RAW_DIR = os.path.join(BASE_DIR, "yuanshi/GSE103322")
DATA_FILE = os.path.join(RAW_DIR, "GSE103322_HNSCC_all_data.txt.gz")
OUTPUT_FILE = os.path.join(BASE_DIR, "chuli/GSE103322.h5ad")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("="*60)
print("处理 GSE103322 (Puram) 数据集")
print("头颈癌 - 仅非恶性细胞 (与scCAD一致)")
print("="*60)

# ============ 1. 读取整个文件 ============
print("\n[Step 1] 读取完整文件...")

df_all = pd.read_csv(DATA_FILE, sep='\t', compression='gzip', index_col=0, low_memory=False)
print(f"原始矩阵: {df_all.shape[0]} rows × {df_all.shape[1]} cells")

meta_rows = ['processed by Maxima enzyme', 'Lymph node', 
             'classified  as cancer cell', 'classified as non-cancer cells',
             'non-cancer cell type']

# ============ 2. 提取元数据 ============
print("\n[Step 2] 提取元数据...")

meta_df = df_all.loc[meta_rows].T
meta_df.columns = ['processed_by_Maxima', 'Lymph_node', 'cancer_cell', 
                   'non_cancer_cell', 'non_cancer_type']
print(f"元数据: {meta_df.shape[0]} cells")

# ============ 3. 过滤：只保留非癌细胞 ============
print("\n[Step 3] 过滤非癌细胞 (与scCAD一致)...")

# 只保留 non_cancer_cell == 1 的细胞
meta_df['non_cancer_cell'] = meta_df['non_cancer_cell'].astype(str)
non_cancer_mask = meta_df['non_cancer_cell'].isin(['1', '1.0'])
meta_df = meta_df[non_cancer_mask]

print(f"非癌细胞数: {meta_df.shape[0]}")

# ============ 4. 确定细胞类型 ============
print("\n[Step 4] 确定细胞类型...")

def get_cell_type(row):
    ct = str(row['non_cancer_type']).strip()
    if ct.startswith('-'):
        ct = ct[1:]
    if ct in ['0', '0.0', 'nan', '', 'None']:
        return 'Unknown'
    return ct

meta_df['cell_type'] = meta_df.apply(get_cell_type, axis=1)

# 排除Unknown
meta_df = meta_df[meta_df['cell_type'] != 'Unknown']
print(f"有效非癌细胞数: {meta_df.shape[0]}")

print(f"\n细胞类型分布:")
print(meta_df['cell_type'].value_counts())

# ============ 5. 提取表达矩阵 ============
print("\n[Step 5] 提取表达矩阵...")

df = df_all.drop(meta_rows, errors='ignore')
df.index = df.index.str.strip("'")

# 只保留非癌细胞
df = df[meta_df.index.tolist()]

print(f"表达矩阵: {df.shape[0]} genes × {df.shape[1]} cells")

# ============ 6. 创建AnnData ============
print("\n[Step 6] 创建AnnData...")

X_sparse = csr_matrix(df.values.astype(np.float32).T)

adata = sc.AnnData(X=X_sparse)
adata.obs_names = df.columns.tolist()
adata.var_names = df.index.tolist()

adata.obs['cell_type'] = meta_df['cell_type'].astype(str).values

print(f"AnnData: {adata.shape[0]} cells × {adata.shape[1]} genes")

# ============ 7. 质量控制 ============
print("\n[Step 7] 质量控制...")
adata.obs['n_genes'] = np.asarray((adata.X > 0).sum(axis=1)).flatten()
adata.obs['n_counts'] = np.asarray(adata.X.sum(axis=1)).flatten()

n_genes_before = adata.shape[1]
#sc.pp.filter_genes(adata, min_cells=3)  # 不过滤，与scCAD一致
print(f"基因过滤: {n_genes_before} -> {adata.shape[1]}")

# ============ 8. 保存 ============
print(f"\n[Step 8] 保存...")

adata.uns['dataset_info'] = {
    'name': 'Puram',
    'GEO': 'GSE103322',
    'organism': 'Homo sapiens',
    'tissue': 'Head and Neck Cancer (non-malignant cells only)',
    'technology': 'Smart-seq2',
    'reference': 'Puram et al. Cell 2017',
    'PMID': '29198524',
    'n_patients': '18',
    'note': 'Only non-malignant cells, consistent with scCAD paper'
}

adata.write(OUTPUT_FILE)

print("\n" + "="*60)
print("处理完成!")
print("="*60)
print(f"输出文件: {OUTPUT_FILE}")
print(f"细胞数: {adata.shape[0]} (scCAD标注: 3363)")
print(f"基因数: {adata.shape[1]} (scCAD标注: 23686)")
print(f"细胞类型数: {adata.obs['cell_type'].nunique()} (scCAD标注: 8)")

print("\n细胞类型分布:")
print(adata.obs['cell_type'].value_counts())

print("\n稀有细胞类型 (占比 < 2%):")
total = len(adata)
for ct, count in adata.obs['cell_type'].value_counts().items():
    pct = 100 * count / total
    if pct < 2:
        print(f"  {ct}: {count} ({pct:.2f}%)")

print("="*60)
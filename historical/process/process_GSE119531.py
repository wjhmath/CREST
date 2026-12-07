#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 GSE119531 (UUOkidney) 数据集 - 不过滤基因版本
"""

import scanpy as sc
import pandas as pd
import numpy as np
import os
from scipy.sparse import csr_matrix

# ============ 路径设置 ============
BASE_DIR = "/home/liyang/BioJiaheWang/RARECELL/data"
RAW_DIR = os.path.join(BASE_DIR, "yuanshi/GSE119531")
DATA_FILE = os.path.join(RAW_DIR, "GSE119531_UUO.dge.txt.gz")
ANNO_FILE = os.path.join(RAW_DIR, "GSE119531_UUO.cell.annotation.txt.gz")
OUTPUT_FILE = os.path.join(BASE_DIR, "chuli/GSE119531.h5ad")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("="*60)
print("处理 GSE119531 (UUOkidney) 数据集")
print("小鼠肾纤维化模型 - 不过滤基因版本")
print("="*60)

# ============ 1. 读取注释文件 ============
print("\n[Step 1] 读取注释文件...")
anno = pd.read_csv(ANNO_FILE, sep='\t', compression='gzip', 
                   index_col='CellBarcode', encoding='latin-1')
print(f"注释: {anno.shape[0]} cells")
print(f"\n细胞类型分布:\n{anno['CellType'].value_counts()}")

# ============ 2. 读取表达矩阵 ============
print("\n[Step 2] 读取表达矩阵...")
df = pd.read_csv(DATA_FILE, sep='\t', compression='gzip', index_col=0)
print(f"表达矩阵: {df.shape[0]} genes × {df.shape[1]} cells")

# ============ 3. 处理Barcode格式差异 ============
print("\n[Step 3] 匹配Barcode...")

def extract_barcode(s):
    return s.split('_')[-1]

df_barcode_map = {extract_barcode(col): col for col in df.columns}
anno_barcode_map = {extract_barcode(idx): idx for idx in anno.index}

common_barcodes = set(df_barcode_map.keys()) & set(anno_barcode_map.keys())
print(f"匹配: {len(common_barcodes)} / {anno.shape[0]} cells")

df_cols = [df_barcode_map[bc] for bc in common_barcodes]
anno_idxs = [anno_barcode_map[bc] for bc in common_barcodes]

# ============ 4. 创建AnnData ============
print("\n[Step 4] 创建AnnData...")

X_sparse = csr_matrix(df[df_cols].values.T.astype(np.float32))

adata = sc.AnnData(X=X_sparse)
adata.obs_names = df_cols
adata.var_names = df.index.tolist()

adata.obs['CellType'] = anno.loc[anno_idxs, 'CellType'].values
adata.obs['cell_type'] = adata.obs['CellType']

print(f"AnnData: {adata.shape[0]} cells × {adata.shape[1]} genes")

# ============ 5. 质量控制（不过滤基因） ============
print("\n[Step 5] 质量控制...")
adata.obs['n_genes'] = np.asarray((adata.X > 0).sum(axis=1)).flatten()
adata.obs['n_counts'] = np.asarray(adata.X.sum(axis=1)).flatten()

# 不过滤基因！与scCAD一致
# sc.pp.filter_genes(adata, min_cells=3)

print(f"最终: {adata.shape[0]} cells × {adata.shape[1]} genes")

# ============ 6. 保存 ============
print(f"\n[Step 6] 保存...")

adata.uns['dataset_info'] = {
    'name': 'UUOkidney',
    'GEO': 'GSE119531',
    'organism': 'Mus musculus',
    'tissue': 'Kidney (UUO fibrosis model, day 14)',
    'technology': '10X Chromium',
    'reference': 'Wu et al. J Am Soc Nephrol 2019',
    'PMID': '30510133',
    'note': '不过滤基因，与scCAD一致'
}

adata.write(OUTPUT_FILE)

# ============ 7. 验证 ============
print("\n" + "="*60)
print("处理完成! 与scCAD对比:")
print("="*60)
print(f"细胞数: {adata.shape[0]} (scCAD: 6147)")
print(f"基因数: {adata.shape[1]} (scCAD: 21516)")
print(f"类型数: {adata.obs['cell_type'].nunique()} (scCAD: 17)")

match_cells = "✓" if adata.shape[0] == 6147 else "✗"
match_genes = "✓" if adata.shape[1] == 21516 else "✗"
match_types = "✓" if adata.obs['cell_type'].nunique() == 17 else "✗"

print(f"\n验证: 细胞数 {match_cells}, 基因数 {match_genes}, 类型数 {match_types}")

print("\n细胞类型分布:")
print(adata.obs['cell_type'].value_counts())
print("="*60)
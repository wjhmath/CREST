#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 GSE67835 (Darmanis) 数据集
人类大脑单细胞图谱
"""

import scanpy as sc
import pandas as pd
import numpy as np
import os
import gzip
from scipy.sparse import csr_matrix
from tqdm import tqdm

BASE_DIR = "/home/liyang/BioJiaheWang/RARECELL/data"
RAW_DIR = os.path.join(BASE_DIR, "yuanshi/GSE67835")
OUTPUT_FILE = os.path.join(BASE_DIR, "chuli/GSE67835.h5ad")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("="*60)
print("处理 GSE67835 (Darmanis) 数据集")
print("人类大脑单细胞图谱")
print("="*60)

# ============ 1. 读取细胞类型注释 ============
print("\n[Step 1] 读取细胞类型注释...")

anno = pd.read_csv(os.path.join(RAW_DIR, "gsm_celltype.txt"), 
                   sep='\t', header=None, names=['GSM', 'cell_type'])
anno['cell_type'] = anno['cell_type'].str.strip()
print(f"注释: {len(anno)} cells")
print(f"\n细胞类型分布:")
print(anno['cell_type'].value_counts())

# ============ 2. 合并所有单细胞文件 ============
print("\n[Step 2] 合并所有单细胞文件...")

# 获取所有CSV文件
csv_files = sorted([f for f in os.listdir(RAW_DIR) if f.endswith('.csv.gz')])
print(f"找到 {len(csv_files)} 个文件")

# 读取第一个文件获取基因列表
first_file = os.path.join(RAW_DIR, csv_files[0])
with gzip.open(first_file, 'rt') as f:
    first_df = pd.read_csv(f, sep='\t', header=None, names=['gene', 'expr'])
gene_names = first_df['gene'].tolist()
print(f"基因数: {len(gene_names)}")

# 合并所有文件
expr_data = []
cell_ids = []

for csv_file in tqdm(csv_files, desc="读取文件"):
    # 提取GSM ID
    gsm_id = csv_file.split('_')[0]
    cell_ids.append(gsm_id)
    
    # 读取表达值
    file_path = os.path.join(RAW_DIR, csv_file)
    with gzip.open(file_path, 'rt') as f:
        df = pd.read_csv(f, sep='\t', header=None, names=['gene', 'expr'])
    expr_data.append(df['expr'].values)

# 转换为矩阵
expr_matrix = np.array(expr_data, dtype=np.float32)
print(f"\n表达矩阵: {expr_matrix.shape[0]} cells × {expr_matrix.shape[1]} genes")

# ============ 3. 匹配细胞类型 ============
print("\n[Step 3] 匹配细胞类型...")

# 创建GSM到cell_type的映射
gsm_to_type = dict(zip(anno['GSM'], anno['cell_type']))

cell_types = []
for gsm in cell_ids:
    ct = gsm_to_type.get(gsm, 'Unknown')
    cell_types.append(ct)

# 检查匹配
matched = sum(1 for ct in cell_types if ct != 'Unknown')
print(f"匹配: {matched}/{len(cell_ids)} ({100*matched/len(cell_ids):.1f}%)")

# ============ 4. 创建AnnData ============
print("\n[Step 4] 创建AnnData...")

X_sparse = csr_matrix(expr_matrix)

adata = sc.AnnData(X=X_sparse)
adata.obs_names = pd.Index(cell_ids)
adata.var_names = pd.Index(gene_names)

# 修复重复
adata.var_names_make_unique()

adata.obs['cell_type'] = cell_types

print(f"AnnData: {adata.shape}")

# ============ 5. 保存 ============
print("\n[Step 5] 保存...")

adata.uns['dataset_info'] = {
    'name': 'Darmanis',
    'GEO': 'GSE67835',
    'organism': 'Homo sapiens',
    'tissue': 'Brain cortex (adult + fetal)',
    'technology': 'Fluidigm C1',
    'reference': 'Darmanis et al. PNAS 2015',
    'PMID': '26060301'
}

adata.write(OUTPUT_FILE)

# ============ 6. 验证 ============
print("\n" + "="*60)
print("处理完成!")
print("="*60)
print(f"细胞数: {adata.shape[0]}")
print(f"基因数: {adata.shape[1]}")
print(f"类型数: {adata.obs['cell_type'].nunique()}")

print("\n细胞类型分布:")
print(adata.obs['cell_type'].value_counts())

print("\n稀有细胞类型 (占比 < 5%):")
total = len(adata)
for ct, count in adata.obs['cell_type'].value_counts().items():
    pct = 100 * count / total
    if pct < 5:
        print(f"  {ct}: {count} ({pct:.2f}%)")

print("="*60)
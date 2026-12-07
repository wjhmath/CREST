#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 GSE45719 (Deng) 数据集
小鼠早期胚胎发育单细胞图谱
"""

import scanpy as sc
import pandas as pd
import numpy as np
import os
import gzip
from scipy.sparse import csr_matrix
from tqdm import tqdm

BASE_DIR = "/home/liyang/BioJiaheWang/RARECELL/data"
RAW_DIR = os.path.join(BASE_DIR, "yuanshi/GSE45719")
OUTPUT_FILE = os.path.join(BASE_DIR, "chuli/GSE45719.h5ad")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("="*60)
print("处理 GSE45719 (Deng) 数据集")
print("小鼠早期胚胎发育单细胞图谱")
print("="*60)

# ============ 1. 获取单细胞文件列表 ============
print("\n[Step 1] 获取单细胞文件列表...")

all_files = sorted([f for f in os.listdir(RAW_DIR) if f.endswith('_expression.txt.gz')])
print(f"总文件数: {len(all_files)}")

# 过滤bulk RNA和技术重复
sc_files = [f for f in all_files if 'RNA' not in f and 'pooled' not in f and 'split' not in f]
print(f"单细胞文件数: {len(sc_files)}")

# ============ 2. 从文件名提取细胞阶段 ============
print("\n[Step 2] 从文件名提取细胞阶段...")

def extract_stage(filename):
    # GSM1112490_16cell_1-10_expression.txt.gz -> 16cell
    # GSM1112766_zy1_expression.txt.gz -> zygote
    name = filename.replace('_expression.txt.gz', '')
    parts = name.split('_')
    
    # 去掉GSM ID
    stage_parts = parts[1:]
    
    # 提取阶段名
    stage = stage_parts[0]
    
    # 统一命名
    if stage.startswith('zy'):
        return 'zygote'
    elif stage == 'early2cell':
        return 'early_2cell'
    elif stage == 'mid2cell':
        return 'mid_2cell'
    elif stage == 'late2cell':
        return 'late_2cell'
    elif stage == 'C57twocell':
        return 'C57_2cell'
    elif stage == '4cell':
        return '4cell'
    elif stage == '8cell':
        return '8cell'
    elif stage == '16cell':
        return '16cell'
    elif stage == 'earlyblast':
        return 'early_blast'
    elif stage == 'midblast':
        return 'mid_blast'
    elif stage == 'lateblast':
        return 'late_blast'
    elif stage == 'BXC':
        return 'liver'
    elif stage == 'fibroblast':
        return 'fibroblast'
    else:
        return stage

# 提取所有细胞的阶段
cell_stages = [extract_stage(f) for f in sc_files]
stage_counts = pd.Series(cell_stages).value_counts()
print(f"\n细胞阶段分布:")
print(stage_counts)

# ============ 3. 读取并合并所有单细胞文件 ============
print("\n[Step 3] 读取并合并所有单细胞文件...")

# 读取第一个文件获取基因列表
first_file = os.path.join(RAW_DIR, sc_files[0])
with gzip.open(first_file, 'rt') as f:
    first_df = pd.read_csv(f, sep='\t', comment='#')
gene_names = first_df.iloc[:, 0].tolist()
print(f"基因数: {len(gene_names)}")

# 合并所有文件 (使用RPKM值，第3列)
expr_data = []
cell_ids = []

for sc_file in tqdm(sc_files, desc="读取文件"):
    # 提取cell ID
    cell_id = sc_file.split('_expression')[0]
    cell_ids.append(cell_id)
    
    # 读取表达值
    file_path = os.path.join(RAW_DIR, sc_file)
    with gzip.open(file_path, 'rt') as f:
        df = pd.read_csv(f, sep='\t', comment='#')
    # 使用RPKM值（第3列，索引2）
    expr_data.append(df.iloc[:, 2].values)

# 转换为矩阵
expr_matrix = np.array(expr_data, dtype=np.float32)
print(f"\n表达矩阵: {expr_matrix.shape[0]} cells × {expr_matrix.shape[1]} genes")

# ============ 4. 创建AnnData ============
print("\n[Step 4] 创建AnnData...")

X_sparse = csr_matrix(expr_matrix)

adata = sc.AnnData(X=X_sparse)
adata.obs_names = pd.Index(cell_ids)
adata.var_names = pd.Index(gene_names)

# 修复重复基因名
adata.var_names_make_unique()

adata.obs['cell_type'] = cell_stages

print(f"AnnData: {adata.shape}")

# ============ 5. 保存 ============
print("\n[Step 5] 保存...")

adata.uns['dataset_info'] = {
    'name': 'Deng',
    'GEO': 'GSE45719',
    'organism': 'Mus musculus',
    'tissue': 'Early embryo development',
    'technology': 'Smart-seq',
    'reference': 'Deng et al. Science 2014',
    'PMID': '24408435'
}

adata.write(OUTPUT_FILE)

# ============ 6. 验证 ============
print("\n" + "="*60)
print("处理完成!")
print("="*60)
print(f"细胞数: {adata.shape[0]}")
print(f"基因数: {adata.shape[1]}")
print(f"类型数: {adata.obs['cell_type'].nunique()}")

print("\n细胞阶段分布:")
print(adata.obs['cell_type'].value_counts())

print("\n稀有细胞类型 (占比 < 5%):")
total = len(adata)
for ct, count in adata.obs['cell_type'].value_counts().items():
    pct = 100 * count / total
    if pct < 5:
        print(f"  {ct}: {count} ({pct:.2f}%)")

print("="*60)
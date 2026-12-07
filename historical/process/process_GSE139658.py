#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 GSE139658 (iLNs) 数据集 - 不过滤基因版本
"""

import scanpy as sc
import pandas as pd
import numpy as np
import os
import glob
import gzip
from scipy.sparse import csr_matrix, lil_matrix

# ============ 路径设置 ============
BASE_DIR = "/home/liyang/BioJiaheWang/RARECELL/data"
RAW_DIR = os.path.join(BASE_DIR, "yuanshi/GSE139658/raw_dge")
META_FILE = os.path.join(BASE_DIR, "yuanshi/GSE139658/LN_Figure6_Metadata.txt")
OUTPUT_FILE = os.path.join(BASE_DIR, "chuli/GSE139658.h5ad")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("="*60)
print("处理 GSE139658 (iLNs) 数据集 - 不过滤基因版本")
print("="*60)

# ============ 1. 读取注释文件 ============
print("\n[Step 1] 读取注释文件...")

meta = pd.read_csv(META_FILE, sep='\t', index_col=0, skiprows=[1])
print(f"注释文件: {meta.shape[0]} cells, {meta.shape[1]} columns")

meta['barcode_12'] = [idx.split('_')[0] for idx in meta.index]

# ============ 2. 建立样本映射（修复Whole->Undepleted） ============
print("\n[Step 2] 建立样本映射...")

selection_map = {'Depleted': 'Depleted', 'Whole': 'Undepleted'}
meta['selection_fixed'] = meta['Selection'].map(selection_map)
meta['sample_key'] = meta['Mouse.Number'] + '_' + meta['Mouse.Side'] + '_' + meta['selection_fixed']

unique_samples = meta['sample_key'].unique()
print(f"注释文件中的样本组合（修复后）: {len(unique_samples)}")

dge_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.dge.txt.gz")))
print(f"DGE文件数: {len(dge_files)}")

dge_mapping = {}
for f in dge_files:
    basename = os.path.basename(f).replace('.umi.dge.txt.gz', '')
    parts = basename.split('_')
    mouse = parts[2]
    side = parts[3]
    depletion = 'Depleted' if 'Depleted' in parts[4] else 'Undepleted'
    key = f"{mouse}_{side}_{depletion}"
    dge_mapping[key] = f

# ============ 3. 读取DGE数据 ============
print("\n[Step 3] 读取DGE数据...")

with gzip.open(dge_files[0], 'rt') as f:
    header = f.readline().strip().split('\t')
    gene_names = []
    for line in f:
        gene_names.append(line.split('\t')[0])

print(f"基因数: {len(gene_names)}")

n_cells = meta.shape[0]
n_genes = len(gene_names)
expr_matrix = lil_matrix((n_cells, n_genes), dtype=np.float32)

dge_cache = {}

print("正在提取细胞表达数据...")
matched_count = 0

for i, (cell_id, row) in enumerate(meta.iterrows()):
    if i % 1000 == 0:
        print(f"  处理进度: {i}/{n_cells}")
    
    barcode_12 = row['barcode_12']
    sample_key = row['sample_key']
    
    if sample_key not in dge_mapping:
        continue
    
    dge_file = dge_mapping[sample_key]
    
    if dge_file not in dge_cache:
        print(f"  读取: {os.path.basename(dge_file)}")
        df = pd.read_csv(dge_file, sep='\t', index_col=0, compression='gzip')
        df = df.reindex(gene_names, fill_value=0)
        dge_cache[dge_file] = df
    
    df = dge_cache[dge_file]
    
    if barcode_12 in df.columns:
        expr_matrix[i, :] = df[barcode_12].values
        matched_count += 1

print(f"\n匹配结果: {matched_count} / {n_cells} cells")

expr_matrix = csr_matrix(expr_matrix)

# ============ 4. 创建AnnData ============
print("\n[Step 4] 创建AnnData对象...")

adata = sc.AnnData(X=expr_matrix)
adata.obs_names = meta.index.tolist()
adata.var_names = gene_names

for col in meta.columns:
    adata.obs[col] = meta[col].values

adata.obs['cell_type'] = adata.obs['CellType']

# ============ 5. 质量控制（只过滤无数据细胞，不过滤基因） ============
print("\n[Step 5] 质量控制...")

adata.obs['n_genes_detected'] = np.asarray((adata.X > 0).sum(axis=1)).flatten()
adata.obs['n_counts_detected'] = np.asarray(adata.X.sum(axis=1)).flatten()

cells_with_data = adata.obs['n_counts_detected'] > 0
print(f"有表达数据的细胞: {cells_with_data.sum()} / {adata.shape[0]}")

adata = adata[cells_with_data, :].copy()

# 不过滤基因！与scCAD一致
# sc.pp.filter_genes(adata, min_cells=3)

print(f"最终: {adata.shape[0]} cells x {adata.shape[1]} genes")

# ============ 6. 保存 ============
print(f"\n[Step 6] 保存数据...")

adata.uns['dataset_info'] = {
    'name': 'iLNs',
    'GEO': 'GSE139658',
    'SCP': 'SCP1186',
    'organism': 'Mus musculus',
    'tissue': 'inguinal lymph nodes',
    'technology': 'Seq-Well',
    'reference': 'Huang et al. Cell 2021',
    'PMID': '33333021',
    'note': 'scCAD论文标注为GSE139600，实际为GSE139658; 未过滤基因'
}

adata.write(OUTPUT_FILE)

# ============ 7. 验证 ============
print("\n" + "="*60)
print("处理完成! 与scCAD对比:")
print("="*60)
print(f"细胞数: {adata.shape[0]} (scCAD: 9662)")
print(f"基因数: {adata.shape[1]} (scCAD: 25929)")
print(f"类型数: {adata.obs['cell_type'].nunique()} (scCAD: 24)")

match_cells = "✓" if adata.shape[0] == 9662 else "✗"
match_types = "✓" if adata.obs['cell_type'].nunique() == 24 else "✗"

print(f"\n验证: 细胞数 {match_cells}, 类型数 {match_types}")
print("\n细胞类型分布:")
print(adata.obs['cell_type'].value_counts())
print("="*60)
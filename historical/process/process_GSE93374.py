# -*- coding: utf-8 -*-
import pandas as pd
import scanpy as sc
import numpy as np
import os
import sys

# ================= 配置 =================
dge_file = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE93374_Merged_all_020816_DGE.txt.gz'
meta_file = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE93374_cell_metadata.txt.gz'
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE93374.h5ad'

print("=== 开始处理 GSE93374 (修正版) ===")

# 1. 读取矩阵
print("1. 读取矩阵...")
df = pd.read_csv(dge_file, sep='\t', index_col=0)
if df.shape[0] > df.shape[1]:
    print("   转置矩阵 (Gene x Cell -> Cell x Gene)...")
    df = df.T

# 2. 读取元数据
print("2. 读取元数据...")
meta = pd.read_csv(meta_file, sep='\t', index_col=0)

# 3. 对齐
print("3. 对齐细胞...")
common = np.intersect1d(df.index, meta.index)
print(f"   交集细胞数: {len(common)}")
if len(common) < 1000:
    print("❌ 严重错误：交集细胞太少！")
    sys.exit(1)

df = df.loc[common]
meta = meta.loc[common]

# 4. 构建 AnnData
print("4. 构建 AnnData...")
adata = sc.AnnData(df)
adata.obs = meta.copy()

# 5. 设置标签 (关键修正！)
print("5. 设置标签...")
# 【修正】根据扫描结果，使用 '9.clust_all_micro' 这一列
target_col = '9.clust_all_micro' 

if target_col in adata.obs.columns:
    print(f"   锁定目标列: '{target_col}'")
    adata.obs['cell_type'] = adata.obs[target_col]
    
    # 打印分类详情
    types = adata.obs['cell_type'].unique()
    print(f"   发现 {len(types)} 种原始分类。")
    
    # 可选：如果有些分类叫 'miss' 或 'doublet'，可以过滤掉
    # 这里我们先保留所有非空数据
    valid = pd.notna(adata.obs['cell_type'])
    adata = adata[valid].copy()
    
    print(f"   最终保留细胞数: {adata.n_obs}")
else:
    print(f"❌ 错误：未找到列 '{target_col}'")
    sys.exit(1)

# 6. 保存
print(f"6. 保存至 {output_file} ...")
adata.write(output_file, compression='gzip')
print("✅ 处理完成！")
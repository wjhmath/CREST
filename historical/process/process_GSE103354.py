# -*- coding: utf-8 -*-
import pandas as pd
import scanpy as sc
import numpy as np
import os
import sys

# ================= 1. 路径配置 =================
# 输入文件路径
dge_file = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE93374_Merged_all_020816_DGE.txt.gz'
meta_file = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE93374_cell_metadata.txt.gz'

# 输出路径
output_dir = '/home/liyang/BioJiaheWang/RARECELL/data/chuli'
output_file = os.path.join(output_dir, 'GSE93374.h5ad')

# 自动创建输出目录
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ================= 2. 读取与转置 =================
print("1. 正在读取表达矩阵 (DGE)...")
if not os.path.exists(dge_file):
    print(f"错误：找不到文件 {dge_file}")
    sys.exit(1)

# 读取矩阵
df = pd.read_csv(dge_file, sep='\t', index_col=0)
print(f"   原始矩阵维度: {df.shape}")

# 检查是否需要转置 (通常 Gene x Cell 需要转为 Cell x Gene)
if df.shape[0] > df.shape[1]:
    print("   检测到 (基因 x 细胞)，正在转置为 (细胞 x 基因)...")
    df = df.T
else:
    print("   方向正确 (细胞 x 基因)，无需转置。")

# ================= 3. 读取元数据 =================
print("2. 正在读取元数据 (Metadata)...")
if not os.path.exists(meta_file):
    print(f"错误：找不到文件 {meta_file}")
    sys.exit(1)

meta = pd.read_csv(meta_file, sep='\t', index_col=0)
print(f"   元数据包含 {meta.shape[0]} 个细胞。")

# ================= 4. 数据对齐 (Alignment) =================
print("3. 正在对齐细胞 ID...")
# 取交集：确保矩阵里的细胞在注释里也有
common_cells = np.intersect1d(df.index, meta.index)
print(f"   交集细胞数量: {len(common_cells)}")

if len(common_cells) == 0:
    print("错误：矩阵和注释没有共同的细胞ID！")
    sys.exit(1)

# 过滤并排序，保证一一对应
df = df.loc[common_cells]
meta = meta.loc[common_cells]

# ================= 5. 构建 AnnData 与 清洗标签 =================
print("4. 构建 AnnData 对象并清洗标签...")
adata = sc.AnnData(df)

# 将所有元数据存入 obs
for col in meta.columns:
    adata.obs[col] = meta[col]

# --- 关键步骤：设置 Ground Truth 并去除 NaN ---
target_column = 'All Cell Subclusters'  # 这是对应 36 种亚型的列

if target_column in adata.obs.columns:
    print(f"   锁定目标标签列: '{target_column}'")
    
    # 1. 赋值给标准列名 cell_type
    adata.obs['cell_type'] = adata.obs[target_column]
    
    # 2. 检查是否有空值 (NaN)
    n_nans = pd.isnull(adata.obs['cell_type']).sum()
    if n_nans > 0:
        print(f"   ⚠️ 发现 {n_nans} 个细胞没有标签 (NaN)，正在剔除...")
        # 只保留标签非空的细胞
        valid_mask = pd.notna(adata.obs['cell_type'])
        adata = adata[valid_mask].copy()
        print(f"   剔除后剩余细胞数: {adata.n_obs}")
    else:
        print("   所有细胞均有标签，无需剔除。")
        
    # 3. 打印最终的亚型数量
    n_types = len(adata.obs['cell_type'].unique())
    print(f"   最终保留了 {n_types} 种细胞亚型 (预期应为 36)。")

else:
    print(f"警告：未在元数据中找到 '{target_column}' 列！请检查列名。")

# ================= 6. 保存 =================
print(f"5. 正在保存至: {output_file} ...")
adata.write(output_file, compression='gzip')

print("\n✅ GSE93374 处理完毕！")
print("========================================")
print(f"最终数据概览:\n{adata}")
print("========================================")
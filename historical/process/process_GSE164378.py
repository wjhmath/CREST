# -*- coding: utf-8 -*-
import scanpy as sc
import pandas as pd
import numpy as np
import os
import shutil
import sys

# ================= 配置 =================
# 解压后的文件夹
input_dir = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE164378_unzipped'
# 元数据文件 (3P)
meta_file = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE164378_sc.meta.data_3P.csv.gz'
# 输出路径
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE164378.h5ad'

# 临时文件夹 (用于存放改名后的标准 10x 文件)
temp_10x_dir = os.path.join(input_dir, 'temp_10x_RNA_3P')

if not os.path.exists(os.path.dirname(output_file)):
    os.makedirs(os.path.dirname(output_file))

print("=== 开始处理 GSE164378 (Hao et al. PBMC) ===")

# ================= 1. 准备标准格式文件 =================
print("1. 正在整理 10x 文件结构...")
if not os.path.exists(temp_10x_dir):
    os.makedirs(temp_10x_dir)

# 定义映射关系 (原文件名 -> 标准文件名)
# 注意：您的文件名里用的是 "-" (减号)
files_map = {
    'GSM5008737_RNA_3P-matrix.mtx.gz': 'matrix.mtx.gz',
    'GSM5008737_RNA_3P-features.tsv.gz': 'features.tsv.gz',
    'GSM5008737_RNA_3P-barcodes.tsv.gz': 'barcodes.tsv.gz'
}

for original, standard in files_map.items():
    src = os.path.join(input_dir, original)
    dst = os.path.join(temp_10x_dir, standard)
    
    if os.path.exists(src):
        if not os.path.exists(dst):
            # 创建软链接 (比复制快，不占空间)
            os.symlink(src, dst)
            print(f"   已链接: {original} -> {standard}")
    else:
        print(f"❌ 错误：找不到源文件 {src}")
        sys.exit(1)

# ================= 2. 读取数据 =================
print("2. 正在读取 RNA 表达矩阵 (这可能需要几分钟)...")
# 读取刚才整理好的临时文件夹
adata = sc.read_10x_mtx(temp_10x_dir, var_names='gene_symbols', cache=True)
print(f"   原始维度: {adata.shape}")

# 确保索引唯一
adata.obs_names_make_unique()

# ================= 3. 读取并匹配元数据 =================
print("3. 正在读取元数据 (Ground Truth)...")
if os.path.exists(meta_file):
    # 读取 metadata
    df_meta = pd.read_csv(meta_file, index_col=0)
    print(f"   元数据条数: {df_meta.shape[0]}")
    
    # --- 核心：提取标签 ---
    # Hao et al. 的数据有三个层级的注释：
    # celltype.l1 (粗略), celltype.l2 (中等), celltype.l3 (最精细)
    # 我们通常使用 l3 或 l2。scCAD 通常需要找 ASDC，这在 l2/l3 里。
    
    # 将元数据合并到 adata
    # 使用 left join，以矩阵里的细胞为准
    adata.obs = adata.obs.join(df_meta, how='left')
    
    # 锁定目标列 'celltype.l3' (最精细的分类)
    target_col = 'celltype.l3'
    if target_col not in adata.obs.columns:
        print(f"   ⚠️ 没找到 {target_col}，尝试使用 celltype.l2 ...")
        target_col = 'celltype.l2'
    
    if target_col in adata.obs.columns:
        print(f"   ✅ 锁定标签列: {target_col}")
        adata.obs['cell_type'] = adata.obs[target_col]
        
        # 统计分布
        counts = adata.obs['cell_type'].value_counts()
        print("   标签分布预览 (Top 5):")
        print(counts.head(5))
        
        # 检查 ASDC (AXL+ Siglec6+ Dendritic Cells) - 这是著名的稀有细胞
        if 'ASDC' in counts:
            print(f"   ✅ 成功检测到稀有 ASDC 细胞: {counts['ASDC']} 个")
        elif 'ASDC' in str(counts.index):
             print(f"   ✅ 成功检测到稀有 ASDC 细胞")

        # 检查过滤情况
        n_nan = adata.obs['cell_type'].isna().sum()
        if n_nan > 0:
            print(f"   ⚠️ 过滤 {n_nan} 个未匹配到元数据的细胞...")
            adata = adata[~adata.obs['cell_type'].isna()]
            
    else:
        print("   ❌ 未找到有效的 celltype 列！")
        print(f"   可用列名: {adata.obs.columns.tolist()}")

else:
    print(f"❌ 找不到元数据文件: {meta_file}")
    sys.exit(1)

# ================= 4. 保存 =================
print(f"4. 保存至 {output_file} ...")
# 为了防止 saving error，清理一下不需要的列
clean_obs_cols = ['cell_type', 'celltype.l1', 'celltype.l2', 'celltype.l3', 'donor', 'lane']
# 只保留存在的列
cols_to_keep = [c for c in clean_obs_cols if c in adata.obs.columns]
adata.obs = adata.obs[cols_to_keep]

# 转换类型防报错
for col in adata.obs.columns:
    if adata.obs[col].dtype == 'object':
        adata.obs[col] = adata.obs[col].astype(str)

adata.write(output_file, compression='gzip')

# 清理临时文件夹
print("5. 清理临时文件...")
try:
    shutil.rmtree(temp_10x_dir)
except:
    pass

print("✅ GSE164378 处理完成！")
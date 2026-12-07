# -*- coding: utf-8 -*-
import scanpy as sc
import numpy as np
import os
import gc
from scipy import sparse

# ================= 配置路径 =================
# 输入文件
input_file = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE194122/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad'
# 输出文件
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE194122_BMMC.h5ad'

# 确保输出目录存在
if not os.path.exists(os.path.dirname(output_file)):
    os.makedirs(os.path.dirname(output_file))

print("=== 开始处理 GSE194122 (NeurIPS 2021 BMMC) - 修正版 ===")

# 1. 读取数据
if not os.path.exists(input_file):
    print(f"❌ 错误：找不到文件 {input_file}")
    exit()

print("1. 正在读取 h5ad 文件 (文件较大，请稍候)...")
adata = sc.read_h5ad(input_file)
print(f"   原始维度: {adata.shape}")

# =========== 关键修复：处理重名基因 ===========
print("   正在修复重名基因...")
adata.var_names_make_unique() # 加上这一行，把重复名变成 Gene-1, Gene-2
# ============================================

# 2. 筛选 RNA (GEX) 特征
print("2. 正在筛选 RNA (GEX) 特征...")

# 检查 var 中的 feature_types 列
if 'feature_types' in adata.var.columns:
    # 只保留标记为 'GEX' 的基因
    # 注意：这里我们使用布尔索引 (Boolean Indexing) 而不是名字索引，这样更安全
    is_gex = adata.var['feature_types'] == 'GEX'
    adata = adata[:, is_gex].copy() 
    
    print(f"   筛选后维度 (仅 RNA): {adata.shape}")
    gc.collect() # 手动清理内存
else:
    print("⚠️ 警告：未找到 feature_types 列，跳过筛选。")

# 3. 恢复 Raw Counts (核心步骤)
print("3. 正在恢复 Raw Counts (整数)...")

if 'counts' in adata.layers:
    # 将 counts 层提取出来覆盖 .X
    adata.X = adata.layers['counts'].copy()
    
    # 验证一下
    if sparse.issparse(adata.X):
        max_val = adata.X.data.max()
    else:
        max_val = np.max(adata.X)
        
    print(f"   验证最大值: {max_val} (应为整数)")
    
    # 删除 layers 以节省空间
    del adata.layers['counts']
else:
    print("❌ 致命错误：未在 layers 中找到 'counts'！")
    # 尝试从 raw 恢复
    if adata.raw is not None:
        print("   尝试从 .raw 恢复...")
        adata = adata.raw.to_adata()

# 4. 整理标签 (Ground Truth)
print("4. 整理细胞标签...")
if 'cell_type' in adata.obs.columns:
    print("   标签列存在: cell_type")
    # 检查是否有稀有细胞 (ASDC)
    if 'ASDC' in adata.obs['cell_type'].values:
        n_asdc = adata.obs['cell_type'].value_counts()['ASDC']
        print(f"   ✅ 检测到稀有细胞 ASDC: {n_asdc} 个")
else:
    print("⚠️ 警告：未找到 'cell_type' 列，请检查:", adata.obs.columns)

# 5. 清理与保存
print(f"5. 保存最终文件至: {output_file}")
# 转换稀疏矩阵格式 (CSR)
if not sparse.isspmatrix_csr(adata.X):
    adata.X = sparse.csr_matrix(adata.X)

adata.write(output_file, compression='gzip')

print("\n🎉 处理完成！GSE194122 已准备就绪。")
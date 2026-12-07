import scanpy as sc
import pandas as pd
import os

# ================= 配置 =================
data_dir = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE150580'
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE150580_Mammary.h5ad'

print("=== 正在处理 GSE150580 (Mouse Mammary Gland) ===")

# 1. 读取表达矩阵
# 注意：通常 CSV 是 (Genes x Cells) 或 (Cells x Genes)，需要检查
matrix_path = os.path.join(data_dir, 'GSE150580_Li_Brugge_10XscRNAseq_GeneCellMatrix_RNAcounts_GEO.csv.gz')
print(f"1. 读取表达矩阵: {matrix_path}")

# 使用 pandas 读取 CSV (比 scanpy 自带的更快更稳)
# index_col=0 表示第一列是基因名
df_matrix = pd.read_csv(matrix_path, index_col=0)
print(f"   原始矩阵维度: {df_matrix.shape}")

# 判断方向：通常行数(2万左右)是基因，列数(几千)是细胞
# 如果是 Genes x Cells，scanpy 需要转置
if df_matrix.shape[0] > df_matrix.shape[1]: 
    print("   检测为 (Genes x Cells)，正在转置...")
    adata = sc.AnnData(df_matrix.T)
else:
    print("   检测为 (Cells x Genes)，无需转置。")
    adata = sc.AnnData(df_matrix)

# 确保是稀疏矩阵以节省内存
from scipy import sparse
adata.X = sparse.csr_matrix(adata.X)

print(f"   最终 AnnData 维度: {adata.shape}")

# 2. 读取元数据
meta_path = os.path.join(data_dir, 'GSE150580_Li_Brugge_10XscRNAseq_Metadata_GEO.csv.gz')
print(f"2. 读取元数据: {meta_path}")
meta = pd.read_csv(meta_path, index_col=0) # 假设第一列是 Barcode

# 3. 合并
print("3. 合并注释...")
# 取交集
common_cells = adata.obs_names.intersection(meta.index)
print(f"   匹配细胞数: {len(common_cells)}")

adata = adata[common_cells]
meta = meta.loc[common_cells]
adata.obs = meta

# 4. 打印细胞类型统计
print("\n--- 细胞类型统计 (查看是否有 cell_type 列) ---")
print(adata.obs.columns)

# 自动找细胞类型列
target_col = None
for col in adata.obs.columns:
    if 'type' in col.lower() or 'cluster' in col.lower():
        target_col = col
        print(f"   找到可能的列: {col}")
        # 看看这一列的内容
        print(adata.obs[col].value_counts().head())

if target_col:
    print(f"\n   将使用 '{target_col}' 作为 cell_type")
    adata.obs['cell_type'] = adata.obs[target_col].astype(str)

# 5. 保存
print(f"4. 保存至: {output_file}")
adata.write(output_file, compression='gzip')
print("✅ 完成！")
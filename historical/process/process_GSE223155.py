import scanpy as sc
import pandas as pd
import os
import numpy as np
from scipy import sparse

# ================= 配置 =================
data_dir = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE223155'
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE223155_SuperiorColliculus_Author.h5ad'

counts_file = 'sSC_neuron_atlas_MingSavier_Neuron2023_v2.counts.tsv'
meta_file = 'sSC_neuron_atlas_MingSavier_Neuron2023_v2.metadata.tsv'

print("=== 正在组装 GSE223155 (Author Ground Truth) ===")

# ========== 1. 读取元数据 ==========
meta_path = os.path.join(data_dir, meta_file)
print(f"1. 读取元数据: {meta_file}")

# 先读取前3行检查格式
with open(meta_path, 'r') as f:
    for i, line in enumerate(f):
        if i < 3:
            print(f"   行{i}: {line[:80]}...")
        else:
            break

# 检查第二行是否是 TYPE 行
meta_preview = pd.read_csv(meta_path, sep='\t', nrows=2, index_col=0)
if meta_preview.index[0] == 'TYPE':
    print("   检测到 TYPE 行，跳过...")
    meta = pd.read_csv(meta_path, sep='\t', index_col=0, skiprows=[1])
else:
    meta = pd.read_csv(meta_path, sep='\t', index_col=0)

print(f"   元数据维度: {meta.shape[0]} 细胞 x {meta.shape[1]} 列")
print(f"   列名: {list(meta.columns)}")

# ========== 2. 读取表达矩阵（内存优化） ==========
counts_path = os.path.join(data_dir, counts_file)
print(f"\n2. 读取表达矩阵: {counts_file}")
print("   (大文件，可能需要几分钟...)")

# 分块读取以节省内存
chunks = []
chunk_size = 5000  # 每次读取5000个基因
for chunk in pd.read_csv(counts_path, sep='\t', index_col=0, chunksize=chunk_size):
    chunks.append(chunk)
    print(f"   已读取 {len(chunks) * chunk_size} 行...")

df = pd.concat(chunks, axis=0)
print(f"   原始矩阵维度: {df.shape} (Genes x Cells)")

# ========== 3. 匹配细胞并转置 ==========
print("\n3. 匹配细胞...")
# 取 counts 的列名（细胞）和 metadata 的索引（细胞）的交集
common_cells = df.columns.intersection(meta.index)
print(f"   Counts 细胞数: {df.shape[1]}")
print(f"   Metadata 细胞数: {meta.shape[0]}")
print(f"   共有细胞数: {len(common_cells)}")

if len(common_cells) == 0:
    print("❌ 无法匹配细胞ID！检查文件格式。")
    exit()

# 只保留共有细胞
df = df[common_cells]
meta = meta.loc[common_cells]

# ========== 4. 创建 AnnData（内存优化） ==========
print("\n4. 创建 AnnData 对象...")
# 直接创建稀疏矩阵，避免内存爆炸
# 转置: (Genes x Cells) -> (Cells x Genes)
X_sparse = sparse.csr_matrix(df.values.T.astype(np.float32))
adata = sc.AnnData(
    X=X_sparse,
    obs=meta,
    var=pd.DataFrame(index=df.index)
)
print(f"   AnnData 维度: {adata.shape} (Cells x Genes)")

# 释放内存
del df, chunks
import gc
gc.collect()

# ========== 5. 自动检测细胞类型列 ==========
print("\n5. 寻找细胞类型列...")
print(f"   可用列: {list(adata.obs.columns)}")

target_col = None
# 按优先级搜索
candidates = [
    'cell_type__custom',  # Single Cell Portal 格式
    'cell_type__ontology_label',
    'cluster', 
    'cell_type', 
    'Cluster',
    'CellType',
    'subclass',
    'neuron_type',
    'class'
]

for col in candidates:
    if col in adata.obs.columns:
        target_col = col
        print(f"   ✅ 找到细胞类型列: '{target_col}'")
        break

# 如果没找到，搜索含 'type' 或 'cluster' 的列
if not target_col:
    for col in adata.obs.columns:
        if 'type' in col.lower() or 'cluster' in col.lower():
            target_col = col
            print(f"   ✅ 找到细胞类型列: '{target_col}'")
            break

if target_col:
    adata.obs['cell_type'] = adata.obs[target_col].astype(str)
    print("\n   细胞类型分布:")
    print(adata.obs['cell_type'].value_counts())
else:
    print("   ⚠️ 未找到细胞类型列，请手动指定。")
    print(f"   可用列: {list(adata.obs.columns)}")

# ========== 6. 保存 ==========
print(f"\n6. 保存至: {output_file}")
adata.write(output_file, compression='gzip')

print(f"\n🎉 组装完成！")
print(f"   最终维度: {adata.shape}")
print(f"   细胞类型数: {adata.obs['cell_type'].nunique() if 'cell_type' in adata.obs.columns else 'N/A'}")
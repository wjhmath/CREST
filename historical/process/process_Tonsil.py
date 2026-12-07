#!/usr/bin/env python3
"""
scCAD基准数据集处理脚本 - Tonsil
来源: Single Cell Portal SCP2169
描述: Slide-tags snRNA-seq on human tonsil
"""

import os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from datetime import datetime

# ========================== 配置 ==========================
DATASET_NAME = "Tonsil"
RAW_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/Tonsil"
OUTPUT_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/chuli"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.h5ad")

def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

# ========================== 主处理 ==========================
print_section(f"处理数据集: {DATASET_NAME}")
print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# 1. 读取10x矩阵
print_section("1. 读取10x表达矩阵")
adata = sc.read_10x_mtx(RAW_DIR, var_names='gene_symbols', cache=False)
adata.var_names_make_unique()
print(f"  原始矩阵: {adata.shape[0]} 细胞 × {adata.shape[1]} 基因")

# 2. 读取metadata
print_section("2. 读取细胞类型注释")
meta = pd.read_csv(
    os.path.join(RAW_DIR, "HumanTonsil_metadata.csv"),
    skiprows=[1],  # 跳过TYPE行
    index_col=0    # NAME列作为索引
)
print(f"  元数据: {meta.shape[0]} 细胞, {meta.shape[1]} 列")
print(f"  列名: {list(meta.columns)}")

# 3. 匹配细胞
print_section("3. 匹配细胞")
common_cells = adata.obs_names.intersection(meta.index)
print(f"  表达矩阵细胞: {adata.n_obs}")
print(f"  元数据细胞: {len(meta)}")
print(f"  交集细胞: {len(common_cells)}")

# 取交集
adata = adata[common_cells, :].copy()
meta = meta.loc[common_cells, :]

# 4. 添加细胞类型
print_section("4. 添加细胞类型标签")
adata.obs['cell_type'] = meta['cluster'].values
print(f"  cell_type列已添加")

# 5. 细胞类型分布
print_section("5. 细胞类型分布")
type_counts = adata.obs['cell_type'].value_counts()
for ct, cnt in type_counts.items():
    pct = 100 * cnt / len(adata)
    rare = " ⭐稀有" if pct < 5 else ""
    print(f"  {ct}: {cnt} ({pct:.2f}%){rare}")

# 6. 数据验证
print_section("6. 数据验证")
if not sparse.issparse(adata.X):
    adata.X = sparse.csr_matrix(adata.X)
else:
    adata.X = adata.X.tocsr()

print(f"  细胞数: {adata.n_obs}")
print(f"  基因数: {adata.n_vars}")
print(f"  类型数: {adata.obs['cell_type'].nunique()}")
print(f"  稀疏矩阵: ✓")
print(f"  cell_type列: ✓")

# 7. 稀有细胞统计
print_section("7. 稀有细胞类型 (<5%)")
type_fractions = type_counts / len(adata)
rare_types = type_fractions[type_fractions < 0.05]
rare_df = pd.DataFrame({
    'count': type_counts[rare_types.index],
    'fraction': rare_types,
    'percentage': (rare_types * 100).round(2)
}).sort_values('fraction')
print(rare_df.to_string())

# 8. 添加元信息
print_section("8. 添加数据集元信息")
adata.uns['dataset_info'] = {
    'dataset_name': DATASET_NAME,
    'source': 'Single Cell Portal SCP2169',
    'description': 'Slide-tags snRNA-seq on human tonsil',
    'organism': 'Homo sapiens',
    'tissue': 'palatine tonsil',
    'n_cells': adata.n_obs,
    'n_genes': adata.n_vars,
    'n_types': adata.obs['cell_type'].nunique(),
    'rarest_type': type_counts.idxmin(),
    'rarest_fraction': float(type_counts.min() / len(adata)),
    'processing_date': datetime.now().strftime('%Y-%m-%d')
}

# 9. 保存
print_section("9. 保存数据")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 只保留必要列
adata_out = sc.AnnData(
    X=adata.X.astype(np.float32),
    obs=adata.obs[['cell_type']].copy(),
    var=pd.DataFrame(index=adata.var_names)
)
adata_out.uns = adata.uns.copy()

adata_out.write_h5ad(OUTPUT_FILE)
file_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
print(f"  输出: {OUTPUT_FILE}")
print(f"  大小: {file_size:.2f} MB")

# 最终摘要
print_section("处理完成!")
n_rare = len(rare_types)
print(f"""
╔══════════════════════════════════════════════════════════╗
║  数据集: {DATASET_NAME:<45} ║
║  细胞数: {adata_out.n_obs:<45} ║
║  基因数: {adata_out.n_vars:<45} ║
║  类型数: {adata_out.obs['cell_type'].nunique():<45} ║
║  稀有类型(<5%): {n_rare:<37} ║
╚══════════════════════════════════════════════════════════╝
""")

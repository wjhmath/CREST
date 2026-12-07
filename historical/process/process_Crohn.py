#!/usr/bin/env python3
"""
scCAD基准数据集处理脚本 - Crohn
=============================================================
来源: Single Cell Portal SCP359
描述: ICA: Ileum Lamina Propria Immunocytes (克罗恩病回肠免疫细胞)
细胞数: ~39,563
类型数: 27种
"""

import os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io, sparse
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ========================== 配置参数 ==========================
DATASET_NAME = "Crohn"
RAW_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/Crohn"
OUTPUT_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/chuli"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.h5ad")

# ========================== 辅助函数 ==========================
def print_section(title):
    """打印分节标题"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def calculate_rare_stats(adata, threshold=0.05):
    """计算稀有细胞类型统计"""
    type_counts = adata.obs['cell_type'].value_counts()
    type_fractions = type_counts / len(adata)
    rare_types = type_fractions[type_fractions < threshold]
    return pd.DataFrame({
        'count': type_counts[rare_types.index],
        'fraction': rare_types,
        'percentage': (rare_types * 100).round(2)
    }).sort_values('fraction')

# ========================== 主处理流程 ==========================
def process_crohn():
    """处理Crohn数据集的主函数"""
    
    print_section(f"处理数据集: {DATASET_NAME}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据来源: Single Cell Portal SCP359")
    
    # 1. 检查文件
    print_section("1. 检查输入文件")
    required_files = [
        "gene_sorted-matrix.mtx",
        "barcodes.tsv", 
        "genes.tsv",
        "Effi_metadata2.txt"
    ]
    
    for f in required_files:
        fpath = os.path.join(RAW_DIR, f)
        if os.path.exists(fpath):
            size = os.path.getsize(fpath) / (1024 * 1024)
            print(f"  ✓ {f} ({size:.2f} MB)")
        else:
            print(f"  ✗ {f} 不存在!")
            return None
    
    # 2. 读取表达矩阵 (非标准10x格式，需手动读取)
    print_section("2. 读取表达矩阵")
    
    # 读取MTX矩阵
    mtx_file = os.path.join(RAW_DIR, "gene_sorted-matrix.mtx")
    print(f"  读取矩阵: {mtx_file}")
    matrix = io.mmread(mtx_file)
    print(f"  原始矩阵形状: {matrix.shape}")
    
    # 转置: genes x cells -> cells x genes
    matrix = matrix.T.tocsr()
    print(f"  转置后形状: {matrix.shape} (细胞 × 基因)")
    
    # 读取barcodes (细胞条形码)
    barcodes_file = os.path.join(RAW_DIR, "barcodes.tsv")
    barcodes = pd.read_csv(barcodes_file, header=None, sep='\t')[0].values
    print(f"  Barcodes数量: {len(barcodes)}")
    
    # 读取genes (基因名)
    genes_file = os.path.join(RAW_DIR, "genes.tsv")
    genes_df = pd.read_csv(genes_file, header=None, sep='\t')
    # 如果有两列，第二列是gene symbol
    if genes_df.shape[1] > 1:
        gene_names = genes_df[1].values
    else:
        gene_names = genes_df[0].values
    print(f"  Genes数量: {len(gene_names)}")
    
    # 创建AnnData对象
    print_section("3. 创建AnnData对象")
    adata = sc.AnnData(X=matrix)
    adata.obs_names = pd.Index(barcodes)
    adata.var_names = pd.Index(gene_names)
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    print(f"  AnnData: {adata.shape[0]} 细胞 × {adata.shape[1]} 基因")
    
    # 4. 读取细胞类型注释
    print_section("4. 读取细胞类型注释")
    
    meta_file = os.path.join(RAW_DIR, "Effi_metadata2.txt")
    meta = pd.read_csv(
        meta_file,
        sep='\t',
        skiprows=[1],  # 跳过第2行 (TYPE行)
        index_col=0    # 第1列 (NAME) 作为索引
    )
    meta.columns = ['cell_type']  # 重命名列为cell_type
    print(f"  元数据: {meta.shape[0]} 细胞")
    print(f"  细胞类型数: {meta['cell_type'].nunique()}")
    
    # 5. 匹配细胞
    print_section("5. 匹配细胞")
    
    # 找出表达矩阵和元数据的共同细胞
    common_cells = adata.obs_names.intersection(meta.index)
    print(f"  表达矩阵细胞: {adata.n_obs}")
    print(f"  元数据细胞: {len(meta)}")
    print(f"  交集细胞: {len(common_cells)}")
    
    if len(common_cells) == 0:
        print("  错误: 没有匹配的细胞!")
        print(f"  表达矩阵前5个: {list(adata.obs_names[:5])}")
        print(f"  元数据前5个: {list(meta.index[:5])}")
        return None
    
    # 取交集
    adata = adata[common_cells, :].copy()
    meta = meta.loc[common_cells, :]
    
    # 6. 添加细胞类型标签
    print_section("6. 添加细胞类型标签")
    adata.obs['cell_type'] = meta['cell_type'].values
    print(f"  ✓ cell_type列已添加")
    
    # 7. 细胞类型分布
    print_section("7. 细胞类型分布")
    type_counts = adata.obs['cell_type'].value_counts()
    for ct, cnt in type_counts.items():
        pct = 100 * cnt / len(adata)
        rare = " ⭐稀有" if pct < 5 else ""
        print(f"  {ct}: {cnt} ({pct:.2f}%){rare}")
    
    # 8. 数据验证
    print_section("8. 数据验证")
    
    # 确保是稀疏矩阵
    if not sparse.issparse(adata.X):
        adata.X = sparse.csr_matrix(adata.X)
    else:
        adata.X = adata.X.tocsr()
    
    # 验证
    cell_unique = len(adata.obs_names) == len(set(adata.obs_names))
    gene_unique = len(adata.var_names) == len(set(adata.var_names))
    
    print(f"  细胞数: {adata.n_obs}")
    print(f"  基因数: {adata.n_vars}")
    print(f"  类型数: {adata.obs['cell_type'].nunique()}")
    print(f"  细胞名唯一: {'✓' if cell_unique else '✗'}")
    print(f"  基因名唯一: {'✓' if gene_unique else '✗'}")
    print(f"  稀疏矩阵: ✓")
    print(f"  cell_type列: ✓")
    
    # 9. 稀有细胞统计
    print_section("9. 稀有细胞类型 (<5%)")
    rare_stats = calculate_rare_stats(adata)
    if len(rare_stats) > 0:
        print(rare_stats.to_string())
    else:
        print("  无稀有细胞类型")
    
    # 10. 添加数据集元信息
    print_section("10. 添加数据集元信息")
    
    adata.uns['dataset_info'] = {
        'dataset_name': DATASET_NAME,
        'source': 'Single Cell Portal SCP359',
        'url': 'https://singlecell.broadinstitute.org/single_cell/study/SCP359',
        'description': 'Ileum Lamina Propria Immunocytes from Crohn disease patients',
        'organism': 'Homo sapiens',
        'tissue': 'ileum lamina propria',
        'disease': 'Crohn disease',
        'platform': '10X Genomics',
        'n_cells': adata.n_obs,
        'n_genes': adata.n_vars,
        'n_types': adata.obs['cell_type'].nunique(),
        'cell_types': list(type_counts.index),
        'rarest_type': type_counts.idxmin(),
        'rarest_fraction': float(type_counts.min() / len(adata)),
        'processing_date': datetime.now().strftime('%Y-%m-%d')
    }
    print(f"  ✓ 元信息已添加")
    
    # 11. 保存数据
    print_section("11. 保存数据")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 创建干净的输出对象 (只保留必要信息)
    adata_out = sc.AnnData(
        X=adata.X.astype(np.float32),
        obs=adata.obs[['cell_type']].copy(),
        var=pd.DataFrame(index=adata.var_names)
    )
    adata_out.uns = adata.uns.copy()
    
    # 保存
    adata_out.write_h5ad(OUTPUT_FILE)
    
    file_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"  输出文件: {OUTPUT_FILE}")
    print(f"  文件大小: {file_size:.2f} MB")
    
    # 最终摘要
    print_section("处理完成!")
    
    n_rare = len(rare_stats)
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║  数据集: {DATASET_NAME:<45} ║
    ║  细胞数: {adata_out.n_obs:<45} ║
    ║  基因数: {adata_out.n_vars:<45} ║
    ║  类型数: {adata_out.obs['cell_type'].nunique():<45} ║
    ║  稀有类型(<5%): {n_rare:<37} ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    return adata_out

# ========================== 主程序入口 ==========================
if __name__ == "__main__":
    adata = process_crohn()
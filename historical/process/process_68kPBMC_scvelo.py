#!/usr/bin/env python3
"""
scCAD基准数据集处理脚本 - 68kPBMC
=============================================================
方案: 10x官网表达矩阵 + GitHub标签文件

数据来源:
1. 表达矩阵: 10x Genomics官网 (fresh_68k_pbmc_donor_a)
2. 细胞类型标签: scanpy_usage仓库 (zheng17_bulk_lables.txt)
"""

import os
import sys
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from datetime import datetime
import subprocess
import warnings
warnings.filterwarnings('ignore')

# ========================== 配置参数 ==========================
DATASET_NAME = "68kPBMC"
RAW_DATA_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/68kPBMC"
OUTPUT_DIR = "/home/liyang/BioJiaheWang/RARECELL/data/chuli"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}.h5ad")

# 数据URL
MTX_URL = "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/fresh_68k_pbmc_donor_a/fresh_68k_pbmc_donor_a_filtered_gene_bc_matrices.tar.gz"
# 标签文件 - 尝试多个来源
LABELS_URLS = [
    "https://raw.githubusercontent.com/scverse/scanpy_usage/master/170503_zheng17/data/zheng17_bulk_lables.txt",
    "https://raw.githubusercontent.com/theislab/scanpy_usage/master/170503_zheng17/data/zheng17_bulk_lables.txt",
]

# ========================== 辅助函数 ==========================
def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def run_cmd(cmd, description=""):
    """运行shell命令"""
    if description:
        print(f"  {description}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  错误: {result.stderr}")
        return False
    return True

def download_file(url, output_path, use_insecure=False):
    """下载文件，支持跳过SSL验证"""
    print(f"  下载: {url}")
    
    # 尝试wget
    insecure_flag = "--no-check-certificate" if use_insecure else ""
    cmd = f'wget {insecure_flag} -q -O "{output_path}" "{url}"'
    
    if run_cmd(cmd):
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"  ✓ 成功: {output_path}")
            return True
    
    # 尝试curl
    insecure_flag = "-k" if use_insecure else ""
    cmd = f'curl {insecure_flag} -sL -o "{output_path}" "{url}"'
    
    if run_cmd(cmd):
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"  ✓ 成功: {output_path}")
            return True
    
    return False

def find_mtx_directory(base_dir):
    """查找MTX文件目录"""
    for root, dirs, files in os.walk(base_dir):
        if any(f.endswith('.mtx') or f == 'matrix.mtx.gz' for f in files):
            if any('barcode' in f.lower() for f in files):
                return root
    return None

def calculate_rare_stats(adata, threshold=0.05):
    """计算稀有细胞类型统计"""
    if 'cell_type' not in adata.obs.columns:
        return None
    type_counts = adata.obs['cell_type'].value_counts()
    type_fractions = type_counts / len(adata)
    rare_types = type_fractions[type_fractions < threshold]
    return pd.DataFrame({
        'count': type_counts[rare_types.index],
        'fraction': rare_types,
        'percentage': (rare_types * 100).round(2)
    }).sort_values('fraction')

# ========================== 主处理流程 ==========================
def process_68kpbmc():
    
    print_section(f"处理数据集: {DATASET_NAME}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. 准备目录
    print_section("1. 准备目录")
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"  原始数据目录: {RAW_DATA_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    
    # 2. 下载表达矩阵
    print_section("2. 下载10x表达矩阵")
    
    tar_file = os.path.join(RAW_DATA_DIR, "fresh_68k_pbmc.tar.gz")
    mtx_dir = find_mtx_directory(RAW_DATA_DIR)
    
    if mtx_dir is None:
        if not os.path.exists(tar_file):
            print(f"  下载: {MTX_URL}")
            if not download_file(MTX_URL, tar_file):
                print("  错误: 无法下载表达矩阵")
                sys.exit(1)
        
        # 解压
        print("  解压文件...")
        run_cmd(f'cd "{RAW_DATA_DIR}" && tar -xzf "{tar_file}"')
        mtx_dir = find_mtx_directory(RAW_DATA_DIR)
    
    if mtx_dir is None:
        print("  错误: 未找到MTX文件")
        sys.exit(1)
    
    print(f"  MTX目录: {mtx_dir}")
    
    # 3. 下载标签文件
    print_section("3. 下载细胞类型标签")
    
    labels_file = os.path.join(RAW_DATA_DIR, "zheng17_bulk_lables.txt")
    
    if not os.path.exists(labels_file) or os.path.getsize(labels_file) == 0:
        downloaded = False
        for url in LABELS_URLS:
            print(f"  尝试: {url}")
            # 先尝试正常下载
            if download_file(url, labels_file, use_insecure=False):
                downloaded = True
                break
            # 再尝试跳过SSL验证
            if download_file(url, labels_file, use_insecure=True):
                downloaded = True
                break
        
        if not downloaded:
            print("\n  警告: 无法下载标签文件")
            print("  将使用聚类+标记基因进行注释")
    
    # 4. 读取表达矩阵
    print_section("4. 读取表达矩阵")
    
    adata = sc.read_10x_mtx(mtx_dir, var_names='gene_symbols', cache=False)
    print(f"  读取: {adata.shape[0]} 细胞 × {adata.shape[1]} 基因")
    
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    
    # 5. 加载标签
    print_section("5. 加载细胞类型标签")
    
    if os.path.exists(labels_file) and os.path.getsize(labels_file) > 0:
        try:
            bulk_labels = pd.read_csv(labels_file, header=None, names=['cell_type'])
            print(f"  标签数量: {len(bulk_labels)}")
            
            # 匹配标签和细胞
            if len(bulk_labels) == adata.n_obs:
                adata.obs['cell_type'] = bulk_labels['cell_type'].values
                print("  ✓ 标签匹配成功")
            elif len(bulk_labels) > adata.n_obs:
                adata.obs['cell_type'] = bulk_labels['cell_type'].values[:adata.n_obs]
                print(f"  标签截取到前 {adata.n_obs} 个")
            else:
                print(f"  警告: 标签数量不匹配，使用聚类注释")
                adata.obs['cell_type'] = None
        except Exception as e:
            print(f"  读取标签失败: {e}")
            adata.obs['cell_type'] = None
    else:
        print("  标签文件不存在，使用聚类注释")
        adata.obs['cell_type'] = None
    
    # 6. 如果没有标签，使用聚类注释
    if adata.obs['cell_type'].isna().all() or adata.obs['cell_type'].iloc[0] is None:
        print_section("6. 使用聚类+标记基因注释")
        
        # PBMC标记基因
        PBMC_MARKERS = {
            'CD14+ Monocyte': ['CD14', 'LYZ', 'S100A8', 'S100A9'],
            'CD19+ B': ['CD19', 'MS4A1', 'CD79A', 'CD79B'],
            'CD34+': ['CD34', 'SPINK2'],
            'CD4+ T Helper': ['CD4', 'IL7R', 'CD3D', 'CD3E'],
            'Regulatory T': ['FOXP3', 'IL2RA', 'CTLA4'],
            'CD4+ Naive T': ['CCR7', 'LEF1', 'SELL'],
            'CD4+ Memory T': ['S100A4', 'AQP3'],
            'CD56+ NK': ['NCAM1', 'NKG7', 'GNLY', 'KLRD1'],
            'CD8+ Cytotoxic T': ['CD8A', 'CD8B', 'GZMK'],
            'CD8+ Naive T': ['CD8A', 'CCR7'],
            'Dendritic': ['FCER1A', 'CD1C', 'CLEC10A']
        }
        
        # 预处理
        adata_pp = adata.copy()
        sc.pp.normalize_total(adata_pp, target_sum=1e4)
        sc.pp.log1p(adata_pp)
        sc.pp.highly_variable_genes(adata_pp, n_top_genes=2000)
        sc.pp.scale(adata_pp, max_value=10)
        sc.tl.pca(adata_pp, n_comps=50)
        sc.pp.neighbors(adata_pp, n_neighbors=15, n_pcs=50)
        sc.tl.leiden(adata_pp, resolution=1.0)
        
        print(f"  聚类得到 {adata_pp.obs['leiden'].nunique()} 个cluster")
        
        # 为每个cluster分配类型
        adata_norm = adata.copy()
        sc.pp.normalize_total(adata_norm, target_sum=1e4)
        sc.pp.log1p(adata_norm)
        
        cluster_types = {}
        for cluster in adata_pp.obs['leiden'].unique():
            mask = adata_pp.obs['leiden'] == cluster
            best_type, best_score = 'Unknown', -np.inf
            
            for cell_type, markers in PBMC_MARKERS.items():
                valid = [g for g in markers if g in adata_norm.var_names]
                if valid:
                    expr = np.array(adata_norm[mask, valid].X.mean(axis=0)).flatten().mean()
                    if expr > best_score:
                        best_score, best_type = expr, cell_type
            
            cluster_types[cluster] = best_type
        
        adata.obs['cell_type'] = adata_pp.obs['leiden'].map(cluster_types).values
    
    # 7. 输出细胞类型分布
    print_section("7. 细胞类型分布")
    
    type_counts = adata.obs['cell_type'].value_counts()
    for ct, cnt in type_counts.items():
        pct = 100 * cnt / len(adata)
        rare = " ⭐稀有" if pct < 5 else ""
        print(f"    {ct}: {cnt} ({pct:.2f}%){rare}")
    
    # 8. 数据验证
    print_section("8. 数据验证")
    
    if not sparse.issparse(adata.X):
        adata.X = sparse.csr_matrix(adata.X)
    
    print(f"  细胞数: {adata.n_obs}")
    print(f"  基因数: {adata.n_vars}")
    print(f"  类型数: {adata.obs['cell_type'].nunique()}")
    print(f"  稀疏矩阵: ✓")
    
    # 9. 稀有细胞统计
    print_section("9. 稀有细胞类型 (<5%)")
    
    rare_stats = calculate_rare_stats(adata)
    if rare_stats is not None and len(rare_stats) > 0:
        print(rare_stats.to_string())
    
    # 10. 保存
    print_section("10. 保存数据")
    
    type_counts = adata.obs['cell_type'].value_counts()
    min_type = type_counts.idxmin()
    min_frac = type_counts.min() / len(adata)
    
    adata.uns['dataset_info'] = {
        'dataset_name': DATASET_NAME,
        'source': '10x Genomics + Zheng et al. labels',
        'n_cells': adata.n_obs,
        'n_genes': adata.n_vars,
        'n_types': adata.obs['cell_type'].nunique(),
        'rarest_type': min_type,
        'rarest_fraction': float(min_frac),
    }
    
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
    print(f"""
    ╔══════════════════════════════════════════════╗
    ║  数据集: {DATASET_NAME:<33} ║
    ║  细胞数: {adata_out.n_obs:<33} ║
    ║  基因数: {adata_out.n_vars:<33} ║
    ║  类型数: {adata_out.obs['cell_type'].nunique():<33} ║
    ╚══════════════════════════════════════════════╝
    """)
    
    return adata_out

if __name__ == "__main__":
    adata = process_68kpbmc()
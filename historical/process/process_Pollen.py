#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
处理 Pollen 数据集 (人类发育皮层及细胞系)
来源: Pollen et al. 2014 Nature Biotechnology
SRA: SRP041736
细胞数: 301 (原始) -> scCAD用249
类型数: 11

细胞类型说明:
- 2338/2339: 细胞系样本ID
- BJ fibroblast: BJ成纤维细胞系
- GW16/21 cortex: 孕16/21周人类发育皮层细胞
- HL60: HL60白血病细胞系
- iPSC: 诱导多能干细胞
- K562: K562白血病细胞系
- Keratinocyte: 角质形成细胞
- NPC: 神经祖细胞

用法:
    python process_Pollen.py
"""

import os
import re
import pandas as pd
import numpy as np
import scanpy as sc
from scipy import sparse
from datetime import datetime

# ============================================================
#   配置
# ============================================================
INPUT_FILE = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/Pollen/NBT_hiseq_linear_tpm_values.txt'
OUTPUT_DIR = '/home/liyang/BioJiaheWang/RARECELL/data/chuli'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'Pollen.h5ad')

# 细胞类型映射 (从细胞名前缀到规范标签)
CELL_TYPE_MAP = {
    'Hi_2338': '2338',
    'Hi_2339': '2339', 
    'Hi_BJ': 'BJ fibroblast',
    'Hi_GW16': 'GW16 cortex',
    'Hi_GW21': 'GW21 cortex',
    'Hi_GW21+3': 'GW21+3 cortex',
    'Hi_GW21+2': 'GW21+2 cortex',
    'Hi_HL60': 'HL60',
    'Hi_iPS': 'iPSC',
    'Hi_K562': 'K562',
    'Hi_Kera': 'Keratinocyte',
    'Hi_NPC': 'NPC'
}

# 标签含义说明
LABEL_DESCRIPTION = {
    '2338': '细胞系样本2338',
    '2339': '细胞系样本2339',
    'BJ fibroblast': 'BJ成纤维细胞系',
    'GW16 cortex': '孕16周人类发育皮层细胞',
    'GW21 cortex': '孕21周人类发育皮层细胞',
    'GW21+2 cortex': '孕21+2周人类发育皮层细胞',
    'GW21+3 cortex': '孕21+3周人类发育皮层细胞',
    'HL60': 'HL60白血病细胞系',
    'iPSC': '诱导多能干细胞',
    'K562': 'K562白血病细胞系',
    'Keratinocyte': '角质形成细胞',
    'NPC': '神经祖细胞'
}

def extract_cell_type(cell_name):
    """从细胞名提取类型"""
    # 去掉最后的数字编号 (如 Hi_K562_1 -> Hi_K562)
    prefix = re.sub(r'_\d+$', '', cell_name)
    return CELL_TYPE_MAP.get(prefix, prefix)

def print_header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def main():
    print_header("处理数据集: Pollen (Human Cortex & Cell Lines)")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据来源: Pollen et al. 2014 Nature Biotechnology")
    print(f"SRA: SRP041736")
    print(f"DOI: 10.1038/nbt.2967")
    
    # --------------------------------------------------------
    # 1. 检查输入文件
    # --------------------------------------------------------
    print_header("1. 检查输入文件")
    if not os.path.exists(INPUT_FILE):
        print(f"  ✗ 文件不存在: {INPUT_FILE}")
        return
    
    file_size = os.path.getsize(INPUT_FILE) / 1024 / 1024
    print(f"  ✓ {INPUT_FILE}")
    print(f"    大小: {file_size:.2f} MB")
    
    # --------------------------------------------------------
    # 2. 读取表达矩阵
    # --------------------------------------------------------
    print_header("2. 读取表达矩阵")
    df = pd.read_csv(INPUT_FILE, sep='\t', index_col=0)
    print(f"  原始矩阵: {df.shape[0]} 基因 × {df.shape[1]} 细胞")
    print(f"  细胞名示例: {list(df.columns[:5])}")
    print(f"  基因名示例: {list(df.index[:5])}")
    
    # --------------------------------------------------------
    # 3. 提取细胞类型
    # --------------------------------------------------------
    print_header("3. 提取细胞类型")
    cell_names = df.columns.tolist()
    cell_types = [extract_cell_type(c) for c in cell_names]
    
    # 检查未识别的类型
    unique_types = set(cell_types)
    unknown_types = [t for t in unique_types if t not in LABEL_DESCRIPTION]
    if unknown_types:
        print(f"  ⚠ 未识别的类型: {unknown_types}")
    
    type_counts = pd.Series(cell_types).value_counts()
    print("  细胞类型分布:")
    for ct in type_counts.index:
        desc = LABEL_DESCRIPTION.get(ct, '')
        print(f"    {ct}: {type_counts[ct]} - {desc}")
    
    # --------------------------------------------------------
    # 4. 创建AnnData对象
    # --------------------------------------------------------
    print_header("4. 创建AnnData对象")
    
    # 转置为 cells × genes，转换为稀疏矩阵
    X = df.values.T.astype(np.float32)
    X_sparse = sparse.csr_matrix(X)
    
    adata = sc.AnnData(X=X_sparse)
    adata.obs_names = cell_names
    adata.var_names = df.index.tolist()
    adata.obs['cell_type'] = cell_types
    
    print(f"  AnnData: {adata.n_obs} 细胞 × {adata.n_vars} 基因")
    
    # --------------------------------------------------------
    # 5. 基因筛选 (移除零表达基因)
    # --------------------------------------------------------
    print_header("5. 基因筛选")
    original_genes = adata.n_vars
    
    # 移除全零基因
    gene_sums = np.array(adata.X.sum(axis=0)).flatten()
    nonzero_genes = gene_sums > 0
    adata = adata[:, nonzero_genes]
    
    print(f"  原始基因数: {original_genes}")
    print(f"  移除零表达基因后: {adata.n_vars}")
    print(f"  移除了: {original_genes - adata.n_vars} 个基因")
    
    # --------------------------------------------------------
    # 6. 细胞类型分布分析
    # --------------------------------------------------------
    print_header("6. 细胞类型分布")
    counts = adata.obs['cell_type'].value_counts()
    rare_types = []
    
    for ct in counts.index:
        cnt = counts[ct]
        pct = 100 * cnt / len(adata)
        if pct < 5:
            rare_types.append(ct)
            print(f"  {ct}: {cnt} ({pct:.2f}%) ⭐稀有")
        else:
            print(f"  {ct}: {cnt} ({pct:.2f}%)")
    
    # --------------------------------------------------------
    # 7. 数据验证
    # --------------------------------------------------------
    print_header("7. 数据验证")
    checks = {
        "细胞数": adata.n_obs,
        "基因数": adata.n_vars,
        "类型数": adata.obs['cell_type'].nunique(),
        "细胞名唯一": len(adata.obs_names) == len(set(adata.obs_names)),
        "基因名唯一": len(adata.var_names) == len(set(adata.var_names)),
        "稀疏矩阵": sparse.issparse(adata.X),
        "cell_type列": 'cell_type' in adata.obs.columns,
        "无缺失标签": adata.obs['cell_type'].isna().sum() == 0
    }
    
    for check, value in checks.items():
        if isinstance(value, bool):
            print(f"  {check}: {'✓' if value else '✗'}")
        else:
            print(f"  {check}: {value}")
    
    print("\n  【与scCAD论文对比】")
    print(f"    scCAD论文: 249 cells, 6982 genes, 11 types")
    print(f"    当前数据:  {adata.n_obs} cells, {adata.n_vars} genes, {adata.obs['cell_type'].nunique()} types")
    print(f"    注: 原始数据301细胞，scCAD可能做了额外筛选")
    
    # --------------------------------------------------------
    # 8. 添加数据集元信息
    # --------------------------------------------------------
    print_header("8. 添加数据集元信息")
    
    rarest_type = counts.idxmin()
    rarest_fraction = counts.min() / len(adata)
    
    adata.uns['dataset_info'] = {
        'dataset_name': 'Pollen',
        'n_cells': int(adata.n_obs),
        'n_genes': int(adata.n_vars),
        'n_types': int(adata.obs['cell_type'].nunique()),
        'cell_types': list(adata.obs['cell_type'].unique()),
        'source': 'SRP041736',
        'original_source': 'Pollen et al. 2014 Nature Biotechnology',
        'doi': '10.1038/nbt.2967',
        'organism': 'Homo sapiens',
        'tissue': 'developing cortex and cell lines',
        'platform': 'SMARTer',
        'description': 'Human developing cortex cells and various cell lines',
        'processing_date': datetime.now().strftime('%Y-%m-%d'),
        'rarest_type': rarest_type,
        'rarest_fraction': float(rarest_fraction),
        'n_rare_types': len(rare_types),
        'label_description': LABEL_DESCRIPTION
    }
    
    print("  ✓ 元信息已添加")
    
    # --------------------------------------------------------
    # 9. 保存数据
    # --------------------------------------------------------
    print_header("9. 保存数据")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    adata.write(OUTPUT_FILE)
    
    file_size = os.path.getsize(OUTPUT_FILE) / 1024 / 1024
    print(f"  输出文件: {OUTPUT_FILE}")
    print(f"  文件大小: {file_size:.2f} MB")
    
    # --------------------------------------------------------
    # 10. 验证保存的文件
    # --------------------------------------------------------
    print_header("10. 验证保存的文件")
    adata_check = sc.read_h5ad(OUTPUT_FILE)
    print(f"  形状: {adata_check.shape}")
    print(f"  obs列: {list(adata_check.obs.columns)}")
    print(f"  稀疏矩阵: {'✓' if sparse.issparse(adata_check.X) else '✗'}")
    print(f"  cell_type类型数: {adata_check.obs['cell_type'].nunique()}")
    
    # 显示样本
    print("\n  【样本示例】")
    print(adata_check.obs.head(10).to_string())
    
    # --------------------------------------------------------
    # 11. 标签说明
    # --------------------------------------------------------
    print_header("11. 标签说明")
    print("  Pollen数据集包含人类发育皮层细胞和多种细胞系:")
    print("")
    for label, desc in LABEL_DESCRIPTION.items():
        if label in adata.obs['cell_type'].values:
            cnt = (adata.obs['cell_type'] == label).sum()
            print(f"  • {label}: {desc} ({cnt}细胞)")
    
    # --------------------------------------------------------
    # 完成
    # --------------------------------------------------------
    print_header("处理完成!")
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║  数据集: Pollen (Human Cortex & Cell Lines)               ║
    ║  细胞数: {adata.n_obs:<6}                                 ║
    ║  基因数: {adata.n_vars:<6}                                ║
    ║  类型数: {adata.obs['cell_type'].nunique():<6}                                       ║
    ║  稀有类型(<5%): {len(rare_types):<6}                      ║
    ╚══════════════════════════════════════════════════════════╝
    """)

if __name__ == '__main__':
    main()
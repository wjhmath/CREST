import scanpy as sc
import pandas as pd
import os
import anndata as ad
import numpy as np
from scipy import sparse

# ================= 配置 =================
data_dir = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE63473'
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE63473_Retina_Labeled.h5ad'
cluster_file = os.path.join(data_dir, 'retina_clusteridentities.txt')

print("=== 正在处理 GSE63473 (Macosko Retina) + Annotation ===")

# 1. 定义文件名列表 (7个批次)
samples = {
    '1': 'GSM1626793_P14Retina_1.digital_expression.txt.gz',
    '2': 'GSM1626794_P14Retina_2.digital_expression.txt.gz',
    '3': 'GSM1626795_P14Retina_3.digital_expression.txt.gz',
    '4': 'GSM1626796_P14Retina_4.digital_expression.txt.gz',
    '5': 'GSM1626797_P14Retina_5.digital_expression.txt.gz',
    '6': 'GSM1626798_P14Retina_6.digital_expression.txt.gz',
    '7': 'GSM1626799_P14Retina_7.digital_expression.txt.gz',
}

adatas = []

# 2. 读取矩阵
for batch_id, filename in samples.items():
    file_path = os.path.join(data_dir, filename)
    if not os.path.exists(file_path):
        print(f"❌ 文件缺失: {filename}")
        continue
        
    print(f"📖 读取批次 {batch_id}: {filename}...")
    try:
        df = pd.read_csv(file_path, sep='\t', index_col=0)
    except Exception as e:
        print(f"❌ 读取失败 (可能是坏文件): {e}")
        continue

    # 转置: (Genes x Cells) -> (Cells x Genes)
    adata_temp = sc.AnnData(df.T)
    
    # 【关键步骤】修正 Barcode 格式以匹配注释文件
    # 注释文件里的 Barcode 格式是 "r1_ATCG..."
    adata_temp.obs_names = [f"r{batch_id}_{bc}" for bc in adata_temp.obs_names]
    
    adata_temp.obs['batch'] = batch_id
    adata_temp.X = sparse.csr_matrix(adata_temp.X)
    
    adatas.append(adata_temp)

if not adatas:
    print("没有成功读取任何数据，退出。")
    exit()

# 3. 合并批次
print("\n🔗 正在合并所有批次...")
adata = ad.concat(adatas, merge="same")
print(f"   合并后维度: {adata.shape}")

# 4. 读取并合并注释
if os.path.exists(cluster_file):
    print(f"\n🏷️  正在加载注释文件: {cluster_file}")
    
    # 【关键修改】用空格分隔符读取
    clusters = pd.read_csv(cluster_file, sep=r'\s+', header=None, names=['cell_id', 'cluster_id'])
    clusters.set_index('cell_id', inplace=True)
    
    print("   注释文件预览:")
    print(clusters.head())
    
    # 合并到 adata
    common_cells = adata.obs_names.intersection(clusters.index)
    print(f"   ✅ 匹配到注释的细胞数: {len(common_cells)} / {adata.n_obs}")
    
    adata = adata[common_cells].copy()
    adata.obs['cell_type'] = clusters.loc[common_cells, 'cluster_id'].astype(str)
    
    print("\n   细胞类型分布:")
    print(adata.obs['cell_type'].value_counts())
else:
    print(f"\n⚠️  警告: 没找到 {cluster_file}")
    print("   生成的 h5ad 将不包含 cell_type 标签！")

# 5. 保存
print(f"\n💾 保存至: {output_file}")
adata.write(output_file, compression='gzip')
print("🎉 处理完成！")
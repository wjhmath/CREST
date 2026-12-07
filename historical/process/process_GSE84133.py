# -*- coding: utf-8 -*-
import pandas as pd
import scanpy as sc
import numpy as np
import os
import glob
import sys

# ================= 配置 =================
input_folder = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/GSE84133_unzipped'
output_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE84133.h5ad'

if not os.path.exists(os.path.dirname(output_file)):
    os.makedirs(os.path.dirname(output_file))

print("=== 开始处理 GSE84133 (完美适配版) ===")

files = sorted(glob.glob(os.path.join(input_folder, "*human*.csv.gz")))
if len(files) == 0:
    print("❌ 未找到人类样本文件！")
    sys.exit(1)

adatas = []

for f in files:
    fname = os.path.basename(f)
    print(f"1. 正在读取: {fname} ...")
    
    try:
        # index_col=0: 第一列 (Cell Name) 作为索引
        df = pd.read_csv(f, compression='gzip', index_col=0)
        
        # --- 核心修正步骤 ---
        # 提取混在矩阵里的元数据列
        # 根据您的截图，列名分别是 'barcode' 和 'assigned_cluster'
        
        # 1. 提取标签 (Ground Truth)
        if 'assigned_cluster' in df.columns:
            labels = df['assigned_cluster']
        else:
            print("   ⚠️ 警告: 未找到 'assigned_cluster' 列，尝试猜测...")
            # 如果列名有变，尝试找第二列
            labels = df.iloc[:, 1]
            
        # 2. 分离表达矩阵 (只保留基因列)
        # 删除非数字的列
        cols_to_drop = [c for c in ['barcode', 'assigned_cluster'] if c in df.columns]
        df_matrix = df.drop(columns=cols_to_drop)
        
        # 3. 强制转为数字 (现在应该全是纯数字了)
        df_matrix = df_matrix.astype(float)
        
        # 4. 构建 AnnData
        # 注意：这里不需要转置，因为源文件就是 Cell x Gene
        adata_temp = sc.AnnData(df_matrix)
        
        # 5. 把标签放回去
        adata_temp.obs['cell_type'] = labels.values
        adata_temp.obs['batch'] = fname.split('_')[1] # human1/2...
        
        adatas.append(adata_temp)
        print(f"   已处理: {adata_temp.n_obs} 个细胞")
        
    except Exception as e:
        print(f"   ❌ 处理失败: {e}")
        continue

# 2. 合并
print("2. 正在合并所有样本...")
if len(adatas) > 0:
    adata_final = sc.concat(adatas, join='outer')
    
    # 填补 NaN
    if not hasattr(adata_final.X, 'toarray'):
        adata_final.X[np.isnan(adata_final.X)] = 0
    
    print(f"   合并后维度: {adata_final.shape}")
    
    # 3. 检查结果
    print("3. 标签分布 (寻找 epsilon):")
    counts = adata_final.obs['cell_type'].value_counts()
    print(counts)
    
    if 'epsilon' in counts:
        print(f"\n✅ 成功提取到稀有 Epsilon 细胞: {counts['epsilon']} 个")
    
    # 4. 保存
    print(f"4. 保存至 {output_file} ...")
    adata_final.write(output_file, compression='gzip')
    print("✅ 处理完成！")
    
else:
    print("❌ 没有成功合并任何数据。")
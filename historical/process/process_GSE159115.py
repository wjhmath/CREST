# -*- coding: utf-8 -*-
import scanpy as sc
import pandas as pd
import os
import sys

# ================= 配置路径 =================
# 输入：刚才处理好的完整大文件
input_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE159115.h5ad'
# 输入：原始注释文件目录
anno_folder = '/home/liyang/BioJiaheWang/RARECELL/data/yuanshi'
# 输出：拆分后的保存目录
output_dir = '/home/liyang/BioJiaheWang/RARECELL/data/chuli'

print("=== 开始拆分 GSE159115 为两个独立数据集 ===")

# 1. 读取大文件
if not os.path.exists(input_file):
    print(f"❌ 找不到输入文件: {input_file}")
    sys.exit(1)

print(f"1. 正在读取完整数据集: {input_file} ...")
adata_all = sc.read_h5ad(input_file)
print(f"   完整数据总细胞数: {adata_all.n_obs}")

# 2. 定义拆分任务 (只拆分 scCAD 论文需要的两个)
tasks = [
    {
        "name": "Kidney_ccRCC",              # 输出文件名
        "csv": "GSE159115_ccRCC_anno.csv.gz", # 对应的注释
        "desc": "肾透明细胞癌 (Tumor)"
    },
    {
        "name": "Kidney_normal",             # 输出文件名
        "csv": "GSE159115_normal_anno.csv.gz", # 对应的注释
        "desc": "正常肾组织 (Normal)"
    }
]

# 3. 执行拆分
for task in tasks:
    name = task["name"]
    csv_name = task["csv"]
    desc = task["desc"]
    
    print(f"\n-------------------------------------------")
    print(f"正在处理: {desc}")
    print(f"目标文件: {name}.h5ad")
    
    csv_path = os.path.join(anno_folder, csv_name)
    if not os.path.exists(csv_path):
        print(f"❌ 找不到注释文件: {csv_path}")
        continue
        
    # 读取注释 CSV 获取 ID
    df = pd.read_csv(csv_path, index_col=0)
    
    # 清洗 ID (去掉 -1 后缀，与 adata_all 对齐)
    # 这一步非常关键，否则匹配不到
    target_indices = df.index.str.replace(r'-\d+$', '', regex=True)
    
    # 在大矩阵中找到这些细胞
    # 使用 intersection 取交集，确保安全
    valid_indices = adata_all.obs_names.intersection(target_indices)
    
    count = len(valid_indices)
    print(f"   匹配到细胞数: {count}")
    
    if count > 0:
        # 切片 (Subsetting)
        adata_sub = adata_all[valid_indices].copy()
        
        # 重新整理一下 AnnData (清理未使用的类别等)
        if 'batch' in adata_sub.obs:
            adata_sub.obs['batch'] = adata_sub.obs['batch'].astype(str)
            
        # 保存
        save_path = os.path.join(output_dir, f"{name}.h5ad")
        print(f"   正在保存至: {save_path}")
        adata_sub.write(save_path, compression='gzip')
        print(f"   ✅ {name} 处理完成！")
        
        # 简单验证一下特有的稀有细胞
        if name == "Kidney_normal":
            if 'PT-B' in adata_sub.obs['cell_type'].values:
                print("   [验证] 成功检测到 Normal 特有的 PT-B 细胞。")
    else:
        print(f"   ❌ 错误: 未能在主文件中找到属于 {csv_name} 的细胞！")

print("\n=== 全部拆分完成 ===")
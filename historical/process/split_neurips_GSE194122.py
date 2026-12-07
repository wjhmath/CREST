import scanpy as sc
import os

# ================= 配置 =================
input_file = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/GSE194122_BMMC.h5ad'
output_dir = '/home/liyang/BioJiaheWang/RARECELL/data/chuli/'

print("=== 根据 scCAD 标准拆分 GSE194122 ===")

# 1. 读取大文件
adata = sc.read_h5ad(input_file)
print(f"原始数据: {adata.shape}")

# 2. 定义拆分规则 (按 Site 拆分)
# batch 列的格式通常是 's1d1', 's2d1' (s=Site, d=Donor)
sites = ['s1', 's2', 's3', 's4']

for site in sites:
    # 筛选该 Site 的所有 batch
    site_batches = [b for b in adata.obs['batch'].unique() if site in b]
    
    # 提取子集
    adata_sub = adata[adata.obs['batch'].isin(site_batches)].copy()
    
    # 构建文件名 (对应 scCAD 列表)
    # s1 -> PBMC_bench_1
    # s2 -> PBMC_bench_2
    # s3 -> PBMC_bench_3 (或者归入 test，视具体论文而定，这里为了保险全部分开)
    # s4 -> PBMC_test
    
    if site == 's1':
        fname = 'GSE194122_PBMC_Bench_1.h5ad'
        desc = "PBMC-bench-1 (Site 1)"
    elif site == 's2':
        fname = 'GSE194122_PBMC_Bench_2.h5ad'
        desc = "PBMC-bench-2 (Site 2)"
    elif site == 's3':
        fname = 'GSE194122_PBMC_Bench_3.h5ad'
        desc = "PBMC-bench-3 (Site 3)"
    elif site == 's4':
        fname = 'GSE194122_PBMC_Test.h5ad'
        desc = "PBMC-test (Site 4)"
        
    out_path = os.path.join(output_dir, fname)
    
    # 统计稀有细胞
    print(f"\n--- 处理 {desc} ---")
    print(f"   维度: {adata_sub.shape}")
    
    if 'cell_type' in adata_sub.obs:
        counts = adata_sub.obs['cell_type'].value_counts()
        # 打印几个关键稀有细胞数量
        for rare in ['ILC1', 'cDC1', 'ASDC']:
            n = counts.get(rare, 0)
            if n > 0:
                print(f"   包含 {rare}: {n} ({n/adata_sub.n_obs*100:.2f}%)")
            else:
                print(f"   缺失 {rare}")
                
    # 保存
    adata_sub.write(out_path, compression='gzip')
    print(f"   ✅ 已保存: {fname}")

print("\n🎉 拆分完成！请在 scCAD 中将这 4 个文件作为独立数据集输入。")
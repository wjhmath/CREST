#!/usr/bin/env Rscript
# ==============================================================================
# 从SeuratData官方仓库导出PBMC3k标签
# ==============================================================================

options(repos = c(CRAN = "https://mirrors.tuna.tsinghua.edu.cn/CRAN/"))
options(SeuratData.repo.use = "http://seurat.nygenome.org")
options(timeout = 600)

# 安装SeuratData (不用GitHub)
if (!requireNamespace("SeuratData", quietly = TRUE)) {
  install.packages("SeuratData", repos = "http://seurat.nygenome.org")
}

library(SeuratData)
library(Seurat)

OUTPUT_CSV <- "/home/liyang/BioJiaheWang/RARECELL/data/yuanshi/PBMC3k/pbmc3k_seurat_annotations.csv"

cat("============================================================\n")
cat("导出PBMC3k官方细胞类型标签\n")
cat("============================================================\n\n")

# 安装pbmc3k数据集
if (!"pbmc3k" %in% InstalledData()$Dataset) {
  cat("安装pbmc3k数据集...\n")
  InstallData("pbmc3k")
}

# 加载数据
cat("加载pbmc3k...\n")
data("pbmc3k")
pbmc3k <- UpdateSeuratObject(pbmc3k)

# 查看标签
cat("\n细胞类型分布 (seurat_annotations):\n")
print(table(pbmc3k$seurat_annotations))

# 导出标签
labels <- data.frame(
  barcode = colnames(pbmc3k),
  cell_type = as.character(pbmc3k$seurat_annotations)
)
labels <- labels[!is.na(labels$cell_type), ]

write.csv(labels, OUTPUT_CSV, row.names = FALSE)

cat(sprintf("\n✅ 导出到: %s\n", OUTPUT_CSV))
cat(sprintf("   %d cells, %d types\n", nrow(labels), length(unique(labels$cell_type))))

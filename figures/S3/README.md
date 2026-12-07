# 补图 S3 · 权重剪枝与随机分组混合消融

以 11 月 28 日的单面板十柱终稿为准。使用现场原绘图程序 `plot_SF05_ablation.py` 的历史评分读取与汇总函数，重新计算冻结 `evaluations/20261113_010423_651869/ALL_METRICS.csv` 的五数据集等权差值。冻结表 SHA-256 为 `4490be9252a16b1bf64eb60e62d2c299d14f0db2f6e7dd87e52b6ffd729df8ff`。每个数据集含三种子和三个实验臂，合计 45 条；先按数据集聚合，再对五数据集等权取均值。[bar_values.tsv](../../../step03_figure_reproduction_20261208/S3/bar_values.tsv) 给出全部 10 个柱值。

本图布局按终稿坐标重建。图示为 F1、MCC、Precision、NMI 和 ARI，单位是完整模型减去消融臂后的百分比点。从成稿 PDF 和本次 PDF 分别读取 10 条矢量矩形高度并由坐标轴恢复数值，最大误差为 4.86×10⁻⁷ 百分点。[paper_10_bars.tsv](../../../step03_figure_reproduction_20261208/S3/paper_10_bars.tsv)

[S3.pdf](../../../step03_figure_reproduction_20261208/S3/S3.pdf) 的尺寸、文字及配色均与终稿对齐。MuPDF 144 dpi 逐页有 1,248/383,136 个像素发生通道差异，通道平均绝对差 0.00698/255，最大 12/255，主要在矢量及字形的抗锯齿边缘。超算重绘环境的 Matplotlib 为 3.9.4，终稿记录为 3.10.8。本次采用超算原历史汇总函数和新增终稿布局代码。[qa.json](../../../step03_figure_reproduction_20261208/S3/qa.json)

## 再执行

命令在审计根目录建立新运行目录并打印 PDF 路径。

在仓库根目录执行 `./crest verify S3` 可输出到新的超算目录。冻结读取路径与 SHA-256 见 [输入清单](../../config/frozen_inputs.tsv)。第三步证明与图件保存在 `/home/liyang/BioJiaheWang/CREST_repository_audit/step03_figure_reproduction_20261208/S3`。

# S4 · 相同融合嵌入下的 Leiden 分辨率

`S4.pdf` 与 `S4.svg` 由原工作目录的 270 条冻结评分重绘。程序以数据集、重复、方法和分辨率对齐随稿工作簿，先在各数据集内平均三次重复，再对十个数据集等权平均。a–g 展示 F1、Precision、MCC、FP、NMI、ARI、Recall。d 以千个细胞为单位，仅画总体曲线。h 取逐数据集检测 F1 最高的单分辨率。

`geometry.json` 核对 7 条总体曲线、60 条数据集曲线、7 条共识基线和 10 个最佳分辨率点，共 **84 个对象**。最大坐标差小于 **0.00012 PDF 点**。全页对照另附两种 PDF 引擎的像素差。旧两面板及六面板代码用于追溯；此目录的 `rebuild.py` 是可执行的八面板重绘入口。数据依据 (冻结 CSV) 和排版依据 (正式 PDF) 均由复跑脚本指明。

从上一级保留的入口选择 `S4` 可在新的超算目录重绘，图片、评分和原稿均保留原位置。

在仓库根目录执行 `./crest verify S4` 可输出到新的超算目录。冻结读取路径与 SHA-256 见 [输入清单](../../config/frozen_inputs.tsv)。第三步证明与图件保存在 `/home/liyang/BioJiaheWang/CREST_repository_audit/step03_figure_reproduction_20261208/S4`。

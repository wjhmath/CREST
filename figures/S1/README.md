# 补图 S1 · 真实数据检测与分区

`reproduced.pdf` 从随稿工作簿的 Supp. Fig. 1a–g 七张表重画，保留历史补图的排版。a–d 每项展示 189 个可用数据集与方法组合，并逐方法标注各自样本数。e 展示 169 个同数据集配对，方向为对照方法减 CREST。f、g 各使用 70 个分区结果。中心点为数据集等权均值，线段为四分位距。每个均值、四分位数与样本数均由逐次输入独立重算并核对。

`stage03_numeric.json` 保存七个面板的样本覆盖，`comparison.json` 保存纸面图的词数、矢量对象及像素差异。显示版式按此处可用的 Liberation Sans 字体与 Matplotlib 版本生成，存在微小像素差异。

在仓库根目录执行 `./crest verify S1` 可输出到新的超算目录。冻结读取路径与 SHA-256 见 [输入清单](../../config/frozen_inputs.tsv)。第三步证明与图件保存在 `/home/liyang/BioJiaheWang/CREST_repository_audit/step03_figure_reproduction_20261208/S1`。

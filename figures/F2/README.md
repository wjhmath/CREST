# 图 2 · 六场景模拟基准

`reproduced.pdf` 是整张图 2 的新绘图。绘图入口 `render.py` 在独立目录调用原 v5 实现，数据改用 11 月 28 日源工作簿。图 2a 和 2c 读 660 条冻结检测记录，2b 用 330 条逐类型记录重新汇总均值及样本 SEM，2d 使用 420 条分区及相应检测结果。历史 v5 口径中 CellSIUS 在 dataset_006、dataset_007 的六个逐类型非零记录，在正式工作簿中按零预测规则为 0。论文图 2d 的黑色轮廓在独立绘图后补入。

`rendered_bars.tsv` 对照了重绘 PDF 的 66 根图 2a 柱和 33 根图 2b 柱，以及 99 条 SEM 误差线。读取实际矢量几何并依据各图的 0/1 刻度换算，最大绝对误差低于 10⁻⁶。`comparison.json` 保存页尺寸、文字计数及 72/144 dpi 的像素比对。正式稿纸面图仅作参照。

从当前目录用超算 `rarecell_env/bin/python -I -B render.py` 重绘，`compare_benchmarks.py F2` 重做验收。

在仓库根目录执行 `./crest verify F2` 可输出到新的超算目录。冻结读取路径与 SHA-256 见 [输入清单](../../config/frozen_inputs.tsv)。第三步证明与图件保存在 `/home/liyang/BioJiaheWang/CREST_repository_audit/step03_figure_reproduction_20261208/F2`。

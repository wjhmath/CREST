# 图 3 · 真实基准及视网膜 UMAP

`reproduced.pdf` 使用真实基准 v11 矢量布局及 11 月 28 日来源工作簿重画 a，包含 11×8 方法汇总位置和 20×11 热图位置。检测分数依据有标注细胞；缺失项留空，采用 κ 标签。b 保留 v12 下半部现存的 12 面板底图。历史底图与论文下半部在 72 dpi 逐像素一致。维护入口 `render.py` 使用同一组工作簿值和坐标重新生成两套版本。

`independent.pdf` 以及 `panel_b_independent.pdf` 的 b 独立读取同一工作簿中的 41,582 个细胞和同一套历史 UMAP 坐标。采用共享坐标绘出 Reference、8 个有旧预测的方法及 3 个只有坐标背景的方法。全部 32 项 TP、FP、FN、TN 与封存预测清单逐项一致。独立版的布局、点径及图例由存留参考重建，存在与终稿的视觉差异。`stage03_numeric.json` 保存逐方法核验，`comparison.json` 保存完整页和冻结 b 的视觉对照。

`verify_vector.py` 从正式与重绘 PDF 对照 88 个评分位置及 220 个热图位置。79 根正值柱的几何宽度与工作簿相符，另外定位到 8 个缺失位置和 1 个负值标记。`vector_checks.tsv` 保存两份 PDF 的逐对象读数。

在仓库根目录执行 `./crest verify F3` 可输出到新的超算目录。冻结读取路径与 SHA-256 见 [输入清单](../../config/frozen_inputs.tsv)。第三步证明与图件保存在 `/home/liyang/BioJiaheWang/CREST_repository_audit/step03_figure_reproduction_20261208/F3`。

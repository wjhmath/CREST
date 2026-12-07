# 图 5 · 肾损伤、外部 RNA 和 Xenium 空间投射

`reproduced.pdf` 由历史 v7 绘图入口与 v3、v4 和 v8 冻结读取链重绘全部七个面板。包含六张切片、50,175 个既有 t-SNE 细胞核坐标、标志基因表达、发现和验证队列的文库比例、冻结的 Day14R 校准及 Day14L/R 邻域统计。程序校验原 v7 中的 30 项输入和 3 个读入文件的 SHA-256、v3 渲染器和 v4 坐标；新生成的 30 项输入清单与原运行逐字节一致。

c 面板按终稿统一 24 个小鼠基因名称，g 面板采用 neighborhood 拼写。提取的全部文字行和页尺寸与终稿一致。PDF 与 SVG 均为矢量，栅格对象数为 0；SVG 有 174 个可编辑文本元素。144 dpi 下，1,493,723 个像素中的 548 个有差异。所有差异像素均位于 c 面板标志基因文字范围内。 各通道平均绝对差为 0.01073/255。重绘 PDF 的文件字节与终稿有差异。

在仓库根目录执行 `./crest verify F5` 可输出到新的超算目录。冻结读取路径与 SHA-256 见 [输入清单](../../config/frozen_inputs.tsv)。第三步证明与图件保存在 `/home/liyang/BioJiaheWang/CREST_repository_audit/step03_figure_reproduction_20261208/F5`。

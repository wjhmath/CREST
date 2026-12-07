# CREST 实验图复跑仓库

本仓库从超算现存的冻结结果复跑图 2–8 和补图 S1–S4，共 11 张图、17 个图页。图件依据 2026 年 11 月 28 日稿件。原预测、分区、坐标、评分和工作簿均保存在超算原路径。入口只调用绘图代码和图面核验，生成的文件写入超算上新的 `crest_final_run_*`。

## 快速开始

在超算登录终端，从本仓库根目录执行。

```bash
./crest list
./crest show F3
./crest check
./crest verify
```

| 命令 | 行为 |
|---|---|
| `./crest list` | 列出 11 张实验图和入口。 |
| `./crest show F3` | 查看图号对应的脚本、论文文件、冻结结果路径和 SHA-256。 |
| `./crest env` | 打印该入口实际加载的库、字体及系统工具版本。 |
| `./crest check [图号…]` | 核验代码清单、环境和已锁定的冻结文件。 |
| `./crest draw [图号…]` | 从冻结结果重绘。省略图号时画全部 11 张。 |
| `./crest verify [图号…]` | 在新目录重绘，核对实际读取路径、冻结结果指纹和已逐页对照论文的 PDF。 |
 
例如 `./crest verify F2 S4` 仅复跑图 2 和 S4。每次运行生成独立的 `validation.json`、逐图日志和文件访问轨迹。整套验证将新输出与第三步已经过两种 PDF 引擎逐页核验的重绘件对照。同一页的 PDF 对象和图形流一致即通过，存在结构差异时再比较实际像素。原稿 PDF 的指纹独立核验。图 3 的独立重绘版也纳入验证。

## 运行环境

入口从同级超算项目调用既有 Miniconda，激活 `/home/liyang/BioJiaheWang/RARECELL/rarecell_env` 并用该环境的 Python 运行。当前环境为 Python 3.9.23、Matplotlib 3.9.4、NumPy 1.24.4、pandas 2.3.1、SciPy 1.13.1、openpyxl 3.1.5、PyMuPDF 1.24.14、Pillow 11.3.0。绘图使用 Agg，数值库限制单线程。Liberation Sans、DejaVu Sans、Poppler 和 strace 的实际路径、版本及字体指纹在 [运行环境清单](config/environment.json)。图 6 的入口另设置原稿导出时区 Asia/Shanghai。

环境记录来自解释器实际加载的模块。已有 Conda 环境、字体以及 HPC 原路径足以执行本仓库。

## 图件和冻结结果

[逐图入口和终稿页码](config/experimental_figures.tsv) 给出每张图的脚本及论文页码。[冻结读取清单](config/frozen_inputs.tsv) 锁定每个运行依赖的路径和 SHA-256，路径起点为 `/home/liyang/BioJiaheWang/`。[历史结果索引](config/upstream_results.tsv) 接回上游预测、坐标和统计来源。每张图的具体说明如下。

| 图件 | 冻结结果与绘图范围 |
|---|---|
| [F2](figures/F2/README.md) | MAIN6 历史预测经核验后的终稿工作簿，含 2b 对两次空预测的六个零分。 |
| [F3](figures/F3/README.md) | FINAL20 指标、冻结视网膜 UMAP 和逐细胞判定。主交付使用与论文对照过的历史 3b 图层，独立版按保存坐标和判定绘制 3b。 |
| [F4](figures/F4/README.md) | 胰腺 v3 冻结坐标及表达矩阵、v4 β 细胞评分和通路表。 |
| [F5](figures/F5/README.md) | 肾损伤、外部 RNA 及 Xenium v7 输入清单，使用保存的 t-SNE 坐标、校准和邻域表。 |
| [F6](figures/F6/README.md) | v13 蛋白组冻结结果和 v14 渲染器。 |
| [F7](figures/F7/README.md) | 小鼠脑 Xenium v13/v15 源表、保存的坐标与 ROI 边界、已对齐的历史判定。 |
| [F8](figures/F8/README.md) | 黑色素瘤 v18–v21 上游清单、冻结细胞和克隆表、已核验的 v22 绘图器。 |
| [S1](figures/S1/README.md) | FINAL20 正式汇总工作表、各方法的可用分母及共同设置的分区结果。 |
| [S2](figures/S2/README.md) | 冻结图谱矩阵、七页顺序和终稿工作表。 |
| [S3](figures/S3/README.md) | 已封存的 45 条消融成绩，逐数据集配对后计算十根柱。 |
| [S4](figures/S4/README.md) | 270 条已匹配的 Leiden 和 CREST 评分重画八面板，逐条核对正式工作簿与 84 个数据矢量对象。 |

F2、F3、S1、S2 的历史布局脚本从本仓库读取。个案中仍按原运行清单读取超算的历史绘图代码及冻结数据，实际使用的文件均在清单中锁定。代码版本和更早的实验溯源见先前的 Git 提交与 `final_trace_20261207`。S4 当前入口是重新编写的八面板重绘程序。早期模拟包装脚本的原路径和文件大小已存证，图 2 复跑读取冻结结果。

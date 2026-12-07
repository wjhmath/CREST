# CREST 小鼠脑 Xenium 实操教程

以论文图 7 为例，学习怎样读取已保存的 CREST 分区，按细胞编号连接坐标与 Allen 计算参考，画全切片与固定视野，并核对论文中的关键数字。示例沿用种子 42 的冻结结果。

| 文件 | 用途 |
|---|---|
| [Tutorial_01_spatial.html](Tutorial_01_spatial.html) | 网页教程。按节展示说明、可复制的代码、实际运行输出和两张空间图，图片已嵌入。 |
| [Tutorial_01_spatial.ipynb](Tutorial_01_spatial.ipynb) | 带已执行输出的 Notebook。交互运行时请选择已有 `rarecell_env` 对应的 Python 内核。 |
| [tutorial_01_spatial.py](tutorial_01_spatial.py) | 可在超算终端直接复跑的同一示例。 |
| [verification.json](verification.json) | 终端、Notebook 和论文图 7 的验收记录。 |

## 从超算终端复跑

```bash
cd /home/liyang/BioJiaheWang/CREST_repository_audit/CREST_tutorial_20261208
/home/liyang/BioJiaheWang/RARECELL/rarecell_env/bin/python -I -B tutorial_01_spatial.py
```

脚本校验三个冻结文件的 SHA-256，然后在超算审计目录中新建 `crest_tutorial_f7_*`。预期输出和计数见 `example_output/`。其中 C25 的全切片分区数为 468，C27 为 153；两个 600 µm 视野内分别有 125 和 141 个目标簇细胞。

教程中的点表示细胞质心。要核对包括真实细胞和核轮廓在内的论文图 7 全部八个面板，请在 [最终仓库](../CREST_final_code_20261208/README.md) 的目录中运行 `./crest verify F7`。本教程验证使用最终提交 `42250158720e` 和论文 11 月 28 日稿件。

操作顺序参考 [GraphST 实操教程](https://deepst-tutorials.readthedocs.io/en/latest/Tutorial%202_scRNA%20and%20ST%20data%20integration.html#Visualization-of-single-cell-data-distribution-in-ST-tissue)。教程样图使用 CREST 的 Xenium 数据和冻结结果。

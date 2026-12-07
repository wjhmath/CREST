# %% [markdown]
# CREST 教程 01 · 在小鼠脑组织中查看稀有细胞
#
# 本例使用论文图 7 的小鼠脑 Xenium 切片。从已保存的细胞坐标和 CREST 分区出发，
# 把 C25、C27 画回组织，再用已存的 Allen 计算参考核对重合细胞数。
# 最后将结果与论文图 7 对照，并复跑完整图件。
#
# 从同一超算运行即可。示例读取种子 42 的冻结结果，C25、C27 是论文选出的两个示例簇。
# 相邻细胞的组织分布用质心表示。Allen 标签是计算参考，重合数适合做结果核对。
# 此工作流处理已测量到的单细胞坐标和类别。

# %% [markdown]
## 1. 准备环境和输出目录
#
# 在最终仓库可先运行 `./crest env` 查看固定环境，以及 `./crest show F7` 找到论文图和冻结输入。
# 以下代码在现有 `rarecell_env` 中运行，图和表写入超算上一份独立的新目录。
# 一个终端实例使用一个输出目录，Notebook 内可以在同一会话重复执行绘图单元。

# %%
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

BASE = Path("/home/liyang/BioJiaheWang")
AUDIT = BASE / "CREST_repository_audit"
REPO = AUDIT / "CREST_final_code_20261208"
run = os.environ.get("CREST_SPATIAL_TUTORIAL_OUTPUT")
out = Path(run).resolve() if run else Path(tempfile.mkdtemp(prefix="crest_tutorial_f7_", dir=AUDIT))
if AUDIT not in out.parents:
    raise ValueError(f"输出目录须位于超算审计根目录下：{AUDIT}")
out.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(out / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

print(f"教程输出目录 {out}")

# %% [markdown]
## 2. 读取三个冻结文件
#
# `ALL_CELL_DISPLAY.csv.gz` 给出一个细胞一行的空间坐标与既有分区，
# `ALLEN_COMPUTATIONAL_REFERENCE.csv.gz` 给出同批细胞的 Allen 子类和支持度，
# `ROI_GEOMETRY.json` 保存图 7b 的视野中心。以下代码只加载要用的列。
# 三者先与最终仓库的 `config/frozen_inputs.tsv` 对照 SHA-256，再读入。

# %%
figure_root = Path("RARECELL/scRareCell/paper_figures/Figure7_spatial")
sample = "XeniumPrime5K_MouseBrain_XOA300"
v13 = figure_root / "figures" / sample / "spatial_story_v13/run_3b18efbf15b6"
source = {
    "cells": v13 / "ALL_CELL_DISPLAY.csv.gz",
    "reference": figure_root / "analysis" / sample / "allen_reference_v9/ALLEN_COMPUTATIONAL_REFERENCE.csv.gz",
    "roi": v13 / "ROI_GEOMETRY.json",
}

with (REPO / "config/frozen_inputs.tsv").open(encoding="utf-8", newline="") as f:
    locks = {r["path"]: r["sha256"] for r in csv.DictReader(f, delimiter="\t") if r["figure"] == "F7"}

verified = {}
for label, relative_path in source.items():
    path = BASE / relative_path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != locks.get(relative_path.as_posix()):
        raise ValueError(f"冻结文件指纹不符：{path}")
    verified[label] = {"file": str(path), "sha256": digest}
    print(f"{label:9} SHA-256 OK  {path.name}")

xy = ["x_centroid", "y_centroid"]
display_cells = pd.read_csv(BASE / source["cells"], usecols=["model_id", "cluster42", *xy])
reference = pd.read_csv(BASE / source["reference"], usecols=["model_id", "subclass_id", "subclass_q"])
rois = json.loads((BASE / source["roi"]).read_text(encoding="utf-8"))

# %% [markdown]
## 3. 按细胞编号连接并验证计数
#
# 两张表按 `model_id` 一对一连接，即使文件行顺序改变仍能正确对齐。
# CREST 簇来自 `cluster42`，筛选 C25 或 C27 即可。Allen 参考高亮另外使用子类 ID
# 和 `subclass_q ≥ 0.8`，支持度阈值只用于展示参考标签，未达阈值的细胞仍保留在组织背景中。
# 分别统计已有分区、参考高亮及两者的交集。

# %%
cells = display_cells.merge(reference, on="model_id", how="outer", validate="one_to_one", indicator=True)
if not (len(cells) == 62_455 and cells["_merge"].eq("both").all() and cells["cluster42"].nunique() == 29):
    raise ValueError("坐标表的细胞或已有分区与冻结参考表未完整对应")
if not np.isfinite(cells[xy + ["subclass_q"]].to_numpy(dtype=float)).all():
    raise ValueError("坐标或参考支持度存在缺失或非有限值")

groups = {25: ("Car3 Glut", "CS20230722_SUBC_001"), 27: ("CHOR", "CS20230722_SUBC_325")}
masks = {}
rows = []
for cluster, (label, subclass_id) in groups.items():
    predicted = cells["cluster42"].eq(cluster)
    supported = cells["subclass_id"].eq(subclass_id) & cells["subclass_q"].ge(0.8)
    masks[cluster] = (predicted, supported)
    rows.append({
        "cluster": f"C{cluster}", "allen_reference": label, "crest_cluster": int(predicted.sum()),
        "reference_highlight": int(supported.sum()), "overlap": int((predicted & supported).sum()),
    })

summary = pd.DataFrame(rows)
expected = [[468, 384, 379], [153, 134, 133]]
if summary[["crest_cluster", "reference_highlight", "overlap"]].values.tolist() != expected:
    raise ValueError(f"计数与图 7a 核对值不同：{summary.to_dict('records')}")
summary.to_csv(out / "f7_overlap_counts.csv", index=False)
print(f"全部细胞：{len(cells):,}；已有簇数：{cells['cluster42'].nunique()}")
print(summary.to_string(index=False))

# %% [markdown]
## 4. 画全组织分布图
#
# 每一点表示一个已测细胞的质心。两个面板使用相同的微米坐标和纵横比例。
# Xenium 图像坐标的 y 轴向下增加，所以把 y 轴上限放在下方。
# 图例区分仅属于 CREST 目标簇、仅达到参考高亮条件、二者重合。灰点保留其余细胞的组织背景。
# 先看完整切片，再根据虚线框定位下一节的固定视野。

# %% [figure]
from matplotlib.patches import Rectangle

palette = {"background": "#aab5bf", "cluster": "#177e89", "reference": "#b45313", "overlap": "#6246a7"}
font = {"font.family": "Liberation Sans", "font.size": 9, "text.color": "#263746", "axes.labelcolor": "#263746"}

def draw_points(ax, predicted, supported, visible, scale):
    categories = (
        (visible & ~(predicted | supported), "background", .35 if scale == "whole" else 5, .50),
        (visible & (predicted & ~supported), "cluster", 7 if scale == "whole" else 26, .93),
        (visible & (~predicted & supported), "reference", 11 if scale == "whole" else 33, .98),
        (visible & (predicted & supported), "overlap", 7 if scale == "whole" else 26, .93),
    )
    for selected, key, size, opacity in categories:
        ax.scatter(cells.loc[selected, xy[0]], cells.loc[selected, xy[1]], s=size,
                   c=palette[key], alpha=opacity, linewidths=0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#91a0ad")

def scale_bar(ax, length):
    x_left, x_right = ax.get_xlim()
    y_bottom, y_top = ax.get_ylim()
    start = x_left + .065 * (x_right - x_left)
    y = y_bottom - .08 * (y_bottom - y_top)
    ax.plot([start, start + length], [y, y], color="#263746", lw=2.2, solid_capstyle="butt", zorder=6)
    ax.text(start + length / 2, y - .022 * (y_bottom - y_top), f"{length:,} µm",
            ha="center", va="bottom", fontsize=8, zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .94, "pad": 1.8})

def footer_legend(fig):
    labels = [("cluster", "CREST cluster only"), ("reference", "Allen highlight only"), ("overlap", "Overlap")]
    markers = [Line2D([0], [0], marker="o", lw=0, color=palette[k], markersize=6, label=l)
               for k, l in labels]
    fig.legend(handles=markers, loc="lower center", bbox_to_anchor=(.5, .01), ncol=3, frameon=False)

def save_display(fig, name):
    path = out / name
    fig.savefig(path, dpi=185, facecolor="white")
    plt.close(fig)
    print(path)
    if "get_ipython" in globals() and get_ipython() is not None:
        from IPython.display import Image, display
        display(Image(filename=str(path)))

boxes = {item["cluster"]: item for item in rois}
with plt.rc_context(font):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.15))
    fig.subplots_adjust(top=.8, bottom=.18, left=.075, right=.97, wspace=.27)
    fig.suptitle("CREST rare-cell clusters in the Xenium mouse brain section", fontsize=16, x=.075, ha="left", y=.977)
    fig.text(.075, .885, "Saved seed-42 clusters and supported Allen reference labels  |  62,455 cell centroids",
             color="#496173")
    all_cells = np.ones(len(cells), dtype=bool)
    xmin, xmax = cells[xy[0]].agg(["min", "max"])
    ymin, ymax = cells[xy[1]].agg(["min", "max"])
    for ax, (cluster, (label, _)) in zip(axes, groups.items()):
        predicted, supported = masks[cluster]
        draw_points(ax, predicted, supported, all_cells, "whole")
        ax.set_xlim(xmin - 100, xmax + 100)
        ax.set_ylim(ymax + 100, ymin - 100)
        ax.set_title(f"C{cluster} / {label} reference", loc="left", fontweight="bold")
        cx, cy = boxes[cluster]["centre_um"]
        ax.add_patch(Rectangle((cx - 300, cy - 300), 600, 600, fill=False,
                               lw=1.05, linestyle="--", edgecolor="#405d6f"))
        scale_bar(ax, 1000)
    footer_legend(fig)
    save_display(fig, "f7_whole_section.png")

# %% [markdown]
## 5. 放大两个 600 µm 的固定视野
#
# 从已保存的视野中心出发，在 x 和 y 方向各取 ±300 µm，并对边界使用闭区间。
# 分别记录框内的全部细胞和其中属于目标簇的细胞。
# 这里展示的是质心示例。论文图 7b 还画了实测的细胞边界和核轮廓。

# %% [figure]
region_rows = []
with plt.rc_context(font):
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.4))
    fig.subplots_adjust(top=.79, bottom=.18, left=.11, right=.96, wspace=.31)
    fig.suptitle("Zoom into the two saved 600 µm windows", fontsize=16, x=.11, ha="left", y=.97)
    fig.text(.11, .885, "Centroid view with the same cluster and reference highlighting",
             color="#496173")
    for ax, (cluster, (label, _)) in zip(axes, groups.items()):
        predicted, supported = masks[cluster]
        cx, cy = boxes[cluster]["centre_um"]
        left, right = cx - 300, cx + 300
        top, bottom = cy - 300, cy + 300
        in_box = cells[xy[0]].between(left, right) & cells[xy[1]].between(top, bottom)
        total, hits = int(in_box.sum()), int((predicted & in_box).sum())
        if hits != boxes[cluster]["target_in_box"]:
            raise ValueError(f"C{cluster} 的视野预测计数与冻结几何不符")
        region_rows.append({"cluster": f"C{cluster}", "width_um": 600, "height_um": 600,
                            "all_cells": total, "crest_cluster": hits})
        draw_points(ax, predicted, supported, in_box, "zoom")
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_title(f"C{cluster} · {hits} of {total:,} cells", loc="left", fontweight="bold")
        scale_bar(ax, 100)
    regions = pd.DataFrame(region_rows)
    if regions[["all_cells", "crest_cluster"]].values.tolist() != [[1012, 125], [1268, 141]]:
        raise ValueError(f"固定视野细胞总数不符：{regions.to_dict('records')}")
    regions.to_csv(out / "f7_roi_counts.csv", index=False)
    print(regions.to_string(index=False))
    footer_legend(fig)
    save_display(fig, "f7_roi_centroids.png")

# %% [markdown]
## 6. 与论文图 7 核对
#
# 检查两个层次的计数。全切片上 C25 有 468 个、C27 有 153 个历史分区细胞；
# 在两个固定视野内，分别绘出其中 125 个和 141 个。
# 全切片与局部使用了不同范围，视野计数以质心为准。
#
# 若需要论文图 7 全部八个面板，回到最终仓库，在超算终端运行以下命令。
#
# ```bash
# cd /home/liyang/BioJiaheWang/CREST_repository_audit/CREST_final_code_20261208
# ./crest verify F7
# ```
#
# 命令在一个新的超算目录保存 `F7/F7.pdf`、`F7.log` 和 `validation.json`。
# `validation.json` 的 `status` 为 `PASS` 表示已与冻结输入及论文核验稿完成对照。
# 主文 2026 年 11 月 28 日编译稿第 16 页有完整图 7。
#
# 步骤编排参考 [GraphST 的实操教程](https://deepst-tutorials.readthedocs.io/en/latest/Tutorial%202_scRNA%20and%20ST%20data%20integration.html#Visualization-of-single-cell-data-distribution-in-ST-tissue)。

# %%
validation = {
    "status": "PASS",
    "figure": "F7",
    "cells": len(cells),
    "stored_clusters": int(cells["cluster42"].nunique()),
    "files": verified,
    "whole_section_counts": summary.to_dict(orient="records"),
    "roi_counts": regions.to_dict(orient="records"),
}
(out / "tutorial_validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"教程检查通过：{out / 'tutorial_validation.json'}")


"""Draw the two centroid views using existing coordinates and annotations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from .analysis import GROUPS, WINDOW_UM
from .inputs import XY


PALETTE = {"background": "#aab5bf", "cluster": "#177e89", "reference": "#b45313", "overlap": "#6246a7"}
FONT = {"font.family": "Liberation Sans", "font.size": 9, "text.color": "#263746", "axes.labelcolor": "#263746"}


def _draw_points(ax, cells, assigned, supported, visible, *, whole):
    categories = (
        (visible & ~(assigned | supported), "background", .35 if whole else 5, .50),
        (visible & (assigned & ~supported), "cluster", 7 if whole else 26, .93),
        (visible & (~assigned & supported), "reference", 11 if whole else 33, .98),
        (visible & (assigned & supported), "overlap", 7 if whole else 26, .93),
    )
    for selected, key, size, opacity in categories:
        ax.scatter(cells.loc[selected, XY[0]], cells.loc[selected, XY[1]], s=size,
                   c=PALETTE[key], alpha=opacity, linewidths=0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#91a0ad")


def _scale_bar(ax, length):
    x_left, x_right = ax.get_xlim()
    y_bottom, y_top = ax.get_ylim()
    start = x_left + .065 * (x_right - x_left)
    y = y_bottom - .08 * (y_bottom - y_top)
    ax.plot([start, start + length], [y, y], color="#263746", lw=2.2, solid_capstyle="butt", zorder=6)
    ax.text(start + length / 2, y - .022 * (y_bottom - y_top), f"{length:,} µm",
            ha="center", va="bottom", fontsize=8, zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .94, "pad": 1.8})


def _finish(fig, output: Path) -> Path:
    labels = [("cluster", "CREST cluster only"), ("reference", "Allen highlight only"), ("overlap", "Overlap")]
    markers = [Line2D([0], [0], marker="o", lw=0, color=PALETTE[key], markersize=6, label=label)
               for key, label in labels]
    fig.legend(handles=markers, loc="lower center", bbox_to_anchor=(.5, .01), ncol=3, frameon=False)
    try:
        fig.savefig(output, dpi=185, facecolor="white")
    finally:
        plt.close(fig)
    return output


def render_whole_section(cells, clusters, regions, output: Path) -> Path:
    """Render both saved clusters over the full tissue section."""

    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.15))
        fig.subplots_adjust(top=.8, bottom=.18, left=.075, right=.97, wspace=.27)
        fig.suptitle("CREST rare-cell clusters in the Xenium mouse brain section",
                     fontsize=16, x=.075, ha="left", y=.977)
        fig.text(.075, .885, "Saved seed-42 clusters and supported Allen reference labels  |  62,455 cell centroids",
                 color="#496173")
        all_cells = np.ones(len(cells), dtype=bool)
        xmin, xmax = cells[XY[0]].agg(["min", "max"])
        ymin, ymax = cells[XY[1]].agg(["min", "max"])
        for ax, (cluster, (label, _)) in zip(axes, GROUPS.items()):
            assigned, supported = clusters.masks[cluster]
            _draw_points(ax, cells, assigned, supported, all_cells, whole=True)
            ax.set_xlim(xmin - 100, xmax + 100)
            ax.set_ylim(ymax + 100, ymin - 100)
            ax.set_title(f"C{cluster} / {label} reference", loc="left", fontweight="bold")
            left, _, top, _ = regions.bounds[cluster]
            ax.add_patch(Rectangle((left, top), WINDOW_UM, WINDOW_UM, fill=False,
                                   lw=1.05, linestyle="--", edgecolor="#405d6f"))
            _scale_bar(ax, 1000)
        return _finish(fig, output)


def render_regions(cells, clusters, regions, output: Path) -> Path:
    """Render the two 600 µm windows at the same aspect ratio as the full section."""

    with plt.rc_context(FONT):
        fig, axes = plt.subplots(1, 2, figsize=(9, 5.4))
        fig.subplots_adjust(top=.79, bottom=.18, left=.11, right=.96, wspace=.31)
        fig.suptitle("Zoom into the two saved 600 µm windows", fontsize=16, x=.11, ha="left", y=.97)
        fig.text(.11, .885, "Centroid view with the same cluster and reference highlighting", color="#496173")
        counts = regions.counts.set_index("cluster")
        for ax, cluster in zip(axes, GROUPS):
            assigned, supported = clusters.masks[cluster]
            left, right, top, bottom = regions.bounds[cluster]
            _draw_points(ax, cells, assigned, supported, regions.masks[cluster], whole=False)
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
            count = counts.loc[f"C{cluster}"]
            ax.set_title(f"C{cluster} · {count['crest_cluster']} of {count['all_cells']:,} cells",
                         loc="left", fontweight="bold")
            _scale_bar(ax, 100)
        return _finish(fig, output)

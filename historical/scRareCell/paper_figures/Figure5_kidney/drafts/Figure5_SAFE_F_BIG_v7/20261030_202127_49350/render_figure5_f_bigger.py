#!/usr/bin/env python3

import sys
import json
import hashlib
import traceback
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.lines import Line2D


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    check(spec is not None and spec.loader is not None,
          "Cannot import " + str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def get_previous(root):
    pointer = root / "drafts/Figure5_BEAUTIFIED_v4/LAST_RUN.txt"
    check(pointer.is_file(), "Missing v4 run pointer")

    previous = Path(pointer.read_text().strip())
    check(previous.is_dir(), "Missing previous v4 directory")

    for view, name in [
        ("t-SNE", "Figure5_BEAUTIFIED_tSNE"),
        ("UMAP", "Figure5_BEAUTIFIED_UMAP"),
    ]:
        stem = previous / "figures" / name
        if stem.with_suffix(".pdf").is_file() and stem.with_suffix(".svg").is_file():
            return previous, view, name

    raise RuntimeError("No valid previous vector PDF/SVG found")


def read_coordinates(M, previous, view, pt):
    path = previous / "source_data/panel_b_display_coordinates.csv.gz"
    check(path.is_file(), "Missing saved coordinates: " + str(path))

    data = pd.read_csv(path, dtype={"model_id": str})

    xcol = view + "1"
    ycol = view + "2"

    required = {
        "model_id", "state", "is_rare_pred", xcol, ycol
    }

    check(required <= set(data.columns), "Coordinate columns missing")
    check(data.model_id.is_unique, "Duplicate saved cell IDs")
    check(pt.model_id.is_unique, "Duplicate current cell IDs")

    ids = pt.model_id.astype(str)

    check(
        len(data) == len(pt) and set(data.model_id) == set(ids),
        "Cell-ID sets do not match"
    )

    data = data.set_index("model_id").loc[ids].reset_index()

    check(
        np.array_equal(data.state.to_numpy(), pt.state.to_numpy()),
        "Cell states do not match"
    )

    check(
        np.array_equal(
            M.boolean(data.is_rare_pred),
            pt.is_rare_pred.to_numpy(bool)
        ),
        "Rare-cell calls do not match"
    )

    coordinates = data[[xcol, ycol]].to_numpy(float)

    check(np.isfinite(coordinates).all(), "Invalid coordinates")

    return coordinates, path


# ==========================================================
# Enlarged panel f
# ==========================================================

def draw_f(b, D, V):

    sec = next(
        (s for s in D["spatial"] if s["section"] == "Day14R"),
        None
    )
    check(sec is not None, "Missing Day14R spatial data")

    xy = sec["xy"]
    labels = np.asarray(sec["labels"])
    roi = V.ROI

    limits = M.bounds(xy, .018)
    colors = np.array([V.PAL[k] for k in labels])

    # Larger whole-tissue panel.
    whole = b.ax(0.35, 13.2, 29.1, 38.8)
    M.spatial(whole, limits)

    order = np.random.default_rng(123).permutation(len(xy))

    M.scatter(
        whole,
        xy[order],
        c=colors[order],
        s=.065
    )

    whole.add_patch(
        Rectangle(
            (roi[0], roi[2]),
            roi[1] - roi[0],
            roi[3] - roi[2],
            fill=False,
            ec=V.INK,
            lw=.48
        )
    )

    M.scalebar(whole, limits, 200)

    mask = (
        (xy[:, 0] >= roi[0]) &
        (xy[:, 0] <= roi[1]) &
        (xy[:, 1] >= roi[2]) &
        (xy[:, 1] <= roi[3])
    )

    ids = np.flatnonzero(mask)
    check(len(ids) > 0, "Spatial ROI is empty")

    scores = np.asarray(sec["score"], float)
    gate = np.asarray(sec["gate"], bool)

    lo, hi = np.quantile(scores[gate], [.02, .98])
    check(np.isfinite(lo) and np.isfinite(hi) and hi > lo,
          "Invalid signature color range")

    reference_ax = None

    panel_names = [
        "Reference",
        "FR-PT",
        "C8 signature",
        "Calibrated"
    ]

    # Four enlarged spatial views.
    for j, name in enumerate(panel_names):

        x = 32.0 + j * 17.4

        ax = b.ax(x, 10.25, 16.0, 40.9)
        M.spatial(ax, roi, True)

        b.text(
            x + 8,
            8.0,
            name,
            ha="center",
            fontsize=4.95
        )

        if j == 0:

            ii = np.random.default_rng(123).permutation(ids)

            M.scatter(
                ax, xy[ii],
                c=colors[ii],
                s=.5
            )

            reference_ax = ax

        else:

            M.scatter(
                ax, xy[ids],
                c=V.GRAY,
                s=.35
            )

            if j == 1:

                ii = np.flatnonzero(
                    mask & (labels == "FR_PT")
                )

                M.scatter(
                    ax, xy[ii],
                    c=V.PAL["FR_PT"],
                    s=.7
                )

            elif j == 2:

                ii = np.flatnonzero(mask & gate)
                ii = ii[np.argsort(scores[ii])]

                M.scatter(
                    ax, xy[ii],
                    c=scores[ii],
                    cmap=V.CMAP,
                    vmin=lo,
                    vmax=hi,
                    s=.65
                )

            else:

                ii = np.flatnonzero(
                    mask & np.asarray(sec["pred"], bool)
                )

                M.scatter(
                    ax, xy[ii],
                    c=V.BLUE,
                    s=.7
                )

        M.scalebar(ax, roi, 100)

    # Original ROI connections.
    for yy, target_y in [
        (roi[2], 1),
        (roi[3], 0)
    ]:

        connection = ConnectionPatch(
            xyA=(roi[1], yy),
            coordsA=whole.transData,
            xyB=(0, target_y),
            coordsB=reference_ax.transAxes,
            color="#78898F",
            lw=.4,
            clip_on=False,
            zorder=.5
        )

        b.fig.add_artist(connection)

    # Compact vertical signature colorbar.
    cb = M.colorbar(
        b,
        104.0, 22.0,
        1.55, 24.0,
        V.CMAP,
        Normalize(lo, hi),
        []
    )

    cb.ax.text(
        .5, 1.08, "high",
        transform=cb.ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=4.4
    )

    cb.ax.text(
        .5, -.055, "low",
        transform=cb.ax.transAxes,
        ha="center",
        va="top",
        fontsize=4.4
    )


# ==========================================================
# Compact panel g
# ==========================================================

def draw_g(b, D, V):

    ax = b.ax(9.2, 9.0, 51.0, 42.0)

    data = D["niche"]

    colors = {
        "Fib": V.BLUE,
        "Immune": V.TEAL
    }

    for section, linestyle in [
        ("Day14R", "-"),
        ("Day14L", "--")
    ]:

        for category in ["Fib", "Immune"]:

            z = data.loc[
                data.section.eq(section) &
                data.category.eq(category)
            ].sort_values("distance_um")

            check(len(z) > 0, "Missing neighbourhood curve")

            ax.plot(
                z.distance_um,
                z.enrichment,
                color=colors[category],
                linestyle=linestyle,
                linewidth=1.0,
                marker="o",
                markersize=1.6,
                markeredgewidth=0
            )

    vals = np.asarray(data.enrichment, float)
    vals = vals[np.isfinite(vals)]

    check(len(vals) > 0, "No valid enrichment values")

    ymax = max(
        1.5,
        float(np.ceil(vals.max() * 1.12 * 2) / 2)
    )

    step = .5 if ymax <= 3 else max(1., np.ceil(ymax / 5))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, ymax)

    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(np.arange(0, ymax + .001, step))

    ax.axhline(
        1,
        color="#97A9B1",
        linestyle=(0, (3, 3)),
        linewidth=.6
    )

    ax.set_ylabel(
        "C8-like / other mapped PT",
        fontsize=5.4,
        labelpad=2
    )

    ax.set_xlabel(
        "Distance (µm)",
        fontsize=5.6,
        labelpad=1.6
    )

    M.clean(ax)

    handles = [
        Line2D([], [], color=colors[k], linewidth=1)
        for k in ["Fib", "Immune"]
    ]

    ax.legend(
        handles,
        ["Fibroblast", "Immune"],
        loc="upper right",
        ncol=2,
        frameon=False,
        fontsize=4.9,
        handlelength=1.2,
        columnspacing=.7
    )

    b.text(
        10, 57,
        "Day14R: solid   Day14L: dashed",
        fontsize=4.7,
        color="#637D87"
    )


# ==========================================================
# Main
# ==========================================================

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    previous, view, name = get_previous(args.root)

    previous_script = previous / "beautify_figure5_v4.py"

    check(
        previous_script.is_file(),
        "Missing original v4 plotting source"
    )

    B = load_module(
        previous_script,
        "_figure5_beautified_v4"
    )

    global M
    M, base = B.load_base(args.root)

    # Preserve canvas and rows a–e.
    # Only modify physical boxes of f and g.
    M.BOXES["f"] = (3.0, 186.0, 108.0, 58.0)
    M.BOXES["g"] = (115.0, 186.0, 62.0, 58.0)

    check(
        M.BOXES["f"][0] + M.BOXES["f"][2] < M.BOXES["g"][0],
        "f/g panels overlap"
    )

    check(
        all(y + h <= M.H for x, y, w, h in M.BOXES.values()),
        "Panel extends beyond canvas"
    )

    M.panel_f = draw_f
    M.panel_g = draw_g

    V, D, pt, stages, reader = M.read_inputs(
        args.root, args.out
    )

    B.style()

    V.SCOL.update(B.PALETTE)

    xy, coords_path = read_coordinates(
        M, previous, view, pt
    )

    pt = pt.copy()
    pt[["Plot1", "Plot2"]] = xy

    M.panel_b = B.panel_factory(
        M, view, args.out
    )

    print("[RENDER] Rebuilding from frozen data", flush=True)

    M.render(
        V, D, pt, stages,
        args.out, 400
    )

    output_name = "Figure5_F_ENLARGED_" + view.replace("-", "")

    for ext in ["pdf", "svg", "png"]:

        old = args.out / "figures" / ("Figure5_VECTOR." + ext)
        new = args.out / "figures" / (output_name + "." + ext)

        check(old.is_file(), "Missing output: " + str(old))
        old.rename(new)

    audit = args.out / "audit/VECTOR_CHECK.json"
    report = json.loads(audit.read_text())

    check(report.get("all_vector") is True,
          "Vector check failed")

    report["modified_panels"] = ["f", "g"]
    report["unchanged_panels"] = ["a", "b", "c", "d", "e"]
    report["source_projection"] = view
    report["source_coordinates_sha256"] = sha256(coords_path)
    report["layout_boxes_mm"] = M.BOXES
    report["model_rerun"] = False

    audit.write_text(json.dumps(report, indent=2))

    reader.finish(args.out)

    print("[PASS] Verified vector reconstruction", flush=True)
    print("[PDF]", args.out / "figures" / (output_name + ".pdf"))
    print("[SVG]", args.out / "figures" / (output_name + ".svg"))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(2)

#!/usr/bin/env python3
"""SF02 v2: frozen rare-cell calls -> complete annotated-type recovery.
No model training, main-figure editing, or benchmark overwriting.
"""

import sys
import json
import hashlib
import shutil
import os
import tempfile
import traceback
import fcntl
import platform
import textwrap

from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import fitz


TZ = timezone(timedelta(hours=8))
VERSION = "SF02_v2_alltypes"

MASTER_SHA = (
    "56485ffbfbdf8d71750fbda14417f0cee"
    "1a9c47bf3705a71827fdaacc056369b"
)

SCA_SHA = (
    "cc1747202b178bcad6863431273fcc4c8"
    "179c7063f6c036a7e5e3443dd28e306"
)

METHODS = [
    "scRareCell", "aKNNO", "GiniClust3",
    "CellSIUS", "EDGE", "RaceID3", "SCA",
    "scCAD", "GapClust", "FiRE", "CIARA"
]

DS = [
    "GSE63473_Retina", "PBMC3k", "Pollen",
    "GSE194122_Bench3", "GSE103322", "GSE93374",
    "GSE194122_BMMC", "GSE119531", "GSE103354",
    "Tonsil", "GSE223155", "GSE159115_normal",
    "GSE139658", "GSE115469", "GSE45719",
    "GSE164378", "Crohn", "GSE84133",
    "GSE150580", "GSE67835"
]

SHORT = [
    "Retina", "PBMC3k", "Pollen", "Bench3",
    "HNSCC", "Hypothal", "BMMC", "UUO",
    "Airway", "Tonsil", "Colliculus", "Kidney",
    "iLNs", "Liver", "Embryo", "CITE-seq",
    "Crohn", "Pancreas", "Mammary", "Cortex"
]

NAMES = dict(zip(DS, SHORT))

EXPECTED = dict(zip(
    METHODS,
    [20, 20, 19, 15, 19, 11, 15, 19, 19, 20, 12]
))

UNKNOWN = {
    "miss", "missing", "unknown", "unassigned",
    "unannotated", "nan", "none", "na", ""
}

COLORS = dict(zip(
    METHODS,
    [
        "#B54450", "#287DA8", "#6B8E23",
        "#9C6BB2", "#BD8333", "#657A8E",
        "#387C6D", "#AC6E8B", "#759EAA",
        "#8B6D4C", "#777777"
    ]
))


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )


def atomic(path, text):
    fd, temporary = tempfile.mkstemp(
        prefix=".sf02_",
        dir=path.parent
    )

    try:
        with os.fdopen(
            fd, "w", encoding="utf-8"
        ) as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def bits(series):
    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "0": 0, "1": 1,
            "0.0": 0, "1.0": 1,
            "false": 0, "true": 1
        })
    )

    need(
        values.notna().all(),
        "Invalid binary flags; no automatic coercion"
    )

    return values.to_numpy(np.int8)


def align(truth, pred):
    """Require exact, complete and unambiguous ID alignment."""

    need(
        len(truth) == len(pred),
        "Prediction/truth cell counts differ"
    )

    mappings = []

    for truth_column in ["cell_id", "cell_id_alt"]:

        if truth_column not in truth:
            continue

        reference = pd.Index(
            truth[truth_column].str.strip()
        )

        if (
            reference.has_duplicates
            or (reference == "").any()
        ):
            continue

        for prediction_column in [
            "cell_id", "cell_id_obs"
        ]:

            if prediction_column not in pred:
                continue

            ids = pd.Index(
                pred[prediction_column].str.strip()
            )

            if (
                ids.has_duplicates
                or (ids == "").any()
            ):
                continue

            positions = reference.get_indexer(ids)

            if (
                (positions >= 0).all()
                and len(np.unique(positions)) == len(truth)
            ):
                mappings.append((
                    prediction_column + " -> " + truth_column,
                    positions
                ))

    need(
        bool(mappings),
        "No exact one-to-one identifier mapping"
    )

    need(
        all(
            np.array_equal(mappings[0][1], item[1])
            for item in mappings
        ),
        "Conflicting identifier mappings"
    )

    calls = np.empty(len(truth), np.int8)
    calls[mappings[0][1]] = bits(pred.is_rare_pred)

    return calls, mappings[0][0]


def stats(y, z, mask):
    y, z = y[mask], z[mask]

    tp = int(((y == 1) & (z == 1)).sum())
    fp = int(((y == 0) & (z == 1)).sum())
    fn = int(((y == 1) & (z == 0)).sum())
    tn = int(((y == 0) & (z == 0)).sum())

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "F1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        ),
        "Precision": (
            tp / (tp + fp) if tp + fp else 0.0
        ),
        "Recall": (
            tp / (tp + fn) if tp + fn else 0.0
        ),
        "FPR": (
            fp / (fp + tn) if fp + tn else np.nan
        )
    }


def label(method):
    return "CREST" if method == "scRareCell" else method


def save(fig, path):
    """Save vector figures and check for clipped text."""

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox

    for item in fig.findobj(matplotlib.text.Text):

        if (
            not item.get_visible()
            or not item.get_text().strip()
        ):
            continue

        bounds = item.get_window_extent(renderer)

        need(
            bounds.x0 >= -2
            and bounds.y0 >= -2
            and bounds.x1 <= box.width + 2
            and bounds.y1 <= box.height + 2,
            "Text outside canvas: " + item.get_text()
        )

    for extension in ["pdf", "svg", "png"]:
        fig.savefig(
            path.with_suffix("." + extension),
            dpi=300,
            facecolor="white"
        )

    plt.close(fig)


def axis_style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(width=0.6, length=2.5)
    ax.grid(
        axis="y",
        color="#E3E7EB",
        linewidth=0.45
    )
    ax.set_axisbelow(True)


def compose(pdfs, target, rectangles, size):
    """Combine independent vector panels."""

    with fitz.open() as destination:
        page = destination.new_page(
            width=size[0],
            height=size[1]
        )

        for source, rectangle in zip(pdfs, rectangles):
            with fitz.open(source) as document:
                page.show_pdf_page(
                    fitz.Rect(rectangle),
                    document,
                    0
                )

        destination.save(
            target,
            garbage=4,
            deflate=True
        )

        page.get_pixmap(
            matrix=fitz.Matrix(2, 2),
            alpha=False
        ).save(str(target.with_suffix(".png")))


def plot_overview(types, summary, common, out):
    sd = out / "source_data"
    fd = out / "figures"

    # ------------------------------------------------------
    # a. Dataset-balanced recovery curves on shared datasets.
    # ------------------------------------------------------

    thresholds = np.linspace(0.1, 1.0, 19)
    records = []

    for method in METHODS:
        for dataset in common:

            values = types[
                (types.dataset == dataset)
                & (types.method == method)
            ].recall.to_numpy(float)

            need(
                len(values) > 0
                and np.isfinite(values).all(),
                "Incomplete common-set type values"
            )

            for threshold in thresholds:
                records.append({
                    "dataset": dataset,
                    "method": method,
                    "threshold": threshold,
                    "recovered_fraction": float(
                        np.mean(values >= threshold - 1e-12)
                    ),
                    "n_types": len(values)
                })

    curve = pd.DataFrame(records)
    curve.to_csv(
        sd / "overview_a_by_dataset.csv",
        index=False
    )

    aggregate = (
        curve.groupby(
            ["method", "threshold"],
            sort=False
        )
        .recovered_fraction.mean()
        .reset_index()
    )

    aggregate.to_csv(
        sd / "overview_a_curves.csv",
        index=False
    )

    fig = plt.figure(figsize=(7.0, 3.0))
    ax = fig.add_axes([0.095, 0.34, 0.88, 0.49])

    for i, method in enumerate(METHODS):
        data = aggregate[
            aggregate.method == method
        ]

        ax.plot(
            data.threshold,
            data.recovered_fraction,
            color=COLORS[method],
            lw=1.7 if i == 0 else 0.95,
            ls="-" if i < 6 else "--",
            label=label(method),
            zorder=20 if i == 0 else 2
        )

    ax.set(
        xlim=(0.1, 1),
        ylim=(-0.025, 1.025),
        xlabel="Minimum per-type recall",
        ylabel="Mean fraction of rare types"
    )

    ax.set_xticks([0.1, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.5, 1])
    axis_style(ax)

    fig.text(
        0.025, 0.94, "a",
        fontweight="bold", fontsize=10
    )
    fig.text(
        0.095, 0.94,
        "Recovery across recall thresholds",
        fontsize=9
    )
    fig.text(
        0.975, 0.94,
        f"Shared datasets: n = {len(common)}",
        fontsize=7, ha="right"
    )

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles, labels,
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.015),
        frameon=False,
        fontsize=6.8,
        columnspacing=1.3,
        handlelength=2
    )

    panel_a = fd / "SF02_a_recovery_curves.pdf"
    save(fig, panel_a)

    # ------------------------------------------------------
    # b. Annotated rare-type recall by abundance.
    # ------------------------------------------------------

    bins = [0, 0.005, 0.01, 0.02, 0.05]
    bin_names = ["<0.5%", "0.5-1%", "1-2%", "2-5%"]
    bin_records = []

    for method in ["scRareCell", "aKNNO"]:

        data = types[types.method == method]

        need(
            data.recall.notna().all(),
            "Core method missing a type"
        )

        for k, (lower, upper) in enumerate(
            zip(bins[:-1], bins[1:])
        ):

            subset = data[
                (data.prevalence >= lower)
                & (data.prevalence < upper)
            ]

            values = subset.recall.to_numpy(float)

            bin_records.append({
                "method": method,
                "bin": k,
                "bin_label": bin_names[k],
                "n_types": len(values),
                "n_datasets": subset.dataset.nunique(),
                "median": (
                    np.median(values)
                    if len(values) else np.nan
                ),
                "q1": (
                    np.quantile(values, 0.25)
                    if len(values) else np.nan
                ),
                "q3": (
                    np.quantile(values, 0.75)
                    if len(values) else np.nan
                )
            })

    bin_data = pd.DataFrame(bin_records)

    bin_data.to_csv(
        sd / "overview_b_abundance.csv",
        index=False
    )

    fig = plt.figure(figsize=(3.5, 3.5))
    ax = fig.add_axes([0.17, 0.23, 0.78, 0.60])

    for i, method in enumerate(["scRareCell", "aKNNO"]):
        data = bin_data[bin_data.method == method]
        x = np.arange(4) + (i - 0.5) * 0.10

        ax.plot(
            x, data["median"],
            marker="o",
            ms=3.7,
            lw=1.2,
            color=COLORS[method],
            label=label(method)
        )

        ax.vlines(
            x, data.q1, data.q3,
            color=COLORS[method],
            lw=1.3
        )

    counts = bin_data[
        bin_data.method == "scRareCell"
    ].n_types.to_list()

    ax.set_xticks(range(4))
    ax.set_xticklabels(
        [
            f"{name}\n(n={count})"
            for name, count in zip(bin_names, counts)
        ],
        fontsize=6.6
    )

    ax.set(
        xlim=(-0.3, 3.3),
        ylim=(-0.03, 1.03),
        ylabel="Per-type recall",
        xlabel="Reference-type abundance"
    )

    ax.legend(
        frameon=False,
        fontsize=7,
        loc="lower left"
    )
    axis_style(ax)

    fig.text(
        0.05, 0.94, "b",
        fontweight="bold", fontsize=10
    )
    fig.text(
        0.17, 0.94,
        "Recovery by abundance",
        fontsize=9
    )

    panel_b = fd / "SF02_b_abundance.pdf"
    save(fig, panel_b)

    # ------------------------------------------------------
    # c. Paired common-cell FPR differences.
    # ------------------------------------------------------

    base = summary[
        summary.method == "scRareCell"
    ][["dataset", "known_FPR"]].rename(
        columns={"known_FPR": "CREST_FPR"}
    )

    paired = summary[
        (summary.method != "scRareCell")
        & (summary.state == "VERIFIED")
    ].merge(
        base,
        on="dataset",
        validate="many_to_one"
    )

    paired = paired.dropna(
        subset=["known_FPR", "CREST_FPR"]
    ).copy()

    paired["difference"] = (
        paired.known_FPR - paired.CREST_FPR
    )

    paired.to_csv(
        sd / "overview_c_paired_FPR.csv",
        index=False
    )

    fig = plt.figure(figsize=(3.5, 3.5))
    ax = fig.add_axes([0.37, 0.22, 0.58, 0.61])

    limit = max(
        0.10,
        float(paired.difference.abs().max()) + 0.025
    )

    counts = []

    for i, method in enumerate(METHODS[1:]):

        data = paired[
            paired.method == method
        ].sort_values("dataset")

        values = data.difference.to_numpy(float)
        counts.append(len(values))

        jitter = np.random.default_rng(
            100 + i
        ).uniform(-0.14, 0.14, len(values))

        ax.scatter(
            values,
            i + jitter,
            s=9,
            color=COLORS[method],
            alpha=0.65,
            linewidths=0
        )

        if len(values):
            ax.plot(
                np.median(values),
                i,
                marker="|",
                ms=10,
                mew=1.4,
                color="#222222"
            )

    ax.axvline(
        0,
        color="#666666",
        ls="--",
        lw=0.6
    )

    ax.set_xlim(-limit, limit)
    ax.set_ylim(9.65, -0.65)

    ax.set_yticks(range(10))
    ax.set_yticklabels(
        [
            f"{label(method)} (n={count})"
            for method, count
            in zip(METHODS[1:], counts)
        ],
        fontsize=6.5
    )

    ax.set_xlabel(
        "FPR difference\n(comparator - CREST)",
        fontsize=7
    )

    ax.set_xticks([-limit, 0, limit])
    ax.set_xticklabels(
        [f"{-limit:.2f}", "0", f"{limit:.2f}"],
        fontsize=6.5
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2, width=0.5)

    fig.text(
        0.05, 0.94, "c",
        fontweight="bold", fontsize=10
    )
    fig.text(
        0.37, 0.94,
        "Common-cell misclassification",
        fontsize=8.5
    )

    panel_c = fd / "SF02_c_false_positives.pdf"
    save(fig, panel_c)

    compose(
        [panel_a, panel_b, panel_c],
        fd / "SF02_OVERVIEW_CANDIDATE.pdf",
        [
            (0, 0, 504, 216),
            (0, 222, 252, 474),
            (252, 222, 504, 474)
        ],
        (504, 474)
    )

    return bin_data


def plot_atlas(catalog, types, out):
    """Show every annotated rare population; no selected subset."""

    fd = out / "figures"
    pages = []
    rows = []
    units = 0.0
    panels = []

    matrix = (
        types.pivot(
            index="type_id",
            columns="method",
            values="recall"
        )
        .reindex(
            index=catalog.type_id,
            columns=METHODS
        )
    )

    matrix.to_csv(
        out / "source_data/atlas_recall_matrix.csv"
    )

    # Keep a dataset together where possible.
    # Long labels receive additional row height.
    for dataset in DS:

        entries = catalog[catalog.dataset == dataset]
        group = []

        for row in entries.itertuples(index=False):

            lines = textwrap.wrap(
                f"{row.type_id}  {row.true_label}",
                width=36,
                break_long_words=True,
                break_on_hyphens=False
            ) or [row.type_id]

            height = max(1.0, 0.82 * len(lines))
            group.append((row, lines, height))

        total = 1.8 + sum(item[2] for item in group)

        if rows and units + total > 74:
            panels.append(rows)
            rows = []
            units = 0.0

        rows.append((
            "header", dataset,
            units + 0.8, 1.8
        ))
        units += 1.8

        for row, lines, height in group:

            if units + height > 74:
                panels.append(rows)
                rows = [(
                    "header",
                    dataset + " (continued)",
                    0.8,
                    1.8
                )]
                units = 1.8

            rows.append((
                "type",
                (row, lines),
                units + height / 2,
                height
            ))
            units += height

    if rows:
        panels.append(rows)

    page_records = []

    for page_number, rows in enumerate(panels, 1):

        total = max(
            row[2] + row[3] / 2
            for row in rows
        ) + 0.4

        height_inches = (total * 8.5 + 84) / 72

        fig = plt.figure(
            figsize=(7.0, height_inches)
        )

        bottom = 26 / (height_inches * 72)
        top_gap = 58 / (height_inches * 72)

        ax = fig.add_axes([
            0.50,
            bottom,
            0.445,
            1 - bottom - top_gap
        ])

        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(total, 0)

        ax.set_xticks(range(11))
        ax.set_xticklabels(
            [label(method) for method in METHODS],
            rotation=55,
            ha="left",
            rotation_mode="anchor",
            fontsize=6.3
        )

        ax.xaxis.tick_top()
        ax.tick_params(
            axis="x",
            length=0,
            pad=3
        )
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        cmap = plt.get_cmap("Blues")
        left = ax.get_yaxis_transform()

        for kind, obj, y, height in rows:

            if kind == "header":

                title = NAMES.get(obj, obj)

                if obj in DS:
                    title = (
                        f"{NAMES[obj]} | {obj}"
                        if NAMES[obj] != obj else obj
                    )

                ax.axhspan(
                    y - height / 2,
                    y + height / 2,
                    color="#F0F3F5",
                    zorder=0
                )

                ax.text(
                    -1.06, y,
                    title,
                    transform=left,
                    ha="left",
                    va="center",
                    fontsize=6.8,
                    fontweight="bold",
                    clip_on=False
                )

                continue

            row, lines = obj

            for j, method in enumerate(METHODS):

                value = matrix.loc[
                    row.type_id,
                    method
                ]

                color = (
                    "#DDDFE3"
                    if pd.isna(value)
                    else cmap(float(value))
                )

                ax.add_patch(Rectangle(
                    (j - 0.5, y - height / 2),
                    1,
                    height,
                    facecolor=color,
                    edgecolor="white",
                    lw=0.18
                ))

            ax.text(
                -1.06, y,
                "\n".join(lines),
                transform=left,
                ha="left",
                va="center",
                fontsize=6.1,
                linespacing=1.05,
                clip_on=False
            )

            ax.text(
                -0.20, y,
                f"{row.n_true:,}",
                transform=left,
                ha="right",
                va="center",
                fontsize=6.0,
                clip_on=False
            )

            ax.text(
                -0.025, y,
                f"{100 * row.prevalence:.2f}",
                transform=left,
                ha="right",
                va="center",
                fontsize=6.0,
                clip_on=False
            )

            page_records.append({
                "page": page_number,
                "type_id": row.type_id,
                "dataset": row.dataset,
                "true_label": row.true_label
            })

        ax.text(
            -1.06, 1.035,
            "Annotated rare type",
            transform=ax.transAxes,
            fontsize=6.7,
            fontweight="bold"
        )

        ax.text(
            -0.20, 1.035,
            "Cells",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.7,
            fontweight="bold"
        )

        ax.text(
            -0.025, 1.035,
            "%",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.7,
            fontweight="bold"
        )

        fig.text(
            0.025,
            1 - 16 / (height_inches * 72),
            (
                "Complete rare-type recovery | "
                f"{page_number}/{len(panels)}"
            ),
            fontsize=9,
            fontweight="bold"
        )

        fig.text(
            0.025,
            9 / (height_inches * 72),
            (
                "Grey: prediction unavailable in the frozen "
                "comparison. Type IDs link to Source Data."
            ),
            fontsize=6.1
        )

        color_ax = fig.add_axes([
            0.96,
            bottom + 0.05,
            0.008,
            max(
                0.1,
                1 - bottom - top_gap - 0.10
            )
        ])

        scalar = matplotlib.cm.ScalarMappable(
            norm=matplotlib.colors.Normalize(0, 1),
            cmap=cmap
        )

        colorbar = fig.colorbar(
            scalar,
            cax=color_ax
        )

        colorbar.set_ticks([0, 0.5, 1])
        colorbar.ax.tick_params(
            labelsize=5.5,
            length=1.5,
            pad=1
        )
        colorbar.outline.set_linewidth(0.4)
        colorbar.ax.set_title(
            "Recall",
            fontsize=6,
            pad=6
        )

        name = fd / f"SF02_ATLAS_{page_number:02d}.pdf"
        save(fig, name)
        pages.append(name)

    with fitz.open() as merged:

        for path in pages:
            with fitz.open(path) as source:
                merged.insert_pdf(source)

        merged.save(
            fd / "SF02_ALL_TYPES_CANDIDATE.pdf",
            garbage=4,
            deflate=True
        )

    pd.DataFrame(page_records).to_csv(
        out / "source_data/atlas_page_index.csv",
        index=False
    )

    return len(pages)


def run(root):
    root = Path(root).resolve()

    sup = (
        root
        / "scRareCell/paper_figures/Supplementary"
    )

    v1 = (
        sup / "runs/SF02"
        / "20261102_023203_304092_SF02_alignment_and_figure_v1"
    )

    diagnostics = sup / "runs/SF02/diagnostics"

    v5 = (
        diagnostics
        / "Figure3_SCA_ScienceInputs_v5_20261102_184411_159099"
    )

    v2 = (
        diagnostics
        / "SCA_reevaluation_v2_20261102_181423_682992"
    )

    stamp = datetime.now(TZ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        sup / "runs/SF02"
        / f"{stamp}_{VERSION}"
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    for folder in [
        "figures",
        "source_data/cell_calls",
        "qa",
        "inputs"
    ]:
        (out / folder).mkdir(parents=True)

    shutil.copy2(
        Path(__file__).resolve(),
        out / "SCRIPT_USED.py"
    )

    tracked = {}

    def track(path):
        path = Path(path)

        need(
            path.is_file(),
            "Missing source: " + str(path)
        )

        digest = sha(path)

        if str(path) in tracked:
            need(
                tracked[str(path)]["sha256"] == digest,
                "Input changed: " + str(path)
            )

        tracked[str(path)] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
            "modified_beijing": datetime.fromtimestamp(
                path.stat().st_mtime,
                TZ
            ).isoformat(timespec="seconds")
        }

        return path

    def read(path, string=False):
        return pd.read_csv(
            track(path),
            dtype=str if string else None,
            keep_default_na=not string,
            low_memory=False
        )

    try:

        dump(
            out / "STATUS.json",
            {
                "state": "RUNNING",
                "time_beijing": now()
            }
        )

        # Main Figure3 is checked only for protection.
        # Its image is NOT used to generate the supplement.
        master = (
            root / "FINAL_FIGURES/Figure3_FINAL.pdf"
        )

        need(
            sha(track(master)) == MASTER_SHA,
            (
                "Figure3 historical lock changed; "
                "do not rebaseline automatically"
            )
        )

        for path in (
            root / "FINAL_FIGURES"
        ).glob("Figure*.pdf"):
            track(path)

        track(root / "scRareCell/run_rarecell.py")

        config = track(
            root / "scRareCell/project_audit/config"
            / "final20_datasets.txt"
        )

        import re

        members = []

        for line in config.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            line = line.split("#")[0].strip()

            if not line:
                continue

            hits = [
                dataset for dataset in DS
                if re.search(
                    r"(?<!\w)"
                    + re.escape(dataset)
                    + r"(?!\w)",
                    line
                )
            ]

            need(
                len(hits) == 1,
                "Ambiguous FINAL20 line: " + line
            )

            members += hits

        need(
            len(members) == 20
            and set(members) == set(DS),
            "FINAL20 changed"
        )

        candidate_path = track(
            v2 / "SCA_CANDIDATE_METRICS_ALL20.csv"
        )

        need(
            sha(candidate_path) == SCA_SHA,
            "SCA corrected-candidate hash changed"
        )

        sca = read(candidate_path).set_index("dataset")

        # Previous audits already recorded these inputs.
        old_locks = read(
            v1 / "qa/input_sha256.csv"
        )

        locks = dict(zip(
            old_locks.path,
            old_locks.sha256
        ))

        sca_locks = json.loads(
            track(
                v2 / "INPUT_SHA256.json"
            ).read_text()
        )

        for path, item in sca_locks.items():
            if "/results/real/SCA/" in path:
                locks[path] = item["sha256"]

        variant = "retina_15_newer_run_candidate"

        frozen_path = (
            v5 / "tables"
            / f"{variant}_detection_long.csv"
        )

        frozen = read(frozen_path)

        need(
            len(frozen) == 1320
            and not frozen.duplicated(
                ["dataset", "method", "metric"]
            ).any(),
            "v5 key mismatch"
        )

        frozen_f1 = (
            frozen[frozen.metric == "F1"]
            .pivot(
                index="dataset",
                columns="method",
                values="value"
            )
            .reindex(
                index=DS,
                columns=METHODS
            )
        )

        need(
            frozen_f1.notna().sum().to_dict() == EXPECTED,
            "Frozen method coverage differs"
        )

        need(
            np.allclose(
                frozen_f1.SCA,
                sca.reindex(DS).F1_corrected,
                equal_nan=True,
                atol=1e-8
            ),
            "SCA/v5 mismatch"
        )

        for path in [
            candidate_path,
            v5 / "MANIFEST.json",
            frozen_path,
            v1 / "qa/input_sha256.csv"
        ]:
            track(path)
            shutil.copy2(
                path,
                out / "inputs" / path.name
            )

        catalog = []
        all_groups = []
        records = []
        summaries = []
        exclusions = []

        # --------------------------------------------------
        # Read existing predictions. Never run an algorithm.
        # --------------------------------------------------

        for dataset in DS:

            truth_path = (
                root / "data/real_benchmark"
                / dataset
                / f"{dataset}_labels_full.csv"
            )

            need(
                str(truth_path) in locks
                and sha(track(truth_path))
                == locks[str(truth_path)],
                "Truth fingerprint differs: " + dataset
            )

            truth = read(truth_path, True)

            need(
                {
                    "cell_id", "cell_id_alt",
                    "true_label", "is_rare"
                }.issubset(truth),
                "Truth fields missing: " + dataset
            )

            need(
                truth.cell_id.is_unique
                and not truth.cell_id.eq("").any(),
                "Bad canonical IDs: " + dataset
            )

            labels = truth.true_label.str.strip()
            y = bits(truth.is_rare)

            known = ~labels.str.lower().isin(
                UNKNOWN
            ).to_numpy()

            grouped = pd.DataFrame({
                "true_label": labels,
                "is_rare": y,
                "known": known
            }).groupby(
                "true_label",
                sort=False
            )

            local = []

            for name, group in grouped:

                need(
                    group.is_rare.nunique() == 1,
                    "Mixed rare flags in "
                    + dataset + "/" + name
                )

                row = {
                    "dataset": dataset,
                    "true_label": name,
                    "n_true": len(group),
                    "n_total": len(truth),
                    "prevalence": len(group) / len(truth),
                    "is_rare": int(
                        group.is_rare.iloc[0]
                    ),
                    "annotated": bool(
                        group.known.iloc[0]
                    )
                }

                all_groups.append(row)

                if not row["annotated"]:
                    exclusions.append(row)
                    continue

                if row["is_rare"]:

                    need(
                        row["prevalence"] < 0.05,
                        "Annotated rare group >=5%: "
                        + dataset + "/" + name
                    )

                    local.append(row)

            local = sorted(
                local,
                key=lambda row: (
                    row["n_true"],
                    row["true_label"]
                )
            )

            need(
                bool(local),
                "No annotated rare types: " + dataset
            )

            for row in local:
                row = dict(
                    row,
                    type_id=f"T{len(catalog) + 1:04d}"
                )
                catalog.append(row)

            local = catalog[-len(local):]

            cells = truth[
                [
                    "cell_id", "cell_id_alt",
                    "true_label", "is_rare"
                ]
            ].copy()

            cells["annotated"] = known.astype(int)

            for method in METHODS:

                expected = frozen_f1.loc[
                    dataset, method
                ]

                calls = None

                entry = {
                    "dataset": dataset,
                    "method": method,
                    "state": "NOT_IN_FROZEN_SCOPE",
                    "reference_F1": expected,
                    "n_total": len(truth),
                    "n_annotated": int(known.sum()),
                    "n_unknown": int((~known).sum())
                }

                if pd.notna(expected):

                    prediction_path = (
                        root / "benchmark/results/real"
                        / method / dataset
                        / "result.csv"
                    )

                    need(
                        str(prediction_path) in locks
                        and sha(track(prediction_path))
                        == locks[str(prediction_path)],
                        "Prediction fingerprint differs: "
                        + method + "/" + dataset
                    )

                    pred = read(
                        prediction_path, True
                    )

                    need(
                        "is_rare_pred" in pred,
                        "Missing binary calls: "
                        + str(prediction_path)
                    )

                    calls, mapping = align(
                        truth, pred
                    )

                    full = stats(
                        y,
                        calls,
                        np.ones(len(y), bool)
                    )

                    annotated = stats(
                        y, calls, known
                    )

                    need(
                        abs(
                            full["F1"] - expected
                        ) <= 5e-6,
                        (
                            f"F1 changed: {dataset}/{method} "
                            f"{full['F1']} vs {expected}"
                        )
                    )

                    entry.update(
                        state="VERIFIED",
                        mapping=mapping,
                        full_F1=full["F1"],
                        n_unknown_called=int(
                            calls[~known].sum()
                        ),
                        **{
                            "known_" + key: value
                            for key, value
                            in annotated.items()
                        }
                    )

                    cells[method] = calls

                else:

                    cells[method] = pd.Series(
                        pd.NA,
                        index=cells.index,
                        dtype="Int8"
                    )

                summaries.append(entry)

                for row in local:

                    mask = (
                        labels.to_numpy()
                        == row["true_label"]
                    )

                    recovered = (
                        int(calls[mask].sum())
                        if calls is not None
                        else np.nan
                    )

                    records.append({
                        **row,
                        "method": method,
                        "state": entry["state"],
                        "n_called": recovered,
                        "recall": (
                            recovered / row["n_true"]
                        )
                    })

            cells.to_csv(
                out / "source_data/cell_calls"
                / f"{dataset}.csv.gz",
                index=False,
                compression="gzip"
            )

            print(
                "[DATA]", dataset,
                "annotated rare types=", len(local),
                "unknown cells=", int((~known).sum()),
                flush=True
            )

        catalog = pd.DataFrame(catalog)
        types = pd.DataFrame(records)
        summary = pd.DataFrame(summaries)

        need(
            int(
                (summary.state == "VERIFIED").sum()
            ) == 189,
            "Not all 189 frozen successful results verified"
        )

        common = [
            dataset for dataset in DS
            if frozen_f1.loc[dataset].notna().all()
        ]

        need(
            len(common) > 1,
            "Insufficient shared datasets for all-method overview"
        )

        for filename, table in [
            ("type_catalog", catalog),
            ("per_type_recall", types),
            ("method_dataset_summary", summary),
            ("all_reference_groups", pd.DataFrame(all_groups)),
            ("unassigned_groups", pd.DataFrame(exclusions))
        ]:

            table.to_csv(
                out / "source_data"
                / f"{filename}.csv",
                index=False
            )

        summary[
            [
                "dataset", "method",
                "state", "reference_F1"
            ]
        ].to_csv(
            out / "qa/coverage.csv",
            index=False
        )

        for path in [
            out / "source_data/type_catalog.csv",
            out / "source_data/per_type_recall.csv"
        ]:
            need(
                path.stat().st_size > 0,
                "Empty output"
            )

        # --------------------------------------------------
        # Figures: independent vector panels and full atlas.
        # --------------------------------------------------

        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none"
        })

        plot_overview(
            types, summary, common, out
        )

        page_count = plot_atlas(
            catalog, types, out
        )

        common_type_count = int(
            catalog.dataset.isin(common).sum()
        )

        caption = (
            "Supplementary figure candidate | "
            "Recovery of annotated rare cell populations "
            "and common-cell misclassification. "
            f"a, Recovery curves for 11 methods on the "
            f"{len(common)} shared datasets containing "
            f"{common_type_count} annotated rare populations. "
            "At each recall threshold, the proportion of "
            "populations meeting the threshold is calculated "
            "within each dataset and then averaged with "
            "equal dataset weights. "
            "b, Recall by reference population abundance for "
            "CREST and aKNNO across all 20 datasets "
            f"({len(catalog)} annotated rare populations). "
            "Points show medians and vertical lines the "
            "interquartile range across populations; n "
            "denotes populations per bin. Abundance uses "
            "the full dataset cell count. "
            "c, Dataset-paired differences in false-positive "
            "rate among annotated common cells for each "
            "comparator relative to CREST. Each point denotes "
            "one shared dataset; black ticks mark medians. "
            "Positive differences indicate higher false-positive "
            "rates for the comparator. All panels use the same "
            "archived binary calls; unassigned annotation "
            "categories are excluded from type-level recovery "
            "and known-common-cell denominators. Full "
            "population-level results are shown in the "
            "accompanying paginated atlas and Source Data."
        )

        atlas_caption = (
            "Complete rare-type atlas | "
            f"Recall for all {len(catalog)} annotated rare "
            "populations across 20 benchmark datasets. "
            "Rows are grouped by dataset and ordered by "
            "reference population size. Columns follow a "
            "fixed method order. Counts and abundances "
            "refer to the original reference groups and "
            "full dataset sizes. Grey cells denote unavailable "
            "predictions; zero recall is retained on the "
            "blue scale. Type IDs link each displayed row "
            "to the machine-readable results. No type is "
            "selected by method performance."
        )

        (
            out / "CAPTION_OVERVIEW.txt"
        ).write_text(
            caption + "\n",
            encoding="utf-8"
        )

        (
            out / "CAPTION_ATLAS.txt"
        ).write_text(
            atlas_caption + "\n",
            encoding="utf-8"
        )

        note = (
            "Population-level evaluation complements the "
            "dataset-level benchmarks by resolving how "
            "rare-cell recovery varies across annotated "
            "identities and abundances. For each reference "
            "rare population, recall is the fraction of "
            "its cells called rare by a method. The "
            "false-positive rate is the fraction of "
            "annotated common cells called rare. Recovery "
            "curves summarize the breadth of recovered "
            "populations, whereas abundance-stratified "
            "recall describes performance across population "
            "sizes. All-method curves use a shared set of "
            "datasets. Pairwise false-positive comparisons "
            "use the datasets available for each method "
            "pair. Population-level recall is not a "
            "cluster-to-type matching score. The analysis "
            "does not alter predictions or the archived "
            "dataset-level evaluation."
        )

        (
            out / "SUPPLEMENTARY_NOTE_DRAFT.txt"
        ).write_text(
            note + "\n",
            encoding="utf-8"
        )

        plan = {
            "SF01": "SOURCE_DATA_ONLY_NOT_SI_FIGURE",
            "SF02": "FULL_ALLTYPES_CANDIDATE",
            "NEXT": (
                "Curate dataset and MAIN6 composition tables; "
                "then component ablation protocol"
            ),
            "main_manuscript_basis": (
                "CREST_Revised_20261103_BJT.zip; not modified"
            ),
            "scope": (
                "SCA corrected 15-run candidate; "
                "20 datasets; annotated types only"
            ),
            "formal_SI_figure_number": "UNASSIGNED"
        }

        dump(out / "PLAN_STATE.json", plan)

        # Hashes were captured BEFORE reading input files.
        for path, info in tracked.items():
            need(
                sha(path) == info["sha256"],
                "Input changed during analysis: " + path
            )

        dump(
            out / "INPUT_SHA256.json",
            tracked
        )

        summary_text = (
            f"RUN: {out}\n"
            "STATE: CANDIDATE_NOT_PUBLISHED\n"
            "VERIFIED RUNS: 189/220; "
            "out of frozen scope: 31\n"
            f"ANNOTATED RARE TYPES: {len(catalog)}; "
            f"datasets: {catalog.dataset.nunique()}\n"
            f"UNKNOWN CELLS: "
            f"{sum(row['n_true'] for row in exclusions)}\n"
            f"ALL-METHOD COMMON DATASETS: "
            f"{len(common)} {common}\n"
            f"ATLAS PAGES: {page_count}\n"
            f"OVERVIEW: {out}/figures/"
            "SF02_OVERVIEW_CANDIDATE.png\n"
            f"ALL TYPES: {out}/figures/"
            "SF02_ALL_TYPES_CANDIDATE.pdf\n"
            "No model, original benchmark, main manuscript "
            "or main figure modified.\n\n"
            + catalog.groupby("dataset").size().to_string()
            + "\n"
        )

        (
            out / "READBACK.txt"
        ).write_text(
            summary_text,
            encoding="utf-8"
        )

        payload = {
            "version": VERSION,
            "run_id": out.name,
            "time_beijing": now(),
            "state": "CANDIDATE_NOT_PUBLISHED",
            "total_rare_types": len(catalog),
            "verified_runs": 189,
            "common_datasets": common,
            "atlas_pages": page_count,
            "sca_scope": (
                "15 corrected runs including Retina"
            ),
            "main_figures_modified": False,
            "input_sha256": {
                path: info["sha256"]
                for path, info in tracked.items()
            },
            "software": {
                "python": sys.version,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "pymupdf": fitz.VersionBind,
                "host": platform.node()
            }
        }

        # --------------------------------------------------
        # Update only the candidate registry.
        # Existing approved figures remain untouched.
        # --------------------------------------------------

        registry = sup / "registry"
        registry.mkdir(exist_ok=True)

        with (
            registry / ".lock"
        ).open("a+") as lock:

            fcntl.flock(
                lock,
                fcntl.LOCK_EX
            )

            pointer = {
                "task": "SF02",
                "run_id": out.name,
                "path": str(out),
                "time_beijing": now(),
                "state": "CANDIDATE_NOT_PUBLISHED"
            }

            latest = (
                registry / "SF02_LATEST_CANDIDATE.json"
            )

            if latest.is_file():
                shutil.copy2(
                    latest,
                    out / "qa/PREVIOUS_CANDIDATE.json"
                )

            progress = registry / "PROGRESS.csv"
            progress_text = None

            if progress.is_file():

                table = pd.read_csv(
                    progress,
                    dtype=str,
                    keep_default_na=False
                )

                if (
                    "task" in table
                    and (table.task == "SF02").sum() == 1
                ):

                    shutil.copy2(
                        progress,
                        out / "qa/PROGRESS_before.csv"
                    )

                    index = table.index[
                        table.task == "SF02"
                    ][0]

                    table.loc[
                        index, "latest_candidate"
                    ] = str(out)

                    table.loc[
                        index, "updated_at_beijing"
                    ] = now()

                    if not table.loc[index].get(
                        "approved_version", ""
                    ):
                        table.loc[
                            index, "figure_status"
                        ] = "FULL_ALLTYPES_CANDIDATE"

                    progress_text = table.to_csv(
                        index=False
                    )

            payload["output_sha256"] = {
                str(path.relative_to(out)): sha(path)
                for path in out.rglob("*")
                if path.is_file()
                and path.name not in [
                    "STATUS.json", "MANIFEST.json"
                ]
            }

            dump(
                out / "MANIFEST.json",
                payload
            )

            dump(
                out / "STATUS.json",
                {
                    "state": "CANDIDATE_NOT_PUBLISHED",
                    "time_beijing": now()
                }
            )

            if progress_text is not None:
                atomic(
                    progress,
                    progress_text
                )

            atomic(
                latest,
                json.dumps(
                    pointer,
                    ensure_ascii=False,
                    indent=2
                ) + "\n"
            )

            with (
                registry / "EVENTS.jsonl"
            ).open(
                "a",
                encoding="utf-8"
            ) as stream:

                stream.write(
                    json.dumps(
                        pointer,
                        ensure_ascii=False
                    ) + "\n"
                )

                stream.flush()
                os.fsync(stream.fileno())

        print(
            "\n" + summary_text,
            flush=True
        )

    except Exception as exc:

        dump(
            out / "STATUS.json",
            {
                "state": "BLOCKED",
                "reason": str(exc),
                "time_beijing": now()
            }
        )

        (
            out / "qa/ERROR.txt"
        ).write_text(
            traceback.format_exc(),
            encoding="utf-8"
        )

        print(
            "[BLOCKED]",
            exc,
            "\nDIAGNOSTICS:",
            out,
            flush=True
        )

        raise


if __name__ == "__main__":
    need(
        len(sys.argv) == 2,
        "Usage: python sf02_alltypes_v2.py /path/to/RARECELL"
    )
    run(sys.argv[1])

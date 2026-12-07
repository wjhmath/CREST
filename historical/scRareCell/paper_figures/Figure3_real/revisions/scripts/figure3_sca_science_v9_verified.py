#!/usr/bin/env python3
"""CREST Figure 3 v9: scientific and visual revision.

Original model, benchmark files, BPMS and Figure 3 are read-only.
Restore only verified missing detection metrics.
Retain all eight scientific scorecard metrics.
"""

import sys
import json
import hashlib
import shutil
import traceback
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import fitz

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    cohen_kappa_score,
)
from matplotlib import cm


ROOT = Path(sys.argv[1]).resolve()
TZ = timezone(timedelta(hours=8))

MASTER_SHA = (
    "56485ffbfbdf8d71750fbda14417f0cee"
    "1a9c47bf3705a71827fdaacc056369b"
)

V5_NAME = (
    "Figure3_SCA_ScienceInputs_v5_"
    "20261102_184411_159099"
)

METHODS = [
    "scRareCell",
    "aKNNO",
    "GiniClust3",
    "CellSIUS",
    "EDGE",
    "RaceID3",
    "SCA",
    "scCAD",
    "GapClust",
    "FiRE",
    "CIARA",
]

DATASETS = [
    "GSE63473_Retina",
    "PBMC3k",
    "Pollen",
    "GSE194122_Bench3",
    "GSE103322",
    "GSE93374",
    "GSE194122_BMMC",
    "GSE119531",
    "GSE103354",
    "Tonsil",
    "GSE223155",
    "GSE159115_normal",
    "GSE139658",
    "GSE115469",
    "GSE45719",
    "GSE164378",
    "Crohn",
    "GSE84133",
    "GSE150580",
    "GSE67835",
]

SHORT = [
    "Retina",
    "PBMC3k",
    "Pollen",
    "Bench3",
    "HNSCC",
    "Hypothal",
    "BMMC",
    "UUO",
    "Airway",
    "Tonsil",
    "Colliculus",
    "Kidney",
    "iLNs",
    "Liver",
    "Embryo",
    "CITE-seq",
    "Crohn",
    "Pancreas",
    "Mammary",
    "Cortex",
]

COLS = [
    "F1",
    "MCC",
    "Kappa",
    "G_mean",
    "Precision",
    "Recall",
    "NMI",
    "BPMS",
]

LABELS = [
    "F1",
    "MCC",
    "K",
    "G-mean",
    "Prec.",
    "Rec.",
    "NMI",
    "BPMS",
]

VARIANTS = [
    "historical_14_no_retina",
    "retina_15_newer_run_candidate",
]


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def need(condition, message):
    if not condition:
        raise RuntimeError("[STOP] " + str(message))


def rgb(color):
    color = color.lstrip("#")

    return tuple(
        int(color[i:i + 2], 16) / 255
        for i in (0, 2, 4)
    )


def load_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )


def binary(series):
    mapping = {
        "0": 0,
        "1": 1,
        "true": 1,
        "false": 0,
    }

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    need(
        values.notna().all(),
        "Nonbinary cell flags"
    )

    return values.to_numpy(np.int8)


def recompute_one(root, dataset, method, input_hashes, reference):

    data_dir = (
        root / "data/real_benchmark" / dataset
    )

    truth_path = (
        data_dir / f"{dataset}_labels_full.csv"
    )

    result_path = (
        root
        / "benchmark/results/real"
        / method
        / dataset
        / "result.csv"
    )

    for path in [truth_path, result_path]:
        need(
            path.is_file(),
            "Missing file: " + str(path)
        )

        input_hashes[str(path)] = sha(path)

    truth = load_csv(truth_path)
    pred = load_csv(result_path)

    need(
        {
            "cell_id",
            "cell_id_alt",
            "is_rare",
        }.issubset(truth.columns),
        "Invalid full truth: " + dataset
    )

    need(
        {
            "cell_id",
            "is_rare_pred",
        }.issubset(pred.columns),
        "Invalid prediction: "
        + method + "/" + dataset
    )

    need(
        len(pred) == len(truth),
        "Cell count mismatch: "
        + method + "/" + dataset
    )

    need(
        pred.cell_id.is_unique
        and not pred.cell_id.eq("").any(),
        "Duplicate or empty prediction IDs: "
        + method + "/" + dataset
    )

    valid_mappings = []

    for reference_col in [
        "cell_id",
        "cell_id_alt",
    ]:

        reference_ids = pd.Index(
            truth[reference_col]
            .astype(str)
            .str.strip()
        )

        if (
            reference_ids.has_duplicates
            or (reference_ids == "").any()
        ):
            continue

        prediction_ids = pd.Index(
            pred.cell_id
            .astype(str)
            .str.strip()
        )

        positions = reference_ids.get_indexer(
            prediction_ids
        )

        if (
            (positions >= 0).all()
            and len(np.unique(positions)) == len(truth)
        ):
            valid_mappings.append(
                (reference_col, positions)
            )

    need(
        len(valid_mappings) > 0,
        "No exact one-to-one cell-ID mapping: "
        + method + "/" + dataset
    )

    for _, other_positions in valid_mappings[1:]:
        need(
            np.array_equal(
                valid_mappings[0][1],
                other_positions
            ),
            "Ambiguous cell-ID mapping: "
            + method + "/" + dataset
        )

    reference_col, positions = valid_mappings[0]

    y_true = binary(truth.is_rare)

    y_pred = np.empty(
        len(truth),
        dtype=np.int8
    )

    y_pred[positions] = binary(
        pred.is_rare_pred
    )

    tp = int(
        ((y_true == 1) & (y_pred == 1)).sum()
    )

    tn = int(
        ((y_true == 0) & (y_pred == 0)).sum()
    )

    fp = int(
        ((y_true == 0) & (y_pred == 1)).sum()
    )

    fn = int(
        ((y_true == 1) & (y_pred == 0)).sum()
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else 0.0
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    values = {
        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "MCC": float(
            matthews_corrcoef(
                y_true,
                y_pred
            )
        ),

        "Kappa": float(
            cohen_kappa_score(
                y_true,
                y_pred
            )
        ),

        "G_mean": float(
            np.sqrt(
                sensitivity * specificity
            )
        ),
    }

    # Verify existing metrics before filling any missing value.
    for metric in [
        "F1",
        "Precision",
        "Recall",
        "MCC",
    ]:

        archived_value = reference.get(
            metric,
            float("nan")
        )

        need(
            np.isfinite(archived_value),
            "Archived metric missing: "
            + method + "/" + dataset
            + "/" + metric
        )

        difference = abs(
            values[metric]
            - float(archived_value)
        )

        need(
            difference <= 5e-6,
            (
                f"{method}/{dataset}/{metric}: "
                f"archived={archived_value:.8f}; "
                f"recomputed={values[metric]:.8f}"
            )
        )

    need(
        np.isfinite(values["Kappa"])
        and np.isfinite(values["G_mean"]),
        "Invalid new metrics: "
        + method + "/" + dataset
    )

    return {
        "dataset": dataset,
        "method": method,
        "n_cells": len(truth),
        "mapping": (
            "result.cell_id -> full."
            + reference_col
        ),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        **values,
        "truth_sha256": input_hashes[
            str(truth_path)
        ],
        "result_sha256": input_hashes[
            str(result_path)
        ],
    }


def add_text(
    page,
    x,
    y,
    content,
    size=7,
    bold=False,
    color="#252a31",
    align="left",
    rotate=None,
):
    content = str(content)

    font = "hebo" if bold else "helv"

    if align != "left":
        text_width = fitz.get_text_length(
            content,
            fontname=font,
            fontsize=size
        )

        if align == "center":
            x -= text_width / 2

        elif align == "right":
            x -= text_width

    arguments = {}

    if rotate is not None:
        arguments["morph"] = (
            fitz.Point(x, y),
            fitz.Matrix(1, 1).prerotate(
                rotate
            )
        )

    page.insert_text(
        (x, y),
        content,
        fontsize=size,
        fontname=font,
        color=rgb(color),
        overlay=True,
        **arguments,
    )


def add_rect(
    page,
    x0,
    y0,
    x1,
    y1,
    fill,
    stroke=None,
    width=0.5,
):
    page.draw_rect(
        fitz.Rect(
            x0,
            y0,
            x1,
            y1
        ),
        color=(
            rgb(stroke)
            if stroke
            else None
        ),
        fill=(
            rgb(fill)
            if fill
            else None
        ),
        width=width,
        overlay=True,
    )


def render_top(page, means, heat):
    """
    All coordinates are PDF points.
    The top panel occupies y = 0 to 209.
    Titles, metric labels and data are at separate levels.
    """

    LEFT = 53.0
    PITCH = 34.0
    BAR_WIDTH = 27.8

    HEAT_X = 344.0
    HEAT_PITCH = 11.9
    HEAT_WIDTH = 20 * HEAT_PITCH

    COLOR_X = 589.5
    COLOR_WIDTH = 4.2

    TOP_Y = 65.5
    ROW_HEIGHT = 11.35

    BOTTOM_Y = (
        TOP_Y + 11 * ROW_HEIGHT
    )

    need(
        BOTTOM_Y < 195,
        "Top panel exceeds allocated area"
    )

    # a: smaller, aligned with the main article style.
    add_text(
        page,
        10.5,
        22.5,
        "a",
        size=11.5,
        bold=True,
        color="#17191d"
    )

    # Group headings at y=26.
    add_text(
        page,
        LEFT + 2.5 * PITCH + BAR_WIDTH / 2,
        26.0,
        "Detection",
        size=9.0,
        bold=True,
        color="#197c79",
        align="center"
    )

    add_text(
        page,
        LEFT + 6.5 * PITCH + BAR_WIDTH / 2,
        26.0,
        "Clustering",
        size=9.0,
        bold=True,
        color="#397ca9",
        align="center"
    )

    add_text(
        page,
        HEAT_X + HEAT_WIDTH / 2,
        17.0,
        "Per-dataset F1",
        size=8.5,
        bold=True,
        color="#39444f",
        align="center"
    )

    # Metric labels at y=49.8, below group headings.
    for j, label in enumerate(LABELS):
        add_text(
            page,
            LEFT + j * PITCH + BAR_WIDTH / 2,
            49.8,
            label,
            size=6.2,
            color="#282b33",
            align="center"
        )

    # Scorecard: 11 methods x 8 metrics.
    for i, method in enumerate(METHODS):

        center_y = (
            TOP_Y + (i + 0.5) * ROW_HEIGHT
        )

        is_crest = method == "scRareCell"

        add_text(
            page,
            46.5,
            center_y + 2.5,
            "CREST" if is_crest else method,
            size=6.8,
            bold=is_crest,
            color=(
                "#a83c44"
                if is_crest
                else "#25292d"
            ),
            align="right"
        )

        for j, metric in enumerate(COLS):

            raw_value = means.loc[
                method,
                metric
            ]

            value = (
                float(raw_value)
                if pd.notna(raw_value)
                else float("nan")
            )

            x = LEFT + j * PITCH
            y = center_y - 3.5
            bar_height = 7.0

            if not np.isfinite(value):
                add_text(
                    page,
                    x + BAR_WIDTH / 2,
                    center_y + 2.4,
                    "n/a",
                    size=5.1,
                    color="#9fa8b0",
                    align="center"
                )
                continue

            background = (
                "#e0ecea"
                if j < 6
                else "#e2edf5"
            )

            foreground = (
                "#78b8b2"
                if j < 6
                else "#91b7d1"
            )

            add_rect(
                page,
                x,
                y,
                x + BAR_WIDTH,
                y + bar_height,
                background
            )

            if value > 0:
                add_rect(
                    page,
                    x,
                    y,
                    x + BAR_WIDTH * min(
                        1.0,
                        value
                    ),
                    y + bar_height,
                    foreground
                )

            elif value < 0:
                add_rect(
                    page,
                    x + 1.2,
                    y + 0.6,
                    x + 3.0,
                    y + bar_height - 0.6,
                    "#b05a60"
                )

            if is_crest:
                add_rect(
                    page,
                    x - 1.0,
                    y - 1.4,
                    x + BAR_WIDTH + 1.0,
                    y + bar_height + 1.4,
                    None,
                    stroke="#c15b65",
                    width=0.65
                )

    # Vertical divider between detection and clustering.
    divider_x = LEFT + 6 * PITCH - 3

    page.draw_line(
        (divider_x, 60.5),
        (divider_x, 190.0),
        color=rgb("#c8d7df"),
        width=0.55
    )

    # Dataset labels.
    for k, label in enumerate(SHORT):

        x = (
            HEAT_X
            + (k + 0.5) * HEAT_PITCH
            - 1
        )

        add_text(
            page,
            x,
            59.0,
            label,
            size=5.25,
            color="#303740",
            rotate=54
        )

    # Heatmap data. No winner stars.
    matrix = (
        heat.reindex(
            index=DATASETS,
            columns=METHODS
        )
        .to_numpy(float)
        .T
    )

    blue = cm.get_cmap("Blues")

    for i in range(len(METHODS)):
        for k in range(len(DATASETS)):

            value = matrix[i, k]

            if not np.isfinite(value):
                fill = rgb("#eceef1")
            else:
                fill = tuple(
                    float(v)
                    for v in blue(
                        np.clip(value, 0, 1)
                    )[:3]
                )

            page.draw_rect(
                fitz.Rect(
                    HEAT_X + k * HEAT_PITCH,
                    TOP_Y + i * ROW_HEIGHT,
                    HEAT_X + (k + 1) * HEAT_PITCH + 0.03,
                    TOP_Y + (i + 1) * ROW_HEIGHT + 0.03
                ),
                color=None,
                fill=fill,
                overlay=True
            )

    # Outline CREST heatmap row; no stars.
    add_rect(
        page,
        HEAT_X - 0.35,
        TOP_Y - 0.45,
        HEAT_X + HEAT_WIDTH + 0.35,
        TOP_Y + ROW_HEIGHT + 0.45,
        None,
        stroke="#bb5966",
        width=0.75
    )

    # Vertical colorbar at the far right.
    steps = 100

    for i in range(steps):

        a = i / steps
        b = (i + 1) / steps

        y0 = (
            TOP_Y
            + a * (BOTTOM_Y - TOP_Y)
        )

        y1 = (
            TOP_Y
            + b * (BOTTOM_Y - TOP_Y)
        )

        value = 1 - (a + b) / 2

        color = tuple(
            float(v)
            for v in blue(value)[:3]
        )

        page.draw_rect(
            fitz.Rect(
                COLOR_X,
                y0,
                COLOR_X + COLOR_WIDTH,
                y1 + 0.035
            ),
            color=None,
            fill=color,
            overlay=True
        )

    page.draw_rect(
        fitz.Rect(
            COLOR_X,
            TOP_Y,
            COLOR_X + COLOR_WIDTH,
            BOTTOM_Y
        ),
        color=rgb("#78838c"),
        fill=None,
        width=0.35,
        overlay=True
    )

    add_text(
        page,
        COLOR_X + COLOR_WIDTH / 2,
        53.0,
        "F1",
        size=6.0,
        bold=True,
        color="#39444f",
        align="center"
    )

    for y, label in [
        (TOP_Y + 2, "1.0"),
        ((TOP_Y + BOTTOM_Y) / 2 + 2, "0.5"),
        (BOTTOM_Y, "0.0"),
    ]:
        add_text(
            page,
            COLOR_X + COLOR_WIDTH + 3,
            y,
            label,
            size=5.35,
            color="#424952"
        )


def main():

    fg = (
        ROOT
        / "scRareCell/paper_figures/Figure3_real"
    )

    sup = (
        ROOT
        / "scRareCell/paper_figures/Supplementary"
    )

    master = (
        ROOT
        / "FINAL_FIGURES/Figure3_FINAL.pdf"
    )

    v5 = (
        sup
        / "runs/SF02/diagnostics"
        / V5_NAME
    )

    bpms = (
        fg
        / "tables"
        / "Figure3_BPMS_test_20260924_182852"
        / "BPMS_COMMON10_long.csv"
    )

    for path in [
        master,
        bpms,
        v5 / "MANIFEST.json",
    ]:
        need(
            path.is_file(),
            "Required file missing: "
            + str(path)
        )

    need(
        sha(master) == MASTER_SHA,
        "Figure 3 original master changed"
    )

    bpms_table = pd.read_csv(bpms)

    need(
        len(bpms_table) == 70
        and bpms_table.dataset.nunique() == 10
        and bpms_table.method.nunique() == 7,
        "BPMS common-10 is not the frozen 70 records"
    )

    bpms_means = (
        bpms_table
        .groupby("method")
        .BPMS.mean()
    )

    need(
        abs(
            float(bpms_means.loc["SCA"])
            - 0.5137751
        ) < 1e-6,
        "SCA BPMS scientific lock changed"
    )

    input_hashes = {
        str(path): sha(path)
        for path in [
            master,
            bpms,
            v5 / "MANIFEST.json",
        ]
    }

    stamp = datetime.now(TZ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = (
        fg
        / "revisions"
        / (
            "Figure3_SCA_scientific_candidate_v9_"
            + stamp
        )
    )

    (output / "figures").mkdir(
        parents=True,
        exist_ok=False
    )

    (output / "source_data").mkdir()
    (output / "qa").mkdir()

    script = Path(__file__).resolve()

    shutil.copy2(
        script,
        output / "SCRIPT_USED.py"
    )

    input_hashes[str(script)] = sha(script)

    status = {
        "state": "RUNNING",
        "time_beijing": datetime.now(TZ).isoformat(),
        "version": output.name,
    }

    (output / "STATUS.json").write_text(
        json.dumps(
            status,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    try:

        previous_fills = None
        cached_results = {}

        with fitz.open(master) as original:

            need(
                len(original) == 1,
                "Figure 3 master must contain one PDF page"
            )

            width = original[0].rect.width
            height = original[0].rect.height

            need(
                abs(width - 612) < 1
                and 730 < height < 746,
                "Unexpected Figure 3 master page dimensions"
            )

            for variant in VARIANTS:

                means_path = (
                    v5
                    / "tables"
                    / (
                        variant
                        + "_Figure3A_scorecard_means.csv"
                    )
                )

                heat_path = (
                    v5
                    / "tables"
                    / (
                        variant
                        + "_F1_heatmap_data.csv"
                    )
                )

                detail_path = (
                    v5
                    / "tables"
                    / (
                        variant
                        + "_detection_long.csv"
                    )
                )

                for path in [
                    means_path,
                    heat_path,
                    detail_path,
                ]:
                    need(
                        path.is_file(),
                        "v5 input missing: " + str(path)
                    )
                    input_hashes[str(path)] = sha(path)

                # IMPORTANT:
                # Keep the original 8-metric scorecard.
                means = (
                    pd.read_csv(
                        means_path,
                        index_col=0
                    )
                    .reindex(METHODS)
                )

                heat = (
                    pd.read_csv(
                        heat_path,
                        index_col=0
                    )
                    .reindex(
                        index=DATASETS,
                        columns=METHODS
                    )
                )

                details = pd.read_csv(
                    detail_path
                )

                need(
                    set(COLS).issubset(means.columns),
                    "The original eight scorecard columns "
                    "are missing"
                )

                need(
                    means.loc[
                        METHODS[:7],
                        ["NMI", "BPMS"]
                    ].notna().all().all(),
                    "NMI/BPMS missing in v5; stopping"
                )

                need(
                    len(details) == 1320,
                    "Unexpected detection_long row count"
                )

                need(
                    not details.duplicated(
                        ["dataset", "method", "metric"]
                    ).any(),
                    "Duplicate dataset-method-metric keys"
                )

                original_means = means.copy(
                    deep=True
                )

                # Verify the original seven BPMS values.
                for method in METHODS[:7]:

                    need(
                        abs(
                            float(
                                means.loc[
                                    method,
                                    "BPMS"
                                ]
                            )
                            - float(
                                bpms_means.loc[method]
                            )
                        ) < 2e-6,
                        "BPMS changed: " + method
                    )

                references = details.pivot(
                    index=["dataset", "method"],
                    columns="metric",
                    values="value"
                )

                filled_records = []

                # Only compute missing detection metrics.
                for method in [
                    "GiniClust3",
                    "scCAD",
                ]:

                    for dataset in DATASETS:

                        record = references.loc[
                            (dataset, method)
                        ]

                        # Real missing/failed run remains NA.
                        if not np.isfinite(
                            record["F1"]
                        ):
                            continue

                        targets = [
                            metric
                            for metric in [
                                "Kappa",
                                "G_mean",
                            ]
                            if pd.isna(
                                record[metric]
                            )
                        ]

                        if not targets:
                            continue

                        key = (
                            dataset,
                            method
                        )

                        if key not in cached_results:

                            cached_results[key] = recompute_one(
                                ROOT,
                                dataset,
                                method,
                                input_hashes,
                                record,
                            )

                        calculated = dict(
                            cached_results[key]
                        )

                        calculated[
                            "filled_columns"
                        ] = "|".join(targets)

                        filled_records.append(
                            calculated
                        )

                        for metric in targets:

                            mask = (
                                (details.dataset == dataset)
                                & (details.method == method)
                                & (details.metric == metric)
                            )

                            need(
                                int(mask.sum()) == 1,
                                "Nonunique metric target: "
                                + dataset + "/"
                                + method + "/"
                                + metric
                            )

                            need(
                                pd.isna(
                                    details.loc[
                                        mask,
                                        "value"
                                    ].iloc[0]
                                ),
                                "Attempt to replace existing metric"
                            )

                            details.loc[
                                mask,
                                "value"
                            ] = calculated[metric]

                            details.loc[
                                mask,
                                "state"
                            ] = (
                                "DERIVED_FROM_VERIFIED_EXACT_ID"
                            )

                fills = pd.DataFrame(
                    filled_records
                )

                # Both methods should have 19 valid runs.
                need(
                    len(fills) == 38
                    and fills.method.value_counts().to_dict()
                    == {
                        "GiniClust3": 19,
                        "scCAD": 19,
                    },
                    "Unexpected number of verified "
                    "GiniClust3/scCAD runs: "
                    + str(
                        fills.method.value_counts().to_dict()
                    )
                )

                restored = details[
                    details.method.isin(
                        ["GiniClust3", "scCAD"]
                    )
                    & details.metric.isin(
                        ["Kappa", "G_mean"]
                    )
                ]

                need(
                    restored.value.notna().sum() == 76,
                    "Expected 76 valid new metric values"
                )

                # Update only the four scorecard cells.
                for method in [
                    "GiniClust3",
                    "scCAD",
                ]:
                    for metric in [
                        "Kappa",
                        "G_mean",
                    ]:

                        selected = details[
                            (details.method == method)
                            & (details.metric == metric)
                        ]

                        means.loc[
                            method,
                            metric
                        ] = selected.value.mean()

                changed_fields = []

                for method in METHODS:
                    for metric in COLS:

                        previous = original_means.loc[
                            method,
                            metric
                        ]

                        current = means.loc[
                            method,
                            metric
                        ]

                        if (
                            pd.isna(previous)
                            and pd.isna(current)
                        ):
                            continue

                        changed = (
                            pd.isna(previous)
                            != pd.isna(current)
                        )

                        if (
                            not changed
                            and abs(
                                previous - current
                            ) > 1e-11
                        ):
                            changed = True

                        if changed:
                            changed_fields.append(
                                (method, metric)
                            )

                expected_changes = {
                    (method, metric)
                    for method in [
                        "GiniClust3",
                        "scCAD",
                    ]
                    for metric in [
                        "Kappa",
                        "G_mean",
                    ]
                }

                need(
                    set(changed_fields)
                    == expected_changes,
                    "Unexpected scorecard changes: "
                    + str(changed_fields)
                )

                # Absolute protection of NMI/BPMS values.
                need(
                    np.allclose(
                        original_means.loc[
                            :,
                            ["NMI", "BPMS"]
                        ],
                        means.loc[
                            :,
                            ["NMI", "BPMS"]
                        ],
                        equal_nan=True,
                        atol=0,
                        rtol=0,
                    ),
                    "NMI/BPMS changed unexpectedly"
                )

                need(
                    abs(
                        float(
                            means.loc[
                                "scRareCell",
                                "F1"
                            ]
                        )
                        - 0.676693
                    ) < 1e-5,
                    "CREST frozen F1 changed"
                )

                need(
                    heat.shape == (20, 11),
                    "F1 heatmap dimensions changed"
                )

                expected_n = (
                    14
                    if variant == VARIANTS[0]
                    else 15
                )

                need(
                    int(
                        heat.SCA.notna().sum()
                    ) == expected_n,
                    "SCA effective dataset scope changed"
                )

                # Export all data before drawing.
                prefix = (
                    output / "source_data"
                    / variant
                )

                fills.to_csv(
                    str(prefix)
                    + "_newly_calculated_metrics.csv",
                    index=False,
                    float_format="%.10f"
                )

                details.to_csv(
                    str(prefix)
                    + "_detection_long_verified.csv",
                    index=False,
                    float_format="%.10f"
                )

                means.to_csv(
                    str(prefix)
                    + "_scorecard_8metrics.csv",
                    float_format="%.10f"
                )

                heat.to_csv(
                    str(prefix)
                    + "_F1_heatmap_unchanged.csv",
                    float_format="%.10f"
                )

                qa_text = (
                    "v5 eight-metric scorecard retained.\n"
                    "Only GiniClust3/scCAD Kappa and G_mean filled.\n"
                    "Changed scorecard fields: "
                    + repr(changed_fields)
                    + "\n"
                    "NMI/BPMS unchanged by exact comparison.\n"
                    "38 baseline dataset-method runs verified.\n"
                    "76 metric values restored.\n"
                )

                (
                    output / "qa"
                    / (
                        variant
                        + "_CHANGES.txt"
                    )
                ).write_text(
                    qa_text,
                    encoding="utf-8"
                )

                # Generate the standalone top panel.
                top_path = (
                    output
                    / "figures"
                    / (
                        variant
                        + "_Figure3A_v9.pdf"
                    )
                )

                top = fitz.open()
                top_page = top.new_page(
                    width=612,
                    height=209
                )

                render_top(
                    top_page,
                    means,
                    heat
                )

                top.save(
                    top_path,
                    garbage=3,
                    deflate=True
                )

                svg_path = (
                    output
                    / "figures"
                    / (
                        variant
                        + "_Figure3A_v9.svg"
                    )
                )

                svg_path.write_text(
                    top_page.get_svg_image(
                        text_as_path=False
                    ),
                    encoding="utf-8"
                )

                top_page.get_pixmap(
                    matrix=fitz.Matrix(3, 3),
                    alpha=False
                ).save(
                    str(
                        top_path.with_suffix(
                            ".png"
                        )
                    )
                )

                top.close()

                # Complete Figure 3:
                # original PDF + new y<209 top panel.
                combined = fitz.open()

                page = combined.new_page(
                    width=width,
                    height=height
                )

                page.show_pdf_page(
                    page.rect,
                    original,
                    0
                )

                add_rect(
                    page,
                    0,
                    0,
                    width,
                    209,
                    "#ffffff"
                )

                render_top(
                    page,
                    means,
                    heat
                )

                full_path = (
                    output
                    / "figures"
                    / (
                        variant
                        + "_Figure3_AB_v9_CANDIDATE.pdf"
                    )
                )

                combined.save(
                    full_path,
                    garbage=3,
                    deflate=True
                )

                # Compare the unchanged Figure 3b pixels.
                with fitz.open(full_path) as check_pdf:

                    region = fitz.Rect(
                        0,
                        210,
                        width,
                        height
                    )

                    old_pixels = (
                        original[0].get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            clip=region,
                            alpha=False
                        ).samples
                    )

                    new_pixels = (
                        check_pdf[0].get_pixmap(
                            matrix=fitz.Matrix(2, 2),
                            clip=region,
                            alpha=False
                        ).samples
                    )

                    need(
                        old_pixels == new_pixels,
                        "Figure 3b pixel comparison failed"
                    )

                    check_pdf[0].get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False
                    ).save(
                        str(
                            full_path.with_suffix(
                                ".png"
                            )
                        )
                    )

                combined.close()

                print(
                    f"\n[{variant}]",
                    f"NMI/BPMS preserved;",
                    f"76 metric values restored;",
                    f"SCA n={expected_n}",
                    flush=True
                )

                print(
                    "FULL PDF:",
                    full_path,
                    flush=True
                )

                print(
                    "PNG:",
                    full_path.with_suffix(".png"),
                    flush=True
                )

                # The two variants must have identical
                # GiniClust3/scCAD metric derivations.
                if previous_fills is None:

                    previous_fills = fills

                else:

                    comparison = (
                        previous_fills[
                            [
                                "dataset",
                                "method",
                                "Kappa",
                                "G_mean",
                            ]
                        ]
                        .merge(
                            fills[
                                [
                                    "dataset",
                                    "method",
                                    "Kappa",
                                    "G_mean",
                                ]
                            ],
                            on=[
                                "dataset",
                                "method",
                            ],
                            suffixes=(
                                "_old",
                                "_new",
                            ),
                            validate="one_to_one",
                        )
                    )

                    need(
                        len(comparison) == 38
                        and np.allclose(
                            comparison.Kappa_old,
                            comparison.Kappa_new
                        )
                        and np.allclose(
                            comparison.G_mean_old,
                            comparison.G_mean_new
                        ),
                        "Filled metric values differ "
                        "between the 14/15 variants"
                    )

        # Check all original inputs again.
        need(
            all(
                Path(path).is_file()
                and sha(path) == digest
                for path, digest
                in input_hashes.items()
            ),
            "An input file changed during rendering"
        )

        (
            output / "INPUT_SHA256.json"
        ).write_text(
            json.dumps(
                input_hashes,
                indent=2,
                ensure_ascii=False
            ) + "\n",
            encoding="utf-8"
        )

        manifest = {
            "state": "CANDIDATE_NOT_PUBLISHED",
            "version": output.name,
            "time_beijing": (
                datetime.now(TZ).isoformat()
            ),
            "master_sha256": MASTER_SHA,
            "BPMS": "UNCHANGED_70_RECORDS",
            "NMI": "UNCHANGED",
            "fills_verified": (
                "GiniClust3_19_and_scCAD_19_"
                "datasets_each_Kappa_Gmean"
            ),
            "newly_filled_values_per_variant": 76,
            "variants": VARIANTS,
            "original_files_modified": False,
            "layout": (
                "Absolute PDF-point placement; "
                "separate group headings and metric labels; "
                "vertical edge colorbar; "
                "no winner stars; "
                "panel a = 11.5 pt"
            ),
            "Figure3b": (
                "Pixel-identical below 210 pt "
                "at 144 dpi"
            ),
        }

        for name in [
            "MANIFEST.json",
            "STATUS.json",
        ]:

            (
                output / name
            ).write_text(
                json.dumps(
                    manifest,
                    indent=2,
                    ensure_ascii=False
                ) + "\n",
                encoding="utf-8"
            )

        print()
        print(
            "[PASS] 7 methods NMI and BPMS retained, "
            "no old files overwritten"
        )
        print(
            "[PASS] GiniClust3 + scCAD: "
            "38 runs independently verified, "
            "76 metric values restored"
        )
        print(
            "[PASS] 2 versions Figure3b "
            "pixel-identical below 210pt"
        )
        print("OUTPUT:", output)
        print("STATE: CANDIDATE_NOT_PUBLISHED")

    except Exception as exc:

        failure = {
            "state": "BLOCKED",
            "reason": str(exc),
            "time_beijing": (
                datetime.now(TZ).isoformat()
            ),
        }

        (
            output / "STATUS.json"
        ).write_text(
            json.dumps(
                failure,
                indent=2,
                ensure_ascii=False
            ) + "\n",
            encoding="utf-8"
        )

        (
            output / "qa/ERROR.txt"
        ).write_text(
            traceback.format_exc(),
            encoding="utf-8"
        )

        print()
        print(
            "[BLOCKED]",
            exc,
            flush=True
        )
        print(
            "DIAGNOSTICS:",
            output / "qa/ERROR.txt",
            flush=True
        )

        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import blended_transform_factory
from matplotlib.lines import Line2D

# ============================================================
# Paths
# ============================================================
ROOT = Path(os.environ.get("CREST_DATA_ROOT", "frozen-data")) / "RARECELL"
FIG2 = ROOT / "scRareCell/paper_figures/Figure2_simulation"


OUTDIR = FIG2 / "final/Figure2_COMPLETE_FINAL_v5_CREST_11methods"
OUTDIR.mkdir(parents=True, exist_ok=True)
OUT_TABLES = OUTDIR / "tables"

DET_FILE = OUT_TABLES / "simulated2_68k_v7_MAIN6_detection_metrics_11methods_CREST.csv"
CLU_FILE = OUT_TABLES / "simulated2_68k_v7_MAIN6_clustering_metrics_CREST.csv"
BPMS_FILE = OUT_TABLES / "BPMS_MAIN6_long_CREST.csv"
PER_TYPE_FILE = OUT_TABLES / "per_rare_type_F1_summary_11methods_CREST.csv"
PER_TYPE_LONG_FILE = OUT_TABLES / "per_rare_type_F1_long_11methods_CREST.csv"
TASK_FILE = FIG2 / "tables/simulated2_68k_v7_all_tasks.tsv"
RESULT_ROOT = ROOT / "benchmark/results/simulated2_68k_v7"
RARE_RATIO_THRESHOLD = 0.05

PDF = OUTDIR / "Figure2_COMPLETE_FINAL_v5_CREST_11methods.pdf"
PNG = OUTDIR / "Figure2_COMPLETE_FINAL_v5_CREST_11methods.png"
SVG = OUTDIR / "Figure2_COMPLETE_FINAL_v5_CREST_11methods.svg"

SCENARIOS = [
    ("Sim2-PBMC-1", "Sim-PBMC-1", "PBMC"),
    ("Sim2-PBMC-3", "Sim-PBMC-2", "PBMC"),
    ("Sim2-Ratio-1", "1%", "Ratio"),
    ("Sim2-Ratio-2", "2%", "Ratio"),
    ("Sim2-Ratio-3", "3%", "Ratio"),
    ("Sim2-Ratio-4", "4%", "Ratio"),
]
SCENARIO_KEYS = [x[0] for x in SCENARIOS]
SIM_PBMC2 = "Sim2-PBMC-3"

METHOD_COLORS = {
    "CREST": "#D64F38",
    "SCA": "#2A9D8F",
    "GapClust": "#4E79A7",
    "aKNNO": "#3B5B92",
    "FiRE": "#E09F3E",
    "CellSIUS": "#8E6C8A",
    "GiniClust3": "#B5654B",
    "scCAD": "#6BAED6",
    "RaceID3": "#B8A99A",
    "EDGE": "#76B7B2",
    "CIARA": "#8C96A6",
}

ALL_METHODS = [
    "CREST",
    "SCA",
    "GapClust",
    "aKNNO",
    "FiRE",
    "CellSIUS",
    "GiniClust3",
    "scCAD",
    "RaceID3",
    "EDGE",
    "CIARA",
]

CLUSTER_METHODS = [
    "CREST",
    "aKNNO",
    "GiniClust3",
    "EDGE",
    "CellSIUS",
    "RaceID3",
    "SCA",
]

CLASS_METRICS = ["Precision", "Recall", "MCC", "Kappa"]
CLUSTER_METRICS = ["BPMS", "NMI", "ARI"]

TEXT = "#222222"
SPINE = "#222222"
MUTED = "#666666"
HIGHLIGHT = "#D64F38"
BG = "white"

HEAT_F1 = LinearSegmentedColormap.from_list(
    "f1_crest_blue",
    ["#F9FBFF", "#E3EEF9", "#BDD7EE", "#7BAFD4", "#3E7CB1", "#1D4E89"],
    N=256,
)

HEAT_CLUSTER = LinearSegmentedColormap.from_list(
    "cluster_crest_blue",
    ["#F9FBFF", "#E3EEF9", "#BDD7EE", "#7BAFD4", "#3E7CB1", "#1D4E89"],
    N=256,
)

LAND_CMAP = LinearSegmentedColormap.from_list(
    "soft_landscape_blue",
    ["#FFFFFF", "#F7FAFC", "#EBF3F9", "#DCE8F4"],
    N=256,
)

mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["axes.linewidth"] = 1.1
mpl.rcParams["font.size"] = 10


# ============================================================
# Helpers
# ============================================================
def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def sem(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    if len(x) <= 1:
        return 0.0
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def clean_axis(ax):
    ax.set_facecolor(BG)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(1.05)
    ax.tick_params(axis="both", length=0, colors=TEXT, pad=4)


def panel_label(ax, label, x=-0.12, y=1.10):
    label = str(label).lower()
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=28,
        fontweight="bold",
        color=TEXT,
        clip_on=False,
    )


def panel_label_slot(
    fig,
    slot,
    label,
    dx=-0.032,
    dy=0.012,
):
    """Place panel letters from GridSpec geometry."""
    label = str(label).lower()
    bbox = slot.get_position(fig)

    fig.text(
        bbox.x0 + dx,
        bbox.y1 + dy,
        str(label).lower(),
        ha="left",
        va="top",
        fontsize=28,
        fontweight="bold",
        color=TEXT,
        clip_on=False,
    )


def get_method_order(det):
    rank = (
        det[det["scenario"] == "Sim2-PBMC-1"]
        .groupby("method", as_index=False)["F1"]
        .mean()
        .sort_values("F1", ascending=False)
    )
    order = rank["method"].tolist()

    if "CREST" in order:
        order = ["CREST"] + [m for m in order if m != "CREST"]

    for m in ALL_METHODS:
        if m not in order and m in set(det["method"]):
            order.append(m)

    return order



def _pick_col(df, names):
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def _normalize_bool(s):
    if s.dtype == bool:
        return s.fillna(False).astype(bool)
    if np.issubdtype(s.dtype, np.number):
        return s.fillna(0).astype(float) > 0
    x = s.astype(str).str.lower().str.strip()
    return x.isin(["1", "true", "t", "yes", "y", "rare", "rare_cell", "rarecell"])


def _resolve_path(x):
    p = Path(str(x))
    if p.exists():
        return p
    p2 = ROOT / str(x)
    if p2.exists():
        return p2
    return p


def _dataset_variants(ds):
    out = [str(ds)]
    if not str(ds).endswith("_R"):
        out.append(str(ds) + "_R")
    if str(ds).endswith("_R"):
        out.append(str(ds)[:-2])
    seen = []
    for x in out:
        if x not in seen:
            seen.append(x)
    return seen


def _read_tasks_for_pertype():
    require_file(TASK_FILE)
    rows = []

    with open(TASK_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split("\t") if "\t" in line else line.split(",")
            parts = [x.strip() for x in parts]

            if len(parts) < 7:
                continue

            method, scenario, dataset, h5ad, label, data_dir, outdir = parts[:7]

            if method not in ALL_METHODS:
                continue
            if scenario not in SCENARIO_KEYS:
                continue

            rows.append({
                "method": method,
                "scenario": scenario,
                "dataset": dataset,
                "h5ad": h5ad,
                "label": label,
                "data_dir": data_dir,
                "outdir": outdir,
            })

    task_df = pd.DataFrame(rows)
    if task_df.empty:
        raise RuntimeError(f"No usable rows parsed from {TASK_FILE}")

    return task_df.drop_duplicates(subset=["scenario", "dataset", "method"]).copy()


def _load_labels(label_file):
    label_file = _resolve_path(label_file)
    if not label_file.exists():
        raise FileNotFoundError(f"Label file not found: {label_file}")

    lab = pd.read_csv(label_file)

    cell_col = _pick_col(lab, ["cell_id", "cell", "barcode", "barcodes", "obs_names"])
    true_col = _pick_col(lab, ["true_label", "cell_type", "label", "celltype", "type", "annotation"])
    rare_col = _pick_col(lab, ["is_rare_true", "true_rare", "is_rare", "rare", "rare_cell"])
    rare_type_col = _pick_col(lab, ["rare_type", "true_rare_type", "rare_cell_type"])

    if true_col is None:
        raise ValueError(f"No true label column found in {label_file}. columns={lab.columns.tolist()}")

    out = pd.DataFrame()
    if cell_col is not None:
        out["cell_id"] = lab[cell_col].astype(str)
    else:
        out["cell_id"] = [f"cell_{i}" for i in range(len(lab))]

    out["true_label"] = lab[true_col].astype(str)

    used = False
    if rare_col is not None:
        rare_flag = _normalize_bool(lab[rare_col])
        if rare_flag.sum() > 0:
            out["is_rare_true"] = rare_flag.values
            used = True

    if (not used) and rare_type_col is not None:
        x = lab[rare_type_col].astype(str).str.strip()
        rare_flag = ~x.isin(["", "nan", "NaN", "None", "NA", "none", "na"])
        if rare_flag.sum() > 0:
            out["is_rare_true"] = rare_flag.values
            used = True

    if not used:
        freq = out["true_label"].value_counts()
        ratio = freq / len(out)
        rare_types = set(ratio[ratio <= RARE_RATIO_THRESHOLD].index)
        out["is_rare_true"] = out["true_label"].isin(rare_types).values

    return out


def _find_result_file(scenario, method, dataset):
    for ds in _dataset_variants(dataset):
        d = RESULT_ROOT / scenario / method / ds
        f = d / "result.csv"
        if f.exists():
            return f
        if d.exists():
            hits = list(d.rglob("result.csv"))
            if hits:
                return hits[0]
    return None


def _load_result(scenario, method, dataset):
    f = _find_result_file(scenario, method, dataset)
    if f is None:
        raise FileNotFoundError(f"No result.csv found for {scenario}/{method}/{dataset}")

    pred = pd.read_csv(f)

    if "cell_id" not in pred.columns:
        pred["cell_id"] = [f"cell_{i}" for i in range(len(pred))]
    else:
        pred["cell_id"] = pred["cell_id"].astype(str)

    if "is_rare_pred" in pred.columns:
        pred["is_rare_pred"] = _normalize_bool(pred["is_rare_pred"])
    else:
        if "predicted_cluster" in pred.columns:
            vc = pred["predicted_cluster"].value_counts()
            small = set(vc[(vc / len(pred)) <= RARE_RATIO_THRESHOLD].index)
            pred["is_rare_pred"] = pred["predicted_cluster"].isin(small)
        else:
            pred["is_rare_pred"] = False

    if "predicted_cluster" not in pred.columns:
        if "predicted_label" in pred.columns:
            pred["predicted_cluster"] = pred["predicted_label"]
        else:
            pred["predicted_cluster"] = np.where(pred["is_rare_pred"], "rare_pred", "abundant_pred")

    pred["predicted_cluster"] = pred["predicted_cluster"].astype(str)
    return pred[["cell_id", "predicted_cluster", "is_rare_pred"]].copy()


def _f1_from_masks(true_mask, pred_mask):
    true_mask = np.asarray(true_mask, dtype=bool)
    pred_mask = np.asarray(pred_mask, dtype=bool)

    tp = int(np.sum(true_mask & pred_mask))
    fp = int(np.sum(~true_mask & pred_mask))
    fn = int(np.sum(true_mask & ~pred_mask))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return tp, fp, fn, precision, recall, f1


def _best_per_type_match(merged, rare_type):
    true_mask = (merged["true_label"].values == rare_type)

    candidates = []
    pred_mask_all = merged["is_rare_pred"].values.astype(bool)
    candidates.append(("all_predicted_rare", pred_mask_all))

    rare_pred = merged[merged["is_rare_pred"]].copy()
    for cl in sorted(rare_pred["predicted_cluster"].astype(str).unique().tolist()):
        mask = (
            merged["is_rare_pred"] &
            (merged["predicted_cluster"].astype(str) == str(cl))
        ).values.astype(bool)
        candidates.append((f"predicted_rare_cluster:{cl}", mask))

    if pred_mask_all.sum() == 0:
        for cl in sorted(merged["predicted_cluster"].astype(str).unique().tolist()):
            mask = (merged["predicted_cluster"].astype(str) == str(cl)).values.astype(bool)
            candidates.append((f"predicted_cluster:{cl}", mask))

    best = None
    for name, pred_mask in candidates:
        tp, fp, fn, precision, recall, f1 = _f1_from_masks(true_mask, pred_mask)
        item = {
            "match_mode": name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "n_pred_for_type": int(pred_mask.sum()),
        }

        if best is None:
            best = item
        elif (
            item["F1"] > best["F1"] + 1e-12 or
            (abs(item["F1"] - best["F1"]) <= 1e-12 and item["Recall"] > best["Recall"] + 1e-12) or
            (
                abs(item["F1"] - best["F1"]) <= 1e-12 and
                abs(item["Recall"] - best["Recall"]) <= 1e-12 and
                item["Precision"] > best["Precision"]
            )
        ):
            best = item

    return best


def _compute_per_type_tables_if_missing():
    if PER_TYPE_FILE.exists() and PER_TYPE_FILE.stat().st_size > 0:
        return

    print(f"[INFO] Missing {PER_TYPE_FILE}")
    print("[INFO] Recomputing per-rare-type F1 tables inside plot_figure2_final.py ...")

    outdir = PER_TYPE_FILE.parent
    outdir.mkdir(parents=True, exist_ok=True)

    tasks = _read_tasks_for_pertype()
    rows = []
    failed = []

    for i, row in tasks.iterrows():
        if i % 100 == 0:
            print(f"[INFO] per-type task {i + 1}/{len(tasks)}")

        try:
            labels = _load_labels(row["label"])
            pred = _load_result(row["scenario"], row["method"], row["dataset"])

            merged = labels.merge(pred, on="cell_id", how="inner")

            if len(merged) != len(labels):
                if len(labels) == len(pred):
                    merged = labels.copy()
                    merged["predicted_cluster"] = pred["predicted_cluster"].values
                    merged["is_rare_pred"] = pred["is_rare_pred"].values
                else:
                    raise ValueError(
                        f"cell_id mismatch: label={len(labels)}, pred={len(pred)}, merged={len(merged)}"
                    )

            rare_types = sorted(merged.loc[merged["is_rare_true"], "true_label"].unique().tolist())

            for rt in rare_types:
                true_mask = (merged["true_label"].values == rt)
                best = _best_per_type_match(merged, rt)

                rows.append({
                    "scenario": row["scenario"],
                    "dataset": row["dataset"],
                    "method": row["method"],
                    "rare_type": rt,
                    "n_cells": len(merged),
                    "n_true_rare_type": int(true_mask.sum()),
                    "n_pred_rare_all": int(merged["is_rare_pred"].sum()),
                    "match_mode": best["match_mode"],
                    "n_pred_for_type": best["n_pred_for_type"],
                    "TP": best["TP"],
                    "FP": best["FP"],
                    "FN": best["FN"],
                    "Precision": best["Precision"],
                    "Recall": best["Recall"],
                    "F1": best["F1"],
                })

        except Exception as e:
            failed.append({
                "scenario": row.get("scenario", ""),
                "dataset": row.get("dataset", ""),
                "method": row.get("method", ""),
                "error": str(e),
            })

    long_df = pd.DataFrame(rows)
    if long_df.empty:
        fail_file = outdir / "per_rare_type_failed_jobs.csv"
        pd.DataFrame(failed).to_csv(fail_file, index=False)
        raise RuntimeError(f"No per-rare-type F1 rows computed. See {fail_file}")

    long_df.to_csv(PER_TYPE_LONG_FILE, index=False)

    summary = (
        long_df.groupby(["scenario", "rare_type", "method"], as_index=False)
        .agg(
            mean_F1=("F1", "mean"),
            sem_F1=("F1", lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0),
            mean_Precision=("Precision", "mean"),
            mean_Recall=("Recall", "mean"),
            mean_n_true=("n_true_rare_type", "mean"),
            mean_n_pred=("n_pred_for_type", "mean"),
            n_replicates=("dataset", "nunique"),
        )
    )

    summary.to_csv(PER_TYPE_FILE, index=False)

    if failed:
        pd.DataFrame(failed).to_csv(outdir / "per_rare_type_failed_jobs.csv", index=False)

    print(f"[INFO] Wrote {PER_TYPE_FILE}")
    print(f"[INFO] Wrote {PER_TYPE_LONG_FILE}")



def load_data():
    require_file(DET_FILE)
    require_file(CLU_FILE)
    require_file(BPMS_FILE)

    _compute_per_type_tables_if_missing()
    require_file(PER_TYPE_FILE)

    det = pd.read_csv(DET_FILE)
    clu = pd.read_csv(CLU_FILE)
    bpms = pd.read_csv(BPMS_FILE)
    per = pd.read_csv(PER_TYPE_FILE)

    # --------------------------------------------------------
    # Restrict to final Figure 2 MAIN6 scenarios
    # --------------------------------------------------------
    det = det[
        det["scenario"].isin(SCENARIO_KEYS)
    ].copy()

    clu = clu[
        clu["scenario"].isin(SCENARIO_KEYS)
    ].copy()

    bpms = bpms[
        bpms["scenario"].isin(SCENARIO_KEYS)
    ].copy()

    per = per[
        per["scenario"].isin(SCENARIO_KEYS)
    ].copy()

    # --------------------------------------------------------
    # Detection panels retain all applicable methods
    # --------------------------------------------------------
    det = det[
        det["method"].isin(ALL_METHODS)
    ].copy()

    per = per[
        per["method"].isin(ALL_METHODS)
    ].copy()

    # --------------------------------------------------------
    # Clustering panels:
    # only genuine clustering-capable methods
    # --------------------------------------------------------
    clu = clu[
        clu["method"].isin(CLUSTER_METHODS)
    ].copy()

    bpms = bpms[
        bpms["method"].isin(CLUSTER_METHODS)
    ].copy()

    # --------------------------------------------------------
    # Strict BPMS key audit
    # --------------------------------------------------------
    key = [
        "scenario",
        "dataset",
        "method",
    ]

    if bpms.duplicated(key).any():
        bad = bpms[
            bpms.duplicated(
                key,
                keep=False,
            )
        ][key]

        raise RuntimeError(
            "Duplicate BPMS keys:\n"
            + bad.to_string(index=False)
        )

    if clu.duplicated(key).any():
        bad = clu[
            clu.duplicated(
                key,
                keep=False,
            )
        ][key]

        raise RuntimeError(
            "Duplicate clustering keys:\n"
            + bad.to_string(index=False)
        )

    # Keep NMI/ARI from the frozen Figure 2 clustering table,
    # and attach BPMS v1 from the frozen BPMS validation.
    clu = (
        clu.drop(
            columns=["BPMS"],
            errors="ignore",
        )
        .merge(
            bpms[
                key
                +
                ["BPMS"]
            ],
            on=key,
            how="left",
            validate="one_to_one",
        )
    )

    missing_bpms = clu[
        "BPMS"
    ].isna()

    if missing_bpms.any():
        bad = clu.loc[
            missing_bpms,
            key,
        ]

        raise RuntimeError(
            "Missing BPMS for clustering rows:\n"
            + bad.to_string(index=False)
        )

    # Expected:
    # 6 scenarios × 10 replicates × 7 clustering methods
    expected_cluster_rows = (
        len(SCENARIO_KEYS)
        * 10
        * len(CLUSTER_METHODS)
    )

    if len(clu) != expected_cluster_rows:
        raise RuntimeError(
            "Unexpected clustering row count: "
            f"{len(clu)} != {expected_cluster_rows}"
        )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------
    for c in ["F1"] + CLASS_METRICS:
        det[c] = pd.to_numeric(
            det[c],
            errors="coerce",
        )

    for c in CLUSTER_METRICS:
        clu[c] = pd.to_numeric(
            clu[c],
            errors="coerce",
        )

    for c in ["mean_F1", "sem_F1"]:
        per[c] = pd.to_numeric(
            per[c],
            errors="coerce",
        )

    # Detection-defined visual order, then restrict it
    # for the clustering panels.
    method_order = get_method_order(det)

    cluster_method_order = [
        m
        for m in method_order
        if m in CLUSTER_METHODS
    ]

    if set(cluster_method_order) != set(CLUSTER_METHODS):
        raise RuntimeError(
            "Clustering method-order mismatch: "
            f"{cluster_method_order}"
        )

    return (
        det,
        clu,
        per,
        method_order,
        cluster_method_order,
    )


# ============================================================
# Panel A
# ============================================================
def plot_A(fig, outer_slot, det, method_order):
    gs = GridSpecFromSubplotSpec(
        2,
        8,
        subplot_spec=outer_slot,
        height_ratios=[2.05, 1.20],
        width_ratios=[1.18, 1.18, 0.08, 1.18, 1.18, 1.18, 1.18, 0.55],
        hspace=0.13,
        wspace=0.050,
    )

    summary = (
        det.groupby(["scenario", "method"], as_index=False)
        .agg(mean_F1=("F1", "mean"), sem_F1=("F1", sem))
    )

    top_axes = []
    scen_cols = [0, 1, 3, 4, 5, 6]
    heat_im = None

    for i, ((sc, label, group), col) in enumerate(zip(SCENARIOS, scen_cols)):
        ax_top = fig.add_subplot(gs[0, col])
        ax_heat = fig.add_subplot(gs[1, col])

        sub = (
            summary[summary["scenario"] == sc]
            .set_index("method")
            .reindex(method_order)
            .reset_index()
        )

        x = np.arange(len(method_order))
        vals = sub["mean_F1"].fillna(0).values
        errs = sub["sem_F1"].fillna(0).values
        colors = [METHOD_COLORS[m] for m in method_order]

        ax_top.bar(
            x,
            vals,
            width=0.75,
            color=colors,
            edgecolor="none",
            yerr=errs,
            error_kw=dict(ecolor="#333333", lw=0.95, capsize=2.2, capthick=0.95),
        )

        ax_top.set_title(label, fontsize=16.5, pad=5, color=TEXT)
        ax_top.set_ylim(0, 1.06)
        ax_top.set_xlim(-0.55, len(method_order) - 0.45)
        ax_top.set_xticks([])
        ax_top.set_yticks([0, 0.5, 1.0])

        if i == 0:
            ax_top.set_ylabel("Mean(F$_1$)", fontsize=15.0, labelpad=11, color=TEXT)
            ax_top.set_yticklabels(["0", "0.5", "1"], fontsize=11.5)
        else:
            ax_top.set_yticklabels([])

        clean_axis(ax_top)

        datasets = sorted(det[det["scenario"] == sc]["dataset"].astype(str).unique())
        mat = (
            det[det["scenario"] == sc]
            .pivot_table(index="dataset", columns="method", values="F1", aggfunc="mean")
            .reindex(index=datasets, columns=method_order)
            .fillna(0)
        )

        heat_im = ax_heat.imshow(
            mat.values,
            aspect="auto",
            cmap=HEAT_F1,
            vmin=0,
            vmax=1.0,
            interpolation="nearest",
        )

        ax_heat.set_xticks([])
        ax_heat.set_yticks([])

        for side in ["top", "right", "left", "bottom"]:
            ax_heat.spines[side].set_visible(True)
            ax_heat.spines[side].set_color(SPINE)
            ax_heat.spines[side].set_linewidth(1.0)

        if i == 0:
            ax_heat.set_ylabel("Datasets", fontsize=15.0, labelpad=15, color=TEXT)

        top_axes.append(ax_top)

    for r in range(2):
        ax_sp = fig.add_subplot(gs[r, 2])
        ax_sp.axis("off")


    fig.canvas.draw()
    pbmc_left = top_axes[0].get_position().x0
    pbmc_right = top_axes[1].get_position().x1
    ratio_left = top_axes[2].get_position().x0
    ratio_right = top_axes[5].get_position().x1
    group_y = top_axes[0].get_position().y1 + 0.014

    fig.text(
        (pbmc_left + pbmc_right) / 2,
        group_y + 0.010,
        "PBMC composition",
        ha="center",
        va="bottom",
        fontsize=17.0,
        color=TEXT,
    )
    fig.text(
        (ratio_left + ratio_right) / 2,
        group_y + 0.010,
        "Rare proportion gradient",
        ha="center",
        va="bottom",
        fontsize=17.0,
        color=TEXT,
    )

    fig.add_artist(
        Line2D([pbmc_left, pbmc_right], [group_y, group_y], transform=fig.transFigure, color=TEXT, lw=1.05)
    )
    fig.add_artist(
        Line2D([ratio_left, ratio_right], [group_y, group_y], transform=fig.transFigure, color=TEXT, lw=1.05)
    )

    ax_leg = fig.add_subplot(gs[:, 7])
    ax_leg.axis("off")
    ax_leg.text(0.00, 0.985, "Method", ha="left", va="top", fontsize=13.8, color=TEXT, fontweight="bold")

    y0, dy = 0.91, 0.064
    for k, m in enumerate(method_order):
        y = y0 - k * dy
        ax_leg.add_patch(
            Rectangle(
                (0.02, y - 0.018),
                0.100,
                0.036,
                transform=ax_leg.transAxes,
                facecolor=METHOD_COLORS[m],
                edgecolor="white",
                lw=0.5,
            )
        )
        ax_leg.text(
            0.15,
            y - 0.002,
            m,
            transform=ax_leg.transAxes,
            ha="left",
            va="center",
            fontsize=11.3,
            color=TEXT,
        )

    ax_leg.text(0.02, 0.205, "F$_1$ score", transform=ax_leg.transAxes, ha="left", va="bottom", fontsize=12.0, color=TEXT)
    cax = ax_leg.inset_axes([0.02, 0.075, 0.50, 0.052])
    cb = plt.colorbar(heat_im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1.0])
    cb.set_ticklabels(["0", "0.5", "1"])
    cb.ax.tick_params(length=0, labelsize=9.5, colors=TEXT, pad=2)
    cb.outline.set_visible(False)


# ============================================================
# Panel B
# ============================================================
def plot_B(ax, per, method_order):
    sub = per[per["scenario"] == SIM_PBMC2].copy()
    if sub.empty:
        raise ValueError("No per-type data for Sim2-PBMC-3")

    rare_order = (
        sub[sub["method"] == "CREST"]
        .sort_values("mean_F1", ascending=False)["rare_type"]
        .tolist()
    )

    for rt in sub["rare_type"].unique():
        if rt not in rare_order:
            rare_order.append(rt)

    x = np.arange(len(rare_order))
    n_methods = len(method_order)
    width = min(0.82 / n_methods, 0.082)
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * width

    for i, method in enumerate(method_order):
        msub = (
            sub[sub["method"] == method]
            .set_index("rare_type")
            .reindex(rare_order)
            .reset_index()
        )

        vals = msub["mean_F1"].fillna(0).values
        errs = msub["sem_F1"].fillna(0).values

        ax.bar(
            x + offsets[i],
            vals,
            width=width * 0.94,
            color=METHOD_COLORS[method],
            edgecolor="none",
            yerr=errs,
            error_kw=dict(ecolor="#333333", lw=0.80, capsize=1.8, capthick=0.80),
            zorder=2,
        )

        if method == "CREST":
            for xi, v in zip(x + offsets[i], vals):
                ax.text(
                    xi,
                    min(v + 0.040, 1.05),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    color=HIGHLIGHT,
                    fontweight="bold",
                )

    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"], fontsize=12.0)
    ax.set_ylabel("F$_1$ score", fontsize=15.0, color=TEXT, labelpad=8)

    ax.set_xticks(x)
    ax.set_xticklabels(rare_order, rotation=22, ha="right", fontsize=12.0)

    clean_axis(ax)


# ============================================================
# Panel C
# ============================================================
def plot_C_metric(ax, metric, det, method_order, show_names=False):
    sub = det[det["scenario"] == SIM_PBMC2].copy()

    summ = (
        sub.groupby("method", as_index=False)
        .agg(mean=(metric, "mean"), sem=(metric, sem))
        .set_index("method")
        .reindex(method_order)
        .reset_index()
    )

    n = len(method_order)
    y_pos = np.arange(n - 1, -1, -1)

    for y, m in zip(y_pos, method_order):
        raw = sub[sub["method"] == m][metric].dropna().values

        ax.scatter(
            raw,
            np.full_like(raw, y, dtype=float),
            s=58 if m == "CREST" else 38,
            color=METHOD_COLORS[m],
            alpha=0.72 if m == "CREST" else 0.46,
            edgecolor="white",
            linewidth=0.35,
            zorder=1,
        )

    for y, (_, row) in zip(y_pos, summ.iterrows()):
        m = str(row["method"])
        if m not in METHOD_COLORS:
            continue

        v = float(row["mean"]) if pd.notna(row["mean"]) else 0.0
        e = float(row["sem"]) if pd.notna(row["sem"]) else 0.0

        ax.errorbar(
            v,
            y,
            xerr=e,
            fmt="o",
            color=METHOD_COLORS[m],
            ecolor="#333333",
            markersize=10.5 if m == "CREST" else 8.2,
            elinewidth=1.45 if m == "CREST" else 1.05,
            capsize=3.0,
            capthick=1.15,
            markeredgewidth=0,
            zorder=3,
        )

    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=11.8)
    ax.set_ylim(-0.75, n - 0.25)

    ax.set_title(metric, fontsize=15.6, pad=7, color=TEXT)
    ax.set_xlabel("Score", fontsize=13.0, color=TEXT)

    ax.set_yticks(y_pos)

    if show_names:
        ax.set_yticklabels([])
        trans = blended_transform_factory(ax.transAxes, ax.transData)

        for y, m in zip(y_pos, method_order):
            ax.text(
                -0.10,
                y,
                m,
                ha="right",
                va="center",
                fontsize=12.0,
                color=HIGHLIGHT if m == "CREST" else TEXT,
                fontweight="bold" if m == "CREST" else "normal",
                transform=trans,
                clip_on=False,
            )
    else:
        ax.set_yticklabels([])

    clean_axis(ax)


# ============================================================
# Panel D
# ============================================================
def plot_D_heatmap(ax, clu, method_order):
    hm = (
        clu.groupby("method", as_index=False)[CLUSTER_METRICS]
        .mean()
        .set_index("method")
        .reindex(method_order)
    )

    mat = hm.values.astype(float)
    mat_plot = np.nan_to_num(mat, nan=0.0)

    im = ax.imshow(
        mat_plot,
        cmap=HEAT_CLUSTER,
        vmin=0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_xticks(np.arange(len(CLUSTER_METRICS)))
    ax.set_xticklabels(CLUSTER_METRICS, fontsize=13.8)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=8)

    ax.set_yticks(
        np.arange(len(method_order))
    )

    ax.set_yticklabels(
        method_order,
        fontsize=12.4,
    )

    # Slightly increase the distance between method names
    # and the heatmap while keeping the whole panel aligned.
    ax.tick_params(
        axis="y",
        which="major",
        length=0,
        pad=5,
    )

    for tick in ax.get_yticklabels():
        if tick.get_text() == "CREST":
            tick.set_color(HIGHLIGHT)
            tick.set_fontweight("bold")

    ax.set_xticks(np.arange(-0.5, len(CLUSTER_METRICS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(method_order), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.15)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue

            txt_color = "white" if v >= 0.70 else TEXT
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=12.0,
                color=txt_color,
                fontweight="bold" if method_order[i] == "CREST" else "normal",
            )

    if "CREST" in method_order:
        r = method_order.index("CREST")
        ax.add_patch(
            Rectangle(
                (-0.5, r - 0.5),
                len(CLUSTER_METRICS),
                1,
                fill=False,
                edgecolor=HIGHLIGHT,
                linewidth=1.8,
                clip_on=False,
            )
        )

    for sp in ax.spines.values():
        sp.set_visible(False)

    cax = ax.inset_axes(
        [0.10, -0.088, 0.60, 0.040]
    )
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1.0])
    cb.set_ticklabels(["0", "0.5", "1"])
    cb.ax.tick_params(length=0, labelsize=9.8, colors=TEXT, pad=2)
    cb.outline.set_visible(False)

    ax.text(
        0.73,
        -0.069,
        "score",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=10.0,
        color=MUTED,
    )


def plot_D_scatter(ax, det, clu, method_order):
    """
    Joint detection-partition landscape.

    x = rare-cell detection F1
    y = BPMS

    Only genuine clustering-capable methods are included.

    No composite-score background is drawn: the panel shows the
    two metrics directly and does not introduce an additional
    unreported weighting between them.
    """

    det_ds = (
        det.groupby(
            [
                "scenario",
                "dataset",
                "method",
            ],
            as_index=False,
        )
        .agg(
            Rare_F1=(
                "F1",
                "mean",
            )
        )
    )

    clu_ds = (
        clu.groupby(
            [
                "scenario",
                "dataset",
                "method",
            ],
            as_index=False,
        )
        .agg(
            BPMS=(
                "BPMS",
                "mean",
            )
        )
    )

    joined = det_ds.merge(
        clu_ds,
        on=[
            "scenario",
            "dataset",
            "method",
        ],
        how="inner",
        validate="one_to_one",
    )

    score = (
        joined.groupby(
            "method",
            as_index=False,
        )
        .agg(
            Rare_F1=(
                "Rare_F1",
                "mean",
            ),
            BPMS=(
                "BPMS",
                "mean",
            ),
            sem_Rare_F1=(
                "Rare_F1",
                sem,
            ),
            sem_BPMS=(
                "BPMS",
                sem,
            ),
        )
    )

    scen = (
        joined.groupby(
            [
                "scenario",
                "method",
            ],
            as_index=False,
        )
        .agg(
            Rare_F1=(
                "Rare_F1",
                "mean",
            ),
            BPMS=(
                "BPMS",
                "mean",
            ),
        )
    )

    # --------------------------------------------------------
    # Scenario-level points
    # --------------------------------------------------------
    for method in method_order:

        sub = scen[
            scen["method"]
            == method
        ]

        if sub.empty:
            continue

        ax.scatter(
            sub["Rare_F1"],
            sub["BPMS"],
            s=95 if method == "CREST" else 62,
            color=METHOD_COLORS[method],
            alpha=0.64 if method == "CREST" else 0.46,
            edgecolor="white",
            linewidth=0.55,
            zorder=2,
        )

    # --------------------------------------------------------
    # Overall means ± SEM
    # --------------------------------------------------------
    for method in method_order:

        sub = score[
            score["method"]
            == method
        ]

        if sub.empty:
            continue

        row = sub.iloc[0]

        ax.errorbar(
            row["Rare_F1"],
            row["BPMS"],
            xerr=row["sem_Rare_F1"],
            yerr=row["sem_BPMS"],
            fmt="none",
            ecolor="#333333",
            elinewidth=1.45 if method == "CREST" else 1.05,
            capsize=3.1,
            capthick=1.15,
            alpha=0.95,
            zorder=3,
        )

        ax.scatter(
            row["Rare_F1"],
            row["BPMS"],
            s=420 if method == "CREST" else 230,
            color=METHOD_COLORS[method],
            edgecolor="white",
            linewidth=1.65 if method == "CREST" else 1.15,
            zorder=4,
        )

    # --------------------------------------------------------
    # Axis
    # --------------------------------------------------------
    ax.set_xlim(
        0,
        1.02,
    )

    ax.set_ylim(
        0,
        1.02,
    )

    ax.set_xticks(
        [0, 0.5, 1.0]
    )

    ax.set_yticks(
        [0, 0.5, 1.0]
    )

    ax.set_xticklabels(
        ["0", "0.5", "1"],
        fontsize=12.0,
    )

    ax.set_yticklabels(
        ["0", "0.5", "1"],
        fontsize=12.0,
    )

    ax.set_xlabel(
        "Rare-cell F$_1$",
        fontsize=16.2,
        color=TEXT,
        labelpad=8,
    )

    ax.set_ylabel(
        "BPMS",
        fontsize=16.2,
        color=TEXT,
        labelpad=9,
    )

    clean_axis(ax)

    # Light reference guides only.
    ax.grid(
        color="#EAEAEA",
        linewidth=0.8,
        alpha=0.70,
        zorder=0,
    )


# ============================================================
# Main
# ============================================================
def main():
    (
        det,
        clu,
        per,
        method_order,
        cluster_method_order,
    ) = load_data()

    print("\nDetection method order:")
    for i, m in enumerate(method_order, 1):
        f1 = det[
            (det["scenario"] == "Sim2-PBMC-1")
            &
            (det["method"] == m)
        ]["F1"].mean()

        print(
            f"{i:02d}. "
            f"{m:<12} "
            f"Sim-PBMC-1 F1={f1:.4f}"
        )

    print("\nClustering method order:")
    for i, m in enumerate(cluster_method_order, 1):
        print(f"{i:02d}. {m}")

    print("\nFigure 2D overall clustering summary:")
    cluster_summary = (
        clu.groupby(
            "method"
        )[CLUSTER_METRICS]
        .mean()
        .reindex(
            cluster_method_order
        )
    )

    print(
        cluster_summary
        .round(4)
        .to_string()
    )

    print(
        "\nBPMS source:"
    )
    print(BPMS_FILE)

    fig = plt.figure(figsize=(25.8, 19.6), facecolor=BG)

    outer = fig.add_gridspec(
        nrows=3,
        ncols=1,
        height_ratios=[5.95, 5.20, 4.85],
        left=0.046,
        right=0.990,
        top=0.965,
        bottom=0.050,
        hspace=0.255,
    )

    # A
    plot_A(
        fig,
        outer[0],
        det,
        method_order,
    )

    panel_label_slot(
        fig,
        outer[0],
        "a",
    )

    # B + C
    gsBC = GridSpecFromSubplotSpec(
        1,
        6,
        subplot_spec=outer[1],
        width_ratios=[2.75, 0.07, 1.23, 1.23, 1.23, 1.23],
        wspace=0.115,
    )

    axB = fig.add_subplot(
        gsBC[0, 0]
    )

    plot_B(
        axB,
        per,
        method_order,
    )

    panel_label_slot(
        fig,
        gsBC[0, 0],
        "b",
    )

    ax_sp = fig.add_subplot(
        gsBC[0, 1]
    )
    ax_sp.axis("off")

    metric_axes = []
    for i, metric in enumerate(CLASS_METRICS):
        ax = fig.add_subplot(gsBC[0, i + 2])
        plot_C_metric(ax, metric, det, method_order, show_names=(i == 0))
        metric_axes.append(ax)

    panel_label_slot(
        fig,
        gsBC[0, 2:6],
        "c",
    )

    # D
    gsD = GridSpecFromSubplotSpec(
        1,
        6,
        subplot_spec=outer[2],
        width_ratios=[
            2.75,
            0.07,
            1.23,
            1.23,
            1.23,
            1.23,
        ],
        wspace=0.115,
    )

    # Left block aligns exactly with B.
    axD1 = fig.add_subplot(
        gsD[0, 0]
    )

    # Identical narrow separator.
    ax_sp_D = fig.add_subplot(
        gsD[0, 1]
    )
    ax_sp_D.axis("off")

    # Right block aligns exactly with the full C block.
    axD2 = fig.add_subplot(
        gsD[0, 2:6]
    )

    plot_D_heatmap(
        axD1,
        clu,
        cluster_method_order,
    )

    plot_D_scatter(
        axD2,
        det,
        clu,
        cluster_method_order,
    )

    panel_label_slot(
        fig,
        outer[2],
        "d",
    )

    fig.savefig(PDF, dpi=500, bbox_inches="tight", facecolor=BG)
    fig.savefig(PNG, dpi=500, bbox_inches="tight", facecolor=BG)
    fig.savefig(SVG, dpi=500, bbox_inches="tight", facecolor=BG)

    plt.close(fig)

    print("\nSaved:")
    print(PDF)
    print(PNG)
    print(SVG)


if __name__ == "__main__":
    main()

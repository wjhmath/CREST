#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    homogeneity_completeness_v_measure,
)

BASE = Path("/home/liyang/BioJiaheWang/RARECELL")
TASK_FILE = BASE / "scRareCell/paper_figures/Figure2_simulation/tables/simulated2_68k_v7_noCIARA_tasks.tsv"
OUT_TABLE_DIR = BASE / "scRareCell/paper_figures/Figure2_simulation/tables"

METHOD_ORDER = [
    "scRareCell", "aKNNO", "scCAD", "GiniClust3", "EDGE",
    "CellSIUS", "RaceID3", "SCA", "GapClust", "FiRE"
]

METRICS = [
    "ACC", "CAA", "NMI", "ARI", "AMI",
    "Purity", "Entropy", "Homogeneity", "Completeness", "V_measure",
    "n_cells", "n_true_classes", "n_pred_clusters"
]


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_prediction(outdir):
    outdir = Path(outdir)
    result_csv = outdir / "result.csv"
    if not result_csv.exists():
        raise FileNotFoundError(f"missing result.csv: {result_csv}")

    r = pd.read_csv(result_csv)

    if "cell_id" not in r.columns:
        r["cell_id"] = [f"cell_{i}" for i in range(len(r))]

    cluster_col = pick_col(
        r,
        [
            "predicted_label",
            "predicted_cluster",
            "pred_cluster",
            "cluster",
            "cluster_id",
            "label",
            "pred_label",
            "y_pred",
        ],
    )

    if cluster_col is None:
        pred_npy = outdir / "predictions.npy"
        if pred_npy.exists():
            pred = np.load(pred_npy)
            if len(pred) != len(r):
                raise ValueError(f"predictions.npy length mismatch: {pred_npy}")
            r["predicted_label"] = pred
            cluster_col = "predicted_label"
        else:
            raise ValueError(
                f"No clustering column found in {result_csv}. "
                f"columns={r.columns.tolist()}"
            )

    pred = r[["cell_id", cluster_col]].copy()
    pred.columns = ["cell_id", "predicted_label"]
    pred["cell_id"] = pred["cell_id"].astype(str)
    pred["predicted_label"] = pred["predicted_label"].astype(str)

    return pred


def load_labels(label_file):
    l = pd.read_csv(label_file)

    if "cell_id" not in l.columns:
        l["cell_id"] = [f"cell_{i}" for i in range(len(l))]

    true_col = pick_col(l, ["true_label", "cell_type", "label", "celltype", "type"])
    if true_col is None:
        raise ValueError(f"No true label column found in {label_file}. columns={l.columns.tolist()}")

    lab = l[["cell_id", true_col]].copy()
    lab.columns = ["cell_id", "true_label"]
    lab["cell_id"] = lab["cell_id"].astype(str)
    lab["true_label"] = lab["true_label"].astype(str)

    return lab


def contingency(true, pred):
    return pd.crosstab(pd.Series(true, name="true"), pd.Series(pred, name="pred"))


def clustering_acc_caa(true, pred):
    """
    ACC: standard clustering accuracy after Hungarian matching.
    CAA: class-averaged accuracy after the same Hungarian matching.

    CAA = mean_k correct_k / n_k
    """
    tab = contingency(true, pred)
    mat = tab.to_numpy()

    if mat.size == 0:
        return np.nan, np.nan

    cost = mat.max() - mat
    row_ind, col_ind = linear_sum_assignment(cost)

    true_labels = list(tab.index)
    pred_labels = list(tab.columns)

    pred_to_true = {}
    for r, c in zip(row_ind, col_ind):
        pred_to_true[pred_labels[c]] = true_labels[r]

    mapped = np.array([pred_to_true.get(p, "__unmatched__") for p in pred], dtype=object)
    true = np.array(true, dtype=object)

    correct = mapped == true
    acc = float(np.mean(correct))

    per_class_acc = []
    for cls in true_labels:
        mask = true == cls
        if mask.sum() == 0:
            continue
        per_class_acc.append(float(np.mean(correct[mask])))

    caa = float(np.mean(per_class_acc)) if per_class_acc else np.nan
    return acc, caa


def purity_score(true, pred):
    tab = contingency(true, pred)
    if tab.shape[0] == 0:
        return np.nan
    return float(tab.max(axis=0).sum() / tab.values.sum())


def entropy_score(true, pred):
    """
    Normalized weighted cluster entropy.
    Lower is better.
    0 means each predicted cluster contains one true type.
    """
    tab = contingency(true, pred)
    n = tab.values.sum()
    k = tab.shape[0]
    if n == 0 or k <= 1:
        return 0.0

    total = 0.0
    for col in tab.columns:
        counts = tab[col].values.astype(float)
        s = counts.sum()
        if s == 0:
            continue
        p = counts[counts > 0] / s
        ent = -np.sum(p * np.log(p))
        total += (s / n) * ent

    return float(total / np.log(k))


def compute_metrics(pred_df, lab_df):
    df = lab_df.merge(pred_df, on="cell_id", how="inner")
    if df.empty:
        raise ValueError("No overlapping cell_id between prediction and label.")

    true = df["true_label"].astype(str).values
    pred = df["predicted_label"].astype(str).values

    acc, caa = clustering_acc_caa(true, pred)
    h, c, v = homogeneity_completeness_v_measure(true, pred)

    out = {
        "n_cells": int(len(df)),
        "n_true_classes": int(len(np.unique(true))),
        "n_pred_clusters": int(len(np.unique(pred))),
        "ACC": round(acc, 6),
        "CAA": round(caa, 6),
        "NMI": round(float(normalized_mutual_info_score(true, pred)), 6),
        "ARI": round(float(adjusted_rand_score(true, pred)), 6),
        "AMI": round(float(adjusted_mutual_info_score(true, pred)), 6),
        "Purity": round(purity_score(true, pred), 6),
        "Entropy": round(entropy_score(true, pred), 6),
        "Homogeneity": round(float(h), 6),
        "Completeness": round(float(c), 6),
        "V_measure": round(float(v), 6),
        "status": "OK",
    }
    return out


def main():
    rows = []
    errors = []

    with open(TASK_FILE) as f:
        task_lines = [x.rstrip("\n").split("\t") for x in f if x.strip()]

    for task_id, parts in enumerate(task_lines, start=1):
        method, scenario, dataset, h5ad, label, rdir, outdir = parts
        if method not in METHOD_ORDER:
            continue

        outdir = Path(outdir)
        out_json = outdir / "clustering_metrics.json"

        row = {
            "task_id": task_id,
            "method": method,
            "scenario": scenario,
            "dataset": dataset,
            "outdir": str(outdir),
        }

        try:
            pred_df = load_prediction(outdir)
            lab_df = load_labels(label)
            metrics = compute_metrics(pred_df, lab_df)

            outdir.mkdir(parents=True, exist_ok=True)
            with open(out_json, "w") as fw:
                json.dump(metrics, fw, indent=2)

            row.update(metrics)

        except Exception as e:
            row.update({m: np.nan for m in METRICS})
            row["status"] = "FAIL"
            row["error"] = str(e)
            errors.append(row.copy())

        rows.append(row)

    df = pd.DataFrame(rows)

    long_csv = OUT_TABLE_DIR / "simulated2_68k_v7_clustering_metrics_long_with_CAA.csv"
    overall_csv = OUT_TABLE_DIR / "simulated2_68k_v7_clustering_metrics_overall_with_CAA.csv"
    scenario_csv = OUT_TABLE_DIR / "simulated2_68k_v7_clustering_metrics_scenario_with_CAA.csv"
    error_csv = OUT_TABLE_DIR / "simulated2_68k_v7_clustering_metrics_errors.csv"

    df.to_csv(long_csv, index=False)

    ok = df[df["status"] == "OK"].copy()

    overall = (
        ok.groupby("method")[METRICS]
        .mean()
        .reindex(METHOD_ORDER)
        .round(4)
    )
    overall.to_csv(overall_csv)

    scenario = (
        ok.groupby(["scenario", "method"])[METRICS]
        .mean()
        .reset_index()
        .round(4)
    )
    scenario.to_csv(scenario_csv, index=False)

    if errors:
        pd.DataFrame(errors).to_csv(error_csv, index=False)

    counts = ok.groupby("method")["dataset"].count().reindex(METHOD_ORDER).fillna(0).astype(int)

    print("\n=== clustering metric count ===")
    print(counts)

    print("\n=== overall clustering metrics ===")
    print(overall[["ACC", "CAA", "NMI", "ARI", "AMI", "Purity", "Entropy"]])

    print("\nSaved:")
    print(long_csv)
    print(overall_csv)
    print(scenario_csv)
    if errors:
        print("\nErrors saved:")
        print(error_csv)


if __name__ == "__main__":
    main()

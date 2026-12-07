#!/usr/bin/env python3
import json
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("/home/liyang/BioJiaheWang/RARECELL")
RESULT = BASE / "benchmark/results/simulated2_68k_v7"
OUT = BASE / "scRareCell/paper_figures/Figure2_simulation/tables"
OUT.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = [
    "scRareCell","aKNNO","scCAD","GiniClust3","EDGE",
    "CellSIUS","RaceID3","SCA","GapClust","FiRE"
]

METRICS = ["F1","Precision","Recall","MCC","G_mean","Kappa","n_pred_rare","time_sec"]

rows = []

for f in sorted(RESULT.glob("*/*/dataset_*/classification_metrics.json")):
    scenario = f.parts[-4]
    method = f.parts[-3]
    dataset = f.parts[-2]

    if method not in METHOD_ORDER:
        continue

    try:
        with open(f) as fh:
            js = json.load(fh)
    except Exception:
        continue

    row = {
        "scenario": scenario,
        "method": method,
        "dataset": dataset,
        "source": str(f)
    }

    for m in METRICS:
        row[m] = js.get(m, np.nan)

    rows.append(row)

df = pd.DataFrame(rows)

df.to_csv(OUT / "simulated2_68k_v7_metrics_long.csv", index=False)

counts = (
    df.groupby(["method","scenario"])["dataset"]
    .nunique()
    .unstack("scenario")
    .reindex(METHOD_ORDER)
    .fillna(0)
    .astype(int)
)

scenario_summary = (
    df.groupby(["scenario","method"])[METRICS]
    .mean()
    .reset_index()
)

overall_summary = (
    df.groupby("method")[METRICS]
    .mean()
    .reindex(METHOD_ORDER)
)

counts.to_csv(OUT / "simulated2_68k_v7_result_counts.csv")
scenario_summary.to_csv(OUT / "simulated2_68k_v7_scenario_summary.csv", index=False)
overall_summary.to_csv(OUT / "simulated2_68k_v7_overall_summary.csv")

print("=== result counts ===")
print(counts)

print("\n=== overall summary ===")
print(overall_summary[["F1","Precision","Recall","MCC","G_mean","Kappa"]].round(4))

print("\nSaved:")
print(OUT / "simulated2_68k_v7_metrics_long.csv")
print(OUT / "simulated2_68k_v7_result_counts.csv")
print(OUT / "simulated2_68k_v7_scenario_summary.csv")
print(OUT / "simulated2_68k_v7_overall_summary.csv")

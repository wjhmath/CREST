"""Inspect saved rare-cell calls and beta-cell groups in human pancreas."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

FIGURE = "F4"
INPUTS = ("cell_coordinates_and_labels.csv.gz",)
TARGETS = ("R3", "R12")
COLORS = ("#0072B2", "#D55E00")


def analyze(tables):
    cells = tables[INPUTS[0]]
    coordinates = cells[["tSNE1", "tSNE2"]]
    beta = cells["reference"].eq("beta")
    rare = cells["is_rare_pred"]
    if cells["cell_id"].isna().any() or cells["cell_id"].duplicated().any():
        raise ValueError("Pancreas cell identifiers must be complete and unique.")
    if not np.isfinite(coordinates.to_numpy()).all() or not rare.isin([0, 1]).all():
        raise ValueError("Expected finite t-SNE coordinates and binary rare-cell calls.")

    r3, r12 = (cells["alias"].eq(group) for group in TARGETS)
    selections = {
        "All cells": pd.Series(True, index=cells.index),
        "R3": r3,
        "R12": r12,
        "Other cells": ~(r3 | r12),
    }
    summary = pd.DataFrame([
        (name, int(mask.sum()), int((mask & beta).sum()), int(rare[mask].sum()))
        for name, mask in selections.items()
    ], columns=["group", "cells", "reference_beta_cells", "rare_calls"])
    if summary[["cells", "reference_beta_cells", "rare_calls"]].values.tolist() != [
        [8569, 2525, 3017], [375, 374, 375], [176, 175, 176], [8018, 1976, 2466]
    ]:
        raise ValueError("The pancreas counts differ from the accepted Figure 4 snapshot.")

    fig = Figure(figsize=(9, 4), layout="constrained", dpi=130)
    all_ax, beta_ax = fig.subplots(1, 2, sharex=True, sharey=True)
    all_ax.scatter(coordinates["tSNE1"], coordinates["tSNE2"], s=3, c="#C5CBD3",
                   linewidths=0, label="Other cells")
    all_ax.scatter(coordinates.loc[rare.eq(1), "tSNE1"],
                   coordinates.loc[rare.eq(1), "tSNE2"], s=3, c="#0072B2",
                   linewidths=0, label="Saved rare call")
    other_beta = beta & selections["Other cells"]
    beta_ax.scatter(coordinates.loc[other_beta, "tSNE1"],
                    coordinates.loc[other_beta, "tSNE2"], s=4, c="#C5CBD3",
                    linewidths=0, label="Other beta cells")
    for group, color in zip(TARGETS, COLORS):
        subset = beta & selections[group]
        beta_ax.scatter(coordinates.loc[subset, "tSNE1"], coordinates.loc[subset, "tSNE2"],
                        s=6, c=color, linewidths=0, label=group)
    for ax, title in zip((all_ax, beta_ax), ("All pancreas cells", "Reference beta cells")):
        ax.set(title=title, xlabel="t-SNE 1")
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best", frameon=False, markerscale=2.2)
    all_ax.set_ylabel("t-SNE 2")
    return summary, fig

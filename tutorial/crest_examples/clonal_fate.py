"""Compare saved melanoma clone-recovery effects across six treatments."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

FIGURE = "F8"
INPUTS = ("ALL_SIX_TREATMENT_EFFECTS.csv",)
TREATMENTS = ("Dabrafenib", "Trametinib", "CoCl2", "Acid", "Cisplatin", "Doxorubicin")
GROUPS = {"C11_only": "C11 only", "C12_only": "C12 only", "C11_and_C12": "Both"}
ESTIMATES = ("difference_pp", "bootstrap_low_pp", "bootstrap_high_pp")


def analyze(tables):
    effects = tables[INPUTS[0]].set_index(["group", "metric"])
    ordered = pd.MultiIndex.from_product([GROUPS, TREATMENTS], names=["group", "metric"])
    if not effects.index.is_unique or set(effects.index) != set(ordered):
        raise ValueError("Expected one saved recovery effect per group and treatment.")
    effects = effects.loc[ordered, ESTIMATES]
    if (not np.isfinite(effects.to_numpy()).all() or
            effects["bootstrap_low_pp"].gt(effects["bootstrap_high_pp"]).any()):
        raise ValueError("Saved recovery effects must have finite estimates and ordered bounds.")

    fig = Figure(figsize=(10, 4), layout="constrained", dpi=130)
    axes = fig.subplots(1, len(GROUPS), sharex=True, sharey=True)
    ys = np.arange(len(TREATMENTS))
    for ax, (group, label) in zip(axes, GROUPS.items()):
        estimates = effects.loc[group]
        ax.axvline(0, linestyle="--", color="#777777", linewidth=1)
        ax.hlines(ys, estimates["bootstrap_low_pp"], estimates["bootstrap_high_pp"],
                  color="#0072B2", linewidth=1.8)
        ax.scatter(estimates["difference_pp"], ys, color="#0072B2", s=25, zorder=3)
        ax.set(title=label)
        ax.set_yticks(ys, TREATMENTS)
    axes[0].invert_yaxis()
    fig.supxlabel("Recovery difference versus neither group (percentage points)")
    return effects.reset_index(), fig

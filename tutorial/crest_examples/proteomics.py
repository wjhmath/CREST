"""Visualize saved cluster markers in aorta single-cell proteomics."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import CenteredNorm

FIGURE = "F6"
INPUTS = ("B_ALL_CLUSTER_DOTS.csv",)
MARKERS = ("cluster", "protein", "mean_observed_protein_z", "detection_fraction")


def analyze(tables):
    dots = tables[INPUTS[0]].loc[:, MARKERS].copy()
    cluster_ids = dots["cluster"].astype(str).str.removeprefix("C").astype(int)
    dots["cluster"] = "C" + cluster_ids.astype(str)
    clusters = [f"C{value}" for value in sorted(cluster_ids.unique())]
    proteins = dots["protein"].drop_duplicates().tolist()
    zscore = dots["mean_observed_protein_z"]
    if len(clusters) != 21 or len(proteins) != 20 or len(dots) != 420:
        raise ValueError("Expected 21 clusters by 20 markers in the Figure 6 table.")
    if (dots.duplicated(["cluster", "protein"]).any() or
            np.isinf(zscore).any() or
            not dots["detection_fraction"].between(0, 1).all()):
        raise ValueError("Expected unique cluster-marker pairs and valid saved marker values.")
    summary = (dots.groupby("cluster").agg(
        proteins=("protein", "size"),
        mean_detection_fraction=("detection_fraction", "mean"),
    ).reindex(clusters).reset_index())

    fig = Figure(figsize=(10, 6), layout="constrained", dpi=130)
    ax = fig.subplots()
    xs = dots["protein"].map({value: idx for idx, value in enumerate(proteins)})
    ys = dots["cluster"].map({value: idx for idx, value in enumerate(clusters)})
    visible = zscore.notna() & dots["detection_fraction"].gt(0)
    sizes = 145 * dots.loc[visible, "detection_fraction"]
    artist = ax.scatter(xs[visible], ys[visible], s=sizes, c=zscore[visible], cmap="RdBu_r",
                        norm=CenteredNorm(), linewidths=0)
    ax.set_xticks(range(len(proteins)), proteins, rotation=50, ha="right")
    ax.set_yticks(range(len(clusters)), clusters)
    ax.invert_yaxis()
    ax.set(xlabel="Displayed protein", ylabel="Saved CREST cluster")
    for tick in ax.get_yticklabels():
        if tick.get_text() in ("C15", "C20"):
            tick.set_fontweight("bold")
    fig.colorbar(artist, ax=ax, label="Mean observed protein z-score", shrink=0.75)
    for fraction in (0.1, 0.5, 1):
        ax.scatter([], [], s=145 * fraction, c="#777777", linewidths=0,
                   label=f"{fraction:.0%}")
    ax.legend(title="Detection", frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    return summary, fig

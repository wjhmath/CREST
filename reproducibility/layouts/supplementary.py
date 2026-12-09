"""Reproducible, descriptive supplementary figures from frozen CREST CSVs.

No training, label inference, performance-based filtering, or significance tests.
"""
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

METHODS = ["CREST", "aKNNO", "GiniClust3", "CellSIUS", "EDGE", "RaceID3",
           "SCA", "scCAD", "GapClust", "FiRE", "CIARA"]
CLUSTER_METHODS = ["CREST", "aKNNO", "GiniClust3", "CellSIUS", "EDGE", "RaceID3", "SCA"]
ARMS = ["FULL", "NO_PRUNING", "NO_MIX"]
METRICS7 = ["F1", "MCC", "Precision", "Recall", "NMI", "ARI", "BPMS"]
CREST = "#E64B35"
BLUE = "#4E79A7"
TEAL = "#76B7B2"
INK = "#242424"
GRAY = "#D9DDE1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(inputs, name, columns, key=None):
    path = Path(inputs) / name
    require(path.is_file(), "Missing figure source: " + str(path))
    d = pd.read_csv(path)
    require(set(columns).issubset(d.columns), name + ": missing columns " + str(sorted(set(columns) - set(d.columns))))
    if key:
        require(not d.duplicated(key).any(), name + ": duplicated keys " + str(key))
    return d


def normalize_methods(d):
    d = d.copy()
    d["method"] = d.method.replace({"scRareCell": "CREST"})
    require(set(d.method).issubset(METHODS), "Unexpected methods: " + str(set(d.method) - set(METHODS)))
    return d


def check_values(d, cols, lower=0.0, upper=1.0):
    for c in cols:
        x = pd.to_numeric(d[c], errors="raise")
        require(np.isfinite(x).all(), "Nonfinite values in " + c)
        require(((x >= lower - 1e-9) & (x <= upper + 1e-9)).all(), "Out-of-range values in " + c)


def safe_divide(a, b, default=0.0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out = np.full(np.broadcast(a, b).shape, default, dtype=float)
    np.divide(a, b, out=out, where=b != 0)
    return out


def real_metrics(inputs):
    cols = ["dataset", "method", "state", "known_TP", "known_FP", "known_FN", "known_TN",
            "known_F1", "known_Precision", "known_Recall", "known_FPR"]
    all_rows = normalize_methods(load(inputs, "method_dataset_summary.csv", cols, ["dataset", "method"]))
    require(len(all_rows) == 220 and all_rows.dataset.nunique() == 20, "Expected 20 datasets × 11 methods in real-data summary")
    d = all_rows.loc[all_rows.state.eq("VERIFIED")].copy()
    check_values(d, ["known_F1", "known_Precision", "known_Recall", "known_FPR"])
    a, b, c, e = (d["known_" + x].to_numpy(float) for x in ["TP", "FP", "FN", "TN"])
    require(all(np.isfinite(x).all() and (x >= 0).all() for x in [a, b, c, e]), "Invalid real confusion counts")
    f1 = safe_divide(2 * a, 2 * a + b + c)
    require(np.allclose(f1, d.known_F1, atol=1e-9, rtol=1e-8), "known_F1 does not match annotated-cell confusion counts")
    for k in ["F1", "Precision", "Recall", "FPR"]:
        d[k] = d["known_" + k]
    d["MCC"] = safe_divide(a * e - b * c, np.sqrt((a+b)*(a+c)*(e+b)*(e+c)))
    n = a+b+c+e
    observed = safe_divide(a+e, n)
    expected = safe_divide((a+b)*(a+c)+(c+e)*(b+e), n*n)
    d["Kappa"] = safe_divide(observed-expected, 1-expected, default=np.nan)
    d["G_mean"] = np.sqrt(safe_divide(a, a+c) * safe_divide(e, e+b))
    common = sorted(set.intersection(*(set(d.loc[d.method.eq(m), "dataset"]) for m in METHODS)))
    require(len(common) == 10, "Expected 10 shared datasets for all 11 real-data methods; got " + str(len(common)))
    require(np.isfinite(d.loc[d.dataset.isin(common), ["MCC", "Kappa", "G_mean"]]).all().all(), "Undefined metric on common comparison set")
    return all_rows, d, common


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 10, "axes.titleweight": "normal",
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.7,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "lines.linewidth": 1.4,
    })


def label(ax, letter):
    ax.text(-0.15, 1.055, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


def save(fig, out, stem):
    files = []
    for suffix in ["pdf", "svg", "png"]:
        p = out / "figures" / (stem + "." + suffix)
        kw = {"dpi": 220} if suffix == "png" else {}
        fig.savefig(p, bbox_inches="tight", pad_inches=0.08, **kw)
        files.append(str(p.relative_to(out)))
    plt.close(fig)
    return files


def distribution(ax, d, metric, methods, title, limits=None, xlabel=None):
    # Quantiles describe across-dataset variation, not confidence intervals.
    for i, m in enumerate(methods):
        vals = d.loc[d.method.eq(m), metric].dropna().to_numpy(float)
        require(len(vals) > 0, "No data for " + m + ": " + metric)
        color = CREST if m == "CREST" else BLUE
        q1, med, q3 = np.quantile(vals, [.25, .5, .75])
        offsets = np.linspace(-.16, .16, len(vals))
        # Fixed offsets prevent non-reproducible jitter between builds.
        ax.scatter(vals, i+offsets, s=12, color=color, alpha=.36, linewidth=0, zorder=2)
        ax.plot([q1, q3], [i, i], color=color, lw=3.2, solid_capstyle="round", zorder=3)
        ax.plot(med, i, "o", color=color, mec="white", mew=.6, ms=4.4, zorder=4)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_ylim(len(methods)-.5, -.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", pad=9)
    ax.grid(axis="x", color="#EDEFF1", lw=.5)
    ax.set_axisbelow(True)
    if limits:
        ax.set_xlim(*limits)
    if xlabel:
        ax.set_xlabel(xlabel)


def figure1(inputs, out):
    _, d, common = real_metrics(inputs)
    paired = d.merge(d.loc[d.method.eq("CREST"), ["dataset", "FPR"]].rename(columns={"FPR":"CREST_FPR"}), on="dataset", validate="many_to_one")
    paired = paired.loc[~paired.method.eq("CREST")].copy()
    paired["FPR_difference"] = paired.FPR - paired.CREST_FPR
    d.to_csv(out/"source_data"/"FigS1_real_metrics_all_available.csv", index=False)
    d.loc[d.dataset.isin(common)].to_csv(out/"source_data"/"FigS1_real_common10.csv", index=False)
    paired.to_csv(out/"source_data"/"FigS1_paired_FPR.csv", index=False)
    cluster = normalize_methods(load(inputs, "Fig._3a_BPMS.csv", ["method", "dataset", "BPMS", "n_pred_clusters", "n_true_classes"], ["dataset", "method"]))
    require(len(cluster) == 70 and set(cluster.method) == set(CLUSTER_METHODS), "Expected 10 datasets × 7 frozen clustering methods")
    require(cluster.groupby("dataset").method.nunique().eq(7).all(), "Incomplete clustering comparison")
    require(cluster.groupby("dataset").n_true_classes.nunique().eq(1).all(), "Inconsistent reference class count")
    check_values(cluster, ["BPMS"])
    cluster["absolute_cluster_count_error"] = abs(cluster.n_pred_clusters-cluster.n_true_classes)
    cluster.to_csv(out/"source_data"/"FigS1_cluster_comparison.csv", index=False)
    fig = plt.figure(figsize=(10.8, 10.7))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.02], hspace=.49, wspace=1.05)
    axes = [fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:]),
            fig.add_subplot(grid[1, :2]), fig.add_subplot(grid[1, 2:])]
    for ax, metric, title, letter in zip(axes, ["F1", "MCC", "Kappa", "G_mean"], ["F1", "MCC", "Cohen’s κ", "G-mean"], "abcd"):
        distribution(ax, d.loc[d.dataset.isin(common)], metric, METHODS, title,
                     limits=(-.1, 1.02) if metric in ["MCC", "Kappa"] else (0, 1.02))
        label(ax, letter)
    # Three lower panels have their own widths for long FPR labels.
    bottom = grid[2, :].subgridspec(1, 3, width_ratios=[1.30, 1, 1], wspace=.72)
    ax = fig.add_subplot(bottom[0])
    comps = METHODS[1:]
    distribution(ax, paired, "FPR_difference", comps, "Common-cell false positives")
    ax.set_yticklabels([m + " (" + str(paired.loc[paired.method.eq(m), "dataset"].nunique()) + ")" for m in comps])
    ax.set_xlabel("FPR: comparator − CREST")
    ax.axvline(0, color="#707070", lw=.8, ls="--", zorder=1)
    label(ax, "e")
    ax = fig.add_subplot(bottom[1])
    distribution(ax, cluster, "BPMS", CLUSTER_METHODS, "Partition agreement", limits=(0, 1.02), xlabel="BPMS")
    label(ax, "f")
    ax = fig.add_subplot(bottom[2])
    distribution(ax, cluster, "absolute_cluster_count_error", CLUSTER_METHODS, "Partition size", xlabel="|Predicted − reference| clusters")
    ax.set_xlim(left=0)
    label(ax, "g")
    files = save(fig, out, "FigS1_real_benchmark")
    caption = ("a–d, Annotated-cell detection scores for the 10 datasets shared by all 11 methods. "
               "e, Paired common-cell false-positive-rate differences across each comparator’s available datasets; parentheses give paired dataset counts. "
               "f,g, BPMS and absolute cluster-count deviation for the frozen seven-method, ten-dataset partition comparison. "
               "Points are datasets; thick lines and central points denote interquartile ranges and medians. "
               "Unavailable frozen results remain NA in the complete 20-dataset source table.")
    return {"number":1, "title":"Real-data detection and partition recovery", "files":files, "caption":caption}


def figure2(inputs, out):
    idx = load(inputs, "atlas_page_index.csv", ["page", "type_id", "dataset", "true_label"], ["type_id"])
    cat = load(inputs, "type_catalog.csv", ["type_id", "dataset", "true_label", "n_true", "prevalence"], ["type_id"])
    mat = load(inputs, "atlas_recall_matrix.csv", ["type_id", "scRareCell"] + METHODS[1:], ["type_id"])
    mat = mat.rename(columns={"scRareCell":"CREST"})
    meta = load(inputs, "ST02_real_datasets.csv", ["dataset", "label"], ["dataset"])
    names = dict(zip(meta.dataset, meta.label))
    require(len(cat) == len(idx) == len(mat) == 347, "Expected 347 annotated rare reference groups in atlas")
    require(set(idx.type_id) == set(cat.type_id) == set(mat.type_id), "Atlas type IDs do not align exactly")
    require(set(idx.page) == set(range(1, 8)), "Expected seven atlas pages")
    d = idx.merge(cat[["type_id", "n_true", "prevalence"]], on="type_id", validate="one_to_one").merge(mat, on="type_id", validate="one_to_one", sort=False)
    values = d[METHODS].to_numpy(float)
    require(((values[np.isfinite(values)] >= 0) & (values[np.isfinite(values)] <= 1)).all(), "Atlas values outside [0,1]")
    d.to_csv(out/"source_data"/"FigS2_rare_type_recall.csv", index=False)
    cmap = LinearSegmentedColormap.from_list("crest_recall", ["#FCFCFD", "#BCD0E3", BLUE, "#204F7A"])
    cmap.set_bad("#D8D8D8")
    p = out/"figures"/"FigS2_rare_type_atlas.pdf"
    preview = []
    with PdfPages(p) as pdf:
        for page, g in d.groupby("page", sort=True):
            g = g.reset_index(drop=True)
            fig, ax = plt.subplots(figsize=(8.3, 11.7))
            fig.subplots_adjust(left=.42, right=.91, top=.90, bottom=.075)
            im = ax.pcolormesh(np.arange(len(METHODS)+1)-.5, np.arange(len(g)+1)-.5,
                               np.ma.masked_invalid(g[METHODS].to_numpy(float)),
                               cmap=cmap, vmin=0, vmax=1, shading="flat", rasterized=False,
                               linewidth=0, antialiased=False)
            ax.set_xlim(-.5,len(METHODS)-.5)
            ax.set_ylim(len(g)-.5,-.5)
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels(METHODS, rotation=55, ha="left", rotation_mode="anchor", fontsize=8)
            ax.xaxis.tick_top()
            ax.tick_params(axis="both", length=0)
            labels = [names.get(str(row.dataset), str(row.dataset)) + " · " + str(row.true_label) for row in g.itertuples()]
            ax.set_yticks(range(len(g)))
            ax.set_yticklabels(labels, fontsize=6.8 if len(g)>55 else 7.4)
            for y in range(1, len(g)):
                if g.dataset.iloc[y] != g.dataset.iloc[y-1]:
                    ax.axhline(y-.5, color="white", lw=1.2)
            for spine in ax.spines.values():
                spine.set_visible(False)
            cax = fig.add_axes([.42, .035, .30, .010])
            cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, .5, 1])
            cb.set_label("Recall", labelpad=1, fontsize=8)
            cb.ax.tick_params(labelsize=7, length=2)
            ax.legend(handles=[Patch(facecolor="#D8D8D8", label="Not available")], loc="lower right", bbox_to_anchor=(1.02, -.064), fontsize=7, handlelength=1, borderaxespad=0)
            fig.text(.42, .975, "Rare-type recovery", ha="left", fontsize=11)
            fig.text(.91, .975, str(int(page)) + " / 7", ha="right", fontsize=8, color="#606060")
            pdf.savefig(fig)
            png = out/"figures"/("FigS2_rare_type_atlas_page" + str(int(page)) + ".png")
            fig.savefig(png, dpi=160)
            preview.append(str(png.relative_to(out)))
            plt.close(fig)
    return {"number":2, "title":"Rare-type recovery across 20 real datasets", "files":[str(p.relative_to(out))]+preview,
            "caption":"Recall for 347 annotated rare reference groups across 20 datasets. Each row is a within-dataset reference group; gray cells indicate unavailable frozen method predictions, not zero recall. Rare groups comprise less than 5% of all input cells; unassigned labels are excluded from the reference-group list."}


def matched_means(inputs, out):
    metrics = ["macro_type_f1", "F1", "Precision", "Recall", "MCC", "TP", "FP", "FN", "TN", "NMI", "ARI"]
    d = load(inputs, "scores_by_seed.csv", ["dataset", "seed", "method", "resolution"] + metrics, ["dataset", "seed", "method", "resolution"])
    require(len(d) == 270 and set(d.method) == {"CREST", "Leiden"}, "Expected 270 CREST/Leiden scored records")
    base = d.loc[d.method.eq("CREST")].copy()
    leiden = d.loc[d.method.eq("Leiden")].copy()
    require(len(base) == 30 and base.dataset.nunique() == 10, "Expected 30 CREST inputs on 10 datasets")
    require(set(base.seed) == {42,43,44} and base.groupby("dataset").seed.nunique().eq(3).all(), "Incomplete CREST seeds")
    res = [.1,.2,.3,.5,.8,1.,1.5,2.]
    require(np.allclose(sorted(leiden.resolution.unique()), res), "Leiden resolution grid differs from frozen eight-level design")
    base_keys = set(zip(base.dataset, base.seed))
    for _, g in leiden.groupby("resolution"):
        require(set(zip(g.dataset, g.seed)) == base_keys, "Unmatched CREST/Leiden input pairs")
    check_values(d, ["F1", "Precision", "Recall", "NMI", "macro_type_f1"])
    check_values(d, ["MCC", "ARI"], lower=-1)
    require(np.isfinite(d[["TP","FP","FN","TN"]]).all().all() and (d[["TP","FP","FN","TN"]] >= 0).all().all(), "Invalid matched-input confusion counts")
    d.to_csv(out/"source_data"/"FigS3_scores_by_seed_all_metrics.csv", index=False)
    bydata = d.groupby(["dataset", "method", "resolution"], dropna=False)[metrics].mean().reset_index()
    bydata.to_csv(out/"source_data"/"FigS3_means_by_dataset_all_metrics.csv", index=False)
    means = bydata.groupby(["method", "resolution"], dropna=False)[metrics].mean().reset_index()
    means.to_csv(out/"source_data"/"FigS3_dataset_equal_means_all_metrics.csv", index=False)
    return means


def figure3(inputs, out):
    means = matched_means(inputs, out)
    crest = means.loc[means.method.eq("CREST")].iloc[0]
    leiden = means.loc[means.method.eq("Leiden")].sort_values("resolution")
    fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.9))
    fig.subplots_adjust(left=.07, right=.98, bottom=.10, top=.88, wspace=.32, hspace=.43)
    for ax, metric, letter in zip(axes.flat, ["F1", "Precision", "MCC", "FP", "NMI", "ARI"], "abcdef"):
        scale = .001 if metric == "FP" else 1
        ax.plot(leiden.resolution, leiden[metric]*scale, color=BLUE, marker="o", mfc="white", ms=4.2, mew=1.1)
        ax.axhline(crest[metric]*scale, color=CREST, ls="--", lw=1.5)
        ax.axvline(.5, color="#AEB3B9", ls=":", lw=1)
        ax.set_xlabel("Leiden resolution")
        ax.set_ylabel("False positives (×10³)" if metric == "FP" else metric)
        ax.set_xticks([.1,.5,1,1.5,2])
        ax.set_xticklabels(["0.1","0.5","1","1.5","2"])
        ax.set_xlim(.04, 2.06)
        if metric != "FP":
            ax.set_ylim(min(0,float(leiden[metric].min()),float(crest[metric])), 1)
        else:
            ax.set_ylim(bottom=0)
        label(ax, letter)
    handles=[Line2D([], [], color=CREST, ls="--", label="CREST"),
             Line2D([], [], color=BLUE, marker="o", mfc="white", label="Single-resolution Leiden"),
             Line2D([], [], color="#AEB3B9", ls=":", label="Default resolution")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53,1), ncol=3, fontsize=9)
    files = save(fig, out, "FigS3_matched_input")
    return {"number":3, "title":"Matched-input Leiden resolution sensitivity", "files":files,
            "caption":"CREST and single-resolution Leiden use the same frozen fused embeddings for 10 datasets and three computational seeds (30 paired inputs). The eight Leiden settings and CREST produce 270 scored records; curves average seeds within each dataset and then weight datasets equally. Dotted lines mark resolution 0.5. Complete scores, including recall and rare-type recovery, accompany the figure."}


def ablation_means(inputs, out):
    d = load(inputs, "ALL_METRICS.csv", ["dataset", "display", "seed", "arm"] + METRICS7, ["dataset", "seed", "arm"])
    require(len(d) == 45 and d.dataset.nunique() == 5 and set(d.arm) == set(ARMS), "Expected five datasets × three seeds × three ablation arms")
    for name, g in d.groupby("dataset"):
        require(set(zip(g.seed, g.arm)) == {(s,a) for s in [42,43,44] for a in ARMS}, "Incomplete ablation pairs for " + str(name))
    check_values(d, ["F1", "Precision", "Recall", "NMI", "BPMS"])
    check_values(d, ["MCC", "ARI"], lower=-1)
    d.to_csv(out/"source_data"/"FigS4_scores_by_seed_all7.csv", index=False)
    bydata=d.groupby(["dataset", "display", "arm"])[METRICS7].mean().reset_index()
    bydata.to_csv(out/"source_data"/"FigS4_dataset_means_all7.csv", index=False)
    means=bydata.groupby("arm")[METRICS7].mean().reindex(ARMS)
    means.to_csv(out/"source_data"/"FigS4_dataset_equal_means_all7.csv")
    changes=[]
    for name, g in bydata.groupby(["dataset", "display"]):
        g=g.set_index("arm")
        for arm in ARMS[1:]:
            record={"dataset":name[0], "display":name[1], "removed":arm}
            record.update({m:float(g.loc["FULL",m]-g.loc[arm,m]) for m in METRICS7})
            changes.append(record)
    delta=pd.DataFrame(changes)
    delta.to_csv(out/"source_data"/"FigS4_dataset_differences_all7.csv", index=False)
    delta.groupby("removed")[METRICS7].mean().to_csv(out/"source_data"/"FigS4_dataset_equal_differences_all7.csv")
    confirm=d.loc[d.seed.isin([43,44])].groupby(["dataset", "arm"])[METRICS7].mean().groupby("arm").mean().reindex(ARMS)
    confirm.to_csv(out/"source_data"/"FigS4_seeds43_44_dataset_equal_means_all7.csv")
    pd.DataFrame({arm:confirm.loc["FULL"]-confirm.loc[arm] for arm in ARMS[1:]}).T.rename_axis("removed").to_csv(out/"source_data"/"FigS4_seeds43_44_differences_all7.csv")
    return means,delta


def figure4(inputs, out):
    means,delta=ablation_means(inputs,out)
    core=["F1", "MCC", "Precision", "NMI", "ARI"]
    labels={"NO_PRUNING":"w/o weight pruning", "NO_MIX":"w/o random-group mixing"}
    colors={"NO_PRUNING":BLUE, "NO_MIX":TEAL}
    fig=plt.figure(figsize=(10.2,6.6))
    gs=fig.add_gridspec(2,2,height_ratios=[1.05,1],hspace=.55,wspace=.43)
    fig.subplots_adjust(top=.88,left=.12,right=.98,bottom=.10)
    ax=fig.add_subplot(gs[0,:])
    for off,arm in zip([-.18,.18],ARMS[1:]):
        vals=(means.loc["FULL",core]-means.loc[arm,core])*100
        ax.bar(np.arange(5)+off,vals.to_numpy(float),width=.32,color=colors[arm],label=labels[arm])
    ax.axhline(0,color=INK,lw=.7)
    ax.set_xticks(range(5));ax.set_xticklabels(core)
    ax.set_ylabel("Score difference (×100)")
    ax.set_title("Dataset-equal mean",loc="left",pad=9)
    ax.margins(y=.17)
    label(ax,"a")
    handles=[Patch(facecolor=colors[a],label=labels[a]) for a in ARMS[1:]]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.54,1),ncol=2,fontsize=9)
    order=["GSE63473_Retina","GSE103354","PBMC3k","GSE67835","GSE103322"]
    require(set(delta.dataset)==set(order),"Ablation dataset identities differ from the frozen five-dataset design")
    displays=delta.drop_duplicates("dataset").set_index("dataset").display.to_dict()
    for cell,metric,letter in [(gs[1,0],"F1","b"),(gs[1,1],"Precision","c")]:
        ax=fig.add_subplot(cell)
        for off,arm in zip([-.11,.11],ARMS[1:]):
            g=delta.loc[delta.removed.eq(arm)].set_index("dataset").reindex(order)
            ax.scatter(g[metric]*100,np.arange(5)+off,s=35,color=colors[arm],edgecolor="white",linewidth=.5,zorder=3)
        ax.axvline(0,color="#7A7A7A",lw=.8,ls="--")
        ax.set_yticks(range(5));ax.set_yticklabels([displays[x] for x in order])
        ax.set_ylim(4.5,-.5);ax.tick_params(axis="y",length=0);ax.spines["left"].set_visible(False)
        ax.set_xlabel("FULL − ablation (×100)")
        ax.set_title(metric,loc="left",pad=9)
        ax.margins(x=.18)
        label(ax,letter)
    files=save(fig,out,"FigS4_ablation")
    return {"number":4, "title":"Weight-pruning and random-group-mixing ablation", "files":files,
            "caption":"a, Dataset-equal score differences between full CREST and each ablation. b,c, F1 and precision differences for all five datasets, averaged over seeds 42–44; positive values favor full CREST. The five datasets were selected during exploratory screening, and seeds are computational repeats. All seven metrics and seeds 43–44 summaries are included in the source data; the figure is descriptive."}


def build_figures(inputs, out):
    inputs,out=Path(inputs),Path(out)
    (out/"figures").mkdir(parents=True,exist_ok=True)
    (out/"source_data").mkdir(parents=True,exist_ok=True)
    style()
    records=[]
    for fn in [figure1,figure2,figure3,figure4]:
        print("Rendering " + fn.__name__ + " ...",flush=True)
        records.append(fn(inputs,out))
    (out/"figures"/"captions.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return records

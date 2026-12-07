"""Exact cell-ID metrics and paired reporting for the real-data ablation."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, matthews_corrcoef, normalized_mutual_info_score


METRICS = ("F1", "MCC", "Precision", "Recall", "NMI", "ARI", "BPMS")
COUNTS = ("TP", "FP", "FN", "TN")
ARMS = (
    "FULL", "NO_PRUNING", "CONMIX30", "CONMIX60", "NO_MIX", "MIX_REPLAY",
    "SDCLR_ONLY", "C5_FIXED", "CL_ONLY", "PCA_ONLY", "T5_SINGLE",
)
# Each contrast is a dedicated reference minus a variant.
CONTRASTS = (
    ("PRUNING", "FULL", "NO_PRUNING", "Magnitude pruning"),
    ("SDCLR_WARMUP", "MIX_REPLAY", "CONMIX30", "SDCLR warmup"),
    ("SDCLR_WARMUP_BUDGET", "MIX_REPLAY", "CONMIX60", "SDCLR warmup (60-epoch control)"),
    ("CONMIX_MIXING", "MIX_REPLAY", "NO_MIX", "ConMix group mixing"),
    ("CONMIX_STAGE", "MIX_REPLAY", "SDCLR_ONLY", "ConMix second stage"),
    ("C5_ADAPTIVE", "FULL", "C5_FIXED", "C5 adaptive dimensions"),
    ("PCA_BRANCH", "C5_FIXED", "CL_ONLY", "PCA branch"),
    ("CL_BRANCH", "C5_FIXED", "PCA_ONLY", "Contrastive branch"),
    ("T5_CONSENSUS", "FULL", "T5_SINGLE", "T5 ensemble inference"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def flags(series):
    values = series.str.strip().str.lower().map({
        "0": 0, "1": 1, "0.0": 0, "1.0": 1, "false": 0, "true": 1,
    })
    require(values.notna().all(), f"Invalid binary values in {series.name}")
    return values.to_numpy(dtype=bool)


def ids(series):
    index = pd.Index(series)
    valid = index.is_unique and not index.hasnans and (index.str.strip() != "").all()
    return index, valid


def score(prediction, truth):
    """Align predictions to frozen reference rows by exact cell identifiers."""
    ref = pd.read_csv(truth, dtype=str, keep_default_na=False)
    pred = pd.read_csv(prediction, dtype=str, keep_default_na=False)
    require(len(ref) == len(pred) and len(ref) > 0, f"Unequal cell counts: {prediction}")
    require({"true_label", "is_rare"} <= set(ref), f"Missing frozen reference fields: {truth}")
    require({"cell_id_obs", "is_rare_pred"} <= set(pred), f"Missing prediction fields: {prediction}")

    observed, valid = ids(pred["cell_id_obs"])
    require(valid, f"Duplicate or empty observation identifiers: {prediction}")
    alignments = []
    for column in ("cell_id", "cell_id_alt"):
        if column in ref:
            reference, valid = ids(ref[column])
            if valid:
                positions = observed.get_indexer(reference)
                if (positions >= 0).all():
                    alignments.append(positions)
    require(alignments, f"Frozen reference has no exact observation-ID match: {prediction}")
    require(all(np.array_equal(alignments[0], item) for item in alignments),
            f"Conflicting frozen reference ID mappings: {prediction}")

    pred = pred.iloc[alignments[0]].reset_index(drop=True)
    y, z = flags(ref["is_rare"]), flags(pred["is_rare_pred"])
    require(y.any() and not y.all(), f"Reference lacks both rare and common cells: {truth}")
    t = ref["true_label"]
    require(not t.str.strip().str.lower().isin({"", "nan", "none", "unknown", "miss", "unassigned"}).any(),
            f"Missing reference types: {truth}")
    require(t.nunique() > 1, f"Reference has fewer than two types: {truth}")
    require(pd.DataFrame({"type": t, "rare": y}).groupby("type")["rare"].nunique().eq(1).all(),
            f"Frozen rare labels vary within a reference type: {truth}")

    partition_columns = [column for column in ("predicted_label", "predicted_cluster") if column in pred]
    require(partition_columns, f"Missing predicted partition: {prediction}")
    p = pred[partition_columns[0]].str.strip()
    require(not p.str.lower().isin({"", "-1", "-1.0", "nan", "none", "unassigned"}).any(),
            f"Missing predicted cluster labels: {prediction}")
    if len(partition_columns) == 2:
        require(p.equals(pred[partition_columns[1]].str.strip()),
                f"Predicted partition columns disagree: {prediction}")

    tp, fp, fn, tn = (int(np.count_nonzero(mask)) for mask in (y & z, ~y & z, y & ~z, ~y & ~z))
    count = pd.crosstab(t, p).to_numpy(dtype=float)
    require(count.sum() == len(ref), f"Incomplete contingency table: {prediction}")
    dice = 2 * count / (count.sum(axis=1)[:, None] + count.sum(axis=0)[None, :])
    rows, columns = linear_sum_assignment(-dice)
    balance = min(count.shape) / max(count.shape)
    return {
        "F1": 2 * tp / (2 * tp + fp + fn),
        "MCC": float(matthews_corrcoef(y, z)),
        "Precision": tp / (tp + fp) if tp + fp else 0.0,
        "Recall": tp / (tp + fn),
        "NMI": float(normalized_mutual_info_score(t, p, average_method="arithmetic")),
        "ARI": float(adjusted_rand_score(t, p)),
        "BPMS": float(dice[rows, columns].mean() * balance),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def plot_deltas(summary, overall, output):
    from matplotlib.figure import Figure
    from matplotlib import rc_context
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    datasets = summary[["dataset", "display"]].drop_duplicates().sort_values("dataset")
    count = len(datasets)
    contrast_ids = [row[0] for row in CONTRASTS]
    contrast_labels = [row[3] for row in CONTRASTS]
    panels = []
    for metric in ("F1", "MCC"):
        values = summary.loc[summary["metric"].eq(metric)].pivot(
            index="contrast", columns="dataset", values="mean_delta"
        ).loc[contrast_ids, list(datasets["dataset"])].to_numpy()
        mean = overall.loc[overall["metric"].eq(metric)].set_index("contrast").loc[
            contrast_ids, "mean_delta"].to_numpy()
        panels.append((metric, values, mean))
    limit = max(0.05, max(np.abs(values).max() for _, values, _ in panels))
    colors = "RdBu"
    norm = Normalize(vmin=-limit, vmax=limit)
    with rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                     "svg.fonttype": "none"}):
        fig = Figure(figsize=(max(9.5, 5.1 + 0.84 * count), 10.8))
        axes = fig.subplots(2, 1)
        fig.subplots_adjust(left=0.25 if count > 4 else 0.33, right=0.90,
                            bottom=0.135, top=0.93, hspace=0.44)
        mean_x = count + 0.27
        x = [*range(count), mean_x]
        labels = [*datasets["display"], "Across datasets"]
        for ax, (metric, values, mean) in zip(axes, panels):
            ax.imshow(values, cmap=colors, norm=norm, interpolation="nearest", aspect="auto")
            ax.imshow(mean[:, None], cmap=colors, norm=norm, interpolation="nearest", aspect="auto",
                      extent=(mean_x - 0.5, mean_x + 0.5, len(contrast_ids) - 0.5, -0.5))
            ax.set_title(f"Δ {metric}", loc="left", fontsize=12, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right", rotation_mode="anchor")
            ax.get_xticklabels()[-1].set_fontweight("bold")
            ax.set_yticks(range(len(contrast_ids)))
            ax.set_yticklabels(contrast_labels)
            ax.tick_params(axis="both", length=0, pad=6)
            ax.set_xlim(-0.5, mean_x + 0.5)
            ax.set_ylim(len(contrast_ids) - 0.5, -0.5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for row, row_values in enumerate(np.column_stack([values, mean])):
                for col, (position, value) in enumerate(zip(x, row_values)):
                    number = "0.000" if abs(value) < 0.0005 else f"{value:+.3f}"
                    ax.text(position, row, number, ha="center", va="center", fontsize=8,
                            color="white" if abs(value) / limit > 0.64 else "#252525",
                            fontweight="bold" if col == count else "normal")
        cax = fig.add_axes([0.926, 0.24, 0.016, 0.59])
        fig.colorbar(ScalarMappable(norm=norm, cmap=colors), cax=cax,
                     label="Reference − variant")
        fig.text(0.57, 0.034,
                 "Cells show paired means over seeds. The last column weights datasets equally.",
                 ha="center", color="#525A65", fontsize=9)
        for extension in ("pdf", "svg"):
            fig.savefig(output / f"SF05B_paired_ablation.{extension}")


def report(records, output):
    """Write tables and figures for complete dataset/seed blocks."""
    metrics = pd.DataFrame(records)
    keys = ["dataset", "display", "seed", "arm"]
    public_columns = keys + list(METRICS) + list(COUNTS)
    require(set(public_columns) <= set(metrics), "Ablation report is missing required fields")
    metrics = metrics[public_columns].copy()
    require(not metrics.empty and not metrics[keys].isna().any().any(), "Missing run identifiers")
    require(not metrics.duplicated(["dataset", "seed", "arm"]).any(), "Duplicate ablation records")
    require(metrics.groupby("dataset")["display"].nunique().eq(1).all(),
            "Dataset display names changed between runs")
    arm_sets = metrics.groupby(["dataset", "seed"])["arm"].agg(frozenset)
    require(arm_sets.map(lambda values: values == frozenset(ARMS)).all(),
            "Incomplete dataset/seed arms or unknown arm name")
    require(np.isfinite(metrics[list(METRICS)].to_numpy(dtype=float)).all(), "Nonfinite metrics")
    n_datasets = metrics["dataset"].nunique()
    require(n_datasets in (4, 10), "Report requires exactly 10 REAL10 datasets (or four legacy REAL4 datasets)")
    seed_sets = metrics.groupby("dataset")["seed"].agg(frozenset)
    require(seed_sets.map(lambda values: values == frozenset((42, 43, 44))).all(),
            "Report requires exactly seeds 42, 43, and 44 for each dataset")
    require(len(metrics) == n_datasets * 3 * len(ARMS), "Unexpected number of arm metric rows")

    metrics = metrics.sort_values(["dataset", "seed", "arm"]).reset_index(drop=True)
    index = keys[:3]
    paired = metrics.pivot(index=index, columns="arm", values=list(METRICS))
    delta_rows = []
    for contrast, reference, variant, _ in CONTRASTS:
        d = paired.xs(reference, axis=1, level="arm") - paired.xs(variant, axis=1, level="arm")
        d = d.add_prefix("delta_").reset_index()
        d.insert(3, "contrast", contrast)
        d.insert(4, "reference_arm", reference)
        d.insert(5, "variant_arm", variant)
        delta_rows.append(d)
    delta = pd.concat(delta_rows, ignore_index=True)
    require(len(delta) == n_datasets * 3 * len(CONTRASTS), "Unexpected number of paired delta rows")

    stats = []
    for key, data in delta.groupby(["contrast", "reference_arm", "variant_arm", "dataset", "display"],
                                  sort=False):
        ident = dict(zip(["contrast", "reference_arm", "variant_arm", "dataset", "display"], key))
        for metric in METRICS:
            v = data[f"delta_{metric}"]
            stats.append({**ident, "metric": metric, "n_seeds": len(v),
                          "mean_delta": v.mean(), "sd_delta": v.std(ddof=1),
                          "min_delta": v.min(), "max_delta": v.max()})
    summary = pd.DataFrame(stats)
    overall_rows = []
    overall_keys = ["contrast", "reference_arm", "variant_arm", "metric"]
    for key, data in summary.groupby(overall_keys, sort=False):
        ident = dict(zip(overall_keys, key))
        v = data["mean_delta"]
        overall_rows.append({**ident, "n_datasets": len(v), "mean_delta": v.mean(),
                             "sd_delta_between_datasets": v.std(ddof=1), "median_delta": v.median(),
                             "min_delta": v.min(), "max_delta": v.max(),
                             "n_positive": int((v > 0).sum()), "n_zero": int((v == 0).sum()),
                             "n_negative": int((v < 0).sum())})
    overall = pd.DataFrame(overall_rows)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "ALL_ARM_METRICS.csv", index=False, float_format="%.12g")
    delta.to_csv(output / "PAIRED_DELTAS.csv", index=False, float_format="%.12g")
    summary.to_csv(output / "PER_DATASET_SEED_SUMMARY.csv", index=False, float_format="%.12g")
    overall.to_csv(output / "ACROSS_DATASETS_SUMMARY.csv", index=False, float_format="%.12g")
    plot_deltas(summary, overall, output)

    primary = summary[summary["metric"].isin(("F1", "MCC"))].pivot(
        index=["contrast", "display"], columns="metric", values="mean_delta"
    )
    overall_primary = overall[overall["metric"].isin(("F1", "MCC"))].pivot(
        index="contrast", columns="metric", values="mean_delta"
    ).loc[[row[0] for row in CONTRASTS]]
    text = (f"REAL{n_datasets} paired ablation\n"
            "Each delta is the specified reference minus variant within the same dataset and seed.\n"
            "Seeds 42, 43, and 44 are computational repeats. Across-dataset means weight each dataset equally.\n"
            f"Complete report: {len(metrics)} arm metric rows and {len(delta)} paired delta rows.\n\n"
            "Across-dataset means\n"
            + overall_primary.to_string(float_format=lambda value: f"{value:+.4f}") + "\n\n"
            "Within-dataset seed means\n"
            + primary.to_string(float_format=lambda value: f"{value:+.4f}") + "\n")
    (output / "READBACK.txt").write_text(text, encoding="utf-8")
    return summary

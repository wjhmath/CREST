"""Scoring on the frozen H5AD cell order. Reference labels enter only here."""
from collections import Counter
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, matthews_corrcoef, normalized_mutual_info_score


def read_binary(values):
    """Convert the archived representations of binary flags to a 1D boolean array."""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError("Binary flags must be one-dimensional")
    if arr.dtype == np.bool_:
        return arr
    strings = pd.Series(arr).astype(str).str.strip().str.lower()
    parsed = strings.map({"1": True, "1.0": True, "true": True,
                          "0": False, "0.0": False, "false": False})
    if parsed.isna().any():
        raise ValueError(f"Invalid binary flag: {strings[parsed.isna()].iloc[0]!r}")
    return parsed.to_numpy(dtype=bool)


def labels_1d(values, name):
    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    strings = pd.Series(values).astype(str).str.strip()
    missing = {"", "-1", "-1.0", "nan", "none", "null", "<na>", "unassigned", "unknown", "miss"}
    if pd.isna(values).any() or strings.str.lower().isin(missing).any():
        raise ValueError(f"Missing or unassigned label in {name}")
    return strings


def prediction_frame(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"cell_id_obs", "is_rare_pred"} <= set(frame):
        raise ValueError(f"Missing observed ID or rare-prediction column: {path}")
    ids = pd.Index(frame["cell_id_obs"])
    if frame.empty or not ids.is_unique or (ids.str.strip() == "").any():
        raise ValueError(f"Duplicate or empty observed IDs: {path}")
    columns = [c for c in ("predicted_label", "predicted_cluster") if c in frame]
    if not columns:
        raise ValueError(f"Missing cluster labels: {path}")
    labels = labels_1d(frame[columns[0]], "predicted partition")
    if len(columns) == 2 and not labels.equals(labels_1d(frame[columns[1]], "predicted partition")):
        raise ValueError(f"Prediction partition columns disagree: {path}")
    frame["predicted_label"] = labels
    frame["is_rare_pred"] = read_binary(frame["is_rare_pred"])
    return frame


def reference_values(ref):
    types = labels_1d(ref["true_label"], "reference type")
    rare = read_binary(ref["is_rare"])
    if not rare.any() or rare.all():
        raise ValueError("The reference must include rare and common cells")
    if pd.DataFrame({"type": types, "rare": rare}).groupby("type").rare.nunique().max() != 1:
        raise ValueError("The reference rare flag varies within a reference type")
    return types, rare


def read_inputs(truth_path, full_path, single_path):
    """Return reference, FULL and single-partition frames in the frozen prediction order."""
    full = prediction_frame(full_path)
    single = prediction_frame(single_path)
    if not full["cell_id_obs"].equals(single["cell_id_obs"]):
        raise ValueError("FULL and single Leiden IDs differ in content or frozen embedding row order")
    ref = pd.read_csv(truth_path, dtype=str, keep_default_na=False)
    if not {"true_label", "is_rare"} <= set(ref) or len(ref) != len(full):
        raise ValueError(f"Incomplete reference rows or fields: {truth_path}")
    observed = pd.Index(full["cell_id_obs"])
    matches = []
    for column in ("cell_id", "cell_id_alt"):
        if column not in ref:
            continue
        ids = pd.Index(ref[column])
        if ids.is_unique and not (ids.str.strip() == "").any():
            order = ids.get_indexer(observed)
            if (order >= 0).all():
                matches.append(order)
    if not matches:
        raise ValueError(f"No exact one-to-one reference ID mapping: {truth_path}")
    if any(not np.array_equal(matches[0], alt) for alt in matches[1:]):
        raise ValueError(f"Conflicting complete reference ID mappings: {truth_path}")
    ref = ref.iloc[matches[0]].reset_index(drop=True)
    ref["cell_id_obs"] = observed.to_numpy()
    ref["true_label"], ref["is_rare"] = reference_values(ref)
    return ref, full, single


def score(ref, labels, rare_flags):
    """Compute structural best-cluster F1 and independent binary rare-call scores."""
    types, y = reference_values(ref)
    predicted = labels_1d(labels, "predicted partition")
    z = read_binary(rare_flags)
    if len(y) != len(predicted) or len(y) != len(z):
        raise ValueError("Reference, partition and rare flags must cover the same cells")
    type_code, type_names = pd.factorize(types, sort=True)
    # Cluster IDs follow first appearance in the frozen H5AD order. Breaking an
    # exact tie by this index gives the same memberships after any label renaming.
    cluster_code, cluster_names = pd.factorize(predicted, sort=False)
    overlap = np.zeros((len(type_names), len(cluster_names)), dtype=np.int64)
    np.add.at(overlap, (type_code, cluster_code), 1)
    type_sizes = overlap.sum(axis=1)
    cluster_sizes = overlap.sum(axis=0)

    per_type = []
    for i in np.unique(type_code[y]):
        size = int(type_sizes[i])
        candidates = np.flatnonzero(overlap[i])
        fractions = {j: Fraction(2 * int(overlap[i, j]), size + int(cluster_sizes[j]))
                     for j in candidates}
        best = max(fractions.values())
        tied = [j for j in candidates if fractions[j] == best]
        j = tied[0]
        hit = int(overlap[i, j])
        per_type.append({
            "reference_type": str(type_names[i]), "reference_size": size,
            "best_cluster": str(cluster_names[j]), "best_cluster_size": int(cluster_sizes[j]),
            "overlap": hit, "cluster_precision": hit / int(cluster_sizes[j]),
            "type_recall": hit / size, "recovery_F1": float(best), "n_tied_best": len(tied),
        })
    chosen = Counter(row["best_cluster"] for row in per_type)
    for row in per_type:
        multiplicity = chosen[row["best_cluster"]]
        row["n_rare_types_selecting_cluster"] = multiplicity
        row["shared_best_cluster"] = multiplicity > 1

    tp = int(np.count_nonzero(y & z))
    fp = int(np.count_nonzero(~y & z))
    fn = int(np.count_nonzero(y & ~z))
    tn = int(np.count_nonzero(~y & ~z))
    metrics = {
        "macro_type_f1": float(np.mean([row["recovery_F1"] for row in per_type])),
        "n_rare_types": len(per_type),
        "Precision": tp / (tp + fp) if tp + fp else 0.0, "Recall": tp / (tp + fn),
        "F1": 2 * tp / (2 * tp + fp + fn), "MCC": float(matthews_corrcoef(y, z)),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "NMI": float(normalized_mutual_info_score(type_code, cluster_code, average_method="arithmetic")),
        "ARI": float(adjusted_rand_score(type_code, cluster_code)),
    }
    return metrics, per_type

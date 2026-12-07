#!/usr/bin/env python3
"""Marfan post-hoc confirmation. No model training."""
import json
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

F = Path(os.environ.get(
    "MARFAN_FIG6",
    "/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure6_proteomics"
))
R = F / "analysis/Marfan_Aorta"
P = R / "prep_v6/prepared"
RUN = R / "scRareCell_v7"
OUT = R / "identity_confirm_v9_short"

def check(ok, message):
    if not bool(ok):
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

manifest = json.loads(
    (P.parent / "INPUT_MANIFEST.json").read_text()
)["prepared_sha256"]

for name, digest in manifest.items():
    check(sha(P / name) == digest, "Input changed: " + name)

inputs = [
    P / "metadata_HOLDOUT.csv",
    P / "proteins.csv",
    P / "observed_expression.npy",
    R / "extract_v4/AUTHOR_S6_CELLTYPE_BY_BATCH.csv",
    RUN / "seed_42/aligned_predictions.csv"
]

signature = {str(f): sha(f) for f in inputs}
signature["code_sha256"] = sha(Path(__file__))

if OUT.exists():
    saved = json.loads((OUT / "MANIFEST.json").read_text())
    check(saved["inputs"] == signature, "Sources changed")
    for name, digest in saved["outputs"].items():
        check(sha(OUT / name) == digest, "Output changed")
    print((OUT / "READBACK.txt").read_text())
    print("[REUSE VERIFIED]", OUT)
    raise SystemExit(0)

m = pd.read_csv(
    P / "metadata_HOLDOUT.csv",
    dtype=str, keep_default_na=False
)
p = pd.read_csv(
    P / "proteins.csv",
    dtype=str, keep_default_na=False
)
d = pd.read_csv(
    RUN / "seed_42/aligned_predictions.csv",
    dtype=str, keep_default_na=False
)

check(
    m.model_id.is_unique
    and d.model_id.is_unique
    and set(m.model_id) == set(d.model_id),
    "Cell ID mismatch"
)
d = d.set_index("model_id").loc[m.model_id]

N = len(m)
check(
    N == 3475 and len(p) == 2421
    and p.protein_id.is_unique,
    "Unexpected input dimensions"
)

ref = pd.to_numeric(m.reference).astype(int).to_numpy()
pred = pd.to_numeric(d.cluster).astype(int).to_numpy()
batch = m.technical_batch.to_numpy()

# Reporting alias only; original batches remain separate.
report = np.where(
    batch == "F_WT_P1B", "F_WT_P1", batch
)

X = np.load(
    P / "observed_expression.npy",
    allow_pickle=False
).astype(float)

check(
    X.shape == (N, len(p))
    and not np.isinf(X).any(),
    "Invalid protein matrix"
)

counts = np.isfinite(X).sum(axis=1)
check(
    np.array_equal(
        counts,
        pd.to_numeric(m.observed_proteins).to_numpy()
    ) and np.all(counts > 0),
    "Protein coverage mismatch"
)

center = np.nanmedian(X, axis=1)
mad = np.nanmedian(
    np.abs(X - center[:, None]), axis=1
)
check(
    np.isfinite(mad).all() and (mad > 0).all(),
    "Invalid cell MAD"
)
Z = (X - center[:, None]) / mad[:, None]

s6 = pd.read_csv(
    R / "extract_v4/AUTHOR_S6_CELLTYPE_BY_BATCH.csv"
)
check(
    not s6.duplicated(["Plate", "CellType"]).any(),
    "Duplicate S6 entries"
)
s6["Count"] = pd.to_numeric(s6.Count).astype(int)
s6["ObsCells"] = pd.to_numeric(s6.ObsCells).astype(int)

check(
    (s6.groupby("Plate").ObsCells.nunique() == 1).all(),
    "Inconsistent S6 denominators"
)

a = pd.Series(report).value_counts().sort_index()
b = s6.groupby("Plate").ObsCells.first().sort_index()
c = s6.groupby("Plate").Count.sum().sort_index()

check(
    a.equals(b) and a.equals(c),
    "P1/P1B reporting reconciliation failed"
)

profile = s6.pivot(
    index="CellType",
    columns="Plate",
    values="Count"
).fillna(0).reindex(columns=a.index)

FOCUS = {
    20: (13, "Adipo"),
    15: (10, "SMC7")
}

source_rows = []

for cluster, (r, identity) in FOCUS.items():
    reference = pd.Series(
        report[ref == r]
    ).value_counts().reindex(a.index, fill_value=0)

    hits = [
        name for name in profile.index
        if np.array_equal(
            profile.loc[name].to_numpy(),
            reference.to_numpy()
        )
    ]
    check(
        hits == [identity],
        "Identity mapping ambiguous: " + str(hits)
    )

    for scope, keep in [
        ("all", np.ones(N, dtype=bool)),
        ("omit_P1_P1B_NO_RETRAIN", report != "F_WT_P1")
    ]:
        t = (pred == cluster) & keep
        q = (ref == r) & keep
        overlap = int((t & q).sum())

        source_rows.append({
            "cluster": cluster,
            "identity": identity,
            "scope": scope,
            "candidate_n": int(t.sum()),
            "reference_n": int(q.sum()),
            "overlap": overlap,
            "precision": overlap / t.sum() if t.any() else np.nan,
            "recall": overlap / q.sum() if q.any() else np.nan
        })

# 1:1 coverage matching within each ORIGINAL technical batch.
CALIPER = np.log2(1.25)

def match(target, background):
    result = []
    ids = m.model_id.to_numpy()

    for plate in sorted(set(batch)):
        aa = np.flatnonzero(
            target & (batch == plate)
        )
        bb = np.flatnonzero(
            background & (batch == plate)
        )
        if not len(aa) or not len(bb):
            continue

        aa = aa[np.argsort(ids[aa])]
        bb = bb[np.argsort(ids[bb])]

        gap = np.abs(
            np.log2(counts[aa, None] / counts[bb][None, :])
        )

        cost = np.full(
            (len(aa), len(bb) + len(aa)), 4.0
        )
        cost[:, :len(bb)] = np.where(
            gap <= CALIPER, gap, 999.0
        )

        rows, cols = linear_sum_assignment(cost)

        result += [
            (int(aa[i]), int(bb[j]))
            for i, j in zip(rows, cols)
            if j < len(bb) and gap[i, j] <= CALIPER
        ]

    check(
        len({i for i, j in result}) == len(result)
        and len({j for i, j in result}) == len(result),
        "Control reused"
    )
    return result

markers = [
    "Ucp1", "Fabp4", "Myh11", "Smtn",
    "Tagln", "Lrp1", "Prss2", "Lig3"
]
genes = {
    name: i for i, name in enumerate(p.protein_id)
}

pairs_rows = []
marker_rows = []
match_rows = []

for cluster in FOCUS:
    target = pred == cluster
    backgrounds = [("other_cells", ~target)]

    if cluster == 15:
        smc = np.isin(ref, [1, 2, 3, 4, 5, 9])
        backgrounds.append((
            "other_SMC1to6", (~target) & smc
        ))

    for comparison, background in backgrounds:
        pairs = match(target, background)

        match_rows.append({
            "cluster": cluster,
            "comparison": comparison,
            "candidate_n": int(target.sum()),
            "matched_n": len(pairs),
            "unmatched_n": int(target.sum()) - len(pairs)
        })

        for i, j in pairs:
            pairs_rows.append({
                "cluster": cluster,
                "comparison": comparison,
                "target_id": m.model_id.iloc[i],
                "control_id": m.model_id.iloc[j],
                "batch": batch[i],
                "target_count": int(counts[i]),
                "control_count": int(counts[j])
            })

        for name in markers:
            if name not in genes:
                marker_rows.append({
                    "cluster": cluster,
                    "comparison": comparison,
                    "marker": name,
                    "batch": "NOT_IN_MATRIX",
                    "n_pairs": 0,
                    "n_joint": 0,
                    "paired_MAD_delta": np.nan
                })
                continue

            g = genes[name]

            for plate in sorted(set(batch)):
                sub = [
                    (i, j) for i, j in pairs
                    if batch[i] == plate
                ]
                if not sub:
                    continue

                ii, jj = np.array(sub).T
                joint = (
                    np.isfinite(X[ii, g])
                    & np.isfinite(X[jj, g])
                )
                delta = (
                    Z[ii[joint], g] - Z[jj[joint], g]
                )

                marker_rows.append({
                    "cluster": cluster,
                    "comparison": comparison,
                    "marker": name,
                    "batch": plate,
                    "n_pairs": len(sub),
                    "n_joint": int(joint.sum()),
                    "target_detection": float(
                        np.isfinite(X[ii, g]).mean()
                    ),
                    "control_detection": float(
                        np.isfinite(X[jj, g]).mean()
                    ),
                    "paired_MAD_delta": float(
                        np.median(delta)
                    ) if len(delta) else np.nan
                })

source = pd.DataFrame(source_rows)
matching = pd.DataFrame(match_rows)
marker = pd.DataFrame(marker_rows)
pairs = pd.DataFrame(pairs_rows)

good = marker.loc[marker.n_joint >= 3]

readback = "\n".join([
    "=== MARFAN V9 SHORT | NO TRAINING ===",
    "\n=== S6 REPORTING COUNTS ===\n"
    + pd.DataFrame({
        "matrix": a,
        "S6_ObsCells": b,
        "S6_type_sum": c
    }).to_string(),

    "\n=== SOURCE OMISSION; NO RETRAINING ===\n"
    + source.round(4).to_string(index=False),

    "\n=== COVERAGE MATCHING ===\n"
    + matching.to_string(index=False),

    "\n=== OBSERVED MARKERS; >=3 JOINT PAIRS ===\n"
    + good.round(3).to_string(index=False),

    "\nLIMITS: Not independent rare-cell truth. "
    "No animal identities inferred. "
    "MAD differences are not log2FC or p-values."
])

stage = Path(tempfile.mkdtemp(
    prefix="v9short_build_", dir=R
))

source.to_csv(
    stage / "SOURCE_OMISSION_NO_RETRAIN.csv",
    index=False
)
matching.to_csv(
    stage / "MATCHING_SUMMARY.csv",
    index=False
)
marker.to_csv(
    stage / "MARKERS_BY_BATCH.csv",
    index=False
)
pairs.to_csv(
    stage / "MATCHED_PAIRS.csv",
    index=False
)
(stage / "READBACK.txt").write_text(
    readback, encoding="utf-8"
)

(stage / "MANIFEST.json").write_text(
    json.dumps({
        "inputs": signature,
        "outputs": {
            f.name: sha(f)
            for f in stage.iterdir()
            if f.is_file()
        }
    }, indent=2)
)

check(not OUT.exists(), "Output appeared during analysis")
stage.rename(OUT)

print(readback)
print("\n[SAVED]", OUT / "READBACK.txt")

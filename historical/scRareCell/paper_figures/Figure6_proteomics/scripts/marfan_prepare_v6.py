#!/usr/bin/env python3
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
from sklearn.preprocessing import StandardScaler

F = Path(os.environ["MARFAN_FIG6"])
SRC = F / "analysis/Marfan_Aorta/extract_v4"
OUT = F / "analysis/Marfan_Aorta/prep_v6"
PREP = OUT / "prepared"

N, G = 3475, 2421
MIN_OBS = 35

def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False)
    )

# Verify original extracted data.
required = [
    "RAW_PROTEIN_INTENSITY.npy",
    "CELL_METADATA_HOLDOUT.csv",
    "PROTEIN_FEATURES.csv",
    "EXTRACTION_AUDIT.json"
]

for name in required:
    need((SRC / name).is_file(), "Missing: " + name)

source_hashes = {
    name: sha(SRC / name) for name in required
}

audit = json.loads(
    (SRC / "EXTRACTION_AUDIT.json").read_text()
)

need(
    (
        audit["n_cells"],
        audit["n_proteins"],
        audit["S4_S12_trailing_run_id_matches"]
    ) == (N, G, N),
    "Extraction audit inconsistent"
)

M = pd.read_csv(
    SRC / "CELL_METADATA_HOLDOUT.csv",
    keep_default_na=False
)
P = pd.read_csv(
    SRC / "PROTEIN_FEATURES.csv",
    keep_default_na=False
)
X = np.load(
    SRC / "RAW_PROTEIN_INTENSITY.npy",
    allow_pickle=False
)

need(X.shape == (N, G), "Wrong protein matrix")
need(len(M) == N and len(P) == G, "Wrong metadata size")
need(M.cell_id.is_unique, "Duplicate cell IDs")
need(P.protein.is_unique, "Duplicate proteins")
need(not np.isinf(X).any(), "Infinite intensities")
need((X[np.isfinite(X)] >= 0).all(), "Negative intensities")

need(
    M.sex.value_counts().to_dict()
    == {"F": 1900, "M": 1575},
    "Sex distribution changed"
)
need(
    M.genotype.value_counts().to_dict()
    == {"WT": 1936, "MFS": 1539},
    "Genotype distribution changed"
)
need(M.batch.nunique() == 13, "Batch count changed")
need(
    M.S12_OriginalLeiden.astype(str).nunique() == 16,
    "Author Leiden labels changed"
)

# ----------------------------------
# Audit the 26 ProtCount differences.
# ----------------------------------

observed = np.isfinite(X) & (X > 0)

per_cell = observed.sum(axis=1)
per_protein = observed.sum(axis=0)

need(
    np.array_equal(
        per_protein,
        pd.to_numeric(
            P.n_detected_cells,
            errors="raise"
        ).to_numpy()
    ),
    "Protein feature coverage mismatch"
)

author = pd.to_numeric(
    M.author_prot_count,
    errors="raise"
).to_numpy(float)

need(
    np.isfinite(author).all() and (author > 0).all(),
    "Invalid author ProtCount"
)

difference = author - per_cell
relative = np.abs(difference) / np.maximum(author, 1)
mismatch = difference != 0

OUT.mkdir(parents=True, exist_ok=True)

qc_table = pd.DataFrame({
    "cell_id": M.cell_id,
    "batch": M.batch,
    "sex": M.sex,
    "genotype": M.genotype,
    "author_ProtCount": author,
    "matrix_positive_count": per_cell,
    "difference": difference,
    "relative_abs_difference": relative
})

qc_table.loc[mismatch].to_csv(
    OUT / "PROTCOUNT_MISMATCHES.csv",
    index=False
)

qc_ok = (
    mismatch.mean() <= 0.01
    and np.abs(difference).max() <= 10
    and relative.max() <= 0.02
)

qc_report = {
    "n_cells": N,
    "mismatch_n": int(mismatch.sum()),
    "mismatch_fraction": float(mismatch.mean()),
    "max_abs_difference": float(np.abs(difference).max()),
    "max_relative_difference": float(relative.max()),
    "signed_difference_counts": {
        str(k): int(v)
        for k, v in pd.Series(
            difference[mismatch]
        ).value_counts().sort_index().items()
    },
    "mismatch_by_batch": {
        str(k): int(v)
        for k, v in M.loc[
            mismatch, "batch"
        ].value_counts().items()
    },
    "decision_rule": (
        "mismatch_fraction<=0.01 AND "
        "max_abs<=10 AND max_relative<=0.02"
    ),
    "pass": bool(qc_ok)
}

dump(OUT / "PROTCOUNT_QC_v6.json", qc_report)

print("\n========== PROTCOUNT AUDIT ==========")
print(json.dumps(qc_report, indent=2))

need(
    qc_ok,
    "ProtCount guard failed. Inspect PROTCOUNT_QC_v6.json"
)

# ----------------------------------
# Freeze the exploratory protocol.
# ----------------------------------

protocol = {
    "version": "Marfan_protein_v6",
    "source_sha256": source_hashes,
    "cell_filter": "all 3475 author-QC cells",
    "protein_min_observed_cells": MIN_OBS,
    "transform": (
        "log2 positive intensity -> cell median/MAD -> "
        "protein median fill -> StandardScaler"
    ),
    "labels_used_in_training": False,
    "reference_kind": (
        "author_Leiden_not_independent_rare_truth"
    ),
    "ProtCount_guard": qc_report["decision_rule"]
}

proto_path = OUT / "PROTOCOL.json"

if proto_path.exists():
    need(
        json.loads(proto_path.read_text()) == protocol,
        "Existing protocol differs"
    )
else:
    dump(proto_path, protocol)

# Idempotent: never overwrite a prepared input.
if PREP.exists():
    manifest = OUT / "INPUT_MANIFEST.json"
    need(manifest.is_file(), "Prepared directory has no manifest")
    for name, digest in json.loads(
        manifest.read_text()
    )["prepared_sha256"].items():
        need(
            (PREP / name).is_file()
            and sha(PREP / name) == digest,
            "Prepared input changed: " + name
        )
    print("[REUSE VERIFIED PREPARED INPUT]")
    print((OUT / "PREPARE_SUMMARY.json").read_text())
    raise SystemExit(0)

# ----------------------------------
# Unsupervised protein preprocessing.
# ----------------------------------

with np.errstate(divide="ignore", invalid="ignore"):
    L = np.log2(
        np.where(observed, X, np.nan).astype(float)
    )

cell_med = np.nanmedian(L, axis=1)
cell_mad = np.nanmedian(
    np.abs(L - cell_med[:, None]),
    axis=1
)

need(
    np.all(
        np.isfinite(cell_med)
        & np.isfinite(cell_mad)
        & (cell_mad > 1e-7)
    ),
    "Invalid cell median/MAD"
)

Y = (L - cell_med[:, None]) / cell_mad[:, None]

initial = per_protein >= MIN_OBS
need(initial.sum() >= 100, "Too few observed proteins")

protein_med = np.nanmedian(Y[:, initial], axis=0)
protein_mad = np.nanmedian(
    np.abs(Y[:, initial] - protein_med),
    axis=0
)

choose = np.flatnonzero(initial)[
    np.isfinite(protein_mad) & (protein_mad > 1e-7)
]

need(len(choose) >= 100, "Too few variable proteins")

B = Y[:, choose]
impute_med = np.nanmedian(B, axis=0)

need(
    np.isfinite(impute_med).all(),
    "Invalid imputation medians"
)

filled = np.where(
    np.isfinite(B), B, impute_med
)

Z = StandardScaler().fit_transform(
    filled
).astype(np.float32)

need(
    Z.shape == (N, len(choose))
    and np.isfinite(Z).all(),
    "Invalid model matrix"
)

# ----------------------------------
# Held-out metadata.
# ----------------------------------

meta = M.copy()

meta.insert(
    0, "model_id",
    [f"cell_{i}" for i in range(N)]
)

meta["source_cell_id"] = M.cell_id.astype(str)
meta["reference"] = M.S12_OriginalLeiden.astype(str)
meta["technical_batch"] = M.batch.astype(str)
meta["condition"] = M.genotype.astype(str)
meta["observed_proteins"] = per_cell
meta["missing_fraction"] = 1 - per_cell / G

meta["selected_observed_proteins"] = (
    np.isfinite(B).sum(axis=1)
)
meta["selected_missing_fraction"] = (
    1 - np.isfinite(B).mean(axis=1)
)

names = P.protein.astype(str).to_numpy()

summary = {
    "status": "PREPARED_NOT_TRAINED",
    "n_cells": N,
    "n_original_proteins": G,
    "n_model_proteins": int(len(choose)),
    "original_observed_fraction": float(observed.mean()),
    "selected_observed_fraction": float(np.isfinite(B).mean()),
    "protcount_mismatch_cells": int(mismatch.sum()),
    "protcount_max_abs_diff": float(
        np.abs(difference).max()
    ),
    "protcount_max_relative_diff": float(relative.max()),
    "n_technical_batches": int(M.batch.nunique()),
    "animal_id_verified": False,
    "labels_used_in_training": False,
    "protein_coverage_min_n": MIN_OBS
}

# ----------------------------------
# Atomic file creation.
# ----------------------------------

temp = Path(tempfile.mkdtemp(
    prefix="marfan_build_",
    dir=OUT
))

try:
    meta.to_csv(
        temp / "metadata_HOLDOUT.csv",
        index=False
    )

    pd.DataFrame({
        "protein_id": names,
        "gene": names
    }).to_csv(
        temp / "proteins.csv",
        index=False
    )

    pd.DataFrame({
        "protein_id": names[choose],
        "observed_cells": per_protein[choose],
        "variance": np.nanvar(B, axis=0),
        "imputation_median": impute_med
    }).to_csv(
        temp / "selected_proteins.csv",
        index=False
    )

    np.save(
        temp / "observed_expression.npy",
        L.astype(np.float32),
        allow_pickle=False
    )

    np.save(
        temp / "model_matrix.npy",
        Z,
        allow_pickle=False
    )

    # Model sees expression and anonymous IDs only.
    ad.AnnData(
        X=Z,
        obs=pd.DataFrame(
            index=pd.Index(meta.model_id.astype(str))
        ),
        var=pd.DataFrame(
            index=pd.Index(names[choose])
        )
    ).write_h5ad(
        temp / "model_input.h5ad"
    )

    note = {
        "dataset": "Marfan_Aorta",
        "reference_kind": protocol["reference_kind"],
        "n_cells": N,
        "n_features": int(len(choose)),
        "n_original_proteins": G,
        "labels_used_in_training": False,
        "animal_id_verified": False,
        "metadata_sha256": sha(
            temp / "metadata_HOLDOUT.csv"
        ),
        "model_sha256": sha(
            temp / "model_input.h5ad"
        )
    }

    dump(temp / "PREPARATION.json", note)

    # Verify input before publishing the directory.
    A = ad.read_h5ad(temp / "model_input.h5ad")

    need(A.shape == Z.shape, "Saved model shape differs")
    need(len(A.obs.columns) == 0, "Label leakage into model")
    need(
        list(A.obs_names) == meta.model_id.astype(str).tolist(),
        "Model cell ID order changed"
    )
    need(
        list(A.var_names) == names[choose].tolist(),
        "Model protein ID order changed"
    )
    need(
        np.allclose(
            np.asarray(A.X), Z, atol=1e-5, rtol=0
        ),
        "Model input tensor differs"
    )

    hashes = {
        p.name: sha(p)
        for p in temp.iterdir() if p.is_file()
    }

    temp.rename(PREP)

    dump(
        OUT / "INPUT_MANIFEST.json",
        {"prepared_sha256": hashes}
    )
    dump(OUT / "PREPARE_SUMMARY.json", summary)

except Exception:
    if temp.is_dir():
        shutil.rmtree(temp)
    raise

print("\n========== MARFAN V6 PREPARED ==========")
print(json.dumps(summary, indent=2))
print("[MODEL INPUT]", PREP / "model_input.h5ad")
print("[NO GPU TRAINING PERFORMED]")

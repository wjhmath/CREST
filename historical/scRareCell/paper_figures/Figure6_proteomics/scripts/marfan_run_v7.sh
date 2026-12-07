#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/liyang/BioJiaheWang/RARECELL
FIG6="$ROOT/scRareCell/paper_figures/Figure6_proteomics"
PYTHON="$ROOT/rarecell_env/bin/python"
REPO="$ROOT/scRareCell"
WORK="$FIG6/next_steps/protein_next_20261008_140809_76459"
BASE="$WORK/scripts/base_adapter.py"
PREP="$FIG6/analysis/Marfan_Aorta/prep_v6/prepared"
RUN="$FIG6/analysis/Marfan_Aorta/scRareCell_v7"

export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg

if [ "$#" -eq 0 ]; then
    echo "[USAGE] bash marfan_run_v7.sh 42 [43 44]"
    exit 2
fi

for seed in "$@"; do
    [[ "$seed" =~ ^(42|43|44)$ ]] || {
        echo "[STOP] Unsupported seed: $seed"
        exit 2
    }
done

for p in \
    "$PYTHON" \
    "$BASE" \
    "$REPO/run_rarecell.py" \
    "$PREP/model_input.h5ad" \
    "$PREP/model_matrix.npy" \
    "$PREP/metadata_HOLDOUT.csv" \
    "$PREP/PREPARATION.json"
do
    [ -f "$p" ] || {
        echo "[STOP] Missing $p"
        exit 2
    }
done

mkdir -p "$RUN"

echo "========== PREFLIGHT =========="

"$PYTHON" - "$PREP" "$BASE" "$REPO" "$RUN" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad
import torch

prep, base, repo, out = map(Path, sys.argv[1:])

def hashfile(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

manifest = prep.parent / "INPUT_MANIFEST.json"
assert manifest.is_file(), "Missing v6 manifest"

for name, digest in json.loads(
    manifest.read_text()
)["prepared_sha256"].items():
    assert hashfile(prep / name) == digest, (
        "Changed prepared file: " + name
    )

adata = ad.read_h5ad(prep / "model_input.h5ad")
meta = pd.read_csv(
    prep / "metadata_HOLDOUT.csv",
    keep_default_na=False
)
X = np.load(
    prep / "model_matrix.npy",
    allow_pickle=False
)

assert X.shape == adata.shape == (3475, 1990)
assert np.isfinite(X).all()
assert len(adata.obs.columns) == 0
assert list(adata.obs_names) == meta.model_id.astype(str).tolist()
assert np.allclose(
    X, np.asarray(adata.X), atol=1e-5, rtol=0
)
assert meta.model_id.is_unique
assert len(meta.technical_batch.unique()) == 13
assert not json.loads(
    (prep / "PREPARATION.json").read_text()
)["labels_used_in_training"]

assert torch.cuda.is_available(), (
    "CUDA unavailable; refusing silent CPU fallback"
)

info = {
    "input_shape": list(X.shape),
    "core_sha256": hashfile(repo / "run_rarecell.py"),
    "adapter_sha256": hashfile(base),
    "prepared_matrix_sha256": hashfile(
        prep / "model_matrix.npy"
    ),
    "gpu": torch.cuda.get_device_name(0),
    "training_seeds": [42, 43, 44],
    "reference_policy": (
        "Author Leiden is held out and is not "
        "independent rare-cell ground truth"
    ),
    "notes": "Frozen adapter; 30+30 epochs"
}

path = out / "RUN_PREFLIGHT.json"

if path.exists():
    assert json.loads(path.read_text()) == info, (
        "Run preflight changed; use a new directory"
    )
else:
    path.write_text(json.dumps(info, indent=2))

print("[PREFLIGHT PASS]")
print("[INPUT]", X.shape)
print("[GPU]", info["gpu"])
print("[CORE SHA256]", info["core_sha256"])
print("[ADAPTER SHA256]", info["adapter_sha256"])
print("[NO LABEL LEAKAGE]")
PY

for seed in "$@"; do

    TARGET="$RUN/seed_${seed}"

    if [ -e "$TARGET" ]; then
        echo "[STOP] $TARGET already exists"
        echo "No automatic overwrite or rerun"
        exit 2
    fi

    echo
    echo "========== REAL scRareCell seed $seed =========="

    "$PYTHON" -u "$BASE" model-child \
      --repo "$REPO" \
      --prepared "$PREP" \
      --target "$TARGET" \
      --dataset Marfan_Aorta \
      --seed "$seed" \
      2>&1 | tee "$RUN/seed_${seed}.log"

    echo
    echo "========== VERIFY seed $seed =========="

    "$PYTHON" - "$PREP" "$BASE" "$REPO" "$RUN" "$seed" <<'PY'
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

prep, base, repo, out = map(Path, sys.argv[1:5])
seed = int(sys.argv[5])
target = out / f"seed_{seed}"

audit = json.loads(
    (target / "ADAPTER_AUDIT.json").read_text()
)

assert audit.get("completed") is True
assert audit.get("dataset_guards")
assert len(
    list((target / "model").rglob("result.csv"))
) == 1

def hashfile(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()

expected = json.loads(
    (out / "RUN_PREFLIGHT.json").read_text()
)

assert hashfile(
    repo / "run_rarecell.py"
) == expected["core_sha256"]

assert hashfile(base) == expected["adapter_sha256"]

spec = importlib.util.spec_from_file_location(
    "frozen_fig6_adapter", base
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

labels, rare, clusters, matches, metrics = (
    module.evaluate(prep, target, seed)
)

print("[VERIFIED REAL RUN]", seed)
print(json.dumps(metrics, indent=2))

print("\n[CANDIDATE CLUSTERS]")
print(
    clusters.loc[
        clusters.small_cluster_candidate,
        [
            "cluster",
            "n_cells",
            "n_rare_calls",
            "n_batches_ge3",
            "max_batch_share",
            "top_reference",
            "top_fraction"
        ]
    ].to_string(index=False)
)

print("[RESULT]", target / "METRICS.json")
PY

done

if [ -f "$RUN/seed_42/METRICS.json" ] && \
   [ -f "$RUN/seed_43/METRICS.json" ] && \
   [ -f "$RUN/seed_44/METRICS.json" ]; then

    "$PYTHON" - "$PREP" "$BASE" "$RUN" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path
import pandas as pd

prep, base, out = map(Path, sys.argv[1:])

spec = importlib.util.spec_from_file_location(
    "frozen_fig6_adapter", base
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

results = [
    module.evaluate(
        prep, out / f"seed_{s}", s
    )
    for s in (42, 43, 44)
]

summary = module.screen_stability(
    results, prep, out
)

module.dump(
    out / "CASE_ASSESSMENT.json",
    summary
)

module.dump(
    out / "ALL_SEED_METRICS.json",
    [r[-1] for r in results]
)

print("\n========== THREE-SEED STABILITY ==========")
print(json.dumps(summary, indent=2))

print(
    pd.read_csv(
        out / "SEED_STABILITY.csv"
    ).to_string(index=False)
)

print("\n[PRIMARY CANDIDATES]")

p = out / "PRIMARY_SEED_CANDIDATES.csv"

if p.stat().st_size > 2:
    print(pd.read_csv(p).to_string(index=False))
else:
    print("No candidates under fixed screening rules")

print("\n[IMPORTANT]")
print("OriginalLeiden is not independent rare-cell truth.")
print("Animal IDs remain unverified.")
PY

fi

echo
echo "[DONE] Requested seeds completed and verified."

#!/usr/bin/env python3
"""Read-only preflight for the existing REAL10 matched-input Leiden comparison."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path("/home/liyang/BioJiaheWang/RARECELL")
RUN = Path("scRareCell/paper_figures/Supplementary/runs/SF05_FULL_REAL10/"
           "20261105_161849_362574_SF05_FULL_REAL10_AUDITFIX_v1")
DATASETS = ("GSE103354", "GSE119531", "GSE139658", "GSE84133", "GSE67835",
            "Tonsil", "GSE115469", "GSE194122_Bench3", "Crohn", "GSE63473_Retina")
SEEDS = (42, 43, 44)
ERRORS = (OSError, ValueError, KeyError, TypeError)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


@lru_cache(None)
def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def verify(path, *expected):
    actual = digest(path)
    need(all(value == actual for value in expected), f"SHA-256 mismatch: {path}")


def check_pair(run, manifest, provenance, pair, hash_h5ad):
    ds, seed = pair["dataset"], pair["seed"]
    key = f"{ds}_seed{seed}/POST"
    reuse = manifest["reused"].get(key)
    if reuse is None:
        status = run / "tasks" / key / "STATUS.json"
    else:
        status = Path(reuse["path"])
        verify(status, reuse["sha256"])
    post = load(status)
    need(post["state"] == "VERIFIED", f"Unverified POST: {status}")

    full_arm = pair["arms"]["FULL"]
    verify(full_arm["status"], full_arm["status_sha256"])
    baseline = load(full_arm["status"])
    full = full_arm["prediction"]
    need(baseline["state"] == "VERIFIED" and baseline["result_path"] == full,
         f"Unexpected FULL record: {full_arm['status']}")
    fused = str(Path(full).with_name("embeddings_fused.npy"))
    single = post["predictions"]["T5_SINGLE"]
    recorded = provenance["prediction_and_audit_hashes"]
    audits = [p for p in post["audit_sha256"] if Path(p).name == "replay_audit.json"]
    need(len(audits) == 1, f"Expected one replay audit: {status}")
    audit_path = audits[0]
    verify(audit_path, post["audit_sha256"][audit_path], recorded[audit_path])
    audit = load(audit_path)
    need(audit["state"] == "PASS" and audit["same_partition"] is True
         and audit["same_rare_predictions"] is True and audit["seed"] == seed,
         f"FULL replay failed or wrong seed: {audit_path}")
    need(audit["single_leiden"] == {"n_neighbors": 10, "resolution": 0.5}
         and audit["rare_threshold"] == 0.05, f"Leiden parameters changed: {audit_path}")

    inputs = audit["inputs_sha256"]
    for path in (full, fused):
        verify(path, full_arm["outputs"][path], baseline["output_sha256"][path], inputs[path])
    verify(single, post["prediction_sha256"][single], recorded[single],
           audit["results_sha256"]["T5_SINGLE"])
    truth = pair["truth_path"]
    verify(truth, pair["inputs"][truth])
    data = pair["data_path"]
    need(Path(data).is_file() and pair["inputs"][data] == inputs[data],
         f"Missing H5AD or inconsistent recorded input hash: {data}")
    if hash_h5ad:
        verify(data, inputs[data])
    return (truth, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--hash-h5ad", action="store_true",
                        help="Also read and SHA-256 each original H5AD once")
    args = parser.parse_args()
    run = (args.run or args.root / RUN).resolve()
    manifest = load(run / "MANIFEST.json")
    need(manifest["version"] == "SF05_FULL_REAL10_v1", f"Unknown manifest: {run}")
    evaluation = Path(load(run / "EVALUATION_LATEST.json")["path"]).resolve()
    need(evaluation.parent == run / "evaluations", f"Unexpected evaluation: {evaluation}")
    provenance = load(evaluation / "PROVENANCE.json")
    need(Path(provenance["run"]).resolve() == run and
         provenance["reused_statuses"] == manifest["reused"], "Evaluation/run mismatch")
    pairs = manifest["pairs"]
    scope = Counter((p["dataset"], p["seed"]) for p in pairs)
    need(scope == Counter((d, s) for d in DATASETS for s in SEEDS),
         "Expected exactly the fixed REAL10 datasets x seeds 42,43,44 without duplicates")
    by_key = {(p["dataset"], p["seed"]): p for p in pairs}
    print("Run:", run, "\nEvaluation:", evaluation, flush=True)
    print(f"{'Dataset':<20} " + "   ".join(map(str, SEEDS)), flush=True)
    errors = []
    for ds in DATASETS:
        cells = []
        first_inputs = None
        for seed in SEEDS:
            try:
                paths = check_pair(run, manifest, provenance, by_key[ds, seed], args.hash_h5ad)
                if first_inputs is None:
                    first_inputs = paths
                need(paths == first_inputs, "Reference or H5AD path differs across seeds")
                cells.append("OK")
            except ERRORS as exc:
                cells.append("--")
                errors.append(f"{ds} seed {seed}: {exc}")
        print(f"{ds:<20} " + "   ".join(cells), flush=True)
    for error in errors:
        print(error, file=sys.stderr)
    total = len(pairs)
    print(f"Matched pairs verified: {total-len(errors)}/{total}")
    print("H5AD:", "content SHA-256 verified" if args.hash_h5ad else
          "file presence and historical hash agreement checked; use --hash-h5ad for current content")
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ERRORS as error:
        sys.exit(f"Audit failed: {error}")

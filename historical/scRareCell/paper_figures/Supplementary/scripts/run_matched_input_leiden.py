#!/usr/bin/env python3
"""Score the frozen REAL10 comparison and run a verified, paired Leiden resolution sweep."""
import argparse
import ast
import fcntl
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import os
import sys
import tempfile
import traceback
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# The installer holds an exclusive lock while switching files and running the study.
# Direct invocations hold a shared lock until all spawned workers have exited.
if __name__ == "__main__":
    lock_path = Path(__file__).resolve().parent / ".matched_input_leiden_install.lock"
    try:
        inherited = os.fstat(int(os.environ.get("CREST_SCRIPT_LOCK_FD", "-1")))
        installed = os.path.samestat(inherited, lock_path.stat())
    except (OSError, ValueError):
        installed = False
    if not installed:
        _source_lock = lock_path.open("a")
        fcntl.flock(_source_lock, fcntl.LOCK_SH)

import numpy as np
import pandas as pd

import audit_matched_input_leiden as audit
from _matched_input_leiden import engine, recovery
from _matched_input_leiden.publish import publish

RESOLUTIONS = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0)
DEFAULT = 0.5
SEEDS = audit.SEEDS
CACHE_SCHEMA = 1
THREADS = {"MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "4", "NUMBA_NUM_THREADS": "4"}
CAPTION = """Rare-population recovery on matched CREST representations.
a, Each pair of points shows mean rare-type recovery F1 for CREST and single-resolution Leiden
(k = 10, resolution = 0.5) on the same frozen cell embeddings. Each reference rare type is matched
to the single predicted cluster with the largest Dice overlap among all clusters, before filtering
on predicted rare-cell status. Multiple types can match one cluster. Types are equally weighted
within a dataset and scores are averaged over computational seeds 42, 43 and 44.
b, Single-resolution Leiden on the same k = 10 graph within each dataset and seed. The plotted
points give equal weight to each of the ten datasets. The horizontal reference shows the CREST
mean. The default partition and rare calls were checked against archived predictions. Reference
labels were used for scoring only. Actual rare calls, false positives and false negatives are
provided separately in the source data.
"""


def json_bytes(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def fingerprint(obj):
    return hashlib.sha256(json_bytes(obj)).hexdigest()


def atomic_file(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def program_identity():
    versions = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "scanpy", "anndata", "igraph",
                 "python-igraph", "leidenalg", "torch", "umap-learn", "pynndescent", "numba"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    versions["python"] = list(sys.version_info[:3])
    return {
        "versions": versions, "threads": {k: os.environ.get(k) for k in THREADS},
        "schema": CACHE_SCHEMA, "resolutions": list(RESOLUTIONS),
        "scoring": audit.digest(recovery.__file__), "engine": audit.digest(engine.__file__),
        "driver": audit.digest(__file__),
    }


def prepare_jobs(root, work):
    source = (root / audit.RUN).resolve(strict=True)
    manifest = audit.load(source / "MANIFEST.json")
    ev = Path(audit.load(source / "EVALUATION_LATEST.json")["path"]).resolve(strict=True)
    prov = audit.load(ev / "PROVENANCE.json")
    audit.need(manifest["version"] == "SF05_FULL_REAL10_v1" and
               Path(manifest["root"]).resolve() == root and ev.parent == source / "evaluations"
               and Path(prov["run"]).resolve() == source and prov["reused_statuses"] == manifest["reused"],
               "Evaluation and REAL10 manifest do not agree")
    expected = Counter((d, s) for d in audit.DATASETS for s in SEEDS)
    pairs = manifest["pairs"]
    audit.need(Counter((p["dataset"], p["seed"]) for p in pairs) == expected, "Incomplete REAL10 cohort")
    core = root / "scRareCell"
    versions = program_identity()
    jobs, inputs_by_dataset = [], {}
    print("Checking frozen files and building 30 paired inputs ...", flush=True)
    for pair in pairs:
        ds, seed = pair["dataset"], pair["seed"]
        inputs = audit.check_pair(source, manifest, prov, pair, True)
        audit.need(inputs == inputs_by_dataset.setdefault(ds, inputs), f"Inputs change across seeds: {ds}")
        key = f"{ds}_seed{seed}/POST"
        reuse = manifest["reused"].get(key)
        status = Path(reuse["path"]) if reuse else source / "tasks" / key / "STATUS.json"
        post = audit.load(status)
        audit_path = next(p for p in post["audit_sha256"] if Path(p).name == "replay_audit.json")
        replay = audit.load(audit_path)
        snapshot = replay.get("rng_snapshot")
        if snapshot:
            audit.verify(snapshot, replay["inputs_sha256"][snapshot])
        full = pair["arms"]["FULL"]["prediction"]
        fused = str(Path(full).with_name("embeddings_fused.npy"))
        single = post["predictions"]["T5_SINGLE"]
        lineage = {"dataset": ds, "seed": seed, "display": pair["display"], "post_status": str(status),
                   "replay_audit": audit_path, "replay_sha256": audit.digest(audit_path),
                   "full": full, "full_sha256": audit.digest(full), "single": single,
                   "single_sha256": audit.digest(single), "embedding": fused,
                   "embedding_sha256": audit.digest(fused), "truth": pair["truth_path"],
                   "truth_sha256": audit.digest(pair["truth_path"]), "h5ad": pair["data_path"],
                   "h5ad_sha256": pair["inputs"][pair["data_path"]]}
        jobs.append(dict(pair=pair, replay=replay, full=full, single=single, fused=fused,
                         core=str(core), lineage=lineage, key=fingerprint([versions, lineage, manifest["code_sha256"]]),
                         archive=str(work / "pairs" / f"{ds}_seed{seed}.zip")))
    jobs.sort(key=lambda j: (j["pair"]["dataset"] != "GSE67835", j["pair"]["dataset"], j["pair"]["seed"]))
    return jobs, {"source_run": str(source), "evaluation": str(ev),
                  "manifest_sha256": audit.digest(source / "MANIFEST.json"),
                  "evaluation_provenance_sha256": audit.digest(ev / "PROVENANCE.json"),
                  "renderer_sha256": audit.digest(Path(__file__).with_name("plot_matched_input_leiden.py")),
                  "frozen_code_sha256": manifest["code_sha256"], "analysis": versions}


def get_frames(job):
    return recovery.read_inputs(job["pair"]["truth_path"], job["full"], job["single"])


def add_scores(ref, labels, flags, pair, method, resolution, totals, types):
    row, matches = recovery.score(ref, labels, flags)
    fields = dict(dataset=pair["dataset"], display=pair["display"], seed=int(pair["seed"]),
                  method=method, resolution=resolution)
    totals.append({**fields, **row})
    types.extend({**fields, **match} for match in matches)


def default_scores(jobs, work):
    totals, details = [], []
    for job in jobs:
        ref, full, single = get_frames(job)
        for name, r, frame in (("CREST", None, full), ("Leiden", DEFAULT, single)):
            add_scores(ref, frame.predicted_label, frame.is_rare_pred, job["pair"], name, r, totals, details)
    scores, types = pd.DataFrame(totals), pd.DataFrame(details)
    for path, frame in (("default_scores.csv", scores), ("default_per_type.csv", types)):
        atomic_file(work / path, lambda p: frame.to_csv(p, index=False))
    table = scores.groupby(["display", "method"]).macro_type_f1.mean().unstack()
    table = table[["CREST", "Leiden"]]
    table["CREST_minus_Leiden"] = table.CREST - table.Leiden
    table.loc["Equal-weight mean"] = table.mean()
    print("\nRare-type recovery F1 (archived default pair; seeds averaged):", flush=True)
    print(table.to_string(float_format=lambda x: f"{x:.4f}"), flush=True)
    print("Default source data:", work / "default_scores.csv", flush=True)
    return scores


def cached(job):
    path = Path(job["archive"])
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            if set(archive.namelist()) != {"record.json", "scores.csv", "per_type.csv", "predictions.csv"}:
                return False
            record = json.loads(archive.read("record.json"))
            return record.get("key") == job["key"] and archive.testzip() is None
    except (OSError, ValueError, EOFError, KeyError, RuntimeError, zlib.error, zipfile.BadZipFile):
        return False


def compute_pair(job):
    pair = job["pair"]
    label = f"{pair['dataset']} seed {pair['seed']}"
    try:
        ref, full, single = get_frames(job)
        totals, types = [], []
        cells = pd.DataFrame({"cell_id_obs": full.cell_id_obs,
                              "CREST_label": full.predicted_label, "CREST_rare": full.is_rare_pred})
        add_scores(ref, full.predicted_label, full.is_rare_pred, pair, "CREST", None, totals, types)
        evidence = {}
        seen = []
        for r, labels, flags in engine.sweep(pair, job["fused"], single, job["replay"],
                                             Path(job["core"]), RESOLUTIONS, evidence=evidence):
            r = float(r)
            audit.need(r in RESOLUTIONS and r not in seen, f"Invalid resolution emitted: {r}")
            seen.append(r)
            if r == DEFAULT:
                recoded = pd.factorize(np.asarray(labels).astype(str), sort=False)[0]
                archived = pd.factorize(single.predicted_label.astype(str), sort=False)[0]
                audit.need(np.array_equal(recoded, archived) and
                           np.array_equal(recovery.read_binary(pd.Series(flags)),
                                          recovery.read_binary(single.is_rare_pred)),
                           f"Default Leiden result differs: {label}")
            add_scores(ref, labels, flags, pair, "Leiden", r, totals, types)
            cells[f"Leiden_{r:g}_label"] = np.asarray(labels)
            cells[f"Leiden_{r:g}_rare"] = np.asarray(flags).astype(int)
        audit.need(set(seen) == set(RESOLUTIONS), "Incomplete Leiden resolution sweep")
        def write(path):
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("record.json", json_bytes({"key": job["key"], "lineage": job["lineage"],
                                                           "graph": evidence, "default_reproduced": True}))
                for name, frame in (("scores.csv", pd.DataFrame(totals)), ("per_type.csv", pd.DataFrame(types)),
                                    ("predictions.csv", cells)):
                    archive.writestr(name, frame.to_csv(index=False).encode("utf-8"))
            with zipfile.ZipFile(path) as archive:
                audit.need(archive.testzip() is None, f"Incomplete cache: {path}")
        atomic_file(job["archive"], write)
        return label
    except Exception as exc:
        raise RuntimeError(f"{label}: {exc}") from exc


def compute(jobs, workers):
    todo = [job for job in jobs if not cached(job)]
    completed = len(jobs) - len(todo)
    print(f"Matched-input sweep: {completed}/{len(jobs)} cached", flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        # Replay one complete pair before scheduling the rest.
        first = pool.submit(compute_pair, todo[0]).result()
        completed += 1
        print(f"[{completed}/30] {first}", flush=True)
        active = [pool.submit(compute_pair, job) for job in todo[1:]]
        errors = []
        for future in as_completed(active):
            try:
                label = future.result()
            except Exception as exc:
                errors.append(str(exc))
                print("[PAIR FAILED]", exc, file=sys.stderr, flush=True)
            else:
                completed += 1
                print(f"[{completed}/30] {label}", flush=True)
        if errors:
            raise RuntimeError("Incomplete pairs:\n" + "\n".join(errors))


def export(jobs, provenance, base, figdir):
    from plot_matched_input_leiden import draw
    tables, types, records = [], [], []
    for job in jobs:
        with zipfile.ZipFile(job["archive"]) as archive:
            record = json.loads(archive.read("record.json"))
            audit.need(record["key"] == job["key"] and record["default_reproduced"] is True,
                       "Cache does not match the current inputs")
            records.append(record)
            with archive.open("scores.csv") as stream:
                tables.append(pd.read_csv(stream))
            with archive.open("per_type.csv") as stream:
                types.append(pd.read_csv(stream, keep_default_na=False,
                                         dtype={"reference_type": str, "best_cluster": str}))
    scores = pd.concat(tables, ignore_index=True)
    details = pd.concat(types, ignore_index=True)
    ds_cols = ["dataset", "display", "method", "resolution"]
    key = ["dataset", "seed", "method"]
    default = scores.loc[scores.method.eq("CREST") | scores.resolution.eq(DEFAULT)]
    a, b = default.set_index(key).sort_index(), base.set_index(key).sort_index()
    fields = ["macro_type_f1", "F1", "Precision", "Recall", "MCC", "TP", "FP", "FN", "TN"]
    audit.need(a.index.equals(b.index) and np.allclose(a[fields], b[fields], atol=1e-12, rtol=0),
               "Exported default metrics differ from archived predictions")
    by_ds = scores.groupby(ds_cols, dropna=False, sort=False)[["macro_type_f1","F1","Precision","Recall","MCC"]].mean().reset_index()
    summary = by_ds.groupby(["method","resolution"], dropna=False, sort=False).mean(numeric_only=True).reset_index()
    baseline_ds = by_ds.loc[by_ds.method.eq("CREST") | by_ds.resolution.eq(DEFAULT)]
    comparison = baseline_ds.pivot(index=["dataset", "display"], columns="method", values="macro_type_f1")
    comparison["CREST_minus_Leiden"] = comparison.CREST - comparison.Leiden
    def build(stage):
        data = stage / "source_data"
        data.mkdir()
        for name, frame in (("scores_by_seed", scores), ("recovery_by_type", details),
                            ("means_by_dataset", by_ds), ("means_across_datasets", summary),
                            ("default_paired_recovery", comparison.reset_index()),
                            ("input_pairs", pd.DataFrame([j["lineage"] for j in jobs]))):
            frame.to_csv(data / (name + ".csv"), index=False)
        (stage / "provenance.json").write_text(json.dumps({**provenance, "pairs": records}, indent=2))
        (stage / "caption.txt").write_text(" ".join(CAPTION.splitlines()) + "\n", encoding="utf-8")
        draw(scores, stage)
        for suffix, magic in (("pdf", b"%PDF"), ("png", b"\x89PNG"), ("svg", b"<svg")):
            path = stage / ("matched_input_leiden." + suffix)
            with path.open("rb") as stream:
                audit.need(magic in stream.read(8192), f"Invalid figure: {path}")
    publish(figdir, build)
    print("\nDataset-equal means:", flush=True)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}", na_rep="–"), flush=True)
    print("MAIN:", figdir / "matched_input_leiden.pdf", flush=True)
    print("SOURCE DATA:", figdir / "source_data", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=audit.ROOT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    root = args.root.resolve(strict=True)
    sup = root / "scRareCell/paper_figures/Supplementary"
    work = sup / "runs/matched_input_leiden"
    work.mkdir(parents=True, exist_ok=True)
    for k, v in THREADS.items():
        os.environ[k] = v
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with (work / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs, prov = prepare_jobs(root, work)
        print("WORK:", work, flush=True)
        base = default_scores(jobs, work)
        diagnostic = work / "sweep_diagnostic.txt"
        try:
            for path, expected_hash in prov["frozen_code_sha256"].items():
                audit.verify(path, expected_hash)
            compute(jobs, min(30, args.workers))
        except Exception:
            report = traceback.format_exc()
            path = root / "scRareCell/run_rarecell.py"
            try:
                source = path.read_text(encoding="utf-8")
                node = next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                             and n.name == "unsupervised_leiden_t5"), None)
                if node:
                    report += "\nFrozen candidate function from " + str(path) + "\n" + ast.get_source_segment(source, node)
            except (OSError, SyntaxError, UnicodeError):
                pass
            atomic_file(diagnostic, lambda p: p.write_text(report, encoding="utf-8"))
            print("SWEEP DIAGNOSTIC:", diagnostic, file=sys.stderr, flush=True)
            raise
        export(jobs, prov, base, sup / "figures/matched_input_leiden")
        if diagnostic.is_file():
            diagnostic.unlink()


if __name__ == "__main__":
    main()

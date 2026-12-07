#!/usr/bin/env python3

import argparse
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse


def load_module(path):

    spec = importlib.util.spec_from_file_location(
        "audited_screen",
        path,
    )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod


def dump(path, obj):

    Path(path).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf8",
    )


def prepare(mod, args):

    run = Path(args.run)

    cfg = SimpleNamespace(
        root=args.root,
        project=args.project,
        run=args.run,
        n_cells=0,
    )

    print(
        "[PREPARE] Full annotated GSE139107",
        flush=True,
    )

    # Call the audited prepare() directly.
    # This deliberately avoids preview() and therefore avoids
    # computing a 126k-cell t-SNE.
    mod.prepare(cfg)

    ready = json.loads(
        (
            run
            / "prepared/READY.json"
        ).read_text()
    )

    print("")
    print("[READY]")
    print(
        json.dumps(
            ready,
            indent=2,
        )
    )

    if (
        ready["n_screen"]
        != ready["n_full"]
    ):
        raise RuntimeError(
            "Full preparation did not include all cells"
        )

    print("")
    print(
        "[PASS] Full data:",
        ready["n_screen"],
        "cells",
    )


def run_model(mod, args):

    import anndata as ad
    import torch

    root = Path(args.root)
    run = Path(args.run)

    X, obs, genes = mod.load(
        run
    )

    print("")
    print("=" * 70)
    print("FULL GSE139107")
    print("=" * 70)

    print(
        "cells:",
        X.shape[0],
    )

    print(
        "genes:",
        X.shape[1],
    )

    if X.shape[0] < 100000:
        raise RuntimeError(
            "Expected full atlas >100k cells"
        )


    # ========================================================
    # Build completely label-blind model input.
    # ========================================================

    model_input = (
        run
        / "prepared/model_input_full.h5ad"
    )

    if not model_input.exists():

        print(
            "[WRITE]",
            model_input,
            flush=True,
        )

        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(
                index=obs["model_id"]
                .astype(str)
            ),
            var=pd.DataFrame(
                index=genes.astype(str)
            ),
        )

        # Deliberately no:
        # reference type
        # time
        # library
        # rare truth
        # PT scope
        # markers

        a.write_h5ad(
            model_input,
            compression="gzip",
        )

        del a


    # ========================================================
    # Frozen model
    # ========================================================

    runner = (
        root
        / "scRareCell/run_rarecell.py"
    )

    if not runner.is_file():
        raise FileNotFoundError(
            runner
        )


    model_dir = (
        run
        / "model/scRareCell"
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    command = [
        sys.executable,
        "-u",
        str(runner),

        "GSE139107_Figure5_FULL_"
        + run.name,

        "--data_path",
        str(model_input),

        "--phase1_epochs",
        "30",

        "--phase2_epochs",
        "30",

        "--batch_size",
        "256",

        "--lr",
        "0.2",

        "--tag_num",
        "50",

        "--prune_percent",
        "0.75",

        "--temperature",
        "0.5",

        "--z_dim",
        "128",

        "--seed",
        "42",

        "--save_dir",
        str(model_dir),

        "--print_freq",
        "20",

        "--save_freq",
        "999",
    ]


    signature = {
        "command":
            command,

        "runner_sha256":
            mod.sha(
                runner
            ),

        "model_input_sha256":
            mod.sha(
                model_input
            ),

        "n_cells":
            int(
                X.shape[0]
            ),

        "n_genes":
            int(
                X.shape[1]
            ),
    }


    dump(
        run
        / "audit/model_command_FULL.json",
        signature,
    )


    done = (
        model_dir
        / "SUCCESS_FULL.json"
    )


    if done.exists():

        info = json.loads(
            done.read_text()
        )

        result = Path(
            info["result"]
        )

        if (
            not result.exists()
            or mod.sha(result)
            != info[
                "result_sha256"
            ]
        ):
            raise RuntimeError(
                "Existing SUCCESS_FULL is invalid"
            )

        print(
            "[KEEP] completed model:",
            result,
        )

    else:

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA unavailable. "
                "Preparation is complete; "
                "run model stage on GPU."
            )


        partial = list(
            model_dir.rglob(
                "result.csv"
            )
        )

        if partial:

            raise RuntimeError(
                "Unaudited result.csv already exists. "
                "Inspect model directory before rerunning."
            )


        print("")
        print(
            "[GPU]",
            torch.cuda.get_device_name(0),
        )

        print("")
        print(
            "[MODEL]",
            shlex.join(
                command
            ),
            flush=True,
        )


        logfile = (
            run
            / "logs/model_full.log"
        )


        with open(
            logfile,
            "w",
        ) as log:

            process = subprocess.Popen(
                command,
                cwd=runner.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            for line in process.stdout:

                log.write(
                    line
                )

                log.flush()

                print(
                    line,
                    end="",
                    flush=True,
                )


            rc = (
                process.wait()
            )


        if rc != 0:

            raise RuntimeError(
                f"scRareCell failed with exit code {rc}"
            )


        results = list(
            model_dir.rglob(
                "result.csv"
            )
        )


        if len(results) != 1:

            raise RuntimeError(
                "Expected exactly one result.csv; "
                f"found {len(results)}"
            )


        result = (
            results[0]
        )


        # Exact-ID validation.
        mod.prediction_table(
            result,
            obs,
        )


        dump(
            done,
            {
                "signature":
                    signature,

                "result":
                    str(result),

                "result_sha256":
                    mod.sha(
                        result
                    ),
            },
        )


    # ========================================================
    # POST-HOC ANALYSIS
    #
    # Only NOW use reference labels / time / library.
    # None entered the algorithm.
    # ========================================================

    print("")
    print("=" * 70)
    print("POST-HOC EVALUATION")
    print("=" * 70)


    cluster, rare = (
        mod.prediction_table(
            result,
            obs,
        )
    )


    obs.assign(
        predicted_label=cluster,
        is_rare_pred=rare,
    ).to_csv(
        run
        / "source_data/ID_aligned_predictions_FULL.csv.gz",
        index=False,
    )


    # Only the pre-specified marker genes are loaded here.
    V, marker_genes, blocks = (
        mod.marker_values(
            X,
            genes,
        )
    )


    (
        groups,
        abundance,
        jaccard,
        rare_refs,
        rare_clusters,
        aliases,
        metrics,
    ) = mod.evaluate(
        obs,
        cluster,
        rare,
        V,
        marker_genes,
        blocks,
        None,   # evaluate() does not require an embedding
        run / "source_data",
    )


    metrics[
        "reference_definition"
    ] = (
        "full-atlas annotation frequency <5%; "
        "derived post hoc; full-data descriptive evaluation"
    )

    metrics[
        "analysis_mode"
    ] = (
        "FULL GSE139107"
    )

    dump(
        run
        / "source_data/full_metrics.json",
        metrics,
    )


    # ========================================================
    # PT candidate stage summaries
    # ========================================================

    if len(groups):

        candidates = (
            groups.loc[
                groups[
                    "status"
                ].eq(
                    "PT_candidate"
                )
            ]
            .copy()
        )

    else:

        candidates = (
            pd.DataFrame()
        )


    candidates.to_csv(
        run
        / "source_data/PT_candidates_FULL.csv",
        index=False,
    )


    if len(candidates):

        candidate_names = (
            set(
                candidates[
                    "alias"
                ]
            )
        )

        stage = (
            abundance.loc[
                abundance[
                    "alias"
                ].isin(
                    candidate_names
                )
            ]
            .groupby(
                [
                    "alias",
                    "stage",
                ],
                as_index=False,
            )[
                "fraction_of_pt"
            ]
            .median()
        )

        stage[
            "median_percent_PT"
        ] = (
            100
            * stage[
                "fraction_of_pt"
            ]
        )

        stage.to_csv(
            run
            / "source_data/PT_candidate_stage_medians_FULL.csv",
            index=False,
        )


    print("")
    print(
        "[FULL METRICS]"
    )

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )


    print("")
    print(
        "[PT CANDIDATES]"
    )


    if len(candidates):

        wanted = [
            c
            for c in [
                "alias",
                "predicted_label",
                "n_rare_calls",
                "top_reference",
                "top_purity",
                "pt_cells",
                "pt_purity",
                "libraries_with_ge3_pt_cells",
                "max_library_share",
                "PT_delta_z",
                "Injury_delta_z",
                "Inflam._delta_z",
                "Cycle_delta_z",
            ]
            if c in candidates.columns
        ]


        print(
            candidates[
                wanted
            ]
            .sort_values(
                [
                    "top_reference",
                    "pt_cells",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
            .to_string(
                index=False,
            )
        )

    else:

        print(
            "No PT candidate passed screening criteria."
        )


    stage_file = (
        run
        / "source_data/PT_candidate_stage_medians_FULL.csv"
    )


    if stage_file.exists():

        print("")
        print(
            "[STAGE MEDIANS]"
        )

        print(
            pd.read_csv(
                stage_file
            )
            .to_string(
                index=False,
                float_format=lambda z: f"{z:.3f}",
            )
        )


    print("")
    print(
        "[DONE FULL]",
        run,
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--root",
        required=True,
    )

    p.add_argument(
        "--project",
        required=True,
    )

    p.add_argument(
        "--run",
        required=True,
    )

    p.add_argument(
        "--audited-script",
        required=True,
    )

    p.add_argument(
        "--stage",
        choices=[
            "prepare",
            "model",
        ],
        required=True,
    )

    args = p.parse_args()

    mod = load_module(
        args.audited_script
    )

    if args.stage == "prepare":

        prepare(
            mod,
            args,
        )

    else:

        run_model(
            mod,
            args,
        )


if __name__ == "__main__":
    main()

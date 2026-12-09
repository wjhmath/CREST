"""Command-line interface for running CREST."""

import argparse
import os
import sys


def build_parser():
    parser = argparse.ArgumentParser(
        prog="crest",
        description="CREST: Rare cell population identification from single-cell and spatial omics data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("experiment", nargs="?", help="Experiment folder name for a method run")
    parser.add_argument(
        "--check-input",
        action="store_true",
        help="Inspect input counts and metadata without running the method",
    )
    parser.add_argument(
        "--output-dir",
        "--save_dir",
        dest="save_dir",
        default="crest_output",
        help="Directory in which to create the experiment output folder",
    )
    parser.add_argument(
        "--input",
        "--data_path",
        dest="data_path",
        required=True,
        help="Input AnnData file (.h5ad)",
    )
    parser.add_argument(
        "--modality",
        choices=["rna", "spatial", "proteomics", "precomputed"],
        default="rna",
        help="Input omics modality",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cuda, or cpu",
    )
    parser.add_argument("--phase1_epochs", type=int, default=30)
    parser.add_argument("--phase2_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", default=0.2, type=float)
    parser.add_argument("--temperature", default=0.5, type=float)
    parser.add_argument("--tag_num", default=50, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--n_hvg", type=int, default=2000)
    parser.add_argument("--n_gini", type=int, default=0)
    parser.add_argument("--z_dim", type=int, default=128)
    parser.add_argument("--mask_prob", type=float, default=0.3)
    parser.add_argument("--prune_percent", type=float, default=0.75)
    parser.add_argument("--random_prune_percent", type=float, default=0)
    parser.add_argument(
        "--rare_threshold",
        type=float,
        default=0.05,
        help="Fraction threshold for candidate rare clusters",
    )
    parser.add_argument("--print_freq", default=10, type=int)
    parser.add_argument("--save_freq", default=30, type=int)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_input:
        from .input_data import check_input

        try:
            summary = check_input(args.data_path)
        except (OSError, ValueError) as exc:
            print(f"Input check failed: {exc}", file=sys.stderr)
            return 1
        print(summary)
        return 0

    if not args.experiment:
        parser.error("experiment is required unless --check-input is set")

    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    if args.modality == "rna":
        from .train import run

        run(args)
    else:
        import anndata as ad
        import pandas as pd
        from .model import CREST

        adata = ad.read_h5ad(args.data_path)
        out_dir = os.path.join(args.save_dir, args.experiment)
        os.makedirs(out_dir, exist_ok=True)
        model = CREST(
            adata,
            modality=args.modality,
            device=args.device,
            n_hvg=args.n_hvg,
            n_gini=args.n_gini,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=args.temperature,
            tag_num=args.tag_num,
            prune_percent=args.prune_percent,
            random_prune_percent=args.random_prune_percent,
            z_dim=args.z_dim,
            mask_prob=args.mask_prob,
            rare_threshold=args.rare_threshold,
            seed=args.seed,
            num_workers=args.num_workers,
        )
        adata = model.fit_predict()
        pd.DataFrame(
            {
                "cell_id_obs": adata.obs_names.astype(str),
                "predicted_cluster": adata.obs["crest_cluster"].astype(str).values,
                "is_rare_pred": adata.obs["crest_is_rare"].astype(int).values,
            }
        ).to_csv(os.path.join(out_dir, "result.csv"), index=False)
        adata.write_h5ad(os.path.join(out_dir, "crest_results.h5ad"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for explicitly running the CREST method."""

import argparse
import os
import sys


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m crest",
        description="Run the CREST rare cell detection method.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("experiment", nargs="?", help="Experiment folder name for a method run")
    parser.add_argument("--check-input", action="store_true",
                        help="Inspect input counts and metadata without running the method")
    parser.add_argument("--output-dir", "--save_dir", dest="save_dir", default="save_dir",
                        help="Directory in which to create the experiment output folder")
    parser.add_argument("--input", "--data_path", dest="data_path", required=True,
                        help="Input AnnData file (.h5ad)")
    parser.add_argument('--phase1_epochs', type=int, default=30)
    parser.add_argument('--phase2_epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', default=0.2, type=float)
    parser.add_argument('--temperature', default=0.5, type=float)
    parser.add_argument('--tag_num', default=50, type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--n_hvg', type=int, default=2000)
    parser.add_argument('--n_gini', type=int, default=0)
    parser.add_argument('--z_dim', type=int, default=128)
    parser.add_argument('--mask_prob', type=float, default=0.3)
    parser.add_argument('--prune_percent', type=float, default=0.75)
    parser.add_argument('--random_prune_percent', type=float, default=0)
    parser.add_argument('--rare_threshold', type=float, default=0.05,
                        help='Fraction threshold for rare cluster definition')
    parser.add_argument('--print_freq', default=10, type=int)
    parser.add_argument('--save_freq', default=30, type=int)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_input:
        from .input_data import check_input

        try:
            summary = check_input(args.data_path)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"Input check passed: {summary['cells']} cells by {summary['genes']} genes ({summary['dtype']}).")
        print(f"Reference cell types: {summary['labels']}")
        print(f"Rare-cell reference: {summary['rare_labels']}")
        print(f"Result cell IDs: {summary['cell_ids']}")
        for warning in summary["warnings"]:
            print(f"Warning: {warning}", file=sys.stderr)
        return
    if args.experiment is None:
        parser.error("provide an experiment name to run CREST, or use --check-input")
    del args.check_input

    # Configure the explicit run before importing the numerical libraries.
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from .train import run

    run(args)

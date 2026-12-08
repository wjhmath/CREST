"""Command-line interface for explicitly running the CREST method."""

import argparse
import os


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m crest", description="Run the CREST rare cell detection method.")
    parser.add_argument('experiment', type=str)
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
    args = build_parser().parse_args(argv)

    # Configure the explicit run before importing the numerical libraries.
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from .train import run

    run(args)

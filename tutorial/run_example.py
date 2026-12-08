#!/usr/bin/env python3
"""Run a CREST tutorial from its locked source tables."""

import argparse
import sys
import tarfile
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from crest_examples import CASES
    from crest_examples.io import begin_output, read_inputs, write_outputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Frozen release tar.gz")
    source.add_argument("--data-root", type=Path, help="Extracted release payload directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    case = CASES[args.case]
    try:
        begin_output(case, args.output)
        tables, hashes = read_inputs(case, archive=args.archive, data_root=args.data_root)
        summary, figure = case.analyze(tables)
        write_outputs(case, args.output, hashes, summary, figure)
    except (KeyError, ValueError, OSError, tarfile.TarError) as error:
        parser.error(str(error))
    print(summary.to_string(index=False))
    print("PASS: summary.csv, plot.png, validation.json")


if __name__ == "__main__":
    main()

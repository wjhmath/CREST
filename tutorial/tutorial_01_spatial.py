"""Run the Figure 7 centroid tutorial using verified frozen inputs."""

import argparse
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("CREST_DATA_ROOT"),
                        help="Root containing the relative paths in config/frozen_inputs.tsv")
    parser.add_argument("--output", type=Path, required=True, help="Directory for plots, tables and the validation report")
    args = parser.parse_args()
    if args.data_root is None:
        parser.error("Set --data-root or CREST_DATA_ROOT")
    args.output.mkdir(parents=True, exist_ok=True)

    # Also make the sibling package available when Python runs in isolated mode.
    sys.path.insert(0, str(HERE))
    from crest_spatial.analysis import align_cells, summarize_clusters, summarize_regions
    from crest_spatial.inputs import load_frozen_inputs
    from crest_spatial.plots import render_regions, render_whole_section
    from crest_spatial.results import ROI_CENTROIDS, WHOLE_SECTION, write_results

    inputs = load_frozen_inputs(args.data_root, HERE.parent / "config" / "frozen_inputs.tsv")
    cells = align_cells(inputs)
    clusters = summarize_clusters(cells)
    regions = summarize_regions(cells, clusters, inputs.rois)
    render_whole_section(cells, clusters, regions, args.output / WHOLE_SECTION)
    render_regions(cells, clusters, regions, args.output / ROI_CENTROIDS)
    report = write_results(args.output, inputs, cells, clusters, regions)
    print(clusters.counts.to_string(index=False))
    print(regions.counts.to_string(index=False))
    print(f"PASS: {len(cells):,} cells, {report.name}")


if __name__ == "__main__":
    main()

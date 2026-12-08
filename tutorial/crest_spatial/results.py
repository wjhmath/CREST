"""Save the verified statistics and input checksums for the tutorial."""

import json
from pathlib import Path
import tempfile


WHOLE_SECTION = "f7_whole_section.png"
ROI_CENTROIDS = "f7_roi_centroids.png"
OVERLAP_COUNTS = "f7_overlap_counts.csv"
ROI_COUNTS = "f7_roi_counts.csv"
VALIDATION = "tutorial_validation.json"


def _write_report(output: Path, contents: dict) -> Path:
    report = output / VALIDATION
    temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output,
                                            prefix=f".{VALIDATION}.", delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(json.dumps(contents, indent=2) + "\n")
        path.replace(report)
    finally:
        path.unlink(missing_ok=True)
    return report


def begin_output(output: Path) -> None:
    """Mark the report as in progress before writing outputs for this run."""

    output.mkdir(parents=True, exist_ok=True)
    _write_report(output, {"status": "IN_PROGRESS", "figure": "F7"})


def write_results(output: Path, inputs, cells, clusters, regions) -> Path:
    """Write the two count tables and the Figure 7 tutorial validation record."""

    begin_output(output)
    for image in (WHOLE_SECTION, ROI_CENTROIDS):
        if not (output / image).is_file():
            raise FileNotFoundError(f"Missing output {image}. Render both plots before writing the report.")
    clusters.counts.to_csv(output / OVERLAP_COUNTS, index=False)
    regions.counts.to_csv(output / ROI_COUNTS, index=False)
    validation = {
        "status": "PASS",
        "figure": "F7",
        "cells": len(cells),
        "stored_clusters": int(cells["cluster42"].nunique()),
        "files": inputs.verified,
        "whole_section_counts": clusters.counts.to_dict(orient="records"),
        "roi_counts": regions.counts.to_dict(orient="records"),
    }
    return _write_report(output, validation)

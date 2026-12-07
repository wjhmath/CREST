"""Save the verified statistics and input checksums for the tutorial."""

import json
from pathlib import Path


WHOLE_SECTION = "f7_whole_section.png"
ROI_CENTROIDS = "f7_roi_centroids.png"
OVERLAP_COUNTS = "f7_overlap_counts.csv"
ROI_COUNTS = "f7_roi_counts.csv"
VALIDATION = "tutorial_validation.json"


def write_results(output: Path, inputs, cells, clusters, regions) -> Path:
    """Write the two count tables and the Figure 7 tutorial validation record."""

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
    report = output / VALIDATION
    report.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    return report

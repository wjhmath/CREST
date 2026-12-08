"""Resolve and verify the three frozen inputs before reading their columns."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd


INPUTS = {
    "cells": ("ALL_CELL_DISPLAY.csv.gz", "1d30b0bc06c49af03f09e2cdbedc301607f5f599150b58a67599fe13c7ceafd0"),
    "reference": ("ALLEN_COMPUTATIONAL_REFERENCE.csv.gz", "8a7a0a444955e51bbd624eb5932c8ff1d3d5cba5e30c0799ead37b6c91651de8"),
    "roi": ("ROI_GEOMETRY.json", "db39c97ad8a8dd4216eb5c4ea7ae4c8ed180896e6f6d3b5d0ddab2b3574f269e"),
}
XY = ["x_centroid", "y_centroid"]
FROZEN_INPUT_MANIFEST = Path(__file__).resolve().parents[2] / "paper" / "manifests" / "frozen_inputs.tsv"


@dataclass(frozen=True)
class FrozenInputs:
    cells: pd.DataFrame
    reference: pd.DataFrame
    rois: dict[int, dict]
    verified: dict[str, dict[str, str]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_input(root: Path, rows: list[dict[str, str]], name: str, digest: str) -> Path:
    # Two Figure 7 stages contain byte-identical copies of some inputs.
    candidates = []
    for row in rows:
        relative = Path(row["path"])
        if relative.name != name or row["sha256"] != digest:
            continue
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a relative frozen path for {name}")
        candidates.append(root / relative)
    for candidate in candidates:
        if candidate.is_file() and _sha256(candidate) == digest:
            return candidate
    raise ValueError(f"No file with the pinned SHA-256 was found for {name}. Check the data root and manifest.")


def load_frozen_inputs(data_root: Path, manifest: Path = FROZEN_INPUT_MANIFEST) -> FrozenInputs:
    """Find Figure 7 files under a caller-supplied root and verify their SHA-256."""

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle, delimiter="\t") if row["figure"] == "F7"]
    paths = {key: _find_input(data_root, rows, name, digest) for key, (name, digest) in INPUTS.items()}
    verified = {key: {"file": name, "sha256": digest} for key, (name, digest) in INPUTS.items()}
    cells = pd.read_csv(paths["cells"], usecols=["model_id", "cluster42", *XY])
    reference = pd.read_csv(paths["reference"], usecols=["model_id", "subclass_id", "subclass_q"])
    roi_entries = json.loads(paths["roi"].read_text(encoding="utf-8"))
    return FrozenInputs(cells, reference, {entry["cluster"]: entry for entry in roi_entries}, verified)

"""Align saved cell annotations and check the whole-section and window counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inputs import FrozenInputs, XY


GROUPS = {25: ("Car3 Glut", "CS20230722_SUBC_001"), 27: ("CHOR", "CS20230722_SUBC_325")}
WINDOW_UM = 600


@dataclass(frozen=True)
class ClusterSummary:
    masks: dict[int, tuple[pd.Series, pd.Series]]
    counts: pd.DataFrame


@dataclass(frozen=True)
class RegionSummary:
    bounds: dict[int, tuple[float, float, float, float]]
    masks: dict[int, pd.Series]
    counts: pd.DataFrame


def align_cells(inputs: FrozenInputs) -> pd.DataFrame:
    """Join the coordinate and reference tables by cell identifier."""

    if inputs.cells["model_id"].isna().any() or inputs.reference["model_id"].isna().any():
        raise ValueError("Cell identifiers must be present in both frozen tables")
    cells = inputs.cells.merge(inputs.reference, on="model_id", how="outer", validate="one_to_one", indicator=True)
    if not (len(cells) == 62_455 and cells["_merge"].eq("both").all() and cells["cluster42"].nunique() == 29):
        raise ValueError("The frozen coordinate and reference tables do not match the expected cell and cluster counts")
    if not np.isfinite(cells[XY + ["subclass_q"]].to_numpy(dtype=float)).all():
        raise ValueError("Coordinates and reference support scores must be finite")
    return cells.drop(columns="_merge")


def summarize_clusters(cells: pd.DataFrame) -> ClusterSummary:
    """Compare the two saved CREST clusters with supported Allen reference labels."""

    masks = {}
    rows = []
    for cluster, (label, subclass_id) in GROUPS.items():
        assigned = cells["cluster42"].eq(cluster)
        supported = cells["subclass_id"].eq(subclass_id) & cells["subclass_q"].ge(0.8)
        masks[cluster] = (assigned, supported)
        rows.append({
            "cluster": f"C{cluster}",
            "allen_reference": label,
            "crest_cluster": int(assigned.sum()),
            "reference_highlight": int(supported.sum()),
            "overlap": int((assigned & supported).sum()),
        })
    counts = pd.DataFrame(rows)
    count_columns = ["crest_cluster", "reference_highlight", "overlap"]
    if counts[count_columns].values.tolist() != [[468, 384, 379], [153, 134, 133]]:
        raise ValueError(f"Whole-section counts differ from Figure 7a: {counts.to_dict('records')}")
    return ClusterSummary(masks, counts)


def summarize_regions(cells: pd.DataFrame, clusters: ClusterSummary, rois: dict[int, dict]) -> RegionSummary:
    """Select both saved windows using inclusive coordinate bounds."""

    bounds = {}
    masks = {}
    rows = []
    half_width = WINDOW_UM / 2
    for cluster, (assigned, _) in clusters.masks.items():
        x, y = rois[cluster]["centre_um"]
        left, right, top, bottom = x - half_width, x + half_width, y - half_width, y + half_width
        bounds[cluster] = (left, right, top, bottom)
        inside = cells[XY[0]].between(left, right) & cells[XY[1]].between(top, bottom)
        masks[cluster] = inside
        total, hits = int(inside.sum()), int((assigned & inside).sum())
        if hits != rois[cluster]["target_in_box"]:
            raise ValueError(f"C{cluster} target count does not match the frozen window geometry")
        rows.append({
            "cluster": f"C{cluster}",
            "width_um": WINDOW_UM,
            "height_um": WINDOW_UM,
            "all_cells": total,
            "crest_cluster": hits,
        })
    counts = pd.DataFrame(rows)
    if counts[["all_cells", "crest_cluster"]].values.tolist() != [[1012, 125], [1268, 141]]:
        raise ValueError(f"Window counts differ from Figure 7b: {counts.to_dict('records')}")
    return RegionSummary(bounds, masks, counts)

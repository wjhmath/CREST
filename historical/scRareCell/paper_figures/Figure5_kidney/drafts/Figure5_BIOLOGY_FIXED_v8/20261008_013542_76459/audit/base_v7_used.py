#!/usr/bin/env python3

"""
Figure 5:
A = spatial strip.
B-F = one primary chart per panel.

Read-only reuse of successful v6 source tables.
No model rerun.
No expression-matrix reload.
No signature refitting.
No threshold selection.
Python >= 3.9.
"""

import argparse
import hashlib
import json
import re

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.text import Text


# ============================================================
# Display definitions
# ============================================================

MM = 1 / 25.4

BLUE = "#176B8E"
TEAL = "#58A6AC"
INK = "#283337"
GRAY = "#E2E6E6"

# Display reconstruction of the previously used reference palette.
# This does not alter reference labels.
PAL = {
    "Pod": "#91201D",
    "Glom-EC": "#D85C77",

    "PTS1": "#D3D3D3",
    "PTS2": "#B0CE9E",
    "PTS3": "#3F6A56",

    "Inj_PT": "#F67655",
    "FR_PT": "#69136B",

    "DTL": "#229CFB",
    "TAL": "#C8E5F8",

    "DCT": "#F176BD",
    "CNT": "#E2AAD3",

    "PC": "#F5D3DD",
    "ICA": "#F7C3C6",
    "ICB": "#F49EB4",

    "Uro": "#2D2C4C",
    "PEC": "#7A5662",

    "EC": "#D0A69B",
    "Fib": "#F0B249",
    "Per-SMC": "#B7AA5F",
    "Immune": "#CC5C36",
}

PT = ["PTS1", "PTS2", "PTS3", "Inj_PT", "FR_PT"]
REFORDER = PT + [x for x in PAL if x not in PT]

STATES = [1, 17, 8, 12, 15]

SCOL = {
    1: "#D78068",
    17: "#C8A246",
    8: BLUE,
    12: "#167E88",
    15: "#8E80A6",
}

STAGE = [
    "control", "4hours", "12hours",
    "2days", "14days", "6weeks",
]

TLAB = ["Ctrl", "4 h", "12 h", "2 d", "14 d", "6 wk"]

GROUPS = [
    "Ctrl", "Ctrl+dox", "8 h", "24 h",
    "48 h IRI", "48 h contra",
    "6 d", "12 d", "28 d",
]

GLAB = [
    "Ctrl", "+dox", "8 h", "24 h",
    "48 h\nIRI", "48 h\ncontra",
    "6 d", "12 d", "28 d",
]

BCOLS = [
    r"C1$^{r}$", "C17", "C8", "C12", "C15",
    "Other PTS1", "Other PTS2", "Other PTS3",
    "Other NewPT1", "Other NewPT2",
]

BLAB = [
    "C1r", "C17", "C8", "C12", "C15",
    "S1", "S2", "S3", "New1", "New2",
]

# Previously fixed Day14R ROI, unchanged.
ROI = (1600., 1900., 3500., 4400.)

CMAP = LinearSegmentedColormap.from_list(
    "blue",
    [
        "#F7FAFB", "#D6EAF0", "#98CBD7",
        "#4C9EB7", BLUE, "#11455F",
    ],
)

ZMAP = LinearSegmentedColormap.from_list(
    "gene_z",
    ["#155D82", "#398FA7", "#ABD4D6", "#FFF2AE"],
)


# ============================================================
# Input verification
# ============================================================

def need(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as handle:
        for block in iter(
            lambda: handle.read(4 * 1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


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


def boolean(series):
    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    yes = {"true", "1", "1.0", "t", "yes"}
    no = {"false", "0", "0.0", "f", "no"}

    need(
        not (set(values) - yes - no),
        "Invalid Boolean column: " + str(series.name),
    )

    return values.isin(yes).to_numpy()


def ids(series, section):
    pattern = re.compile(
        r"^(?:" + re.escape(section) + r"_)?([0-9]+)$"
    )

    output = []

    for value in series.astype(str):
        match = pattern.fullmatch(value)

        need(
            match is not None,
            "Unexpected cell ID: " + value,
        )

        output.append(
            section + "_" + match.group(1)
        )

    need(
        pd.Index(output).is_unique,
        "Duplicate cell IDs",
    )

    return np.asarray(output)


class Read:
    def __init__(self):
        self.hashes = {}

    def path(self, path, expected=None):
        path = Path(path)

        need(
            path.is_file(),
            "Missing input: " + str(path),
        )

        digest = sha(path)

        need(
            expected is None or expected == digest,
            "SHA256 mismatch: " + str(path),
        )

        self.hashes[str(path)] = digest
        return path

    def csv(self, path, **kwargs):
        return pd.read_csv(
            self.path(path), **kwargs
        )

    def js(self, path):
        return json.loads(
            self.path(path).read_text(encoding="utf8")
        )

    def finish(self, out):
        for path, digest in self.hashes.items():
            need(
                sha(path) == digest,
                "Input changed during run: " + path,
            )

        dump(
            out / "audit/INPUT_SHA256.json",
            self.hashes,
        )


# ============================================================
# Spatial data:
# original IDs, original gate, original score, saved cutoff
# ============================================================

def load_spatial(
    reader, root, source, cal, rule, section, manifest
):
    name = "Xenium_" + section + "_cells.csv.gz"

    need(
        name in manifest,
        "Frozen manifest entry missing: " + name,
    )

    frozen_path = reader.path(
        root
        / "frozen/Figure5_Kidney_FINAL_20261006/source_data"
        / name,
        manifest[name]["sha256"],
    )

    frozen = pd.read_csv(
        frozen_path,
        dtype={"cell": str},
        keep_default_na=False,
    )

    author = reader.csv(
        root
        / "author_sources/Xuanyuan_small_exact"
        / (
            section
            + "_AUTHOR_EXACT_annotation_coordinates.csv.gz"
        ),
        dtype={"cell_id": str},
        keep_default_na=False,
    )

    need(
        {
            "cell", "x_um", "y_um",
            "Failed_C8_score", "FIXED_C8_high", "is_PT",
        }.issubset(frozen),
        "Frozen schema changed",
    )

    need(
        {
            "cell_id", "x_centroid", "y_centroid",
            "y_true", "celltype_plot",
        }.issubset(author),
        "Reference schema changed",
    )

    need(
        author.y_true.eq(author.celltype_plot).all(),
        "Reference exports disagree",
    )

    author_ids = ids(author.cell_id, section)
    frozen_ids = ids(frozen.cell, section)

    index = pd.Index(
        frozen_ids
    ).get_indexer(author_ids)

    need(
        len(author) == len(frozen)
        and np.all(index >= 0),
        "Incomplete cell-ID alignment",
    )

    frozen = (
        frozen.iloc[index]
        .reset_index(drop=True)
    )

    xy = author[
        ["x_centroid", "y_centroid"]
    ].to_numpy(float)

    fxy = frozen[
        ["x_um", "y_um"]
    ].to_numpy(float)

    need(
        np.isfinite(xy).all()
        and np.isfinite(fxy).all(),
        "Invalid coordinates",
    )

    need(
        np.max(np.abs(xy - fxy)) < 1e-3,
        "ID-aligned coordinates disagree",
    )

    labels = author.celltype_plot.to_numpy(str)

    need(
        not (set(labels) - set(PAL)),
        "Unknown reference cell types",
    )

    score = pd.to_numeric(
        frozen.Failed_C8_score,
        errors="raise",
    ).to_numpy(float)

    gate = boolean(frozen.is_PT)
    old = boolean(frozen.FIXED_C8_high)

    need(
        np.isfinite(score).all()
        and np.all(~old | gate),
        "Invalid frozen scores/calls",
    )

    pred = (
        gate
        & (score >= float(rule["threshold"]))
    )

    need(
        pred.any() and old.any(),
        "Empty spatial calls",
    )

    # Verify the saved calibrated result.
    # Do not choose a new threshold.
    saved = reader.csv(
        cal
        / (
            section
            + "_reference_calibrated_calls.csv.gz"
        ),
        dtype={"cell_id": str},
        keep_default_na=False,
    )

    saved_index = pd.Index(
        ids(saved.cell_id, section)
    ).get_indexer(author_ids)

    need(
        len(saved) == len(author)
        and np.all(saved_index >= 0),
        "Saved calibration ID mismatch",
    )

    key = (
        "Reference_calibrated"
        if section == "Day14R"
        else "Same_absolute_cutoff"
    )

    need(
        np.array_equal(
            boolean(saved.iloc[saved_index][key]),
            pred,
        ),
        "Saved calibrated calls changed",
    )

    # Ensure cached v6 neighbourhoods used these same cells/calls.
    cached = reader.csv(
        source
        / "source_data"
        / (section + "_aligned.csv.gz"),
        dtype={"cell_id": str},
        keep_default_na=False,
    )

    cached_index = pd.Index(
        ids(cached.cell_id, section)
    ).get_indexer(author_ids)

    need(
        len(cached) == len(author)
        and np.all(cached_index >= 0),
        "v6 aligned cache mismatch",
    )

    cached = cached.iloc[cached_index]

    need(
        np.array_equal(
            boolean(cached.Calibrated), pred
        ),
        "v6 used different calibrated calls",
    )

    need(
        np.array_equal(
            boolean(cached.mapped_PT_gate), gate
        ),
        "v6 used a different PT gate",
    )

    need(
        np.array_equal(
            cached.reference.to_numpy(str), labels
        ),
        "v6 used different reference labels",
    )

    need(
        np.allclose(
            cached[["x_um", "y_um"]].to_numpy(float),
            xy,
            rtol=0,
            atol=1e-3,
        ),
        "v6 coordinate mismatch",
    )

    need(
        np.allclose(
            cached.C8_score.to_numpy(float),
            score,
            rtol=0,
            atol=1e-6,
        ),
        "v6 score mismatch",
    )

    return dict(
        section=section,
        ids=author_ids,
        xy=xy,
        labels=labels,
        score=score,
        gate=gate,
        old=old,
        pred=pred,
    )


# ============================================================
# E: exact, tie-aware Precision–Recall curves
# ============================================================

def pr_data(data, out):
    # Keep the same original mapped-PT gate for everything.
    y = (
        data["labels"][data["gate"]] == "FR_PT"
    ).astype(int)

    score = data["score"][data["gate"]]

    need(
        0 < y.sum() < len(y),
        "PR curve needs both reference classes",
    )

    order = np.argsort(
        -score, kind="mergesort"
    )

    sorted_score = score[order]
    sorted_y = y[order]

    # A threshold cannot split cells with identical scores.
    ends = np.r_[
        np.flatnonzero(
            sorted_score[:-1] != sorted_score[1:]
        ),
        len(sorted_score) - 1,
    ]

    tp = np.cumsum(sorted_y)[ends]
    n = ends + 1

    precision = tp / n
    recall = tp / y.sum()

    curve = pd.DataFrame(
        dict(
            threshold=sorted_score[ends],
            n_called=n,
            TP=tp,
            precision=precision,
            recall=recall,
        )
    )

    curve.to_csv(
        out
        / "source_data"
        / ("E_" + data["section"] + "_PR_curve.csv"),
        index=False,
    )

    markers = []

    for key in ["old", "pred"]:
        mask = data[key][data["gate"]]

        true_positive = int(
            (mask & (y == 1)).sum()
        )
        false_positive = int(
            (mask & (y == 0)).sum()
        )
        false_negative = int(
            (~mask & (y == 1)).sum()
        )

        markers.append(
            dict(
                section=data["section"],
                method=(
                    "Frozen" if key == "old"
                    else "Calibrated"
                ),
                n_pred=int(mask.sum()),
                n_truth=int(y.sum()),
                TP=true_positive,
                FP=false_positive,
                FN=false_negative,

                precision=(
                    true_positive
                    / (true_positive + false_positive)
                ),

                recall=(
                    true_positive
                    / (true_positive + false_negative)
                ),

                F1=(
                    2 * true_positive
                    / (
                        2 * true_positive
                        + false_positive
                        + false_negative
                    )
                ),

                Jaccard=(
                    true_positive
                    / (
                        true_positive
                        + false_positive
                        + false_negative
                    )
                ),
            )
        )

    return dict(
        recall=np.r_[0., recall],
        precision=np.r_[1., precision],
        markers=markers,
        AP=float(
            np.sum(
                np.diff(np.r_[0., recall])
                * precision
            )
        ),
    )


# ============================================================
# Load and verify existing source tables
# ============================================================

def prepare(reader, args, source):
    src = source / "source_data"

    rule = reader.js(
        args.cal / "calibration_rule.json"
    )

    need(
        rule.get("target_reference") == "FR_PT"
        and rule.get(
            "primary_selection_metric"
        ) == "Jaccard",
        "Unexpected calibration rule",
    )

    need(
        np.isfinite(float(rule["threshold"]))
        and abs(
            float(rule["threshold"]) - .2977436
        ) < 1e-12,
        "Not the saved 0.2977436 operating point",
    )

    manifest = reader.js(
        args.root
        / "frozen/Figure5_Kidney_FINAL_20261006"
        / "audit/SOURCE_MANIFEST.json"
    )

    spatial = [
        load_spatial(
            reader,
            args.root,
            source,
            args.cal,
            rule,
            section,
            manifest,
        )
        for section in ["Day14R", "Day14L"]
    ]

    # --------------------------------------------------------
    # B: use actual detection percentages already calculated
    # --------------------------------------------------------

    mean = reader.csv(
        src / "B_mean_expression.csv",
        index_col=0,
    )

    z = reader.csv(
        src / "B_mean_expression_gene_z.csv",
        index_col=0,
    )

    detected = reader.csv(
        src / "B_detection_percent.csv",
        index_col=0,
    )

    for table in [mean, z, detected]:
        need(
            table.index.is_unique
            and list(table.columns) == BCOLS,
            "Marker table schema changed",
        )

        need(
            table.index.equals(mean.index)
            and np.isfinite(
                table.to_numpy(float)
            ).all(),
            "Marker table alignment/values invalid",
        )

    need(
        np.all(
            (detected.to_numpy() >= 0)
            & (detected.to_numpy() <= 100)
        ),
        "Detection percentages outside 0–100",
    )

    mean_values = mean.to_numpy(float)
    sd = mean_values.std(
        axis=1, keepdims=True
    )

    calculated_z = (
        mean_values
        - mean_values.mean(
            axis=1, keepdims=True
        )
    ) / np.where(sd > 1e-9, sd, 1)

    need(
        np.allclose(
            calculated_z, z, atol=1e-7
        ),
        "Cached marker z-score mismatch",
    )

    signature_name = (
        "GSE139107_frozen_signatures.csv"
    )

    signature = pd.read_csv(
        reader.path(
            args.root
            / "frozen/Figure5_Kidney_FINAL_20261006"
            / "source_data"
            / signature_name,
            manifest[signature_name]["sha256"],
        )
    )

    genes = []
    blocks = []

    for state in [
        "Acute_C1", "Prolif_C17",
        "Failed_C8", "PTS3_C12",
    ]:
        selected = signature.loc[
            signature.state.eq(state)
            & signature.direction.eq("positive")
        ].copy()

        selected["effect_d"] = pd.to_numeric(
            selected.effect_d,
            errors="raise",
        )

        selected = (
            selected.sort_values(
                ["effect_d", "gene"],
                ascending=[False, True],
            )
            .head(6)
        )

        need(
            len(selected) == 6,
            "Insufficient frozen marker genes",
        )

        for gene in selected.gene.astype(str):
            if gene.upper() not in {
                value.upper() for value in genes
            }:
                genes.append(gene)

        blocks.append(len(genes))

    need(
        list(
            mean.index.astype(str).str.upper()
        )
        == [gene.upper() for gene in genes],
        "Marker selection changed",
    )

    # --------------------------------------------------------
    # C: same five disjoint populations, same 24 libraries
    # --------------------------------------------------------

    temporal = reader.csv(
        src / "C_RNA_library_prevalence.csv",
        dtype={"library": str},
    )

    need(
        set(temporal.cluster) == set(STATES),
        "Unexpected discovery states",
    )

    libraries = (
        temporal[["library", "stage"]]
        .drop_duplicates()
    )

    need(
        libraries.library.is_unique
        and len(libraries) == 24
        and set(libraries.stage) == set(STAGE),
        "Discovery library mapping mismatch",
    )

    libraries["_t"] = libraries.stage.map(
        dict(zip(STAGE, range(6)))
    )

    libraries = (
        libraries.sort_values(["_t", "library"])
        .reset_index(drop=True)
    )

    need(
        not temporal.duplicated(
            ["cluster", "library"]
        ).any(),
        "Duplicate discovery abundance rows",
    )

    need(
        temporal.groupby("library")
        .n_PT.nunique().eq(1).all()
        and temporal.n_PT.gt(0).all(),
        "Invalid PT denominators",
    )

    need(
        np.allclose(
            100 * temporal.n_target / temporal.n_PT,
            temporal.percent,
            atol=1e-7,
        ),
        "Discovery abundance mismatch",
    )

    time_matrix = (
        temporal.pivot(
            index="cluster",
            columns="library",
            values="percent",
        )
        .reindex(
            index=STATES,
            columns=libraries.library,
        )
        .to_numpy(float)
    )

    need(
        np.isfinite(time_matrix).all()
        and np.all(time_matrix >= 0)
        and np.all(
            time_matrix.sum(axis=0) <= 100 + 1e-7
        ),
        "Invalid stacked proportions",
    )

    # --------------------------------------------------------
    # D: all previously stable external candidates
    # --------------------------------------------------------

    external = reader.csv(
        src / "D_ALL_stable_candidates_percent.csv",
        index_col=0,
    )

    external.index = pd.Index(
        pd.to_numeric(
            external.index, errors="raise"
        ).astype(int)
    )

    abundance_name = (
        "GSE207020_library_abundance.csv"
    )

    abundance = pd.read_csv(
        reader.path(
            args.root
            / "frozen/Figure5_Kidney_FINAL_20261006"
            / "source_data"
            / abundance_name,
            manifest[abundance_name]["sha256"],
        )
    )

    groups_name = "GSE207020_groups.csv"

    groups = pd.read_csv(
        reader.path(
            args.root
            / "frozen/Figure5_Kidney_FINAL_20261006"
            / "source_data"
            / groups_name,
            manifest[groups_name]["sha256"],
        )
    )

    external_states = [23, 20] + sorted(
        set(
            groups.loc[
                boolean(groups.stable), "cluster"
            ].astype(int)
        )
        - {23, 20}
    )

    external_libraries = (
        abundance[["sample", "group"]]
        .drop_duplicates()
    )

    need(
        external_libraries["sample"].is_unique
        and len(external_libraries) == 25
        and set(external_libraries.group)
        == set(GROUPS),
        "External sample mapping changed",
    )

    external_libraries["_t"] = (
        external_libraries.group.map(
            dict(zip(GROUPS, range(9)))
        )
    )

    external_libraries = (
        external_libraries.sort_values(
            ["_t", "sample"]
        )
        .reset_index(drop=True)
    )

    external = external.reindex(
        index=external_states,
        columns=external_libraries["sample"],
    )

    expected = (
        abundance.pivot(
            index="cluster",
            columns="sample",
            values="percent_sample",
        )
        .reindex(
            index=external_states,
            columns=external_libraries["sample"],
        )
    )

    need(
        np.isfinite(
            external.to_numpy()
        ).all()
        and np.allclose(
            external, expected, atol=1e-7
        ),
        "External abundance cache mismatch",
    )

    need(
        np.all(
            (external.to_numpy() >= 0)
            & (external.to_numpy() <= 100)
        ),
        "Invalid external percentages",
    )

    # --------------------------------------------------------
    # F: use existing k=30 results; no new parameter selection
    # --------------------------------------------------------

    neighbourhood = reader.csv(
        src
        / "F_neighbourhood_composition_enrichment.csv"
    )

    neighbourhood = neighbourhood.loc[
        neighbourhood.k.eq(30)
    ].copy()

    need(
        not neighbourhood.duplicated(
            ["section", "group", "reference"]
        ).any(),
        "Duplicate neighbourhood records",
    )

    effects = []

    for data in spatial:
        for group in ["C8", "Other"]:
            selected = neighbourhood.loc[
                neighbourhood.section.eq(
                    data["section"]
                )
                & neighbourhood.group.eq(group)
            ]

            need(
                set(selected.reference) == set(REFORDER)
                and len(selected) == len(REFORDER),
                "Incomplete neighbourhood identities",
            )

            need(
                np.isfinite(
                    selected.neighbour_percent
                ).all()
                and selected.neighbour_percent
                .between(0, 100).all(),
                "Invalid neighbourhood percentages",
            )

            need(
                abs(
                    selected.neighbour_percent.sum()
                    - 100
                ) < 1e-6,
                "Neighbour percentages do not sum to 100",
            )

        for category in REFORDER:
            selected = (
                neighbourhood.loc[
                    neighbourhood.section.eq(
                        data["section"]
                    )
                    & neighbourhood.reference.eq(
                        category
                    )
                ]
                .set_index("group")
            )

            a = float(
                selected.loc[
                    "C8", "neighbour_percent"
                ]
            )

            b = float(
                selected.loc[
                    "Other", "neighbour_percent"
                ]
            )

            ratio = (
                a / b
                if b > 0
                else (np.inf if a > 0 else np.nan)
            )

            status = (
                "both_zero" if a == b == 0
                else (
                    "other_zero" if b == 0
                    else (
                        "C8_zero" if a == 0
                        else "finite"
                    )
                )
            )

            effects.append(
                dict(
                    section=data["section"],
                    reference=category,
                    k=30,
                    C8_neighbour_percent=a,
                    other_neighbour_percent=b,
                    ratio=ratio,
                    status=status,
                )
            )

    effects = pd.DataFrame(effects)

    effects.to_csv(
        args.out
        / "source_data/F_k30_neighbour_ratio.csv",
        index=False,
    )

    # --------------------------------------------------------
    # E: curves + actual saved operating points
    # --------------------------------------------------------

    pr = [
        pr_data(data, args.out)
        for data in spatial
    ]

    metrics = pd.DataFrame(
        [
            row
            for curve in pr
            for row in curve["markers"]
        ]
    )

    old_metrics = reader.csv(
        src / "ALL_DENOMINATORS.csv"
    )

    for row in metrics.to_dict("records"):
        previous = old_metrics.loc[
            old_metrics.section.eq(row["section"])
            & old_metrics.method.eq(row["method"])
            & old_metrics.universe.eq("mapped_PT_gate")
        ]

        need(
            len(previous) == 1,
            "Missing v6 evaluation row",
        )

        for field in [
            "precision", "recall", "F1", "Jaccard"
        ]:
            need(
                abs(
                    float(previous.iloc[0][field])
                    - row[field]
                ) < 1e-8,
                "PR marker denominator changed",
            )

    metrics.to_csv(
        args.out
        / "source_data/E_PR_operating_points.csv",
        index=False,
    )

    rarity = reader.js(
        src / "DISCOVERY_RARITY.json"
    )

    need(
        0
        < 100 * rarity["n_C8"] / rarity["n_atlas"]
        < 5,
        "Discovery C8 rarity check failed",
    )

    # Keep copies of source tables with the new figure.
    # Previously generated analyses remain in the v6 directory.
    for name in [
        "B_mean_expression.csv",
        "B_mean_expression_gene_z.csv",
        "B_detection_percent.csv",
        "C_RNA_library_prevalence.csv",
        "D_ALL_stable_candidates_percent.csv",
        "F_neighbourhood_composition_enrichment.csv",
        "ALL_DENOMINATORS.csv",
        "DISCOVERY_RARITY.json",
    ]:
        path = reader.path(src / name)

        (
            args.out / "source_data" / name
        ).write_bytes(path.read_bytes())

    dump(
        args.out / "audit/CALIBRATION_RULE.json",
        rule,
    )

    return dict(
        spatial=spatial,
        B=z.to_numpy(float),
        detect=detected.to_numpy(float),
        genes=genes,
        blocks=blocks,
        C=time_matrix,
        libs=libraries,
        D=external.to_numpy(float),
        drows=external_states,
        elibs=external_libraries,
        pr=pr,
        effects=effects,
        metrics=metrics,
        rarity=rarity,
    )


# ============================================================
# Drawing helpers: physical millimetre layout
# ============================================================

class Box:
    def __init__(self, fig, x, y, w, h):
        self.fig = fig
        self.x = x
        self.y = y
        self.w = w
        self.h = h

    def ax(self, x, y, w, h):
        width, height = (
            self.fig.get_size_inches() / MM
        )

        return self.fig.add_axes(
            [
                (self.x + x) / width,
                1 - (self.y + y + h) / height,
                w / width,
                h / height,
            ]
        )

    def text(self, x, y, string, **kwargs):
        width, height = (
            self.fig.get_size_inches() / MM
        )

        return self.fig.text(
            (self.x + x) / width,
            1 - (self.y + y) / height,
            string,
            ha=kwargs.pop("ha", "left"),
            va=kwargs.pop("va", "center"),
            **kwargs,
        )

    def title(self, letter, title):
        self.text(
            1, 3, letter,
            fontsize=9,
            weight="bold",
        )

        self.text(
            6, 3, title,
            fontsize=7,
        )


def clean(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    ax.tick_params(
        length=1.7,
        width=.45,
        pad=1.7,
        labelsize=5.6,
    )


def spatial_axis(ax, bounds, frame=True):
    ax.set_xlim(bounds[:2])
    ax.set_ylim(bounds[3], bounds[2])
    ax.set_aspect("equal")

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(frame)
        spine.set_linewidth(.4)
        spine.set_color("#747E82")


def scale_bar(box, ax, bounds, length):
    box.fig.canvas.draw()

    position = ax.get_position()
    _, figure_height = (
        box.fig.get_size_inches() / MM
    )

    x = position.x0 + .05 * position.width
    y = position.y0 - .9 / figure_height

    dx = (
        length
        / (bounds[1] - bounds[0])
        * position.width
    )

    box.fig.add_artist(
        Line2D(
            [x, x + dx],
            [y, y],
            transform=box.fig.transFigure,
            color=INK,
            lw=.9,
        )
    )

    box.fig.text(
        x + dx / 2,
        y - .8 / figure_height,
        f"{length} µm",
        ha="center",
        va="top",
        fontsize=4.8,
    )


# ============================================================
# A: retain the spatial strip
# ============================================================

def panel_A(box, data):
    section = data["spatial"][0]
    xy = section["xy"]

    box.title("a", "Day14R")

    pad = np.ptp(xy, axis=0) * .018

    bounds = (
        xy[:, 0].min() - pad[0],
        xy[:, 0].max() + pad[0],
        xy[:, 1].min() - pad[1],
        xy[:, 1].max() + pad[1],
    )

    whole = box.ax(2.5, 9, 65, 57)
    spatial_axis(whole, bounds, False)

    order = np.random.default_rng(
        123
    ).permutation(len(xy))

    colours = np.asarray(
        [PAL[value] for value in section["labels"]]
    )

    whole.scatter(
        *xy[order].T,
        c=colours[order],
        s=.09,
        lw=0,
        rasterized=True,
    )

    whole.add_patch(
        Rectangle(
            (ROI[0], ROI[2]),
            ROI[1] - ROI[0],
            ROI[3] - ROI[2],
            fill=False,
            ec=INK,
            lw=.6,
        )
    )

    scale_bar(
        box, whole, bounds, 200
    )

    roi_mask = (
        (xy[:, 0] >= ROI[0])
        & (xy[:, 0] <= ROI[1])
        & (xy[:, 1] >= ROI[2])
        & (xy[:, 1] <= ROI[3])
    )

    roi_ids = np.flatnonzero(roi_mask)

    low, high = np.quantile(
        section["score"][section["gate"]],
        [.02, .98],
    )

    reference_axis = None

    for j, title in enumerate(
        ["Reference", "FR-PT", "C8 signature", "Calibrated"]
    ):
        x = 76 + 25 * j
        ax = box.ax(x, 9, 19, 57)

        spatial_axis(ax, ROI)

        box.text(
            x + 9.5, 5.4, title,
            ha="center",
            fontsize=6,
        )

        if j == 0:
            draw = np.random.default_rng(
                123
            ).permutation(roi_ids)

            ax.scatter(
                *xy[draw].T,
                c=colours[draw],
                s=1.05,
                lw=0,
                rasterized=True,
            )

            reference_axis = ax

        else:
            ax.scatter(
                *xy[roi_ids].T,
                c=GRAY,
                s=.72,
                lw=0,
                rasterized=True,
                zorder=1,
            )

            if j == 1:
                selected = np.flatnonzero(
                    roi_mask
                    & (section["labels"] == "FR_PT")
                )

            elif j == 2:
                selected = np.flatnonzero(
                    roi_mask & section["gate"]
                )

                selected = selected[
                    np.argsort(
                        section["score"][selected]
                    )
                ]

            else:
                selected = np.flatnonzero(
                    roi_mask & section["pred"]
                )

            if j == 2:
                ax.scatter(
                    *xy[selected].T,
                    c=section["score"][selected],
                    cmap=CMAP,
                    vmin=low,
                    vmax=high,
                    s=1.4,
                    lw=0,
                    zorder=10,
                    rasterized=True,
                )

            else:
                ax.scatter(
                    *xy[selected].T,
                    c=PAL["FR_PT"] if j == 1 else BLUE,
                    s=2.1,
                    lw=.06,
                    edgecolors="white",
                    zorder=10,
                    rasterized=True,
                )

        scale_bar(
            box, ax, ROI, 100
        )

    for start, end in [
        ((ROI[1], ROI[2]), (0, 1)),
        ((ROI[1], ROI[3]), (0, 0)),
    ]:
        box.fig.add_artist(
            ConnectionPatch(
                start,
                end,
                coordsA="data",
                coordsB="axes fraction",
                axesA=whole,
                axesB=reference_axis,
                color="#748086",
                lw=.4,
                linestyle=(0, (3, 3)),
                clip_on=False,
            )
        )

    color_axis = box.ax(
        128, 71.5, 16, 1.1
    )

    bar = box.fig.colorbar(
        mpl.cm.ScalarMappable(
            norm=Normalize(low, high),
            cmap=CMAP,
        ),
        cax=color_axis,
        orientation="horizontal",
    )

    bar.set_ticks([low, high])
    bar.set_ticklabels(["low", "high"])
    bar.outline.set_visible(False)

    bar.ax.tick_params(
        length=0,
        labelsize=4.5,
        pad=1,
    )

    for i, (label, colour) in enumerate(PAL.items()):
        row, column = divmod(i, 10)

        x = 15 + 16 * column
        y = 77 + 3.2 * row

        box.text(
            x, y, "●",
            color=colour,
            fontsize=6,
        )

        box.text(
            x + 2.4, y, label,
            fontsize=4.9,
        )


# ============================================================
# B: one enlarged marker bubble matrix
# ============================================================

def panel_B(box, data):
    box.title("b", "Marker expression")

    ax = box.ax(19, 14, 66, 54)
    n_genes = len(data["genes"])

    xx, yy = np.meshgrid(
        np.arange(10),
        np.arange(n_genes),
    )

    for start, stop in zip(
        [0] + data["blocks"][:-1],
        data["blocks"],
    ):
        ax.axhspan(
            start - .5,
            stop - .5,
            color=(
                "#F8FAFA"
                if start in [0, data["blocks"][1]]
                else "white"
            ),
            zorder=0,
        )

    ax.scatter(
        xx.ravel(),
        yy.ravel(),
        s=(36 * data["detect"] / 100).ravel(),
        c=data["B"].ravel(),
        cmap=ZMAP,
        vmin=-2,
        vmax=2,
        edgecolors="#7094A0",
        linewidths=.18,
        zorder=3,
    )

    ax.set_xlim(-.55, 9.55)
    ax.set_ylim(n_genes - .5, -.5)

    ax.set_yticks(np.arange(n_genes))
    ax.set_yticklabels(
        data["genes"],
        fontsize=5.2,
        fontstyle="italic",
    )

    ax.set_xticks(np.arange(10))
    ax.set_xticklabels(
        BLAB,
        fontsize=5.6,
        rotation=90,
    )

    ax.tick_params(
        which="both",
        length=0,
        pad=1.5,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    for end in data["blocks"][:-1]:
        ax.axhline(
            end - .5,
            c="#D4DDDF",
            lw=.45,
        )

    ax.axvline(
        4.5,
        c="#97ACB5",
        lw=.65,
    )

    for j, state in enumerate(STATES):
        ax.plot(
            [j - .47, j + .47],
            [-.92, -.92],
            c=SCOL[state],
            lw=2.2,
            clip_on=False,
        )

    box.text(
        35, 9,
        "CREST states",
        ha="center",
        fontsize=5.5,
    )

    box.text(
        69, 9,
        "Other reference PT",
        ha="center",
        fontsize=5.5,
    )

    # Only legends below, not a second biological plot.
    box.text(
        2, 78,
        "Detected (%)",
        fontsize=4.8,
    )

    for x, value in [
        (26, 10), (36, 50), (47, 100)
    ]:
        legend_axis = box.ax(
            x, 76, 2.4, 3
        )

        legend_axis.scatter(
            [.5], [.5],
            s=36 * value / 100,
            c=BLUE,
            lw=0,
        )

        legend_axis.set_axis_off()

        box.text(
            x + 2.8, 77.5,
            str(value),
            fontsize=4.6,
        )

    color_axis = box.ax(
        63, 77, 21, 1.2
    )

    bar = box.fig.colorbar(
        mpl.cm.ScalarMappable(
            norm=Normalize(-2, 2),
            cmap=ZMAP,
        ),
        cax=color_axis,
        orientation="horizontal",
    )

    bar.set_ticks([-2, 0, 2])
    bar.outline.set_visible(False)

    bar.ax.tick_params(
        length=1,
        pad=1,
        labelsize=4.4,
    )

    color_axis.set_title(
        "Mean expression z",
        fontsize=4.6,
        pad=2,
    )


# ============================================================
# C: one stacked composition chart, one bar per library
# ============================================================

def panel_C(box, data):
    box.title("c", "State abundance across time")

    ax = box.ax(11, 9, 72, 23)

    stages = data["libs"].stage.to_numpy()

    x = np.arange(
        len(stages), dtype=float
    )

    x += data["libs"]["_t"].to_numpy() * .48

    bottom = np.zeros(len(stages))

    for row, state in zip(data["C"], STATES):
        ax.bar(
            x, row,
            bottom=bottom,
            width=.87,
            color=SCOL[state],
            lw=0,
        )

        bottom += row

    ax.bar(
        x,
        np.maximum(0, 100 - bottom),
        bottom=bottom,
        width=.87,
        color="#E0E5E5",
        lw=0,
    )

    centres = [
        x[stages == stage].mean()
        for stage in STAGE
    ]

    ax.set_xticks(centres)
    ax.set_xticklabels(
        TLAB, fontsize=5.5
    )

    ax.set_ylim(0, 100)
    ax.set_xlim(
        x[0] - .7,
        x[-1] + .7,
    )

    ax.set_yticks([0, 50, 100])

    ax.set_ylabel(
        "% of PT",
        fontsize=5.7,
        labelpad=2,
    )

    clean(ax)
    ax.tick_params(axis="x", length=0)

    handles = [
        Rectangle(
            (0, 0), 1, 1,
            fc=SCOL[state],
            ec="none",
        )
        for state in STATES
    ] + [
        Rectangle(
            (0, 0), 1, 1,
            fc="#E0E5E5",
            ec="none",
        )
    ]

    ax.legend(
        handles,
        ["C1r", "C17", "C8", "C12", "C15", "Other"],
        loc="lower right",
        bbox_to_anchor=(1, 1.03),
        ncol=6,
        frameon=False,
        fontsize=4.7,
        columnspacing=.6,
        handlelength=.9,
        handletextpad=.25,
        borderpad=0,
    )


# ============================================================
# D: one external candidate × library heatmap
# ============================================================

def panel_D(box, data):
    box.title("d", "External RNA recurrence")

    ax = box.ax(11, 11.5, 68, 25)

    matrix = data["D"]
    high = float(np.log1p(matrix.max()))

    image = ax.imshow(
        np.log1p(matrix),
        aspect="auto",
        cmap=CMAP,
        vmin=0,
        vmax=high,
        interpolation="nearest",
    )

    ax.set_yticks(
        np.arange(len(data["drows"]))
    )

    ax.set_yticklabels(
        ["C" + str(k) for k in data["drows"]],
        fontsize=5.,
    )

    ax.set_xticks([])

    ax.tick_params(
        which="both",
        length=0,
        pad=1.4,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    for edge in np.arange(
        -.5, len(data["drows"]), 1
    ):
        ax.axhline(
            edge, c="white", lw=.28
        )

    for edge in np.arange(
        -.5, matrix.shape[1], 1
    ):
        ax.axvline(
            edge, c="white", lw=.28
        )

    groups = data["elibs"].group.to_numpy()

    for group, label in zip(GROUPS, GLAB):
        indices = np.flatnonzero(
            groups == group
        )

        ax.plot(
            [
                indices.min() - .45,
                indices.max() + .45,
            ],
            [-.82, -.82],
            c="#8CB5C2",
            lw=1.4,
            clip_on=False,
        )

        ax.text(
            indices.mean(),
            -1.04,
            label,
            ha="center",
            va="bottom",
            fontsize=4.5,
            clip_on=False,
        )

        if indices.min():
            ax.axvline(
                indices.min() - .5,
                c="white",
                lw=.85,
            )

    for j, cluster in enumerate(data["drows"]):
        if cluster in [23, 20]:
            colour = SCOL[
                1 if cluster == 23 else 17
            ]

            ax.get_yticklabels()[j].set_color(
                colour
            )

            ax.get_yticklabels()[j].set_weight(
                "bold"
            )

            ax.add_patch(
                Rectangle(
                    (-.5, j - .5),
                    matrix.shape[1],
                    1,
                    fill=False,
                    ec=colour,
                    lw=.65,
                )
            )

    color_axis = box.ax(
        81.5, 16, 1, 18
    )

    bar = box.fig.colorbar(
        image, cax=color_axis
    )

    # Back-transform tick labels to percentages.
    # The colour scale is log1p(percent), not linear percent.
    ticks = [
        value
        for value in [0, 1, 5, 20, 100]
        if value <= matrix.max()
    ]

    bar.set_ticks(np.log1p(ticks))
    bar.set_ticklabels(
        [str(value) for value in ticks]
    )

    bar.outline.set_visible(False)
    bar.ax.yaxis.set_ticks_position("left")

    bar.ax.tick_params(
        length=0,
        pad=1,
        labelsize=4.3,
    )

    box.text(
        82, 13, "%",
        ha="center",
        fontsize=4.6,
    )


# ============================================================
# E: one Precision–Recall chart
# ============================================================

def panel_E(box, data):
    box.title("e", "FR-PT precision–recall")

    ax = box.ax(13, 12, 71, 49)

    for j, (section, curve) in enumerate(
        zip(data["spatial"], data["pr"])
    ):
        colour = BLUE if j == 0 else TEAL

        ax.step(
            curve["recall"],
            curve["precision"],
            where="post",
            c=colour,
            lw=1.15,
            ls="-" if j == 0 else "--",
            zorder=2,
        )

        for row in curve["markers"]:
            marker = (
                "o"
                if row["method"] == "Frozen"
                else "D"
            )

            # Actual saved calls, not moved onto the curve.
            ax.scatter(
                [row["recall"]],
                [row["precision"]],
                s=25,
                marker=marker,
                c=colour,
                edgecolors="white",
                lw=.6,
                zorder=5,
            )

    ax.set_xlim(0, 1.015)
    ax.set_ylim(0, 1.04)

    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_yticks([0, .25, .5, .75, 1])

    ax.set_xlabel(
        "Recall",
        fontsize=6.3,
        labelpad=2.4,
    )

    ax.set_ylabel(
        "Precision",
        fontsize=6.3,
        labelpad=2.4,
    )

    clean(ax)

    handles = [
        Line2D(
            [0], [0],
            c=BLUE,
            lw=1.15,
        ),
        Line2D(
            [0], [0],
            c=TEAL,
            lw=1.15,
            ls="--",
        ),
        Line2D(
            [0], [0],
            c=INK,
            lw=0,
            marker="o",
            ms=3.4,
        ),
        Line2D(
            [0], [0],
            c=INK,
            lw=0,
            marker="D",
            ms=3.3,
        ),
    ]

    ax.legend(
        handles,
        [
            "Day14R (cal.)",
            "Day14L (same t)",
            "Frozen",
            "Calibrated",
        ],
        loc="lower left",
        frameon=False,
        fontsize=5.4,
        handlelength=2.1,
        labelspacing=.45,
        borderpad=.15,
    )


# ============================================================
# F: one neighbourhood-effect dot plot
# ============================================================

def panel_F(box, data):
    box.title("f", "Neighbour enrichment")

    ax = box.ax(16, 12, 65, 50)

    table = data["effects"]

    finite = table.loc[
        np.isfinite(table.ratio)
        & table.ratio.gt(0),
        "ratio",
    ].to_numpy()

    need(
        len(finite) > 0,
        "No finite neighbourhood effects",
    )

    low = min(
        -1,
        int(np.floor(np.log2(finite.min()))),
    )

    high = max(
        1,
        int(np.ceil(np.log2(finite.max()))),
    )

    if table.status.eq("C8_zero").any():
        low -= 1

    if table.status.eq("other_zero").any():
        high += 1

    # Highlight the two previously specified biological interests.
    # All reference categories remain displayed.
    for category in ["Fib", "Immune"]:
        row = REFORDER.index(category)

        ax.axhspan(
            row - .47,
            row + .47,
            color="#EEF5F6",
            zorder=0,
        )

    ax.axvline(
        1,
        c="#9CAEB5",
        ls=(0, (3, 3)),
        lw=.8,
        zorder=1,
    )

    for section, colour, marker, offset in [
        ("Day14R", BLUE, "o", -.14),
        ("Day14L", TEAL, "D", .14),
    ]:
        selected = (
            table.loc[
                table.section.eq(section)
            ]
            .set_index("reference")
        )

        for j, category in enumerate(REFORDER):
            value = float(
                selected.loc[category, "ratio"]
            )

            status = selected.loc[
                category, "status"
            ]

            if status == "both_zero":
                ax.text(
                    1, j + offset, "NA",
                    ha="center",
                    va="center",
                    fontsize=3.9,
                    color=colour,
                )
                continue

            if status == "C8_zero":
                displayed = 2.**low
                symbol = "<"

            elif status == "other_zero":
                displayed = 2.**high
                symbol = ">"

            else:
                displayed = value
                symbol = marker

            ax.scatter(
                [displayed],
                [j + offset],
                s=13,
                marker=symbol,
                c=colour,
                lw=.3,
                edgecolors="white",
                zorder=3,
            )

    ax.set_xscale("log", base=2)

    ax.set_xlim(
        2.**(low - .2),
        2.**(high + .2),
    )

    ax.set_ylim(
        len(REFORDER) - .5,
        -.5,
    )

    step = max(
        1,
        int(np.ceil((high - low) / 5)),
    )

    powers = sorted(
        set(range(low, high + 1, step))
        | {0, high}
    )

    ax.set_xticks(
        [2.**value for value in powers]
    )

    ax.set_xticklabels(
        [
            f"1/{2**(-value)}"
            if value < 0
            else str(2**value)
            for value in powers
        ]
    )

    ax.set_yticks(range(len(REFORDER)))

    ax.set_yticklabels(
        REFORDER,
        fontsize=5.3,
    )

    clean(ax)
    ax.tick_params(axis="y", length=0)

    for label in ax.get_yticklabels():
        if label.get_text() in ["Fib", "Immune"]:
            label.set_color(BLUE)
            label.set_weight("bold")

    ax.set_xlabel(
        "C8-like / other mapped PT",
        fontsize=5.8,
        labelpad=2.5,
    )

    handles = [
        Line2D(
            [0], [0],
            c=BLUE,
            lw=0,
            marker="o",
            ms=3,
        ),
        Line2D(
            [0], [0],
            c=TEAL,
            lw=0,
            marker="D",
            ms=3,
        ),
    ]

    ax.legend(
        handles,
        ["Day14R", "Day14L"],
        loc="lower center",
        bbox_to_anchor=(.5, 1.015),
        ncol=2,
        frameon=False,
        fontsize=5.1,
        handletextpad=.3,
        columnspacing=1.1,
        borderpad=0,
    )

    box.text(
        83, 9,
        "k = 30",
        ha="right",
        fontsize=4.8,
        color="#71858F",
    )


# ============================================================
# Complete layout: fixed width 180 mm
# ============================================================

PANELS = [
    ("A", 0,   0,   180, 83, panel_A),

    ("B", 0,   87,   90, 82, panel_B),
    ("C", 94,  87,   86, 38, panel_C),
    ("D", 94, 128,   86, 41, panel_D),

    ("E", 0,  173,   90, 70, panel_E),
    ("F", 94, 173,   86, 70, panel_F),
]


# ============================================================
# Export and basic layout checks
# ============================================================

def save(fig, path, dpi):
    fig.set_dpi(dpi)
    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()
    outside = []

    for text in fig.findobj(Text):
        if (
            not text.get_visible()
            or not text.get_text().strip()
        ):
            continue

        if (
            text.axes is not None
            and not text.axes.axison
            and text not in text.axes.texts
        ):
            continue

        bounds = (
            text.get_window_extent(renderer)
            .transformed(
                fig.transFigure.inverted()
            )
        )

        if (
            bounds.x0 < -.001
            or bounds.y0 < -.001
            or bounds.x1 > 1.001
            or bounds.y1 > 1.001
        ):
            outside.append(
                text.get_text()
            )

    if outside:
        fig.savefig(
            path.with_suffix(".DEBUG.png"),
            dpi=150,
        )

        raise RuntimeError(
            "Text outside canvas: "
            + repr(outside)
        )

    for extension in ["png", "pdf", "svg"]:
        temporary = path.with_suffix(
            ".partial." + extension
        )

        fig.savefig(
            temporary,
            format=extension,
            dpi=dpi,
            facecolor="white",
            bbox_inches=None,
        )

        need(
            temporary.stat().st_size > 1000,
            "Empty figure",
        )

        temporary.replace(
            path.with_suffix("." + extension)
        )

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    for name in ["root", "out", "cal"]:
        parser.add_argument(
            "--" + name,
            type=Path,
            required=True,
        )

    parser.add_argument(
        "--source-v6",
        type=Path,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
    )

    args = parser.parse_args()

    need(
        150 <= args.dpi <= 800,
        "Invalid dpi",
    )

    for directory in [
        "figures", "source_data", "audit"
    ]:
        (
            args.out / directory
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    required = [
        "B_mean_expression.csv",
        "B_mean_expression_gene_z.csv",
        "B_detection_percent.csv",
        "C_RNA_library_prevalence.csv",
        "D_ALL_stable_candidates_percent.csv",
        "F_neighbourhood_composition_enrichment.csv",
        "ALL_DENOMINATORS.csv",
        "DISCOVERY_RARITY.json",
        "Day14R_aligned.csv.gz",
        "Day14L_aligned.csv.gz",
    ]

    def complete(path):
        return (
            (
                path
                / "figures/Figure5_B_to_F_dense.png"
            ).is_file()
            and all(
                (
                    path / "source_data" / name
                ).is_file()
                for name in required
            )
        )

    if args.source_v6 is not None:
        source = args.source_v6

        need(
            complete(source),
            "Specified v6 run is incomplete",
        )

    else:
        candidates = [
            path
            for path in (
                args.root / "drafts/Figure5_DENSE_v6"
            ).glob("*")
            if path.is_dir()
            and complete(path)
        ]

        need(
            candidates,
            "No completed Figure5_DENSE_v6 run found; "
            "no rerun/download attempted",
        )

        source = max(
            candidates,
            key=lambda path: path.name,
        )

    print(
        "[REUSE]",
        source,
        flush=True,
    )

    reader = Read()
    reader.path(__file__)

    data = prepare(
        reader,
        args,
        source,
    )

    available_fonts = {
        font.name
        for font in font_manager.fontManager.ttflist
    }

    font = next(
        name
        for name in [
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ]
        if name in available_fonts
    )

    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 5.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": .45,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Independent panel exports.
    for letter, x, y, width, height, function in PANELS:
        print(
            "[RENDER]",
            letter,
            flush=True,
        )

        fig = plt.figure(
            figsize=(
                width * MM,
                height * MM,
            )
        )

        function(
            Box(
                fig, 0, 0,
                width, height,
            ),
            data,
        )

        save(
            fig,
            args.out
            / "figures"
            / ("Figure5_" + letter + "_single"),
            args.dpi,
        )

    # Complete figure and B-F preview.
    for basename, items, shift, height in [
        (
            "Figure5_complete_single",
            PANELS,
            0,
            243,
        ),
        (
            "Figure5_B_to_F_single",
            PANELS[1:],
            87,
            156,
        ),
    ]:
        fig = plt.figure(
            figsize=(
                180 * MM,
                height * MM,
            )
        )

        for letter, x, y, width, h, function in items:
            function(
                Box(
                    fig,
                    x,
                    y - shift,
                    width,
                    h,
                ),
                data,
            )

        save(
            fig,
            args.out / "figures" / basename,
            args.dpi,
        )

    notes = """A:
Original spatial coordinates and fixed published Day14R ROI.
Reference labels come from benchmark-extracted celltype_plot,
not a new Xenium CREST run.
C8 signature is shown in the ORIGINAL mapped-PT gate.
Calibrated uses the previously saved numeric cutoff.
Reference colours are a display reconstruction.

B:
Same previously selected RNA genes and cell groups.
Bubble area = detected-cell percentage.
Colour = gene-wise z of group means; display clipped to [-2,2].
No new marker selection.

C:
All 24 libraries; five disjoint rare-called reference-PT subsets
plus Other PT.
C1r is a subset, NOT the whole C1 cluster.
Timepoint spacing is categorical, not a trajectory.

D:
All previously stable candidates and all 25 libraries.
Colour uses log1p(percent_sample).
Colourbar tick labels are back-transformed percentages.
C23/C20 highlight the previously selected injury/proliferation
candidates, NOT independent C8 replication.

E:
Continuous-score PR curves use the ORIGINAL mapped-PT gate.
Day14R was used for calibration.
Day14L uses the same saved numerical cutoff.
Frozen markers are actual saved multi-condition calls:
they need not lie on a score-only PR curve.
Same-timepoint sections are not independent animal replicates
or a newly untouched validation set.

F:
Existing k=30 cell-neighbour fractions, with self excluded
by the v6 analysis.
Effect = neighbour fraction around calibrated C8-like /
neighbour fraction around other mapped PT.
Points are descriptive section estimates, not confidence limits.
All 20 reference classes are retained.
Zero/undefined ratios are explicitly marked.
No pseudocount, sorting by effect or neighbourhood retuning.

The <5% rarity criterion applies to the discovery RNA C8 cluster,
not to all calibrated spatial cells.
Previous programs, identity matrices and sensitivity results
remain in the earlier v6 run.
"""

    (
        args.out / "audit/LEGEND_NOTES.txt"
    ).write_text(
        notes,
        encoding="utf8",
    )

    dump(
        args.out / "audit/SETTINGS.json",
        dict(
            source_v6=str(source),
            font=font,
            k=30,
            roi=ROI,
            dpi=args.dpi,
            discovery_rarity=data["rarity"],
            model_rerun=False,
            score_refit=False,
            cutoff_refit=False,
        ),
    )

    reader.finish(args.out)

    print(
        data["metrics"][
            [
                "section", "method",
                "precision", "recall",
                "F1", "Jaccard",
            ]
        ].to_string(index=False),
        flush=True,
    )

    print(
        "[DONE]",
        args.out
        / "figures/Figure5_complete_single.png",
        flush=True,
    )


if __name__ == "__main__":
    main()

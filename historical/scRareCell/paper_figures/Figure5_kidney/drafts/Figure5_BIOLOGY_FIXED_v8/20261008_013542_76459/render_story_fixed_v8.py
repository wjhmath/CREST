#!/usr/bin/env python3

"""
Figure 5 biological-story repair.

Reuse successful v7 readers and A-D plotting functions.
No model rerun, signature refit, threshold search or ROI selection.
Only write new outputs under --out.
"""

import argparse
import hashlib
import importlib.util
import json

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# ============================================================
# Fixed reference metadata definitions
# ============================================================

ATAC_STATES = [
    "Healthy_S1",
    "Healthy_S2",
    "Healthy_S3",
    "Acute_Stressed_S1/2",
    "Injured_S1",
    "Injured_S2",
    "Injured_S3",
    "Severe_Injured_PTC",
    "Failed_repair_PTC",
]

ATAC_LABELS = [
    "Healthy S1",
    "Healthy S2",
    "Healthy S3",
    "Acute stress S1/2",
    "Injured S1",
    "Injured S2",
    "Injured S3",
    "Severe injury",
    "Failed repair",
]

ATAC_GROUPS = [
    "sham", "4hr", "12hr",
    "2day", "14day", "42day",
]

ATAC_TITLES = [
    "Ctrl", "4 h", "12 h",
    "2 d", "14 d", "42 d",
]

RING_EDGES = np.array(
    [0., 10., 20., 30., 40., 50., 60., 80., 100.]
)


# ============================================================
# Helpers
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


def find_base(root):
    """Find an already successful v7 run; no global search."""
    parent = root / "drafts/Figure5_SINGLE_v7"

    candidates = [
        path
        for path in parent.glob("*/render_single_v7.py")
        if (
            path.parent
            / "figures/Figure5_complete_single.png"
        ).is_file()
        and (
            path.parent
            / "audit/SETTINGS.json"
        ).is_file()
    ]

    need(
        candidates,
        "No successful v7 run found in " + str(parent),
    )

    path = max(
        candidates,
        key=lambda p: p.parent.name,
    )

    checksum = path.parent / "audit/script_sha256.txt"

    if checksum.is_file():
        need(
            checksum.read_text().split()[0] == sha(path),
            "Successful v7 script was changed after rendering: "
            + str(path),
        )

    return path


# ============================================================
# E: author snATAC subtype composition
# ============================================================

def atac_data(reader, path, out):
    # Metadata only: no UMAP, peak matrix or new model.
    table = reader.csv(
        path,
        dtype=str,
        keep_default_na=False,
    )

    need(
        {"orig.ident", "subtype"}.issubset(table),
        "PTC metadata schema changed",
    )

    need(
        len(table) == 62805,
        "Expected the previously audited 62,805 PTC nuclei",
    )

    # Barcodes may repeat across libraries, but not within one library.
    first = table.columns[0]

    if first not in [
        "orig.ident", "subtype", "UMAP_1", "UMAP_2"
    ]:
        need(
            table.iloc[:, 0].ne("").all()
            and not table.duplicated(
                ["orig.ident", first]
            ).any(),
            "Missing or duplicate nucleus IDs within a library",
        )

    need(
        set(table.subtype) == set(ATAC_STATES),
        "Unexpected snATAC subtypes",
    )

    libraries = (
        table[["orig.ident"]]
        .drop_duplicates()
        .copy()
    )

    # Exact parsing prevents the previous 42day -> 2day error.
    parsed = libraries["orig.ident"].str.extract(
        r"^(sham|4hr|12hr|2day|14day|42day)-([1-9][0-9]*)$"
    )

    need(
        parsed.notna().all().all(),
        "Unrecognized orig.ident: "
        + str(
            libraries.loc[
                parsed.isna().any(axis=1),
                "orig.ident",
            ].tolist()
        ),
    )

    libraries["stage"] = parsed[0].to_numpy()

    libraries["replicate"] = (
        parsed[1].astype(int).to_numpy()
    )

    libraries["_t"] = libraries.stage.map(
        dict(zip(ATAC_GROUPS, range(6)))
    )

    libraries = (
        libraries.sort_values(["_t", "replicate"])
        .reset_index(drop=True)
    )

    expected = {
        f"{group}-{i}"
        for group in ATAC_GROUPS
        for i in range(
            1,
            (4 if group == "4hr" else 3) + 1,
        )
    }

    need(
        set(libraries["orig.ident"]) == expected,
        "Expected all 19 original snATAC libraries",
    )

    counts = pd.crosstab(
        table.subtype,
        table["orig.ident"],
    ).reindex(
        index=ATAC_STATES,
        columns=libraries["orig.ident"],
        fill_value=0,
    )

    totals = counts.sum(axis=0)

    need(
        totals.gt(0).all()
        and int(totals.sum()) == len(table),
        "PTC count conservation failed",
    )

    percent = 100 * counts.div(totals, axis=1)

    need(
        np.allclose(percent.sum(axis=0), 100),
        "PTC composition does not sum to 100%",
    )

    libraries["n_PTC"] = totals.to_numpy()

    counts.to_csv(
        out / "source_data/E_snATAC_counts.csv"
    )

    percent.to_csv(
        out / "source_data/E_snATAC_percent_per_library.csv"
    )

    libraries.to_csv(
        out / "source_data/E_snATAC_library_key.csv",
        index=False,
    )

    time_counts = pd.DataFrame({
        group: counts.loc[
            :, libraries.stage.eq(group).to_numpy()
        ].sum(axis=1)
        for group in ATAC_GROUPS
    })

    time_percent = (
        100
        * time_counts.div(
            time_counts.sum(axis=0),
            axis=1,
        )
    )

    time_percent.to_csv(
        out / "source_data/E_snATAC_pooled_stage_percent.csv"
    )

    print(
        "[snATAC] 62,805 nuclei; 19 libraries; "
        "42day retained separately",
        flush=True,
    )

    return dict(
        matrix=percent.to_numpy(float),
        libs=libraries,
    )


# ============================================================
# F: calibrated C8-like annular neighbourhood
# ============================================================

def niche_data(reader, source, spatial, out):
    path = (
        source
        / "source_data/F_annular_neighbourhood.csv"
    )

    need(
        path.is_file(),
        "Missing successful v6 annular table: " + str(path),
    )

    table = reader.csv(path)

    required = {
        "section", "method", "category", "group",
        "inner_um", "outer_um", "distance_um",
        "n_anchors", "mean_percent",
    }

    need(
        required.issubset(table),
        "Annular-table schema changed",
    )

    # Use only the calibrated calls, not early Frozen statistics.
    table = table.loc[
        table.method.eq("pred")
        & table.category.isin(["Fib", "Immune"])
    ].copy()

    keys = [
        "section", "category", "group",
        "inner_um", "outer_um",
    ]

    need(
        not table.duplicated(keys).any(),
        "Duplicate annular records",
    )

    rows = []

    for data in spatial:
        for category in ["Fib", "Immune"]:
            subset = table.loc[
                table.section.eq(data["section"])
                & table.category.eq(category)
            ]

            group_tables = {}

            for group in [
                "C8-like", "Other mapped PT"
            ]:
                selected = (
                    subset.loc[subset.group.eq(group)]
                    .sort_values("outer_um")
                    .reset_index(drop=True)
                )

                need(
                    len(selected) == 8
                    and np.allclose(
                        selected.inner_um,
                        RING_EDGES[:-1],
                    )
                    and np.allclose(
                        selected.outer_um,
                        RING_EDGES[1:],
                    ),
                    "Changed or missing spatial annuli",
                )

                need(
                    np.allclose(
                        selected.distance_um,
                        (
                            selected.inner_um
                            + selected.outer_um
                        ) / 2,
                    ),
                    "Invalid annular midpoints",
                )

                anchor_mask = (
                    data["pred"]
                    if group == "C8-like"
                    else data["gate"] & ~data["pred"]
                )

                upper = int(anchor_mask.sum())

                need(
                    selected.n_anchors.between(
                        0, upper
                    ).all(),
                    "Invalid anchor count",
                )

                valid = selected.n_anchors.gt(0)

                need(
                    selected.loc[
                        valid, "mean_percent"
                    ].between(0, 100).all(),
                    "Invalid neighbour percentage",
                )

                need(
                    selected.loc[
                        ~valid, "mean_percent"
                    ].isna().all(),
                    "Empty annulus must be NA",
                )

                group_tables[group] = selected

            high = group_tables["C8-like"]
            other = group_tables["Other mapped PT"]

            for i in range(8):
                x = float(high.iloc[i].mean_percent)
                y = float(other.iloc[i].mean_percent)

                valid = (
                    np.isfinite(x)
                    and np.isfinite(y)
                    and y > 0
                )

                rows.append(dict(
                    section=data["section"],
                    category=category,
                    inner_um=float(high.iloc[i].inner_um),
                    outer_um=float(high.iloc[i].outer_um),
                    distance_um=float(high.iloc[i].distance_um),
                    C8_percent=x,
                    other_PT_percent=y,
                    n_C8_anchors=int(high.iloc[i].n_anchors),
                    n_other_anchors=int(other.iloc[i].n_anchors),
                    enrichment=x / y if valid else np.nan,
                    status="OK" if valid else "UNDEFINED",
                ))

    result = pd.DataFrame(rows)

    result.to_csv(
        out
        / "source_data/F_calibrated_distance_enrichment.csv",
        index=False,
    )

    table.to_csv(
        out
        / "source_data/F_calibrated_annular_percent.csv",
        index=False,
    )

    print(
        "[NICHE] Calibrated calls only; Fib / Immune; "
        "same annuli and denominators",
        flush=True,
    )

    return result


# ============================================================
# E: one compact time-by-state heatmap
# ============================================================

def panel_E(box, data):
    box.title("e", "snATAC state context")

    atac = data["atac"]
    matrix = atac["matrix"]
    libraries = atac["libs"]

    ax = box.ax(24, 14, 59, 39)

    maximum = max(
        10.,
        float(np.ceil(matrix.max() / 10) * 10),
    )

    image = ax.imshow(
        matrix,
        aspect="auto",
        cmap=V.CMAP,
        vmin=0,
        vmax=maximum,
        interpolation="nearest",
    )

    ax.set_yticks(range(len(ATAC_LABELS)))
    ax.set_yticklabels(
        ATAC_LABELS,
        fontsize=5.2,
    )

    ax.set_xticks(range(len(libraries)))
    ax.set_xticklabels(
        libraries.replicate.astype(str),
        fontsize=4.6,
    )

    ax.tick_params(
        which="both",
        length=0,
        pad=1.6,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    for x in np.arange(-.5, matrix.shape[1], 1):
        ax.axvline(x, c="white", lw=.3)

    for y in np.arange(-.5, matrix.shape[0], 1):
        ax.axhline(y, c="white", lw=.3)

    for stage, label in zip(
        ATAC_GROUPS, ATAC_TITLES
    ):
        indices = np.flatnonzero(
            libraries.stage.to_numpy() == stage
        )

        ax.plot(
            [
                indices.min() - .45,
                indices.max() + .45,
            ],
            [-.77, -.77],
            c="#78A6B5",
            lw=1.5,
            clip_on=False,
        )

        ax.text(
            indices.mean(),
            -1.02,
            label,
            ha="center",
            va="bottom",
            fontsize=5.,
            clip_on=False,
        )

        if indices.min():
            ax.axvline(
                indices.min() - .5,
                color="white",
                lw=1.25,
            )

    ax.add_patch(
        Rectangle(
            (-.5, 7.5),
            matrix.shape[1],
            1,
            fill=False,
            ec=V.BLUE,
            lw=.7,
        )
    )

    ax.get_yticklabels()[-1].set_color(V.BLUE)
    ax.get_yticklabels()[-1].set_weight("bold")

    box.text(
        24, 59,
        "Reference annotations · 19 libraries",
        fontsize=4.7,
        color="#687E88",
    )

    color_axis = box.ax(
        64, 64, 19, 1.25
    )

    bar = box.fig.colorbar(
        image,
        cax=color_axis,
        orientation="horizontal",
    )

    bar.set_ticks([
        0, maximum / 2, maximum
    ])

    bar.outline.set_visible(False)

    bar.ax.tick_params(
        length=1,
        labelsize=4.4,
        pad=1,
    )

    color_axis.set_title(
        "% of PTC nuclei / library",
        fontsize=4.4,
        pad=2,
    )


# ============================================================
# F: one biological neighbourhood-enrichment chart
# ============================================================

def panel_F(box, data):
    box.title(
        "f", "Fibro-inflammatory neighbourhood"
    )

    ax = box.ax(15, 14, 66, 43)
    table = data["niche"]

    colours = {
        "Fib": V.BLUE,
        "Immune": V.TEAL,
    }

    for section, style in [
        ("Day14R", "-"),
        ("Day14L", "--"),
    ]:
        for category in ["Fib", "Immune"]:
            selected = table.loc[
                table.section.eq(section)
                & table.category.eq(category)
            ].sort_values("distance_um")

            ax.plot(
                selected.distance_um,
                selected.enrichment,
                ls=style,
                c=colours[category],
                lw=1.15,
                marker="o",
                ms=2.,
                mew=0,
            )

    ax.axhline(
        1,
        c="#97A9B1",
        ls=(0, (3, 3)),
        lw=.75,
        zorder=0,
    )

    finite = table.enrichment.to_numpy(float)
    finite = finite[np.isfinite(finite)]

    need(
        len(finite),
        "No defined spatial enrichment ratios",
    )

    upper = max(
        1.5,
        float(
            np.ceil(finite.max() * 1.12 * 2) / 2
        ),
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, upper)
    ax.set_xticks([0, 25, 50, 75, 100])

    step = (
        .5 if upper <= 3
        else max(1., np.ceil(upper / 5))
    )

    ticks = np.arange(
        0, upper + 1e-9, step
    )

    ax.set_yticks(ticks)
    ax.set_yticklabels(
        [f"{value:g}" for value in ticks]
    )

    ax.set_xlabel(
        "Distance (µm)",
        fontsize=5.9,
        labelpad=2.4,
    )

    ax.set_ylabel(
        "C8-like / other mapped PT",
        fontsize=5.7,
        labelpad=2.4,
    )

    V.clean(ax)

    handles = [
        Line2D(
            [0], [0],
            c=colours[category],
            lw=1.3,
        )
        for category in ["Fib", "Immune"]
    ]

    ax.legend(
        handles,
        ["Fibroblast", "Immune"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(.5, 1.035),
        frameon=False,
        fontsize=5.4,
        handlelength=1.5,
        columnspacing=1.2,
        borderpad=0,
    )

    box.text(
        15, 66,
        "Day14R: solid    Day14L: dashed",
        fontsize=4.8,
        color="#687E88",
    )


# ============================================================
# Main
# ============================================================

def main():
    global V

    parser = argparse.ArgumentParser()

    for name in ["root", "out", "cal"]:
        parser.add_argument(
            "--" + name,
            type=Path,
            required=True,
        )

    parser.add_argument("--base", type=Path)
    parser.add_argument("--atac", type=Path)
    parser.add_argument("--dpi", type=int, default=600)

    args = parser.parse_args()

    need(
        150 <= args.dpi <= 800,
        "Invalid dpi",
    )

    for folder in [
        "figures", "source_data", "audit"
    ]:
        (args.out / folder).mkdir(
            parents=True,
            exist_ok=True,
        )

    base = args.base or find_base(args.root)

    need(
        base.is_file(),
        "Missing v7 script: " + str(base),
    )

    settings_path = (
        base.parent / "audit/SETTINGS.json"
    )

    settings = json.loads(
        settings_path.read_text()
    )

    source = Path(settings["source_v6"])

    need(
        source.is_dir(),
        "Missing exact v6 source used by v7: "
        + str(source),
    )

    # --------------------------------------------------------
    # Correct annotation directory.
    # Do not look for these files in benchmark2026.
    # --------------------------------------------------------

    author = (
        args.root
        / "author_sources/Xuanyuan_small_exact"
    )

    for section in ["Day14R", "Day14L"]:
        path = author / (
            section
            + "_AUTHOR_EXACT_annotation_coordinates.csv.gz"
        )

        need(
            path.is_file(),
            "Missing reference at verified location: "
            + str(path),
        )

    atac = args.atac or (
        args.root
        / "external_validation_v1/raw/GSE252105"
        / "GSE252105_mouseIRI_PTC_metadata.csv.gz"
    )

    need(
        atac.is_file(),
        "Missing already-downloaded PTC metadata: "
        + str(atac),
    )

    # Import definitions only; old main() is not executed.
    copied = (
        args.out / "audit/base_v7_used.py"
    )

    copied.write_bytes(base.read_bytes())

    specification = importlib.util.spec_from_file_location(
        "v7_readers", copied
    )

    V = importlib.util.module_from_spec(
        specification
    )

    specification.loader.exec_module(V)

    for name in [
        "Read", "prepare", "Box", "save",
        "panel_A", "panel_B", "panel_C", "panel_D",
    ]:
        need(
            hasattr(V, name),
            "Incompatible v7 script: missing " + name,
        )

    reader = V.Read()

    reader.path(base)
    reader.path(settings_path)
    reader.path(__file__)

    print(
        "[REFERENCE]", author,
        flush=True,
    )

    print(
        "[REUSE]", base,
        "\n[SOURCE]", source,
        flush=True,
    )

    # This reuses v7's exact ID, checksum and saved-cutoff checks.
    data = V.prepare(
        reader,
        SimpleNamespace(
            root=args.root,
            out=args.out,
            cal=args.cal,
        ),
        source,
    )

    data["atac"] = atac_data(
        reader, atac, args.out
    )

    data["niche"] = niche_data(
        reader,
        source,
        data["spatial"],
        args.out,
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

    mpl.rcParams.update({
        "font.family": font,
        "font.size": 5.8,
        "text.color": V.INK,
        "axes.labelcolor": V.INK,
        "xtick.color": V.INK,
        "ytick.color": V.INK,
        "axes.linewidth": .45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    # A-D unchanged from the successful v7.
    # Replace only E and F.
    panels = list(V.PANELS[:4]) + [
        ("E", 0, 173, 90, 70, panel_E),
        ("F", 94, 173, 86, 70, panel_F),
    ]

    for letter, x, y, width, height, draw in panels:
        print(
            "[RENDER]", letter,
            flush=True,
        )

        fig = plt.figure(
            figsize=(
                width * V.MM,
                height * V.MM,
            )
        )

        draw(
            V.Box(
                fig, 0, 0,
                width, height,
            ),
            data,
        )

        V.save(
            fig,
            args.out
            / "figures"
            / ("Figure5_" + letter + "_biology"),
            args.dpi,
        )

    # Complete figure and B-F preview.
    for name, selected, shift, height in [
        (
            "Figure5_BIOLOGY_fixed",
            panels,
            0,
            243,
        ),
        (
            "Figure5_B_to_F_BIOLOGY",
            panels[1:],
            87,
            156,
        ),
    ]:
        fig = plt.figure(
            figsize=(
                180 * V.MM,
                height * V.MM,
            )
        )

        for letter, x, y, width, h, draw in selected:
            draw(
                V.Box(
                    fig,
                    x,
                    y - shift,
                    width,
                    h,
                ),
                data,
            )

        V.save(
            fig,
            args.out / "figures" / name,
            args.dpi,
        )

    # Preserve calibration diagnostics, outside the main figure.
    diagnostics = (
        args.out / "audit/calibration_diagnostics"
    )

    diagnostics.mkdir(exist_ok=True)

    for file in list(
        (args.out / "source_data").glob("E_*PR*.csv")
    ):
        file.replace(diagnostics / file.name)

    notes = """A-D reuse successful v7 memberships, scores, markers and layout.

Reference annotation path:
author_sources/Xuanyuan_small_exact.

Original Day14R ROI:
x=1600-1900, y=3500-4400 micrometres.

Calibrated projection:
saved original mapped-PT gate AND score >= 0.2977436.
No automatic ROI selection, score refitting, threshold search
or global score-only calls.

B:
Quantitative expression/detection plot, not manually written marker cards.

C:
C1r is a rare-called PT subset, not a relabelled entire cluster.
Cross-sectional timepoints are not lineage-tracing transitions.

D:
Supports separately selected injury/proliferation candidates,
not independent C8 replication.

E:
GSE252105 author PTC subtype annotations, not CREST predictions.
Same-sample cross-modality context.
Does not establish independent validation or a chromatin mechanism.
Denominator is all included PTC nuclei per library.
All 19 libraries and explicit zero counts retained.
42day is parsed exactly and never merged into 2day.

F:
Previously computed v6 annular statistics for calibrated calls,
whose identities were verified against frozen IDs by the v7 readers.
Ratio of mean annular neighbour fractions.
Not a cell-cell communication result.
Fib/Immune are reference categories.
Do not rename Immune as Myeloid or Lymphoid.
Undefined ratios are NA, never replaced by zero.

Day14R and Day14L are section comparisons.
Do not claim independent animal replication or significance.
RNA discovery C8 rarity (<5%) is not calibrated spatial-cell rarity.

No old plots, model files, frozen results, cutoff files
or input data were modified.
"""

    (
        args.out / "audit/LEGEND_NOTES.txt"
    ).write_text(
        notes,
        encoding="utf8",
    )

    V.dump(
        args.out / "audit/SETTINGS.json",
        dict(
            source_v7=str(base),
            source_v6=str(source),
            atac_metadata=str(atac),
            calibration=str(args.cal),
            dpi=args.dpi,
            roi=V.ROI,
            font=font,
            refit=False,
            model_rerun=False,
            atac_source=(
                "GSE252105 / PRJNA1057807; "
                "snATAC same-sample context"
            ),
        ),
    )

    reader.finish(args.out)

    print(
        "[DONE]",
        args.out
        / "figures/Figure5_BIOLOGY_fixed.png",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""CREST Figure 3 v11: layout and panel letters only."""

import sys
import json
import hashlib
import shutil
import traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import fitz
from matplotlib import cm

ROOT = Path(sys.argv[1]).resolve()
TZ = timezone(timedelta(hours=8))

MASTER_SHA = (
    "56485ffbfbdf8d71750fbda14417f0cee"
    "1a9c47bf3705a71827fdaacc056369b"
)

METHODS = [
    "scRareCell", "aKNNO", "GiniClust3",
    "CellSIUS", "EDGE", "RaceID3", "SCA",
    "scCAD", "GapClust", "FiRE", "CIARA"
]

DATASETS = [
    "GSE63473_Retina", "PBMC3k", "Pollen",
    "GSE194122_Bench3", "GSE103322", "GSE93374",
    "GSE194122_BMMC", "GSE119531", "GSE103354",
    "Tonsil", "GSE223155", "GSE159115_normal",
    "GSE139658", "GSE115469", "GSE45719",
    "GSE164378", "Crohn", "GSE84133",
    "GSE150580", "GSE67835"
]

SHORT = [
    "Retina", "PBMC3k", "Pollen", "Bench3",
    "HNSCC", "Hypothal", "BMMC", "UUO",
    "Airway", "Tonsil", "Colliculus", "Kidney",
    "iLNs", "Liver", "Embryo", "CITE-seq",
    "Crohn", "Pancreas", "Mammary", "Cortex"
]

METRICS = [
    "F1", "MCC", "Kappa", "G_mean",
    "Precision", "Recall", "NMI", "BPMS"
]

HEADERS = [
    "F1", "MCC", "K", "G-mean",
    "Prec.", "Rec.", "NMI", "BPMS"
]

VARIANTS = [
    "historical_14_no_retina",
    "retina_15_newer_run_candidate"
]

# ============================================================
# Layout coordinates, PDF points
# ============================================================

X0 = 53.0
DX = 33.7
BAR_W = 29.1

HEAT_X = 342.5
HEAT_STEP = 11.8
HEAT_W = 20 * HEAT_STEP

CB_X = 587.5
CB_W = 4.4

Y_METRIC = 33.8
Y_LABEL = 41.7
Y_DATA = 48.6
ROW_H = 13.85

Y_END = Y_DATA + 11 * ROW_H


def need(ok, reason):
    if not ok:
        raise RuntimeError("[STOP] " + reason)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def rgb(code):
    return tuple(
        int(code[i:i + 2], 16) / 255
        for i in (1, 3, 5)
    )


def text(
    page, x, y, value,
    size=7, bold=False,
    color="#252c33",
    align="left", angle=0
):
    value = str(value)
    font = "hebo" if bold else "helv"

    if align != "left":
        width = fitz.get_text_length(
            value,
            fontname=font,
            fontsize=size
        )

        if align == "center":
            x -= width / 2
        else:
            x -= width

    kw = {}

    if angle:
        kw["morph"] = (
            fitz.Point(x, y),
            fitz.Matrix(1, 1).prerotate(angle)
        )

    page.insert_text(
        (x, y),
        value,
        fontsize=size,
        fontname=font,
        color=rgb(color),
        overlay=True,
        **kw
    )


def rect(
    page, x0, y0, x1, y1,
    fill=None, edge=None, width=0.5
):
    page.draw_rect(
        fitz.Rect(x0, y0, x1, y1),
        color=rgb(edge) if edge else None,
        fill=rgb(fill) if fill else None,
        width=width,
        overlay=True
    )


def render(page, score, heat):
    """
    No Detection / Clustering / Per-dataset F1 headings.
    Keep eight metric labels and twenty dataset names.
    """

    blue = cm.get_cmap("Blues")

    # Panel a: 10 pt bold, left-aligned to panel b.
    text(
        page, 8.5, 18.5, "a",
        size=10.0,
        bold=True,
        color="#101010"
    )

    # Eight metric names on one common baseline.
    for j, name in enumerate(HEADERS):
        text(
            page,
            X0 + j * DX + BAR_W / 2,
            Y_METRIC,
            name,
            size=6.4,
            align="center",
            color="#2b333b"
        )

    # Dataset labels.
    for j, name in enumerate(SHORT):
        text(
            page,
            HEAT_X + (j + 0.5) * HEAT_STEP - 0.8,
            Y_LABEL,
            name,
            size=5.5,
            color="#313841",
            angle=54
        )

    # Divider between detection and clustering metrics.
    page.draw_line(
        (X0 + 6 * DX - 5, Y_DATA - 1),
        (X0 + 6 * DX - 5, Y_END + 1),
        color=rgb("#cad6de"),
        width=0.55
    )

    matrix = (
        heat.reindex(
            index=DATASETS,
            columns=METHODS
        )
        .to_numpy(float)
        .T
    )

    for i, method in enumerate(METHODS):

        yc = Y_DATA + (i + 0.5) * ROW_H
        selected = method == "scRareCell"

        text(
            page,
            46.2,
            yc + 2.5,
            "CREST" if selected else method,
            size=6.85,
            bold=selected,
            color=(
                "#a43d48" if selected
                else "#283038"
            ),
            align="right"
        )

        # Scorecard: all eight metrics.
        for j, metric in enumerate(METRICS):

            x = X0 + j * DX
            value = score.loc[method, metric]

            if pd.isna(value):
                text(
                    page,
                    x + BAR_W / 2,
                    yc + 2.4,
                    "n/a",
                    size=5.2,
                    align="center",
                    color="#9da8b3"
                )
                continue

            value = float(value)

            base = (
                "#e2efec" if j < 6
                else "#e5edf5"
            )

            ink = (
                "#75b5af" if j < 6
                else "#90b6d0"
            )

            y = yc - 4.0

            rect(
                page,
                x, y,
                x + BAR_W, y + 8,
                fill=base
            )

            if value > 0:
                rect(
                    page,
                    x, y,
                    x + BAR_W * min(1, value),
                    y + 8,
                    fill=ink
                )

            elif value < 0:
                rect(
                    page,
                    x + 0.6, y + 0.35,
                    x + 2.0, y + 7.6,
                    fill="#b75b63"
                )

            if selected:
                rect(
                    page,
                    x - 0.9, y - 1.15,
                    x + BAR_W + 0.9,
                    y + 9.15,
                    edge="#c25a64",
                    width=0.65
                )

        # F1 heatmap.
        for j in range(20):

            value = matrix[i, j]

            if not np.isfinite(value):
                color = rgb("#eceff2")
            else:
                color = tuple(
                    float(c)
                    for c in blue(
                        np.clip(value, 0, 1)
                    )[:3]
                )

            page.draw_rect(
                fitz.Rect(
                    HEAT_X + j * HEAT_STEP,
                    Y_DATA + i * ROW_H,
                    HEAT_X + (j + 1) * HEAT_STEP + 0.04,
                    Y_DATA + (i + 1) * ROW_H + 0.04
                ),
                color=None,
                fill=color,
                overlay=True
            )

    # CREST red border, no winner stars.
    rect(
        page,
        HEAT_X - 0.3,
        Y_DATA - 0.4,
        HEAT_X + HEAT_W + 0.3,
        Y_DATA + ROW_H + 0.4,
        edge="#c25a64",
        width=0.75
    )

    # Vertical colorbar.
    for j in range(256):

        f0 = j / 256
        f1 = (j + 1) / 256

        color = tuple(
            float(c)
            for c in blue(
                1 - 0.5 * (f0 + f1)
            )[:3]
        )

        page.draw_rect(
            fitz.Rect(
                CB_X,
                Y_DATA + f0 * (Y_END - Y_DATA),
                CB_X + CB_W,
                Y_DATA + f1 * (Y_END - Y_DATA) + 0.015
            ),
            color=None,
            fill=color,
            overlay=True
        )

    rect(
        page,
        CB_X, Y_DATA,
        CB_X + CB_W, Y_END,
        edge="#99a4ad",
        width=0.35
    )

    for value, y in [
        (1.0, Y_DATA + 2.3),
        (0.5, (Y_DATA + Y_END) / 2 + 2),
        (0.0, Y_END)
    ]:
        text(
            page,
            CB_X + CB_W + 3.8,
            y,
            f"{value:.1f}",
            size=5.25,
            color="#3b434b"
        )

    text(
        page,
        CB_X + CB_W / 2,
        Y_DATA - 6.5,
        "F1",
        size=5.4,
        bold=True,
        color="#3e4852",
        align="center"
    )


def check_layout(pdf):
    """Check panel a, metric labels and removed headings."""

    with fitz.open(pdf) as document:

        spans = []

        for block in document[0].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for item in line["spans"]:
                    spans.append((
                        item["text"].strip(),
                        fitz.Rect(item["bbox"]),
                        float(item["size"])
                    ))

        for word in [
            "Detection",
            "Clustering",
            "Per-dataset F1"
        ]:
            need(
                not any(t == word for t, _, _ in spans),
                "Old heading still exists: " + word
            )

        for name in HEADERS:
            need(
                any(t == name for t, _, _ in spans),
                "Missing metric heading: " + name
            )

        labels = [
            (box, size)
            for name, box, size in spans
            if name == "a"
        ]

        need(
            len(labels) == 1
            and abs(labels[0][1] - 10) < 0.01,
            "Panel a size is incorrect"
        )

        need(
            sum(t == "n/a" for t, _, _ in spans) == 8,
            "Unexpected missing clustering entries"
        )

        need(
            all(box.y1 < 208.5 for _, box, _ in spans),
            "Panel a text overlaps panel b"
        )

        return {
            "a_text_bbox_pt": list(labels[0][0]),
            "font_size_pt": labels[0][1]
        }


def replace_b_letter(page):
    """
    Only replace the original rasterized b.
    No other lower-panel content is modified.
    """

    rect(
        page,
        0, 209, 26, 233,
        fill="#ffffff"
    )

    text(
        page,
        8.5,
        227.5,
        "b",
        size=10.0,
        bold=True,
        color="#101010"
    )


def verify_b_unchanged_except_letter(original, complete):
    """Compare all Fig. 3b pixels outside the letter patch."""

    scale = 2

    with fitz.open(complete) as document:

        clip = fitz.Rect(
            0, 210,
            original[0].rect.width,
            original[0].rect.height
        )

        a = original[0].get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=clip,
            alpha=False
        )

        b = document[0].get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            clip=clip,
            alpha=False
        )

        need(
            a.width == b.width
            and a.height == b.height,
            "Figure3b dimensions changed"
        )

        old = np.frombuffer(
            a.samples, np.uint8
        ).reshape(
            a.height, a.width, a.n
        )

        new = np.frombuffer(
            b.samples, np.uint8
        ).reshape(
            b.height, b.width, b.n
        )

        mask = np.ones(
            (a.height, a.width),
            dtype=bool
        )

        # Only the old/new b letter area may change.
        mask[
            :int((235 - 210) * scale),
            :int(28 * scale)
        ] = False

        need(
            np.array_equal(
                old[mask],
                new[mask]
            ),
            "Figure3b changed outside its panel letter"
        )

        spans = []

        for block in document[0].get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for item in line["spans"]:

                    if item["text"].strip() in {"a", "b"}:
                        spans.append((
                            item["text"].strip(),
                            item["bbox"],
                            item["size"]
                        ))

        aa = next(
            (x for x in spans if x[0] == "a"),
            None
        )

        bb = next(
            (x for x in spans if x[0] == "b"),
            None
        )

        need(
            aa is not None and bb is not None,
            "Panel labels missing"
        )

        need(
            abs(aa[1][0] - bb[1][0]) < 0.01,
            "a and b not horizontally aligned"
        )

        need(
            abs(aa[2] - bb[2]) < 0.01,
            "a and b font sizes differ"
        )

        need(
            abs(
                (bb[1][1] - 209)
                - aa[1][1]
            ) < 0.1,
            "a and b relative vertical positions differ"
        )

        return {
            "a_bbox": aa[1],
            "b_bbox": bb[1],
            "font_size_pt": aa[2],
            "Figure3b_other_pixels_identical": True
        }


def main():

    fg = (
        ROOT
        / "scRareCell/paper_figures/Figure3_real"
    )

    revision = fg / "revisions"

    master = (
        ROOT / "FINAL_FIGURES/Figure3_FINAL.pdf"
    )

    need(
        master.is_file()
        and sha(master) == MASTER_SHA,
        "Frozen Figure3 has changed"
    )

    # Find newest completed v10 source.
    candidates = sorted(
        revision.glob(
            "Figure3_layout_candidate_v10_*"
        )
    )

    need(
        len(candidates) > 0,
        "Cannot locate v10 results"
    )

    verified = []

    for candidate in candidates:

        mf = candidate / "MANIFEST.json"

        if not mf.is_file():
            continue

        try:
            manifest = json.loads(
                mf.read_text()
            )
        except ValueError:
            continue

        if (
            manifest.get("state")
            == "CANDIDATE_NOT_PUBLISHED"
            and manifest.get(
                "original_figure3_sha256"
            ) == MASTER_SHA
            and all(
                (
                    candidate / "source_data"
                    / (
                        variant
                        + "_scorecard_8metrics_UNCHANGED.csv"
                    )
                ).is_file()
                for variant in VARIANTS
            )
        ):
            verified.append(candidate)

    need(
        len(verified) > 0,
        "No completed v10 source found"
    )

    v10 = verified[-1]

    parent = json.loads(
        (v10 / "MANIFEST.json").read_text()
    )

    v9 = Path(parent["parent_v9"])

    need(
        v9.is_dir(),
        "Original v9 source directory missing"
    )

    bpms = (
        fg / "tables"
        / "Figure3_BPMS_test_20260924_182852"
        / "BPMS_COMMON10_long.csv"
    )

    need(
        bpms.is_file(),
        "Original BPMS file missing"
    )

    bp = pd.read_csv(bpms)

    need(
        len(bp) == 70
        and bp.dataset.nunique() == 10
        and bp.method.nunique() == 7,
        "BPMS common-10 scope changed"
    )

    bpms_means = bp.groupby("method").BPMS.mean()

    need(
        abs(bpms_means.loc["SCA"] - 0.5137751) < 1e-6,
        "SCA BPMS changed"
    )

    stamp = datetime.now(TZ).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = revision / (
        "Figure3_layout_candidate_v11_" + stamp
    )

    for folder in [
        "figures",
        "source_data",
        "qa"
    ]:
        (output / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    shutil.copy2(
        Path(__file__).resolve(),
        output / "SCRIPT_USED.py"
    )

    sources = {
        str(p): sha(p)
        for p in [
            master,
            v10 / "MANIFEST.json",
            bpms,
            Path(__file__).resolve()
        ]
    }

    try:

        with fitz.open(master) as original:

            need(
                len(original) == 1,
                "Figure3 must have one PDF page"
            )

            w = original[0].rect.width
            h = original[0].rect.height

            need(
                abs(w - 612) < 1
                and 730 < h < 746,
                "Unexpected Figure3 dimensions"
            )

            for variant in VARIANTS:

                scorefile = (
                    v10 / "source_data"
                    / (
                        variant
                        + "_scorecard_8metrics_UNCHANGED.csv"
                    )
                )

                heatfile = (
                    v10 / "source_data"
                    / (
                        variant
                        + "_F1_UNCHANGED.csv"
                    )
                )

                refscore = (
                    v9 / "source_data"
                    / (
                        variant
                        + "_scorecard_8metrics.csv"
                    )
                )

                refheat = (
                    v9 / "source_data"
                    / (
                        variant
                        + "_F1_heatmap_unchanged.csv"
                    )
                )

                for p in [
                    scorefile, heatfile,
                    refscore, refheat
                ]:
                    need(
                        p.is_file(),
                        "Missing scientific source: " + str(p)
                    )
                    sources[str(p)] = sha(p)

                score = (
                    pd.read_csv(
                        scorefile, index_col=0
                    )
                    .reindex(METHODS)
                )

                heat = (
                    pd.read_csv(
                        heatfile, index_col=0
                    )
                    .reindex(
                        index=DATASETS,
                        columns=METHODS
                    )
                )

                ref = (
                    pd.read_csv(
                        refscore, index_col=0
                    )
                    .reindex(METHODS)
                )

                href = (
                    pd.read_csv(
                        refheat, index_col=0
                    )
                    .reindex(
                        index=DATASETS,
                        columns=METHODS
                    )
                )

                need(
                    set(METRICS).issubset(score.columns),
                    "Eight metric columns missing"
                )

                need(
                    np.allclose(
                        score[METRICS].to_numpy(float),
                        ref[METRICS].to_numpy(float),
                        atol=1e-9,
                        rtol=0,
                        equal_nan=True
                    ),
                    "Scientific scorecard changed versus v9"
                )

                need(
                    np.allclose(
                        heat.to_numpy(float),
                        href.to_numpy(float),
                        atol=1e-9,
                        rtol=0,
                        equal_nan=True
                    ),
                    "F1 values changed versus v9"
                )

                for method in METHODS[:7]:
                    need(
                        abs(
                            score.loc[method, "BPMS"]
                            - bpms_means.loc[method]
                        ) < 2e-6,
                        "BPMS mismatch: " + method
                    )

                need(
                    score.loc[
                        METHODS[:7],
                        ["NMI", "BPMS"]
                    ].notna().all().all(),
                    "NMI/BPMS missing"
                )

                expected_n = (
                    14 if variant.startswith("historical")
                    else 15
                )

                need(
                    int(heat.SCA.notna().sum())
                    == expected_n,
                    "SCA 14/15 versions mixed"
                )

                # Standalone vector Figure3a.
                top = (
                    output / "figures"
                    / (
                        variant
                        + "_Figure3A_v11.pdf"
                    )
                )

                doc = fitz.open()

                page = doc.new_page(
                    width=w,
                    height=209
                )

                render(page, score, heat)

                doc.save(
                    top,
                    garbage=4,
                    deflate=True
                )

                top.with_suffix(".svg").write_text(
                    page.get_svg_image(
                        text_as_path=False
                    ),
                    encoding="utf-8"
                )

                page.get_pixmap(
                    matrix=fitz.Matrix(3, 3),
                    alpha=False
                ).save(
                    str(top.with_suffix(".png"))
                )

                doc.close()

                layout = check_layout(top)

                # Complete Figure 3.
                combined = (
                    output / "figures"
                    / (
                        variant
                        + "_Figure3_AB_v11_CANDIDATE.pdf"
                    )
                )

                document = fitz.open()

                page = document.new_page(
                    width=w,
                    height=h
                )

                page.show_pdf_page(
                    page.rect,
                    original,
                    0
                )

                rect(
                    page,
                    0, 0, w, 209,
                    fill="#ffffff"
                )

                render(page, score, heat)

                # Align the b letter to the new a.
                replace_b_letter(page)

                document.save(
                    combined,
                    garbage=4,
                    deflate=True
                )

                document.close()

                label_qa = verify_b_unchanged_except_letter(
                    original,
                    combined
                )

                (
                    output / "qa"
                    / (
                        variant
                        + "_LABEL_ALIGNMENT.json"
                    )
                ).write_text(
                    json.dumps(
                        {**layout, **label_qa},
                        indent=2,
                        ensure_ascii=False
                    ) + "\n"
                )

                with fitz.open(combined) as document:
                    document[0].get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False
                    ).save(
                        str(combined.with_suffix(".png"))
                    )

                score.to_csv(
                    output / "source_data"
                    / (
                        variant
                        + "_scorecard_UNCHANGED.csv"
                    )
                )

                heat.to_csv(
                    output / "source_data"
                    / (
                        variant
                        + "_F1_UNCHANGED.csv"
                    )
                )

                print(
                    "[PASS]",
                    variant,
                    "a/b aligned at 10pt;"
                    " headings removed;"
                    " NMI/BPMS unchanged;"
                    " Fig3b preserved except letter b"
                )

                print(
                    "PREVIEW:",
                    combined.with_suffix(".png")
                )

        need(
            all(
                sha(Path(path)) == digest
                for path, digest in sources.items()
            ),
            "Input changed during drawing"
        )

        (
            output / "INPUT_SHA256.json"
        ).write_text(
            json.dumps(
                sources,
                indent=2,
                ensure_ascii=False
            ) + "\n"
        )

        manifest = {
            "version": output.name,
            "time_beijing": datetime.now(TZ).isoformat(),
            "state": "CANDIDATE_NOT_PUBLISHED",
            "source_v10": str(v10),
            "source_v9": str(v9),
            "master_sha256": MASTER_SHA,
            "changes": [
                "Removed three upper section titles",
                "Aligned a and b using 10pt bold lettering",
                "Preserved eight metric names",
                "Reduced upper-panel whitespace",
                "Preserved all eight metric values",
                "Preserved full F1 heatmap"
            ],
            "Figure3b": (
                "Only panel letter b replaced; "
                "all other pixels below y=210 unchanged"
            ),
            "science_values_changed": False
        }

        (
            output / "MANIFEST.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False
            ) + "\n"
        )

        print()
        print("[PASS] Both Figure3 v11 variants generated")
        print("[PASS] a and b use identical 10pt font")
        print("[PASS] Three upper headings removed")
        print("[PASS] NMI, BPMS, F1 and other values unchanged")
        print("[PASS] Figure3b unchanged except panel letter b")
        print("OUTPUT:", output)
        print("STATE: CANDIDATE_NOT_PUBLISHED")

    except Exception:

        (
            output / "qa/ERROR.txt"
        ).write_text(
            traceback.format_exc()
        )

        print(
            "[BLOCKED] See:",
            output / "qa/ERROR.txt"
        )

        raise


if __name__ == "__main__":
    main()

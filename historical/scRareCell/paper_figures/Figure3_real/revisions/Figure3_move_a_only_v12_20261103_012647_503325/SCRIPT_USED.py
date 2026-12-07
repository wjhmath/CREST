from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import hashlib
import sys
import shutil
import traceback
import numpy as np
import fitz

ROOT = Path(sys.argv[1]).resolve()

REV = (
    ROOT / "scRareCell/paper_figures/Figure3_real/revisions"
)

MASTER = ROOT / "FINAL_FIGURES/Figure3_FINAL.pdf"

LOCK = (
    "56485ffbfbdf8d71750fbda14417f0cee"
    "1a9c47bf3705a71827fdaacc056369b"
)

VARIANTS = (
    "historical_14_no_retina",
    "retina_15_newer_run_candidate"
)

TZ = timezone(timedelta(hours=8))

# Only requested modification
OLD_Y = 18.5
NEW_Y = 32.5
A_X = 8.5
A_FONT = 10.0


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()


def need(ok, message):
    if not ok:
        raise RuntimeError("[STOP] " + str(message))


def spans(page, value):
    return [
        s
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", [])
        for s in line["spans"]
        if s["text"].strip() == value
    ]


def move_a(source, target):

    with fitz.open(source) as pdf:

        need(
            len(pdf) == 1,
            "Expected one-page PDF"
        )

        page = pdf[0]

        old = [
            s for s in spans(page, "a")
            if abs(s["bbox"][0] - A_X) < 0.7
            and s["bbox"][1] < 30
        ]

        need(
            len(old) == 1,
            "Cannot uniquely locate original a"
        )

        s = old[0]
        old_box = fitz.Rect(s["bbox"])

        need(
            abs(s["size"] - A_FONT) < 0.05
            and abs(old_box.y0 - 7.8) < 1
            and abs(old_box.y1 - 21.57) < 1,
            "Original v11 letter geometry differs"
        )

        # Remove only the old vector letter a.
        page.add_redact_annot(
            fitz.Rect(
                old_box.x0 - 0.6,
                old_box.y0 - 0.6,
                old_box.x1 + 0.6,
                old_box.y1 + 0.6
            ),
            fill=(1, 1, 1)
        )

        page.apply_redactions(images=0)

        # Reinsert a at its new vertical location.
        page.insert_text(
            (A_X, NEW_Y),
            "a",
            fontsize=A_FONT,
            fontname="hebo",
            color=(0.063, 0.063, 0.063),
            overlay=True
        )

        pdf.save(
            target,
            garbage=4,
            deflate=True
        )

    # Check typography and unchanged pixels.
    with fitz.open(source) as old_pdf, fitz.open(target) as new_pdf:

        page = new_pdf[0]

        new_a = [
            s for s in spans(page, "a")
            if s["bbox"][0] < 20
        ]

        need(
            len(new_a) == 1,
            "New PDF must contain one panel a"
        )

        new_box = fitz.Rect(new_a[0]["bbox"])

        need(
            abs(new_box.x0 - old_box.x0) < 0.2
            and abs((new_box.y0 - old_box.y0) - 14) < 0.2
            and abs(new_a[0]["size"] - 10) < 0.01,
            "Letter repositioning failed"
        )

        metric_f1 = [
            s for s in spans(page, "F1")
            if 55 < s["bbox"][0] < 80
            and 25 < s["bbox"][1] < 40
        ]

        need(
            len(metric_f1) == 1
            and abs(
                new_box.y1 - metric_f1[0]["bbox"][3]
            ) < 0.6,
            "a does not align with metric heading level"
        )

        matrix = fitz.Matrix(2, 2)

        p1 = old_pdf[0].get_pixmap(
            matrix=matrix,
            alpha=False
        )

        p2 = new_pdf[0].get_pixmap(
            matrix=matrix,
            alpha=False
        )

        need(
            (p1.width, p1.height, p1.n)
            == (p2.width, p2.height, p2.n),
            "PDF dimensions differ"
        )

        a1 = np.frombuffer(
            p1.samples, np.uint8
        ).reshape(p1.height, p1.width, p1.n)

        a2 = np.frombuffer(
            p2.samples, np.uint8
        ).reshape(p2.height, p2.width, p2.n)

        changed = np.any(a1 != a2, axis=2)

        # Only the two positions of letter a may differ.
        outside = changed.copy()
        outside[10:82, 12:42] = False

        need(
            not outside.any(),
            "Unexpected changes outside panel letter a"
        )

        return {
            "old_bbox": list(old_box),
            "new_bbox": list(new_box),
            "changed_pixels": int(changed.sum()),
            "all_other_pixels_identical": True
        }


# -------------------------------------------------
# Freeze verification
# -------------------------------------------------

need(
    MASTER.is_file() and sha(MASTER) == LOCK,
    "Frozen Figure 3 differs"
)

parents = []

for folder in sorted(
    REV.glob("Figure3_layout_candidate_v11_*")
):

    mf = folder / "MANIFEST.json"

    if not mf.is_file():
        continue

    try:
        metadata = json.loads(mf.read_text())
    except (OSError, ValueError):
        continue

    if (
        metadata.get("state") != "CANDIDATE_NOT_PUBLISHED"
        or metadata.get("master_sha256") != LOCK
    ):
        continue

    valid = all(
        (
            folder / "figures"
            / f"{v}_Figure3_AB_v11_CANDIDATE.pdf"
        ).is_file()
        and (
            folder / "figures"
            / f"{v}_Figure3A_v11.pdf"
        ).is_file()
        for v in VARIANTS
    )

    if valid:
        parents.append(folder)

need(
    len(parents) > 0,
    "Cannot locate a complete v11 candidate"
)

PARENT = parents[-1]

stamp = datetime.now(TZ).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = REV / ("Figure3_move_a_only_v12_" + stamp)

(OUT / "figures").mkdir(
    parents=True, exist_ok=False
)
(OUT / "source_data").mkdir()
(OUT / "qa").mkdir()

shutil.copy2(
    Path(__file__).resolve(),
    OUT / "SCRIPT_USED.py"
)

inputs = [
    MASTER,
    PARENT / "MANIFEST.json",
    Path(__file__).resolve()
]

results = {}

try:

    for variant in VARIANTS:

        for stem in (
            f"{variant}_Figure3A",
            f"{variant}_Figure3_AB"
        ):

            complete = stem.endswith("_AB")

            old_name = (
                f"{stem}_v11_CANDIDATE.pdf"
                if complete
                else f"{stem}_v11.pdf"
            )

            new_name = (
                f"{stem}_v12_CANDIDATE.pdf"
                if complete
                else f"{stem}_v12.pdf"
            )

            source = PARENT / "figures" / old_name
            target = OUT / "figures" / new_name

            need(
                source.is_file(),
                "Missing input: " + str(source)
            )

            inputs.append(source)

            results[new_name] = move_a(
                source, target
            )

            with fitz.open(target) as pdf:

                pdf[0].get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    alpha=False
                ).save(
                    str(target.with_suffix(".png"))
                )

                if not complete:
                    target.with_suffix(".svg").write_text(
                        pdf[0].get_svg_image(
                            text_as_path=False
                        ),
                        encoding="utf-8"
                    )

        # Preserve the exact source data from v11.
        for suffix in (
            "scorecard_UNCHANGED.csv",
            "F1_UNCHANGED.csv"
        ):

            source = (
                PARENT / "source_data"
                / f"{variant}_{suffix}"
            )

            need(
                source.is_file(),
                "Missing data: " + str(source)
            )

            inputs.append(source)

            target = OUT / "source_data" / source.name

            shutil.copy2(source, target)

            need(
                sha(target) == sha(source),
                "Source Data changed"
            )

    hashes = {
        str(path): sha(path)
        for path in inputs
    }

    need(
        sha(MASTER) == LOCK
        and all(
            sha(Path(path)) == value
            for path, value in hashes.items()
        ),
        "Original inputs changed"
    )

    (OUT / "INPUT_SHA256.json").write_text(
        json.dumps(
            hashes,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    manifest = {
        "version": OUT.name,
        "time_beijing": datetime.now(TZ).isoformat(),
        "state": "CANDIDATE_NOT_PUBLISHED",
        "parent_v11": str(PARENT),
        "master_sha256": LOCK,
        "change": "Only move panel a down by 14 pt",
        "a_old_baseline": OLD_Y,
        "a_new_baseline": NEW_Y,
        "a_x": A_X,
        "font_size_pt": A_FONT,
        "scientific_values_changed": False,
        "figure3b_changed": False,
        "pixel_checks": results
    }

    (OUT / "MANIFEST.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    print()
    print("[PASS] a moved down by 14 pt")
    print("[PASS] a remains 10 pt, same left alignment")
    print("[PASS] All other pixels unchanged")
    print("[PASS] Figure 3b unchanged")
    print("[PASS] NMI, BPMS, F1 and Source Data unchanged")
    print("[PASS] Original Figure 3 and v11 preserved")

    print("PARENT v11:", PARENT)
    print("OUTPUT v12:", OUT)
    print(
        "PREVIEW:",
        OUT / "figures"
        / "retina_15_newer_run_candidate_Figure3_AB_v12_CANDIDATE.png"
    )

    print("STATE: CANDIDATE_NOT_PUBLISHED")

except Exception:

    (OUT / "qa/ERROR.txt").write_text(
        traceback.format_exc(),
        encoding="utf-8"
    )

    print(
        "[BLOCKED] See:",
        OUT / "qa/ERROR.txt"
    )

    raise


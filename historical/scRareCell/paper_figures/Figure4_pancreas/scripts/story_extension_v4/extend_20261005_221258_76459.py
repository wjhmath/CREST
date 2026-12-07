#!/usr/bin/env python3
"""Frozen Figure4 a-e + programs, ORA, signature robustness.
All input files are read-only.
"""

import argparse
import importlib.util
import json
import os
import re
import ssl
import sys
import textwrap
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu, hypergeom

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


LIBRARIES = [
    "MSigDB_Hallmark_2020",
    "Reactome_2022",
    "GO_Biological_Process_2023",
]

PROGRAMS = {
    "Beta identity": [
        "INS", "IAPP", "PCSK1", "PCSK2",
        "PDX1", "MAFA", "NKX6-1",
    ],
    # 不重复使用 d 面板的四个应激代表基因：
    # DDIT3 / HERPUD1 / ATF4 / TRIB3。
    # 但这些基因仍来自同一数据，不能称为独立验证。
    "UPR support": [
        "HSPA5", "HSP90B1", "DNAJB9",
        "EDEM1", "SEL1L", "MANF", "XBP1",
    ],
}

COLORS = {
    "Other beta": "#C5B8B3",
    "R3": "#167E88",
    "R12": "#C13765",
}


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf8",
    )


def bh(pvalues):
    p = np.asarray(pvalues, float)
    if not len(p):
        return p
    order = np.argsort(p, kind="stable")
    q = np.minimum.accumulate(
        (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1]
    )[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(q, 1)
    return result


def effect(a, b):
    """Standardized mean difference using pooled within-group SD."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sd = np.sqrt(
        (
            (len(a) - 1) * a.var(ddof=1)
            + (len(b) - 1) * b.var(ddof=1)
        )
        / (len(a) + len(b) - 2)
    )
    if sd <= 1e-12:
        return float("nan")
    return float((a.mean() - b.mean()) / sd)


def programs(X, genes, group, cache, audit_dir):
    """Expression-matched controls selected without cluster labels.

    Controls and gene definitions are frozen and reused.
    These are new control-adjusted scores, not the historical
    ER_UPR score or its reported d=1.41.
    """
    lookup = {gene: i for i, gene in enumerate(genes)}
    required = set(sum(PROGRAMS.values(), []))
    missing = sorted(required - set(lookup))

    if missing:
        raise ValueError(
            "Missing signature genes; no silent substitution: "
            + str(missing)
        )

    mean = np.asarray(X.mean(axis=0)).ravel()

    valid = np.array([
        gene not in required
        and not re.match(r"^(MT-|RPL|RPS)", gene)
        and gene not in {"MALAT1", "XIST"}
        for gene in genes
    ]) & (mean > 0)

    pool = np.where(valid)[0]

    if len(pool) < 100:
        raise ValueError(
            "Insufficient genes for expression-matched controls"
        )

    import hashlib

    digest = hashlib.sha256("\n".join(genes).encode())
    for array in [X.data, X.indices, X.indptr]:
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(
        json.dumps(PROGRAMS, sort_keys=True).encode()
    )

    key = digest.hexdigest()[:20]
    file = cache / f"programs_{key}.json"

    if file.exists():
        config = json.loads(file.read_text())
    else:
        controls = {}

        for gene in sorted(required):
            # 依据所有 beta 细胞的平均表达选择20个邻近基因。
            # 不依据 R12/R3 表达差异选择对照。
            order = np.lexsort((
                genes[pool],
                np.abs(mean[pool] - mean[lookup[gene]]),
            ))[:20]

            controls[gene] = genes[pool[order]].tolist()

        config = {
            "programs": PROGRAMS,
            "controls": controls,
            "n_controls_per_target": 20,
            "selection": "all beta pooled mean; no cluster labels",
            "matrix_key": key,
        }
        dump(file, config)

    if config["programs"] != PROGRAMS:
        raise ValueError("Frozen program definition changed")

    contributions = {}

    for gene in sorted(required):
        controls = config["controls"][gene]

        if (
            len(controls) != 20
            or not set(controls) <= set(lookup)
        ):
            raise ValueError("Invalid frozen controls")

        target = X[:, lookup[gene]].toarray().ravel()
        background = np.asarray(
            X[:, [lookup[c] for c in controls]].mean(axis=1)
        ).ravel()

        contributions[gene] = target - background

    scores = {}

    for name, target_genes in PROGRAMS.items():
        values = np.mean(
            [contributions[g] for g in target_genes],
            axis=0,
        )
        sd = values.std()

        if sd < 1e-12:
            raise ValueError("Constant program score: " + name)

        scores[name] = (values - values.mean()) / sd

        config.setdefault("scaling", {})[name] = {
            "mean": float(values.mean()),
            "sd": float(sd),
        }

    # 每次仅删除一个 target gene；不重新选择对照基因。
    sensitivity = []
    is_r12 = group == "R12"

    for omitted in ["All genes"] + PROGRAMS["UPR support"]:
        retained = [
            g for g in PROGRAMS["UPR support"]
            if g != omitted
        ]

        values = np.mean(
            [contributions[g] for g in retained],
            axis=0,
        )

        sensitivity.append({
            "omitted_gene": omitted,
            "n_genes": len(retained),
            "SMD": effect(values[is_r12], values[~is_r12]),
        })

    dump(
        audit_dir / "frozen_program_definitions.json",
        config,
    )

    return scores, pd.DataFrame(sensitivity)


def differential(X, genes, group, out):
    """Exploratory pooled-cell DE: R12 vs ALL other beta cells.

    This is not donor-level inference.
    """
    is_r12 = group == "R12"

    if is_r12.sum() < 10 or (~is_r12).sum() < 20:
        raise ValueError("Too few beta cells for DE")

    detected = np.asarray((X > 0).sum(axis=0)).ravel()

    # 分组前统一的检测条件；不是只测试 marker 或 HVG。
    keep = np.where(detected >= 10)[0]
    rows = []

    for start in range(0, len(keep), 128):
        indices = keep[start:start + 128]

        a = X[is_r12][:, indices].toarray()
        b = X[~is_r12][:, indices].toarray()

        pvalues = mannwhitneyu(
            a, b,
            axis=0,
            method="asymptotic",
            alternative="two-sided",
        ).pvalue

        # 先还原归一化线性表达，再求算术均值的 log2 FC。
        fold_changes = np.log2(
            (np.expm1(a).mean(axis=0) + 1e-8)
            / (np.expm1(b).mean(axis=0) + 1e-8)
        )

        for j, index in enumerate(indices):
            rows.append((
                genes[index],
                float(pvalues[j]),
                float(fold_changes[j]),
                float((a[:, j] > 0).mean()),
                float((b[:, j] > 0).mean()),
            ))

    result = pd.DataFrame(
        rows,
        columns=[
            "gene", "p_cell_level", "log2FC",
            "pct_R12", "pct_other_beta",
        ],
    )

    result["q_cell_level"] = bh(
        result.p_cell_level.fillna(1)
    )

    result.sort_values(
        ["q_cell_level", "gene"]
    ).to_csv(
        out / "R12_vs_other_beta_DE.csv",
        index=False,
    )

    result[["gene"]].to_csv(
        out / "tested_gene_universe.csv",
        index=False,
    )

    return result


def ssl_context():
    """Use an existing CA bundle; never disable TLS verification."""
    paths = [
        os.environ.get(key, "")
        for key in [
            "REQUESTS_CA_BUNDLE",
            "SSL_CERT_FILE",
            "PIP_CERT",
        ]
    ]

    try:
        import certifi
        paths.append(certifi.where())
    except ImportError:
        pass

    paths += [
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        str(Path(sys.prefix) / "ssl/cacert.pem"),
    ]

    for path in paths:
        if path and Path(path).is_file():
            try:
                return ssl.create_default_context(cafile=path)
            except (ssl.SSLError, OSError):
                pass

    return ssl.create_default_context()


def libraries(cache, audit_dir, sha):
    gene_sets = {}
    status = []

    for library in LIBRARIES:
        file = cache / (library + ".gmt")

        url = (
            "https://maayanlab.cloud/Enrichr/geneSetLibrary"
            "?mode=text&libraryName=" + library
        )

        try:
            if not file.exists():
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "scRareCell-figure-audit/1.0"
                    },
                )

                with urllib.request.urlopen(
                    request,
                    context=ssl_context(),
                    timeout=60,
                ) as response:
                    payload = response.read(
                        30 * 1024 * 1024 + 1
                    )

                if len(payload) > 30 * 1024 * 1024:
                    raise ValueError("GMT exceeds size limit")

                text = payload.decode("utf8")
            else:
                text = file.read_text()

            current = {}

            for line in text.splitlines():
                fields = line.rstrip().split("\t")

                if len(fields) >= 3:
                    genes = {
                        gene.strip().upper()
                        for gene in fields[2:]
                        if gene.strip()
                    }
                    if genes:
                        current[(library, fields[0])] = genes

            if len(current) < 30:
                raise ValueError(
                    "Not a valid gene-set library response"
                )

            if not file.exists():
                temporary = file.with_suffix(".part")
                temporary.write_text(text)
                temporary.replace(file)

            gene_sets.update(current)

            status.append({
                "library": library,
                "status": "OK",
                "url": url,
                "sha256": sha(file),
                "n_sets": len(current),
                "cached_file": str(file),
            })

        except Exception as error:
            status.append({
                "library": library,
                "status": "UNAVAILABLE",
                "url": url,
                "error": str(error),
            })

    dump(audit_dir / "library_status.json", status)
    return gene_sets, status


def enrichment(de, gene_sets, out):
    universe = set(de.gene)
    n_universe = len(universe)

    rows = []
    tested_sets = {}

    for direction, sign in [("Up", 1), ("Down", -1)]:
        query = set(
            de.loc[
                (de.q_cell_level < .05)
                & (sign * de.log2FC > .25),
                "gene",
            ]
        )

        for (library, term), genes in gene_sets.items():
            pathway = genes & universe

            if not 10 <= len(pathway) <= 500:
                continue

            hits = query & pathway

            pvalue = (
                float(hypergeom.sf(
                    len(hits) - 1,
                    n_universe,
                    len(pathway),
                    len(query),
                ))
                if query else 1.
            )

            fold = (
                (len(hits) / len(query))
                / (len(pathway) / n_universe)
                if query else 0.
            )

            tested_sets[(direction, library, term)] = pathway

            rows.append((
                direction, library, term,
                len(hits), len(pathway), len(query),
                fold, pvalue, ";".join(sorted(hits)),
            ))

    columns = [
        "direction", "library", "term",
        "overlap", "set_size", "query_size",
        "fold_enrichment", "p", "overlap_genes",
    ]

    result = pd.DataFrame(rows, columns=columns)

    if result.empty:
        result["q"] = pd.Series(dtype=float)
        result.to_csv(
            out / "ORA_all_terms.csv", index=False
        )
        return result, result

    # 正负方向、所有库、包括零重叠通路，统一进行 BH。
    result["q"] = bh(result.p)

    result.sort_values("q").to_csv(
        out / "ORA_all_terms.csv", index=False
    )

    # 不按“应激”等关键词挑结果。
    # 按 FDR 排序，并去除高度重复的通路，最多展示8条。
    chosen = []
    previous = []

    for _, row in result.sort_values(
        ["q", "p", "term"]
    ).iterrows():
        if row.q >= .05 or row.overlap < 3:
            continue

        pathway = tested_sets[
            (row.direction, row.library, row.term)
        ]

        redundant = any(
            row.direction == previous_direction
            and len(pathway & old) / len(pathway | old) > .5
            for previous_direction, old in previous
        )

        if redundant:
            continue

        chosen.append(row)
        previous.append((row.direction, pathway))

        if len(chosen) == 8:
            break

    shown = pd.DataFrame(chosen, columns=result.columns)

    shown.to_csv(
        out / "ORA_displayed_terms.csv",
        index=False,
    )

    return result, shown


def donor_audit(obs, scores, group, out, audit_dir):
    """Only explicit donor metadata; sample/batch is not assumed donor."""
    donor_columns = [
        c for c in obs
        if str(c).lower() in {
            "donor", "donor_id", "donorid",
            "individual", "individual_id",
            "patient_id", "subject_id",
        }
    ]

    candidates = [
        c for c in obs
        if re.search(
            "donor|sample|batch|patient|subject",
            str(c), re.I,
        )
    ]

    dump(
        audit_dir / "metadata_candidates.json",
        {
            str(c):
                obs[c].astype(str).value_counts().to_dict()
            for c in candidates
        },
    )

    valid = []

    for column in donor_columns:
        values = obs[column].astype(str).str.strip()

        missing = values.str.lower().isin([
            "", "nan", "none", "unknown", "na", "<na>",
        ])

        if (
            not missing.any()
            and 2 <= values.nunique() <= 30
        ):
            valid.append(column)

    if not valid:
        dump(audit_dir / "donor_status.json", {
            "status": "UNRESOLVED",
            "message":
                "No donor data inferred from batch or row order",
        })
        return

    donor = obs[valid[0]].astype(str)

    for column in valid[1:]:
        cross = pd.crosstab(
            donor, obs[column].astype(str)
        ) > 0

        if not (
            (cross.sum(0) == 1).all()
            and (cross.sum(1) == 1).all()
        ):
            dump(audit_dir / "donor_status.json", {
                "status": "CONFLICTING_COLUMNS",
                "columns": valid,
            })
            return

    rows = []

    for name in sorted(donor.unique()):
        same_donor = donor.to_numpy() == name
        target = same_donor & (group == "R12")
        rest = same_donor & (group != "R12")

        rows.append({
            "donor": name,
            "n_all_beta": int(same_donor.sum()),
            "n_R12_beta": int(target.sum()),
            "R12_fraction":
                float(target.sum() / same_donor.sum()),
            "UPR_mean_R12":
                float(scores["UPR support"][target].mean())
                if target.any() else np.nan,
            "UPR_mean_other_beta":
                float(scores["UPR support"][rest].mean())
                if rest.any() else np.nan,
            "paired_eligible":
                bool(target.sum() >= 5 and rest.sum() >= 20),
        })

    pd.DataFrame(rows).to_csv(
        out / "donor_recurrence_and_programs.csv",
        index=False,
    )

    dump(audit_dir / "donor_status.json", {
        "status": "AVAILABLE_FROM_METADATA",
        "column": valid[0],
        "note":
            "Descriptive donor means; no disease or "
            "artifact-exclusion inference",
    })


def clean(axis):
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)

    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#777777")
        axis.spines[side].set_linewidth(.55)

    axis.tick_params(
        labelsize=5.5, length=2,
        width=.5, pad=1.8,
    )


def add_bottom(
    figure, scores, group, shown,
    sensitivity, network_ok, height, yoff=0,
):
    def new_axis(x, y, w, h):
        return figure.add_axes([
            x / 180,
            (y + yoff) / height,
            w / 180,
            h / height,
        ])

    def panel_label(x, letter, title):
        figure.text(
            (x - 4) / 180,
            (58 + yoff) / height,
            letter,
            fontsize=9,
            weight="bold",
        )
        figure.text(
            x / 180,
            (58 + yoff) / height,
            title,
            fontsize=6.8,
        )

    # --------------------------------------------------------
    # f: actual program scores, all beta cells
    # --------------------------------------------------------

    panel_label(13, "f", "β-cell programs")
    axis = new_axis(13, 16, 39, 35)

    for name in ["Other beta", "R3", "R12"]:
        mask = group == name

        axis.scatter(
            scores["Beta identity"][mask],
            scores["UPR support"][mask],
            c=COLORS[name],
            s=1.2 if name == "Other beta" else 2.5,
            alpha=.4 if name == "Other beta" else .75,
            lw=0,
            rasterized=True,
        )

    axis.set_xlabel(
        "β identity score", fontsize=6, labelpad=2
    )
    axis.set_ylabel(
        "UPR support score", fontsize=6, labelpad=2
    )

    # 不画轨迹箭头，不拟合“正常→应激”的生物学转变。
    clean(axis)

    handles = [
        Line2D(
            [0], [0],
            marker="o", ls="", ms=3,
            c=COLORS[name],
            label="Other β" if name == "Other beta" else name,
        )
        for name in COLORS
    ]

    axis.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        fontsize=5.3,
        loc="upper left",
        bbox_to_anchor=(-.02, -.25),
        handletextpad=.3,
        columnspacing=.6,
    )

    # --------------------------------------------------------
    # g: actual ORA results
    # --------------------------------------------------------

    panel_label(65, "g", "R12 pathway enrichment")

    text_axis = new_axis(65, 16, 40, 35)
    axis = new_axis(107, 16, 18, 35)
    text_axis.set_axis_off()

    if len(shown):
        n = len(shown)

        axis.set_ylim(n - .5, -.5)
        text_axis.set_ylim(n - .5, -.5)

        for i, row in enumerate(shown.itertuples()):
            text = re.sub(
                r"\s*\((GO:\d+|R-HSA-\d+)\)\s*",
                "",
                row.term,
            )
            text = re.sub(
                r"^HALLMARK_", "", text
            ).replace("_", " ")
            text = re.sub(
                r"\s+R-HSA-\d+$", "", text
            )

            lines = textwrap.wrap(text, 34)

            if len(lines) <= 2:
                display_text = "\n".join(lines)
            else:
                display_text = (
                    lines[0] + "\n"
                    + textwrap.shorten(
                        " ".join(lines[1:]),
                        width=34,
                        placeholder="…",
                    )
                )

            # 完整名称保留在 ORA_displayed_terms.csv。
            text_axis.text(
                0, i, display_text,
                fontsize=5.0,
                linespacing=1.05,
                va="center",
            )

            axis.scatter(
                -np.log10(max(row.q, 1e-300)),
                i,
                s=19,
                c=(
                    COLORS["R12"]
                    if row.direction == "Up"
                    else COLORS["R3"]
                ),
                lw=0,
            )

        axis.set_yticks([])
        axis.set_xlim(left=0)
        axis.set_xlabel(
            "−log₁₀ FDR", fontsize=6, labelpad=2
        )

        clean(axis)
        axis.spines["left"].set_visible(False)

        text_axis.legend(
            handles=[
                Line2D(
                    [0], [0], marker="o", ls="", ms=3,
                    c=COLORS["R12"], label="Up",
                ),
                Line2D(
                    [0], [0], marker="o", ls="", ms=3,
                    c=COLORS["R3"], label="Down",
                ),
            ],
            frameon=False,
            ncol=2,
            fontsize=5.3,
            loc="upper left",
            bbox_to_anchor=(0, -.20),
        )
    else:
        axis.set_axis_off()

        message = (
            "No terms at FDR < 0.05"
            if network_ok
            else "Enrichment unavailable\nSee library_status.json"
        )

        text_axis.text(
            0, .55, message,
            transform=text_axis.transAxes,
            fontsize=6,
            color="#777777",
            va="center",
        )

    # --------------------------------------------------------
    # h: leave-one-gene-out sensitivity
    # --------------------------------------------------------

    panel_label(139, "h", "UPR robustness")
    axis = new_axis(154, 16, 20, 35)

    for i, row in enumerate(sensitivity.itertuples()):
        axis.scatter(
            row.SMD, i,
            s=20 if i == 0 else 12,
            c="#303438" if i == 0 else COLORS["R12"],
            lw=0,
        )

    axis.axvline(0, c="#C0C5C8", lw=.5)
    axis.set_yticks(range(len(sensitivity)))
    axis.set_yticklabels(
        ["All 7"]
        + ["−" + gene for gene in PROGRAMS["UPR support"]],
        fontsize=5.3,
    )
    axis.set_ylim(len(sensitivity) - .5, -.5)
    axis.set_xlabel(
        "R12 vs other β\nStandardized difference",
        fontsize=5.6,
        labelpad=2,
    )
    axis.set_title(
        "One gene omitted",
        fontsize=5.6,
        loc="left",
        pad=4,
    )

    clean(axis)

    values = sensitivity.SMD.dropna().to_numpy()

    if len(values):
        low = min(0, float(values.min()))
        high = max(0, float(values.max()))
        margin = max(.1, (high - low) * .15)
        axis.set_xlim(low - margin, high + margin)


def extend_canvas(figure):
    """Keep a-e physical dimensions unchanged; add 66 mm below."""
    old_height = 132.
    extra = 66.
    new_height = old_height + extra

    positions = [
        (axis, axis.get_position(original=True).bounds)
        for axis in figure.axes
    ]
    texts = [
        (text, text.get_position())
        for text in figure.texts
    ]
    lines = [
        (
            line,
            np.asarray(line.get_ydata(), float).copy(),
        )
        for line in figure.artists
        if isinstance(line, Line2D)
    ]

    figure.set_size_inches(
        180 / 25.4,
        new_height / 25.4,
        forward=True,
    )

    for axis, (x, y, w, h) in positions:
        axis.set_position([
            x,
            (y * old_height + extra) / new_height,
            w,
            h * old_height / new_height,
        ])

    for text, (x, y) in texts:
        text.set_position((
            x,
            (y * old_height + extra) / new_height,
        ))

    for line, y in lines:
        line.set_ydata(
            (y * old_height + extra) / new_height
        )

    return new_height


def safe_save(figure, stem, dpi, check):
    """Export the explicit Figure and reject suspiciously blank files."""
    if hasattr(figure, "set_layout_engine"):
        figure.set_layout_engine(None)

    FigureCanvasAgg(figure)
    check(figure)

    sizes = {}

    for extension in ["png", "pdf", "svg"]:
        final = Path(str(stem) + "." + extension)
        temporary = final.with_name(
            final.stem + ".tmp." + extension
        )

        figure.canvas.draw()

        Figure.savefig(
            figure,
            temporary,
            format=extension,
            dpi=dpi,
            facecolor="white",
            bbox_inches=None,
        )

        size = temporary.stat().st_size

        if size < 3000:
            raise RuntimeError(
                "Suspiciously small export: " + str(temporary)
            )

        if extension == "png":
            with Image.open(temporary) as image:
                values = np.asarray(image.convert("L"))
                ink = float((values < 235).mean())

                if ink < .0005:
                    raise RuntimeError(
                        "Blank PNG: " + str(temporary)
                    )

        elif extension == "svg":
            text = temporary.read_text()

            if (
                text.count("<path")
                + text.count("<image")
                < 10
            ):
                raise RuntimeError(
                    "Empty SVG: " + str(temporary)
                )

        else:
            if not temporary.read_bytes().startswith(b"%PDF-"):
                raise RuntimeError("Invalid PDF")

            try:
                import fitz

                with fitz.open(temporary) as document:
                    pixmap = document[0].get_pixmap(
                        matrix=fitz.Matrix(1, 1)
                    )
                    values = np.frombuffer(
                        pixmap.samples, np.uint8
                    )

                    if float((values < 235).mean()) < .0005:
                        raise RuntimeError("Blank PDF")

            except ImportError:
                pass

        temporary.replace(final)
        sizes[extension] = size

    return sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--base-script", required=True)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    root = Path(args.root)
    base = Path(args.base)
    run = Path(args.run)

    for folder in ["figures", "source_data", "audit", "logs"]:
        (run / folder).mkdir(parents=True, exist_ok=True)

    out = run / "figures"
    source = run / "source_data"
    audit_dir = run / "audit"

    cache = (
        root
        / "scRareCell/paper_figures/Figure4_pancreas"
        / "cache/story_extension_v4"
    )
    cache.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location(
        "v3", args.base_script
    )
    v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3)

    # 下方颜色以真正批准的 V3 脚本为准。
    COLORS.update({
        "Other beta": v3.BG,
        "R3": v3.TC["R3"],
        "R12": v3.TC["R12"],
    })

    old = json.loads(
        (base / "audit/figure_audit.json").read_text()
    )

    coordinates = pd.read_csv(
        base / "source_data/cell_coordinates_and_labels.csv.gz",
        dtype=str,
        keep_default_na=False,
    )

    if coordinates.cell_id.duplicated().any():
        raise ValueError("Duplicate frozen cell IDs")

    marker = pd.read_csv(
        base / "source_data/marker_blocks.csv"
    )
    arrays = np.load(
        base / "source_data/expression_for_figure.npz",
        allow_pickle=False,
    )

    if not np.array_equal(
        arrays["cell_id"].astype(str),
        coordinates.cell_id.to_numpy(),
    ):
        raise ValueError("Source row mismatch")

    heat_genes = arrays["heat_genes"].astype(str).tolist()
    cell_type = coordinates.reference.to_numpy()
    alias = coordinates.alias.to_numpy()
    xy = coordinates[["tSNE1", "tSNE2"]].to_numpy(float)

    center, side = v3.square_limits(xy)

    data = {
        "type": cell_type,
        "rare": coordinates.true_rare.to_numpy() == "1",
        "alias": alias,
        "xy": xy,
        "center": center,
        "side": side,
        "roi": tuple(old["zoom"]["bounds"]),
        "slot": tuple(old["zoom"]["inset_axes_fraction"]),
        "types": [
            t for t in v3.ATLAS_ORDER
            if t in set(cell_type)
        ],
        "rare_types": [
            t for t in v3.ATLAS_ORDER
            if np.any(
                (cell_type == t)
                & (coordinates.true_rare.to_numpy() == "1")
            )
        ],
        "genes": marker.gene.tolist(),
        "owners": marker.block.tolist(),
        "marker_X": arrays["marker_X"],
        "heat": arrays["heat"],
        "heat_genes": heat_genes,
        "block_sizes": [
            old["heatmap_blocks"][key]
            for key in ["Other beta", "R3", "R12"]
        ],
        "n_identity_genes": sum(
            g in v3.HEAT_GENES[:5] for g in heat_genes
        ),
    }

    # 不重新计算 t-SNE、聚类、预测或选择 marker。
    import scanpy as sc

    h5ad_path = Path(old["inputs"]["h5ad"]["path"])

    if v3.sha(h5ad_path) != old["inputs"]["h5ad"]["sha256"]:
        raise ValueError("Frozen H5AD changed")

    adata = sc.read_h5ad(h5ad_path)

    if not np.array_equal(
        adata.obs_names.astype(str),
        coordinates.cell_id,
    ):
        raise ValueError("H5AD ID order changed")

    X, genes, expression_info = v3.expression(
        adata,
        old["expression"]["input_kind"],
    )

    if expression_info != old["expression"]:
        raise ValueError("Expression provenance changed")

    lookup = {
        str(g).upper(): i
        for i, g in enumerate(genes)
    }

    # 上下两部分必须来自同一表达层。
    test = X[
        :,
        [lookup[g.upper()] for g in data["genes"]],
    ].toarray()

    if not np.allclose(
        test, data["marker_X"],
        rtol=1e-6, atol=1e-7,
    ):
        raise ValueError("Upper/lower expression mismatch")

    beta = cell_type == "beta"
    beta_X = X[beta].tocsr()

    genes = np.char.upper(
        np.asarray(genes, dtype=str)
    )

    if len(set(genes)) != len(genes):
        raise ValueError("Duplicated gene symbols")

    group = np.where(
        alias[beta] == "R12",
        "R12",
        np.where(
            alias[beta] == "R3",
            "R3",
            "Other beta",
        ),
    )

    for label, raw_id in [("R3", "9"), ("R12", "18")]:
        if set(
            coordinates.loc[
                alias == label, "predicted_label"
            ]
        ) != {raw_id}:
            raise ValueError("Frozen R alias changed")

    print(
        "[SCORES] Frozen targets + expression-matched controls",
        flush=True,
    )

    scores, sensitivity = programs(
        beta_X, genes, group, cache, audit_dir
    )

    pd.DataFrame({
        "cell_id": coordinates.cell_id.to_numpy()[beta],
        "group": group,
        **scores,
    }).to_csv(
        source / "beta_program_scores.csv",
        index=False,
    )

    sensitivity.to_csv(
        source / "UPR_leave_one_gene_out.csv",
        index=False,
    )

    print(
        "[DE] R12 versus all other annotated beta cells",
        flush=True,
    )
    de = differential(beta_X, genes, group, source)

    print(
        "[ORA] Downloading/caching gene sets; "
        "TLS verification enabled",
        flush=True,
    )

    gene_sets, library_status = libraries(
        cache, audit_dir, v3.sha
    )

    for item in library_status:
        if item["status"] != "OK":
            print(
                "[WARNING]",
                item["library"],
                item.get("error", ""),
                flush=True,
            )

    all_terms, shown_terms = enrichment(
        de, gene_sets, source
    )
    network_ok = bool(gene_sets)

    # 只审计明确的 donor 字段，不从行号或 batch 猜供者。
    obs = adata.obs.copy()
    label_file = Path(old["inputs"]["labels"]["path"])

    labels, _ = v3.align(
        obs,
        pd.read_csv(
            label_file,
            dtype=str,
            keep_default_na=False,
        ),
        "labels",
    )

    for column in labels:
        if column not in obs:
            obs[column] = labels[column]

    donor_audit(
        obs.iloc[np.where(beta)[0]],
        scores, group, source, audit_dir,
    )

    # 用冻结源数据重绘，保留矢量；不拼接截图。
    exported = {}

    def save_hook(figure, path, dpi):
        if Path(path).name == "Figure4_Pancreas_v3":
            exported["AE"] = safe_save(
                figure,
                out / "Figure4_AE_REEXPORTED",
                dpi,
                v3.text_check,
            )

            height = extend_canvas(figure)

            add_bottom(
                figure,
                scores,
                group,
                shown_terms,
                sensitivity,
                network_ok,
                height,
            )

            exported["AH"] = safe_save(
                figure,
                out / "Figure4_Pancreas_AH_v4",
                dpi,
                v3.text_check,
            )
        else:
            exported[Path(path).name] = safe_save(
                figure,
                out / Path(path).name,
                dpi,
                v3.text_check,
            )

        plt.close(figure)
        return {"text_outside_canvas": 0}

    v3.save = save_hook
    drawing_audit = {}

    v3.draw(
        data, out, source,
        drawing_audit, args.dpi,
    )

    bottom = plt.figure(
        figsize=(180 / 25.4, 66 / 25.4),
        dpi=150,
    )

    add_bottom(
        bottom,
        scores,
        group,
        shown_terms,
        sensitivity,
        network_ok,
        66.,
    )

    exported["FGH"] = safe_save(
        bottom,
        out / "Figure4_FGH_v4",
        args.dpi,
        v3.text_check,
    )
    plt.close(bottom)

    # 检查上下拼接前后，上方区域是否保持一致。
    with (
        Image.open(out / "Figure4_AE_REEXPORTED.png") as before,
        Image.open(out / "Figure4_Pancreas_AH_v4.png") as after,
    ):
        a = np.asarray(before.convert("RGB")).astype(float)
        b = np.asarray(after.convert("RGB"))[
            :before.height, :before.width
        ].astype(float)

        pixel_error = float(np.abs(a - b).mean())

    dump(audit_dir / "extension_audit.json", {
        "base_run": str(base),
        "base_script": args.base_script,
        "created": datetime.now(timezone.utc).isoformat(),
        "base_script_sha256": v3.sha(args.base_script),
        "n_beta": int(beta.sum()),
        "group_counts":
            pd.Series(group).value_counts().to_dict(),
        "ORA_libraries": library_status,
        "library_family_complete":
            all(i["status"] == "OK" for i in library_status),
        "ORA_tests": len(all_terms),
        "ORA_displayed_terms": len(shown_terms),
        "export_bytes": exported,
        "upper_pixel_mean_abs_difference_0_255":
            pixel_error,
        "comparison":
            "R12 vs all other beta; controls include R3 and R8",
        "DE":
            "Exploratory pooled-cell Mann-Whitney; "
            "BH across all tested genes",
        "ORA":
            "Hypergeometric; BH across BOTH directions "
            "and ALL tested terms; not GSEA",
        "scores":
            "New control-adjusted signatures, "
            "NOT the historical ER_UPR d=1.41",
        "robustness":
            "Leave-one-gene-out sensitivity, not independent "
            "validation or reclustering stability",
        "interpretation":
            "No normal/diseased, dedifferentiation, causal, "
            "or novel-cell-type claim",
    })

    (audit_dir / "figure_legend_notes.txt").write_text(
        "a-e replay frozen v3 sources. "
        "f shows all annotated beta cells using label-blind, "
        "expression-matched-control corrected signature scores "
        "standardized across all beta cells. "
        "UPR support uses seven predefined genes excluding "
        "DDIT3/HERPUD1/ATF4/TRIB3; these are NOT independent "
        "data or genes withheld from original clustering. "
        "g uses the complete expressed-and-tested beta gene "
        "universe, not the 32 marker genes. Queries use "
        "exploratory gene q<0.05 and |log2FC|>0.25. "
        "Term q is corrected across both directions and all "
        "libraries; displayed significant terms are greedily "
        "redundancy-pruned (gene-set Jaccard>0.5) in q order. "
        "No stress-term keyword selection. "
        "h reuses frozen controls, omits one UPR target at a time "
        "and shows R12-versus-other-beta pooled-SD standardized "
        "differences. It is descriptive sensitivity, not a "
        "biological replicate test. Donor, doublet, ambient RNA, "
        "dissociation stress and external replication remain "
        "separate validation tasks.\n",
        encoding="utf8",
    )

    print(
        "[DONE]",
        out / "Figure4_Pancreas_AH_v4.png",
    )
    print(
        "[TOP REGION PIXEL DIFFERENCE]",
        round(pixel_error, 5),
    )
    print(
        "[ENRICHMENT]",
        len(gene_sets), "gene sets loaded;",
        len(shown_terms), "terms displayed",
    )

    for name, sizes in exported.items():
        print("[FILE BYTES]", name, sizes)


if __name__ == "__main__":
    main()

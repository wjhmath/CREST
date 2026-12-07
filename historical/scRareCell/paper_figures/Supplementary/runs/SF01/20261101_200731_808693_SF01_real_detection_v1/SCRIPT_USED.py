#!/usr/bin/env python3
"""CREST supplementary SF01: read frozen metrics; never rerun models."""

import sys
import os
import re
import json
import hashlib
import shutil
import tempfile
import fcntl
import traceback
import platform

from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import fitz

VERSION = "SF01_real_detection_v1"
TZ = timezone(timedelta(hours=8))

FIG3_SHA = (
    "56485ffbfbdf8d71750fbda14417f0cee"
    "1a9c47bf3705a71827fdaacc056369b"
)

# Fixed Figure 3 order.
# The numbers below are version checks, NOT the plotted input.
DATASETS = [
    ("GSE63473_Retina", "Retina", .942737),
    ("PBMC3k", "PBMC3k", .900000),
    ("Pollen", "Pollen", .789474),
    ("GSE194122_Bench3", "Bench3", .773925),
    ("GSE103322", "HNSCC", .768260),
    ("GSE93374", "Hypothal", .745508),
    ("GSE194122_BMMC", "BMMC", .735513),
    ("GSE119531", "UUO kidney", .709472),
    ("GSE103354", "Airway", .708601),
    ("Tonsil", "Tonsil", .706813),
    ("GSE223155", "Colliculus", .704579),
    ("GSE159115_normal", "Kidney", .684485),
    ("GSE139658", "iLNs", .628512),
    ("GSE115469", "Liver", .624939),
    ("GSE45719", "Embryo", .586207),
    ("GSE164378", "CITE-seq", .570401),
    ("Crohn", "Crohn", .568445),
    ("GSE84133", "Pancreas", .523542),
    ("GSE150580", "Mammary", .432333),
    ("GSE67835", "Cortex", .430108),
]

METHODS = [
    "scRareCell", "aKNNO", "GiniClust3", "CellSIUS",
    "EDGE", "RaceID3", "SCA", "scCAD", "GapClust",
    "FiRE", "CIARA"
]

METRICS = ["F1", "MCC", "Kappa", "G_mean", "Precision", "Recall"]

ALIASES = {
    "F1": {"f1", "f1score"},
    "MCC": {"mcc", "matthewscorrelationcoefficient"},
    "Kappa": {
        "kappa", "cohenkappa", "cohenskappa", "cohenkappascore"
    },
    "G_mean": {"gmean", "gmeans", "geometricmean", "gmeanscore"},
    "Precision": {"precision", "prec"},
    "Recall": {"recall", "rec"},
}

GOOD = {
    "success", "successful", "ok", "completed",
    "complete", "done", "finished", "passed"
}
BAD = {
    "error", "failed", "failure", "oom", "timeout",
    "timedout", "killed", "crashed", "aborted",
    "skipped", "notrun", "pending", "running",
    "cancelled", "canceled"
}

# Analysis status and figure status are tracked separately.
TASKS = [
    ("SF01", "P1", "完整模拟/真实基准", "RESULTS_EXIST",
     "frozen metric JSON; MAIN6 tables; common-10 BPMS",
     "六检测分布;模拟重复;全局聚类", "real detection first"),
    ("SF02", "P1", "逐稀有类型恢复", "NEEDS_AGGREGATION",
     "result.csv; labels.csv; cell-ID bridge; fixed rare truth",
     "逐类型覆盖和簇匹配", "SF01"),
    ("SF03", "P2", "恢复/拆分/合并", "NEEDS_AGGREGATION",
     "cell predictions; fixed coordinates; ID mapping",
     "固定坐标的结果与错误结构", "SF02"),
    ("SF04", "P1", "RareQ/Leiden比较", "NEW_RUNS_REQUIRED",
     "same FINAL20 inputs; releases; parameters; outputs",
     "检测-聚类取舍及分辨率曲线", "input/evaluator lock"),
    ("SF05", "P1", "剪枝与混合消融", "NEW_RUNS_REQUIRED",
     "frozen training; equal update budget; paired seeds",
     "表征组件贡献", "protocol before training"),
    ("SF06", "P1", "融合与共识消融", "NEW_ANALYSIS_REQUIRED",
     "CL/PCA embeddings; aligned IDs; dimensions; votes",
     "CL/PCA/固定融合/共识", "embedding order"),
    ("SF07", "P2", "参数与随机性", "PARTIAL_HISTORY",
     "parameter grid; train/inference seeds; calls; metrics",
     "局部参数与成员稳定性", "SF05/SF06"),
    ("SF08", "P1", "同谱系弱状态", "NEW_RUNS_REQUIRED",
     "counts; generator; programme truth; seeds",
     "丰度和信号强度恢复", "simulation protocol"),
    ("SF09", "P2", "极低丰度/覆盖度", "NEW_RUNS_REQUIRED",
     "raw counts; target sizes; thinning fractions; seeds",
     "低丰度与覆盖度曲线", "simulation protocol"),
    ("SF10", "P1", "无稀有/批次对照", "NEW_RUNS_REQUIRED",
     "null generator; major-type subset; batch/type truth",
     "FPR与伪簇频率", "simulation protocol"),
    ("SF11", "P2", "规模与资源", "PARTIAL_HISTORY",
     "runtime; hardware; memory; input sizes",
     "端到端与分阶段资源", "matched hardware"),
    ("SF12", "P2", "BPMS控制分区", "NEW_SMALL_ANALYSIS",
     "frozen BPMS; reference/control partitions",
     "正确/拆分/合并/极端分区", "BPMS definition"),
    ("SF13", "P1", "胰腺供者/QC/身份", "PARTIAL_HISTORY",
     "donors; cluster labels; counts; scores; DE",
     "供者方向和完整簇身份", "Figure4 outputs"),
    ("SF14", "P3", "独立胰腺验证", "NEW_RUNS_REQUIRED",
     "independent dataset; frozen signature; predictions",
     "外部低频应激状态", "SF13/signature lock"),
    ("SF15", "P1", "肾损伤样本动态", "PARTIAL_HISTORY",
     "24-library map; PT counts; external cohort",
     "样本阶段丰度与程序", "Figure5 outputs"),
    ("SF16", "P2", "肾脏空间迁移/邻域", "PARTIAL_HISTORY",
     "R/L scores; calibration; gate; regions; annular counts",
     "固定阈值迁移与区域匹配", "Figure5 outputs"),
    ("SF17", "P1", "蛋白三种子/身份", "ANALYSIS_REPORTED",
     "seed42/43/44 labels; aligned IDs; reference types",
     "种子重叠与全簇身份", "reuse Figure6 runs"),
    ("SF18", "P2", "实测蛋白/批次", "PARTIAL_HISTORY",
     "unimputed proteins; 59/57 pairs; batches; masks",
     "覆盖匹配效应与批次方向", "Figure6 pairs"),
    ("SF19", "P2", "脑空间全类型/比较", "PARTIAL_HISTORY",
     "C0-C28; Allen labels/confidence; method outputs",
     "全类型匹配和同输入比较", "Figure7 IDs"),
    ("SF20", "P3", "脑空间尺度/组织", "PARTIAL_HISTORY",
     "coordinates; regions; boundaries; reference confidence",
     "尺度与区域稳健性", "Figure7"),
    ("SF21", "P1", "克隆组成/条码覆盖", "ANALYSIS_REPORTED",
     "v15 concordance; 9 sample counts; 816 clone matrix",
     "条码覆盖与克隆组成", "reuse v15"),
    ("SF22", "P2", "克隆回收/终点", "PARTIAL_HISTORY",
     "size strata; 6 treatments; scores; bootstrap units",
     "完整回收与程序差异", "exclude invalid v13"),
]


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, text):
    fd, tmp = tempfile.mkstemp(prefix=".stage_", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def js(path, obj):
    atomic(
        path,
        json.dumps(
            obj, ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n"
    )


def norm(value):
    return re.sub("[^a-z0-9]", "", str(value).lower())


def metric_items(obj, prefix=""):
    if not isinstance(obj, dict):
        return []

    out = [
        (prefix + k, norm(k), v)
        for k, v in obj.items()
        if not isinstance(v, (dict, list))
    ]

    for k, v in obj.items():
        if norm(k) in {
            "metrics", "classification",
            "classificationmetrics", "detection"
        }:
            out += metric_items(v, prefix + k + ".")

    return out


def flags(obj):
    return [
        str(v)
        for key, k, v in metric_items(obj)
        if k in {"status", "state", "runstatus"}
    ]


def failure(value):
    n = norm(value)

    if n in GOOD or n in {
        "noerror", "noerrors", "0errors", "errorfree"
    }:
        return False

    if any(w in value for w in ("失败", "错误", "超时")):
        return True

    return n in BAD or any(
        w in n
        for w in (
            "outofmemory", "timeout", "exception",
            "failed", "failure", "error"
        )
    )


def run(root):
    root = root.resolve()
    sup = root / "scRareCell/paper_figures/Supplementary"

    require(
        sup.resolve().is_relative_to(root),
        "Output path leaves project"
    )

    reg = sup / "registry"
    reg.mkdir(parents=True, exist_ok=True)

    with (reg / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        rid = (
            datetime.now(TZ).strftime("%Y%m%d_%H%M%S_%f")
            + "_" + VERSION
        )
        out = sup / "runs/SF01" / rid
        out.mkdir(parents=True, exist_ok=False)

        for name in ("inputs", "source_data", "figures", "qa"):
            (out / name).mkdir()

        js(
            out / "STATUS.json",
            {"state": "RUNNING", "time_beijing": now()}
        )

        try:
            execute(root, sup, reg, out, rid)
        except Exception as exc:
            js(
                out / "STATUS.json",
                {
                    "state": "BLOCKED",
                    "time_beijing": now(),
                    "reason": str(exc)
                }
            )
            (out / "ERROR.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            print(
                "[BLOCKED]", exc, "\nReport:", out,
                flush=True
            )
            raise


def execute(root, sup, reg, out, rid):
    core = root / "scRareCell/run_rarecell.py"
    config = (
        root / "scRareCell/project_audit/config"
        / "final20_datasets.txt"
    )
    master = root / "FINAL_FIGURES/Figure3_FINAL.pdf"

    for path in (core, config, master):
        require(
            path.is_file(),
            "Missing required input: " + str(path)
        )

    require(
        sha(master) == FIG3_SHA,
        "Figure3 differs from 20261101_145000_label_correction; "
        "no automatic rebaseline"
    )

    config_text = config.read_text(encoding="utf-8-sig")
    found = []

    for line in config_text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue

        ids = [
            ds for ds, _, _ in DATASETS
            if re.search(
                r"(?<![\w])" + re.escape(ds) + r"(?![\w])",
                line
            )
        ]

        require(
            len(ids) == 1,
            "Ambiguous/unrecognized FINAL20 line: " + line
        )
        found += ids

    require(
        len(found) == 20 and len(set(found)) == 20,
        "FINAL20 membership is not exactly the frozen 20 tasks"
    )

    protected = [core, config]
    protected += sorted(
        (root / "FINAL_FIGURES").glob("Figure*.pdf")
    )
    protected += [
        p for p in [
            root / "scRareCell/ConMix.py",
            root / "scRareCell/models/sc_encoder.py",
            root / "scRareCell/prune/prune_simCLR.py"
        ]
        if p.is_file()
    ]

    before = {str(p): sha(p) for p in protected}
    baseline = reg / "BASELINE_LOCK.json"

    if baseline.exists():
        old = json.loads(
            baseline.read_text(encoding="utf-8")
        )
        require(
            old["protected_sha256"] == before,
            "Protected source changed; inspect before "
            "creating a new supplement baseline"
        )
    else:
        js(
            baseline,
            {
                "created_at_beijing": now(),
                "protected_sha256": before,
                "manuscript_basis": (
                    "CREST_Main_Supplement_LaTeX_20261101.zip "
                    "(conversation baseline; not a server copy)"
                ),
                "figure3_version":
                    "20261101_145000_label_correction"
            }
        )

    progress = reg / "PROGRESS.csv"
    columns = [
        "task", "priority", "topic", "analysis_status",
        "required_data", "deliverable", "dependency"
    ]

    if not progress.exists():
        table = pd.DataFrame(TASKS, columns=columns)
        table["figure_status"] = "NOT_GENERATED"
        table["latest_candidate"] = ""
        table["approved_version"] = ""
        table["updated_at_beijing"] = now()
        atomic(progress, table.to_csv(index=False))

    planfile = reg / "PLAN_v1.json"
    if not planfile.exists():
        js(
            planfile,
            [dict(zip(columns, row)) for row in TASKS]
        )

    selfpath = Path(__file__).resolve()
    shutil.copy2(selfpath, out / "SCRIPT_USED.py")

    sources = []

    def capture(path):
        require(
            path.resolve().is_relative_to(root),
            "Input symlink leaves project: " + str(path)
        )

        data = path.read_bytes()
        stat = path.stat()
        dest = out / "inputs" / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

        record = {
            "path": str(path),
            "snapshot": str(dest.relative_to(out)),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "mtime_beijing": datetime.fromtimestamp(
                stat.st_mtime, TZ
            ).isoformat(timespec="seconds")
        }
        sources.append(record)
        return data, record["sha256"]

    capture(config)

    rows = []
    diagnostics = []
    jitter = dict(zip(
        [ds for ds, _, _ in DATASETS],
        np.random.default_rng(20261101).uniform(-.15, .15, 20)
    ))

    for ds, label, _ in DATASETS:
        for method in METHODS:
            folder = (
                root / "benchmark/results/real"
                / method / ds
            )

            direct = any(
                (folder / name).is_file()
                for name in (
                    "classification_metrics.json",
                    "metrics.json"
                )
            )

            if direct:
                runs = [folder]
            else:
                runs = sorted({
                    p.parent
                    for name in (
                        "classification_metrics.json",
                        "metrics.json"
                    )
                    for p in folder.glob("*/" + name)
                })

            issue = (
                "MISSING_FILE" if not runs
                else "AMBIGUOUS_RUN" if len(runs) > 1
                else ""
            )

            objs = []
            seen_flags = []

            if not issue:
                for name in (
                    "classification_metrics.json",
                    "metrics.json",
                    "runtime_log.json"
                ):
                    path = runs[0] / name
                    if not path.is_file():
                        continue

                    data, digest = capture(path)

                    try:
                        obj = json.loads(data)
                        require(
                            isinstance(obj, dict),
                            "JSON root is not an object"
                        )

                        seen_flags += flags(obj)

                        if name != "runtime_log.json":
                            objs.append(
                                (path, digest, metric_items(obj))
                            )

                    except Exception as exc:
                        issue = "INVALID_JSON"
                        diagnostics.append({
                            "dataset": ds,
                            "method": method,
                            "issue": str(exc),
                            "path": str(path)
                        })

            if any(failure(s) for s in seen_flags):
                issue = "EXPLICIT_FAILURE"

            status_note = (
                ";".join(seen_flags)
                if seen_flags else "NOT_RECORDED"
            )

            for metric in METRICS:
                candidates = []
                badval = []

                for path, digest, items in objs:
                    for key, normalized, raw in items:
                        if normalized not in ALIASES[metric]:
                            continue

                        if raw is None:
                            continue

                        if isinstance(raw, str) and (
                            raw.strip().lower()
                            in {"", "na", "nan", "null", "none", "n/a"}
                        ):
                            continue

                        if isinstance(raw, float) and (
                            not np.isfinite(raw)
                        ):
                            continue

                        try:
                            require(
                                not isinstance(raw, bool),
                                "Boolean is not a metric"
                            )

                            value = float(raw)
                            require(
                                np.isfinite(value),
                                "Nonfinite value"
                            )

                            lower = (
                                -1 if metric in ("MCC", "Kappa")
                                else 0
                            )
                            require(
                                lower <= value <= 1,
                                "Value outside metric range"
                            )

                            candidates.append(
                                (value, str(path), digest, key)
                            )

                        except Exception as exc:
                            badval.append(
                                str(path) + ":" + key + ":" + str(exc)
                            )

                value = np.nan
                path_text = ""
                digest = ""
                key = ""
                state = issue

                if not state:
                    if badval:
                        state = "INVALID_VALUE"
                    elif not candidates:
                        state = "MISSING_FIELD"
                    elif (
                        max(c[0] for c in candidates)
                        - min(c[0] for c in candidates)
                        > 1e-6
                    ):
                        state = "CONFLICT"
                    else:
                        value, path_text, digest, key = candidates[0]
                        state = "RECORDED_VALUE"

                rows.append({
                    "dataset": ds,
                    "dataset_label": label,
                    "method": method,
                    "display_method": (
                        "CREST" if method == "scRareCell"
                        else method
                    ),
                    "metric": metric,
                    "value": value,
                    "state": state,
                    "status_record": status_note,
                    "source_path": path_text,
                    "source_sha256": digest,
                    "json_key": key,
                    "plot_jitter": jitter[ds],
                    "candidate_values": json.dumps(candidates),
                    "invalid_values": ";".join(badval)
                })

    df = pd.DataFrame(rows)

    df.to_csv(
        out / "source_data/detection_long.csv",
        index=False
    )
    pd.DataFrame(sources).to_csv(
        out / "INPUTS.csv", index=False
    )
    pd.DataFrame(
        diagnostics,
        columns=["dataset", "method", "issue", "path"]
    ).to_csv(
        out / "qa/parse_issues.csv", index=False
    )
    df.loc[df.state != "RECORDED_VALUE"].to_csv(
        out / "qa/missing_or_blocked.csv",
        index=False
    )

    summary = (
        df.groupby(["metric", "method"], sort=False)
        .agg(
            n=("value", "count"),
            mean=("value", "mean"),
            median=("value", "median")
        )
        .reset_index()
    )
    summary.to_csv(
        out / "source_data/summary.csv",
        index=False
    )

    crest = df[
        (df.method == "scRareCell") & (df.metric == "F1")
    ].set_index("dataset")

    mismatch = [
        ds for ds, _, expected in DATASETS
        if (
            not np.isfinite(crest.loc[ds, "value"])
            or abs(crest.loc[ds, "value"] - expected) > 1.1e-6
        )
    ]

    require(
        not mismatch,
        "CREST F1 fingerprint differs: " + ",".join(mismatch)
    )

    require(
        not df.state.isin([
            "CONFLICT", "INVALID_JSON",
            "AMBIGUOUS_RUN", "INVALID_VALUE"
        ]).any(),
        "Input ambiguity/invalid fields. Inspect "
        "qa/missing_or_blocked.csv; no silent replacement."
    )

    input_versions = {
        row["path"]: row["sha256"]
        for row in sources
    }
    input_lock = reg / "SF01_INPUT_LOCK.json"

    if input_lock.exists():
        require(
            json.loads(
                input_lock.read_text(encoding="utf-8")
            ) == input_versions,
            "SF01 inputs changed since first snapshot; "
            "review the version change before proceeding"
        )
    else:
        js(input_lock, input_versions)

    pd.DataFrame(
        [
            (i + 1, ds, label)
            for i, (ds, label, _) in enumerate(DATASETS)
        ],
        columns=["figure3_order", "dataset", "display_name"]
    ).to_csv(
        out / "source_data/dataset_order.csv",
        index=False
    )

    # Independent vector panels; no rasterization when combining.
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.titlesize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none"
    })

    panels = []

    for j, metric in enumerate(METRICS):
        fig, ax = plt.subplots(figsize=(3.65, 2.75))
        fig.subplots_adjust(
            left=.28, right=.98, bottom=.15, top=.87
        )

        labels = []

        for i, method in enumerate(METHODS):
            dat = df[
                (df.method == method)
                & (df.metric == metric)
                & df.value.notna()
            ]

            name = (
                "CREST" if method == "scRareCell"
                else method
            )
            labels.append(name + "  (" + str(len(dat)) + ")")

            if not len(dat):
                continue

            box = ax.boxplot(
                [dat.value.to_numpy()],
                positions=[i],
                vert=False,
                widths=.49,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                medianprops={"linewidth": 1.2},
                boxprops={"linewidth": .7},
                whiskerprops={"linewidth": .7},
                capprops={"linewidth": .7}
            )
            box["boxes"][0].set_alpha(.17)

            ax.set_prop_cycle(None)
            ax.scatter(
                dat.value,
                i + dat.plot_jitter,
                marker="D" if i == 0 else "o",
                s=10 if i == 0 else 7,
                alpha=.7 if i == 0 else .5,
                linewidths=0,
                zorder=3
            )

        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels(labels)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.set_ylim(len(METHODS) - .45, -.65)

        vals = df.loc[
            (df.metric == metric) & df.value.notna(),
            "value"
        ]
        lower = (
            min(0., np.floor(float(vals.min()) * 10) / 10)
            if len(vals) else 0.
        )

        ax.set_xlim(lower - .025, 1.025)
        ax.set_xticks(
            [x for x in [-1, -.5, 0, .5, 1] if x >= lower]
        )

        title = {"G_mean": "G-mean"}.get(metric, metric)
        ax.set_title(
            chr(97 + j) + "  " + title,
            loc="left", fontweight="bold", pad=7
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.15, linewidth=.5)
        ax.set_axisbelow(True)

        path = out / "figures" / ("panel_" + metric + ".pdf")
        fig.savefig(path)
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
        panels.append(path)

    pdf = out / "figures/SF01_real_detection.pdf"

    combo = fitz.open()
    width, height = 3.65 * 72, 2.75 * 72
    gap = 9

    page = combo.new_page(
        width=2 * width + gap,
        height=3 * height + 2 * gap
    )

    for j, path in enumerate(panels):
        x = (j % 2) * (width + gap)
        y = (j // 2) * (height + gap)

        with fitz.open(path) as panel:
            page.show_pdf_page(
                fitz.Rect(x, y, x + width, y + height),
                panel, 0
            )

    combo.save(pdf)
    combo.close()

    with fitz.open(pdf) as check:
        check[0].get_pixmap(
            matrix=fitz.Matrix(300 / 72, 300 / 72),
            alpha=False
        ).save(str(pdf.with_suffix(".png")))

    caption = (
        "Supplementary Fig. 1 (real-data detection component). "
        "Detection performance across the frozen FINAL20 benchmark tasks. "
        "Panels a-f show F1, MCC, Cohen's kappa, G-mean, precision "
        "and recall. Each point is one stored dataset-method metric; "
        "diamonds denote CREST and circles denote comparators. "
        "Boxes show Q1-Q3, central lines mark medians, and whiskers "
        "extend to the most extreme values within 1.5 IQR. "
        "All available observations, including zeros, are shown as points. "
        "Numbers in parentheses give the available task count for each metric. "
        "Input coverage is provided in the accompanying source data.\n"
    )
    (out / "CAPTION.txt").write_text(
        caption, encoding="utf-8"
    )

    protocol = (
        "This draft contains real-data detection only.\n"
        "Simulation and global-clustering components remain pending.\n"
        "Stored metrics are exported without recomputation.\n"
        "Missing fields and explicitly failed runs are not replaced by zero.\n"
        "Panels may have different dataset coverage; distributions are "
        "descriptive, not a paired superiority test.\n"
        "Unknown runtime status is recorded, not inferred from the score.\n"
    )
    (out / "qa/PROTOCOL.txt").write_text(
        protocol, encoding="utf-8"
    )

    require(
        all(sha(Path(p)) == digest for p, digest in before.items()),
        "Protected master/code changed during the run"
    )
    require(
        all(
            sha(Path(row["path"])) == row["sha256"]
            for row in sources
        ),
        "An input metric changed during the run"
    )

    output_files = [
        p for p in out.rglob("*")
        if p.is_file() and p.name not in {
            "STATUS.json", "MANIFEST.json", "READBACK.txt"
        }
    ]

    manifest = {
        "run_id": rid,
        "created_at_beijing": now(),
        "script_version": VERSION,
        "script_sha256": sha(selfpath),
        "state": "DRAWN_AWAITING_REVIEW",
        "scope": "SF01 real detection only; SF01 overall remains partial",
        "figure3_sha256": FIG3_SHA,
        "inputs": sources,
        "protected_sha256": before,
        "outputs_sha256": {
            str(p.relative_to(out)): sha(p)
            for p in output_files
        },
        "software": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "pymupdf": getattr(fitz, "VersionBind", "unknown"),
            "host": platform.node()
        },
        "metrics_recomputed": False,
        "frozen_figures_modified": False,
        "formal_publication": False
    }

    js(out / "MANIFEST.json", manifest)
    js(
        out / "STATUS.json",
        {
            "state": "DRAWN_AWAITING_REVIEW",
            "time_beijing": now()
        }
    )

    table = pd.read_csv(progress, keep_default_na=False)
    require(
        (table.task == "SF01").sum() == 1,
        "Invalid progress register"
    )

    mask = table.task == "SF01"
    table.loc[mask, "latest_candidate"] = str(out)
    table.loc[mask, "updated_at_beijing"] = now()

    if not table.loc[mask, "approved_version"].iloc[0]:
        table.loc[mask, "figure_status"] = (
            "PARTIAL_DRAFT_REAL_DETECTION"
        )

    atomic(progress, table.to_csv(index=False))

    event = {
        "time_beijing": now(),
        "task": "SF01",
        "event": "CANDIDATE_CREATED",
        "run_id": rid,
        "path": str(out)
    }

    with (reg / "EVENTS.jsonl").open(
        "a", encoding="utf-8"
    ) as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

    js(reg / "SF01_LATEST_CANDIDATE.json", event)

    readback = (
        f"RUN: {rid}\n"
        "STATE: DRAWN_AWAITING_REVIEW\n"
        f"FIGURE: {pdf}\n"
        f"SOURCE DATA: {out}/source_data/detection_long.csv\n"
        f"REGISTRY: {progress}\n"
        f"FIG3 SHA256: {sha(master)}\n"
        f"RECORDED METRIC VALUES: {df.value.notna().sum()}/{len(df)}\n"
        f"MISSING/BLOCKED VALUES: {df.value.isna().sum()}\n"
        "SCOPE: real detection only; other SF01 components remain pending.\n"
        "NO model rerun; NO edits to main figures, manuscript or frozen metrics.\n\n"
        + summary.to_string(index=False) + "\n"
    )

    (out / "READBACK.txt").write_text(
        readback, encoding="utf-8"
    )
    print(readback, flush=True)


if __name__ == "__main__":
    root = (
        Path(sys.argv[1]) if len(sys.argv) > 1
        else Path("/home/liyang/BioJiaheWang/RARECELL")
    )
    run(root)

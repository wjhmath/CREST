"""Verify the CREST publication against existing HPC experiment outputs."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent
AUDIT = REPO.parent
TRACE = AUDIT / "final_trace_20261207"
PROJECT = AUDIT.parent / "RARECELL"
PREVIOUS = AUDIT / "step01_20261207"
GROUPS = {
    "sim": {
        "figures": ("F2",),
        "scripts": ("sim_check_68k.py", "sim_check_predictions.py", "sim_check_logs.py", "sim_check_publication.py"),
        "tables": (
            "sim_60_inputs.tsv", "sim_660_detection.tsv", "sim_420_partition.tsv",
            "sim_330_type_matches.tsv", "sim_figure2b_corrections.tsv", "sim_60_core_log_parameters.tsv", "sim_publication_fields.tsv",
            "sim_publication_99_PDF_bars.tsv", "sim_publication_six_changes.tsv",
        ),
        "reports": ("sim_source_68k", "sim_validation", "sim_publication_validation"),
    },
    "real": {
        "figures": ("F3", "S1", "S2"),
        "scripts": ("real_check_source.py", "real_check_critical_pairs.py", "real_check_publication.py"),
        "tables": ("real_datasets.tsv", "real_prediction_checks.tsv", "real_raw_files.tsv", "real_publication_checks.tsv"),
        "reports": ("real_summary", "real_critical_pairs", "real_publication_checks"),
    },
    "cases": {
        "figures": ("F4", "F5", "F6", "F7", "F8", "S3", "S4"),
        "scripts": ("case_check_scientific.py", "case_check_figures.py", "case_check_supplementary.py"),
        "tables": (
            "case_file_evidence.tsv", "case_scientific_checks.tsv",
            "case_publication_checks.tsv", "case_supplementary_checks.tsv",
        ),
        "reports": ("case_evidence_details", "case_publication_issues", "case_supplementary_issues"),
    },
}
VOLATILE_FIELDS = {
    "sim_validation": {"final_workbook_status_at_run"},
    "sim_publication_validation": {"verified_utc", "label_aliases", "supplement_scenario_alias"},
}

def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        return reader.fieldnames, list(reader)

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def file_sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def same_sha(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"SHA-256 不一致 {path}")

def check_archive(figures, sources, references):
    for path in (REPO, TRACE, PREVIOUS):
        subprocess.run(["sha256sum", "--quiet", "--check", "SHA256SUMS"], check=True, cwd=path)
    for source in sources:
        same_sha(PROJECT / source["project_path"], source["sha256"])
        same_sha(REPO / source["archive_path"], source["sha256"])
    for ref in references:
        path = PROJECT / ref["project_path"]
        if ref["sha256"]:
            same_sha(path, ref["sha256"])
        elif not path.is_dir():
            raise ValueError(f"既有结果目录无法读取 {path}")
    for figure in figures.values():
        same_sha(TRACE / figure["published_member"], figure["published_member_sha256"])

def compare_table(result, frozen):
    result_header, result_rows = table(result)
    expected_header, expected_rows = table(frozen)
    if result_header != expected_header:
        raise ValueError(f"表头与已封存版本不同 {result.name}")
    if result.name == "real_publication_checks.tsv":
        # The maximum rounding residual is diagnostic. Statistical values and coverage
        # are checked by the original replay with the recorded per-field tolerances.
        column = "max_absolute_difference"
        expected_by_scope = {row["scope"]: row for row in expected_rows}
        for row in result_rows:
            reference = expected_by_scope.get(row["scope"])
            if reference and math.isclose(float(row[column]), float(reference[column]), rel_tol=0, abs_tol=1e-14):
                row[column] = reference[column]

    def rows_by_value(rows):
        return Counter(tuple(row[k] for k in result_header) for row in rows)
    actual = rows_by_value(result_rows)
    expected = rows_by_value(expected_rows)
    if actual != expected:
        raise ValueError(
            f"{result.name} 与已封存版本有 {sum((actual-expected).values())} 新增行"
            f"及 {sum((expected-actual).values())} 缺失行"
        )
    return len(result_rows)

def compare_report(result, frozen, name):
    actual = load_json(result)
    expected = load_json(frozen)
    for field in VOLATILE_FIELDS.get(name, ()):
        actual.pop(field, None)
        expected.pop(field, None)
    if name == "real_publication_checks":
        for scope, row in actual["checks"].items():
            baseline = expected["checks"].get(scope)
            metric = "max_absolute_difference"
            if baseline and math.isclose(row[metric], baseline[metric], rel_tol=0, abs_tol=1e-14):
                row[metric] = baseline[metric]
    if actual != expected:
        fields = sorted(key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key))
        raise ValueError(f"{name}.json 与已封存版本有差异 {', '.join(fields)}")
    if name in ("case_evidence_details", "case_publication_issues", "case_supplementary_issues"):
        for field, values in actual.items():
            if field != "details" and values:
                raise ValueError(f"{name}.json 验收失败 {field}")
    if name == "real_publication_checks" and (
        actual["exceptions_first_six_per_test"] or any(row["mismatch_count"] for row in actual["checks"].values())
    ):
        raise ValueError("真实基准终稿数值存在差异")
    if name == "sim_publication_validation" and actual["differences"]:
        raise ValueError("模拟基准终稿数值存在差异")

def verify_group(name, group, output):
    print(f"运行 {name} 数值复核", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for script in group["scripts"]:
        with (output / f"{Path(script).stem}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                [sys.executable, "-B", str(REPO / "verify" / script), str(output)],
                cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        if process.returncode:
            raise ValueError(f"{script} 退出码 {process.returncode}，参见 {log.name}")
    table_counts = {name: compare_table(output / name, TRACE / name) for name in group["tables"]}
    for report in group["reports"]:
        filename = f"{report}.json"
        compare_report(output / filename, TRACE / filename, report)
    return {"figures": group["figures"], "rows_by_table": table_counts, "reports": len(group["reports"])}

def run_validation(targets, figures, sources, references):
    check_archive(figures, sources, references)
    output = Path(tempfile.mkdtemp(prefix="step02_check_", dir=AUDIT))
    (output / "supplied_manuscript").symlink_to(TRACE / "supplied_manuscript", target_is_directory=True)
    print(f"核验报告目录 {output}", flush=True)
    result = {
        "status": "RUNNING",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "repository_manifest_sha256": file_sha(REPO / "SHA256SUMS"),
        "trace_manifest_sha256": file_sha(TRACE / "SHA256SUMS"),
        "all_publication_files": len(figures),
        "source_placements": len(sources),
        "unique_sources": len({row["sha256"] for row in sources}),
        "preserved_result_references": len(references),
        "requested": targets,
        "groups": {},
    }
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = {
                name: pool.submit(verify_group, name, group, output)
                for name, group in GROUPS.items()
                if name in targets or any(figure in targets for figure in group["figures"])
            }
            errors = []
            for name, task in pending.items():
                try:
                    result["groups"][name] = task.result()
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    errors.append(f"{name} {exc}")
            if errors:
                raise ValueError("\n".join(errors))
        result["status"] = "PASS"
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        result.update(status="FAIL", error=str(error))
        raise
    finally:
        (output / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"通过 {output / 'validation.json'}")

def main():
    _, figure_rows = table(REPO / "figures.tsv")
    figures = {row["figure"]: row for row in figure_rows}
    _, sources = table(REPO / "figure_sources.tsv")
    _, references = table(REPO / "figure_results.tsv")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出终稿图件")
    show = sub.add_parser("show", help="查看图件的代码、冻结结果和报告")
    show.add_argument("figure", choices=figures)
    sub.add_parser("check", help="核对稿件、源代码与结果引用的指纹")
    verify = sub.add_parser("verify", help="从旧结果复算与核对正式图表")
    verify.add_argument("targets", nargs="*", metavar="图号/组名", help="默认全部，组名 sim、real、cases")
    args = parser.parse_args()
    if args.command == "list":
        for figure, row in figures.items():
            print(f"{figure}\t{row['experiment']}\t{row['check_group']}")
    elif args.command == "show":
        entry = figures[args.figure]
        print(f"{entry['figure']} {entry['experiment']}")
        print(f"终稿 {TRACE / entry['published_member']}（第 {entry['compiled_pages']} 页）")
        print(f"证据 {TRACE / entry['evidence_report']}")
        print(f"执行入口 verify {entry['figure']}（{entry['check_group']}）")
        for row in sources:
            if row["figure"] == entry["figure"]:
                print(f"代码 {REPO / row['archive_path']} · {row['role']} · {row['provenance']}")
        for row in references:
            if row["figure"] == entry["figure"]:
                print(f"结果 {PROJECT / row['project_path']} · {row['role']}")
        print(entry["independent_check_and_limit"])
    elif args.command == "check":
        check_archive(figures, sources, references)
        print(f"通过 {len(figures)} 张终稿图、{len(sources)} 条代码关联和 {len(references)} 条既有结果关联")
    else:
        targets = args.targets or ["F1", *GROUPS]
        unknown = set(targets) - set(figures) - set(GROUPS)
        if unknown:
            parser.error("未知图号或组名 " + ", ".join(sorted(unknown)))
        run_validation(targets, figures, sources, references)

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"核验失败 {exc}", file=sys.stderr)
        sys.exit(1)

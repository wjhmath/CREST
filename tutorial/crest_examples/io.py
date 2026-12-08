"""Read locked tutorial inputs and write the example outputs."""

import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg

MANIFEST = Path(__file__).resolve().parents[2] / "paper/manifests/frozen_inputs.tsv"
BUNDLE_PAYLOAD = "CREST_experimental_reproduction_20261208/payload"


def read_inputs(case, *, archive=None, data_root=None):
    """Check and load the case's CSV tables from one source."""
    if (archive is None) == (data_root is None):
        raise ValueError("Provide exactly one of the release archive and extracted data root.")

    with MANIFEST.open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source, delimiter="\t")
                if row["figure"] == case.FIGURE]
    paths = {}
    for filename in case.INPUTS:
        matches = [row for row in rows if Path(row["path"]).name == filename]
        if len(matches) != 1:
            raise ValueError(f"Expected one locked {case.FIGURE} input named {filename}.")
        paths[filename] = matches[0]

    if archive is not None:
        members = {f"{BUNDLE_PAYLOAD}/{row['path']}": filename
                   for filename, row in paths.items()}
        raw = {}
        with tarfile.open(archive, "r|gz") as bundle:
            for member in bundle:
                if member.name in members and member.isfile():
                    with bundle.extractfile(member) as item:
                        raw[members[member.name]] = item.read()
                    if len(raw) == len(members):
                        break
    else:
        root = Path(data_root)
        raw = {filename: (root / row["path"]).read_bytes()
               for filename, row in paths.items()}

    tables = {}
    hashes = {}
    for filename, row in paths.items():
        if filename not in raw:
            raise ValueError(f"Missing locked input in the release archive: {filename}")
        sha256 = hashlib.sha256(raw[filename]).hexdigest()
        if sha256 != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {filename}.")
        hashes[filename] = sha256
        compression = "gzip" if filename.endswith(".gz") else None
        tables[filename] = pd.read_csv(io.BytesIO(raw[filename]), compression=compression)
    return tables, hashes


def write_receipt(output, report):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pending = output / ".validation.json.tmp"
    pending.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(output / "validation.json")


def begin_output(case, output):
    """Replace any previous success before checking the new inputs."""
    write_receipt(output, {"status": "IN_PROGRESS", "figure": case.FIGURE})


def write_outputs(case, output, hashes, summary, figure):
    """Save the plot, table and verification receipt."""
    output = Path(output)
    table_path = output / "summary.csv"
    plot_path = output / "plot.png"
    summary.to_csv(table_path, index=False, float_format="%.10g")
    FigureCanvasAgg(figure).print_png(plot_path)
    report = {
        "status": "PASS",
        "figure": case.FIGURE,
        "inputs": hashes,
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (table_path, plot_path)},
    }
    write_receipt(output, report)
    return report

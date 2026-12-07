"""Rebuild Figure 2 using the verified v5 layout and the 11/28 source tables."""
import os
import csv
import json
import fitz
import re
from pathlib import Path

import openpyxl
import pandas as pd

OUT = Path(__file__).resolve().parent
AUDIT = OUT.parent.parent
TRACE = AUDIT / "final_trace_20261207"
PROJECT = Path(os.environ["CREST_FINAL_REPO"]) / "historical"
SOURCE = PROJECT / "scRareCell/paper_figures/Figure2_simulation/scripts/plot_figure2_final_v5_CREST_11methods.py"

book = openpyxl.load_workbook(TRACE / "supplied_manuscript/data/CREST_Source_Data.xlsx", read_only=True, data_only=True)

def records(sheet, n):
    rows = iter(book[sheet].iter_rows(min_row=5, max_row=5+n, min_col=2, values_only=True))
    return dataframe(rows, n)

def dataframe(rows, n):
    columns = next(rows)
    data = pd.DataFrame(rows, columns=columns)
    assert len(data) == n
    return data.loc[:, data.columns.notna()]

def load_pub():
    det = records("Fig. 2a", 660)
    per_raw = records("Fig. 2b", 330)
    part = records("Fig. 2d", 420)
    assert set(per_raw.loc[per_raw.match_mode == "empty_rare_set", "F1"]) == {0}
    assert per_raw.groupby(["scenario", "method", "rare_type"]).size().eq(10).all()
    summary = per_raw.groupby(["scenario", "method", "rare_type"]).F1.agg(mean_F1="mean", sem_F1="sem").reset_index()
    methods = layer["get_method_order"](det)
    partition_methods = [method for method in methods if method in layer["CLUSTER_METHODS"]]
    summary.to_csv(OUT / "replotted_f2b_summary.tsv", index=False, sep="\t")
    return det, part, summary, methods, partition_methods

source = SOURCE.read_text()
source, root_count = re.subn(r"^ROOT = Path\(.+\)$", "ROOT = " + repr(str(OUT)), source, flags=re.M)
source = source.replace("ROOT = ", "ROOT = Path(", 1).replace("\nFIG2", ")\nFIG2", 1)
source, destination_count = re.subn(r"^OUTDIR = .+$", "OUTDIR = ROOT", source, flags=re.M)
assert root_count == destination_count == 1
source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("fig.savefig(PNG,", "fig.savefig(SVG,")))
layer = {"__name__": "isolated_figure2", "__file__": str(SOURCE)}
exec(compile(source, str(SOURCE), "exec"), layer)
layer["load_data"] = load_pub
layer["PDF"] = OUT / "reproduced.pdf"
layer["main"]()
book.close()

# The formal typesetting adds a black outline over the CREST row in panel d.
# It has the exact same extent as the original red row highlight.
temporary = OUT / "outlined.pdf"
with fitz.open(OUT / "reproduced.pdf") as pdf:
    page = pdf[0]
    highlights = [
        d["rect"] for d in page.get_drawings()
        if d["type"] == "s" and d["color"] and d["rect"].width > 500
        and 1010 < d["rect"].y0 < 1018 and 1055 < d["rect"].y1 < 1067
        and d["color"][0] > .8 and d["color"][1] < .4
    ]
    assert len(highlights) == 1
    page.draw_rect(highlights[0],color=(0,0,0),width=2.2,lineJoin=1)
    pdf.save(temporary,garbage=4,deflate=True)
temporary.replace(OUT/"reproduced.pdf")


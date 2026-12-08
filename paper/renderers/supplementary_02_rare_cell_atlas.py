"""Rebuild the seven atlas pages using the original layout and final names."""
import os
import importlib.util
import fitz
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from matplotlib.transforms import ScaledTranslation

OUT = Path(__file__).resolve().parent
AUDIT = Path(os.environ["CREST_DATA_ROOT"]) / "CREST_repository_audit"
TRACE = AUDIT / "final_trace_20261207"
SOURCE = Path(os.environ["CREST_FINAL_REPO"]) / "paper/layouts/supplementary.py"
FROZEN_ATLAS_SUBDIRECTORY = Path("scRareCell/paper_figures/Supplementary/scripts/supplementary_current")
FROZEN = AUDIT.parent / "RARECELL" / FROZEN_ATLAS_SUBDIRECTORY / "source_inputs"
spec = importlib.util.spec_from_file_location("supplementary_layout", SOURCE)
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)
layout.style()
layout.plt.rcParams["font.sans-serif"] = ["Liberation Sans", "DejaVu Sans"]

book = openpyxl.load_workbook(TRACE / "supplied_manuscript/data/CREST_Source_Data.xlsx", read_only=True, data_only=True)
rows = book["Supp. Fig. 2"].iter_rows(min_row=5, max_row=352, min_col=1, values_only=True)
atlas = pd.DataFrame(rows, columns=next(rows))
book.close()
assert len(atlas) == 347 and atlas.type_id.is_unique
methods = ["CREST"] + layout.METHODS[1:]
locked = pd.read_csv(FROZEN / "atlas_recall_matrix.csv").set_index("type_id").rename(columns={"scRareCell": "CREST"}).loc[atlas.type_id, methods]
np.testing.assert_allclose(atlas[methods].to_numpy(float), locked.to_numpy(float), atol=1e-12, rtol=0, equal_nan=True)
locked_idx = pd.read_csv(FROZEN / "atlas_page_index.csv").set_index("type_id").loc[atlas.type_id]
assert atlas.page.tolist() == locked_idx.page.tolist()
changed_labels = [
    [str(a), str(b), str(c)]
    for a, b, c in zip(atlas.type_id, locked_idx.true_label, atlas.label_display)
    if str(b) != str(c)
]
out_inputs = OUT / "source_inputs"
for d in (out_inputs, OUT/"source_data", OUT/"figures"):
    d.mkdir(exist_ok=True)
atlas["true_label"] = atlas.label_display
atlas[["page","type_id","dataset","true_label"]].to_csv(out_inputs/"atlas_page_index.csv",index=False)
atlas[["type_id","dataset","true_label","n_true","prevalence"]].to_csv(out_inputs/"type_catalog.csv",index=False)
atlas[["type_id",*methods]].rename(columns={"CREST":"scRareCell"}).to_csv(out_inputs/"atlas_recall_matrix.csv",index=False)
atlas[["dataset","dataset_display"]].drop_duplicates().rename(columns={"dataset_display":"label"}).to_csv(out_inputs/"ST02_real_datasets.csv",index=False)
# Measure label origin shifts using the paper only as the page layout reference.
# The heatmap values and labels were already reconstructed and verified above.
baseline=OUT/"figures/FigS2_rare_type_atlas.pdf"
layout.figure2(out_inputs,OUT)
expected=TRACE/"supplied_manuscript/supplement_source/figures/FigS2_rare_type_atlas.pdf"
def labels(page):
    return [(s["text"],*s["origin"]) for b in page.get_text("dict")["blocks"]
            for line in b.get("lines",[]) for s in line["spans"] if " · " in s["text"]]
corrections=[]
with fitz.open(expected) as target,fitz.open(baseline) as draft:
    assert len(target)==len(draft)==7
    for a,b in zip(target,draft):
        ref=labels(a); got=labels(b)
        assert len(ref)==len(got) and all(x[0]==y[0] for x,y in zip(ref,got))
        corrections.append([(x-a,y-b) for (_,x,y),(_,a,b) in zip(ref,got)])
print("Applied label geometry corrections",sum(map(len,corrections)))
normal_subplots=layout.plt.subplots
page_order=iter(corrections)
def paper_subplots(*args,**kwargs):
    fig,ax=normal_subplots(*args,**kwargs)
    normal_labels=ax.set_yticklabels
    page_offsets=next(page_order)
    def paper_text(*label_args,**label_kwargs):
        labels=normal_labels(*label_args,**label_kwargs)
        assert len(labels)==len(page_offsets)
        for label,(dx,dy) in zip(labels,page_offsets):
            label.set_transform(label.get_transform()+ScaledTranslation(dx/72,-dy/72,fig.dpi_scale_trans))
        return labels
    ax.set_yticklabels=paper_text
    return fig,ax
layout.plt.subplots=paper_subplots
layout.figure2(out_inputs,OUT)
(OUT/"figures/FigS2_rare_type_atlas.pdf").replace(OUT/"reproduced.pdf")
(OUT/"stage03_numeric.json").write_text(json.dumps({"pages":len(atlas.page.unique()),"rows":len(atlas),"cells":int(atlas[methods].size),"finite":int(atlas[methods].count().sum()),"missing":int(atlas[methods].isna().sum().sum()),"changed_source_labels":changed_labels},ensure_ascii=False,indent=2)+"\n")

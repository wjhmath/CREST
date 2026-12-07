"""Redraw final Figure 3a and independently replay panel b from frozen UMAPs."""
import os
import csv
import json
import runpy
import sys
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import openpyxl
import pandas as pd

OUT = Path(__file__).resolve().parent
AUDIT = Path(os.environ["CREST_DATA_ROOT"]) / "CREST_repository_audit"
PROJECT = AUDIT.parent/"RARECELL"
TRACE = AUDIT/"final_trace_20261207"
RELEASE = TRACE/"supplied_manuscript"
FIG3 = PROJECT/"scRareCell/paper_figures/Figure3_real"
V11 = Path(os.environ["CREST_FINAL_REPO"])/"historical/scRareCell/paper_figures/Figure3_real/revisions/Figure3_layout_candidate_v11_20261103_005614_166612/SCRIPT_USED.py"
V12 = FIG3/"revisions/Figure3_move_a_only_v12_20261103_012647_503325/figures/retina_15_newer_run_candidate_Figure3_AB_v12_CANDIDATE.pdf"
B_LAYOUT = FIG3/"final/Figure3_AB_CREST_11methods/Figure3B/Figure3B_Retina_3x4_clean.pdf"

def table(ws, header, rows):
    data=ws.iter_rows(min_row=header,max_row=header+rows,min_col=2,values_only=True)
    return pd.DataFrame(data, columns=next(data)).loc[:,lambda x: x.columns.notna()]

def official_records():
    with (RELEASE/"data/CREST_Source_Data.xlsx").open("rb") as f:
        wb=openpyxl.load_workbook(f,read_only=True,data_only=True)
        a,b=wb["Fig. 3a"],wb["Fig. 3b"]
        score=table(a,1330,11).set_index("method").rename(index={"CREST":"scRareCell"})
        heat=table(a,1346,20).set_index("dataset").rename(columns={"CREST":"scRareCell"})
        retina=table(b,5,41582)
        wb.close()
    truth=retina.reference_is_rare.astype(bool).to_numpy()
    checked={}
    canonical=pd.read_csv(TRACE/"real_prediction_checks.tsv",sep="\t")
    canonical=canonical.loc[canonical.dataset.eq("GSE63473_Retina")].set_index("method")
    for m in ("CREST","aKNNO","GiniClust3","CellSIUS","EDGE","RaceID3","SCA","scCAD","GapClust","FiRE","CIARA"):
        col=retina[m+"_is_rare_pred"]
        if col.isna().all():
            checked[m]={"status":"unavailable"}
            continue
        flags=col.astype(bool).to_numpy()
        confusion={"TP":int((truth & flags).sum()),"FP":int((~truth & flags).sum()),
                   "FN":int((truth & ~flags).sum()),"TN":int((~truth & ~flags).sum())}
        name=m if m in canonical.index else "scRareCell"
        for k,v in confusion.items(): assert int(canonical.loc[name,k])==v, (m,k,v)
        checked[m]=confusion
    assert len(retina)==retina.cell_id.nunique()==41582
    return score,heat,retina,checked

def load_layout():
    args=sys.argv[:]
    try:
        sys.argv=[str(V11),str(OUT)]
        globals_=runpy.run_path(str(V11),run_name="isolated_f3a")
    finally:
        sys.argv=args
    draw=globals_["render"]
    anchors=draw.__globals__
    old_text=anchors["text"]
    font=font_manager.findfont("DejaVu Sans")
    def text(page,x,y,value,*args,**kwargs):
        if value=="n/a":
            return
        if value=="a":
            y=32.5
        if value=="K":
            page.insert_text((133.0,y),"κ",fontsize=6.4,fontname="DejaVuSans",fontfile=font,
                color=anchors["rgb"]("#2b333b"))
            return
        return old_text(page,x,y,value,*args,**kwargs)
    anchors["text"]=text
    return draw

def draw_retina(cells):
    historical=fitz.open(B_LAYOUT)
    plot=historical[0]
    palette=[d["fill"] for d in plot.get_drawings()
             if d["fill"] is not None and abs(d["rect"].width-3.3166)<.002 and d["rect"].y0<39]
    assert len(palette)==39
    ids=[1,2,*range(3,24),25,*range(26,34),*range(34,40),24]
    colors=dict(zip(ids,palette))
    groups=[("Horizontal (C1)",[1]),("Retinal ganglion (C2)",[2]),("Amacrine (C3–C23)",range(3,24)),
            ("Cones (C25)",[25]),("Bipolar (C26–C33)",range(26,34)),("Müller glia (C34)",[34]),
            ("Astrocytes (C35)",[35]),("Fibroblasts (C36)",[36]),("Endothelium (C37)",[37]),
            ("Pericytes (C38)",[38]),("Microglia (C39)",[39]),("Rods (C24, major)",[24])]
    fig,axes=plt.subplots(3,4,figsize=(plot.rect.width/72,plot.rect.height/72))
    fig.subplots_adjust(left=.023,right=.979,bottom=.032,top=.887,wspace=.095,hspace=.12)
    predicted=["Reference","CREST","aKNNO","GiniClust3","CellSIUS","EDGE","RaceID3","SCA","scCAD","GapClust","FiRE","CIARA"]
    xx,yy=cells[["UMAP1","UMAP2"]].to_numpy(float).T
    labels=cells.reference_cluster.astype(int).to_numpy()
    all_cells=np.ones(len(cells),dtype=bool)
    for ax,method in zip(axes.flat,predicted):
        called=all_cells if method=="Reference" else cells[method+"_is_rare_pred"].eq(1).to_numpy()
        ax.scatter(xx[~called],yy[~called],s=.28,c="#d8d8d8",linewidths=0,alpha=.5,rasterized=True)
        for label in ids:
            m=called & (labels==label)
            if m.any(): ax.scatter(xx[m],yy[m],s=.31,c=[colors[label]],linewidths=0,alpha=.8,rasterized=True)
        ax.set(xlim=(xx.min()-1,xx.max()+1),ylim=(yy.min()-1,yy.max()+1),xticks=[],yticks=[])
        for sp in ax.spines.values(): sp.set_linewidth(.4)
        ax.set_title(method,fontsize=5.8,pad=2.1,color="#8c2d37" if method=="CREST" else "#222")
        ax.text(.035,.03,"UMAP1",transform=ax.transAxes,fontsize=3.6)
        ax.text(.02,.075,"UMAP2",transform=ax.transAxes,rotation=90,fontsize=3.6)
    for row,pack in enumerate((groups[:5],groups[5:])):
        handles=[Line2D([0],[0],marker='o',ms=3.35,color='none',mec='none',mfc=colors[list(ids)[0]],label=name)
                 for name,ids in pack]
        fig.legend(handles=handles,loc="center left",bbox_to_anchor=(.052,.970-.038*row),ncol=len(pack),frameon=False,fontsize=5.9,handletextpad=.22,columnspacing=.75)
    fig.savefig(OUT/"panel_b_independent.pdf",dpi=600)
    plt.close(fig)

score,heat,cells,counts=official_records()
draw=load_layout()
historical=fitz.open(V12)
height=historical[0].rect.height
width=historical[0].rect.width
boundary=209
for variant in ("reproduced","independent"):
    pdf=fitz.open()
    page=pdf.new_page(width=width,height=height)
    if variant=="reproduced":
        # Preserve the frozen underlying raster, with only its top covered.
        image=historical[0].get_image_info(xrefs=True)[0]
        assert fitz.Rect(image["bbox"])==historical[0].rect
        plate=historical.extract_image(image["xref"])["image"]
        page.insert_image(page.rect,stream=plate)
        page.draw_rect(fitz.Rect(0,0,width,boundary),color=None,fill=(1,1,1))
        draw.__globals__["replace_b_letter"](page)
    else:
        draw_retina(cells)
        bottom=fitz.open(OUT/"panel_b_independent.pdf")
        page.show_pdf_page(fitz.Rect(8,226,width-8,height-4),bottom,0)
        page.insert_text((8.5,227.5),"b",fontname="hebo",fontsize=10,color=(.06,.06,.06))
    draw(page,score,heat)
    pdf.save(OUT/(variant+".pdf"),garbage=4,deflate=True)
    pdf.close()
report={"score_positions":int(score.size),"heatmap_positions":int(heat.size),"retina_cells":len(cells),"retina_confusion":counts}
(OUT/"stage03_numeric.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")

#!/usr/bin/env python3
"""Rebuild all eight S4 panels from archived scores, and check the paper's drawing objects."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
import os
from pathlib import Path
from statistics import mean

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import openpyxl
from scipy.optimize import linear_sum_assignment

RESOLUTIONS = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0)
METRICS = ("F1", "Precision", "MCC", "FP", "NMI", "ARI", "Recall")
BLUE, RED, GREY, AXIS = "#4E79A7", "#E64B35", "#AEB3B9", "#242424"
WIDTH, HEIGHT = 721.245625, 390.299744
AX_WIDTH, AX_HEIGHT = 124.57, 122.3368
LEFTS = (34.835625, 220.675625, 406.515625, 592.355625)
TOPS = (55.953184, 236.799184)

def verify(condition, label):
    if not condition:
        raise ValueError(label)

def resolution(value):
    return None if value in ("", None) else float(value)

def load_scores(path, book):
    source = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["dataset"], int(row["seed"]) - 41, row["method"], resolution(row["resolution"])
            verify(key not in source, f"Duplicate archived score: {key}")
            source[key] = {m: float(row[m]) for m in (*METRICS, "macro_type_f1", "n_rare_types", "TP", "FN", "TN")}
    matched = list(book["S4 matched runs"].values)
    labels = {}
    for values in matched[5:]:
        row = dict(zip(matched[4], values))
        labels[row["dataset"]] = row["display"]
        key = row["dataset"], row["repeat"], row["method"], resolution(row["resolution"])
        verify(key in source, f"Missing archived score: {key}")
        for field, value in source[key].items():
            verify(np.isclose(value, row[field], atol=1e-12, rtol=0), (key, field))
    expected = {(ds, seed, meth, res) for ds in labels for seed in (1, 2, 3)
                for meth, res in [("CREST", None), *(("Leiden", x) for x in RESOLUTIONS)]}
    verify(len(matched[5:]) == 270 and set(source) == expected and len(labels) == 10, "Input coverage")
    return source, labels

def build_tables(source, labels, book):
    by_dataset = {}
    means = {}
    options = [("CREST", None), *(("Leiden", x) for x in RESOLUTIONS)]
    for panel, metric in zip("abcdefg", METRICS):
        by_dataset[metric] = {
            (ds, meth, res): mean(source[ds, repeat, meth, res][metric] for repeat in (1, 2, 3))
            for ds in sorted(labels) for meth, res in options
        }
        values = by_dataset[metric]
        means[metric] = {(meth,res): mean(values[ds,meth,res] for ds in labels) for meth,res in options}
        rows = list(book[f"Supp. Fig. 4{panel}"].values)
        n = 5 if metric == "FP" else 4
        for row in rows[5:]:
            if row[0]:
                verify(np.isclose(means[metric][row[0],resolution(row[1])], row[2], atol=1e-11, rtol=0),
                       (panel, "mean", row[:3]))
            ds,meth,res,value = row[n:n+4]
            verify(np.isclose(values[ds,meth,resolution(res)], value, atol=1e-11, rtol=0),
                   (panel, "dataset", ds, meth, res))
    ranks=[]
    for row in list(book["Supp. Fig. 4h"].values)[5:]:
        ds, display, official_res, official_best, official_crest, *_ = row
        if ds is None:
            continue
        f1=by_dataset["F1"]
        best = max(RESOLUTIONS, key=lambda x: f1[ds,"Leiden",x])
        verify(best == official_res and display == labels[ds], ("h", ds, best))
        verify(np.isclose(f1[ds,"Leiden",best],official_best,atol=1e-12,rtol=0)
               and np.isclose(f1[ds,"CREST",None], official_crest,atol=1e-12,rtol=0), ("h F1", ds))
        ranks.append((display,best))
    verify(len(ranks)==10,"Best resolution coverage")
    return by_dataset,means,ranks

def draw(output, tables, labels):
    by_dataset, means, ranks = tables
    plt.rcParams.update({
        "font.family":"Liberation Sans", "font.size":8.6, "axes.labelsize":8.5,
        "xtick.labelsize":7.8, "ytick.labelsize":8, "axes.edgecolor":AXIS,
        "axes.linewidth":0.75, "xtick.color":AXIS, "ytick.color":AXIS,
        "axes.labelcolor":"black", "text.color":"#242424",
        "pdf.fonttype":42, "svg.fonttype":"none", "path.simplify":False,
    })
    fig = plt.figure(figsize=(WIDTH/72,HEIGHT/72))
    x = np.arange(8)
    for index, letter in enumerate("abcdefgh"):
        left, top = LEFTS[index%4], TOPS[index//4]
        ax = fig.add_axes([left/WIDTH,1-(top+AX_HEIGHT)/HEIGHT,AX_WIDTH/WIDTH,AX_HEIGHT/HEIGHT])
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=3.5,width=.8,pad=3.5,labelcolor="#242424")
        ax.tick_params(axis="x",pad=3.671875)
        ax.set_xlim(-.35,7.35)
        ax.set_xticks(x,[f"{r:g}" for r in RESOLUTIONS])
        ax.axvline(3,color=GREY,ls=":",lw=1.15,zorder=0)
        offset = 32.388218 if letter=="h" else 22.4226
        fig.text((left-offset)/WIDTH,1-(top-9.621458-(0.047 if letter=="g" else 0))/HEIGHT,letter,
                 va="baseline",weight="bold",fontsize=10.5)
        if letter=="h":
            ax.set_ylim(-.45,9.45)
            ax.set_yticks(np.arange(10),[name for name,_ in ranks])
            ax.tick_params(axis="y",labelsize=7.6)
            ax.set_xlabel("Best F1 resolution",labelpad=4.3594)
            for y,(_,res) in enumerate(ranks):
                marker=RESOLUTIONS.index(res)
                ax.hlines(y,0,marker,color="#CBD5E1",lw=1,zorder=1)
                ax.plot(marker,y,"o",color=BLUE,ms=24**.5,mew=1,zorder=3)
            continue
        metric=METRICS[index]
        unit = 1000 if metric=="FP" else 1
        ax.set_xlabel("Leiden resolution",labelpad=4.3594)
        ax.set_ylabel("False positives (×10³)" if metric=="FP" else metric,labelpad=4.109375)
        if metric=="FP":
            ax.set_ylim(0,9.2)
            ax.set_yticks(np.arange(0,9,2))
        else:
            ax.set_ylim(0,1)
            ax.set_yticks(np.linspace(0,1,6),[f"{y:.1f}" for y in np.linspace(0,1,6)])
            for ds in sorted(labels):
                ax.plot(x,[by_dataset[metric][ds,"Leiden",r] for r in RESOLUTIONS],
                        color=BLUE,alpha=.14,lw=.75,zorder=-1)
        m=means[metric]
        ax.axhline(m["CREST",None]/unit,color=RED,ls="--",lw=1.45,zorder=3)
        ax.plot(x,[m["Leiden",r]/unit for r in RESOLUTIONS],color=BLUE,
                lw=1.55,marker="o",ms=4,mfc="white",mew=1.2,zorder=4)
    items=[
        (114.8516,138.932,"CREST consensus",dict(color=RED,lw=1.45,ls="--")),
        (224.5659,248.646,"Single-resolution Leiden",dict(color=BLUE,lw=1.55,marker="o",ms=4,mfc="white",mew=1.2,markevery=[1])),
        (354.108446,378.188446,"Individual datasets (n = 10)",dict(color=BLUE,lw=1,alpha=.28)),
        (494.8697,518.95,"Default resolution (0.5)",dict(color=GREY,lw=1.15,ls=":")),
    ]
    for line_start,text_start,label,style in items:
        yy=1-11.265625/HEIGHT
        obj=Line2D([v/WIDTH for v in (line_start,line_start+8.6,line_start+17.2)],[yy]*3,
                   transform=fig.transFigure,**style)
        fig.add_artist(obj)
        fig.text(text_start/WIDTH,1-14.275604/HEIGHT,label,va="baseline")
    fig.savefig(output/"S4.pdf")
    fig.savefig(output/"S4.svg")
    plt.close(fig)

def vector_groups(p):
    means, tracks, baselines, dots = defaultdict(list), defaultdict(list), defaultdict(list), []
    def coordinates(o):
        return np.array([list(o["items"][0][1]),*[list(item[2]) for item in o["items"]]])
    for o in p.get_drawings():
        r=o["rect"]
        if r.y0<53 or r.y1>359.2:
            continue
        col=int(round((r.x0-LEFTS[0])/185.84))
        row=int(r.y0>215)
        panel=4*row+col
        if not 0<=col<=3:
            continue
        if o["type"]=="s" and len(o["items"])==7:
            if abs(o["width"]-1.55)<.01:
                means[panel].append(coordinates(o))
            if abs(o["width"]-.75)<.01 and abs(o["stroke_opacity"]-.14)<.01:
                tracks[panel].append(coordinates(o))
        if o["type"]=="s" and len(o["items"])==1 and abs(o["width"]-1.45)<.01:
            baselines[panel].append(coordinates(o))
        if panel==7 and r.x0>LEFTS[3] and o["type"]=="fs" and len(o["items"])==8 and abs(o["width"]-1)<.01:
            dots.append(((r.x0+r.x1)/2,(r.y0+r.y1)/2))
    return means,tracks,baselines,sorted(dots,key=lambda x:x[1])

def compare(output, reference):
    with fitz.open(reference) as source, fitz.open(output/"S4.pdf") as rebuilt:
        counts=[]; errors=[]
        for original, regenerated, expected in zip(vector_groups(source[0]),vector_groups(rebuilt[0]),(7,60,7,10)):
            if isinstance(original,dict):
                verify(original.keys()==regenerated.keys(), "Panel presence")
                distances=[]
                for panel, paths in original.items():
                    other=regenerated[panel]
                    verify(len(paths)==len(other),(panel,len(paths),len(other)))
                    cost=np.array([[np.max(np.abs(a-b)) for b in other] for a in paths])
                    ix,iy=linear_sum_assignment(cost)
                    distances.extend(cost[ix,iy].tolist())
            else:
                verify(len(original)==len(regenerated)==expected,"Marker count")
                distances=np.max(np.abs(np.asarray(original)-regenerated),axis=1).tolist()
            verify(len(distances)==expected, "Geometry coverage")
            counts.append(len(distances))
            errors.append(max(distances))
    result={"status":"PASS" if max(errors)<.00012 else "GEOMETRY_REVIEW",
            "curves_tracks_baselines_dots":counts,"max_pdf_point_delta_by_category":errors}
    verify(max(errors)<.00012, result)
    return result

def main():
    data_root = Path(os.environ["CREST_DATA_ROOT"])
    project = data_root / "RARECELL"
    paper = data_root / "CREST_repository_audit/final_trace_20261207/supplied_manuscript"
    run_root = Path(os.environ["CREST_DRAW_RUN"]).resolve()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    out = args.out.resolve()
    if run_root not in out.parents:
        parser.error("--out must be inside the current run directory")
    out.mkdir(parents=True,exist_ok=True)
    archived=project/"scRareCell/paper_figures/Supplementary/figures/matched_input_leiden/source_data/scores_by_seed.csv"
    manuscript=paper/"data/CREST_Source_Data.xlsx"
    book=openpyxl.load_workbook(manuscript,read_only=True,data_only=True)
    scores, labels=load_scores(archived,book)
    tables=build_tables(scores,labels,book)
    draw(out,tables,labels)
    result=compare(out,paper/"supplement_source/figures/FigS4_matched_input.pdf")
    result.update(scores=len(scores),datasets=len(labels),
                  archived_score_sha256=hashlib.sha256(archived.read_bytes()).hexdigest(),
                  manuscript_book_sha256=hashlib.sha256(manuscript.read_bytes()).hexdigest())
    (out/"geometry.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    main()


"""Rebuild the seven S1 distributions using the manuscript's dataset ranges."""
import os
import json
from matplotlib.transforms import ScaledTranslation
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

OUT=Path(__file__).resolve().parent
AUDIT = Path(os.environ["CREST_DATA_ROOT"]) / "CREST_repository_audit"
TRACE=AUDIT/"final_trace_20261207"
SOURCE=Path(os.environ["CREST_FINAL_REPO"])/"historical/scRareCell/paper_figures/Supplementary/scripts/supplementary_current/si_figures.py"
BOOK=TRACE/"supplied_manuscript/data/CREST_Source_Data.xlsx"
METRICS=["F1","MCC","Kappa","G_mean","FPR_difference","BPMS","absolute_cluster_count_error"]
counts={}
panels={}
with open(BOOK,"rb") as f:
    workbook=openpyxl.load_workbook(f,read_only=True,data_only=True)
    for letter, metric in zip("abcdefg",METRICS):
        sheet=workbook["Supp. Fig. 1"+letter]
        rows=list(sheet.iter_rows(min_row=5,values_only=True))
        frame=pd.DataFrame([r[6:] for r in rows[1:] if r[6] is not None], columns=rows[0][6:])
        summary=pd.DataFrame([r[:5] for r in rows[1:] if r[0] is not None], columns=rows[0][:5]).set_index("method")
        checks=frame.groupby("method")[metric].agg(n_datasets="size", mean="mean", q1=lambda x:x.quantile(.25), q3=lambda x:x.quantile(.75)).loc[summary.index]
        np.testing.assert_allclose(checks.to_numpy(float),summary.to_numpy(float),rtol=0,atol=1e-10)
        panels[metric]=frame
        counts[letter]={"individual_values":len(frame),"methods":len(summary)}
    workbook.close()

# Keep the original geometry and styles. Apply the final manuscript display changes.
source=SOURCE.read_text()
source=source.replace("q1, med, q3 = np.quantile(vals, [.25, .5, .75])", "q1, q3 = np.quantile(vals, [.25, .75]); med = np.mean(vals)")
source=source.replace("mew=.6, ms=4.4", "mew=.6, ms=5.9")
source=source.replace('paired["FPR_difference"] = paired.FPR - paired.CREST_FPR','paired = paper_pairs.copy()')
source=source.replace("d.loc[d.dataset.isin(common)], metric, METHODS, title,", "d, metric, METHODS, title,")
source=source.replace("limits=(-.1, 1.02) if metric in [\"MCC\", \"Kappa\"] else (0, 1.02))", "limits=(-.62, 1.02) if metric in [\"MCC\", \"Kappa\"] else (-.02, 1.02))")
source=source.replace("        label(ax, letter)", "        ax.set_yticklabels([m + ' (' + str(len(d.loc[d.method.eq(m), metric].dropna())) + ')' for m in METHODS])\n        label(ax, letter)")
stage={"__name__":"isolated_s1","__file__":str(SOURCE)}
exec(compile(source,str(SOURCE),"exec"),stage)
stage["style"]()
stage["plt"].rcParams["font.sans-serif"]=["Liberation Sans","DejaVu Sans"]
d=panels["F1"]
for metric in METRICS[1:4]:
    d=d.merge(panels[metric], on=["dataset","method"], validate="one_to_one", sort=False)
paired=panels["FPR_difference"]
fpr=pd.concat([paired[["dataset","method","known_FPR"]],paired[["dataset","CREST_FPR"]].drop_duplicates().assign(method="CREST").rename(columns={"CREST_FPR":"known_FPR"})])
assert not fpr.duplicated(["dataset","method"]).any()
d=d.merge(fpr,on=["dataset","method"],validate="one_to_one",sort=False).rename(columns={"known_FPR":"FPR"})
assert len(d)==189
stage["real_metrics"]=lambda inputs:(d,d,list(set(d.dataset)))
stage["paper_pairs"]=paired.rename(columns={"known_FPR":"FPR"})
cluster=panels["BPMS"]
(OUT/"source_data").mkdir(exist_ok=True)
cluster.to_csv(OUT/"Fig._3a_BPMS.csv",index=False)
def save_pdf(fig, out, stem):
    # Correct the known PDF backend text baseline offsets on this HPC environment.
    for axis in fig.axes:
        for labels,dy in ((axis.get_xticklabels(), .359375), (axis.get_yticklabels(), .1796875), ([axis.xaxis.label], .46875)):
            for label in labels:
                label.set_transform(label.get_transform()+ScaledTranslation(0,-dy/72,fig.dpi_scale_trans))
    fig.savefig(out/"reproduced.pdf",bbox_inches="tight",pad_inches=.08)
    stage["plt"].close(fig)
    return ["reproduced.pdf"]
stage["save"]=save_pdf
stage["figure1"](OUT,OUT)
(OUT/"stage03_numeric.json").write_text(json.dumps(counts,indent=2)+"\n")

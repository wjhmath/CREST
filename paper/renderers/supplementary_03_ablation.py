"""Rebuild Fig. S3 using the archived paired measurements and terminal chart geometry."""
import argparse
import hashlib
import tempfile
import importlib.util
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import ScaledTranslation

run_root = Path(os.environ["CREST_DRAW_RUN"]).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, help='an uncreated output directory under the current run directory')
args = parser.parse_args()
if args.out is None:
    out = Path(tempfile.mkdtemp(prefix='S3_redraw_', dir=run_root))
else:
    out = args.out.resolve()
    if run_root not in out.parents:
        parser.error('--out must be under the current run directory')
    out.mkdir()

project = historical_data_root / "RARECELL"
supp = project/'scRareCell/paper_figures/Supplementary'
style = supp/'scripts/plot_SF05_ablation.py'
expected = '6cc6e6bbfadd332ae82afab395efdc40d2724b61d1cd70448d01c11be59a709d'
assert hashlib.sha256(style.read_bytes()).hexdigest() == expected
spec = importlib.util.spec_from_file_location('sf05_read_only',style)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
run = supp/'runs/SF05E_NATIVE_CONFIRM5/20261112_212013_204559_''SF05E_NATIVE_CONFIRM5_v1'
table, inputs = mod.get_data(run)
assert inputs[-1].parent.name == '20261113_010423_651869'
assert mod.sha(inputs[-1]) == '4490be9252a16b1bf64eb60e62d2c299d14f0db2f6e7dd87e52b6ffd729df8ff'
stats = mod.score_decreases(mod.arm_means(table))*100
metrics = list(mod.SHOWN)
assert stats.shape[0] == 2
stats[metrics].to_csv(out/'bar_values.tsv',sep='\t')
width,height = 460.409,207.7234
left,right,top,bottom = 29.885,454.649,29.90077,186.57278
centre_x,group_spacing = 77.246017,82.51049
points_per_value=29.888162
fg='#242424'
plt.rcParams.update({
    'font.family':'Liberation Sans','font.size':8.5,
    'xtick.labelsize':8.5,'ytick.labelsize':8.5,
    'text.color':fg,'axes.labelcolor':fg,'axes.edgecolor':fg,
    'xtick.color':fg,'ytick.color':fg,
    'axes.linewidth':.7,'pdf.fonttype':42,'axes.unicode_minus':True,
})
fig=plt.figure(figsize=(width/72,height/72),facecolor='white')
ax=fig.add_axes([left/width,(height-bottom)/height,(right-left)/width,(bottom-top)/height])
colours={'NO_PRUNING':'#4e79a7','NO_MIX':'#76b7b2'}
names={'NO_PRUNING':'w/o weight pruning','NO_MIX':'w/o random-group mixing'}
for arm,shift in zip(mod.ABLATIONS,(-.18,.18)):
    ax.bar([x+shift for x in range(5)],stats.loc[arm,metrics],width=.32,color=colours[arm],linewidth=0)
ax.set_xlim((left-centre_x)/group_spacing,(right-centre_x)/group_spacing)
ax.set_ylim(0,(bottom-top)/points_per_value)
ax.set_xticks(range(5),metrics)
ax.yaxis.set_major_locator(MultipleLocator(1))
ax.set_ylabel('Full − ablated (×100)',fontsize=9)
ax.tick_params(length=3.5,width=.7,pad=3.5)
for ticks,offset in [(ax.get_xticklabels(),.359375),(ax.get_yticklabels(),.1796875)]:
    for tick in ticks:
        tick.set_transform(tick.get_transform()+ScaledTranslation(0,-offset/72,fig.dpi_scale_trans))
for name in ('right','top'):
    ax.spines[name].set_visible(False)
ax.axhline(0,color=fg,lw=.7)
handles=[Patch(facecolor=colours[t],label=names[t]) for t in mod.ABLATIONS]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5261995,1-1.869354/height),
           ncol=2,frameon=False,fontsize=8.5,handlelength=2,
           handletextpad=.8,columnspacing=2)
fig.savefig(out/'S3.pdf')
plt.close(fig)

print(out/'S3.pdf')

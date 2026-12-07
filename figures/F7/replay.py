"""Rebuild all Figure 7 panels from pinned v13/v15 saved data."""
import argparse
import hashlib
import json
import tempfile
import os
from pathlib import Path
import numpy as np
import pandas as pd

run_root = Path(os.environ["CREST_DRAW_RUN"]).resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, help='an uncreated output directory under the current run directory')
args = parser.parse_args()
if args.out is None:
    output = Path(tempfile.mkdtemp(prefix='F7_redraw_', dir=run_root))
else:
    output = args.out.resolve()
    if run_root not in output.parents:
        parser.error('--out must be under the current run directory')
    output.mkdir()

project = historical_data_root / "RARECELL"
root = project / 'scRareCell/paper_figures/Figure7_spatial'
archive = root / 'figures/XeniumPrime5K_MouseBrain_XOA300/paper_v17_reference_contrast/run_3fb515934a25'
source = archive / 'render_source.py'
expected = '4f62296e082a33242c02c4b6e89d6192e9804aff249f0dd8efaa6133c8dffc50'
original = source.read_bytes()
assert hashlib.sha256(original).hexdigest() == expected
scope = {'__file__':str(source), '__name__':'figure7_read_only_replay'}
old_label = b"'External neighbours'"
assert original.count(old_label) == 1
updated = original.replace(old_label, b"'External neighbors'")
exec(compile(updated, str(source), 'exec'), scope)
settings = json.loads((archive/'MANIFEST.json').read_text())['settings']
assert settings['script'] == expected and settings['dpi'] == 450
plt = scope['plt']
assert settings['font'] in {f.name for f in scope['font_manager'].fontManager.ttflist}
plt.rcParams.update({
    'font.family':settings['font'], 'font.size':5.7,
    'pdf.fonttype':42, 'ps.fonttype':42,
    'svg.fonttype':'none', 'axes.unicode_minus':False,
    'hatch.linewidth':.25,
})
out = Path(tempfile.mkdtemp(prefix='render_', dir=output))
# Final typesetting changed the gene headings and added two white scale-bar backings.
# Express these presentation-only edits in the normal renderer before exporting.
headings = {
    'Nr4a2 RNA': [('Nr4a2',56.178,159.23138,'italic'),(' RNA',73.3371,159.23138,'normal')],
    'Folr1 RNA': [('Folr1',173.801,159.23138,'italic'),(' RNA',188.15492,159.23138,'normal')],
    'Nr4a2': [('Nr4a2',295.437,159.23138,'italic')],
    'Ntng2': [('Ntng2',369.311,159.23138,'italic')],
    'Cadps2': [('Cadps2',440.560,159.23138,'italic')],
    'Folr1': [('Folr1',296.839,247.10538,'italic')],
    'Clic6': [('Clic6',370.716,247.10538,'italic')],
    'Kl': [('Kl',448.616,247.10538,'italic')],
    'External neighbors': [('External neighbors',353.252,496.55398,'normal')],
}
page = scope['Page']
base_head = page.head
def head(fig, x, y, width, text):
    if text not in headings:
        return base_head(fig,x,y,width,text)
    base_head(fig,x,y,width,'')
    for val,x_pt,y_pt,style in headings[text]:
        colour = '#23343d' if y<100 else '#24343e'
        fig.fig.text(x_pt/(180*72/25.4),1-y_pt/(220*72/25.4),val,
                     ha='left',va='baseline',fontsize=6.3,fontstyle=style,color=colour)
page.head = head
base_frame = scope['frame']
def frame(ax,lo,hi,scale):
    if scale == 100:
        page_width,page_height = 180*72/25.4,220*72/25.4
        x_pt = 271.1 if ax.get_position().x0<.7 else 390.15
        patch = scope['Rectangle'](
            (x_pt/page_width,1-125.922058/page_height),21.6/page_width,10.4/page_height,
            transform=ax.figure.transFigure,facecolor='white',edgecolor='none',
            linewidth=0,zorder=1.9,clip_on=False,
        )
        ax.add_patch(patch)
    base_frame(ax,lo,hi,scale)
scope['frame'] = frame
old, mf, pinned_source, v15, v13, d, groups, regions, pol, polygon_audit = scope['open_sources'](root)
program, corr, link, order = v15.matrices(d, v13, out)
for cluster in (25,27):
    recorded = pd.read_csv(old/f'C{cluster}_RNA_ROW_Z.csv', index_col=0)
    assert list(recorded.index) == list(program[cluster]['genes'])
    assert list(map(int, recorded.columns)) == list(order)
    assert np.allclose(recorded.to_numpy(), program[cluster]['values'], rtol=1e-10, atol=1e-10)
original_corr = pd.read_csv(old/'ALL5006_CLUSTER_CORRELATION.csv', index_col=0)
original_corr.columns = original_corr.columns.astype(int)
assert np.allclose(original_corr.loc[order,order], corr, rtol=0, atol=1e-10)
flows = v15.neighbour_flows(pinned_source, v13, out)
recorded_flows = pd.read_csv(old/'EXTERNAL_50UM_FRACTIONS.csv', index_col=0)
assert np.allclose(recorded_flows.loc[[25,27],list(v13.DISPLAY)], flows, rtol=0, atol=1e-9)
raw = pd.read_csv(pinned_source/'ALL_CENTRE_ANNULUS_COUNTS.csv.gz',dtype={'model_id':str})
ef,pairs,cov = scope['paired_neighbour_analysis'](raw,v13.CAT,v13.DISPLAY,{25:468,27:153})
ef.to_csv(out/'PAIRED_NEAR_FAR_EFFECTS.csv',index=False)
pairs.to_csv(out/'PAIRED_NEAR_FAR_PER_CENTRE.csv.gz',index=False)
cov.to_csv(out/'PAIRED_CENTRE_COVERAGE.csv',index=False)
polygon_audit.to_csv(out/'POLYGON_AUDIT.csv',index=False)
scope['render'](old,v15,v13,d,groups,regions,pol,program,corr,link,order,flows,ef,cov,out,450)
pdf = out/'Figure7_paper_v17_reference_contrast.pdf'
pdf.rename(output/'F7.pdf')
print(output/'F7.pdf')

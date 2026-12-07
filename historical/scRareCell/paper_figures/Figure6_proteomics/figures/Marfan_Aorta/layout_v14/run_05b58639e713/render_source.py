#!/usr/bin/env python3
"""Figure-4/5-style Marfan redraw, from verified v13 source tables only."""
import argparse, hashlib, json, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

DEFAULT = '/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure6_proteomics'

# Figure5 SINGLE_v7 / successful BIOLOGY_FIXED_v8 style lineage.
BLUE, TEAL, CORAL, INK = '#176B8E', '#58A6AC', '#D78068', '#283337'

ZMAP = colors.LinearSegmentedColormap.from_list(
    'fig45_z',
    ['#155D82', '#398FA7', '#ABD4D6', '#FFF2AE']
)

MAP = colors.LinearSegmentedColormap.from_list(
    'fig5_abundance',
    ['#F7FAFB', '#D6EAF0', '#98CBD7', '#4C9EB7', BLUE, '#11455F']
)

NA = '#ECEEEF'

SMCC = [
    '#98C0CA', '#58A6AC', '#398FA7',
    '#8E80A6', '#C8A246', '#B29BBD', BLUE
]

GENES = [
    'Ucp1','Fabp4','Cox5b','Etfa','Sdha','Aco2','Mtco2','Hadha',
    'Myh11','Tagln','Smtn','Vcl','Flna','Actn1','Lrp1','Prss2',
    'Lig3','Cse1l','H4f16','H2ac6'
]

FEATURES = ['Ucp1','Fabp4','Myh11','Tagln']
VG = ['Myh11','Tagln','Smtn','Vcl','Flna','Lrp1','Prss2','Lig3']
FG = ['Myh11','Tagln','Vcl','Flna','Cse1l','H4f16','H2ac6','Trub2']
REFS = [1,2,3,4,5,9]


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def readj(p):
    return json.loads(Path(p).read_text())


def ints(s):
    a = pd.to_numeric(s, errors='raise').to_numpy(float)
    need(
        np.isfinite(a).all() and np.equal(a, np.floor(a)).all(),
        'Noninteger IDs'
    )
    return a.astype(int)


def inputs(root):
    parent = root / 'figures/Marfan_Aorta/layout_v13'
    latest = parent / 'LATEST.txt'

    need(
        latest.is_file(),
        'Missing successful v13 LATEST.txt: ' + str(latest)
    )

    source = Path(latest.read_text().strip()).resolve()

    need(
        source.parent == parent.resolve(),
        'v13 source is outside expected directory'
    )

    mf = source / 'MANIFEST.json'
    m = readj(mf)

    need(
        m['protocol']['version'] == 'dense_v13',
        'Unexpected v13 manifest'
    )
    need(
        m['protocol']['refit'] is False
        and m['protocol']['unmeasured_values_filled'] is False,
        'Expected frozen observed-only v13'
    )

    for name, h in m['outputs'].items():
        p = (source / name).resolve()
        need(
            source in p.parents and p.is_file() and sha(p) == h,
            'v13 output changed: ' + name
        )

    s = source / 'source_data'

    names = [
        'ALL_CELL_DISPLAY.csv',
        'B_ALL_CLUSTER_DOTS.csv',
        'C_FEATURE_SCALES.csv',
        'D_COLUMN_ORDER.csv',
        'D_OBSERVED_HEATMAP.npy',
        'E_DISTRIBUTION_INFO.csv',
        'F_ALL_MATCHED_EFFECTS.csv',
        'OBSERVED_CELL_MAD_VALUES.csv.gz'
    ]

    for name in names:
        need(
            'source_data/' + name in m['outputs'],
            'Unmanifested v13 source: ' + name
        )

    cells = pd.read_csv(
        s / names[0],
        dtype={'model_id': str},
        keep_default_na=False
    )

    need(
        len(cells) == 3475 and cells.model_id.is_unique,
        'Invalid cell IDs'
    )

    cells['predicted_cluster'] = ints(cells.predicted_cluster)
    cells['author_reference'] = ints(cells.author_reference)

    need(
        (cells.predicted_cluster == 20).sum() == 59
        and (cells.predicted_cluster == 15).sum() == 94,
        'Frozen C20/C15 memberships changed'
    )

    obs = pd.read_csv(s / names[-1], index_col=0)
    obs.index = obs.index.astype(str)

    need(
        obs.index.is_unique
        and set(obs.index) == set(cells.model_id),
        'Observed values not aligned'
    )

    obs = obs.loc[cells.model_id]

    need(
        set(GENES + FG).issubset(obs.columns),
        'Missing fixed protein columns'
    )

    b = pd.read_csv(s / names[1])
    b['cluster'] = ints(b.cluster)

    need(
        not b.duplicated(['cluster', 'protein']).any(),
        'Duplicate dot-matrix cells'
    )
    need(
        set(b.cluster) == set(cells.predicted_cluster)
        and set(b.protein) == set(GENES),
        'v13 all-cluster/marker scope changed'
    )
    need(
        len(b) == cells.predicted_cluster.nunique() * len(GENES),
        'Incomplete dot matrix'
    )

    matrix = np.load(s / names[4], allow_pickle=False)
    order = pd.read_csv(
        s / names[3],
        dtype={'model_id': str}
    )

    need(
        matrix.shape == (20, len(order)),
        'Heatmap columns differ'
    )

    valid = order.model_id.ne('SEPARATOR').to_numpy()
    edges = np.diff(np.r_[False, valid, False].astype(int))

    blocks = list(zip(
        np.flatnonzero(edges == 1),
        np.flatnonzero(edges == -1)
    ))

    need(
        [j - i for i, j in blocks] == [59, 59, 57, 57],
        'Expected 4 frozen heatmap blocks'
    )
    need(
        set(order.loc[valid, 'model_id']).issubset(set(cells.model_id)),
        'Unknown heatmap IDs'
    )

    return dict(
        source=source,
        mf=mf,
        hashes=m['outputs'],
        protocol=m['protocol'],
        cells=cells,
        obs=obs,
        dots=b,
        scales=pd.read_csv(s / names[2]),
        matrix=matrix,
        blocks=blocks,
        order=order,
        violins=pd.read_csv(s / names[5]),
        effects=pd.read_csv(s / names[6])
    )


class Board:
    def __init__(self):
        self.w, self.h = 180., 170.
        self.fig = plt.figure(
            figsize=(self.w / 25.4, self.h / 25.4),
            facecolor='white'
        )

    def ax(self, x, y, w, h):
        return self.fig.add_axes([
            x / self.w,
            1 - (y + h) / self.h,
            w / self.w,
            h / self.h
        ])

    def txt(self, x, y, s, **kw):
        d = dict(
            ha='left', va='top',
            fontsize=6, color=INK
        )
        d.update(kw)

        return self.fig.text(
            x / self.w,
            1 - y / self.h,
            s, **d
        )

    def label(self, x, y, s):
        self.txt(x, y, s, fontsize=8, weight='bold')


def cb(B, x, y, w, h, cmap, lim,
       orientation='vertical', ticks=None):

    a = B.ax(x, y, w, h)

    c = B.fig.colorbar(
        plt.cm.ScalarMappable(
            norm=colors.Normalize(*lim),
            cmap=cmap
        ),
        cax=a,
        orientation=orientation,
        ticks=ticks
    )

    c.outline.set_visible(False)

    a.tick_params(
        labelsize=5.2,
        length=1.2,
        width=.4,
        pad=1.1
    )

    return a


def map_limits(a, xy):
    lo, hi = xy.min(0), xy.max(0)
    pad = np.maximum((hi - lo) * .04, .01)

    a.set(
        xlim=(lo[0] - pad[0], hi[0] + pad[0]),
        ylim=(lo[1] - pad[1], hi[1] + pad[1])
    )

    a.set_aspect('equal', adjustable='box')
    a.axis('off')


def density(v, grid, bw):
    if len(v) < 8 or np.ptp(v) < 1e-7:
        return None

    try:
        q = gaussian_kde(
            v,
            bw_method=bw / max(v.std(ddof=1), 1e-8)
        )(grid)

        return q / max(q.max(), 1e-12)

    except np.linalg.LinAlgError:
        return None


def redraw(d, folder, dpi):
    B = Board()
    cells = d['cells']
    xy = cells[['axis1', 'axis2']].to_numpy(float)
    pred = cells.predicted_cluster.to_numpy()
    ref = cells.author_reference.to_numpy()

    need(np.isfinite(xy).all(), 'Invalid coordinates')

    value = lambda g: d['obs'][g].to_numpy(float)

    for x, y, letter in [
        (3, 2, 'a'), (66, 2, 'b'),
        (3, 66, 'c'), (66, 66, 'd'),
        (3, 128, 'e'), (112, 128, 'f')
    ]:
        B.label(x, y, letter)

    # a. Same atlas; no large title.
    a = B.ax(6, 7, 55, 43)
    q = ~np.isin(pred, [15, 20])

    a.scatter(
        xy[q, 0], xy[q, 1],
        s=1.3, color='#B6C4CA',
        alpha=.9, lw=0, rasterized=True
    )

    for c, col in [(15, BLUE), (20, CORAL)]:
        q = pred == c
        a.scatter(
            xy[q, 0], xy[q, 1],
            s=5, color=col,
            lw=0, rasterized=True
        )

    map_limits(a, xy)

    # Coordinate-axis arrows only, not biological trajectories.
    for end in [(.23, .02), (.02, .23)]:
        a.annotate(
            '',
            xy=end,
            xytext=(.02, .02),
            xycoords='axes fraction',
            arrowprops=dict(
                arrowstyle='->', lw=.6, color=INK
            )
        )

    pre = (
        'UMAP'
        if 'UMAP' in d['protocol']['coordinates']
        else 'PC'
    )

    a.text(
        .1, -.02, pre + ' 1',
        transform=a.transAxes,
        fontsize=5.5, va='top'
    )
    a.text(
        -.02, .11, pre + ' 2',
        transform=a.transAxes,
        fontsize=5.5, rotation=90, ha='right'
    )

    B.fig.legend(
        handles=[
            Line2D(
                [], [], ls='', marker='o',
                color=col, markersize=3.5,
                label=label
            )
            for col, label in [
                (CORAL, 'C20 (59)'),
                (BLUE, 'C15 (94)')
            ]
        ],
        loc='upper left',
        bbox_to_anchor=(8 / 180, 1 - 54 / 170),
        frameon=False,
        ncol=2,
        fontsize=6,
        handletextpad=.3,
        columnspacing=1.1,
        borderaxespad=0
    )

    # b. Frozen all-cluster dot means and detection rates.
    b = d['dots']
    cl = sorted(b.cluster.unique())
    a = B.ax(74, 7, 89, 42)
    mat = b.set_index(['cluster', 'protein'])

    for i, c in enumerate(cl):
        if c in [15, 20]:
            a.axhspan(
                i - .47, i + .47,
                color=BLUE if c == 15 else CORAL,
                alpha=.08, lw=0
            )

        for j, g in enumerate(GENES):
            r = mat.loc[(c, g)]

            if np.isfinite(r.mean_observed_protein_z):
                a.scatter(
                    j, i,
                    s=24 * float(r.detection_fraction),
                    c=[r.mean_observed_protein_z],
                    cmap=ZMAP,
                    vmin=-1, vmax=2,
                    lw=.12,
                    edgecolors='#728D98'
                )

    a.set(
        xlim=(-.6, 19.6),
        ylim=(len(cl) - .5, -.5)
    )

    a.set_xticks(range(20))
    a.set_xticklabels(
        GENES,
        rotation=58,
        ha='right',
        fontstyle='normal',
        fontsize=5.6
    )

    a.set_yticks(range(len(cl)))
    a.set_yticklabels(
        ['C' + str(c) for c in cl],
        fontsize=5.5
    )
    a.tick_params(length=0, pad=1.2)

    for t, c in zip(a.get_yticklabels(), cl):
        if c in [15, 20]:
            t.set_weight('bold')

    for s in a.spines.values():
        s.set_linewidth(.4)
        s.set_color('#7B8F95')

    for j in [7.5, 13.5]:
        a.axvline(j, color='#B5C8CD', lw=.45)

    na = B.ax(165, 7, 5, 42)
    ns = [int((pred == c).sum()) for c in cl]

    na.barh(
        range(len(cl)),
        ns,
        height=.7,
        color=[
            BLUE if c == 15
            else CORAL if c == 20
            else '#99B7C2'
            for c in cl
        ]
    )

    na.set_ylim(len(cl) - .5, -.5)
    na.axis('off')
    B.txt(166, 4.8, 'n', fontsize=5.5)

    cb(
        B, 174, 17, 1.5, 23,
        ZMAP, (-1, 2),
        ticks=[-1, 0, 2]
    )
    B.txt(174, 13, 'z', fontsize=5.7)

    la = B.ax(79, 59, 67, 5)

    for i, f in enumerate([.25, .5, 1]):
        la.scatter(
            i, .7, s=24 * f,
            c=BLUE, lw=0
        )
        la.text(
            i, .08, str(int(f * 100)),
            fontsize=5.4,
            ha='center', va='top'
        )

    la.text(
        2.55, .6, '% observed',
        fontsize=5.6, va='center'
    )
    la.set(
        xlim=(-.4, 7.4),
        ylim=(-.4, 1.15)
    )
    la.axis('off')

    # c. Same protein maps and EXACT v13 display ranges.
    for k, g in enumerate(FEATURES):
        a = B.ax(
            6 + (k % 2) * 29,
            73 + (k // 2) * 23,
            27, 20
        )

        v = value(g)
        ok = np.isfinite(v)

        r = d['scales'].loc[d['scales'].protein == g]
        need(
            len(r) == 1,
            'Missing frozen feature range: ' + g
        )
        r = r.iloc[0]

        a.scatter(
            xy[~ok, 0], xy[~ok, 1],
            s=.7, c='#D4DCDD',
            lw=0, rasterized=True
        )

        ix = np.flatnonzero(ok)[
            np.argsort(v[ok], kind='stable')
        ]

        a.scatter(
            xy[ix, 0], xy[ix, 1],
            s=1.55,
            c=v[ix],
            cmap=MAP,
            vmin=r.vmin,
            vmax=r.vmax,
            lw=0,
            rasterized=True
        )

        map_limits(a, xy)
        a.set_title(
            g, fontsize=6.5,
            fontstyle='normal', pad=1
        )

    cax = cb(
        B, 10, 121, 24, 1.4,
        MAP, (0, 1),
        orientation='horizontal',
        ticks=[0, 1]
    )
    cax.set_xticklabels(['Low', 'High'])

    B.fig.add_artist(Rectangle(
        (43 / 180, 1 - 123 / 170),
        2 / 180, 1.7 / 170,
        transform=B.fig.transFigure,
        fc=NA, ec='#BBC5C9', lw=.35
    ))
    B.txt(47, 121, 'NA', fontsize=5.5)

    # d. Exact 232 display entries. Missing values remain missing.
    hmap = ZMAP.copy()
    hmap.set_bad(NA)

    startx = 78.
    gap = 1.25
    totalw = 94.
    unit = (totalw - 3 * gap) / 232

    names = [
        'C20 (59)', 'Ctrl (59)',
        'C15 (57)', 'SMC (57)'
    ]

    for k, (s, e) in enumerate(d['blocks']):
        w = (e - s) * unit

        a = B.ax(startx, 77, w, 40)

        a.imshow(
            np.ma.masked_invalid(d['matrix'][:, s:e]),
            cmap=hmap,
            vmin=-2, vmax=2,
            aspect='auto',
            interpolation='nearest',
            rasterized=True
        )

        a.set_xticks([])
        a.set_yticks(range(20))
        a.set_yticklabels(
            GENES if k == 0 else [''] * 20,
            fontsize=5.6,
            fontstyle='normal'
        )
        a.tick_params(length=0, pad=1.4)

        for p in a.spines.values():
            p.set_visible(False)

        stripe = B.ax(startx, 74.3, w, 1.25)
        stripe.set_facecolor(
            CORAL if k == 0
            else BLUE if k == 2
            else '#B3C3C7'
        )
        stripe.set_xticks([])
        stripe.set_yticks([])

        for p in stripe.spines.values():
            p.set_visible(False)

        B.txt(
            startx + w / 2,
            70.2,
            names[k],
            ha='center',
            fontsize=5.8
        )

        startx += w + gap

    cb(
        B, 175, 86, 1.4, 21,
        ZMAP, (-2, 2),
        ticks=[-2, 0, 2]
    )
    B.txt(175, 82, 'z', fontsize=5.7)

    # e. Upright mini-violin glyphs.
    # The ranges, bandwidths and observed samples are from v13.
    groups = [
        (
            'SMC' + str(i + 1),
            (ref == r) & (pred != 15)
        )
        for i, r in enumerate(REFS)
    ] + [('C15', pred == 15)]

    a = B.ax(18, 134, 87, 25)
    vinfo = d['violins']
    glyph = []

    a.axhspan(
        -.02, .98,
        color=BLUE,
        alpha=.065,
        lw=0, zorder=-10
    )

    for j, g in enumerate(VG):
        v = value(g)

        for i, (name, mask) in enumerate(groups):
            r = vinfo.loc[
                (vinfo.group == name)
                & (vinfo.protein == g)
            ]
            need(
                len(r) == 1,
                'Missing frozen violin settings'
            )
            r = r.iloc[0]

            q = v[mask & np.isfinite(v)]

            need(
                len(q) == int(r.observed_n)
                and mask.sum() == int(r.n),
                'Violin sample size differs'
            )

            lo, hi = float(r.vmin), float(r.vmax)
            grid = np.linspace(lo, hi, 128)
            y0 = 6 - i
            yy = y0 + .10 + .80 * (grid - lo) / (hi - lo)

            den = density(
                q, grid, float(r.bandwidth)
            )

            if den is not None:
                a.fill_betweenx(
                    yy,
                    j - .35 * den,
                    j + .35 * den,
                    fc=SMCC[i],
                    ec='#607E8C',
                    lw=.25
                )

            elif len(q):
                a.scatter(
                    j + np.linspace(-.06, .06, len(q)),
                    y0 + .1 + .8 * (
                        np.clip(q, lo, hi) - lo
                    ) / (hi - lo),
                    s=2.4,
                    color=SMCC[i],
                    lw=0
                )

            if len(q):
                q1, me, q3 = np.clip(
                    np.quantile(q, [.25, .5, .75]),
                    lo, hi
                )

                pos = lambda v: (
                    y0 + .1 + .8 * (v - lo) / (hi - lo)
                )

                a.plot(
                    [j, j], [pos(q1), pos(q3)],
                    lw=.48, color=INK
                )
                a.plot(
                    [j - .07, j + .07],
                    [pos(me)] * 2,
                    lw=.7, color=INK
                )

            glyph.append(dict(
                group=name,
                protein=g,
                n=int(mask.sum()),
                observed=len(q),
                plotted_kde=den is not None,
                vmin=lo,
                vmax=hi,
                bandwidth=float(r.bandwidth)
            ))

    a.set(
        xlim=(-.55, 7.55),
        ylim=(-.08, 7.02)
    )
    a.set_yticks(np.arange(7) + .5)
    a.set_yticklabels(
        [n for n, _ in groups[::-1]],
        fontsize=6
    )
    a.set_xticks(range(8))
    a.set_xticklabels(
        VG, rotation=56,
        ha='right',
        fontsize=5.9,
        fontstyle='normal'
    )
    a.tick_params(length=0, pad=1.3)

    for p in a.spines.values():
        p.set_visible(False)

    # f. Same eight proteins and all eligible batch estimates.
    # This is NOT pathway enrichment.
    ef = d['effects'].copy()

    ef['joint_observed'] = pd.to_numeric(
        ef.joint_observed,
        errors='raise'
    )
    ef['paired_cellMAD_delta'] = pd.to_numeric(
        ef.paired_cellMAD_delta,
        errors='coerce'
    )

    need(
        set(ef.protein) == set(FG)
        and not ef.duplicated(['batch', 'protein']).any(),
        'Effect panel scope changed'
    )

    valid = (
        (ef.joint_observed >= 3)
        & np.isfinite(ef.paired_cellMAD_delta)
    )
    good = ef.loc[valid]

    need(len(good) > 0, 'No eligible paired effects')

    maxx = max(0, float(good.paired_cellMAD_delta.max()))
    minx = min(0, float(good.paired_cellMAD_delta.min()))
    span = max(1, maxx - minx)
    xlim = (minx - .10 * span, maxx + .10 * span)

    a = B.ax(124, 134, 50, 27)
    a.axvline(
        0, color='#9BAFB7',
        ls='--', lw=.5, zorder=0
    )

    batches = sorted(ef.batch.unique())
    offset = dict(zip(
        batches,
        np.linspace(-.23, .23, len(batches))
    ))
    medians = []

    for i, g in enumerate(FG):
        a.hlines(
            i, *xlim,
            color='#E3E9EC',
            lw=.4, zorder=0
        )

        q = good.loc[
            good.protein == g
        ].sort_values('batch')

        if len(q):
            a.scatter(
                q.paired_cellMAD_delta,
                i + q.batch.map(offset).to_numpy(),
                s=7.5,
                fc=TEAL,
                ec=BLUE,
                lw=.28,
                zorder=2
            )

            md = float(q.paired_cellMAD_delta.median())

            a.plot(
                [md, md],
                [i - .27, i + .27],
                color=INK,
                lw=.95,
                zorder=3
            )

        else:
            md = np.nan
            a.text(
                xlim[1], i, 'NA',
                ha='right', va='center',
                fontsize=5.5,
                color='#89979D'
            )

        medians.append(dict(
            protein=g,
            n_eligible_batches=len(q),
            median_of_batch_effects=md
        ))

    a.set(
        xlim=xlim,
        ylim=(7.55, -.55)
    )
    a.set_yticks(range(8))
    a.set_yticklabels(
        FG, fontsize=5.9,
        fontstyle='normal'
    )
    a.xaxis.set_major_locator(
        ticker.MaxNLocator(nbins=4)
    )
    a.tick_params(
        length=2, width=.4,
        labelsize=5.6, pad=1.6
    )

    for p in ['top', 'right', 'left']:
        a.spines[p].set_visible(False)

    a.spines['bottom'].set_linewidth(.45)
    a.spines['bottom'].set_color('#8E9FA6')
    a.tick_params(axis='y', length=0)

    a.set_xlabel(
        'Difference (cell-MAD)',
        fontsize=6, labelpad=2
    )

    B.txt(
        135, 130,
        '57 matched pairs',
        fontsize=5.5
    )

    # Check visible text against the actual canvas boundaries.
    B.fig.canvas.draw()
    bounds = B.fig.bbox
    rr = B.fig.canvas.get_renderer()
    bad = []
    items = list(B.fig.texts)

    for ax in B.fig.axes:
        items += (
            list(ax.texts)
            + [ax.title, ax.xaxis.label, ax.yaxis.label]
        )

        if ax.axison:
            for axis, lim in [
                (ax.xaxis, ax.get_xlim()),
                (ax.yaxis, ax.get_ylim())
            ]:
                low, high = sorted(lim)

                for tick in axis.get_major_ticks():
                    if low - 1e-9 <= tick.get_loc() <= high + 1e-9:
                        items += [tick.label1, tick.label2]

    for text in items:
        if not text.get_visible() or not text.get_text():
            continue

        box = text.get_window_extent(rr)

        if (
            box.x0 < bounds.x0 - 2
            or box.y0 < bounds.y0 - 2
            or box.x1 > bounds.x1 + 2
            or box.y1 > bounds.y1 + 2
        ):
            bad.append(text.get_text())

    need(
        not bad,
        'Text extends outside canvas: ' + str(bad)
    )

    for ext in ['png', 'pdf', 'svg']:
        B.fig.savefig(
            folder / ('Figure6_Fig45style_v14.' + ext),
            dpi=dpi,
            facecolor='white'
        )

    # Export individual editable panels too.
    panels = {
        'a': (0, 0, 64, 64),
        'b': (65, 0, 115, 64),
        'c': (0, 65, 64, 61),
        'd': (65, 65, 115, 61),
        'e': (0, 127, 111, 43),
        'f': (111, 127, 69, 43)
    }

    (folder / 'panels').mkdir()

    from matplotlib.transforms import Bbox

    for name, (xx, yy, ww, hh) in panels.items():
        box = Bbox.from_bounds(
            xx / 25.4,
            (170 - yy - hh) / 25.4,
            ww / 25.4,
            hh / 25.4
        )

        B.fig.savefig(
            folder / 'panels' / ('panel_' + name + '.pdf'),
            dpi=dpi,
            bbox_inches=box,
            pad_inches=0
        )

    plt.close(B.fig)

    pd.DataFrame(glyph).to_csv(
        folder / 'VIOLIN_DISPLAY_AUDIT.csv',
        index=False
    )
    pd.DataFrame(medians).to_csv(
        folder / 'EFFECT_DISPLAY_MEDIANS.csv',
        index=False
    )
    ef.to_csv(
        folder / 'ALL_MATCHED_EFFECTS_UNCHANGED.csv',
        index=False
    )

    return dict(
        figure_mm=[180, 170],
        checked_text_elements=len(items),
        out_of_canvas_text=bad,
        heatmap_display_entries=232,
        eligible_effect_rows=int(valid.sum()),
        plotted_all_cluster_rows=len(cl)
    )


CAPTION = '''Figure 6 | Protein evidence for two selected low-abundance populations.

(a) Previously frozen C5 coordinates for all 3,475 cells; C20 (59) and C15 (94)
are highlighted.

(b) All seed-42 clusters and the same 20 fixed proteins as v13. Dot area denotes
observed-cell fraction; colour denotes the mean protein-wise z of observed
cell-MAD abundance (range -1 to 2). Coloured dots require >=3 observations.

(c) Four proteins on identical frozen coordinates; within-protein v13 scales
are retained. Grey is unmeasured, not low expression.

(d) The same 20 x 232 display entries as v13: C20(59), matched controls(59),
matched C15(57), other-SMC controls(57). Grey is missing; colour range -2 to 2.
Controls can recur between the TWO separate comparisons, so 232 does not imply
232 independent unique cells. Original batch/ID column order is unchanged.
No clustering, sorting by expression or imputation was added.

(e) Observed-only protein distributions of disjoint reference SMC1-6 groups
(C15 excluded) and all C15. Same data, per-protein ranges and bandwidths as v13;
only glyph orientation changed. At least 8 variable observations are required
for a KDE. Otherwise actual points are shown. Line and bar denote observed IQR
and median. Width is peak-normalized and does not encode n.
The n and measured n for every glyph are in VIOLIN_DISPLAY_AUDIT.csv.
Smtn in C15 remains sparsely measured and is not established downregulation.

(f) Existing coverage-matched protein effects for 57/94 C15 cells, with matched
SMC1-6 controls. Each teal point is a technical-batch estimate with >=3 jointly
observed pairs. The dark tick is the median of the displayed batch effects;
it is NOT an error bar or confidence interval. All eight proteins and all
eligible batches from v13 are retained; source tables preserve ineligible rows.
These are descriptive cell-MAD differences, not enrichment, log2 fold changes,
independent biological replicates, p-values or new pathway results.

Formatting basis: project Figure4_Pancreas_AH_v84_clean and successful
Figure5 SINGLE_v7/BIOLOGY_FIXED_v8.
BLUE=#176B8E; TEAL=#58A6AC; CORAL=#D78068.
Protein ramp=#155D82,#398FA7,#ABD4D6,#FFF2AE.
Layout reference: MarsGT, Nature Communications 15:338,
doi:10.1038/s41467-023-44570-8, Fig.4b,c and Fig.5a-c;
Xuanyuan et al., doi:10.1038/s41467-025-62599-9, Fig.2B
(aligned matrix organisation).

Same-study author references are not independent rare-cell truth.
Candidate selection was post hoc. Animal IDs remain unverified.
The original embedding/result row-order assumption is not resolved by this redraw.
C20 source concentration and C15 coverage-related concerns remain.
The v13 source supplement, original plots and full source tables are preserved.
No model, coordinate fitting, matching, cell selection or pathway inference was
performed.
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--fig6',
        type=Path,
        default=Path(DEFAULT)
    )
    ap.add_argument('--dpi', type=int, default=600)
    args = ap.parse_args()

    need(150 <= args.dpi <= 900, 'Use 150-900 dpi')

    print(
        '[VERIFY] Completed v13 source tables',
        flush=True
    )
    d = inputs(args.fig6)

    fonts = {
        f.name
        for f in font_manager.fontManager.ttflist
    }
    font = next(
        (
            f for f in [
                'Arial', 'Liberation Sans', 'DejaVu Sans'
            ]
            if f in fonts
        ),
        'DejaVu Sans'
    )

    plt.rcParams.update({
        'font.family': font,
        'font.size': 6,
        'text.color': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.unicode_minus': False,
        'savefig.facecolor': 'white'
    })

    settings = dict(
        version='fig45_v14',
        source_dir=str(d['source']),
        source_manifest_sha256=sha(d['mf']),
        script_sha256=sha(__file__),
        font=font,
        dpi=args.dpi,
        palette=[BLUE, TEAL, CORAL],
        value_changes=False,
        coordinate_refit=False,
        packages=dict(
            numpy=np.__version__,
            pandas=pd.__version__,
            matplotlib=matplotlib.__version__,
            scipy=scipy.__version__
        )
    )

    code = hashlib.sha256(
        json.dumps(
            settings, sort_keys=True
        ).encode()
    ).hexdigest()[:12]

    parent = (
        args.fig6
        / 'figures/Marfan_Aorta/layout_v14'
    )
    parent.mkdir(parents=True, exist_ok=True)
    out = parent / ('run_' + code)

    if out.exists():
        mf = readj(out / 'MANIFEST.json')

        need(
            mf['settings'] == settings,
            'Render settings changed'
        )

        for name, h in mf['outputs'].items():
            need(
                sha(out / name) == h,
                'Rendered file changed: ' + name
            )

        print('[REUSE VERIFIED]', out)

    else:
        stage = Path(tempfile.mkdtemp(
            prefix='render_v14_',
            dir=parent
        ))

        try:
            print(
                '[DRAW] Figure4/5 palette; short labels; frozen numbers',
                flush=True
            )

            audit = redraw(d, stage, args.dpi)

            (stage / 'FIGURE_LEGEND.txt').write_text(
                CAPTION, encoding='utf-8'
            )

            (stage / 'STYLE_AND_LAYOUT.json').write_text(
                json.dumps({
                    'settings': settings,
                    'audit': audit
                }, indent=2)
            )

            shutil.copy2(
                __file__,
                stage / 'render_source.py'
            )

            # Preserve all v13 plotted data.
            shutil.copytree(
                d['source'] / 'source_data',
                stage / 'source_data_v13_unchanged'
            )

            for name, h in d['hashes'].items():
                need(
                    sha(d['source'] / name) == h,
                    'v13 changed during drawing'
                )

            hs = {
                str(p.relative_to(stage)): sha(p)
                for p in stage.rglob('*')
                if p.is_file()
            }

            (stage / 'MANIFEST.json').write_text(
                json.dumps({
                    'settings': settings,
                    'outputs': hs
                }, indent=2)
            )

            need(
                not out.exists(),
                'Concurrent output exists'
            )
            stage.rename(out)

        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise

    (parent / 'LATEST.txt').write_text(
        str(out) + '\n'
    )

    for name in [
        'Figure6_Fig45style_v14.png',
        'Figure6_Fig45style_v14.pdf',
        'Figure6_Fig45style_v14.svg',
        'FIGURE_LEGEND.txt'
    ]:
        print('[OUTPUT]', out / name)

    print(
        '[DONE] No model, coordinates, matching '
        'or original files changed.'
    )


if __name__ == '__main__':
    main()

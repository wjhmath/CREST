#!/usr/bin/env python3
"""Figure 8 v20. Plot existing results; never refit models or embeddings."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

WORK = Path('/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure8_clonal_fate/GSE279162_v1')
W, H = 180., 152.
INK, MUTED = '#233D49', '#6B8290'
GCOL = ['#A8B9C2', '#C49A37', '#8451A1', '#176B8E']
FOCUS = {11: GCOL[1], 12: GCOL[2], 13: '#3A988B'}
GROUPS = ['Neither', 'C11_only', 'C12_only', 'C11_and_C12']
GNAMES = ['Neither', 'C11 only', 'C12 only', 'Both']
GENES = ['FN1','CD44','NT5E','SRGN','NGFR','AXL','MITF','SOX10','CTSD','VMP1']
SIX = ['FN1','CD44','NT5E','SRGN','MITF','SOX10']
FEATURES = ['FN1','MITF','CD44','SOX10']
ARMS = ['Dabrafenib','Trametinib','CoCl2','Acid','Cisplatin','Doxorubicin']
SHORT = ['Dab','Tram','CoCl2','Acid','Cis','Dox']
METRICS = ARMS + ['MAPK_minus_other']
STATE_ORDER = [11,12,13] + [i for i in range(16) if i not in (11,12,13)]

BLUE = colors.LinearSegmentedColormap.from_list(
    'project_blue', ['#F3F9FB','#A8DAE2','#4FAFC7','#187AAB','#164781']
)
DIVERGE = colors.LinearSegmentedColormap.from_list(
    'clone_rna', ['#176B8E','#F7F8F6','#D78068']
)

BOXES = {
    'a':(2,2,44,44),
    'b':(47,2,49,44),
    'c':(98,2,80,44),
    'd':(2,47,176,69.5),
    'e':(2,119,176,32)
}


def need(ok, message):
    if not bool(ok):
        raise RuntimeError('[STOP] ' + message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(
        json.dumps(
            obj, ensure_ascii=False,
            indent=2, allow_nan=False
        ) + '\n',
        encoding='utf-8'
    )


def latest(work, name):
    parent = (work/'analysis'/name).resolve()
    need(
        parent.parent == (work/'analysis').resolve(),
        'Unsafe analysis path'
    )
    p = parent/'LATEST.txt'
    need(p.is_file(), 'Missing ' + str(p))
    run = Path(p.read_text().strip()).resolve()
    need(
        run.is_dir() and run.parent == parent,
        'Invalid LATEST: ' + name
    )
    return run


def prepare(work):
    """Use v18's verified loader and v19's saved coordinates/marker values."""
    work = work.resolve()
    need(
        work == WORK.resolve(),
        'Use the existing Figure 8 project'
    )

    v18 = work.parent/'scripts/figure8_v18_compact.py'
    need(v18.is_file(), 'Frozen v18 loader missing')

    spec = importlib.util.spec_from_file_location(
        'fig8_v18_readonly', v18
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    S = mod.load(work)
    D = S['D']

    r19 = latest(work, 'figure8_relayout_v19')
    paths = [
        r19/'VIS_COORDINATES.csv',
        r19/'MARKERS_LOG1P_CP10K.csv.gz',
        r19/'VISUALIZATION_PROTOCOL.json',
        r19/'ALL_SIX_TREATMENT_EFFECTS.csv'
    ]

    for p in paths:
        need(p.is_file(), 'Missing frozen v19 source: ' + str(p))

    hp = r19/'OUTPUT_SHA256.json'
    need(hp.is_file(), 'Missing v19 output hashes')
    hashes = json.loads(hp.read_text())

    for p in paths:
        need(
            hashes.get(p.name) == sha(p),
            'v19 source hash differs: ' + p.name
        )

    coords = pd.read_csv(
        paths[0],
        dtype={'model_id': str},
        keep_default_na=False
    )
    markers = pd.read_csv(
        paths[1],
        dtype={'model_id': str},
        keep_default_na=False
    )

    ids = D['pred'].model_id.astype(str).tolist()

    for tab, name in [
        (coords, 'coordinates'),
        (markers, 'markers')
    ]:
        need(
            tab.model_id.is_unique
            and set(tab.model_id) == set(ids),
            'ID mismatch in ' + name
        )

    coords = coords.set_index('model_id').loc[ids]
    markers = (
        markers.set_index('model_id')
        .loc[ids, SIX].astype(float)
    )

    xy = coords[['x','y']].to_numpy(float)

    need(
        np.isfinite(xy).all()
        and np.isfinite(markers.to_numpy()).all(),
        'Nonfinite plot input'
    )

    protocol = json.loads(paths[2].read_text())

    need(
        protocol.get('embedding') in ['umap','pca'],
        'Unknown frozen embedding'
    )
    need(
        protocol.get('labels_or_endpoints_in_embedding') is False,
        'Unexpected embedding protocol'
    )

    lab = np.asarray(S['lab'], int)

    observed_means = np.stack([
        markers.to_numpy()[lab == k].mean(0)
        for k in range(16)
    ])

    need(
        np.allclose(
            observed_means,
            D['means'].loc[range(16), SIX],
            atol=1e-5, rtol=0
        ),
        'Saved cell marker profiles differ'
    )

    clone_ids = D['clones'].index.astype(str)
    crna = D['expr'].loc[clone_ids, SIX].to_numpy(float)

    need(
        np.isfinite(crna).all(),
        'Invalid clone RNA means'
    )

    # Confirm that the stored clone means equal the saved-cell means.
    mm = markers.copy()
    mm['clone'] = D['meta'].barcode_lineage.astype(str).to_numpy()

    replay = (
        mm.loc[mm['clone'].ne('')]
        .groupby('clone')[SIX].mean()
    )

    need(
        set(clone_ids).issubset(replay.index),
        'Clone marker alignment failed'
    )
    need(
        np.allclose(
            replay.loc[clone_ids].to_numpy(),
            crna, atol=1e-5, rtol=0
        ),
        'Frozen clone RNA means not reproduced'
    )

    # Annotation only; no new statistical test.
    lib = pd.crosstab(
        D['assigned'].barcode_lineage.astype(str),
        D['assigned']['sample'].astype(str)
    ).reindex(
        index=clone_ids,
        columns=['Naive1','Naive2','Naive3'],
        fill_value=0
    )

    need(
        np.array_equal(
            lib.sum(1).to_numpy(), S['sizes']
        ),
        'Clone/library counts differ'
    )

    nlib = (lib.to_numpy() > 0).sum(1)

    ef = pd.read_csv(paths[3])

    need(
        not ef.duplicated(['group','metric']).any(),
        'Duplicate effect estimates'
    )

    extra = S['effects'].loc[
        S['effects'].metric.eq('MAPK_minus_other')
    ]
    ef = pd.concat([ef, extra], ignore_index=True)

    idx = pd.MultiIndex.from_product(
        [GROUPS[1:], METRICS],
        names=['group','metric']
    )
    ef = ef.set_index(['group','metric']).reindex(idx)

    need(
        np.isfinite(
            ef[[
                'difference_pp',
                'bootstrap_low_pp',
                'bootstrap_high_pp'
            ]].to_numpy()
        ).all(),
        'Missing intervals'
    )
    need(
        (ef.bootstrap_low_pp <= ef.difference_pp).all()
        and
        (ef.difference_pp <= ef.bootstrap_high_pp).all(),
        'Invalid intervals'
    )

    # Sorting uses pretreatment composition and size, NEVER outcomes.
    frac = np.asarray(D['fraction'], float)
    g = np.asarray(S['group'], int)
    n = np.asarray(S['sizes'], int)
    dom = frac.argmax(1)
    pur = frac.max(1)

    def key(i):
        if g[i] == 0:
            return (
                0, int(dom[i]), -float(pur[i]),
                -int(n[i]), str(clone_ids[i])
            )

        score = (
            frac[i,11] if g[i] == 1
            else frac[i,12] if g[i] == 2
            else frac[i,11] + frac[i,12]
        )

        return (
            int(g[i]), 0, -float(score),
            -int(n[i]), str(clone_ids[i])
        )

    order = np.array(
        sorted(range(len(g)), key=key), int
    )

    need(
        len(order) == 816
        and len(np.unique(order)) == 816,
        'Invalid clone ordering'
    )

    return dict(
        S=S,
        xy=xy,
        markers=markers,
        clone_rna=crna,
        nlib=nlib,
        effects=ef,
        order=order,
        protocol=protocol,
        sources={
            str(p):sha(p)
            for p in [v18, hp] + paths
        },
        v19=str(r19)
    )


class Page:
    def __init__(self):
        names = {
            f.name for f in font_manager.fontManager.ttflist
        }

        self.font = next(
            (
                n for n in [
                    'Arial','Helvetica',
                    'Liberation Sans','DejaVu Sans'
                ]
                if n in names
            ),
            'DejaVu Sans'
        )

        plt.rcParams.update({
            'font.family': self.font,
            'font.size': 6.2,
            'axes.labelsize': 6.2,
            'axes.linewidth': .45,
            'xtick.labelsize': 5.6,
            'ytick.labelsize': 5.6,
            'text.color': INK,
            'axes.labelcolor': INK,
            'xtick.color': INK,
            'ytick.color': INK,
            'axes.edgecolor': INK,
            'pdf.fonttype': 42,
            'svg.fonttype': 'none',
            'axes.unicode_minus': False
        })

        self.fig = plt.figure(
            figsize=(W/25.4, H/25.4),
            facecolor='white'
        )

    def ax(self, x, y, w, h):
        a = self.fig.add_axes([
            x/W, 1-(y+h)/H, w/W, h/H
        ])
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.tick_params(
            length=1.7, width=.45, pad=1.3
        )
        return a

    def text(self, x, y, s, fs=6.2, **kw):
        return self.fig.text(
            x/W, 1-y/H, s,
            fontsize=fs, va='top', **kw
        )

    def title(self, key, s):
        x, y, _, _ = BOXES[key]
        self.text(
            x, y, key, 9.6,
            fontweight='bold'
        )
        self.text(
            x+4.5, y+.55, s, 7.0,
            fontweight='bold'
        )


def frame_off(a):
    for sp in a.spines.values():
        sp.set_visible(False)
    a.tick_params(length=0)


def export_tables(T, out):
    S, D = T['S'], T['S']['D']
    p = out/'source_data'
    p.mkdir()

    xy = pd.DataFrame(
        T['xy'],
        columns=['x','y'],
        index=D['pred'].model_id
    )
    xy['cluster'] = S['lab']
    xy['T5_rare'] = np.asarray(S['rare'], int)

    xy.to_csv(
        p/'A_frozen_coordinates.csv.gz',
        index_label='model_id'
    )
    T['markers'].to_csv(
        p/'B_cell_RNA.csv.gz',
        index_label='model_id'
    )

    den = np.maximum(
        np.ptp(S['mean'], axis=0), 1e-12
    )
    rel = (
        S['mean'] - S['mean'].min(0)
    ) / den

    pd.DataFrame([
        dict(
            state=k,
            gene=gene,
            mean_RNA=S['mean'][k,j],
            detection_fraction=S['det'][k,j],
            relative_mean=rel[k,j]
        )
        for k in range(16)
        for j, gene in enumerate(GENES)
    ]).to_csv(
        p/'C_state_markers.csv',
        index=False
    )

    order = T['order']

    table = pd.DataFrame({
        'plot_column': np.arange(816),
        'barcode_lineage':
            D['clones'].index.astype(str).to_numpy()[order],
        'group': [
            GROUPS[i]
            for i in np.asarray(S['group'])[order]
        ],
        'baseline_cells':
            np.asarray(S['sizes'])[order],
        'libraries': T['nlib'][order]
    })

    for k in range(16):
        table['frac_C%d' % k] = (
            np.asarray(D['fraction'])[order, k]
        )

    z = (
        T['clone_rna'] - T['clone_rna'].mean(0)
    ) / np.maximum(
        T['clone_rna'].std(0), 1e-12
    )

    for j, gene in enumerate(SIX):
        table[gene+'_mean_logRNA'] = (
            T['clone_rna'][order,j]
        )
        table[gene+'_z_display'] = np.clip(
            z[order,j], -2, 2
        )

    for j, arm in enumerate(ARMS):
        table['recovered_'+arm] = (
            np.asarray(D['endpoints'])[order,j]
        )

    table.to_csv(
        p/'D_aligned_clone_matrix.csv.gz',
        index=False
    )
    T['effects'].to_csv(p/'E_frozen_effects.csv')

    S['gains'].to_csv(
        p/'SUPP_CV_increment_unchanged.csv',
        index=False
    )
    S['null'].to_csv(
        p/'SUPP_v10_null_unchanged.csv',
        index=False
    )

    return rel, z


def draw(T, out, dpi):
    S, D = T['S'], T['S']['D']
    p = Page()
    rel, cz = export_tables(T, out)

    xy = T['xy']
    lab = np.asarray(S['lab'])
    bounds = (xy.min(0), xy.max(0))
    pad = np.maximum(
        bounds[1]-bounds[0], 1
    ) * .025

    def map_axis(x, y, w, h):
        a = p.ax(x, y, w, h)
        a.set_xlim(
            bounds[0][0]-pad[0],
            bounds[1][0]+pad[0]
        )
        a.set_ylim(
            bounds[0][1]-pad[1],
            bounds[1][1]+pad[1]
        )
        a.set_aspect('equal', adjustable='box')
        a.set_xticks([])
        a.set_yticks([])
        frame_off(a)
        return a

    for key, title in zip('abcde', [
        'Rare states',
        'Marker RNA',
        'State profiles',
        'Clone-linked programmes',
        'Treatment-linked recovery'
    ]):
        p.title(key, title)

    # A: one full map rather than duplicated backgrounds.
    a = map_axis(3, 8, 40, 32.7)
    bg = ~np.isin(lab, list(FOCUS))

    a.scatter(
        *xy[bg].T,
        s=.65, c='#CAD5DC',
        alpha=.65, lw=0,
        rasterized=True
    )

    for k, col in FOCUS.items():
        a.scatter(
            *xy[lab == k].T,
            s=2.1, c=col,
            alpha=.9, lw=0,
            rasterized=True
        )

    for x, k in [(5,11),(18.5,12),(32,13)]:
        p.text(
            x, 42.5, '●',
            5.6, color=FOCUS[k]
        )
        p.text(
            x+2.5, 42.3,
            'C%d %.1f%%' % (
                k, 100*(lab == k).mean()
            ),
            5.1, color=FOCUS[k]
        )

    p.text(
        43, 6.3, 'n = 7,226',
        5.5, ha='right', color=MUTED
    )

    # B: four measured expression layers at unchanged coordinates.
    feature_scales = []

    for gene, (x,y) in zip(
        FEATURES,
        [(48,10),(69,10),(48,29),(69,29)]
    ):
        a = map_axis(x, y, 17.4, 15.2)
        val = T['markers'][gene].to_numpy(float)
        cap = max(
            float(np.quantile(val, .99)), 1e-9
        )
        oi = np.argsort(val, kind='stable')

        a.scatter(
            *xy[oi].T,
            s=.5,
            c=np.minimum(val[oi]/cap, 1),
            cmap=BLUE,
            vmin=0, vmax=1,
            lw=0, rasterized=True
        )

        p.text(
            x+8.7, y-2.5, gene,
            5.9, ha='center',
            fontstyle='italic'
        )

        feature_scales.append(dict(
            gene=gene,
            low=0.,
            high_99pct=cap
        ))

    cb = p.ax(89, 14, 1.05, 23)

    p.fig.colorbar(
        plt.cm.ScalarMappable(
            norm=colors.Normalize(0,1),
            cmap=BLUE
        ),
        cax=cb, ticks=[0,1]
    )
    cb.tick_params(
        labelsize=5, pad=1, length=1
    )

    pd.DataFrame(feature_scales).to_csv(
        out/'source_data/B_display_ranges.csv',
        index=False
    )

    # C: all states; remove the duplicated violin block.
    c = p.ax(110, 8.8, 55, 31.5)

    for k, col in FOCUS.items():
        c.axvspan(
            k-.46, k+.46,
            color=col, alpha=.09,
            zorder=0
        )

    rr, cc = np.indices(rel.T.shape)

    im = c.scatter(
        cc.ravel(), rr.ravel(),
        s=24*S['det'].T.ravel(),
        c=rel.T.ravel(),
        cmap=BLUE,
        vmin=0, vmax=1, lw=0
    )

    c.set_xlim(-.6, 15.6)
    c.set_ylim(9.6, -.6)
    c.set_yticks(range(10))
    c.set_yticklabels(
        GENES, fontstyle='italic',
        fontsize=5.9
    )
    c.set_xticks(range(16))
    c.set_xticklabels(
        ['C%d' % k for k in range(16)],
        rotation=90, fontsize=5.2
    )
    frame_off(c)

    for t in c.get_xticklabels():
        k = int(t.get_text()[1:])
        if k in FOCUS:
            t.set_color(FOCUS[k])
            t.set_fontweight('bold')

    cb = p.ax(169, 9, 1.3, 16)
    p.fig.colorbar(
        im, cax=cb, ticks=[0,.5,1]
    )
    cb.tick_params(
        labelsize=5, pad=1, length=1
    )
    p.text(168.3, 6, 'Expr.', 5.2)

    lg = p.ax(168, 29, 10, 12)
    lg.set_xlim(0,1)
    lg.set_ylim(0,1)
    lg.axis('off')

    for y, v in zip([.85,.5,.15],[.25,.5,1]):
        lg.scatter(
            .2, y, s=24*v,
            c=GCOL[3], lw=0
        )
        lg.text(
            .46, y, str(int(v*100)),
            fontsize=5.1, va='center'
        )

    p.text(
        168, 42, 'Det. %',
        5.1, color=MUTED
    )

    # D: full-width matrix, with 816 identical columns in every track.
    order = T['order']
    g = np.asarray(S['group'])[order]
    widths = np.bincount(g, minlength=4)
    x, w = 17., 154.

    for k, lx in enumerate([83,110,137,164]):
        p.text(
            lx, 48, '■',
            5.4, color=GCOL[k]
        )
        p.text(
            lx+2.3, 48,
            GNAMES[k]+' '+str(int(widths[k])),
            5.2
        )

    p.text(
        17, 52, '816 clones',
        5.2, color=MUTED
    )

    cuts = np.cumsum(widths)[:-1]

    def track(y, h, data, cmap, lo, hi, labels=None):
        ax = p.ax(x, y, w, h)

        obj = ax.imshow(
            data, aspect='auto',
            interpolation='nearest',
            cmap=cmap, vmin=lo, vmax=hi,
            rasterized=True
        )

        ax.set_xticks([])
        ax.set_yticks([])
        frame_off(ax)

        if labels is not None:
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(
                labels, fontsize=5.4
            )

        for cut in cuts:
            ax.axvline(
                cut-.5,
                c='white', lw=.45
            )

        return ax, obj

    track(
        55, 1.5, g[None,:],
        colors.ListedColormap(GCOL),
        0, 3
    )
    p.text(
        15.5, 54.8, 'Group',
        5.0, ha='right'
    )

    sn = np.log2(
        np.asarray(S['sizes'])[order]
    )

    track(
        57.5, 1.9, sn[None,:],
        BLUE, float(sn.min()), float(sn.max())
    )
    p.text(
        15.5, 57.3, 'Size',
        5.0, ha='right'
    )

    track(
        60.4, 1.5,
        T['nlib'][order][None,:],
        colors.ListedColormap([
            '#E5EEF3','#8AB9CF','#245574'
        ]),
        1, 3
    )
    p.text(
        15.5, 60.2, 'Libraries',
        5.0, ha='right'
    )
    p.text(
        173, 59.8, '1–3',
        4.9, color=MUTED
    )

    ax, ci = track(
        63, 28.8,
        np.asarray(D['fraction'])[order][:,STATE_ORDER].T,
        BLUE, 0, 1,
        ['C%d' % k for k in STATE_ORDER]
    )

    for tick, k in zip(
        ax.get_yticklabels(), STATE_ORDER
    ):
        if k in FOCUS:
            tick.set_color(FOCUS[k])
            tick.set_fontweight('bold')

    cb = p.ax(174, 65, 1.2, 22)
    p.fig.colorbar(
        ci, cax=cb, ticks=[0,.5,1]
    )
    cb.tick_params(
        labelsize=5.1, pad=1, length=1
    )
    p.text(172.5, 62.4, 'Frac.', 5.1)
    p.text(3, 73, 'State', 5.6, rotation=90)

    ax, ri = track(
        93.2, 10.8,
        np.clip(cz[order].T, -2, 2),
        DIVERGE, -2, 2, SIX
    )

    for t in ax.get_yticklabels():
        t.set_fontstyle('italic')

    cb = p.ax(174, 94.5, 1.2, 8)
    p.fig.colorbar(
        ri, cax=cb, ticks=[-2,0,2]
    )
    cb.tick_params(
        labelsize=5.0, pad=1, length=1
    )
    p.text(172.5, 91.9, 'RNA z', 5.1)
    p.text(3, 96.7, 'RNA', 5.6, rotation=90)

    track(
        105.4, 10.8,
        np.asarray(D['endpoints'])[order].T,
        colors.ListedColormap([
            '#F0F4F6','#176B8E'
        ]),
        0, 1, SHORT
    )

    p.text(
        3, 106, 'Recovery',
        5.6, rotation=90
    )
    p.text(
        173, 106, '1',
        5.0, color=GCOL[3]
    )
    p.text(
        173, 110, '0',
        5.0, color=MUTED
    )
    p.text(
        173, 55, 'n',
        4.9, color=MUTED
    )
    p.text(
        173, 57.3,
        '%d–%d' % (
            S['sizes'].min(),
            S['sizes'].max()
        ),
        4.6, color=MUTED
    )

    # E: all six treatments + MAPK contrast, one shared row structure.
    ef = T['effects']
    emin = float(ef.bootstrap_low_pp.min())
    emax = float(ef.bootstrap_high_pp.max())

    xmin = min(-10., 5*np.floor((emin-3)/5))
    xmax = max(55., 5*np.ceil((emax+3)/5))

    start, fw, gap = 22., 20., 1.8

    p.text(
        176, 119.7,
        'Δ recovery (pp) · 95% CI',
        5.6, ha='right', color=MUTED
    )

    for j, (metric, title) in enumerate(
        zip(METRICS, SHORT+['MAPK bias'])
    ):
        a = p.ax(
            start+j*(fw+gap),
            128, fw, 15.5
        )

        if j == 6:
            a.set_facecolor('#F1F6F9')

        for k in range(1,4):
            r = ef.loc[(GROUPS[k], metric)]

            a.plot(
                [r.bootstrap_low_pp, r.bootstrap_high_pp],
                [k-1, k-1],
                c=GCOL[k], lw=1.0
            )
            a.scatter(
                [r.difference_pp], [k-1],
                s=15,
                marker='D' if j == 6 else 'o',
                c=GCOL[k], lw=0,
                zorder=3
            )

        a.axvline(
            0, c='#809BA9',
            ls=(0,(2,2)), lw=.5,
            zorder=0
        )
        a.set_xlim(xmin, xmax)
        a.set_ylim(2.5, -.5)

        ticks = [
            t for t in [-25,0,25,50]
            if xmin <= t <= xmax
        ]
        a.set_xticks(ticks)
        a.set_yticks(range(3))
        a.set_yticklabels(
            GNAMES[1:] if j == 0 else []
        )
        a.tick_params(
            axis='y', length=0,
            pad=3, labelsize=5.9
        )
        a.spines['left'].set_visible(False)
        a.set_title(
            title, fontsize=6.0, pad=3
        )

    p.text(
        22, 148.3,
        'Reference: neither; baseline-size strata',
        5.3, color=MUTED
    )
    p.text(
        176, 148.3,
        'n = 153 / 60 / 28',
        5.3, ha='right', color=MUTED
    )

    # Layout preflight, followed by real-image visual review.
    p.fig.canvas.draw()
    ren = p.fig.canvas.get_renderer()
    canvas = p.fig.bbox
    bad = []

    for t in p.fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(ren)

            if (
                bb.x0 < canvas.x0-2
                or bb.y0 < canvas.y0-2
                or bb.x1 > canvas.x1+2
                or bb.y1 > canvas.y1+2
            ):
                bad.append(t.get_text())

    need(
        not bad,
        'Text outside page: ' + repr(bad)
    )

    for ext in ['png','pdf','svg']:
        p.fig.savefig(
            out/('Figure8_v20_INTEGRATED.'+ext),
            dpi=dpi, facecolor='white'
        )

    (out/'panels').mkdir()

    for k, (x,y,w,h) in BOXES.items():
        p.fig.savefig(
            out/'panels'/('Figure8'+k+'.pdf'),
            dpi=dpi,
            bbox_inches=Bbox.from_bounds(
                x/25.4,
                (H-y-h)/25.4,
                w/25.4,
                h/25.4
            ),
            pad_inches=0,
            facecolor='white'
        )

    dump(
        out/'LAYOUT_QA.json',
        dict(
            page_mm=[W,H],
            font=p.font,
            text_outside_page=bad,
            total_panels=5,
            embedding_refit=False,
            real_image_visual_review='pending'
        )
    )
    plt.close(p.fig)


LEGEND = '''Figure 8 v20. Pretreatment rare states, clonal RNA programmes and subsequent barcode recovery.

a, All 7,226 cells at unchanged v19 RNA coordinates. C11/C12/C13 are coloured by state membership, not the T5 rare-call flag. No refitting, coordinate rotation, stretching or cell removal.

b, Four measured RNA features on exactly the same coordinates; log1p(CP10K), each gene displayed from 0 to its 99th percentile across all baseline cells. Values above that display limit are saturated, not excluded. The 0–1 legend is the display-normalized range; raw ranges and values are exported.

c, Ten markers across all 16 states. Dot area is detection fraction, colour is min–max-scaled state mean within each gene. This differs from the normalization in b.

d, All 816 clones have identical column order through all tracks. Group, baseline size (log2 colour scale) and number of technical libraries precede three aligned matrices: 16 state fractions; six clone-level mean RNA profiles standardized across clones for each gene and clipped to z=±2 for display; binary recovery at six post-treatment endpoints.

Neither clones are sorted by dominant pretreatment state, purity, size and barcode. C11-only and C12-only clones are sorted by focal state fraction; Both clones by combined C11+C12 fraction, then size and barcode. No treatment outcomes enter ordering. Sorted visual structure is not an independent test of clonal association. All clones are shown without width expansion of the small focus groups.

e, Existing baseline-size-stratified recovery differences against Neither, with pointwise percentile 95% bootstrap intervals for all six exposures and the original MAPK-minus-other contrast. Same x scale for all seven columns. Group sizes are 153/60/28. These are not exact matched or causal effects.

C11 only means C11 present and C12 absent, not a pure C11 clone. Both means separate C11 and C12 cells in the same observed clone, not a double-positive cell. MAPK bias averages Dab/Tram minus the four other exposures and compares that contrast against Neither within baseline-size strata.

No new inferential test is introduced. v13 joint-null significance is excluded. Independent R/Python formula parity is not author-output parity. Prior non-positive incremental CV gains beyond known markers for the two MAPK arms remain in source data. Technical RNA libraries are not independent biological replicates. Recovery is the sequenced barcode endpoint, not a quantitative viability probability or a demonstrated causal resistance mechanism.
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--work', type=Path, default=WORK
    )
    ap.add_argument(
        '--dpi', type=int, default=600
    )
    args = ap.parse_args()

    need(
        200 <= args.dpi <= 1200,
        'Use DPI 200–1200'
    )

    print(
        '[1/3] Reusing frozen coordinates, '
        'expression and effect estimates',
        flush=True
    )

    T = prepare(args.work)

    home = (
        args.work.resolve()
        /'analysis/figure8_integrated_v20'
    )

    need(
        home.resolve().parent ==
        (args.work.resolve()/'analysis').resolve(),
        'Unsafe output path'
    )
    home.mkdir(exist_ok=True)

    with (home/'.RUN_LOCK').open('a') as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        out = Path(tempfile.mkdtemp(
            prefix='.pending_v20_',
            dir=home
        ))

        try:
            print(
                '[2/3] Drawing integrated '
                'full-width evidence matrix',
                flush=True
            )

            draw(T, out, args.dpi)
            shutil.copy2(
                __file__, out/'SOURCE_v20.py'
            )

            dump(
                out/'SOURCE_SHA256.json',
                T['sources']
            )
            dump(
                out/'UPSTREAM_V18_HASHES.json',
                T['S']['hashes']
            )
            dump(
                out/'VISUALIZATION_PROTOCOL_UNCHANGED.json',
                T['protocol']
            )
            dump(
                out/'ASSESSMENT.json',
                dict(
                    status='LAYOUT_CANDIDATE',
                    previous_v19=T['v19'],
                    model_retrained=False,
                    embedding_recomputed=False,
                    new_statistical_tests=False,
                    v13_significance_used=False,
                    baseline_cells=7226,
                    repeated_clones=816,
                    clones_dropped=0,
                    original_author_output_parity=False,
                    MAPK_incremental_prediction_gain=False
                )
            )

            (out/'FIGURE_LEGEND.txt').write_text(
                LEGEND, encoding='utf-8'
            )

            dump(
                out/'OUTPUT_SHA256.json',
                {
                    str(p.relative_to(out)):sha(p)
                    for p in sorted(out.rglob('*'))
                    if p.is_file()
                }
            )

            final = home/(
                'run_'
                + datetime.now().strftime('%Y%m%d_%H%M%S')
                + '_'
                + str(os.getpid())
            )

            need(
                not final.exists(),
                'Output directory exists'
            )

            out.rename(final)

            pointer = home/(
                '.latest_' + str(os.getpid())
            )
            pointer.write_text(str(final)+'\n')
            os.replace(
                pointer, home/'LATEST.txt'
            )

            print(
                '[3/3] DONE ' + str(final),
                flush=True
            )
            print(
                '[FIGURE] '
                + str(final/'Figure8_v20_INTEGRATED.png')
            )

        except Exception:
            print(
                '[INCOMPLETE] ' + str(out),
                flush=True
            )
            raise


if __name__ == '__main__':
    main()

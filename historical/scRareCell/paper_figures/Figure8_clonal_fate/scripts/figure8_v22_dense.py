#!/usr/bin/env python3
"""Figure 8 v22: expand frozen data displays; no model or programme-score fitting."""
import os
for _key in [
    'MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS','NUMBA_NUM_THREADS'
]:
    os.environ[_key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import fcntl
import hashlib
import importlib.util
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

WORK = Path(
    '/home/liyang/BioJiaheWang/RARECELL/scRareCell/'
    'paper_figures/Figure8_clonal_fate/GSE279162_v1'
)

W, H = 180., 165.
INK, MUTED = '#233D49', '#69818E'
COL = ['#A8B9C2','#C49A37','#8451A1','#176B8E']
FOCUS = {11:COL[1],12:COL[2],13:'#3A988B'}

GROUPS = [
    'Neither','C11_only',
    'C12_only','C11_and_C12'
]
GNAMES = ['Neither','C11 only','C12 only','Both']

PROGS = [
    'Melanocyte','Adhesion','Autophagy',
    'Lysosome','ER stress','Respiration'
]
PLABEL = [
    'Melanocytic','Adhesion','Autophagy',
    'Lysosome biogenesis','UPR','Respiration'
]

OLD = [
    'FN1','CD44','NT5E','SRGN','NGFR',
    'AXL','MITF','SOX10','CTSD','VMP1'
]

GENES = [
    'MITF','SOX10','KIT','TYRP1',
    'FN1','CD44','NT5E','SRGN','NGFR','AXL',
    'ATG5','MAP1LC3B','CTSD','VMP1',
    'HSPA5','XBP1','DDIT3','NDUFS1'
]

SIX = ['FN1','CD44','NT5E','SRGN','MITF','SOX10']

ARMS = [
    'Dabrafenib','Trametinib','CoCl2',
    'Acid','Cisplatin','Doxorubicin'
]
SHORT = ['Dab','Tram','CoCl2','Acid','Cis','Dox']
METRICS = ARMS + ['MAPK_minus_other']

BLUE = colors.LinearSegmentedColormap.from_list(
    'blue',
    ['#F2F8FB','#A8DAE2','#4FAFC7','#164781']
)
DIV = colors.LinearSegmentedColormap.from_list(
    'z',
    ['#176B8E','#F7F8F6','#D78068']
)
DIV.set_bad('#D8DEE2')

BOX = {
    'a':(2,2,42,49),
    'b':(46,2,67,49),
    'c':(115,2,63,49),
    'd':(2,53,176,61),
    'e':(2,117,75,46),
    'f':(79,117,99,46)
}


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError('[STOP] '+msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )+'\n',
        encoding='utf-8'
    )


def indexed(path, key, target):
    tab = pd.read_csv(path, dtype={key:str})

    need(
        key in tab and tab[key].is_unique,
        'Invalid IDs: '+str(path)
    )
    need(
        set(tab[key]) == set(target),
        'ID universe differs: '+path.name
    )

    return tab.set_index(key).loc[list(target)]


def latest21(work):
    home = (
        work/'analysis/figure8_biology_v21'
    ).resolve()

    need(
        home.parent == (work/'analysis').resolve(),
        'Unsafe v21 analysis path'
    )

    pointer = home/'LATEST.txt'
    need(
        pointer.is_file(),
        'Run v21 first: '+str(pointer)
    )

    run = Path(
        pointer.read_text().strip()
    ).resolve()

    need(
        run.is_dir() and run.parent == home,
        'Invalid v21 LATEST'
    )

    return run


def marker_profiles(work, S, hashes):
    pp = work/'prepared'
    xp = pp/'BASELINE_COUNTS.npz'
    gp = pp/'GENES.csv'

    need(
        xp.is_file() and gp.is_file(),
        'Frozen baseline RNA missing'
    )
    hashes[str(xp)] = sha(xp)
    hashes[str(gp)] = sha(gp)

    X = sparse.load_npz(xp).tocsr().astype(np.float64)
    X.sum_duplicates()
    X.eliminate_zeros()

    g = pd.read_csv(
        gp, dtype=str, keep_default_na=False
    )

    need(
        {'symbol','feature_id'}.issubset(g.columns),
        'Invalid gene table'
    )
    need(
        X.shape == (len(S['lab']),len(g)),
        'Baseline RNA dimensions differ'
    )
    need(
        np.isfinite(X.data).all()
        and (X.data >= 0).all(),
        'Invalid RNA counts'
    )

    total = np.asarray(X.sum(1)).ravel()

    need((total > 0).all(), 'Empty baseline cell')
    need(
        np.allclose(
            total,
            pd.to_numeric(S['D']['meta'].RNA_counts),
            atol=0, rtol=0
        ),
        'Frozen baseline totals differ'
    )

    means = np.full((16,len(GENES)), np.nan)
    detected = means.copy()
    audit = []

    for j,name in enumerate(GENES):
        ids = np.flatnonzero(g.symbol.eq(name))

        audit.append(dict(
            gene=name,
            features=len(ids),
            feature_ids=';'.join(g.iloc[ids].feature_id),
            status=(
                'missing' if len(ids)==0
                else 'unique' if len(ids)==1
                else 'summed'
            )
        ))

        if len(ids) == 0:
            need(
                name not in OLD,
                'Original marker absent: '+name
            )
            continue

        value = np.asarray(
            X[:,ids].sum(1)
        ).ravel()

        value = np.log1p(
            10000*value/total
        )

        for k in range(16):
            selected = value[
                np.asarray(S['lab']) == k
            ]
            means[k,j] = selected.mean()
            detected[k,j] = (selected > 0).mean()

        if name in OLD:
            need(
                np.allclose(
                    means[:,j],
                    S['D']['means'].loc[range(16),name],
                    atol=1e-5, rtol=0
                ),
                'Original marker values changed: '+name
            )
            need(
                np.allclose(
                    detected[:,j],
                    S['D']['det'].loc[range(16),name],
                    atol=1e-8, rtol=0
                ),
                'Original detection values changed: '+name
            )

    return means, detected, pd.DataFrame(audit)


def load(work):
    work = work.resolve()

    need(
        work == WORK.resolve(),
        'Use the original Figure8 project path'
    )

    source = (
        work.parent/'scripts/figure8_v20_integrated.py'
    ).resolve()

    need(
        source.is_file()
        and source.parent == (work.parent/'scripts').resolve(),
        'v20 source missing'
    )

    spec = importlib.util.spec_from_file_location(
        'fig8_v20_readonly', source
    )
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)

    T = old.prepare(work)
    S, D = T['S'], T['S']['D']
    run = latest21(work)

    manifest_path = run/'OUTPUT_SHA256.json'
    need(
        manifest_path.is_file(),
        'v21 output manifest missing'
    )
    manifest = json.loads(
        manifest_path.read_text()
    )

    files = [
        'ASSESSMENT.json',
        'GENE_SETS.json',
        'PROGRAMME_ARRAYS.npz',
        'source_data/SCORE_CALIBRATION.csv',
        'source_data/BASELINE_CELL_SCORES.csv.gz',
        'source_data/ALL16_STATE_PROGRAMMES.csv',
        'source_data/BASELINE_CLONE_SCORES.csv.gz',
        'source_data/ENDPOINT_GROUP_SUPPORT.csv',
        'source_data/ENDPOINT_GROUP_PROGRAMMES.csv',
        'source_data/Dabrafenib_CLONE_SCORES.csv.gz',
        'source_data/Trametinib_CLONE_SCORES.csv.gz'
    ]

    hashes = {
        str(source):sha(source),
        str(manifest_path):sha(manifest_path)
    }

    for rel in files:
        p = (run/rel).resolve()
        need(
            run in p.parents and p.is_file(),
            'Missing v21 file: '+rel
        )
        h = sha(p)
        need(
            manifest.get(rel) == h,
            'v21 file hash differs: '+rel
        )
        hashes[str(p)] = h

    state = json.loads(
        (run/'ASSESSMENT.json').read_text()
    )
    need(
        state.get('v13_significance_used') is False,
        'Unexpected v21 analysis version'
    )

    td = run/'source_data'

    calibration = (
        pd.read_csv(td/'SCORE_CALIBRATION.csv')
        .set_index('program').loc[PROGS]
    )

    mu = calibration.baseline_mean.to_numpy(float)
    sd = calibration.baseline_sd.to_numpy(float)

    need(
        np.isfinite(mu).all()
        and np.isfinite(sd).all()
        and (sd > 0).all(),
        'Invalid score calibration'
    )

    ids = D['pred'].model_id.astype(str).tolist()
    cid = D['clones'].index.astype(str).tolist()

    cells = indexed(
        td/'BASELINE_CELL_SCORES.csv.gz',
        'model_id', ids
    )

    need(
        np.array_equal(
            cells.state.to_numpy(int),
            S['lab']
        ),
        'Cell state/score alignment differs'
    )

    vals = cells[PROGS].to_numpy(float)
    need(
        np.isfinite(vals).all(),
        'Nonfinite baseline scores'
    )

    zcell = (vals-mu)/sd

    need(
        np.allclose(
            vals.mean(0),mu,
            atol=1e-10,rtol=1e-7
        )
        and np.allclose(
            vals.std(0),sd,
            atol=1e-10,rtol=1e-7
        ),
        'Score calibration cannot be reproduced'
    )

    bz = np.stack([
        zcell[np.asarray(S['lab']) == k].mean(0)
        for k in range(16)
    ]).T

    saved_state = (
        pd.read_csv(td/'ALL16_STATE_PROGRAMMES.csv')
        .set_index('state')
        .loc[range(16),PROGS]
    )

    need(
        np.allclose(
            bz.T,
            (saved_state.to_numpy()-mu)/sd,
            atol=1e-7,rtol=0
        ),
        'State score summaries differ'
    )

    cb = indexed(
        td/'BASELINE_CLONE_SCORES.csv.gz',
        'barcode_lineage',cid
    )[PROGS].astype(float)

    need(
        np.isfinite(cb.to_numpy()).all(),
        'Nonfinite baseline clone scores'
    )

    cbz = (cb.to_numpy()-mu)/sd

    with np.load(
        run/'PROGRAMME_ARRAYS.npz',
        allow_pickle=False
    ) as a:
        need(
            np.allclose(
                zcell,a['baseline_z'],
                atol=1e-7,rtol=0
            ),
            'v21 baseline array alignment differs'
        )
        need(
            np.allclose(
                cbz,a['clone_z'],
                atol=1e-7,rtol=0
            ),
            'v21 clone array alignment differs'
        )
        oldf = a['endpoint_delta_z'].copy()

    support = pd.read_csv(
        td/'ENDPOINT_GROUP_SUPPORT.csv'
    )
    need(
        not support.duplicated(['arm','group']).any(),
        'Repeated support rows'
    )
    support = (
        support.set_index(['arm','group'])
        .sort_index()
    )

    saved_groups = pd.read_csv(
        td/'ENDPOINT_GROUP_PROGRAMMES.csv'
    )
    need(
        not saved_groups.duplicated(
            ['arm','group','program']
        ).any(),
        'Repeated endpoint summary'
    )
    saved_groups = (
        saved_groups
        .set_index(['arm','group','program'])
        .sort_index()
    )

    # Same recovered-clone subset in Pre and Post.
    # Each clone receives equal weight.
    fmat = np.full((2,3,6,3), np.nan)
    frecords = []
    g = np.asarray(S['group'])

    for ai,arm in enumerate(ARMS[:2]):
        ce = indexed(
            td/(arm+'_CLONE_SCORES.csv.gz'),
            'barcode_lineage',cid
        )[PROGS].astype(float)

        finite = np.isfinite(ce.to_numpy())
        ok = finite.all(1)

        need(
            (ok | (~finite).all(1)).all(),
            'Partially missing endpoint clone'
        )
        need(
            np.array_equal(
                ok,
                np.asarray(D['endpoints'])[:,ai].astype(bool)
            ),
            'Recovered clone identities differ: '+arm
        )

        cez = (ce.to_numpy()-mu)/sd
        pre,post = [],[]

        for k,name in enumerate(GROUPS):
            keep = ok & (g == k)
            n = int(keep.sum())

            need(
                int(
                    support.loc[(arm,name),'n_clones']
                ) == n,
                'Endpoint support differs'
            )

            pre.append(
                cbz[keep].mean(0)
                if n >= 5 else np.full(6,np.nan)
            )
            post.append(
                cez[keep].mean(0)
                if n >= 5 else np.full(6,np.nan)
            )

            if n >= 5:
                expected = (
                    saved_groups.loc[(arm,name)]
                    .loc[PROGS]
                )

                need(
                    np.allclose(
                        post[-1],
                        expected.endpoint_mean_z,
                        atol=1e-7,rtol=0
                    )
                    and np.allclose(
                        pre[-1],
                        expected.paired_baseline_mean_z,
                        atol=1e-7,rtol=0
                    ),
                    'Frozen endpoint group summary differs'
                )

        for k in range(1,4):
            before = pre[k]-pre[0]
            after = post[k]-post[0]

            fmat[ai,0,:,k-1] = before
            fmat[ai,1,:,k-1] = after
            fmat[ai,2,:,k-1] = after-before

            need(
                np.allclose(
                    after,
                    oldf[ai,:,k-1],
                    atol=1e-7,rtol=0,
                    equal_nan=True
                ),
                'v21 endpoint contrast not reproduced'
            )

            for stage_i,stage in enumerate(
                ['Pre','Post','Delta']
            ):
                for j,program in enumerate(PROGS):
                    frecords.append(dict(
                        arm=arm,
                        stage=stage,
                        group=GROUPS[k],
                        program=program,
                        contrast_z=fmat[ai,stage_i,j,k-1],
                        n_clones=int(
                            support.loc[
                                (arm,GROUPS[k]),
                                'n_clones'
                            ]
                        ),
                        reference_n=int(
                            support.loc[
                                (arm,'Neither'),
                                'n_clones'
                            ]
                        )
                    ))

    mean,det,maudit = marker_profiles(
        work,S,hashes
    )

    crna = D['expr'].loc[cid,SIX].to_numpy(float)
    scale = np.std(crna,axis=0)

    need(
        np.isfinite(crna).all()
        and (scale > 0).all(),
        'Invalid clone RNA values'
    )

    rnaz = (crna-crna.mean(0))/scale

    need(
        np.array_equal(
            np.sort(T['order']),
            np.arange(816)
        ),
        'Invalid frozen clone order'
    )

    return dict(
        T=T,
        run=run,
        hashes=hashes,
        programme_z=bz,
        clone_z=cbz,
        marker_mean=mean,
        marker_det=det,
        marker_audit=maudit,
        rna_z=rnaz,
        fmat=fmat,
        f_table=pd.DataFrame(frecords),
        support=support.reset_index()
    )


class Page:
    def __init__(self):
        available = {
            f.name
            for f in font_manager.fontManager.ttflist
        }

        self.font = next(
            (
                n for n in [
                    'Arial','Helvetica',
                    'Liberation Sans','DejaVu Sans'
                ]
                if n in available
            ),
            'DejaVu Sans'
        )

        plt.rcParams.update({
            'font.family':self.font,
            'font.size':6.4,
            'axes.linewidth':.45,
            'axes.labelsize':6.4,
            'xtick.labelsize':5.7,
            'ytick.labelsize':5.7,
            'pdf.fonttype':42,
            'svg.fonttype':'none',
            'axes.unicode_minus':False,
            'text.color':INK,
            'axes.labelcolor':INK,
            'xtick.color':INK,
            'ytick.color':INK
        })

        self.fig = plt.figure(
            figsize=(W/25.4,H/25.4),
            facecolor='white'
        )

    def ax(self,x,y,w,h):
        a = self.fig.add_axes([
            x/W,1-(y+h)/H,w/W,h/H
        ])
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.tick_params(
            length=1.7,width=.45,pad=1.3
        )
        return a

    def text(self,x,y,s,size=6.2,**kw):
        return self.fig.text(
            x/W,1-y/H,s,
            va='top',fontsize=size,**kw
        )

    def title(self,key,s):
        x,y,_,_ = BOX[key]
        self.text(
            x,y,key,10,fontweight='bold'
        )
        self.text(
            x+4.5,y+.6,s,
            7.2,fontweight='bold'
        )


def clean(a):
    for sp in a.spines.values():
        sp.set_visible(False)
    a.tick_params(length=0)


def highlight_ticks(a, axis='x'):
    ticks = (
        a.get_xticklabels()
        if axis == 'x'
        else a.get_yticklabels()
    )

    for t in ticks:
        k = t.get_text()
        if (
            k.startswith('C')
            and k[1:].isdigit()
            and int(k[1:]) in FOCUS
        ):
            t.set_color(FOCUS[int(k[1:])])
            t.set_fontweight('bold')


def legend(
    p,x,y,w,
    indices=(0,1,2,3),
    size=5.8
):
    a = p.ax(x,y,w,3)
    a.axis('off')

    handles = [
        Line2D(
            [],[],
            marker='s',
            ls='',
            ms=3.7,
            mec='none',
            mfc=COL[k]
        )
        for k in indices
    ]

    a.legend(
        handles,
        [GNAMES[k] for k in indices],
        ncol=len(indices),
        loc='center',
        frameon=False,
        fontsize=size,
        handlelength=.7,
        handletextpad=.4,
        columnspacing=1.1,
        borderaxespad=0
    )


def draw(B,out,dpi):
    p = Page()
    T = B['T']
    S,D = T['S'],T['S']['D']

    lab = np.asarray(S['lab'])
    order = T['order']

    for key,title in zip(
        'abcdef',
        [
            'States','Programmes','Markers',
            'Clone programmes','Recovery',
            'Endpoint programmes'
        ]
    ):
        p.title(key,title)

    # a: original coordinates, aspect ratio and all cells retained.
    a = p.ax(3,10,39,34)
    xy = T['xy']
    other = ~np.isin(lab,[11,12,13])

    a.scatter(
        *xy[other].T,
        s=.55,c='#CDD8DE',
        alpha=.65,lw=0,
        rasterized=True
    )

    for k,col in FOCUS.items():
        a.scatter(
            *xy[lab == k].T,
            s=2.2,c=col,
            alpha=.9,lw=0,
            rasterized=True
        )

    a.set_aspect('equal',adjustable='box')
    a.set_xticks([])
    a.set_yticks([])
    clean(a)

    for x,k in [(6,11),(20,12),(34,13)]:
        p.text(
            x,47,'C'+str(k),
            6.1,color=FOCUS[k]
        )

    # b: all16 states with unchanged baseline normalization.
    b = p.ax(70,10,38,34)

    im = b.imshow(
        B['programme_z'],
        cmap=DIV,vmin=-2,vmax=2,
        aspect='auto',
        interpolation='nearest'
    )

    b.set_yticks(range(6))
    b.set_yticklabels(
        PLABEL,fontsize=5.5
    )
    b.set_xticks(range(16))
    b.set_xticklabels(
        ['C%d'%i for i in range(16)],
        rotation=90,fontsize=5.1
    )

    clean(b)
    highlight_ticks(b)

    for k,col in FOCUS.items():
        b.add_patch(Rectangle(
            (k-.49,-.49),
            .98,5.98,
            fill=False,
            ec=col,lw=.55
        ))

    cb = p.ax(109.6,10,1.0,34)
    p.fig.colorbar(
        im,cax=cb,ticks=[-2,0,2]
    )
    cb.tick_params(
        length=1,pad=.7,labelsize=5.0
    )
    p.text(109.1,7,'z',5.4)

    # c:18 measured genes x16 states.
    # Missing features are not replaced or treated as zero.
    c = p.ax(128,8.7,42,35.5)

    mm = B['marker_mean']
    dt = B['marker_det']
    relative = np.full_like(mm,np.nan)

    for j in range(len(GENES)):
        if np.isfinite(mm[:,j]).all():
            relative[:,j] = (
                mm[:,j]-mm[:,j].min()
            )/max(np.ptp(mm[:,j]),1e-12)
        else:
            c.axhspan(
                j-.5,j+.5,
                color='#E2E7EB',alpha=.7
            )
            c.text(
                7.5,j,'NA',
                fontsize=5,
                ha='center',va='center',
                color=MUTED
            )

    for k,col in FOCUS.items():
        c.axvspan(
            k-.46,k+.46,
            color=col,alpha=.09,zorder=0
        )

    rr,cc = np.indices(relative.T.shape)
    good = np.isfinite(relative.T.ravel())

    dots = c.scatter(
        cc.ravel()[good],
        rr.ravel()[good],
        s=16*dt.T.ravel()[good],
        c=relative.T.ravel()[good],
        cmap=BLUE,vmin=0,vmax=1,lw=0
    )

    c.set_xlim(-.6,15.6)
    c.set_ylim(len(GENES)-.5,-.5)
    c.set_yticks(range(len(GENES)))
    c.set_yticklabels(
        GENES,fontstyle='italic',fontsize=5.2
    )
    c.set_xticks(range(16))
    c.set_xticklabels(
        ['C%d'%k for k in range(16)],
        rotation=90,fontsize=5.1
    )

    clean(c)
    highlight_ticks(c)

    for row in [3.5,9.5,13.5,16.5]:
        c.axhline(
            row,color='#DDE6EB',
            lw=.4,zorder=0
        )

    cb = p.ax(173,9,1.2,15)
    p.fig.colorbar(
        dots,cax=cb,ticks=[0,1]
    )
    cb.tick_params(
        length=1,labelsize=5.0,pad=.8
    )
    p.text(171.7,6,'Expr.',5.0)

    lg = p.ax(172,29,6,13)
    lg.set_xlim(0,1)
    lg.set_ylim(0,1)
    lg.axis('off')

    for y,v in zip(
        [.85,.50,.15],
        [.25,.5,1.]
    ):
        lg.scatter(
            .12,y,s=16*v,
            c=COL[3],lw=0
        )
        lg.text(
            .4,y,str(int(v*100)),
            fontsize=4.8,va='center'
        )

    p.text(172,44,'%',5.0)

    # d: compact explicit legend, not position-matched group headings.
    legend(p,79,53.6,98,size=5.7)

    g = np.asarray(S['group'])[order]
    cuts = np.cumsum(
        np.bincount(g,minlength=4)
    )[:-1]

    def track(
        y,h,mat,cmap,lo,hi,labels
    ):
        ax = p.ax(26,y,145,h)
        ob = ax.imshow(
            mat,aspect='auto',
            cmap=cmap,vmin=lo,vmax=hi,
            interpolation='nearest',
            rasterized=True
        )

        ax.set_xticks([])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(
            labels,fontsize=5.35
        )
        clean(ax)

        for cut in cuts:
            ax.axvline(
                cut-.5,
                color='white',lw=.55
            )

        return ax,ob

    track(
        60.3,1.7,
        g[None,:],
        colors.ListedColormap(COL),
        0,3,[]
    )

    frac = np.asarray(D['fraction'])[order]
    comp = np.column_stack([
        frac[:,11],
        frac[:,12],
        frac[:,13],
        1-frac[:,[11,12,13]].sum(1)
    ]).T

    ax,ob = track(
        63.5,8.4,
        comp,BLUE,0,1,
        ['C11','C12','C13','Other']
    )
    highlight_ticks(ax,'y')

    cb = p.ax(174,63.5,1.1,8.4)
    p.fig.colorbar(
        ob,cax=cb,ticks=[0,1]
    )
    cb.tick_params(
        length=1,pad=1,labelsize=5
    )

    ax,ob = track(
        73.4,12.6,
        B['clone_z'][order].T,
        DIV,-2,2,PLABEL
    )

    cb = p.ax(174,73.8,1.1,11.5)
    p.fig.colorbar(
        ob,cax=cb,ticks=[-2,0,2]
    )
    cb.tick_params(
        length=1,pad=1,labelsize=5
    )

    ax,ob = track(
        87.5,12.6,
        B['rna_z'][order].T,
        DIV,-2,2,SIX
    )

    for tick in ax.get_yticklabels():
        tick.set_fontstyle('italic')

    cb = p.ax(174,88,1.1,11.5)
    p.fig.colorbar(
        ob,cax=cb,ticks=[-2,0,2]
    )
    cb.tick_params(
        length=1,pad=1,labelsize=5
    )

    track(
        101.6,12,
        np.asarray(D['endpoints'])[order].T,
        colors.ListedColormap([
            '#EEF3F6',COL[3]
        ]),
        0,1,SHORT
    )

    for y,label in [
        (65.2,'State'),
        (76.5,'Programme z'),
        (90.6,'RNA z'),
        (103.4,'Recovery')
    ]:
        p.text(
            3,y,label,
            5.8,rotation=90
        )

    # e: retain all21 original estimates.
    e = p.ax(24,130,50,26)

    for k in range(1,4):
        for j,metric in enumerate(METRICS):
            r = T['effects'].loc[
                (GROUPS[k],metric)
            ]
            y = j+(k-2)*.23

            e.plot(
                [
                    r.bootstrap_low_pp,
                    r.bootstrap_high_pp
                ],
                [y,y],
                c=COL[k],lw=.85
            )
            e.scatter(
                r.difference_pp,y,
                s=10,c=COL[k],
                lw=0,zorder=3
            )

    e.axvline(
        0,c='#8CA4B1',
        ls='--',lw=.55
    )
    e.axhline(
        5.5,c='#D5E0E5',lw=.45
    )
    e.set_ylim(6.6,-.6)

    low = min(
        -10,
        float(T['effects'].bootstrap_low_pp.min())-3
    )
    high = max(
        55,
        float(T['effects'].bootstrap_high_pp.max())+3
    )

    e.set_xlim(low,high)
    e.set_xticks([
        x for x in [-25,0,25,50]
        if low <= x <= high
    ])
    e.set_yticks(range(7))
    e.set_yticklabels(
        SHORT+['MAPK contrast'],
        fontsize=5.8
    )
    e.tick_params(axis='y',length=0)
    e.spines['left'].set_visible(False)
    e.set_xlabel(
        'Recovery difference (pp)',
        labelpad=2
    )

    legend(
        p,22,123,54,
        indices=(1,2,3),
        size=5.4
    )

    # f: same recovered-clone subsets in Pre/Post.
    # Each stage is compared against Neither.
    # Delta is descriptive, not a causal treatment effect.
    last = None

    for ai,(x,title) in enumerate([
        (108,'Dab'),
        (142,'Tram')
    ]):
        mat = np.concatenate([
            B['fmat'][ai,s]
            for s in range(3)
        ],axis=1)

        f = p.ax(x,133,29.5,23.8)

        last = f.imshow(
            np.ma.masked_invalid(mat),
            aspect='auto',
            cmap=DIV,
            vmin=-1.5,vmax=1.5,
            interpolation='nearest'
        )

        f.set_yticks(range(6))
        f.set_yticklabels(
            PLABEL if ai == 0 else [],
            fontsize=5.5
        )
        f.set_xticks([])
        clean(f)

        for split in [2.5,5.5]:
            f.axvline(
                split,c='white',lw=1.2
            )

        f.set_xticks(
            np.arange(-.5,9,1),
            minor=True
        )
        f.set_yticks(
            np.arange(-.5,6,1),
            minor=True
        )
        f.grid(
            which='minor',
            c='white',lw=.35
        )
        f.tick_params(
            which='minor',length=0
        )

        p.text(
            x+14.75,124.7,title,
            6.5,ha='center',
            fontweight='bold'
        )

        for j,label in enumerate(
            ['Pre','Post','Δ']
        ):
            p.text(
                x+(j+.5)*29.5/3,
                129,label,
                5.7,ha='center'
            )

        strip = p.ax(
            x,157.5,29.5,1.45
        )
        strip.imshow(
            np.tile(np.arange(3),3)[None,:],
            aspect='auto',
            cmap=colors.ListedColormap(COL[1:]),
            vmin=0,vmax=2,
            interpolation='nearest'
        )
        clean(strip)
        strip.set_xticks([])
        strip.set_yticks([])

    cb = p.ax(174.2,133,1.3,23.8)
    p.fig.colorbar(
        last,cax=cb,
        ticks=[-1.5,0,1.5]
    )
    cb.tick_params(
        length=1,pad=.8,labelsize=5
    )
    p.text(173.2,129,'Δ z',5.3)

    # Compact colour key instead of18 repeated group labels.
    legend(
        p,108,160.6,63,
        indices=(1,2,3),
        size=5.2
    )

    # Renderer-based page-boundary check.
    p.fig.canvas.draw()
    ren = p.fig.canvas.get_renderer()
    canvas = p.fig.bbox
    outside = []

    for t in p.fig.findobj(matplotlib.text.Text):
        if (
            not t.get_visible()
            or not t.get_text().strip()
        ):
            continue

        bb = t.get_window_extent(ren)

        if (
            bb.x0 < canvas.x0-2
            or bb.x1 > canvas.x1+2
            or bb.y0 < canvas.y0-2
            or bb.y1 > canvas.y1+2
        ):
            outside.append(t.get_text())

    need(
        not outside,
        'Text outside page: '+repr(outside)
    )

    for ext in ['png','pdf','svg']:
        p.fig.savefig(
            out/('Figure8_v22_DENSE.'+ext),
            dpi=dpi,
            facecolor='white'
        )

    (out/'panels').mkdir()

    for k,(x,y,w,h) in BOX.items():
        p.fig.savefig(
            out/'panels'/('Figure8'+k+'.pdf'),
            dpi=dpi,
            pad_inches=0,
            bbox_inches=Bbox.from_bounds(
                x/25.4,
                (H-y-h)/25.4,
                w/25.4,
                h/25.4
            )
        )

    dump(
        out/'LAYOUT_QA.json',
        dict(
            page_mm=[W,H],
            font=p.font,
            text_outside_page=outside,
            real_image_review='pending',
            programme_heatmap=[6,16],
            marker_dotplot=[18,16],
            endpoint_panel=[6,18],
            programme_colour_limits=[-2,2],
            endpoint_colour_limits=[-1.5,1.5]
        )
    )

    plt.close(p.fig)


def export(B,out):
    td = out/'source_data'
    td.mkdir()

    T = B['T']
    S,D = T['S'],T['S']['D']
    order = T['order']

    pd.DataFrame(
        B['programme_z'],
        index=PROGS,
        columns=['C%d'%i for i in range(16)]
    ).to_csv(
        td/'B_all16_programme_z.csv'
    )

    B['marker_audit'].to_csv(
        td/'C_marker_presence.csv',
        index=False
    )

    pd.DataFrame([
        dict(
            state=k,
            gene=name,
            mean_logCP10K=B['marker_mean'][k,j],
            detection_fraction=B['marker_det'][k,j]
        )
        for k in range(16)
        for j,name in enumerate(GENES)
    ]).to_csv(
        td/'C_18_marker_profiles.csv',
        index=False
    )

    cl = pd.DataFrame(dict(
        plot_column=np.arange(816),
        barcode_lineage=(
            D['clones'].index.astype(str)
            .to_numpy()[order]
        ),
        group=[
            GROUPS[k]
            for k in np.asarray(S['group'])[order]
        ],
        baseline_cells=np.asarray(S['sizes'])[order]
    ))

    for k in range(16):
        cl['frac_C%d'%k] = (
            np.asarray(D['fraction'])[order,k]
        )

    for j,name in enumerate(PROGS):
        cl['programme_'+name+'_z'] = (
            B['clone_z'][order,j]
        )

    for j,name in enumerate(SIX):
        cl['RNA_'+name+'_z'] = (
            B['rna_z'][order,j]
        )

    for j,arm in enumerate(ARMS):
        cl['recovered_'+arm] = (
            np.asarray(D['endpoints'])[order,j]
        )

    cl.to_csv(
        td/'D_aligned_clones.csv.gz',
        index=False
    )

    T['effects'].to_csv(
        td/'E_unchanged_effects.csv'
    )
    B['f_table'].to_csv(
        td/'F_same_recovered_clones.csv',
        index=False
    )
    B['support'].to_csv(
        td/'F_support.csv',
        index=False
    )

    coords = pd.DataFrame(
        T['xy'],columns=['x','y']
    )
    coords.insert(
        0,'model_id',
        D['pred'].model_id.to_numpy()
    )
    coords['cluster'] = S['lab']
    coords['is_rare_pred'] = np.asarray(
        S['rare'],int
    )

    coords.to_csv(
        td/'A_frozen_coordinates.csv.gz',
        index=False
    )

    S['gains'].to_csv(
        td/'SUPP_unchanged_CV.csv',
        index=False
    )

    shutil.copy2(
        B['run']/'GENE_SETS.json',
        out/'GENE_SETS_UNCHANGED.json'
    )

    for file in [
        'FOCUS_PROGRAMMES_AND_MARKER_EXCLUSION.csv',
        'PROGRAMME_QC_CORRELATIONS.csv',
        'GENE_COVERAGE.csv'
    ]:
        p = B['run']/'source_data'/file
        if p.is_file():
            shutil.copy2(
                p,td/('SUPP_'+file)
            )


NOTES = '''Figure8 v22. Frozen v21 score-based figure expansion, no programme rescoring.

a, The original v19 RNA coordinates, cell set, cluster IDs and T5 calls are unchanged. No coordinates are stretched or refitted.

b, Six fixed gene-set scores across all16 states, using the same all-baseline-cell mean/SD as v21; colour saturation at z=+-2. Display names are Melanocytic (melanocyte differentiation), Adhesion (integrin cell-surface interactions), Autophagy, Lysosome biogenesis (lysosome-vesicle biogenesis), UPR (unfolded-protein response), and Respiration (respiratory electron transport). Definitions/membership are copied unchanged from v21. Scores do not measure functional flux or causal pathway activation.

c, Eighteen fixed measured genes across all16 states. Original10 markers are retained; eight additional genes belong to the already frozen programme sets (KIT, TYRP1, ATG5, MAP1LC3B, HSPA5, XBP1, DDIT3, NDUFS1), chosen before this run without endpoint-driven selection. Duplicate gene-symbol features are summed before log1p CP10K. Missing features are NA, not zero, not replaced. Mean-expression colour is min-max scaled within each gene across states. Area denotes detection fraction. Additional gene views are descriptive, not independent validation of the programme scores.

d, All816 clones in the EXACT v20 order, never re-sorted by outcome or new expression. Tracks show group; C11/C12/C13 fractions plus the sum of other13 states; the same six programme scores; six measured RNA markers; and six binary endpoint recoveries. All tracks share identical clone columns. Programme z uses the v21 baseline cell reference; RNA z is separately computed across clone-level mean logRNA per gene. Both z ranges are clipped at +-2 for display, with raw source values exported. These two z scales are not directly interchangeable. The legend at the top is a legend, not position-matched group headings. Sorted visual blocks are not independent evidence of clonal association.

e, All21 original endpoint/contrast estimates and pointwise95% bootstrap intervals are unchanged. Comparison is baseline-size-stratified vs Neither, not causal treatment effects. MAPK contrast is the original Dab/Tram-minus-other-exposures contrast, not another treatment.

f, Two drug-specific panels. In each panel only clones actually recovered at THAT endpoint are included. Each clone is weighted equally. Pre and Post each compare the target group's mean programme against recovered Neither clones at the same stage, in the same fixed baseline SD units. The SAME recovered clones enter Pre and Post for each group. Delta is Post minus Pre of these between-group contrasts: a descriptive differential change, not a causal difference-in-differences estimator and not tracking the same sequenced cell over time. Each of Pre/Post/Delta has three columns in the order C11 only, C12 only, Both, identified by the colour strip. All108 entries share the previous +-1.5 colour range. Groups or reference with fewer than5 recovered clones are masked; unrecovered clones are never filled with zero. Exact group support and unclipped values are exported. This is survivor-conditioned clone-linked description, not a validated transition, synergy or resistance mechanism. Pre therefore differs between Dab and Tram even though all baseline expression was obtained before treatment: recovered clone subsets differ.

C11 only means presence of C11 and absence of C12, not pure C11 clones. Both refers to separate baseline states within a barcode-defined clone, not double-positive cells. Technical libraries and treatment conditions are not independent biological replicates. Original author-output parity remains untested; independent R/Python formula parity is unchanged. v13 significance is excluded. Previous non-positive MAPK incremental CV gains are retained. No new p-values, model training, gene-set fitting or UMAP computation.
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--work',type=Path,default=WORK
    )
    ap.add_argument(
        '--dpi',type=int,default=600
    )
    args = ap.parse_args()

    need(
        200 <= args.dpi <= 1200,
        'DPI must be 200-1200'
    )

    print(
        '[1/3] Reusing v21 scores and endpoint clone profiles',
        flush=True
    )

    B = load(args.work)

    home = (
        args.work.resolve()
        /'analysis/figure8_dense_v22'
    )

    need(
        home.resolve().parent
        == (args.work.resolve()/'analysis').resolve(),
        'Unsafe output path'
    )

    home.mkdir(exist_ok=True)

    with (home/'.RUN_LOCK').open('a') as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        stage = Path(tempfile.mkdtemp(
            prefix='.pending_v22_',
            dir=home
        ))

        try:
            export(B,stage)

            print(
                '[2/3] Drawing expanded data panels',
                flush=True
            )

            draw(B,stage,args.dpi)

            # Verify that directly consumed inputs stayed unchanged.
            for path,h in B['hashes'].items():
                need(
                    sha(path) == h,
                    'Input changed during run: '+path
                )

            shutil.copy2(
                __file__,stage/'SOURCE_v22.py'
            )

            dump(
                stage/'INPUT_SHA256.json',
                B['hashes']
            )

            dump(
                stage/'UPSTREAM_SHA256.json',
                dict(
                    v20=B['T']['sources'],
                    v18=B['T']['S']['hashes']
                )
            )

            dump(
                stage/'ASSESSMENT.json',
                dict(
                    status='DENSE_LAYOUT_CANDIDATE',
                    frozen_v21=str(B['run']),
                    model_retrained=False,
                    embedding_recomputed=False,
                    programme_scores_recomputed=False,
                    additional_marker_genes=[
                        x for x in GENES
                        if x not in OLD
                    ],
                    new_summary=(
                        'Pre/Post/Delta contrasts among '
                        'the same recovered clones; descriptive only'
                    ),
                    new_pvalues=False,
                    recovery_effects_changed=False,
                    v13_significance_used=False,
                    author_original_output_parity=False,
                    baseline_cells=7226,
                    repeated_clones=816,
                    missing_additional_markers=(
                        B['marker_audit'].loc[
                            B['marker_audit'].status.eq('missing'),
                            'gene'
                        ].tolist()
                    )
                )
            )

            (
                stage/'FIGURE_LEGEND.txt'
            ).write_text(
                NOTES,encoding='utf-8'
            )

            dump(
                stage/'OUTPUT_SHA256.json',
                {
                    str(p.relative_to(stage)):sha(p)
                    for p in sorted(stage.rglob('*'))
                    if p.is_file()
                }
            )

            final = home/(
                'run_'
                +datetime.now().strftime('%Y%m%d_%H%M%S')
                +'_'+str(os.getpid())
            )

            need(
                not final.exists(),
                'Output already exists'
            )
            stage.rename(final)

            tmp = home/(
                '.latest_'+str(os.getpid())
            )
            tmp.write_text(str(final)+'\n')

            os.replace(
                tmp,home/'LATEST.txt'
            )

            print(
                '[3/3] DONE '+str(final),
                flush=True
            )
            print(
                '[FIGURE] '
                +str(final/'Figure8_v22_DENSE.png')
            )

        except Exception:
            print(
                '[INCOMPLETE] '+str(stage),
                flush=True
            )
            raise


if __name__ == '__main__':
    main()

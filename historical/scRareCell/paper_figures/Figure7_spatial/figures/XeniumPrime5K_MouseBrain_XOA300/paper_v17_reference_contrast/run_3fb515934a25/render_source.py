#!/usr/bin/env python3
"""Data-derived compact Figure 7.
Reuse completed v15/v13; add a paired near-minus-far description.
No generated scientific images, model fitting or invented enrichment.
"""
import argparse, fcntl, hashlib, importlib.util, json, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

DEFAULT='/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial'
DS='XeniumPrime5K_MouseBrain_XOA300'
CC={25:'#C49A37',27:'#8451A1'}
SHORT=['Glut','GABA/IMN','Astro','Epen-rel.','CHOR','Oligo/OPC','Vasc./VLMC','Immune/other','Uncertain']
INK='#24343E'
HEAT=colors.LinearSegmentedColormap.from_list(
    'rowz',['#176B8E','#54B7C7','#EEF5EF','#F4E89C','#E8BB58']
)
SIM=colors.LinearSegmentedColormap.from_list(
    'raw_r',['#F2F6F7','#B4D6DC','#5EACBF','#176B8E','#09435C']
)
DIFF=colors.LinearSegmentedColormap.from_list(
    'pp',['#176B8E','#F7F7F4','#C35F4D']
)
POLICY=dict(
    version='paper_v16',figure_mm=[180,220],primary_seed=42,
    selection='Post-hoc selected seed42 and C25/C27; no typical-seed claim',
    reference='Allen computational annotation, not experimental ground truth',
    preserved='v15 genes, raw Pearson coefficients, row-z values, orders, ROIs, cell membership and RNA scaling',
    palettes='Display palettes only; cluster IDs and category grouping never relabelled',
    near='0<=distance<=50um excluding centre',
    far='100<distance<=200um',
    paired='Same target centres with nonempty eligible external neighbours in BOTH bands',
    exclusions='Original v13: self, same predicted cluster, and supported same reference subclass excluded',
    uncertainty='Kept in each denominator; also report q=0 and q=0.8',
    effect='Equal-centre mean(near category fraction - far category fraction)*100 percentage points',
    inference='Within-section descriptive contrast; no random-null enrichment, no p-values or independent replicate claim',
    spatial_edges='No tissue-mask edge correction; matched-centre coverage saved',
    correlation_scale='Original r unchanged; main colorbar min of observed off-diagonal r to1; full[-1,1] plot also saved',
    no_model_run=True,no_new_mapping=True,no_RNA_imputation=True
)


def need(ok,msg):
    if not bool(ok):
        raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def canon(x):
    return json.loads(json.dumps(x,sort_keys=True,allow_nan=False))

def dump(p,x):
    Path(p).write_text(
        json.dumps(canon(x),indent=2,ensure_ascii=False),
        encoding='utf8'
    )

def verify(folder):
    mf=load(folder/'MANIFEST.json')
    for name,h in mf['outputs'].items():
        p=(folder/name).resolve()
        need(
            folder.resolve() in p.parents
            and p.is_file() and sha(p)==h,
            'Changed source: '+str(p)
        )
    return mf



def open_sources(root):
    """Pin the adopted v15/v13 snapshots instead of following LATEST."""
    old = Path(PINNED_V15).resolve()
    source = Path(PINNED_V13).resolve()

    need(
        root.resolve() in old.parents
        and root.resolve() in source.parents,
        'Pinned sources are outside Figure7_spatial'
    )
    mf = verify(old)
    sm = verify(source)

    def module(path,name):
        spec = importlib.util.spec_from_file_location(name,path)
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj

    v = module(old/'render_source.py','pinned_v15')
    u = module(source/'render_source.py','pinned_v13')

    need(
        str(source)==mf['settings']['source']
        and sha(source/'MANIFEST.json')
            ==mf['settings']['v13_manifest_sha256'],
        'The pinned v15/v13 snapshots do not match'
    )

    d = u.read_data(root)
    for p,h in d['inputs'].items():
        need(
            sm['settings']['inputs'].get(p)==h,
            'Changed frozen input: '+p
        )

    display = pd.read_csv(
        source/'ALL_CELL_DISPLAY.csv.gz',
        dtype={'model_id':str,'source_cell_id':str}
    )
    need(
        display.model_id.is_unique
        and set(display.model_id)==set(d['m'].model_id),
        'Display IDs differ'
    )
    display = display.set_index('model_id').loc[d['m'].model_id]

    need(
        display.source_cell_id.tolist()==d['m'].source_cell_id.tolist(),
        'Display barcodes differ'
    )
    need(
        np.array_equal(display.cluster42.to_numpy(),d['labels'][42]),
        'Frozen clusters changed'
    )
    need(
        np.allclose(
            display[['x_centroid','y_centroid']],
            d['xy'],rtol=0,atol=1e-7
        ),
        'Frozen coordinates changed'
    )

    groups = np.asarray(
        [u.DMAP[x] for x in display.reference_group_q08],str
    )
    regions = {}
    for r in load(source/'ROI_GEOMETRY.json'):
        ctr = np.asarray(r['centre_um'],float)
        regions[int(r['cluster'])] = dict(
            centre=ctr,lo=ctr-300,hi=ctr+300
        )

    need(set(regions)=={25,27},'Frozen ROIs changed')
    pol,pa = u.polygons(d,regions)
    return old,mf,source,v,u,d,groups,regions,pol,pa



def paired_neighbour_analysis(raw,cats,display,expected):
    """Combine counts within bands BEFORE normalizing."""
    keys=['cluster','model_id','q','inner_um','outer_um']
    need(not raw.duplicated(keys).any(),'Duplicate centre-annulus records')

    allnum=raw[cats+['n_external']].to_numpy(float)
    need(
        np.isfinite(allnum).all()
        and (allnum>=0).all()
        and (allnum==np.floor(allnum)).all(),
        'Invalid neighbour counts'
    )
    need(
        np.array_equal(
            raw[cats].sum(axis=1).to_numpy(),
            raw.n_external.to_numpy()
        ),
        'Neighbour categories do not sum to denominator'
    )

    paired=[]; effects=[]; coverage=[]

    for cutoff in [0.,.8]:
        q=raw[np.isclose(raw.q,cutoff)]
        need(len(q)>0,'Missing fixed reference-support screen')

        for c,n in expected.items():
            t=q[q.cluster==c]
            ids=pd.Index(sorted(t.model_id.unique()),name='model_id')
            need(len(ids)==n,'Target centre count changed')

            bands={}
            for name,lo,hi in [
                ('near',[0,25],[25,50]),
                ('far',[100,150],[150,200])
            ]:
                part=t[t.inner_um.isin(lo)&t.outer_um.isin(hi)]

                need(
                    set(zip(part.inner_um,part.outer_um))
                    ==set(zip(lo,hi)),
                    'Wrong distance bands'
                )
                need(
                    part.groupby('model_id').size()
                    .reindex(ids,fill_value=0).eq(2).all(),
                    'Incomplete paired annuli'
                )
                bands[name]=part.groupby('model_id')[
                    cats+['n_external']
                ].sum().reindex(ids)

            near,far=bands['near'],bands['far']
            good=(near.n_external>0)&(far.n_external>0)

            coverage.append(dict(
                cluster=int(c),q=cutoff,all_centres=n,
                paired_centres=int(good.sum()),
                missing_near=int((near.n_external==0).sum()),
                missing_far=int((far.n_external==0).sum())
            ))

            for name,members in display.items():
                a=near[members].sum(axis=1).div(
                    near.n_external.replace(0,np.nan)
                )
                b=far[members].sum(axis=1).div(
                    far.n_external.replace(0,np.nan)
                )
                delta=100*(a-b)

                effects.append(dict(
                    cluster=int(c),q=cutoff,category=name,
                    n_paired=int(good.sum()),
                    near_percent=(
                        float(100*a[good].mean()) if good.any() else np.nan
                    ),
                    far_percent=(
                        float(100*b[good].mean()) if good.any() else np.nan
                    ),
                    delta_pp=(
                        float(delta[good].mean()) if good.any() else np.nan
                    )
                ))

                paired.extend(dict(
                    cluster=int(c),q=cutoff,model_id=str(i),category=name,
                    near_n=int(near.loc[i,'n_external']),
                    far_n=int(far.loc[i,'n_external']),
                    near_fraction=float(a[i]),far_fraction=float(b[i]),
                    delta_pp=float(delta[i])
                ) for i in ids[good])

    ef=pd.DataFrame(effects)

    for _,t in ef[ef.n_paired>0].groupby(['cluster','q']):
        need(
            np.isclose(t.near_percent.sum(),100)
            and np.isclose(t.far_percent.sum(),100)
            and np.isclose(t.delta_pp.sum(),0),
            'Paired fractions failed conservation'
        )

    return (
        ef,
        pd.DataFrame(paired,columns=[
            'cluster','q','model_id','category','near_n','far_n',
            'near_fraction','far_fraction','delta_pp'
        ]),
        pd.DataFrame(coverage)
    )


class Page:
    def __init__(self):
        self.fig=plt.figure(
            figsize=(180/25.4,220/25.4),facecolor='white'
        )

    def ax(self,x,y,w,h):
        need(
            min(x,y)>=0 and x+w<=180 and y+h<=220,
            'Axis outside page'
        )
        return self.fig.add_axes([
            x/180,1-(y+h)/220,w/180,h/220
        ])

    def txt(self,x,y,s,**kw):
        opt=dict(ha='left',va='top',fontsize=5.7,color=INK)
        opt.update(kw)
        return self.fig.text(x/180,1-y/220,s,**opt)

    def tag(self,x,y,s):
        self.txt(x,y,s,fontsize=8.8,fontweight='bold')

    def head(self,x,y,w,s):
        a=self.ax(x,y,w,3.2)
        a.set_facecolor('#EDF0F1')
        a.set_xticks([]); a.set_yticks([])
        for z in a.spines.values():
            z.set_visible(False)
        a.text(
            .5,.5,s,transform=a.transAxes,
            ha='center',va='center',color=INK,fontsize=6.3
        )

    def bar(self,x,y,h,cmap,lo,hi,ticks,title,labels=None):
        a=self.ax(x,y,1.5,h)
        cb=self.fig.colorbar(
            plt.cm.ScalarMappable(
                norm=colors.Normalize(lo,hi),cmap=cmap
            ),
            cax=a,ticks=ticks
        )
        if labels is not None:
            cb.set_ticklabels(labels)
        a.tick_params(length=1,width=.35,pad=1,labelsize=5.2)
        cb.outline.set_linewidth(.4)
        a.set_title(title,fontsize=5.6,pad=3,color=INK)
        return a


def cluster_colour(c):
    if int(c) in CC:
        return CC[int(c)]
    palette=(
        list(plt.get_cmap('tab20').colors)
        +list(plt.get_cmap('tab20b').colors)
    )
    return palette[int(c)%len(palette)]


def frame(a,lo,hi,scale):
    a.set_xlim(lo[0],hi[0])
    a.set_ylim(hi[1],lo[1])
    a.set_aspect('equal')
    a.axis('off')
    xx=lo[0]+.06*(hi[0]-lo[0])
    yy=hi[1]-.06*(hi[1]-lo[1])
    a.plot([xx,xx+scale],[yy,yy],c=INK,lw=.65)
    a.text(
        xx+scale/2,yy-.02*(hi[1]-lo[1]),f'{scale} µm',
        ha='center',va='bottom',fontsize=5
    )


def tree(a,link,left=False):
    dendrogram(
        link,orientation='left' if left else 'top',
        ax=a,no_labels=True,color_threshold=0,
        above_threshold_color='#58666C'
    )
    if left:
        a.invert_yaxis()
    for p in a.collections:
        p.set_linewidth(.4)
    a.axis('off')


def draw_tracks(P,hist,d):
    labels=sorted(set(d['labels'][42]))

    for k,(gene,target) in enumerate([('Nr4a2',25),('Folr1',27)]):
        x=8+41*k
        P.head(x,54,35,gene+' RNA')
        a=P.ax(x,59,35,45)
        t=hist[hist.gene==gene]

        mass=t.pivot(
            index='cluster',columns='left',values='positive_mass'
        ).reindex(index=labels)

        bins=t[['left','right']].drop_duplicates().sort_values('left')
        need(
            len(bins)==64 and np.isfinite(mass).all().all(),
            'Incomplete recorded RNA histogram'
        )
        ed=np.r_[bins.left.to_numpy(),bins.right.iloc[-1]]
        upper=float(ed[-1])
        peak=float(mass.to_numpy().max())
        need(peak>0,'The recorded marker has no positive expression')

        for row,c in enumerate(labels):
            vals=mass.loc[c].to_numpy()
            det=float(t.loc[t.cluster==c,'detection'].iloc[0])
            y=len(labels)-1-row
            need(
                np.isclose(vals.sum(),det),
                'Histogram mass no longer equals detection'
            )

            a.axhline(y,c='#CED6DC',lw=.27)
            a.stairs(
                y+.8*vals/peak,ed,baseline=y,
                fill=True,color=cluster_colour(c),lw=.25
            )
            a.scatter(
                [upper*1.055],[y+.4],
                s=8*det,c=[cluster_colour(c)],lw=0
            )
            a.add_patch(Rectangle(
                (upper*1.10,y),upper*.2,.98,
                fc='#F2F4F4',ec='#BCC7CD',lw=.25
            ))
            a.text(
                upper*1.2,y+.47,'C'+str(c),
                ha='center',va='center',fontsize=4.5,
                color=CC.get(c,INK)
            )

            if c==target:
                a.add_patch(Rectangle(
                    (0,y),upper*1.3,.98,
                    fill=False,ec=CC[c],lw=.7
                ))

        a.set(xlim=(0,upper*1.31),ylim=(-.05,len(labels)))
        a.set_yticks([])
        a.set_xticks([0,upper/2,upper])
        a.set_xticklabels(
            ['0',f'{upper/2:.1f}',f'{upper:.1f}'],
            fontsize=5
        )
        a.tick_params(length=1.2,pad=1,width=.4)
        for sp in a.spines.values():
            sp.set_linewidth(.4)
            sp.set_color('#B3C0C7')

        P.txt(x+8,108,'log RNA',fontsize=5.3)

    P.txt(8,112,'Dot size: detection fraction',fontsize=5.2)


def draw_program(P,pr,x,c):
    P.head(
        x,120,81,
        f'C{c}-associated RNA ({len(pr["genes"])} genes)'
    )
    tree(P.ax(x+6,125,65,4.5),pr['col_link'])
    tree(P.ax(x,132,4.8,31.5),pr['row_link'],True)

    a=P.ax(x+6,130.1,65,1.3)
    a.imshow(
        np.asarray([
            colors.to_rgb(cluster_colour(k))
            for k in pr['clusters']
        ])[None],
        aspect='auto'
    )
    a.axis('off')

    a=P.ax(x+6,132,65,31.5)
    a.imshow(
        pr['values'],cmap=HEAT,vmin=-2.5,vmax=2.5,
        aspect='auto',interpolation='nearest',rasterized=True
    )
    # Select ~14-15 evenly spaced genes from top (row 0) to bottom (row 59), prioritizing key markers without overlap
    must_genes = ['Nr4a2','Ntng2','Cadps2','Dner','Cpne4'] if c==25 else ['Folr1','Clic6','Kl','Igf2','Igfbp2']
    g_list = list(pr['genes'])
    chosen = []
    # First add must_genes if they are at least 4 rows apart
    for mg in must_genes:
        if mg in g_list:
            idx_m = g_list.index(mg)
            if all(abs(idx_m - prev) >= 4 for prev in chosen):
                chosen.append(idx_m)
    # Then fill the rest of the 0..59 range evenly every 4 rows
    for idx_g in range(1, len(g_list), 4):
        if all(abs(idx_g - prev) >= 4 for prev in chosen):
            chosen.append(idx_g)
    chosen.sort()
    a.set_yticks(chosen)
    a.set_yticklabels([g_list[i] for i in chosen], fontsize=3.9, fontstyle='italic')
    a.yaxis.tick_right()
    a.set_xticks(range(29))
    a.set_xticklabels([str(k) for k in pr['clusters']],fontsize=4.0,rotation=90)
    a.tick_params(axis='x',length=0,pad=1)
    a.tick_params(axis='y',length=1.2,pad=0.8,width=0.35,color='#556873')
    for tick_idx, lbl in zip(pr['clusters'], a.get_xticklabels()):
        if tick_idx in CC:
            lbl.set_color(CC[tick_idx])
            lbl.set_fontweight('bold')
    for idx_y, lbl_y in zip(chosen, a.get_yticklabels()):
        if g_list[idx_y] in must_genes:
            lbl_y.set_color(CC[c])
            lbl_y.set_fontweight('bold')
    for sp in a.spines.values():
        sp.set_linewidth(.35)

    j=list(pr['clusters']).index(c)
    a.add_patch(Rectangle(
        (j-.49,-.49),.98,len(pr['genes'])-.02,
        fc='none',ec=CC[c],lw=.8
    ))

    P.bar(x+80.2,137,22,HEAT,-2.5,2.5,[-2.5,0,2.5],'z')



def draw_panel_a_reference_contrast(P,u,d,groups,regions,out):
    """Reference highlights are independent of predicted membership."""
    xy = d['xy']
    lab = np.asarray(d['labels'][42])
    ref = d['ref']
    q = np.asarray(d['q'],float)
    groups = np.asarray(groups)

    need(len(ref)==len(xy)==len(lab)==len(q),
         'Panel a: row counts differ')
    need(
        ref.model_id.astype(str).tolist()
        == d['m'].model_id.astype(str).tolist(),
        'Panel a: reference/model IDs differ'
    )
    need(np.array_equal(groups=='Uncertain',q<.8),
         'Panel a: original uncertainty mask differs')

    ids = ref.subclass_id.astype(str).to_numpy()
    targets = {
        25:'CS20230722_SUBC_001',
        27:'CS20230722_SUBC_325'
    }
    shown = {
        c:(ids==sid)&(q>=.8)
        for c,sid in targets.items()
    }
    predicted = {c:lab==c for c in targets}
    focal = shown[25] | shown[27]

    # Local panel-a palette. Other panels retain their original palettes.
    palette = dict(u.DCOL)
    palette['Uncertain'] = '#C8CFD3'
    palette['CHOR'] = CC[27]

    counts = pd.DataFrame([
        dict(
            target=c,
            reference_subclass=sid,
            assigned_reference=int((ids==sid).sum()),
            shown_reference_q08=int(shown[c].sum()),
            predicted_cells=int(predicted[c].sum()),
            overlap_supported=int((shown[c]&predicted[c]).sum()),
            predicted_with_low_support=int(
                (predicted[c]&(q<.8)).sum()
            )
        )
        for c,sid in targets.items()
    ])
    counts.to_csv(out/'PANEL_A_TARGET_COUNTS.csv',index=False)

    pd.DataFrame({
        'reference_category':list(u.DISPLAY),
        'cells':[int((groups==g).sum()) for g in u.DISPLAY]
    }).to_csv(out/'PANEL_A_REFERENCE_COUNTS.csv',index=False)

    pd.DataFrame(dict(
        model_id=d['m'].model_id,
        reference_group_q08=groups,
        subclass_id=ids,
        subclass_q=q,
        cluster42=lab,
        reference_Car3_highlight=shown[25],
        reference_CHOR_highlight=shown[27]
    )).to_csv(out/'PANEL_A_CELL_DISPLAY.csv.gz',index=False)

    print(
        '\n[PANEL A] Uncertain:',
        int((q<.8).sum()),'/',len(q),
        f'({100*(q<.8).mean():.2f}%)',
        flush=True
    )
    print(counts.to_string(index=False),flush=True)

    P.tag(1,1,'a')
    P.tag(87,1,'b')

    for k,title in enumerate(['Mapped reference','CREST clusters']):
        x = 5+41*k
        P.head(x,3,38,title)
        a = P.ax(x,8,38,28)

        def dots(mask,colour,size,z):
            a.scatter(
                xy[mask,0],xy[mask,1],
                s=size,c=[colour],lw=0,
                alpha=1,zorder=z,rasterized=True
            )

        if k==0:
            # Draw uncertainty first, not on top of supported annotations.
            dots(groups=='Uncertain',palette['Uncertain'],.12,0)

            for name in u.DISPLAY:
                if name!='Uncertain':
                    dots(
                        (groups==name)&~focal,
                        palette[name],.24,1
                    )
            masks = shown
        else:
            for name in sorted(set(lab)):
                if int(name) not in targets:
                    dots(lab==name,cluster_colour(name),.24,1)
            masks = predicted

        for c in [25,27]:
            # Same focal size/colour on both maps, independently selected.
            dots(masks[c],CC[c],.65,3)
            a.add_patch(Rectangle(
                regions[c]['lo'],600,600,
                fc='none',ec=CC[c],lw=.7,zorder=5
            ))

        frame(a,xy.min(0)-40,xy.max(0)+40,1000)

    # Explicit focal-reference key.
    for c,x,name in [(25,5,'Car3 Glut'),(27,26,'CHOR')]:
        P.txt(x,36.6,'\u25a0',fontsize=5.4,color=CC[c])
        P.txt(
            x+1.9,36.7,name,
            fontsize=4.3,weight='bold',color=CC[c]
        )

    # Retain the nine-category key referenced by panel h.
    legend_names = [
        name.replace('Immune/other','Imm./other')
        for name in SHORT
    ]
    for j,(cat,name) in enumerate(zip(u.DISPLAY,legend_names)):
        xx = 4.5+13.9*(j%3)
        yy = 40+3.4*(j//3)
        P.txt(xx,yy,'\u25a0',fontsize=5.2,color=palette[cat])
        P.txt(xx+1.9,yy+.15,f'{j+1} {name}',fontsize=4.0)

    # Retain all 29 CREST cluster labels.
    for c in range(29):
        xx = 46+4.95*(c%8)
        yy = 38.6+2.85*(c//8)
        P.txt(
            xx,yy,'\u25a0',
            fontsize=5.2 if c in CC else 4.5,
            color=cluster_colour(c)
        )
        P.txt(
            xx+1.5,yy+.12,f'C{c}',
            fontsize=4.0 if c in CC else 3.7,
            color=CC.get(c,INK),
            weight='bold' if c in CC else 'normal'
        )

def render(old,v,u,d,groups,regions,pol,program,
           corr,link,order,flows,ef,cov,out,dpi):

    P=Page()
    xy=d['xy']
    lab=d['labels'][42]

    draw_panel_a_reference_contrast(P,u,d,groups,regions,out)

    for k,c in enumerate([25,27]):
        x=94+42*k
        r=regions[c]
        P.head(
            x,3,38,
            ('Car3 Glut' if c==25 else 'CHOR')+f' (C{c})'
        )
        a=P.ax(x,8,38,38)

        vp,ii=pol['cell_boundaries']
        a.add_collection(PolyCollection(
            vp,
            facecolors=[
                CC[c] if lab[i]==c else u.DCOL[groups[i]]
                for i in ii
            ],
            edgecolors='#9AAEB7',
            linewidths=.18,rasterized=True
        ))

        vp,ii=pol['nucleus_boundaries']
        a.add_collection(PolyCollection(
            vp,fc='none',ec='#375C6E',
            linewidths=.16,alpha=.65,rasterized=True
        ))

        frame(a,r['lo'],r['hi'],100)
        n=int((
            (lab==c)
            &np.all((xy>=r['lo'])&(xy<=r['hi']),axis=1)
        ).sum())
        P.txt(x+12,47,f'{n}/{(lab==c).sum()} in view',fontsize=5.2)

    # c/d. Frozen RNA values and histograms.
    P.tag(1,52,'c')
    draw_tracks(
        P,pd.read_csv(old/'POSITIVE_RNA_HISTOGRAMS.csv.gz'),d
    )
    P.tag(89,52,'d')
    limits=[]

    for row,c in enumerate([25,27]):
        r=regions[c]
        ix=np.flatnonzero(
            np.all((xy>=r['lo'])&(xy<=r['hi']),axis=1)
        )

        for j,g in enumerate(u.MARK[c]):
            x=95+j*26
            y=54+31*row
            P.head(x,y,24.5,g)
            a=P.ax(x,y+4,24.5,24.5)

            val=d['e'][:,d['genes'].index(g)]
            mx=max(float(np.quantile(val[val>0],.99)),.1)
            ind=ix[np.argsort(val[ix],kind='stable')]

            a.scatter(
                xy[ind,0],xy[ind,1],
                c=val[ind],cmap=u.RNA,
                vmin=0,vmax=mx,s=1.45,lw=0,rasterized=True
            )
            a.set_xlim(r['lo'][0],r['hi'][0])
            a.set_ylim(r['hi'][1],r['lo'][1])
            a.set_aspect('equal')
            a.axis('off')
            limits.append(dict(target=c,gene=g,vmin=0.,vmax=mx))

    P.bar(174,69,29,u.RNA,0,1,[0,1],'RNA',['Low','High'])
    pd.DataFrame(limits).to_csv(
        out/'RNA_DISPLAY_LIMITS.csv',index=False
    )

    # e/f. Same selected genes, numbers and order.
    P.tag(1,117,'e')
    P.tag(90,117,'f')
    draw_program(P,program[25],5,25)
    draw_program(P,program[27],94,27)

    # g. Original r, explicitly labelled observed-range colour scale.
    P.tag(1,171,'g')
    P.head(5,173,81,'RNA profile similarity')
    tree(P.ax(12,178,62,4),link)
    tree(P.ax(5,184,5,30),link,True)

    a=P.ax(12,184,62,30)
    minimum=float(corr[np.triu_indices(len(corr),1)].min())
    need(-1<=minimum<1,'Invalid Pearson range')

    a.imshow(
        corr,cmap=SIM,vmin=minimum,vmax=1,
        aspect='auto',interpolation='nearest'
    )
    xticks_all = list(range(len(order)))
    a.set_xticks(xticks_all)
    a.set_xticklabels(
        [str(order[i]) for i in xticks_all],
        fontsize=4.0,rotation=90
    )
    # For y-axis (height=30mm), space ticks by >=2 rows so labels never collide, prioritizing 25 and 27
    yticks_sel = []
    for f_c in [25, 27]:
        idx_f = list(order).index(f_c)
        yticks_sel.append(idx_f)
    for i in range(0, len(order), 2):
        if all(abs(i - prev) >= 2 for prev in yticks_sel):
            yticks_sel.append(i)
    yticks_sel.sort()
    a.set_yticks(yticks_sel)
    a.set_yticklabels(
        [f'C{order[i]}' for i in yticks_sel],
        fontsize=4.0
    )
    a.yaxis.tick_right()
    a.tick_params(axis='x',length=0,pad=1)
    a.tick_params(axis='y',length=1.0,pad=0.8,width=0.35,color='#556873')
    for tick_c, lbl_x in zip(order, a.get_xticklabels()):
        if tick_c in CC:
            lbl_x.set_color(CC[tick_c]); lbl_x.set_fontweight('bold')
    for idx_y, lbl_y in zip(yticks_sel, a.get_yticklabels()):
        if order[idx_y] in CC:
            lbl_y.set_color(CC[order[idx_y]]); lbl_y.set_fontweight('bold')

    for c in [25,27]:
        i=list(order).index(c)
        a.add_patch(Rectangle(
            (-.5,i-.5),29,1,
            fc='none',ec=CC[c],lw=.65
        ))
        a.add_patch(Rectangle(
            (i-.5,-.5),1,29,
            fc='none',ec=CC[c],lw=.65
        ))

    fmt='.3f' if 1-minimum<.1 else '.2f'
    P.bar(
        81.5,188,24,SIM,minimum,1,
        [minimum,(minimum+1)/2,1],
        'r',
        [format(minimum,fmt),format((minimum+1)/2,fmt),'1']
    )
    dump(out/'CORRELATION_DISPLAY.json',dict(
        statistic='unchanged raw Pearson r',
        main_min=minimum,main_max=1,
        full_range_also_saved=True
    ))

    # h. Original chord and proportions; genuine paired distance contrast.
    P.tag(90,171,'h')
    P.head(94,173,81,'External neighbours')

    a=P.ax(94,181,42,37)
    v.chord(a,flows,u.DCOL)

    sizes=np.r_[flows.sum(axis=1),flows.sum(axis=0)]
    lengths=(360-3*len(sizes))*sizes/sizes.sum()
    cursor=90.

    for j,length in enumerate(lengths):
        if j>=2 and length>0:
            angle=np.deg2rad(cursor+length/2)
            a.text(
                1.075*np.cos(angle),
                1.075*np.sin(angle),
                str(j-1),
                ha='center',va='center',fontsize=4.7
            )
        cursor+=length+3

    P.txt(144,179,'≤50 µm (%)',fontsize=5.5)
    a=P.ax(143,184,28,9)
    bottom=np.zeros(2)

    for name in u.DISPLAY:
        vals=flows[name].to_numpy(float)
        a.barh(
            [1,0],vals,left=bottom,
            color=u.DCOL[name],height=.65,
            edgecolor='#BAC5CC' if name=='Uncertain' else 'white',
            lw=.2,
            hatch='///' if name=='Uncertain' else None
        )
        bottom+=vals

    need(np.allclose(bottom,100),'Composition bars changed total')
    a.set(xlim=(0,100),ylim=(-.65,1.65))
    a.set_yticks([1,0])
    a.set_yticklabels(['C25','C27'],fontsize=5.2)
    a.set_xticks([0,50,100])
    a.tick_params(length=1,pad=1,labelsize=4.8)
    for s in ['top','right','left']:
        a.spines[s].set_visible(False)
    a.spines['bottom'].set_linewidth(.35)

    t=ef[np.isclose(ef.q,.8)].pivot(
        index='cluster',columns='category',values='delta_pp'
    ).reindex(index=[25,27],columns=list(u.DISPLAY))

    arr=t.to_numpy()
    values=arr[np.isfinite(arr)]
    lim=(
        max(5.,float(np.ceil(abs(values).max()/5)*5))
        if len(values) else 5.
    )
    cm=DIFF.copy()
    cm.set_bad('#D9DDE0')

    P.txt(143,199,'Near − far (pp)',fontsize=5.4)
    a=P.ax(143,203,28,10)
    a.imshow(
        np.ma.masked_invalid(arr),
        cmap=cm,vmin=-lim,vmax=lim,
        aspect='auto',interpolation='nearest'
    )
    a.set_xticks(range(9))
    a.set_xticklabels(range(1,10),fontsize=4.8)
    a.set_yticks([0,1])
    a.set_yticklabels(['C25','C27'],fontsize=5.2)
    a.tick_params(length=0,pad=1)
    for sp in a.spines.values():
        sp.set_linewidth(.3)

    P.bar(174,203,10,DIFF,-lim,lim,[-lim,0,lim],'')

    cv=cov[np.isclose(cov.q,.8)].set_index('cluster')
    P.txt(
        139,218,
        'Paired n: '+('/'.join(
            str(int(cv.loc[c,'paired_centres']))
            for c in [25,27]
        )),
        fontsize=4.9
    )
    dump(out/'NEAR_FAR_DISPLAY.json',dict(
        limit_pp=lim,
        colour='blue negative, red positive',
        not_random_enrichment=True
    ))

    for ext in ['png','pdf','svg']:
        P.fig.savefig(
            out/f'Figure7_paper_v17_reference_contrast.{ext}',
            dpi=dpi,facecolor='white'
        )
    plt.close(P.fig)

    # Preserve a full-scale correlation view as well.
    f,a=plt.subplots(figsize=(5,4.5))
    image=a.imshow(
        corr,cmap=DIFF,vmin=-1,vmax=1,
        interpolation='nearest'
    )
    a.set_xticks(range(len(order)))
    a.set_xticklabels(order,fontsize=5,rotation=90)
    a.set_yticks(range(len(order)))
    a.set_yticklabels(order,fontsize=5)
    a.set_title(
        'Unchanged cluster Pearson r | full scale',
        fontsize=9
    )
    f.colorbar(image,ax=a,label='r')
    f.tight_layout()
    f.savefig(out/'SUPP_correlation_full_scale.png',dpi=220)
    plt.close(f)


LEGEND='''Figure 7 | A selected single-run spatial case, not a typical-run or superiority claim.
Seed42/C25 and C27 were selected post hoc; results for all original seeds are retained.
Allen labels are computational reference annotations, not independent experimental truth.
(a,b) Original full-cell coordinates and the same 600um local windows; original measured
polygon/nuclear outlines, not registered histology or exact verified segmentation masks.
ROI membership counts remain displayed. Reference groups use the original q>=0.8 screen;
all unclear neighbours remain Uncertain. Category numbers1-9 are used again in panel h.
Cluster and reference colours are separate dictionaries; no labels were merged/reassigned.
(c) Same v15 positive-RNA histograms, each normalized by ALL cells in its cluster; no
smoothing and no spreading of zeros. Dot size encodes detection. One amplitude scale
per gene shared across all29 clusters. (d) Each dot is one cell centroid, NOT a molecule;
normalization and per-gene99th-positive-percentile colour limits unchanged; zero kept.
(e,f) Exactly the saved v15 selected genes, matrices and row/column ordering. Both are RNA;
not ATAC or independent molecular-validation datasets. Row-z values are only display
clipped at +/-2.5. Selected features are descriptive association, not model attribution.
(g) Raw5006-gene mean-profile Pearson coefficients UNCHANGED. Main colourbar explicitly
runs from the observed off-diagonal minimum to1. Full[-1,1] version is also saved; no
significance, gene-regulatory or spatial co-occurrence meaning is assigned to this r.
(h) Chord and bars: unchanged v15 equal-centre mean external-neighbour compositions at
<=50um. Grey/hatching keeps reference uncertainty. Ribbons are NOT signaling pathways.
New paired contrast: per centre sum0-25 and25-50um counts for the near band; sum100-150
and150-200um counts for the far band. Normalize counts within each band, then take
mean(near-far)*100 across the SAME centres with>=1 eligible external neighbour in BOTH
bands. This is percentage points, NOT log2FC or enrichment relative to random. Bar/chord
use all nonempty near centres; the distance contrast uses the paired subset; both
coverages are saved. A centre is excluded from its own neighbourhood. Other exclusions
remain those of v13: same predicted cluster and supported same reference subclass.
Uncertain neighbours remain in the denominator. q=0 andq=0.8 versions and per-centre
counts are exported. No p-values, independent cell-replicate claim, edge correction,
disease, communication or causal conclusion. No random-null experiment was run.
No model, reference mapping, ROI, original score or gene-selection rule was changed.
'''


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fig7',type=Path,default=Path(DEFAULT))
    ap.add_argument('--dpi',type=int,default=450)
    args=ap.parse_args()
    root=args.fig7.resolve()
    need(150<=args.dpi<=600,'Use150-600 dpi')

    home=root/'figures'/DS/'paper_v17_reference_contrast'
    home.mkdir(parents=True,exist_ok=True)

    with (home/'.LOCK').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

        print(
            '[VERIFY] Actual v15/v13 files; no generated-figure data',
            flush=True
        )
        old,mf,source,v,u,d,groups,regions,pol,pa=open_sources(root)

        fonts={f.name for f in font_manager.fontManager.ttflist}
        font=next(
            (
                f for f in ['Arial','Liberation Sans','DejaVu Sans']
                if f in fonts
            ),
            'DejaVu Sans'
        )
        plt.rcParams.update({
            'font.family':font,'font.size':5.7,
            'pdf.fonttype':42,'ps.fonttype':42,
            'svg.fonttype':'none','axes.unicode_minus':False,
            'hatch.linewidth':.25
        })

        settings=canon(dict(
            policy=POLICY,source=str(old),
            source_manifest=sha(old/'MANIFEST.json'),
            source13=str(source),
            source13_manifest=sha(source/'MANIFEST.json'),
            script=sha(__file__),font=font,dpi=args.dpi,
            versions=dict(
                numpy=np.__version__,
                pandas=pd.__version__,
                matplotlib=matplotlib.__version__
            )
        ))
        key=hashlib.sha256(
            json.dumps(settings,sort_keys=True).encode()
        ).hexdigest()[:12]
        out=home/('run_'+key)

        if out.exists():
            previous=verify(out)
            need(
                previous['settings']==settings,
                'Real protocol difference'
            )
            print('[REUSE VERIFIED]',out)

        else:
            stage=Path(tempfile.mkdtemp(
                prefix='render_',dir=home
            ))

            try:
                program,corr,link,order=v.matrices(d,u,stage)

                for c in [25,27]:
                    a=pd.read_csv(
                        old/f'C{c}_RNA_ROW_Z.csv',
                        index_col=0
                    )
                    need(
                        a.index.tolist()==list(program[c]['genes'])
                        and list(map(int,a.columns))==list(order),
                        'Existing heatmap order changed'
                    )
                    need(
                        np.allclose(
                            a.to_numpy(),program[c]['values'],
                            rtol=1e-10,atol=1e-10
                        ),
                        'Existing heatmap values changed'
                    )

                original=pd.read_csv(
                    old/'ALL5006_CLUSTER_CORRELATION.csv',
                    index_col=0
                )
                original.columns=original.columns.astype(int)
                need(
                    np.allclose(
                        original.loc[order,order],corr,atol=1e-10
                    ),
                    'Original correlations changed'
                )

                flows=v.neighbour_flows(source,u,stage)
                saved=pd.read_csv(
                    old/'EXTERNAL_50UM_FRACTIONS.csv',
                    index_col=0
                )
                need(
                    np.allclose(
                        saved.loc[[25,27],list(u.DISPLAY)],
                        flows,atol=1e-9
                    ),
                    'Existing neighbour fractions changed'
                )

                raw=pd.read_csv(
                    source/'ALL_CENTRE_ANNULUS_COUNTS.csv.gz',
                    dtype={'model_id':str}
                )
                ef,pairs,cov=paired_neighbour_analysis(
                    raw,u.CAT,u.DISPLAY,{25:468,27:153}
                )

                ef.to_csv(
                    stage/'PAIRED_NEAR_FAR_EFFECTS.csv',
                    index=False
                )
                pairs.to_csv(
                    stage/'PAIRED_NEAR_FAR_PER_CENTRE.csv.gz',
                    index=False
                )
                cov.to_csv(
                    stage/'PAIRED_CENTRE_COVERAGE.csv',
                    index=False
                )

                print(
                    '[DRAW] Vertical colourbars; compact layout; '
                    'true paired near/far data',
                    flush=True
                )
                render(
                    old,v,u,d,groups,regions,pol,program,
                    corr,link,order,flows,ef,cov,stage,args.dpi
                )

                pa.to_csv(stage/'POLYGON_AUDIT.csv',index=False)
                dump(stage/'PROTOCOL.json',settings)
                (stage/'FIGURE_LEGEND.txt').write_text(
                    LEGEND,encoding='utf8'
                )

                backup=stage/'previous_source_data'
                backup.mkdir()

                for p in old.rglob('*'):
                    if (
                        p.is_file()
                        and str(p.relative_to(old)) in mf['outputs']
                        and p.suffix in ['.csv','.gz','.json','.txt']
                    ):
                        dest=backup/p.relative_to(old)
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(p,dest)

                text=(
                    '=== SELECTED SEED42; ORIGINAL VALUES VERIFIED ===\n'
                    +cov.to_string(index=False)
                    +'\n\n=== DESCRIPTIVE NEAR-FAR EFFECTS '
                    '(q>=0.8; pp) ===\n'
                    +ef[np.isclose(ef.q,.8)]
                    .round(3).to_string(index=False)
                    +'\n\nNo randomized enrichment, model fitting, '
                    'or original-file changes.\n'
                )
                (stage/'READBACK.txt').write_text(
                    text,encoding='utf8'
                )
                shutil.copy2(__file__,stage/'render_source.py')

                verify(old)
                verify(source)
                need(
                    sha(old/'MANIFEST.json')
                    ==settings['source_manifest']
                    and sha(source/'MANIFEST.json')
                    ==settings['source13_manifest'],
                    'Source manifest changed during drawing'
                )
                for p,h in d['inputs'].items():
                    need(sha(p)==h,'Raw source changed')

                with zipfile.ZipFile(
                    stage/'REVIEW_TO_SHARE.zip',
                    'w',zipfile.ZIP_DEFLATED
                ) as z:
                    for name in [
                        'Figure7_paper_v17_reference_contrast.png',
                        'READBACK.txt',
                        'FIGURE_LEGEND.txt',
                        'PAIRED_NEAR_FAR_EFFECTS.csv',
                        'PAIRED_CENTRE_COVERAGE.csv'
                    ]:
                        z.write(stage/name,arcname=name)

                hashes={
                    str(p.relative_to(stage)):sha(p)
                    for p in stage.rglob('*') if p.is_file()
                }
                dump(
                    stage/'MANIFEST.json',
                    dict(settings=settings,outputs=hashes)
                )
                need(not out.exists(),'Concurrent output exists')
                stage.rename(out)

            except BaseException:
                shutil.rmtree(stage,ignore_errors=True)
                raise

        (home/'LATEST.txt').write_text(str(out)+'\n')
        print((out/'READBACK.txt').read_text())
        print('[PNG]',out/'Figure7_paper_v17_reference_contrast.png')
        print('[DONE]',out)



PINNED_V15='/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial/figures/XeniumPrime5K_MouseBrain_XOA300/GARDENstyle_v15/run_793c9caece21'
PINNED_V13='/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial/figures/XeniumPrime5K_MouseBrain_XOA300/spatial_story_v13/run_3b18efbf15b6'
POLICY.update(version='paper_v17_reference_contrast', base_run='/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial/figures/XeniumPrime5K_MouseBrain_XOA300/paper_v16/run_a65921990a72', base_renderer_sha256='e6abf683d13791155b9467b9c983bf17c13faf59ba6e2c2b78fed97a7a6c1b27', panel_a='Background-first rendering; q>=0.8 unchanged; independently highlighted reference subclasses and predicted clusters')
LEGEND='Panel a update: the original subclass-support threshold of 0.8 is unchanged. Uncertain cells are drawn first in grey. Reference Car3 Glut and CHOR subclasses are highlighted independently of predicted C25/C27, using the same focal colours and marker sizes. The original nine-class key and all 29 cluster keys are retained. All other panels are unchanged.\n\n'+LEGEND

if __name__=='__main__':
    main()

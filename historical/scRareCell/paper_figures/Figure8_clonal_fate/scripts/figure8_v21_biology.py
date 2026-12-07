#!/usr/bin/env python3
"""Figure8 v21: new RNA-program analysis + compact drawing; frozen labels unchanged."""
import os
for _k in [
    'MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS','NUMBA_NUM_THREADS'
]:
    os.environ[_k] = '1'
os.environ['MPLBACKEND'] = 'Agg'

import argparse
import fcntl
import gc
import gzip
import hashlib
import importlib.util
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, io
from scipy.stats import rankdata, spearmanr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.transforms import Bbox

WORK = Path(
    '/home/liyang/BioJiaheWang/RARECELL/scRareCell/'
    'paper_figures/Figure8_clonal_fate/GSE279162_v1'
)

W, H = 180., 148.
COL = ['#A8B9C2','#C49A37','#8451A1','#176B8E']
FOCUS = {11:COL[1],12:COL[2],13:'#3A988B'}
GROUPS = ['Neither','C11_only','C12_only','C11_and_C12']
GNAMES = ['Neither','C11 only','C12 only','Both']

MARKERS = [
    'FN1','CD44','NT5E','SRGN','NGFR',
    'AXL','MITF','SOX10','CTSD','VMP1'
]

ARMS = [
    'Dabrafenib','Trametinib','CoCl2',
    'Acid','Cisplatin','Doxorubicin'
]
METRICS = ARMS+['MAPK_minus_other']
EP = [
    ('Dabrafenib','GSM8563002'),
    ('Trametinib','GSM8563003')
]

BLUE = colors.LinearSegmentedColormap.from_list(
    'blue',
    ['#F2F8FB','#A8DAE2','#4FAFC7','#164781']
)
DIV = colors.LinearSegmentedColormap.from_list(
    'z',
    ['#176B8E','#F7F8F6','#D78068']
)
DIV.set_bad('#D8DEE2')
INK = '#233D49'

# Fixed complete external gene-set membership.
# MSigDB source cards, accessed 2026-10-21; CC-BY-4.0.
# No gene selection using treatment outcomes.
SPEC = [
    (
        'Melanocyte',
        'GOBP_MELANOCYTE_DIFFERENTIATION',
        24,
        '''EDN3 EDNRB BLOC1S6 GLI3 GNA11 KIT MEF2C KITLG MITF CITED1 OCA2 ENPP1 MREG ADAMTS9 RAB27A BCL2 SOX10 TYRP1 ADAMTS20 OR51E2 LRMDA USP13 HPS4 ZEB2'''
    ),
    (
        'Adhesion',
        'REACTOME_INTEGRIN_CELL_SURFACE_INTERACTIONS',
        85,
        '''ITGAL ITGA3 ITGA2B CD44 IBSP CDH1 TNC COL9A2 COL23A1 ICAM3 ITGA8 COL5A3 COL4A4 ITGB5 ITGAE COL16A1 ICAM1 ITGA6 COL9A3 MADCAM1 ICAM4 ICAM5 COMP ITGB8 ICAM2 COL1A1 VTN VWF COL9A1 COL7A1 ITGB6 ITGA4 FN1 SPP1 COL10A1 KDR COL5A1 COL4A2 ITGA7 THBS1 ITGA11 ITGAV COL2A1 LUM ITGB7 ITGAX COL6A1 COL6A2 HSPG2 ITGA10 ITGA9 COL8A1 ITGB1 JAM2 ITGAD F11R ITGB2 ITGA5 VCAM1 COL6A3 ITGA2 COL1A2 JAM3 FBN1 COL3A1 COL4A3 ITGAM FGG FGA FGB COL8A2 BSG COL6A5 COL18A1 COL4A1 COL4A5 AGRN CD47 COL13A1 COL4A6 COL5A2 COL6A6 ITGA1 ITGB3 PECAM1'''
    ),
    (
        'Autophagy',
        'WP_AUTOPHAGY',
        30,
        '''ATG7 ATG14 MTOR WIPI2 PIK3R4 PRKAG2 PIK3C3 PRKAG3 ATG16L1 PRKAA1 AMBRA1 PRKAA2 PRKAB1 PRKAB2 PRKAG1 RPTOR ATG101 MLST8 ATG3 DEPTOR UVRAG ATG9A MAP1LC3B ULK1 AKT1S1 BECN1 ATG12 ATG5 ATG13 RB1CC1'''
    ),
    (
        'Lysosome',
        'REACTOME_LYSOSOME_VESICLE_BIOGENESIS',
        35,
        '''M6PR AP1M1 DNM2 AP4E1 AP1B1 AP4S1 CTSZ DNASE2 AP1S1 SH3GL2 HSPA8 DNAJC6 VAMP8 CLTA VAMP7 AP1M2 CHMP2A AP4B1 BLOC1S1 GNS ARRB1 CLTC APP ARF1 CLVS2 AP1S3 AP1G1 CLTB CLVS1 AP1S2 HGS AP1G2 VAMP2 AP4M1 TXNDC5'''
    ),
    (
        'ER stress',
        'REACTOME_UNFOLDED_PROTEIN_RESPONSE_UPR',
        93,
        '''NFYA MBTPS2 EXTL3 DDX11 CUL7 HSPA5 HERPUD1 CREB3L3 PDIA5 NFYC PPP2R5B WIPI1 ASNS ACADVL MYDGF EXOSC7 EXOSC5 DIS3 ADD1 KHSRP DNAJB11 KDELR3 XBP1 ARFGAP1 DNAJC3 GSK3A FKBP14 CREB3 EXOSC3 GOSR2 CCL2 WFS1 ZBTB17 ATF6 EXOSC8 SERP1 NFYB EXOSC9 KLHDC3 SSR1 EIF2S2 ATF4 DNAJB9 EXOSC2 EIF2S3 EIF2S1 EDEM1 TLN1 PREB SEC31A PARN MBTPS1 HDGF CREB3L4 PDIA6 SRPRB IGFBP1 HYOU1 CEBPG CXXC1 TATDN2 CREB3L1 EXTL1 ATP6V0D1 SHC1 LMNA SYVN1 EXTL2 ATF3 CREBRF DCSTAMP TPP1 HSP90B1 ATF6B CXCL8 EXOSC1 EIF2AK3 CEBPB DCP2 YIF1A DDIT3 CTDSP2 ERN1 EXOSC4 CALR CREB3L2 SRPRA TSPYL2 GFPT1 DCTN1 EXOSC6 PLA2G4B SULT1A3'''
    ),
    (
        'Respiration',
        'REACTOME_RESPIRATORY_ELECTRON_TRANSPORT',
        159,
        '''NDUFAF7 NDUFAB1 SLC25A13 HCCS UQCRC1 TTC19 MDH1 COX15 NDUFS1 NDUFB4 SDHA BCS1L TIMM21 LYRM2 NDUFB2 NDUFB7 HSCB UQCC1 RAB5IF NDUFAF5 DMAC2 ETFB COA1 SLC25A11 NDUFC1 FOXRED1 NDUFS8 COX6A1 COX7A2 HSPA9 TIMMDC1 NDUFS7 COQ10B SLC25A12 COX7A2L SDHB NDUFB3 NDUFA8 GOT1 NDUFAF4 GOT2 NDUFA1 COX6B1 TRAP1 COX7C UQCR11 PNKD NDUFA5 ECSIT NDUFA10 COX4I2 COX4I1 COX7B NDUFA2 SCO1 COX16 COQ10A COX5B ISCU TACO1 NDUFB5 DMAC1 UQCC2 NDUFAF1 COX17 NDUFA9 ETFA UQCRC2 NDUFB10 SDHC TMEM177 PYURF NDUFS6 HIGD2A MDH2 NDUFB11 NDUFB9 SURF1 NDUFC2 NUBPL OXA1L NDUFAF6 UQCRB COX6A2 NDUFS2 NDUFV3 COX6B2 COX7A1 COX18 NDUFAF2 NDUFS4 UQCRQ COX6C FXN NDUFB6 NDUFB8 COX11 NDUFV1 UQCC5 TMEM223 NDUFS5 LETM1 UQCRFS1 NDUFA3 TMEM126A TMEM126B ETFDH CYCS UQCRH NDUFA11 COX8A SLC25A22 ACAD9 NDUFAF3 NDUFV2 COX14 COX5A CYC1 HIGD1A SLC25A18 COA5 SFXN4 NDUFB1 COA3 UQCR10 NDUFA12 TMEM186 NDUFA6 NDUFA13 LYRM7 CMC1 COX8C COXFA4 MT-ND6 MT-CO2 MT-CYB MT-ND2 MT-ND5 MT-CO1 MT-ND3 MT-ND4 MT-ND1 MT-CO3 COX20 SDHD UQCC3 UQCC6 NDUFS3 LYRM4 HIGD1C NDUFAF8 PET100 PET117 UQCRHL COX19 NFS1 SMIM20 NDUFA7 SCO2'''
    )
]

PNAMES = [x[0] for x in SPEC]
SCORE_URL = 'https://bioc.r-universe.dev/UCell/doc/manual.html'

BOX = {
    'a':(2,2,43,42),
    'b':(47,2,62,42),
    'c':(111,2,67,42),
    'd':(2,47,176,50),
    'e':(2,100,77,46),
    'f':(82,100,96,46)
}


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError('[STOP] '+msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def dump(p, obj):
    Path(p).write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )+'\n',
        encoding='utf-8'
    )


def features(p):
    f = pd.read_csv(
        p, sep='\t', header=None,
        dtype=str, keep_default_na=False
    )
    need(
        f.shape[1] == 3,
        'Expected 10x feature table: '+str(p)
    )
    f.columns = ['feature_id','symbol','type']
    f = f[f.type.eq('Gene Expression')].copy()

    need(
        f.feature_id.is_unique and len(f)>1500,
        'Invalid RNA feature universe'
    )
    return f


def projection(f, universe):
    # One fixed gene-symbol universe for baseline and endpoints.
    # Duplicate symbols are summed, not silently renamed.
    names = np.where(
        f.symbol.ne(''),
        f.symbol,
        'ID:'+f.feature_id
    )

    j = pd.Index(universe).get_indexer(names)
    need((j>=0).all(), 'Gene universe mismatch')

    return sparse.csr_matrix(
        (
            np.ones(len(j), np.float32),
            (np.arange(len(j)), j)
        ),
        shape=(len(j), len(universe))
    )


def scorer_setup(universe, out):
    idx = pd.Index(universe)
    signatures, names, audit = [], [], []

    # Also export a sensitivity analysis excluding prior plotted markers.
    for excluded in [False, True]:
        for short, official, n, text in SPEC:
            gs = text.split()

            need(
                len(gs) == len(set(gs)) == n,
                'Embedded signature count: '+short
            )

            if excluded:
                gs = [g for g in gs if g not in MARKERS]

            used = [g for g in gs if g in idx]

            need(
                len(used)>=5 and len(used)/len(gs)>=.6,
                'Insufficient gene coverage: '+short+
                '; inspect GENE_SETS.json'
            )

            signatures.append(idx.get_indexer(used))
            names.append(
                short+('_no_markers' if excluded else '')
            )

            audit.append(dict(
                program=names[-1],
                full_n=len(gs),
                used_n=len(used),
                coverage=len(used)/len(gs),
                missing=';'.join(g for g in gs if g not in idx)
            ))

    union = np.unique(np.concatenate(signatures))
    lookup = np.full(len(universe), -1, int)
    lookup[union] = np.arange(len(union))

    weights = np.zeros(
        (len(union), len(signatures))
    )

    for j, s in enumerate(signatures):
        weights[lookup[s], j] = 1./len(s)

    pd.DataFrame(audit).to_csv(
        out/'GENE_COVERAGE.csv', index=False
    )

    return (
        lookup,
        weights,
        np.array([len(s) for s in signatures]),
        names
    )


def rank_scores(X, setup, cutoff=1500, tag='', verbose=True):
    """Local implementation of positive-signature UCell normalization."""
    lookup, weights, lengths, _ = setup

    X = X.tocsr().astype(np.float32)
    X.sum_duplicates()
    X.eliminate_zeros()
    X.sort_indices()

    need(
        np.isfinite(X.data).all()
        and (X.data>0).all(),
        'Invalid sparse count matrix'
    )
    need(
        X.shape[1]>cutoff
        and (lengths<cutoff).all(),
        'Invalid rank cutoff'
    )

    n, G = X.shape
    scores = np.empty((n,len(lengths)), float)
    detected = np.empty_like(scores)

    for i in range(n):
        a,b = X.indptr[i:i+2]
        vals = X.data[a:b]
        cols = X.indices[a:b]

        # Implicit zeros tie after all positive entries.
        zero_rank = min(
            cutoff,
            (len(vals)+1+G)/2.
        )

        r = np.full(
            len(weights), zero_rank, dtype=float
        )
        present = np.zeros(len(weights))

        use = lookup[cols]>=0
        ids = lookup[cols[use]]

        r[ids] = np.minimum(
            rankdata(-vals, method='average')[use],
            cutoff
        )
        present[ids] = 1

        scores[i] = np.clip(
            (cutoff-r@weights)
            / (cutoff-(lengths+1)/2.),
            0, 1
        )
        detected[i] = present@weights

        if verbose and (i+1)%2000 == 0:
            print(
                '[SCORE]',tag,i+1,'/',n,
                flush=True
            )

    return scores, detected


def raw_endpoint(
    work, arm, gsm, reference, universe, md, hashes
):
    stem = work/'sources'/(
        gsm+'_'+arm+'_filtered_'
    )

    paths = [
        Path(str(stem)+s)
        for s in [
            'features.tsv.gz',
            'barcodes.tsv.gz',
            'matrix.mtx.gz'
        ]
    ]

    for p in paths:
        need(
            p.is_file(),
            'Missing cached endpoint input: '+str(p)
        )
        hashes[str(p)] = sha(p)

    f = features(paths[0])
    ri = pd.Index(f.feature_id).get_indexer(
        reference.feature_id
    )

    need(
        len(f)==len(reference) and (ri>=0).all(),
        'Endpoint gene IDs differ'
    )
    need(
        f.iloc[ri].symbol.tolist()
        == reference.symbol.tolist(),
        'Conflicting RNA symbols'
    )

    bc = pd.read_csv(
        paths[1],
        header=None,
        sep='\t',
        dtype=str,
        keep_default_na=False
    )[0]

    need(
        bc.is_unique and md.model_id.is_unique,
        'Duplicate endpoint cell ID'
    )

    ci = pd.Index(bc).get_indexer(md.cell_barcode)
    need(
        (ci>=0).all(),
        'QC endpoint cells missing from raw matrix'
    )
    need(
        (gsm+'::'+md.cell_barcode).tolist()
        == md.model_id.tolist(),
        'Endpoint ID prefix mismatch'
    )

    print(
        '[READ]',arm,'cached RNA matrix',
        flush=True
    )

    with gzip.open(paths[2], 'rb') as h:
        M = io.mmread(h).tocsc()

    need(
        M.shape[1]==len(bc),
        'Endpoint matrix/cell dimension mismatch'
    )

    X = (
        M[:,ci][f.index.to_numpy(),:]
        .T.tocsr().astype(np.float32)
    )
    del M
    gc.collect()

    X = (
        X@projection(f,universe)
    ).tocsr()

    need(
        np.allclose(
            np.asarray(X.sum(1)).ravel(),
            pd.to_numeric(md.RNA_counts),
            rtol=0,
            atol=0
        ),
        'Endpoint RNA depth differs from frozen QC metadata'
    )

    return X


def clone_average(
    values, metadata, clone_ids, columns
):
    z = pd.DataFrame(
        values,
        columns=columns,
        index=metadata.model_id.to_numpy()
    )
    z['barcode_lineage'] = (
        metadata.barcode_lineage.to_numpy(str)
    )
    z = z[
        z.barcode_lineage.isin(clone_ids)
    ]

    means = (
        z.groupby('barcode_lineage')[columns]
        .mean()
        .reindex(clone_ids)
    )
    number = (
        z.groupby('barcode_lineage').size()
        .reindex(clone_ids, fill_value=0)
    )

    need(
        means.loc[number.eq(0)].isna().all().all(),
        'Missing clones must remain NA'
    )

    return means, number


def analyze(T, work, out):
    S, D = T['S'], T['S']['D']

    td = out/'source_data'
    td.mkdir()

    hashes = {}
    pp = work/'prepared'
    rawref = (
        work/'sources'
        /'GSM8562999_Naive1_filtered_features.tsv.gz'
    )

    inputs = [
        rawref,
        pp/'BASELINE_COUNTS.npz',
        pp/'GENES.csv',
        pp/'CELL_LINEAGE_HOLDOUT.csv.gz'
    ]

    for p in inputs:
        need(p.is_file(), 'Missing '+str(p))
        hashes[str(p)] = sha(p)

    meta_all = pd.read_csv(
        inputs[-1],
        dtype=str,
        keep_default_na=False
    )

    need(
        meta_all.model_id.is_unique,
        'Duplicate frozen metadata IDs'
    )

    for arm,gsm in EP:
        for tail in [
            'features.tsv.gz',
            'barcodes.tsv.gz',
            'matrix.mtx.gz'
        ]:
            need(
                (
                    work/'sources'
                    /(gsm+'_'+arm+'_filtered_'+tail)
                ).is_file(),
                'Missing cached raw RNA: '+arm+' '+tail
            )

    ref = features(rawref)

    labels = np.where(
        ref.symbol.ne(''),
        ref.symbol,
        'ID:'+ref.feature_id
    )
    universe = pd.Index(pd.unique(labels))

    ref[
        ['feature_id','symbol']
    ].assign(rank_symbol=labels).to_csv(
        td/'GENE_UNIVERSE.csv.gz',
        index=False
    )

    sets = [
        dict(
            program=s,
            name=n,
            gene_count=k,
            genes=g.split(),
            url=(
                'https://www.gsea-msigdb.org/'
                'gsea/msigdb/cards/'+n
            ),
            attribution=(
                'MSigDB; original GO / Reactome / '
                'WikiPathways; CC-BY-4.0'
            ),
            snapshot='2026-10-21'
        )
        for s,n,k,g in SPEC
    ]
    dump(out/'GENE_SETS.json', sets)

    setup = scorer_setup(universe, td)
    score_names = setup[3]

    gf = pd.read_csv(
        inputs[2],
        dtype=str,
        keep_default_na=False
    )
    ri = pd.Index(ref.feature_id).get_indexer(
        gf.feature_id
    )

    need(
        (ri>=0).all()
        and ref.iloc[ri].symbol.tolist()
        == gf.symbol.tolist(),
        'Baseline gene map differs'
    )

    X = sparse.load_npz(inputs[1]).tocsr()

    need(
        X.shape==(len(D['meta']),len(gf)),
        'Baseline matrix dimensions differ'
    )

    X = (
        X@projection(gf,universe)
    ).tocsr()

    need(
        np.allclose(
            np.asarray(X.sum(1)).ravel(),
            pd.to_numeric(D['meta'].RNA_counts),
            rtol=0,
            atol=0
        ),
        'Baseline RNA totals differ'
    )

    print(
        '[1/4] Scoring pretreatment cells',
        flush=True
    )

    base,detect = rank_scores(
        X, setup, tag='Baseline'
    )
    del X
    gc.collect()

    std = base[:,:6].std(0)

    need(
        (std>1e-10).all(),
        'Uninformative baseline signature; '
        'do not manufacture a z-score'
    )

    mu = base[:,:6].mean(0)
    zbase = (base[:,:6]-mu)/std

    pd.DataFrame(dict(
        program=PNAMES,
        baseline_mean=mu,
        baseline_sd=std
    )).to_csv(
        td/'SCORE_CALIBRATION.csv',
        index=False
    )

    cells = pd.DataFrame(
        base,
        columns=score_names,
        index=D['pred'].model_id
    )
    cells['state'] = S['lab']

    cells.to_csv(
        td/'BASELINE_CELL_SCORES.csv.gz',
        index_label='model_id'
    )

    pd.DataFrame(
        detect,
        columns=score_names,
        index=cells.index
    ).to_csv(
        td/'BASELINE_SET_DETECTION.csv.gz',
        index_label='model_id'
    )

    fullstate = (
        cells.groupby('state')[score_names]
        .mean().reindex(range(16))
    )
    fullstate.to_csv(
        td/'ALL16_STATE_PROGRAMMES.csv'
    )
    fullstate.loc[
        [11,12,13]
    ].to_csv(
        td/'FOCUS_PROGRAMMES_AND_MARKER_EXCLUSION.csv'
    )

    bylib = cells.copy()
    bylib['library'] = (
        D['meta']['sample'].to_numpy()
    )
    bylib.groupby(
        ['library','state']
    )[score_names].mean().to_csv(
        td/'PROGRAMMES_BY_LIBRARY.csv'
    )

    quality = []
    for j,name in enumerate(PNAMES):
        for q in [
            'RNA_counts','genes_detected','percent_mt'
        ]:
            v = pd.to_numeric(D['meta'][q]).to_numpy()
            rho = spearmanr(base[:,j],v)[0]

            quality.append(dict(
                program=name,
                QC=q,
                spearman_r=float(rho)
            ))

    pd.DataFrame(quality).to_csv(
        td/'PROGRAMME_QC_CORRELATIONS.csv',
        index=False
    )

    cid = D['clones'].index.astype(str)

    cb,nb = clone_average(
        base,D['meta'],cid,score_names
    )
    need(
        np.array_equal(nb.to_numpy(),S['sizes']),
        'Baseline clone sizes differ'
    )

    cb.to_csv(
        td/'BASELINE_CLONE_SCORES.csv.gz'
    )
    clone_z = (
        cb[PNAMES].to_numpy()-mu
    )/std

    # Endpoint programme contrasts:
    # within-clone averages, followed by equal clone weights.
    fmat = np.full((2,6,3),np.nan)
    group_rows, pair_rows, support = [], [], []

    for ai,(arm,gsm) in enumerate(EP):
        md = meta_all[
            meta_all['sample'].eq(arm)
        ].copy().reset_index(drop=True)

        need(
            len(md)>0,
            'No frozen QC cells: '+arm
        )

        X = raw_endpoint(
            work,arm,gsm,ref,universe,md,hashes
        )

        sc,dc = rank_scores(
            X,setup,tag=arm
        )
        del X
        gc.collect()

        pd.DataFrame(
            sc,
            index=md.model_id,
            columns=score_names
        ).to_csv(
            td/(arm+'_CELL_SCORES.csv.gz'),
            index_label='model_id'
        )

        ce,ne = clone_average(
            sc,md,cid,score_names
        )

        need(
            np.array_equal(
                ne.gt(0).to_numpy(),
                np.asarray(D['endpoints'])[
                    :,ai
                ].astype(bool)
            ),
            'Endpoint recovered clones differ: '+arm
        )

        ce.to_csv(
            td/(arm+'_CLONE_SCORES.csv.gz')
        )
        (
            ce[PNAMES]-cb[PNAMES]
        ).to_csv(
            td/(arm+'_PAIRED_CLONE_DELTA.csv.gz')
        )

        mz = (
            ce[PNAMES].to_numpy()-mu
        )/std

        group_mean = []

        for k in range(4):
            mask = (
                (np.asarray(S['group'])==k)
                & ne.gt(0).to_numpy()
            )
            n = int(mask.sum())

            support.append(dict(
                arm=arm,
                group=GROUPS[k],
                n_clones=n,
                n_cells=int(ne[mask].sum())
            ))

            m = (
                mz[mask].mean(0)
                if n>=5
                else np.full(6,np.nan)
            )
            group_mean.append(m)

            for j,name in enumerate(PNAMES):
                group_rows.append(dict(
                    arm=arm,
                    group=GROUPS[k],
                    program=name,
                    n_clones=n,
                    endpoint_mean_z=m[j],
                    paired_baseline_mean_z=(
                        clone_z[mask,j].mean()
                        if n else np.nan
                    )
                ))

        for k in range(1,4):
            fmat[ai,:,k-1] = (
                group_mean[k]-group_mean[0]
            )

            for j,name in enumerate(PNAMES):
                pair_rows.append(dict(
                    arm=arm,
                    group=GROUPS[k],
                    program=name,
                    difference_vs_neither_z=(
                        fmat[ai,j,k-1]
                    )
                ))

        pd.DataFrame(
            dc,columns=score_names
        ).mean().to_csv(
            td/(arm+'_SET_DETECTION_MEAN.csv'),
            header=['mean_fraction']
        )

    pd.DataFrame(support).to_csv(
        td/'ENDPOINT_GROUP_SUPPORT.csv',
        index=False
    )
    pd.DataFrame(group_rows).to_csv(
        td/'ENDPOINT_GROUP_PROGRAMMES.csv',
        index=False
    )
    pd.DataFrame(pair_rows).to_csv(
        td/'ENDPOINT_VS_NEITHER.csv',
        index=False
    )

    dump(out/'RNA_INPUT_SHA256.json', hashes)

    np.savez_compressed(
        out/'PROGRAMME_ARRAYS.npz',
        baseline_z=zbase,
        clone_z=clone_z,
        endpoint_delta_z=fmat
    )

    order = T['order']
    clone_table = pd.DataFrame({
        'barcode_lineage':cid[order],
        'group':[
            GROUPS[k]
            for k in np.asarray(S['group'])[order]
        ]
    })

    for k in range(16):
        clone_table['frac_C%d'%k] = (
            np.asarray(D['fraction'])[order,k]
        )

    for j,name in enumerate(PNAMES):
        clone_table[name+'_z'] = clone_z[order,j]

    for j,arm in enumerate(ARMS):
        clone_table['recovered_'+arm] = (
            np.asarray(D['endpoints'])[order,j]
        )

    clone_table.to_csv(
        td/'ALIGNED_CLONE_DATA.csv.gz',
        index=False
    )
    T['effects'].to_csv(
        td/'FROZEN_RECOVERY_EFFECTS.csv'
    )
    S['gains'].to_csv(
        td/'UNCHANGED_CV_RESULTS.csv',
        index=False
    )

    return dict(
        base_z=zbase,
        clone_z=clone_z,
        fmat=fmat,
        support=pd.DataFrame(support),
        focus=fullstate.loc[[11,12,13],PNAMES]
    )


class Page:
    def __init__(self):
        available = {
            f.name
            for f in font_manager.fontManager.ttflist
        }

        font = next(
            (
                n for n in [
                    'Arial','Liberation Sans','DejaVu Sans'
                ]
                if n in available
            ),
            'DejaVu Sans'
        )

        plt.rcParams.update({
            'font.family':font,
            'font.size':6.5,
            'axes.linewidth':.45,
            'axes.labelsize':6.5,
            'xtick.labelsize':5.8,
            'ytick.labelsize':6.2,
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
        self.font = font

    def ax(self,x,y,w,h):
        a = self.fig.add_axes([
            x/W,1-(y+h)/H,w/W,h/H
        ])
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)
        a.tick_params(
            length=1.7,width=.45,pad=1.4
        )
        return a

    def text(self,x,y,s,size=6.3,**kw):
        return self.fig.text(
            x/W,1-y/H,s,
            fontsize=size,va='top',**kw
        )

    def title(self,key,title):
        x,y,_,_ = BOX[key]
        self.text(
            x,y,key,10,fontweight='bold'
        )
        self.text(
            x+4.5,y+.6,title,
            7.2,fontweight='bold'
        )


def clean(a):
    for sp in a.spines.values():
        sp.set_visible(False)
    a.tick_params(length=0)


def draw(T,B,out,dpi):
    p = Page()
    S,D = T['S'],T['S']['D']

    for key,title in zip(
        'abcdef',
        [
            'States','Programmes','Markers',
            'Clone programmes','Recovery',
            'Recovered programmes'
        ]
    ):
        p.title(key,title)

    # a: unchanged coordinates; remove counts and percentages.
    a = p.ax(3,8,40,31)
    xy = T['xy']
    lab = np.asarray(S['lab'])
    bg = ~np.isin(lab,[11,12,13])

    a.scatter(
        *xy[bg].T,
        s=.6,c='#CDD8DE',
        alpha=.60,lw=0,rasterized=True
    )
    for k,col in FOCUS.items():
        a.scatter(
            *xy[lab==k].T,
            s=2.2,c=col,
            alpha=.9,lw=0,rasterized=True
        )

    a.set_aspect('equal',adjustable='box')
    a.set_xticks([])
    a.set_yticks([])
    clean(a)

    for x,k in [(7,11),(21,12),(35,13)]:
        p.text(
            x,40,'C'+str(k),
            6.3,color=FOCUS[k]
        )

    # b: observed baseline programmes, no prescribed direction.
    masks = [
        lab==11,
        lab==12,
        lab==13,
        ~np.isin(lab,[11,12,13])
    ]

    mat = np.stack([
        B['base_z'][m].mean(0)
        for m in masks
    ],axis=1)

    b = p.ax(66,11,32,27)
    im = b.imshow(
        mat,aspect='auto',
        cmap=DIV,vmin=-2,vmax=2
    )
    b.set_yticks(range(6))
    b.set_yticklabels(PNAMES)
    b.set_xticks(range(4))
    b.set_xticklabels(['C11','C12','C13','Rest'])
    clean(b)

    cb = p.ax(101,12,1.5,24)
    p.fig.colorbar(
        im,cax=cb,ticks=[-2,0,2]
    )
    cb.tick_params(
        labelsize=5.4,pad=1,length=1
    )
    p.text(100,8,'z',5.6)

    # c: retain all16 marker context.
    c = p.ax(123,10,43,27)
    rr,cc = np.indices(S['mean'].T.shape)

    rel = (
        S['mean']-S['mean'].min(0)
    )/np.maximum(
        np.ptp(S['mean'],axis=0),1e-12
    )

    for k,col in FOCUS.items():
        c.axvspan(
            k-.46,k+.46,
            color=col,alpha=.08,zorder=0
        )

    ci = c.scatter(
        cc.ravel(),rr.ravel(),
        s=19*S['det'].T.ravel(),
        c=rel.T.ravel(),
        cmap=BLUE,vmin=0,vmax=1,lw=0
    )

    c.set_xlim(-.6,15.6)
    c.set_ylim(9.6,-.6)
    c.set_yticks(range(10))
    c.set_yticklabels(
        MARKERS,fontstyle='italic',fontsize=5.9
    )
    c.set_xticks(range(16))
    c.set_xticklabels(
        ['C%d'%k for k in range(16)],
        rotation=90,fontsize=4.9
    )
    clean(c)

    cb = p.ax(170,10,1.3,13)
    p.fig.colorbar(ci,cax=cb,ticks=[0,1])
    cb.tick_params(
        labelsize=5.2,length=1,pad=1
    )
    p.text(169,6.8,'Expr.',5.2)

    lg = p.ax(169,27,9,11)
    lg.set_xlim(0,1)
    lg.set_ylim(0,1)
    lg.axis('off')

    for y,v in zip([.85,.5,.15],[.25,.5,1]):
        lg.scatter(
            .12,y,s=19*v,c=COL[3],lw=0
        )
        lg.text(
            .38,y,str(int(100*v)),
            fontsize=5.1,va='center'
        )

    # d: same clone order as v20; fewer rows and labels.
    order = T['order']
    g = np.asarray(S['group'])[order]
    x,w = 23.,147.

    for k,lx in enumerate([79,105,134,161]):
        p.text(
            lx,48,GNAMES[k],
            5.8,color=COL[k]
        )

    def track(y,h,data,cm,vmin,vmax,labels):
        ax = p.ax(x,y,w,h)
        obj = ax.imshow(
            data,
            aspect='auto',
            interpolation='nearest',
            cmap=cm,vmin=vmin,vmax=vmax,
            rasterized=True
        )
        ax.set_xticks([])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(
            labels,fontsize=5.9
        )
        clean(ax)

        for cut in np.cumsum(
            np.bincount(g,minlength=4)
        )[:-1]:
            ax.axvline(
                cut-.5,c='white',lw=.5
            )
        return obj

    track(
        53,1.8,
        g[None,:],
        colors.ListedColormap(COL),
        0,3,[]
    )

    fi = track(
        56,6.5,
        np.asarray(D['fraction'])[
            order
        ][:,[11,12,13]].T,
        BLUE,0,1,
        ['C11','C12','C13']
    )

    cb = p.ax(173,56,1.2,6.5)
    p.fig.colorbar(fi,cax=cb,ticks=[0,1])
    cb.tick_params(
        labelsize=5,pad=1,length=1
    )

    zi = track(
        64,15,
        B['clone_z'][order].T,
        DIV,-2,2,PNAMES
    )

    cb = p.ax(173,65,1.2,12)
    p.fig.colorbar(zi,cax=cb,ticks=[-2,0,2])
    cb.tick_params(
        labelsize=5,pad=1,length=1
    )

    track(
        81,13,
        np.asarray(D['endpoints'])[order].T,
        colors.ListedColormap([
            '#EDF3F6',COL[3]
        ]),
        0,1,
        ['Dab','Tram','CoCl2','Acid','Cis','Dox']
    )

    # e: all21 existing estimates on one shared axis.
    e = p.ax(24,111,53,28)

    for k in range(1,4):
        for j,m in enumerate(METRICS):
            r = T['effects'].loc[
                (GROUPS[k],m)
            ]
            y = j+(k-2)*.23

            e.plot(
                [r.bootstrap_low_pp,r.bootstrap_high_pp],
                [y,y],
                c=COL[k],lw=.85
            )
            e.scatter(
                r.difference_pp,y,
                s=11,c=COL[k],lw=0,zorder=3
            )

    e.axvline(
        0,c='#8CA4B1',ls='--',lw=.55
    )
    e.axhline(
        5.5,c='#D6E0E5',lw=.5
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
        v for v in [-25,0,25,50]
        if low<=v<=high
    ])
    e.set_yticks(range(7))
    e.set_yticklabels([
        'Dab','Tram','CoCl2','Acid',
        'Cis','Dox','MAPK contrast'
    ])
    e.tick_params(axis='y',length=0)
    e.spines['left'].set_visible(False)
    e.set_xlabel(
        'Recovery difference (pp)',
        labelpad=2
    )

    for x,k in [(25,1),(44,2),(63,3)]:
        p.text(
            x,106,GNAMES[k],
            5.8,color=COL[k]
        )

    # f: within-endpoint programme differences vs Neither.
    for ai,(x,title) in enumerate([
        (113,'Dab'),(143,'Tram')
    ]):
        f = p.ax(x,114,24,22)

        fm = f.imshow(
            np.ma.masked_invalid(B['fmat'][ai]),
            aspect='auto',
            cmap=DIV,
            vmin=-1.5,vmax=1.5
        )

        f.set_yticks(range(6))
        f.set_yticklabels(
            PNAMES if ai==0 else []
        )
        f.set_xticks(range(3))
        f.set_xticklabels(
            ['C11 only','C12 only','Both'],
            rotation=45,
            ha='right',
            fontsize=5.6
        )
        f.set_title(
            title,fontsize=6.6,pad=3
        )
        clean(f)

        f.set_xticks(
            np.arange(-.5,3,1),minor=True
        )
        f.set_yticks(
            np.arange(-.5,6,1),minor=True
        )
        f.grid(
            which='minor',color='white',lw=.5
        )
        f.tick_params(
            which='minor',length=0
        )

    cb = p.ax(173,114,1.5,22)
    p.fig.colorbar(
        fm,cax=cb,ticks=[-1.5,0,1.5]
    )
    cb.tick_params(
        labelsize=5.2,pad=1,length=1
    )
    p.text(171,109,'Δ z',5.6)

    # Check page boundaries.
    p.fig.canvas.draw()
    ren = p.fig.canvas.get_renderer()
    box = p.fig.bbox
    bad = []

    for t in p.fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            bb = t.get_window_extent(ren)
            if (
                bb.x0<box.x0-2
                or bb.y0<box.y0-2
                or bb.x1>box.x1+2
                or bb.y1>box.y1+2
            ):
                bad.append(t.get_text())

    need(
        not bad,
        'Text outside page: '+repr(bad)
    )

    for ext in ['png','pdf','svg']:
        p.fig.savefig(
            out/('Figure8_v21_BIOLOGY.'+ext),
            dpi=dpi,
            facecolor='white'
        )

    (out/'panels').mkdir()

    for key,(x,y,w,h) in BOX.items():
        p.fig.savefig(
            out/'panels'/('Figure8'+key+'.pdf'),
            dpi=dpi,
            bbox_inches=Bbox.from_bounds(
                x/25.4,
                (H-y-h)/25.4,
                w/25.4,
                h/25.4
            ),
            pad_inches=0
        )

    dump(
        out/'LAYOUT_QA.json',
        dict(
            page_mm=[W,H],
            font=p.font,
            text_outside_page=bad,
            real_image_review='pending'
        )
    )
    plt.close(p.fig)


NOTES = '''Figure8 v21. New descriptive programme scoring, not new model training or GSEA.
a: Frozen v19 RNA coordinates and frozen seed42 cluster labels.
b: Six fixed, externally annotated gene sets (MSigDB source cards; snapshot 2026-10-21). Colour is mean score in C11, C12, C13 or all remaining cells, standardized using all baseline cells' mean and SD for each programme. Grey denotes missing data, not zero.
c: Previously measured RNA means and detection fractions in all16 states. Area = detection; colour = relative mean within each gene.
d: Same 816-clone order as v20, never sorted by outcome or new scores. Tracks show group, C11/C12/C13 fractions, baseline clone-mean programme z-scores, and six frozen binary recoveries. Baseline cell reference mean/SD is also used here. Complete16-state data remain in source tables.
e: Existing baseline-size-stratified endpoint recovery differences vs Neither; pointwise bootstrap95% intervals. MAPK contrast is the existing Dab/Tram-minus-other-exposures contrast, not a seventh treatment.
f: Newly scored RNA from cached QC-passing Dab/Tram samples. Scores are averaged within each recovered clone, then averaged equally across clones of each pretreatment-defined group. Displayed values subtract the Neither group in the SAME endpoint and use baseline SD units. Groups with fewer than5 recovered clones are NA. No imputation for absent clones, no survivor-to-death substitution. These are descriptive unadjusted expression contrasts, not treatment effect estimates. Clone-level baseline and endpoint values and paired differences are exported.
The rank formula is a local Python implementation of the published UCell normalization >=2.7.6, with average ties, maxRank1500, positive signatures, and one common full RNA gene-symbol universe. Duplicate gene-symbol features are summed. Missing signature genes are excluded identically in all samples and recorded; minimum coverage60% and at least5 genes. No smoothing, batch correction, HVG-only programme scoring or random background genes. Package identity/parity is not asserted. Rank scores measure transcriptomic representation of a gene set, not biochemical flux, phosphorylation or causal pathway activation. Several sets include positive and negative regulators.
Main scores use full frozen sets. Independent sensitivity scores remove the ten previously used markers from the same gene sets without changing rankings. This is a robustness description, not independent biological validation. ER stress is represented by the unfolded-protein-response set; respiration by respiratory electron transport, not a measured metabolic rate. The lysosome set is specifically lysosome-vesicle biogenesis.
Naive libraries and treatment conditions are not independent biological replicates. Endpoint comparisons condition on recovery; sequencing depth, clone size and other confounders may remain. Do not infer C11-to-C12 conversion from barcode sharing. No new p-values or multiple-testing claims. v13 null significance excluded; negative MAPK incremental CV results retained. Independent R/Python assignment agreement is not original-author-output parity.
Sources: MSigDB gene-set pages (GO, Reactome, WikiPathways), CC-BY-4.0; copyright Broad Institute/MIT/UC. Membership and source URLs in GENE_SETS.json. UCell formula: https://bioc.r-universe.dev/UCell/doc/manual.html
'''


def selftest():
    rng = np.random.default_rng(21)
    arr = rng.poisson(.3,(9,300)).astype(float)
    arr[0] = 0

    idx = [
        np.array([0,2,5,9,31]),
        np.array([1,8,22,50,77,81])
    ]

    union = np.unique(np.concatenate(idx))
    look = np.full(300,-1)
    look[union] = np.arange(len(union))
    wt = np.zeros((len(union),2))
    nn = np.array([len(z) for z in idx])

    for j,z in enumerate(idx):
        wt[look[z],j] = 1./len(z)

    a,_ = rank_scores(
        sparse.csr_matrix(arr),
        (look,wt,nn,[]),
        cutoff=50,
        verbose=False
    )

    b = []
    for row in arr:
        r = np.minimum(
            rankdata(-row,method='average'),50
        )
        b.append([
            (50-r[z].mean())/(50-(len(z)+1)/2.)
            for z in idx
        ])

    need(
        np.allclose(a,b,atol=1e-12)
        and np.array_equal(a[0],[0,0]),
        'Rank formula self-test failed'
    )

    for short,n,k,gs in SPEC:
        need(
            len(gs.split())==len(set(gs.split()))==k,
            'Signature transcription error: '+short
        )

    print(
        '[SELF-TEST PASS] Sparse/dense ranks; '
        'ties; zeros; gene-set counts'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--work',type=Path,default=WORK
    )
    ap.add_argument(
        '--dpi',type=int,default=600
    )
    ap.add_argument(
        '--self-test',action='store_true'
    )
    args = ap.parse_args()

    if args.self_test:
        selftest()
        return

    need(
        200<=args.dpi<=1200,
        'DPI must be 200-1200'
    )

    work = args.work.resolve()
    need(
        work==WORK.resolve(),
        'Unexpected project root'
    )

    src = (
        work.parent
        /'scripts/figure8_v20_integrated.py'
    )
    need(
        src.is_file(),
        'Frozen v20 source missing'
    )

    spec = importlib.util.spec_from_file_location(
        'frozen_v20',src
    )
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)

    T = old.prepare(work)

    home = work/'analysis/figure8_biology_v21'
    need(
        home.resolve().parent
        == (work/'analysis').resolve(),
        'Unsafe output path'
    )
    home.mkdir(exist_ok=True)

    with (home/'.RUN_LOCK').open('a') as lock:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX|fcntl.LOCK_NB
        )

        out = Path(tempfile.mkdtemp(
            prefix='.pending_v21_',
            dir=home
        ))

        try:
            B = analyze(T,work,out)

            print(
                '[3/4] Drawing biological programme panels',
                flush=True
            )
            draw(T,B,out,args.dpi)

            shutil.copy2(
                __file__,out/'SOURCE_v21.py'
            )

            dump(
                out/'UPSTREAM_HASHES.json',
                dict(
                    v20_source=sha(src),
                    v20_sources=T['sources'],
                    v18_sources=T['S']['hashes']
                )
            )

            dump(
                out/'ASSESSMENT.json',
                dict(
                    status='NEW_PROGRAMME_ANALYSIS_CANDIDATE',
                    model_retrained=False,
                    embedding_changed=False,
                    programme_scores_new=True,
                    endpoint_RNA_new=True,
                    original_recovery_effects_changed=False,
                    v13_significance_used=False,
                    score_method=(
                        'Python UCell-formula >=2.7.6; '
                        'average ties; maxRank1500; '
                        'no package-parity claim'
                    ),
                    stage_comparison=(
                        'within-endpoint recovered-clone contrasts; '
                        'not causal transitions'
                    ),
                    new_pvalues=False,
                    small_group_policy=(
                        'NA if fewer than5 recovered clones'
                    )
                )
            )

            (out/'FIGURE_LEGEND.txt').write_text(
                NOTES,encoding='utf-8'
            )

            readback = (
                '=== BASELINE PROGRAMME MEANS (UNSCALED) ===\n'
                + B['focus'].round(4).to_string()
            )
            readback += (
                '\n\n=== RECOVERED CLONE SUPPORT ===\n'
                + B['support'].to_string(index=False)
                + '\n'
            )

            (out/'READBACK.txt').write_text(readback)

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
                +datetime.now().strftime('%Y%m%d_%H%M%S')
                +'_'+str(os.getpid())
            )

            need(
                not final.exists(),
                'Final output exists'
            )

            out.rename(final)

            ptr = home/(
                '.latest_'+str(os.getpid())
            )
            ptr.write_text(str(final)+'\n')
            os.replace(ptr,home/'LATEST.txt')

            print(readback)
            print(
                '[4/4] DONE',final,
                flush=True
            )

        except Exception:
            print(
                '[INCOMPLETE]',out,
                flush=True
            )
            raise


if __name__=='__main__':
    main()

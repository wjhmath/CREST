#!/usr/bin/env python3
"""Review frozen Figure7 seed-42 labels on raw spatial coordinates and RNA.
No model run, threshold re-tuning, embedding fitting, annotation or DE testing.
"""
import argparse, hashlib, json, math, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors

DEFAULT = '/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial'
DATASET = 'XeniumPrime5K_MouseBrain_XOA300'
POLICY = dict(
    purpose='Post-hoc diagnostic, not new rare-cell predictions',
    thresholds_for_reporting_only=[0.05, 0.02, 0.01, 0.005, 0.001],
    marker_scale='log1p(10000 * gene_count / all_5006_gene_counts)',
    marker_means_include_zeros=True,
    descriptive_gene_rank='mean_log_in_minus_out; no p-values',
    rank_min_observed='max(5, ceil(0.10 * cluster_size))',
    spatial_axes='Native x/y micrometres; y increases down; no image registration',
    model_refit=False, rare_labels_changed=False, annotations_generated=False)
BLUE, GRAY = '#176B8E', '#D5DDE0'
CMAP = colors.LinearSegmentedColormap.from_list(
    'blue', ['#F3F8F9', '#ACD4DB', '#58A6AC', '#176B8E', '#123E57'])


def need(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding='utf-8')


def manifest(folder, filename):
    p = folder / filename
    need(p.is_file(), 'Incomplete source: ' + str(p))
    m = load(p)
    for name, digest in m['outputs'].items():
        f = (folder / name).resolve()
        need(folder.resolve() in f.parents and f.is_file(), 'Unsafe/missing source: ' + name)
        need(sha(f) == digest, 'Source changed: ' + str(f))
    return m


def integers(series):
    v = pd.to_numeric(series, errors='raise').to_numpy(float)
    need(np.isfinite(v).all() and (v == np.floor(v)).all(), 'Noninteger labels/counts')
    return v.astype(np.int64)


def booleans(series):
    s = series.astype(str).str.lower().str.strip()
    need(s.isin(['true', 'false', '1', '0', '1.0', '0.0']).all(), 'Invalid rare flags')
    return s.isin(['true', '1', '1.0']).to_numpy()


def normalize_observed_counts(x):
    """Sparse, no imputation. All 5006 panel genes form the RNA denominator."""
    totals = np.asarray(x.sum(1, dtype=np.int64)).ravel()
    need((totals > 0).all(), 'Zero-RNA cell in the prepared input')
    y = x.astype(np.float32, copy=True)
    for i in range(0, x.shape[0], 1024):
        end = min(i + 1024, x.shape[0])
        first, last = y.indptr[i], y.indptr[end]
        scale = np.repeat((10000.0 / totals[i:end]).astype(np.float32),
                          np.diff(y.indptr[i:end+1]))
        y.data[first:last] *= scale
        np.log1p(y.data[first:last], out=y.data[first:last])
    need(np.isfinite(y.data).all(), 'Nonfinite descriptive expression')
    return y, totals


def spatial_maps(meta, labels, rare, clusters, folder, dpi):
    """All cells shown in every facet; no subset of 'successful' clusters selected."""
    xy = meta[['x_centroid', 'y_centroid']].to_numpy(float)
    lo, hi = xy.min(0), xy.max(0)
    pad = np.maximum(.025*(hi-lo), .01)
    ncol = 5
    nrow = math.ceil(len(clusters)/ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12.5, 2.02*nrow), squeeze=False)
    fig.subplots_adjust(left=.01, right=.99, bottom=.012, top=.965,
                        wspace=.08, hspace=.22)
    for ax, c in zip(axes.ravel(), clusters):
        inside = labels == c
        ax.scatter(xy[~inside, 0], xy[~inside, 1], s=.13, c=GRAY,
                   lw=0, alpha=.55, rasterized=True)
        ax.scatter(xy[inside, 0], xy[inside, 1], s=2.0, c=BLUE,
                   lw=0, rasterized=True)
        ax.set_xlim(lo[0]-pad[0], hi[0]+pad[0])
        ax.set_ylim(hi[1]+pad[1], lo[1]-pad[1])
        ax.set_aspect('equal', adjustable='box')
        ax.axis('off')
        ax.set_title(f'C{c} | n={inside.sum():,} | {100*inside.mean():.2f}%'
                     f' | T5={rare[inside].sum():,}', fontsize=8, loc='left', pad=2)
    for ax in axes.ravel()[len(clusters):]:
        ax.axis('off')
    fig.suptitle('All predicted clusters | native spatial coordinates | no histology overlay',
                 fontsize=11, x=.012, ha='left', y=.995)
    fig.savefig(folder/'ALL_CLUSTER_SPATIAL.png', dpi=dpi)
    plt.close(fig)


def marker_plot(means, fractions, clusters, genes, folder, dpi):
    need(len(genes) > 0, 'No measured genes in the pre-existing marker inventory')
    fig, ax = plt.subplots(figsize=(max(6.5, .40*len(genes)+2), max(6, .25*len(clusters)+1.5)))
    vmax = max(float(means.max()), .01)
    for i, c in enumerate(clusters):
        ax.scatter(np.arange(len(genes)), np.full(len(genes), i),
                   s=130*fractions[i], c=means[i], cmap=CMAP,
                   vmin=0, vmax=vmax, lw=.15, edgecolors='#537583')
    ax.set(xlim=(-.6, len(genes)-.4), ylim=(len(clusters)-.5, -.5))
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels(['C'+str(c) for c in clusters], fontsize=8)
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes, rotation=55, ha='right', fontsize=8)
    ax.tick_params(length=0, pad=3)
    fig.text(.08, .991, 'Measured panel genes | all clusters | no cell-type assignments',
             fontsize=10.5, va='top', ha='left')
    for spine in ax.spines.values():
        spine.set_color('#ADBDC6')
        spine.set_linewidth(.5)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, vmax), cmap=CMAP),
                     ax=ax, fraction=.03, pad=.03)
    cb.set_label('Mean log1p(panel-normalized counts)', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    for s in [.10, .50, 1.0]:
        ax.scatter([], [], s=130*s, c=BLUE, label=f'{100*s:.0f}%')
    ax.legend(title='Detected', frameon=False, ncol=3, fontsize=8, title_fontsize=8,
              loc='lower left', bbox_to_anchor=(0, 1.015), borderaxespad=0)
    fig.subplots_adjust(left=.08, right=.90, top=.90, bottom=.11)
    fig.savefig(folder/'MEASURED_MARKER_MATRIX.png', dpi=dpi)
    plt.close(fig)


def main(root, seed, dpi):
    base = root/'analysis'/DATASET
    prep = base/'prepare_v3'
    run = root/'runs'/DATASET/'scRareCell_v4'/f'seed_{seed}'
    out = base/'spatial_review_v5'/f'seed_{seed}'
    print('[VERIFY] Completed preparation and model files', flush=True)
    manifest(prep, 'MANIFEST.json')
    manifest(run, 'COMPLETED_MANIFEST.json')
    summary = load(run/'RUN_SUMMARY.json')
    guard = load(run/'CORE_RUNTIME_GUARDS.json')
    need(guard['completed'] and guard['dataset_calls'] and not guard['HVG_fallback_allowed'],
         'The guarded RNA core run is not complete')
    signature = dict(prepared_manifest_sha256=sha(prep/'MANIFEST.json'),
                     run_manifest_sha256=sha(run/'COMPLETED_MANIFEST.json'),
                     script_sha256=sha(__file__), seed=seed, dpi=dpi, policy=POLICY,
                     numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__)
    if out.exists():
        saved = manifest(out, 'MANIFEST.json')
        need(saved['inputs'] == signature, 'Existing review differs; no overwrite')
        print((out/'READBACK.txt').read_text())
        print('[REUSE VERIFIED]', out)
        return

    x = sparse.load_npz(prep/'RNA_COUNTS_PRIMARY.npz')
    m = pd.read_csv(prep/'metadata_HOLDOUT.csv.gz', dtype={'model_id': str, 'source_cell_id': str})
    g = pd.read_csv(prep/'GENES_ALL_5006.csv', dtype=str, keep_default_na=False)
    p = pd.read_csv(run/'aligned_predictions.csv', dtype=str, keep_default_na=False)
    need(x.shape == (62455, 5006) and len(m) == x.shape[0] and len(g) == x.shape[1], 'Unexpected input shape')
    need(sparse.isspmatrix_csr(x) and x.has_canonical_format, 'Expected canonical CSR')
    need(np.isfinite(x.data).all() and (x.data > 0).all() and (x.data == np.floor(x.data)).all(),
         'Not the prepared raw integer count matrix')
    need(m.model_id.is_unique and m.source_cell_id.is_unique and p.model_id.is_unique,
         'Duplicate cell IDs')
    need(set(m.model_id) == set(p.model_id), 'Prediction cell ID set differs')
    p = p.set_index('model_id').loc[m.model_id]
    need(p.source_cell_id.tolist() == m.source_cell_id.tolist(), 'Source cell-ID mapping differs')
    need(g.feature_id.is_unique and g.gene_symbol.is_unique and
         np.array_equal(integers(g.gene_column), np.arange(x.shape[1])), 'Gene index mismatch')
    lab, rare = integers(p.cluster), booleans(p.is_rare_pred)
    clusters = sorted(set(lab))
    need((lab >= 0).all() and len(clusters) == summary['n_clusters'] and
         len(m) == summary['n_cells'] and int(rare.sum()) == summary['n_rare_called'],
         'Model summary/predictions differ')
    for key in ['x_centroid', 'y_centroid', 'transcript_counts', 'nucleus_count', 'rna_genes_detected']:
        m[key] = pd.to_numeric(m[key], errors='raise')
        need(np.isfinite(m[key]).all(), 'Nonfinite metadata: '+key)
    logx, totals = normalize_observed_counts(x)
    detected = np.asarray(x.getnnz(axis=1)).ravel()
    need(np.array_equal(totals, m.transcript_counts) and np.array_equal(detected, m.rna_genes_detected),
         'RNA depth differs from metadata')
    hvg = set(pd.read_csv(run/'SELECTED_GENES.csv').gene.astype(str))
    need(len(hvg) == 2000 and hvg.issubset(set(g.gene_symbol)), 'Unexpected actual HVGs')
    print('[COMPUTE] Descriptive marker means for all clusters and all 5006 genes', flush=True)
    means, observed, sizes = [], [], []
    for c in clusters:
        q = lab == c
        sizes.append(int(q.sum()))
        means.append(np.asarray(logx[q].sum(axis=0, dtype=np.float64)).ravel()/q.sum())
        observed.append(np.asarray(x[q].getnnz(axis=0)).ravel())
    means, observed, sizes = np.asarray(means), np.asarray(observed), np.asarray(sizes)
    del logx
    grand = (means*sizes[:, None]).sum(0)
    nobs_total = observed.sum(0)
    normalized_total = len(m)
    stat_rows, all_genes, top = [], [], []
    nuclear = m.nucleus_count.to_numpy()
    for i, c in enumerate(clusters):
        q, n = lab == c, sizes[i]
        background = (grand-means[i]*n)/(normalized_total-n)
        delta = means[i]-background
        table = pd.DataFrame(dict(cluster=int(c), gene=g.gene_symbol, feature_id=g.feature_id,
            cluster_n=int(n), observed_in=observed[i], detection_in=observed[i]/n,
            detection_out=(nobs_total-observed[i])/(normalized_total-n),
            mean_log_in=means[i], mean_log_out=background, mean_log_difference=delta,
            used_in_model=g.gene_symbol.isin(hvg)))
        all_genes.append(table)
        eligible = table[(table.observed_in >= max(5, math.ceil(.1*n))) & (table.mean_log_difference > 0)]
        ranked = eligible.sort_values(['mean_log_difference','gene'], ascending=[False, True], kind='stable').head(10)
        top.append(ranked)
        stat_rows.append(dict(cluster=int(c), n_cells=int(n), fraction=float(n/len(m)),
            n_T5_rare=int(rare[q].sum()), median_RNA=float(np.median(totals[q])),
            median_genes=float(np.median(detected[q])),
            zero_nucleus_n=int((nuclear[q] == 0).sum()),
            zero_nucleus_percent=float(100*(nuclear[q] == 0).mean()),
            multiple_nuclei_n=int((nuclear[q] > 1).sum()),
            top_descriptive_genes=';'.join(ranked.gene.head(5))))
    stats = pd.DataFrame(stat_rows)
    sweeps = []
    for t in POLICY['thresholds_for_reporting_only']:
        selected = sizes/len(m) < t
        members = np.isin(lab, np.asarray(clusters)[selected])
        sweeps.append(dict(size_fraction_cutoff=t, clusters=int(selected.sum()),
            cells_in_size_set=int(members.sum()), fraction_of_all=float(members.mean()),
            original_T5_rare_in_size_set=int((rare & members).sum()),
            T5_rerun=False, original_calls_modified=False))
    size_table = pd.DataFrame(sweeps)
    markers = pd.read_csv(prep/'MARKERS_AFTER_QC.csv', dtype={'gene': str}, keep_default_na=False)
    need(markers.gene.is_unique, 'Duplicate marker inventory')
    marker_names = [name for name in markers.gene if name in set(g.gene_symbol)]
    index = pd.Index(g.gene_symbol).get_indexer(marker_names)
    need((index >= 0).all(), 'Marker gene mapping failed')
    all_genes = pd.concat(all_genes, ignore_index=True)
    marker_table = all_genes[all_genes.gene.isin(marker_names)].copy()
    seg = pd.crosstab(pd.Series(lab, name='cluster'), m.segmentation_method)
    seg_share = seg.div(seg.sum(axis=1), axis=0)
    global_seg = m.segmentation_method.value_counts().div(len(m))
    ratio = seg_share.div(global_seg, axis=1)
    small = stats[stats.fraction < .01]
    report = dict(status='DIAGNOSTIC_ONLY_NO_CELL_IDENTITIES', seed=seed,
        n_cells=len(m), n_clusters=len(clusters), original_T5_rare_cells=int(rare.sum()),
        original_T5_rare_fraction=float(rare.mean()),
        cells_in_final_clusters_below_5pct=int(stats.loc[stats.fraction < .05, 'n_cells'].sum()),
        cells_in_final_clusters_below_1pct=int(small.n_cells.sum()),
        global_zero_nucleus_percent=float(100*(nuclear == 0).mean()),
        missing_marker_names=[name for name in markers.gene if name not in marker_names],
        expression_plot_includes_RNA_zeros=True, method_parameters_changed=False,
        spatial_or_marker_based_cell_selection=False, biological_F1_computed=False,
        no_model_rerun=True, no_UMAP=True, H_and_E_registration_verified=False)
    text = ('=== ORIGINAL OUTPUT: NOT A VALIDATED RARE-CELL CASE YET ===\n'
        + json.dumps(report, indent=2)
        + '\n\n=== SIZE SENSITIVITY: FROZEN LABELS ONLY; NOT NEW T5 RESULTS ===\n'
        + size_table.round(5).to_string(index=False)
        + '\n\n=== ALL CLUSTERS: DESCRIPTIVE RNA PROFILES, NOT ANNOTATIONS ===\n'
        + stats.round(4).to_string(index=False)
        + '\n\n=== SMALLEST CLUSTERS (<1% FOR REVIEW ONLY) ===\n'
        + small.round(4).to_string(index=False)
        + '\n\nMarkers may be model features; no independent validation or DE significance.\n'
          'Cluster-size rarity and total rare-call fraction are different quantities.\n'
          'Physical coordinates are aligned by cell ID, not embeddings_fused.npy row order.\n')
    out.parent.mkdir(parents=True, exist_ok=True)
    need(shutil.disk_usage(out.parent).free > 512*1024**2, 'Need 512 MiB free disk')
    stage = Path(tempfile.mkdtemp(prefix='review_v5_', dir=out.parent))
    try:
        dump(stage/'REVIEW_PROTOCOL.json', POLICY)
        dump(stage/'REVIEW_SUMMARY.json', report)
        stats.to_csv(stage/'ALL_CLUSTER_REVIEW.csv', index=False)
        size_table.to_csv(stage/'POSTHOC_SIZE_SENSITIVITY.csv', index=False)
        all_genes.to_csv(stage/'ALL_GENE_DESCRIPTIVE_CONTRASTS.csv.gz', index=False)
        pd.concat(top, ignore_index=True).to_csv(stage/'TOP10_DESCRIPTIVE_GENES.csv', index=False)
        marker_table.to_csv(stage/'MEASURED_MARKER_SOURCE_DATA.csv', index=False)
        seg.to_csv(stage/'SEGMENTATION_COUNTS.csv')
        seg_share.to_csv(stage/'SEGMENTATION_FRACTIONS.csv')
        ratio.to_csv(stage/'SEGMENTATION_RATIO_TO_GLOBAL.csv')
        display = m[['model_id','source_cell_id','x_centroid','y_centroid','segmentation_method','nucleus_count']].copy()
        display['cluster'] = lab
        display['original_T5_rare'] = rare
        display.to_csv(stage/'ALL_CELL_SPATIAL_DATA.csv.gz', index=False)
        (stage/'READBACK.txt').write_text(text, encoding='utf-8')
        print('[DRAW] All-cluster spatial facets and measured-marker matrix', flush=True)
        spatial_maps(m, lab, rare, clusters, stage, dpi)
        marker_plot(means[:, index], observed[:, index]/sizes[:, None], clusters, marker_names, stage, dpi)
        shutil.copy2(__file__, stage/'review_source.py')
        with zipfile.ZipFile(stage/'REVIEW_TO_SHARE.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            for name in ['READBACK.txt','ALL_CLUSTER_SPATIAL.png','MEASURED_MARKER_MATRIX.png',
                         'ALL_CLUSTER_REVIEW.csv','TOP10_DESCRIPTIVE_GENES.csv',
                         'REVIEW_PROTOCOL.json','REVIEW_SUMMARY.json']:
                z.write(stage/name, arcname=name)
        # Recheck sources actually used, as well as manifests, before publishing.
        for folder, mfname in [(prep, 'MANIFEST.json'), (run, 'COMPLETED_MANIFEST.json')]:
            manifest(folder, mfname)
        need(sha(prep/'MANIFEST.json') == signature['prepared_manifest_sha256'] and
             sha(run/'COMPLETED_MANIFEST.json') == signature['run_manifest_sha256'],
             'Source manifest changed during review')
        hs = {p.name: sha(p) for p in stage.iterdir() if p.is_file()}
        dump(stage/'MANIFEST.json', dict(inputs=signature, outputs=hs))
        need(not out.exists(), 'Concurrent output exists; refusing overwrite')
        stage.rename(out)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(text)
    print('[OUTPUT]', out)
    print('[UPLOAD BUNDLE]', out/'REVIEW_TO_SHARE.zip')
    print(f'[UNCHANGED] Original {int(rare.sum())} rare calls are NOT rewritten or filtered.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fig7', type=Path, default=Path(DEFAULT))
    p.add_argument('--seed', type=int, choices=[42], default=42)
    p.add_argument('--dpi', type=int, default=220)
    a = p.parse_args()
    need(150 <= a.dpi <= 450, 'Use 150-450 dpi for these diagnostic figures')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'savefig.facecolor':'white'})
    main(a.fig7.resolve(), a.seed, a.dpi)

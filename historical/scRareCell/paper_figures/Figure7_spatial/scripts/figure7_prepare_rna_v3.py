#!/usr/bin/env python3
"""Local-only, label-blind raw RNA preparation. No training or normalization."""
import argparse, ast, hashlib, json, shutil, tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import h5py

DEFAULT = '/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial'
DATASET = 'XeniumPrime5K_MouseBrain_XOA300'
POLICY = {
    'version': 'RNA_QC_v3',
    'primary_min_transcripts': 100,
    'primary_min_detected_genes': 50,
    'primary_positive_cell_area': True,
    'nucleus_number_used_for_primary_exclusion': False,
    'single_nucleus_sensitivity': 'primary_pass AND nucleus_count == 1',
    'gene_filter_before_core': 'none; all 5006 Gene Expression features',
    'ROI_filter': False,
    'marker_based_cell_selection': False,
    'coordinates_in_model': False,
    'normalization_before_core': False,
    'note': 'Exploratory technical QC fixed before model results; not a 10x official cutoff.'
}


def need(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding='utf-8')


def verify_outputs(folder):
    manifest = load(folder / 'MANIFEST.json')
    for name, digest in manifest['outputs'].items():
        p = (folder / name).resolve()
        need(folder.resolve() in p.parents and p.is_file(), 'Missing audit file: ' + name)
        need(sha(p) == digest, 'Audit file changed: ' + name)
    return manifest


def numeric(meta, name, allow_na=False):
    need(name in meta, 'Missing metadata: ' + name)
    a = pd.to_numeric(meta[name], errors='raise').to_numpy(float)
    need(not np.isinf(a).any(), 'Infinite ' + name)
    if not allow_na:
        need(np.isfinite(a).all(), 'Missing/nonfinite ' + name)
    return a


def qc_flags(x, m):
    count = np.asarray(x.sum(axis=1, dtype=np.int64)).ravel()
    ngene = np.asarray(x.getnnz(axis=1)).ravel()
    need(np.array_equal(count, numeric(m, 'transcript_counts')), 'RNA sums differ')
    need(np.array_equal(ngene, numeric(m, 'rna_genes_detected')), 'Detected genes differ')
    for k in ['x_centroid', 'y_centroid']:
        numeric(m, k)
    area = numeric(m, 'cell_area')
    nuc = numeric(m, 'nucleus_count')
    na = numeric(m, 'nucleus_area', allow_na=True)
    need(((nuc >= 0) & (nuc == np.floor(nuc))).all(), 'Invalid nucleus_count')
    need(np.array_equal(np.isnan(na), nuc == 0),
         'Missing nucleus_area does not exactly match zero-nucleus cells')
    primary = (count >= 100) & (ngene >= 50) & (area > 0)
    q = pd.DataFrame({
        'raw_row_0based': np.arange(len(m)),
        'model_id': ['cell_' + str(i) for i in range(len(m))],
        'source_cell_id': m.cell_id.astype(str),
        'rna_counts': count, 'n_genes': ngene,
        'fail_low_counts': count < 100,
        'fail_low_genes': ngene < 50,
        'fail_area': area <= 0,
        'zero_nucleus': nuc == 0,
        'multiple_nuclei': nuc > 1,
        'primary_pass': primary,
        'single_nucleus_sensitivity_pass': primary & (nuc == 1)
    })
    failcols = ['fail_low_counts', 'fail_low_genes', 'fail_area']
    q['exclusion_reason'] = [
        ';'.join(k for k, flag in zip(failcols, flags) if flag)
        for flags in q[failcols].to_numpy(bool)
    ]
    return q


def inspect_core(repo, dest):
    """Read/copy source text only. Never import or execute the model."""
    files = [repo / 'run_rarecell.py']
    if (repo / 'data').is_dir():
        files += sorted((repo / 'data').glob('*.py'))
    excerpts, flags, signatures = [], [], {}
    keys = ('read_h5ad', 'filter_cells', 'filter_genes', 'highly_variable',
            'n_top_genes', 'normalize_total', 'log1p', 'StandardScaler',
            'toarray', 'cell_id', 'obs_names')
    for p in files:
        if not p.is_file():
            excerpts.append('[MISSING] ' + str(p))
            continue
        text = p.read_text(encoding='utf-8')
        rel = p.relative_to(repo)
        signatures[str(p)] = sha(p)
        out = dest / 'core_snapshot' / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        tree = ast.parse(text)
        if p.name == 'run_rarecell.py':
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == 'add_argument':
                        flags.append(ast.get_source_segment(text, node))
        lines = text.splitlines()
        wanted = set()
        for i, line in enumerate(lines):
            if any(k in line for k in keys):
                wanted.update(range(max(0, i-2), min(len(lines), i+4)))
        excerpts.append('\n=== ' + str(rel) + ' ===')
        excerpts += [f'{i+1}: {lines[i]}' for i in sorted(wanted)]
    report = {'source_sha256': signatures, 'argparse_statements': flags,
              'executed': False, 'preprocess_contract_verified': False,
              'status': 'STATIC_SOURCE_CAPTURE_ONLY'}
    dump(dest / 'CORE_INTERFACE.json', report)
    content = ('=== ARGUMENT DECLARATIONS ===\n' + '\n'.join(flags)
               + '\n\n=== DATA-LOADING / PREPROCESSING EXCERPTS ===\n'
               + '\n'.join(excerpts))
    (dest / 'CORE_INTERFACE.txt').write_text(content, encoding='utf-8')
    return report


def main(root):
    base = root / 'analysis' / DATASET
    src = base / 'audit_v2'
    out = base / 'prepare_v3'
    need(src.is_dir(), 'Missing completed audit_v2')
    print('[VERIFY] Existing audited files', flush=True)
    mf = verify_outputs(src)
    for path, digest in mf['inputs']['files'].items():
        need(Path(path).is_file() and sha(path) == digest, 'Raw source changed: ' + path)
    sig = {'audit_manifest_sha256': sha(src / 'MANIFEST.json'),
           'script_sha256': sha(__file__)}
    if out.exists():
        old = verify_outputs(out)
        need(old['inputs'] == sig and load(out/'PROTOCOL.json') == POLICY,
             'Existing preparation differs; no overwrite')
        for p, h in load(out/'CORE_INTERFACE.json')['source_sha256'].items():
            need(Path(p).is_file() and sha(p) == h, 'Captured core changed: ' + p)
        print((out/'READBACK.txt').read_text())
        print('[REUSE VERIFIED]', out)
        return

    x = sparse.load_npz(src / 'RNA_COUNTS_ALL_CELLS.npz')
    need(sparse.isspmatrix_csr(x) and x.has_canonical_format, 'Expected canonical CSR')
    need(x.shape == (63173, 5006), 'Unexpected matrix snapshot')
    need(np.isfinite(x.data).all() and (x.data > 0).all()
         and (x.data == np.floor(x.data)).all(), 'Expected positive stored integer counts')
    m = pd.read_csv(src/'CELL_METADATA_HOLDOUT.csv.gz', dtype={'cell_id': str})
    g = pd.read_csv(src/'GENES.csv', dtype=str, keep_default_na=False)
    need(len(m) == x.shape[0] and len(g) == x.shape[1], 'Metadata shape mismatch')
    need(m.cell_id.is_unique and g.feature_id.is_unique and g.gene_symbol.is_unique,
         'Duplicate cell/gene IDs')
    need((g.gene_symbol.str.len() > 0).all(), 'Empty gene names')
    need(np.array_equal(pd.to_numeric(g.gene_column).to_numpy(), np.arange(x.shape[1])),
         'Gene columns are not in the audited order')

    # Confirm order against the original H5 barcode/feature arrays, not just row counts.
    home = root / 'sources' / DATASET
    selection = load(home / 'SELECTION.json')
    paths = {}
    for role in ('matrix', 'panel'):
        p = (home/'raw'/selection['files'][role]['local_name']).resolve()
        need(str(p) in mf['inputs']['files'] and sha(p) == mf['inputs']['files'][str(p)],
             'Original raw source not verified: ' + role)
        paths[role] = p
    def strings(a):
        return [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in a]
    with h5py.File(paths['matrix'], 'r') as h:
        need(strings(h['matrix/barcodes'][:]) == m.cell_id.tolist(), 'Raw cell order changed')
        f = h['matrix/features']
        ft = np.asarray(strings(f['feature_type'][:]))
        keepgene = ft == 'Gene Expression'
        need(np.asarray(strings(f['id'][:]))[keepgene].tolist() == g.feature_id.tolist(),
             'Raw gene ID order changed')
        need(np.asarray(strings(f['name'][:]))[keepgene].tolist() == g.gene_symbol.tolist(),
             'Raw gene symbol order changed')

    panel = load(paths['panel'])
    payload = panel.get('payload', panel)
    targets = payload.get('targets')
    need(isinstance(targets, list), 'gene_panel.json schema needs review')
    declared = []
    for t in targets:
        typ = t.get('type', {})
        if typ.get('descriptor') == 'gene':
            a = typ.get('data', {})
            need('id' in a and 'name' in a, 'Incomplete panel gene target')
            declared.append((str(a['id']), str(a['name'])))
    panelg = pd.DataFrame(declared, columns=['feature_id', 'panel_symbol'])
    need(panelg.feature_id.is_unique and set(panelg.feature_id) == set(g.feature_id),
         'Panel and matrix gene ID sets do not agree; no guessing aliases')
    mapping = g.merge(panelg, on='feature_id', how='left', validate='one_to_one', sort=False)
    mapping['symbol_agrees'] = mapping.gene_symbol == mapping.panel_symbol

    q = qc_flags(x, m)
    # ID-level boundary consistency. This is not exact-mask or image-registration QC.
    for name, is_nucleus in [('cell_boundaries_ID_AUDIT.csv', False),
                             ('nucleus_boundaries_ID_AUDIT.csv', True)]:
        b = pd.read_csv(src/name, dtype={'cell_id': str})
        need(b.cell_id.is_unique and set(b.cell_id) == set(m.cell_id),
             'Boundary audit ID mismatch')
        b = b.set_index('cell_id').loc[m.cell_id]
        nv = pd.to_numeric(b.n_vertices, errors='raise').to_numpy(float)
        missing = np.isnan(nv)
        expected = q.zero_nucleus.to_numpy() if is_nucleus else np.zeros(len(m), bool)
        need(np.array_equal(missing, expected), 'Missing boundary ID set is inconsistent: ' + name)
        need((nv[~missing] >= 3).all(), 'Degenerate boundary polygons')

    keep = q.primary_pass.to_numpy(bool)
    need(keep.any(), 'No cells pass frozen QC')
    # No depth quantile cut, marker/ROI cut, nuclear-number cut, or gene selection.
    y = x[keep].tocsr()
    need(y.data.max() <= np.iinfo(np.int32).max, 'Counts exceed int32')
    y = y.astype(np.int32)
    fullids = q.model_id.to_numpy()
    geneobs = np.asarray(y.getnnz(axis=0)).ravel()
    genesum = np.asarray(y.sum(axis=0, dtype=np.int64)).ravel()
    gs = g.copy()
    gs['n_detected_primary'] = geneobs
    gs['sum_counts_primary'] = genesum
    gs['all_zero_in_primary'] = geneobs == 0
    retained = m.loc[keep].copy().reset_index(drop=True)
    retained.insert(0, 'model_id', fullids[keep])
    retained['source_cell_id'] = retained.cell_id
    retained['primary_raw_row_0based'] = q.loc[keep, 'raw_row_0based'].to_numpy()
    retained['single_nucleus_sensitivity_pass'] = q.loc[keep, 'single_nucleus_sensitivity_pass'].to_numpy()

    per_method = q.copy()
    per_method['segmentation_method'] = m.segmentation_method.astype(str)
    seg = per_method.groupby('segmentation_method', sort=True).agg(
        raw_n=('primary_pass', 'size'), primary_n=('primary_pass', 'sum'),
        single_nucleus_n=('single_nucleus_sensitivity_pass', 'sum'),
        zero_nucleus_raw=('zero_nucleus', 'sum'), multiple_nuclei_raw=('multiple_nuclei', 'sum')
    ).reset_index()
    marker = pd.read_csv(src/'MARKER_PANEL_AUDIT.csv', keep_default_na=False)
    rows = []
    for name in marker.gene.drop_duplicates():
        hit = np.flatnonzero(g.gene_symbol.to_numpy() == name)
        rows.append(dict(gene=name, status='ON_PANEL' if len(hit) else 'NOT_MEASURED',
                         primary_detected=int(geneobs[hit[0]]) if len(hit) else None,
                         primary_counts=int(genesum[hit[0]]) if len(hit) else None))
    marker_after = pd.DataFrame(rows)

    # Import only the installed AnnData writer, never the model.
    try:
        import anndata as ad
    except ImportError as e:
        raise RuntimeError('Use the existing rarecell_env interpreter with anndata; no auto-install.') from e
    need(shutil.disk_usage(base).free > 2 * 1024**3, 'Need 2 GiB free disk for prepared output')
    stage = Path(tempfile.mkdtemp(prefix='prepare_v3_', dir=base))
    try:
        dump(stage/'PROTOCOL.json', POLICY)
        q.to_csv(stage/'QC_ALL_CELLS.csv.gz', index=False)
        q.loc[~keep].to_csv(stage/'EXCLUDED_CELLS.csv', index=False)
        retained.to_csv(stage/'metadata_HOLDOUT.csv.gz', index=False)
        gs.to_csv(stage/'GENES_ALL_5006.csv', index=False)
        seg.to_csv(stage/'QC_BY_SEGMENTATION.csv', index=False)
        mapping.to_csv(stage/'PANEL_MATRIX_GENE_MAPPING.csv', index=False)
        marker_after.to_csv(stage/'MARKERS_AFTER_QC.csv', index=False)
        sparse.save_npz(stage/'RNA_COUNTS_PRIMARY.npz', y, compressed=True)
        np.save(stage/'SINGLE_NUCLEUS_SENSITIVITY_MASK.npy',
                retained.single_nucleus_sensitivity_pass.to_numpy(bool), allow_pickle=False)
        a = ad.AnnData(X=y, obs=pd.DataFrame(index=pd.Index(fullids[keep], name=None)),
                       var=pd.DataFrame(index=pd.Index(g.gene_symbol, name=None)))
        a.write_h5ad(stage/'model_input_raw.h5ad', compression='gzip')
        del a
        check = ad.read_h5ad(stage/'model_input_raw.h5ad')
        need(check.shape == y.shape and check.obs_names.tolist() == fullids[keep].tolist()
             and check.var_names.tolist() == g.gene_symbol.tolist(), 'H5AD identity mismatch')
        need(len(check.obs.columns) == len(check.var.columns) == 0
             and not check.obsm and not check.obsp and not check.uns
             and not check.layers and check.raw is None, 'Unexpected metadata in model H5AD')
        need(sparse.issparse(check.X) and (check.X != y).nnz == 0, 'H5AD raw counts differ')
        del check
        repo = root.parent.parent
        need(repo.name == 'scRareCell', 'Unexpected project root path')
        core = inspect_core(repo, stage)
        summary = dict(
            status='RAW_RNA_PREPARED_PENDING_CORE_PREFLIGHT', n_raw_cells=len(m),
            n_primary_cells=int(keep.sum()), n_excluded=int((~keep).sum()),
            n_input_genes=y.shape[1], all_zero_genes_retained=int((geneobs == 0).sum()),
            exclusion_counts_nonexclusive={k: int(q[k].sum()) for k in ['fail_low_counts','fail_low_genes','fail_area']},
            primary_zero_nucleus=int((keep & q.zero_nucleus.to_numpy()).sum()),
            primary_multiple_nuclei=int((keep & q.multiple_nuclei.to_numpy()).sum()),
            single_nucleus_sensitivity_cells=int(q.single_nucleus_sensitivity_pass.sum()),
            median_counts_primary=float(q.loc[keep,'rna_counts'].median()),
            median_genes_primary=float(q.loc[keep,'n_genes'].median()),
            panel_gene_ID_match_count=len(g), panel_symbol_mismatches=int((~mapping.symbol_agrees).sum()),
            nucleus_metadata_boundary_ID_consistent=True,
            primary_QC_uses_nuclear_number=False, model_obs_columns=[], model_obsm_keys=[],
            H5AD_reopened_exact_counts=True, counts_normalized=False,
            genes_selected_by_marker=False, ROI_cropped=False,
            RNA_core_executed=False, ready_for_training=False,
            core_status=core['status'], packages={'numpy': np.__version__, 'pandas': pd.__version__, 'anndata': ad.__version__},
            notes=['Primary QC is exploratory, not an official 10x threshold.',
                   '5006 is the raw input gene count, not the core-selected HVG count.',
                   'Core filtering/HVG and ID preservation still require preflight.',
                   'No inferred cell types or rare-cell performance yet.']
        )
        dump(stage/'PREPARE_SUMMARY.json', summary)
        text = ('=== FIGURE7 PRIMARY RNA PREPARATION ===\n' + json.dumps(summary, indent=2, ensure_ascii=False)
                + '\n\n=== QC BY SEGMENTATION ===\n' + seg.to_string(index=False)
                + '\n\n=== FIXED MARKER INVENTORY AFTER QC (NOT CELL ANNOTATION) ===\n'
                + marker_after.to_string(index=False)
                + '\n\n=== STATIC CORE INTERFACE ===\n' + (stage/'CORE_INTERFACE.txt').read_text())
        (stage/'READBACK.txt').write_text(text, encoding='utf-8')
        shutil.copy2(__file__, stage/'prepare_source.py')
        verify_outputs(src)
        for role, path in paths.items():
            need(sha(path) == mf['inputs']['files'][str(path)], 'Raw source changed: ' + role)
        need(sha(src/'MANIFEST.json') == sig['audit_manifest_sha256'], 'Audit manifest changed')
        for p, h in core['source_sha256'].items():
            need(sha(p) == h, 'Core changed during preparation')
        outputs = {str(p.relative_to(stage)): sha(p) for p in stage.rglob('*') if p.is_file()}
        dump(stage/'MANIFEST.json', {'inputs': sig, 'outputs': outputs})
        need(not out.exists(), 'Concurrent preparation exists; refusing overwrite')
        stage.rename(out)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(text)
    print('\n[H5AD]', out/'model_input_raw.h5ad')
    print('[READBACK]', out/'READBACK.txt')
    print('[DONE] No model training, download, or original-file modifications.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fig7', type=Path, default=Path(DEFAULT))
    args = p.parse_args()
    main(args.fig7.resolve())

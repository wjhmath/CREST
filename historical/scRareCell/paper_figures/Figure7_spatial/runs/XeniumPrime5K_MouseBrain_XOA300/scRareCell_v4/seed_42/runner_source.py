#!/usr/bin/env python3
"""Run frozen scRareCell with observational input guards; no new preprocessing.
The child executes the existing entrypoint. Hooks call the original operations,
record their outputs, and abort on a contract violation instead of changing data.
"""
import argparse, functools, hashlib, importlib, json, os, runpy, shutil
import subprocess, sys, traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DEFAULT = '/home/liyang/BioJiaheWang/RARECELL/scRareCell/paper_figures/Figure7_spatial'
DATASET = 'XeniumPrime5K_MouseBrain_XOA300'
PARAMS = dict(phase1_epochs=30, phase2_epochs=30, batch_size=256, lr=0.2,
              temperature=0.5, tag_num=50, num_workers=0, n_hvg=2000,
              n_gini=0, z_dim=128, mask_prob=0.3, prune_percent=0.75,
              random_prune_percent=0, rare_threshold=0.05,
              print_freq=20, save_freq=999)


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                              allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def fingerprint(x):
    """Float32, chunked: no full dense copy is created just for hashing."""
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    h = hashlib.sha256(str(tuple(x.shape)).encode())
    for start in range(0, len(x), 1024):
        b = np.ascontiguousarray(x[start:start + 1024], dtype=np.float32)
        need(np.isfinite(b).all(), 'Nonfinite model tensor')
        h.update(b.tobytes())
    return h.hexdigest()


def paths(root, seed):
    repo = root.parent.parent
    need(repo.name == 'scRareCell', 'Unexpected project path')
    prep = root/'analysis'/DATASET/'prepare_v3'
    run = root/'runs'/DATASET/'scRareCell_v4'
    return repo, prep, run, run/f'seed_{seed}'


def verify_prepared(prep):
    mf = load(prep/'MANIFEST.json')
    for name, h in mf['outputs'].items():
        p = (prep/name).resolve()
        need(prep.resolve() in p.parents and sha(p) == h,
             'Prepared file changed: ' + name)
    core = load(prep/'CORE_INTERFACE.json')['source_sha256']
    need(core, 'Missing captured core hashes')
    for p, h in core.items():
        need(sha(p) == h, 'Core changed since prepare_v3: ' + p)
    return sha(prep/'MANIFEST.json')


def command(repo, prep, target, seed):
    cmd = [str(repo/'run_rarecell.py'), f'XeniumPrime5K_RNA_s{seed}',
           '--data_path', str(prep/'model_input_raw.h5ad'),
           '--save_dir', str(target/'model'), '--seed', str(seed)]
    for key, val in PARAMS.items():
        cmd += ['--'+key, str(val)]
    return cmd


class StopCore(BaseException):
    """Not swallowed by the core's 'except Exception' HVG fallback."""


def child(root, seed):
    import anndata as ad
    import scanpy as sc
    import torch
    from sklearn.preprocessing import StandardScaler

    repo, prep, run, target = paths(root, seed)
    saved = load(target/'RUN_INPUT.json')
    need(verify_prepared(prep) == saved['prepared_manifest_sha256'], 'Input signature differs')
    for p, h in saved['core_sha256'].items():
        need(sha(p) == h, 'Frozen core changed before child execution')
    need(torch.cuda.is_available(), 'CUDA unavailable')

    a = ad.read_h5ad(prep/'model_input_raw.h5ad', backed='r')
    ids, allgenes = a.obs_names.tolist(), a.var_names.tolist()
    need(a.shape == (62455, 5006) and not len(a.obs.columns)
         and not len(a.obsm), 'Not the prepared label-blind input')
    a.file.close()
    state = {'completed': False, 'dataset_calls': [],
             'HVG_fallback_allowed': False, 'core_file_modified': False}
    current = [None]
    selected_order = []
    hvgs = []
    initial_tensor = []

    def guard(ok, msg):
        if not bool(ok):
            raise StopCore(msg)

    def aligned(a):
        guard(a.obs_names.tolist() == ids, 'Cell rows changed during preprocessing')

    def wrap(name, function):
        original = getattr(sc.pp, name)
        @functools.wraps(original)
        def observed(a, *aa, **kw):
            if current[0] is None:
                return original(a, *aa, **kw)
            return function(original, a, aa, kw)
        setattr(sc.pp, name, observed)

    def hvg(original, a, aa, kw):
        aligned(a)
        guard(kw.get('flavor') == 'seurat_v3'
              and kw.get('n_top_genes') == 2000
              and kw.get('batch_key') is None, 'Unexpected HVG protocol')
        v = a.X.data if sparse.issparse(a.X) else np.asarray(a.X)
        guard(np.isfinite(v).all() and (v >= 0).all()
              and (v == np.floor(v)).all(), 'HVG input is not raw integer counts')
        try:
            result = original(a, *aa, **kw)
        except Exception as e:
            raise StopCore('seurat_v3 HVG failed; no silent variance fallback: '+str(e)) from e
        chosen = a.var_names[np.asarray(a.var['highly_variable'], bool)].tolist()
        guard(len(chosen) == 2000, 'HVG count differs from 2000')
        current[0]['hvg'] = chosen
        if not hvgs:
            hvgs.extend(chosen)
        guard(set(chosen) == set(hvgs), 'HVGs differ across dataset constructions')
        return result

    def norm(original, a, aa, kw):
        aligned(a)
        selected = a.var_names.tolist()
        guard(current[0]['hvg'] is not None and len(selected) == 2000
              and set(selected) == set(hvgs), 'Gene subset differs from selected HVGs')
        guard(kw.get('target_sum') == 10000, 'Normalization protocol changed')
        if not selected_order:
            selected_order.extend(selected)
        guard(selected == selected_order, 'Model gene order changed')
        result = original(a, *aa, **kw)
        current[0]['normalized'] = True
        return result

    def log1p(original, a, aa, kw):
        guard(current[0]['normalized'], 'log1p before normalization')
        aligned(a)
        result = original(a, *aa, **kw)
        current[0]['logged'] = True
        return result

    wrap('highly_variable_genes', hvg)
    wrap('normalize_total', norm)
    wrap('log1p', log1p)
    scaler_fit = StandardScaler.fit_transform

    @functools.wraps(scaler_fit)
    def scale(self, x, *aa, **kw):
        result = scaler_fit(self, x, *aa, **kw)
        if current[0] is not None:
            guard(current[0]['logged'] and result.shape == (62455, 2000),
                  'Unexpected StandardScaler step')
            current[0]['scaled_sha256'] = fingerprint(result)
        return result
    StandardScaler.fit_transform = scale

    sys.path.insert(0, str(repo))
    module = importlib.import_module('data.sc_dataset')
    need(Path(module.__file__).resolve() == (repo/'data/sc_dataset.py').resolve(),
         'Imported wrong dataset module')
    cls = getattr(module, 'ScDataset', None)
    need(cls is not None, 'Expected ScDataset class is absent')
    original_init = cls.__init__

    @functools.wraps(original_init)
    def init(self, *aa, **kw):
        guard(current[0] is None, 'Unexpected nested dataset construction')
        trace = dict(hvg=None, normalized=False, logged=False, scaled_sha256=None)
        current[0] = trace
        try:
            original_init(self, *aa, **kw)
            guard(self.data.shape == (62455, 2000), 'Model tensor rows/features differ')
            h = fingerprint(self.data)
            guard(trace['scaled_sha256'] == h, 'Dataset tensor differs from scaler output')
            labels = self.targets
            if hasattr(labels, 'detach'):
                labels = labels.detach().cpu().numpy()
            guard(len(np.unique(labels)) == 1, 'Unexpected biological labels in model dataset')
            if not initial_tensor:
                initial_tensor.append(h)
            guard(h == initial_tensor[0], 'Train/eval processed matrices differ')
            state['dataset_calls'].append(dict(n_cells=62455, n_genes=2000,
                row_IDs_preserved=True, preprocessing='seurat_v3 -> core normalize_total/log1p -> StandardScaler',
                tensor_sha256=h, placeholder_classes=1))
            pd.DataFrame({'model_gene_column': range(2000), 'gene': selected_order,
                'raw_gene_column': pd.Index(allgenes).get_indexer(selected_order)}).to_csv(
                    target/'SELECTED_GENES.csv', index=False)
            dump(target/'CORE_RUNTIME_GUARDS.json', state)
            print('[CORE INPUT PASS] 62455 cells x 2000 HVGs; exact ID order; no HVG fallback', flush=True)
        finally:
            current[0] = None
    cls.__init__ = init

    sys.argv = command(repo, prep, target, seed)
    os.chdir(repo)
    try:
        try:
            runpy.run_path(str(repo/'run_rarecell.py'), run_name='__main__')
        except SystemExit as e:
            if e.code not in (None, 0):
                raise
        guard(len(state['dataset_calls']) > 0, 'Dataset guard was not invoked')
        state['completed'] = True
    except BaseException as e:
        state['error'] = type(e).__name__ + ': ' + str(e)
        raise
    finally:
        dump(target/'CORE_RUNTIME_GUARDS.json', state)


def booleans(s):
    t = s.astype(str).str.strip().str.lower()
    need(t.isin(['true', 'false', '1', '0', '1.0', '0.0']).all(), 'Invalid rare flags')
    return t.isin(['true', '1', '1.0']).to_numpy()


def summarize(prep, target, seed):
    from sklearn.metrics import normalized_mutual_info_score
    guard = load(target/'CORE_RUNTIME_GUARDS.json')
    need(guard['completed'] and guard['dataset_calls'], 'Runtime guards did not complete')
    fs = list((target/'model').rglob('result.csv'))
    need(len(fs) == 1, 'Expected one result.csv')
    d = pd.read_csv(fs[0], dtype=str, keep_default_na=False)
    m = pd.read_csv(prep/'metadata_HOLDOUT.csv.gz', dtype={'model_id': str, 'source_cell_id': str})
    need({'cell_id_obs', 'predicted_cluster', 'is_rare_pred'}.issubset(d), 'Unexpected result schema')
    need(d.cell_id_obs.is_unique and d.cell_id_obs.tolist() == m.model_id.tolist(),
         'Result obs IDs/order differ; do not attach coordinates')
    v = pd.to_numeric(d.predicted_cluster, errors='raise').to_numpy(float)
    need(np.isfinite(v).all() and (v == np.floor(v)).all(), 'Invalid cluster labels')
    labels = v.astype(int)
    rare = booleans(d.is_rare_pred)
    for name, expected in [('predictions.npy', labels), ('is_rare_pred.npy', rare)]:
        p = fs[0].parent/name
        if p.exists():
            need(np.array_equal(np.load(p, allow_pickle=False).reshape(-1), expected), name+' differs')
    dims = {}
    for name in ['embeddings_cl.npy', 'embeddings_fused.npy']:
        found = list((target/'model').rglob(name))
        need(len(found) == 1, 'Missing/ambiguous '+name)
        z = np.load(found[0], mmap_mode='r', allow_pickle=False)
        need(z.ndim == 2 and z.shape[0] == len(m) and z.shape[1] > 0
             and np.isfinite(z).all(), 'Invalid '+name)
        dims[name] = list(z.shape)
    rows = []
    nc = pd.to_numeric(m.nucleus_count).to_numpy(float)
    depth = pd.to_numeric(m.transcript_counts).to_numpy(float)
    genes = pd.to_numeric(m.rna_genes_detected).to_numpy(float)
    for c in sorted(set(labels)):
        q = labels == c
        n = int(q.sum())
        methods = m.loc[q, 'segmentation_method'].value_counts()
        rows.append(dict(cluster=int(c), n_cells=n, fraction=n/len(m),
            n_rare_called=int(rare[q].sum()), rare_fraction=float(rare[q].mean()),
            small_cluster_for_review=bool(5 <= n < .05*len(m) and rare[q].mean() >= .5),
            median_RNA=float(np.median(depth[q])), median_genes=float(np.median(genes[q])),
            zero_nucleus_n=int((nc[q] == 0).sum()), multiple_nuclei_n=int((nc[q] > 1).sum()),
            top_segmentation_method=str(methods.index[0]),
            top_segmentation_share=float(methods.iloc[0]/n)))
    tab = pd.DataFrame(rows)
    tab.to_csv(target/'ALL_CLUSTER_AUDIT.csv', index=False)
    pd.DataFrame(dict(model_id=m.model_id, source_cell_id=m.source_cell_id,
        cluster=labels, is_rare_pred=rare)).to_csv(target/'aligned_predictions.csv', index=False)
    pd.crosstab(pd.Series(labels, name='cluster'), m.segmentation_method).to_csv(
        target/'CLUSTER_BY_SEGMENTATION.csv')
    selected = set(pd.read_csv(target/'SELECTED_GENES.csv').gene)
    ma = pd.read_csv(prep/'MARKERS_AFTER_QC.csv')
    ma['selected_by_core_HVG'] = ma.gene.isin(selected)
    ma.to_csv(target/'MARKER_HVG_READBACK.csv', index=False)
    report = dict(status='COMPLETED_MODEL_RUN_NOT_BIOLOGICAL_VALIDATION', seed=seed,
        n_cells=len(m), raw_panel_genes=5006, model_HVGs=2000,
        n_clusters=len(tab), n_rare_called=int(rare.sum()), rare_call_fraction=float(rare.mean()),
        small_clusters_for_review=int(tab.small_cluster_for_review.sum()), embedding_shapes=dims,
        NMI_with_segmentation_method=float(normalized_mutual_info_score(labels, m.segmentation_method)),
        result_obs_ID_order_verified=True, embedding_save_row_order_independently_verified=False,
        independent_rare_truth_available=False, report_biological_F1=False,
        note='Core metrics against a one-class placeholder are not biological performance. '
             'Segmentation association is descriptive. No cell identity or spatial validation yet.')
    dump(target/'RUN_SUMMARY.json', report)
    text = ('=== XENIUM scRareCell SEED '+str(seed)+' ===\n'+json.dumps(report, indent=2)
        +'\n\n=== ALL CLUSTERS (NO MARKER SELECTION) ===\n'+tab.round(4).to_string(index=False)
        +'\n\n=== MARKER HVG INVENTORY ===\n'+ma.to_string(index=False))
    (target/'READBACK.txt').write_text(text, encoding='utf-8')
    print(text)


def run(root, seed):
    import fcntl
    import anndata as ad
    import torch
    repo, prep, runroot, target = paths(root, seed)
    runroot.mkdir(parents=True, exist_ok=True)
    lock = (runroot/'.RUN.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepared_sha = verify_prepared(prep)
    core = list(repo.glob('*.py'))
    for sub in ['data', 'models', 'prune']:
        core += list((repo/sub).rglob('*.py'))
    core_sha = {str(p): sha(p) for p in sorted(set(core))}
    signature = dict(prepared_manifest_sha256=prepared_sha, core_sha256=core_sha,
                     wrapper_sha256=sha(__file__), seed=seed, parameters=PARAMS)
    if target.exists():
        mf = load(target/'COMPLETED_MANIFEST.json') if (target/'COMPLETED_MANIFEST.json').exists() else None
        need(mf is not None, 'Seed directory is incomplete. Do not delete/rerun; inspect STATUS.json and console.log: '+str(target))
        need(mf['inputs'] == signature, 'Completed run signature changed')
        for name, h in mf['outputs'].items():
            need(sha(target/name) == h, 'Completed output changed: '+name)
        print((target/'READBACK.txt').read_text())
        print('[REUSE VERIFIED]', target)
        return
    need(torch.cuda.is_available(), 'CUDA unavailable; use an allocated GPU node')
    try:
        import scanpy
        import skmisc.loess
    except ImportError as e:
        raise RuntimeError('Missing RNA preprocessing dependency; no install/fallback performed: '+str(e)) from e
    a = ad.read_h5ad(prep/'model_input_raw.h5ad', backed='r')
    need(a.shape == (62455, 5006) and not len(a.obs.columns) and not len(a.obsm)
         and not len(a.layers) and a.raw is None, 'Unexpected model input')
    a.file.close()
    need(shutil.disk_usage(runroot).free > 3*1024**3, 'Need at least 3 GiB available disk')
    target.mkdir()
    dump(target/'RUN_INPUT.json', signature)
    dump(target/'COMMAND.json', command(repo, prep, target, seed))
    for p in core:
        dest = target/'core_snapshot'/p.relative_to(repo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    shutil.copy2(__file__, target/'runner_source.py')
    free, total = torch.cuda.mem_get_info()
    dump(target/'ENVIRONMENT.json', dict(python=sys.version, torch=torch.__version__,
         scanpy=scanpy.__version__, anndata=ad.__version__, gpu=torch.cuda.get_device_name(0),
         gpu_free_GiB=free/1024**3, gpu_total_GiB=total/1024**3,
         cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', 'not specified')))
    print('[PREFLIGHT PASS] 62455 x 5006 raw RNA; seed', seed, flush=True)
    print('[GPU]', torch.cuda.get_device_name(0), '| free GiB:', round(free/1024**3, 2), flush=True)
    print('[LOG]', target/'console.log', flush=True)
    env = os.environ.copy()
    env.update(PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    dump(target/'STATUS.json', {'status': 'RUNNING', 'seed': seed})
    process = None
    try:
        with (target/'console.log').open('w') as log:
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                '--fig7', str(root), '--seed', str(seed), '--child'],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        need(code == 0, 'Core process failed; preserve console.log, do not change parameters blindly')
        need(verify_prepared(prep) == prepared_sha, 'Prepared manifest changed during run')
        need(all(sha(p) == h for p, h in core_sha.items()), 'Core changed during run')
        summarize(prep, target, seed)
        dump(target/'STATUS.json', {'status': 'COMPLETED', 'seed': seed})
        hs = {str(p.relative_to(target)): sha(p) for p in target.rglob('*') if p.is_file()}
        dump(target/'COMPLETED_MANIFEST.json', {'inputs': signature, 'outputs': hs})
    except BaseException as e:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        dump(target/'STATUS.json', {'status': 'STOPPED', 'seed': seed,
             'error': type(e).__name__+': '+str(e), 'automatic_rerun': False})
        raise
    print('[DONE]', target/'READBACK.txt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fig7', type=Path, default=Path(DEFAULT))
    p.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    try:
        (child if a.child else run)(a.fig7.resolve(), a.seed)
    except BaseException as e:
        if isinstance(e, SystemExit):
            raise
        print('[STOP]', type(e).__name__+': '+str(e), flush=True)
        traceback.print_exc()
        sys.exit(1)

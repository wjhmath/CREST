#!/usr/bin/env python3
"""Five selected datasets, original-entry pruning and grouping-loss ablations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import CREST_SF05A_REAL4_v1 as base
import CREST_SF05C_native_adapter as adapter
from CREST_SF05B_batches import advance, show
from CREST_SF05B_report import score, METRICS

VERSION = 'SF05C_NATIVE5_v1'
DATASETS = [('GSE194122_Bench3', 'Bench3', 32029),
            ('GSE63473_Retina', 'Retina', 41582),
            ('GSE148339', 'Liver GSE148339', 16015),
            ('GSE103354', 'Airway', 7193),
            ('GSE115469', 'Liver GSE115469', 8444)]
SEEDS = (42, 43, 44)
ARMS = ('FULL', 'NO_PRUNING', 'NO_MIX')
MODULES = ('CREST_SF05C_native5.py', 'CREST_SF05C_native_adapter.py',
           'CREST_SF05A_REAL4_v1.py', 'CREST_SF05B_batches.py', 'CREST_SF05B_report.py')
ENV = dict(PYTHONDONTWRITEBYTECODE='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='4', NUMBA_NUM_THREADS='4', MPLBACKEND='Agg')
need, load, dump, sha = base.need, base.load, base.dump, base.sha


def pointer(root):
    return base.sup(root) / 'registry' / (VERSION + '_LATEST.json')


def read_state(run, index):
    path = run / 'tasks' / str(index) / 'STATUS.json'
    return path, load(path) if path.is_file() else {'state': 'NOT_STARTED'}


def verify(run):
    m = load(run / 'MANIFEST.json')
    need(m['version'] == VERSION and m['parameters'] == adapter.PARAMS == base.PARAMS,
         'Run version or original training parameters differ')
    need([(t['dataset'], t['seed']) for t in m['tasks']] ==
         [(ds, seed) for ds, _, _ in DATASETS for seed in SEEDS], 'Task matrix differs')
    base.check_hashes(m['bundle_sha256'])
    base.check_hashes(m['core_sha256'])
    return m


def normalized_truth(data_path, truth_path, expected_n):
    import anndata
    data = anndata.read_h5ad(data_path, backed='r')
    try:
        obs = pd.Index(data.obs_names.astype(str))
    finally:
        data.file.close()
    need(len(obs) == expected_n and obs.is_unique and (obs.str.strip() != '').all(),
         'Unexpected H5AD cell count or observation IDs: ' + str(data_path))
    ref = pd.read_csv(truth_path, dtype=str, keep_default_na=False)
    need(len(ref) == len(obs) and {'true_label', 'is_rare'} <= set(ref),
         'Frozen reference fields or cell count differ: ' + str(truth_path))
    mappings = []
    for key in ('cell_id', 'cell_id_alt', 'cell_id_obs'):
        if key not in ref:
            continue
        ids = pd.Index(ref[key])
        if ids.is_unique and (ids.str.strip() != '').all():
            positions = ids.get_indexer(obs)
            if (positions >= 0).all():
                mappings.append((key, positions))
    need(mappings, 'Reference has no exact complete observation-ID mapping: ' + str(truth_path))
    need(all(np.array_equal(mappings[0][1], item[1]) for item in mappings),
         'Conflicting frozen reference mappings')
    ref = ref.iloc[mappings[0][1]].reset_index(drop=True)
    labels = ref['true_label']
    y = base.bits(ref['is_rare'])
    need(not labels.str.strip().str.lower().isin(['', 'nan', 'none', 'unknown', 'miss', 'unassigned']).any(),
         'Unassigned reference labels')
    need(0 < int(y.sum()) < len(y), 'Reference needs rare and common cells')
    need(pd.DataFrame({'label': labels, 'rare': y}).groupby('label').rare.nunique().eq(1).all(),
         'Rare status differs within a reference type')
    return pd.DataFrame({'cell_id': obs, 'cell_id_alt': obs,
                         'true_label': labels, 'is_rare': y}), mappings[0][0]


def stage(root, parent, args):
    parent_m = load(parent / 'MANIFEST.json')
    need(parent_m['root'] == str(root) and parent_m['version'] == 'SF05_FULL_REAL10_v1',
         'Unexpected REAL10 parent run')
    base.check_hashes(parent_m['bundle_sha256'])
    core_hashes = parent_m['code_sha256']
    base.check_hashes(core_hashes)
    need(adapter.PARAMS == base.PARAMS, 'Native parameters differ from frozen baseline')
    records = []
    for ds, display, n in DATASETS:
        if ds == 'GSE148339':
            pilot = base.sup(root) / 'runs/SF05/real_pruning/20261104_003521_dt_j8_y9'
            plan = load(pilot / 'plan.json')
            prior = plan['datasets'][ds]
            data_path = Path(prior['h5ad'])
            need(data_path.resolve() == (root / 'data/chuli/GSE148339_Liver_Original.h5ad').resolve(),
                 'GSE148339 input differs from the known pilot')
            truth_path = pilot / 'truth/GSE148339.csv'
            inputs = {str(data_path): prior['sha'], str(truth_path): prior['truth_sha'],
                      **prior['labels']}
            for name, digest in plan['sources'].items():
                need(core_hashes.get(str(root / 'scRareCell' / name)) == digest,
                     'GSE148339 pilot source differs: ' + name)
            inputs[str(pilot / 'plan.json')] = sha(pilot / 'plan.json')
        else:
            pairs = [p for p in parent_m['pairs'] if p['dataset'] == ds]
            need(len(pairs) == 3 and {p['seed'] for p in pairs} == set(SEEDS),
                 'Missing frozen seed blocks for ' + ds)
            need(all((p['data_path'], p['truth_path'], p['inputs']) ==
                     (pairs[0]['data_path'], pairs[0]['truth_path'], pairs[0]['inputs']) for p in pairs),
                 'Different frozen inputs across seeds for ' + ds)
            data_path, truth_path = Path(pairs[0]['data_path']), Path(pairs[0]['truth_path'])
            inputs = dict(pairs[0]['inputs'])
        base.check_hashes(inputs)
        truth, id_key = normalized_truth(data_path, truth_path, n)
        if ds == 'GSE148339':
            need(int(truth.is_rare.sum()) == 1324 and truth.true_label.nunique() == 11,
                 'GSE148339 rare-cell count or reference types differ from pilot')
        records.append(dict(dataset=ds, display=display, n_cells=n, data_path=str(data_path),
                            inputs=inputs, truth=truth, id_key=id_key))
    run = base.sup(root) / 'runs/SF05C_NATIVE5' / (base.stamp() + '_' + VERSION)
    for name in ('code', 'truth', 'tasks', 'logs'):
        (run / name).mkdir(parents=True)
    for name in MODULES:
        shutil.copy2(Path(__file__).resolve().parent / name, run / 'code' / name)
    tasks = []
    for record in records:
        truth = record.pop('truth')
        truth_path = run / 'truth' / (record['dataset'] + '.csv')
        truth.to_csv(truth_path, index=False)
        record['truth_path'] = str(truth_path)
        record['inputs'][str(truth_path)] = sha(truth_path)
        for seed in SEEDS:
            tasks.append(dict(record, seed=seed, index=len(tasks)))
    m = dict(version=VERSION, root=str(root), parent_run=str(parent),
             parent_manifest_sha256=sha(parent / 'MANIFEST.json'), parameters=adapter.PARAMS,
             tasks=tasks, core_sha256=core_hashes, concurrency=args.concurrency,
             partition=args.partition, qos=args.qos, memory=args.memory, walltime=args.walltime,
             selection='Exploratory selection after inspection of REAL10 results; all five datasets reported.',
             protocol='Original entry, full 30+30 training, loss-only NO_MIX toggle, no checkpoint restore or RNG reseed.',
             bundle_sha256={str(run / 'code' / name): sha(run / 'code' / name) for name in MODULES})
    dump(run / 'MANIFEST.json', m)
    dump(pointer(root), {'run': str(run)})
    print('RUN:', run, flush=True)
    print('DESIGN: 5 datasets x 3 seeds x 3 arms = 45 results; 15 paired GPU tasks.', flush=True)
    print('The first task also checks the raw original entry against audited FULL.', flush=True)
    return run


def invoke(command, folder, name, core):
    with (folder / (name + '.log')).open('x') as log:
        log.write(shlex.join(command) + '\n')
        log.flush()
        subprocess.run(command, cwd=core, env={**os.environ, **ENV},
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def predictions_equal(left, right):
    a, b = (pd.read_csv(path, dtype=str, keep_default_na=False) for path in (left, right))
    need(a.cell_id_obs.is_unique and b.cell_id_obs.is_unique and len(a) == len(b),
         'Invalid prediction cell IDs in fidelity check')
    a = a.set_index('cell_id_obs')
    b = b.set_index('cell_id_obs')
    need(set(a.index) == set(b.index), 'Fidelity check cell coverage differs')
    b = b.loc[a.index]
    rare_equal = bool(a.is_rare_pred.equals(b.is_rare_pred))
    column = next(c for c in ('predicted_label', 'predicted_cluster') if c in a and c in b)
    groups = pd.DataFrame({'a': a[column], 'b': b[column]})
    partition_equal = bool(groups.groupby('a').b.nunique().eq(1).all()
                           and groups.groupby('b').a.nunique().eq(1).all())
    return dict(rare_flags_equal=rare_equal, partition_equal=partition_equal)


def worker(run, index):
    m = verify(run)
    need(0 <= index < len(m['tasks']), 'Invalid task index')
    task = m['tasks'][index]
    core = Path(m['root']) / 'scRareCell'
    folder = run / 'tasks' / str(index)
    folder.mkdir(exist_ok=False)
    status_path = folder / 'STATUS.json'
    dump(status_path, {'state': 'RUNNING', 'dataset': task['dataset'], 'seed': task['seed']})
    try:
        base.check_hashes(task['inputs'])
        audits, predictions, metrics = {}, {}, {}
        for arm in ARMS:
            output = folder / arm / 'model_output'
            output.parent.mkdir()
            command = [sys.executable, '-u', str(run / 'code' / MODULES[1]), '--core', str(core),
                       '--data-path', task['data_path'], '--output', str(output),
                       '--arm', arm, '--seed', str(task['seed'])]
            invoke(command, folder, arm, core)
            audit_path = output / 'NATIVE_AUDIT.json'
            audit = load(audit_path)
            need(audit['state'] == 'PASS', 'Native audit failed: ' + str(audit_path))
            result = output / arm / 'result.csv'
            audits[arm], predictions[arm] = audit, str(result)
            metrics[arm] = score(result, Path(task['truth_path']))
            if arm == 'FULL' and index == 0:
                raw = folder / 'raw_original'
                command = [sys.executable, '-u', *adapter.entry_argv(
                    core, task['data_path'], raw, 'FULL', task['seed'])]
                invoke(command, folder, 'RAW_ORIGINAL', core)
                raw_result = raw / 'FULL/result.csv'
                parity = predictions_equal(result, raw_result)
                raw_metrics = score(raw_result, Path(task['truth_path']))
                parity['metric_max_error'] = max(abs(metrics[arm][k] - raw_metrics[k]) for k in METRICS)
                dump(folder / 'ENTRY_FIDELITY.json', parity)
                need(all(parity[k] for k in ('rare_flags_equal', 'partition_equal'))
                     and parity['metric_max_error'] <= 1e-12,
                     'Raw original entry and audited FULL differ; see ENTRY_FIDELITY.json')
        keys = ('phase1_weights_sha256', 'phase2_entry_rng_sha256', 'phase2_entry_optimizer_sha256',
                'phase1_mask_epochs', 'phase2_optimizer_updates_by_epoch')
        need(all(audits['FULL'][k] == audits['NO_MIX'][k] for k in keys),
             'FULL and NO_MIX do not share phase-1 state, phase-2 RNG or update schedule')
        need(audits['FULL']['phase2_optimizer_updates_by_epoch'] ==
             audits['NO_PRUNING']['phase2_optimizer_updates_by_epoch'], 'Pruning arm update schedule differs')
        base.check_hashes(task['inputs'])
        base.check_hashes(m['core_sha256'])
        files = [Path(p) for p in predictions.values()]
        for arm in ARMS:
            output = folder / arm / 'model_output'
            files.append(output / 'NATIVE_AUDIT.json')
            files.extend(output / arm / name for name in audits[arm]['output_sha256'])
        if index == 0:
            files.extend([folder / 'ENTRY_FIDELITY.json', raw_result])
        dump(status_path, dict(state='VERIFIED', dataset=task['dataset'], seed=task['seed'],
                               predictions=predictions, metrics=metrics,
                               output_sha256={str(p): sha(p) for p in files}))
        print('VERIFIED:', task['dataset'], task['seed'], 'all three arms', flush=True)
    except BaseException as error:
        dump(status_path, {'state': 'FAILED', 'error': repr(error)})
        (folder / 'ERROR.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


def collect(run):
    m = verify(run)
    rows = []
    for task in m['tasks']:
        path, saved = read_state(run, task['index'])
        need(saved['state'] == 'VERIFIED', 'Incomplete paired task: ' + str(path))
        base.check_hashes(saved['output_sha256'])
        base.check_hashes(task['inputs'])
        for arm in ARMS:
            rows.append(dict(dataset=task['dataset'], display=task['display'], seed=task['seed'], arm=arm,
                             **score(Path(saved['predictions'][arm]), Path(task['truth_path']))))
    table = pd.DataFrame(rows)
    need(len(table) == 45 and not table.duplicated(['dataset', 'seed', 'arm']).any(), 'Incomplete results')
    means = table.groupby(['dataset', 'display', 'arm'])[list(METRICS)].agg(['mean', 'std'])
    means.columns = ['_'.join(column) for column in means.columns]
    paired = table.pivot(index=['dataset', 'display', 'seed'], columns='arm', values=list(METRICS))
    deltas = []
    for arm in ARMS[1:]:
        delta = (paired.xs('FULL', axis=1, level='arm') - paired.xs(arm, axis=1, level='arm'))
        delta = delta.add_prefix('delta_').reset_index()
        delta['comparison'] = 'FULL minus ' + arm
        deltas.append(delta)
    out = run / 'evaluations' / base.stamp()
    out.mkdir(parents=True)
    table.to_csv(out / 'ALL_ARM_METRICS.csv', index=False)
    means.to_csv(out / 'PER_DATASET_ARM_SUMMARY.csv')
    pd.concat(deltas).to_csv(out / 'PAIRED_DELTAS.csv', index=False)
    chunks = []
    for metric in ('F1', 'MCC', 'BPMS'):
        view = table.groupby(['dataset', 'display', 'arm'])[metric].agg(['mean', 'std'])
        view['score'] = view.apply(lambda row: f"{row['mean']:.4f} ± {row['std']:.4f}", axis=1)
        chunks.append(metric + '\n' + view['score'].unstack('arm')[list(ARMS)].to_string())
    text = ('Five selected datasets, native-entry critical-module ablations\n'
            'All arms execute the original 30+30-epoch entry. Seeds 42,43,44 are computational repeats.\n'
            'Selection was exploratory after inspection of earlier results. Every selected dataset is included.\n'
            'Columns FULL / NO_PRUNING / NO_MIX show absolute mean ± seed SD.\n\n' + '\n\n'.join(chunks) + '\n')
    (out / 'READBACK.txt').write_text(text, encoding='utf-8')
    dump(out / 'PROVENANCE.json', {'run': str(run), 'manifest_sha256': sha(run / 'MANIFEST.json'),
                                  'worker_status_sha256': {str(read_state(run, t['index'])[0]):
                                                          sha(read_state(run, t['index'])[0]) for t in m['tasks']},
                                  'scope': '5 selected datasets x 3 seeds x 3 arms; exploratory selection'})
    dump(run / 'EVALUATION_LATEST.json', {'path': str(out)})
    print(text, 'RESULTS:', out, flush=True)


def tick(root, args):
    path = pointer(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            run = Path(load(path)['run'])
            m = verify(run)
        else:
            run = stage(root, Path(args.parent).resolve(strict=True), args)
            m = verify(run)
        tasks = []
        for task in m['tasks']:
            status_path, saved = read_state(run, task['index'])
            state = saved['state']
            if state == 'NOT_STARTED' and status_path.parent.exists():
                state = 'INCOMPLETE_ATTEMPT'
            tasks.append((task['index'], state, status_path))
        counts = pd.Series([item[1] for item in tasks]).value_counts().to_dict()
        print('RUN:', run, 'PAIRED TASK STATES:', counts, flush=True)
        if all(item[1] == 'VERIFIED' for item in tasks):
            return run
        payload = shlex.join(['env', *(k + '=' + v for k, v in ENV.items()), sys.executable, '-u',
                              str(run / 'code' / MODULES[0]), 'worker', '--run', str(run)])
        payload += ' --index "$SLURM_ARRAY_TASK_ID"'
        command = ['sbatch', '--parsable', '--job-name=SF05C_native', '--partition=' + m['partition'],
                   '--qos=' + m['qos'], '--gres=gpu:1', '--cpus-per-task=4', '--mem=' + m['memory'],
                   '--time=' + m['walltime'], '--output=' + str(run / 'logs/%A_%a.out'),
                   '--error=' + str(run / 'logs/%A_%a.err'), '--wrap', payload]
        # First array contains only the pilot pair, including the raw-entry fidelity gate.
        size = args.batch_size if tasks[0][1] == 'VERIFIED' else 1
        advance(run, 'native', tasks, command, m['concurrency'], size)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('follow', 'start', 'status', 'worker', 'collect'))
    p.add_argument('--root', default='/home/liyang/BioJiaheWang/RARECELL')
    p.add_argument('--parent')
    p.add_argument('--run')
    p.add_argument('--index', type=int)
    p.add_argument('--concurrency', type=int, choices=range(1, 5), default=2)
    p.add_argument('--batch-size', type=int, choices=range(1, 13), default=12)
    p.add_argument('--partition', default='a100')
    p.add_argument('--qos', default='a100g2')
    p.add_argument('--memory', default='64G')
    p.add_argument('--walltime', default='08:00:00')
    a = p.parse_args()
    root = Path(a.root).resolve()
    if a.action in ('follow', 'start'):
        need(shutil.which('sbatch') is not None, 'sbatch unavailable')
        run = tick(root, a)
        while run is None and a.action == 'follow':
            print('Checking again in 120 seconds.', flush=True)
            time.sleep(120)
            run = tick(root, a)
        if run is not None:
            collect(run)
    else:
        run = Path(a.run or load(pointer(root))['run']).resolve(strict=True)
        m = verify(run)
        if a.action == 'worker':
            need(a.index is not None, 'Worker index required')
            worker(run, a.index)
        elif a.action == 'collect':
            collect(run)
        else:
            show(run, 'native')
            for task in m['tasks']:
                _, saved = read_state(run, task['index'])
                print(task['index'], task['dataset'], task['seed'], saved['state'], saved.get('error', ''))
            if (run / 'EVALUATION_LATEST.json').is_file():
                print((Path(load(run / 'EVALUATION_LATEST.json')['path']) / 'READBACK.txt').read_text())


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Fixed five-case native ablation confirmation with frozen seed-42 selection."""
import argparse
import fcntl
import importlib.util
from pathlib import Path
import shlex
import shutil
import sys
import time

import pandas as pd
import CREST_SF05A_REAL4_v1 as base
import CREST_SF05C_native5 as native
import CREST_SF05C_native_adapter as adapter
from CREST_SF05B_batches import advance, show
from CREST_SF05E_worker import execute, validate_saved
from CREST_SF05E_report import collect

VERSION = 'SF05E_NATIVE_CONFIRM5_v1'
CASES = (('GSE63473_Retina', 'Retina'), ('GSE103354', 'Airway'),
         ('PBMC3k', 'PBMC3k'), ('GSE67835', 'Human brain'), ('GSE103322', 'HNSCC'))
SEEDS = (42, 43, 44)
MODULES = ('CREST_SF05E_confirm.py', 'CREST_SF05E_worker.py',
           'CREST_SF05E_report.py', 'CREST_SF05E_figures.py', *native.MODULES)
ENV = native.ENV
need, load, dump, sha = base.need, base.load, base.dump, base.sha


def pointer(root):
    return base.sup(root) / 'registry' / (VERSION + '_LATEST.json')


def state(run, task):
    path = Path(task.get('reused_status_path', run / 'tasks' / str(task['index']) / 'STATUS.json'))
    saved = load(path) if path.is_file() else {'state': 'NOT_STARTED'}
    if saved['state'] == 'NOT_STARTED' and path.parent.exists():
        saved = dict(saved, state='INCOMPLETE_ATTEMPT')
    return path, saved


def verify(run):
    m = load(run / 'MANIFEST.json')
    need(m['version'] == VERSION and m['parameters'] == adapter.PARAMS == base.PARAMS,
         'Confirmation version or original parameters differ')
    need([(t['dataset'], t['seed'], t['index']) for t in m['tasks']] ==
         [(dataset, seed, index) for index, (dataset, seed) in enumerate(
             (dataset, seed) for dataset, _ in CASES for seed in SEEDS)], 'Fixed case/seed matrix differs')
    need(sum('reused_status_path' in t for t in m['tasks']) == 9,
         'Expected nine reused dataset/seed blocks')
    base.check_hashes(m['bundle_sha256'])
    base.check_hashes(m['core_sha256'])
    base.check_hashes(m['provenance_sha256'])
    return m


def merge_hashes(*maps):
    result = {}
    for mapping in maps:
        for path, digest in mapping.items():
            need(path not in result or result[path] == digest, 'Conflicting frozen inputs: ' + path)
            result[path] = digest
    return result


def stage(root, screen, args):
    need(importlib.util.find_spec('matplotlib') is not None, 'matplotlib is required for publication figures')
    sm = load(screen / 'MANIFEST.json')
    need(sm['version'] == 'SF05D_NATIVE_SCREEN_v1' and sm['root'] == str(root)
         and sm['parameters'] == adapter.PARAMS, 'Unexpected seed-42 screen run')
    base.check_hashes(sm['bundle_sha256'])
    base.check_hashes(sm['core_sha256'])
    base.check_hashes(sm['provenance_sha256'])
    core = root / 'scRareCell'
    parent = Path(sm['parent_run'])
    pm = load(parent / 'MANIFEST.json')
    need(pm['version'] == native.VERSION and pm['root'] == str(root)
         and pm['parameters'] == adapter.PARAMS and pm['core_sha256'] == sm['core_sha256'],
         'Original native parent/core differ from screen')
    base.check_hashes(pm['bundle_sha256'])
    for name in native.MODULES:
        need(sha(Path(__file__).with_name(name)) == sm['bundle_sha256'][str(screen / 'code' / name)]
             == pm['bundle_sha256'][str(parent / 'code' / name)],
             'Frozen native helper differs: ' + name)

    evaluation = Path(load(screen / 'EVALUATION_LATEST.json')['path'])
    ep = load(evaluation / 'PROVENANCE.json')
    need(ep['run'] == str(screen) and ep['manifest_sha256'] == sha(screen / 'MANIFEST.json'),
         'Screen evaluation provenance differs')
    base.check_hashes(ep['output_sha256'])
    chosen = pd.read_csv(evaluation / 'TOP5_CASES.csv', dtype={'dataset': str})
    need(chosen.sort_values('selected_rank').dataset.tolist() == [dataset for dataset, _ in CASES],
         'Frozen seed-42 selection differs from the agreed five cases')
    screen_metrics = evaluation / 'ALL_METRICS.csv'
    screen_table = pd.read_csv(screen_metrics)
    need(len(screen_table) == 3 * len(sm['tasks']) and set(screen_table.seed) == {42},
         'Screen result table is incomplete or mixes seeds')

    proof_task = pm['tasks'][0]
    proof_status = parent / 'tasks' / str(proof_task['index']) / 'STATUS.json'
    proof_saved = load(proof_status)
    validate_saved(proof_task, proof_saved, pm['core_sha256'], core)
    proof_path = proof_status.parent / 'ENTRY_FIDELITY.json'
    need(str(proof_path) in proof_saved['output_sha256'], 'Original-entry proof was not frozen')
    parity = load(proof_path)
    need(parity['rare_flags_equal'] and parity['partition_equal']
         and parity['metric_max_error'] <= 1e-12, 'Original-entry fidelity proof failed')
    provenance = merge_hashes(sm['provenance_sha256'], {
        str(screen / 'MANIFEST.json'): sha(screen / 'MANIFEST.json'),
        str(parent / 'MANIFEST.json'): sha(parent / 'MANIFEST.json'),
        str(evaluation / 'PROVENANCE.json'): sha(evaluation / 'PROVENANCE.json'),
        str(evaluation / 'TOP5_CASES.csv'): sha(evaluation / 'TOP5_CASES.csv'),
        str(screen_metrics): sha(screen_metrics), str(proof_status): sha(proof_status),
        str(proof_path): sha(proof_path)})
    records, truths = [], {}
    for dataset, display in CASES:
        found = [t for t in sm['tasks'] if t['dataset'] == dataset and t['seed'] == 42]
        need(len(found) == 1, 'Missing selected seed-42 block: ' + dataset)
        selected = found[0]
        ref, _ = native.normalized_truth(Path(selected['data_path']),
                                          Path(selected['truth_path']), selected['n_cells'])
        truths[dataset] = ref
        for seed in SEEDS:
            if seed == 42:
                source = selected
                path, saved = state(screen, source)
                source_kind = 'reused_screen_seed42'
            elif dataset in ('GSE63473_Retina', 'GSE103354'):
                matches = [t for t in pm['tasks'] if t['dataset'] == dataset and t['seed'] == seed]
                need(len(matches) == 1, f'Missing original native block: {dataset} seed {seed}')
                source = matches[0]
                path = parent / 'tasks' / str(source['index']) / 'STATUS.json'
                saved = load(path)
                source_kind = 'reused_native_seed' + str(seed)
            else:
                record = dict(selected)
                record.pop('reused_status_path', None)
                record.update(seed=seed, display=display, source_kind='new_native_confirmation')
                records.append(record)
                continue
            print('VERIFY REUSE:', dataset, seed, flush=True)
            validate_saved(source, saved, pm['core_sha256'], core)
            need(Path(source['data_path']).resolve() == Path(selected['data_path']).resolve(),
                 'Cached H5AD differs from selected case')
            old_truth, _ = native.normalized_truth(Path(source['data_path']),
                                                    Path(source['truth_path']), selected['n_cells'])
            need(old_truth.equals(ref), 'Cached reference differs from seed-42 selection: ' + dataset)
            record = dict(selected)
            record.update(seed=seed, display=display, source_kind=source_kind,
                          data_path=source['data_path'], reused_status_path=str(path),
                          inputs=merge_hashes(selected['inputs'], source['inputs'], {str(path): sha(path)}))
            records.append(record)
    need(len(records) == 15 and sum('reused_status_path' in t for t in records) == 9,
         'Expected 15 blocks with exactly nine verified cached blocks')
    base.check_hashes(provenance)
    run = base.sup(root) / 'runs/SF05E_NATIVE_CONFIRM5' / (base.stamp() + '_' + VERSION)
    for name in ('code', 'truth', 'tasks', 'logs'):
        (run / name).mkdir(parents=True)
    for name in MODULES:
        shutil.copy2(Path(__file__).with_name(name), run / 'code' / name)
    truth_paths = {}
    for dataset, truth in truths.items():
        path = run / 'truth' / (dataset + '.csv')
        truth.to_csv(path, index=False)
        truth_paths[dataset] = path
    for index, record in enumerate(records):
        path = truth_paths[record['dataset']]
        record.update(index=index, truth_path=str(path), inputs=merge_hashes(
            record['inputs'], {str(path): sha(path)}))
    m = dict(version=VERSION, root=str(root), screen_run=str(screen), parent_run=str(parent),
             screen_metrics_path=str(screen_metrics), parameters=adapter.PARAMS,
             cases=[list(case) for case in CASES], seeds=list(SEEDS), tasks=records,
             core_sha256=pm['core_sha256'], provenance_sha256=provenance,
             concurrency=args.concurrency, partition=args.partition, qos=args.qos,
             memory=args.memory, walltime=args.walltime,
             selection='Five cases fixed from the completed seed-42 screen; no reselection using seeds43/44.',
             protocol='Original native entry, 30+30 epochs; same seed across three arms; no checkpoint restoration or RNG offsets.',
             reporting='Three-seed descriptive results and seeds43/44 confirmation-only results; all19 seed42 screen outcomes retained.',
             bundle_sha256={str(run / 'code' / name): sha(run / 'code' / name) for name in MODULES})
    dump(run / 'MANIFEST.json', m)
    dump(pointer(root), {'run': str(run)})
    print('RUN:', run, flush=True)
    print('DESIGN: fixed5 x 3seeds x 3arms =45 results; 9 blocks reused; '
          '6 NEW GPU tasks (18 training runs); max concurrent GPU tasks:', args.concurrency, flush=True)
    return run


def resolve_run(root, args):
    if args.run:
        return Path(args.run).resolve(strict=True)
    path = pointer(root)
    return Path(load(path)['run']).resolve(strict=True) if path.exists() else None


def finish(run):
    path = run / 'EVALUATION_LATEST.json'
    if not path.is_file():
        collect(run, verify(run))
    else:
        output = Path(load(path)['path'])
        print((output / 'READBACK.txt').read_text(), flush=True)
        print('RESULTS / FIGURES:', output, flush=True)


def tick(root, args):
    path = pointer(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = resolve_run(root, args)
        if run is None:
            need(args.screen, 'Completed seed-42 screen path is required')
            run = stage(root, Path(args.screen).resolve(strict=True), args)
        m = verify(run)
        need(m['root'] == str(root), 'Confirmation run belongs to a different project root')
        tasks = []
        for task in m['tasks']:
            path, saved = state(run, task)
            if 'reused_status_path' not in task:
                tasks.append((task['index'], saved['state'], path))
        print('RUN:', run, 'NEW TASK STATES:',
              pd.Series([item[1] for item in tasks], dtype='object').value_counts().to_dict(),
              'REUSED BLOCKS: 9', flush=True)
        if all(item[1] == 'VERIFIED' for item in tasks):
            return run
        payload = shlex.join(['env', *(k + '=' + v for k, v in ENV.items()), sys.executable, '-u',
                              str(run / 'code' / MODULES[0]), 'worker', '--run', str(run)])
        payload += ' --index "$SLURM_ARRAY_TASK_ID"'
        command = ['sbatch', '--parsable', '--job-name=SF05E_confirm', '--partition=' + m['partition'],
                   '--qos=' + m['qos'], '--gres=gpu:1', '--cpus-per-task=4', '--mem=' + m['memory'],
                   '--time=' + m['walltime'], '--output=' + str(run / 'logs/%A_%a.out'),
                   '--error=' + str(run / 'logs/%A_%a.err'), '--wrap', payload]
        advance(run, 'confirm', tasks, command, m['concurrency'], 6)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('follow', 'start', 'status', 'worker', 'collect'))
    p.add_argument('--root', default='/home/liyang/BioJiaheWang/RARECELL')
    p.add_argument('--screen')
    p.add_argument('--run')
    p.add_argument('--index', type=int)
    p.add_argument('--concurrency', type=int, choices=range(1, 9), default=4)
    p.add_argument('--partition', default='a100')
    p.add_argument('--qos', default='a100g2')
    p.add_argument('--memory', default='64G')
    p.add_argument('--walltime', default='08:00:00')
    args = p.parse_args()
    root = Path(args.root).resolve()
    if args.action in ('start', 'follow'):
        need(shutil.which('sbatch') is not None, 'Slurm sbatch unavailable')
        run = tick(root, args)
        while run is None and args.action == 'follow':
            print('Checking again in60seconds. Ctrl+C stops monitoring; accepted GPU jobs continue.', flush=True)
            time.sleep(60)
            run = tick(root, args)
        if run is not None:
            finish(run)
    else:
        run = resolve_run(root, args)
        need(run is not None, 'No confirmation run exists; start first')
        m = verify(run)
        if args.action == 'worker':
            need(args.index is not None and 0 <= args.index < len(m['tasks']), 'Worker index required')
            execute(run, args.index, m)
        elif args.action == 'collect':
            collect(run, m)
        else:
            show(run, 'confirm')
            for task in m['tasks']:
                _, saved = state(run, task)
                print(task['dataset'], task['seed'], saved['state'], task['source_kind'], saved.get('error', ''))
            if (run / 'EVALUATION_LATEST.json').is_file():
                finish(run)


if __name__ == '__main__':
    main()

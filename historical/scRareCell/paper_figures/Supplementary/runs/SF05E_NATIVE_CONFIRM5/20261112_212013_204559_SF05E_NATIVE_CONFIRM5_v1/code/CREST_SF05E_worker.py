#!/usr/bin/env python3
"""A fixed-dataset confirmation block through the frozen CREST entry point.

Each GPU job trains FULL, NO_PRUNING and NO_MIX in separate processes using
one declared seed and the original 30+30 schedule. No checkpoint is restored
and no extra RNG reseed is introduced. The inherited raw-entry fidelity proof
is recorded separately by the confirmation manifest.
"""
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

import CREST_SF05A_REAL4_v1 as base
import CREST_SF05C_native_adapter as adapter
from CREST_SF05B_report import score

ARMS = ('FULL', 'NO_PRUNING', 'NO_MIX')
SEEDS = (42, 43, 44)
PROTOCOL = 'ORIGINAL_ENTRY_NO_RNG_RESEED_NO_CHECKPOINT_RESTORE_V1'
ENV = dict(PYTHONDONTWRITEBYTECODE='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='4', NUMBA_NUM_THREADS='4', MPLBACKEND='Agg')
need, load, dump, sha = base.need, base.load, base.dump, base.sha
OUTPUT_NAMES = ('result.csv', 'phase1.pt', 'phase2.pt',
                'embeddings_cl.npy', 'embeddings_fused.npy')


def validate_saved(task, saved, core_hashes, core, check_inputs=True):
    """Check a completed confirmation, native5 or seed-42 screening block."""
    core = Path(core).resolve()
    need(type(task['seed']) is int and task['seed'] in SEEDS,
         'Confirmation requires one of seeds 42, 43 and 44')
    need(saved.get('state') == 'VERIFIED' and saved.get('dataset') == task['dataset']
         and saved.get('seed') == task['seed'], 'Completed block identity differs')
    need(set(saved.get('predictions', {})) == set(ARMS), 'Incomplete three-arm predictions')
    need(bool(saved.get('output_sha256')), 'Missing completed output hashes')
    if check_inputs:
        base.check_hashes(task['inputs'])
    base.check_hashes(core_hashes)
    base.check_hashes(saved['output_sha256'])
    audits = {}
    for arm in ARMS:
        prediction = Path(saved['predictions'][arm])
        output = prediction.parent.parent
        need(prediction == output / arm / 'result.csv', 'Unexpected native prediction path')
        audit_path = output / 'NATIVE_AUDIT.json'
        need(str(prediction) in saved['output_sha256'] and
             str(audit_path) in saved['output_sha256'], 'Missing prediction or audit hash')
        audit = load(audit_path)
        need(audit.get('state') == 'PASS' and audit.get('arm') == arm
             and audit.get('seed') == task['seed'] and audit.get('protocol') == PROTOCOL,
             'Unexpected native audit identity/protocol: ' + str(audit_path))
        need(audit.get('data_path') == str(Path(task['data_path']).absolute()),
             'Audited H5AD differs from frozen dataset')
        need(audit.get('core_argv') == adapter.entry_argv(
            core, task['data_path'], output, arm, task['seed']),
             'Audited original entry arguments differ')
        sources = audit.get('source_sha256', {})
        need(set(sources) == {'run_rarecell.py', 'ConMix.py',
                              'models/sc_encoder.py', 'prune/mask.py'},
             'Incomplete audited core sources')
        for name, digest in sources.items():
            need(core_hashes.get(str(core / name)) == digest,
                 'Audited source differs from frozen core: ' + name)
        hashes = audit.get('output_sha256', {})
        need(set(hashes) == set(OUTPUT_NAMES), 'Incomplete native output inventory')
        for name, digest in hashes.items():
            path = output / arm / name
            need(saved['output_sha256'].get(str(path)) == digest,
                 'Output hash differs between native audit and completed status: ' + str(path))
        need(audit.get('phase1_checkpoint_sha256') == hashes['phase1.pt'],
             'Phase-1 checkpoint hash differs')
        masks = audit.get('phase1_mask_epochs', [])
        need(len(masks) == 30, 'Incomplete SDCLR mask audit')
        for epoch, layers in enumerate(masks, 1):
            adapter.check_mask_epoch(layers, epoch, arm)
        updates = audit.get('phase2_optimizer_updates_by_epoch', [])
        calls = audit.get('phase2_loss_calls_by_epoch', [])
        need(len(updates) == len(calls) == 30 and
             all(isinstance(n, int) and n > 0 and call == 2 * n
                 for n, call in zip(updates, calls)) and
             audit.get('loss_calls') == sum(calls), 'Incomplete ConMix update/loss audit')
        need(set(audit.get('inference_rng_sha256', {})) == {'C5', 'T5'},
             'Incomplete native inference audit')
        for key in ('phase1_weights_sha256', 'phase2_entry_rng_sha256',
                    'phase2_entry_optimizer_sha256'):
            need(isinstance(audit.get(key), str) and len(audit[key]) == 64,
                 'Missing native state hash: ' + key)
        audits[arm] = audit
    shared = ('phase1_weights_sha256', 'phase2_entry_rng_sha256',
              'phase2_entry_optimizer_sha256', 'phase1_mask_epochs',
              'phase2_optimizer_updates_by_epoch')
    need(all(audits['FULL'][key] == audits['NO_MIX'][key] for key in shared),
         'FULL and NO_MIX phase-1 state, phase-2 RNG, or update schedule differ')
    need(audits['FULL']['phase2_optimizer_updates_by_epoch'] ==
         audits['NO_PRUNING']['phase2_optimizer_updates_by_epoch'],
         'Pruning arm update schedule differs')
    return audits


def execute(run, index, m):
    """Train one new seed-43/44 block, or verify an already completed duplicate."""
    run = Path(run).resolve()
    need(type(index) is int and 0 <= index < len(m['tasks']), 'Invalid task index')
    task = m['tasks'][index]
    need(task['index'] == index and type(task['seed']) is int
         and task['seed'] in (43, 44), 'New confirmation task must use seed 43 or 44')
    need(not (task.get('reuse') or task.get('reused_status_path')),
         'Cached blocks must not be submitted as new GPU jobs')
    need(m['parameters'] == adapter.PARAMS == base.PARAMS, 'Original parameters differ')
    base.check_hashes(m['bundle_sha256'])
    base.check_hashes(m['core_sha256'])
    base.check_hashes(m.get('provenance_sha256', {}))
    core = Path(m['root']) / 'scRareCell'
    folder = run / 'tasks' / str(index)
    status_path = folder / 'STATUS.json'
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (folder.parent / ('.' + str(index) + '.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Dataset block is already running: ' + str(folder)) from error
        if folder.exists():
            need(status_path.is_file(), 'Existing incomplete dataset folder: ' + str(folder))
            saved = load(status_path)
            need(saved.get('state') == 'VERIFIED',
                 'Inspect existing dataset block before retrying: ' + str(status_path))
            validate_saved(task, saved, m['core_sha256'], core)
            print('ALREADY VERIFIED:', task['dataset'], 'seed', task['seed'], flush=True)
            return saved
        folder.mkdir()
        dump(status_path, dict(state='RUNNING', dataset=task['dataset'], seed=task['seed']))
        try:
            base.check_hashes(task['inputs'])
            predictions, metrics, files = {}, {}, []
            for arm in ARMS:
                output = folder / arm / 'model_output'
                output.parent.mkdir()
                command = [sys.executable, '-u',
                           str(run / 'code' / 'CREST_SF05C_native_adapter.py'),
                           '--core', str(core), '--data-path', task['data_path'],
                           '--output', str(output), '--arm', arm, '--seed', str(task['seed'])]
                with (folder / (arm + '.log')).open('x') as log:
                    log.write(shlex.join(command) + '\n')
                    log.flush()
                    subprocess.run(command, cwd=core, env={**os.environ, **ENV},
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                audit_path = output / 'NATIVE_AUDIT.json'
                audit = load(audit_path)
                need(audit.get('state') == 'PASS', 'Native audit failed: ' + str(audit_path))
                result = output / arm / 'result.csv'
                predictions[arm] = str(result)
                metrics[arm] = score(result, Path(task['truth_path']))
                files.extend([audit_path] + [output / arm / name for name in OUTPUT_NAMES])
            saved = dict(state='VERIFIED', dataset=task['dataset'], seed=task['seed'],
                         predictions=predictions, metrics=metrics,
                         output_sha256={str(path): sha(path) for path in files})
            validate_saved(task, saved, m['core_sha256'], core)
            base.check_hashes(m['bundle_sha256'])
            base.check_hashes(m.get('provenance_sha256', {}))
            dump(status_path, saved)
            print('VERIFIED:', task['dataset'], 'seed', task['seed'], 'all three arms', flush=True)
            return saved
        except BaseException as error:
            (folder / 'ERROR.txt').write_text(traceback.format_exc(), encoding='utf-8')
            dump(status_path, dict(state='FAILED', dataset=task['dataset'], seed=task['seed'],
                                   error=repr(error)))
            raise

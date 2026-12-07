#!/usr/bin/env python3
"""Read-only Marfan candidate review; no training, batch correction or label editing."""
import argparse
import hashlib
import json
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def need(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def integer_ids(series):
    values = pd.to_numeric(series, errors='raise').to_numpy(float)
    need(np.isfinite(values).all() and (values == np.floor(values)).all(),
         'Noninteger cluster IDs')
    return values.astype(np.int64).astype(str)


def flags(series):
    values = series.astype(str).str.strip().str.lower()
    yes, no = {'true', '1', '1.0'}, {'false', '0', '0.0'}
    need(values.isin(yes | no).all(), 'Invalid boolean field')
    return values.isin(yes).to_numpy()


def main(fig6):
    root = fig6 / 'analysis/Marfan_Aorta'
    prep, run = root/'prep_v6/prepared', root/'scRareCell_v7'
    out = root/'posthoc_v8'
    prepared_hashes = load_json(prep.parent/'INPUT_MANIFEST.json')['prepared_sha256']
    for name, digest in prepared_hashes.items():
        need(sha(prep/name) == digest, 'Prepared input changed: '+name)
    s6path = root/'extract_v4/AUTHOR_S6_CELLTYPE_BY_BATCH.csv'
    extraction_hashes = {}
    for line in (root/'extract_v4/SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split(None, 1)
        extraction_hashes[name.strip()] = digest
    need(sha(s6path) == extraction_hashes[s6path.name], 'Extracted S6 changed')
    sources = [prep/name for name in prepared_hashes] + [s6path, run/'PRIMARY_SEED_CANDIDATES.csv']
    for seed in (42, 43, 44):
        sources += [run/f'seed_{seed}'/name for name in
                    ('aligned_predictions.csv', 'METRICS.json', 'ADAPTER_AUDIT.json')]
    signature = {str(p): sha(p) for p in sources}
    signature['script_sha256'] = sha(Path(__file__))
    if out.exists():
        old = load_json(out/'MANIFEST.json')
        need(old['inputs'] == signature, 'Existing v8 has different inputs/code; do not overwrite')
        for name, digest in old['outputs'].items():
            need(sha(out/name) == digest, 'Derived output changed: '+name)
        print((out/'READBACK.txt').read_text())
        print('[REUSE VERIFIED]', out)
        return

    meta = pd.read_csv(prep/'metadata_HOLDOUT.csv', keep_default_na=False, dtype=str)
    proteins = pd.read_csv(prep/'proteins.csv', keep_default_na=False)
    selected = pd.read_csv(prep/'selected_proteins.csv', keep_default_na=False)
    logx = np.load(prep/'observed_expression.npy', allow_pickle=False).astype(float)
    need(len(meta) == 3475 and logx.shape == (3475, 2421), 'Unexpected input size')
    need(meta.model_id.is_unique and meta.source_cell_id.is_unique, 'Duplicate cell IDs')
    need(proteins.protein_id.is_unique and selected.protein_id.is_unique, 'Duplicate protein IDs')
    need(not np.isinf(logx).any(), 'Infinite expression values')
    ids = meta.model_id.astype(str).to_numpy()
    batch = meta.technical_batch.astype(str).to_numpy()
    reference = integer_ids(meta.reference)
    batch_names = sorted(set(batch))
    need(len(batch_names) == 13 and len(set(reference)) == 16, 'Metadata categories changed')
    predicted, rare, candidates = {}, {}, {}
    for seed in (42, 43, 44):
        folder = run/f'seed_{seed}'
        guard = load_json(folder/'ADAPTER_AUDIT.json')
        need(guard.get('completed') and guard.get('dataset_guards'), 'Incomplete seed '+str(seed))
        frame = pd.read_csv(folder/'aligned_predictions.csv', dtype=str, keep_default_na=False)
        need(frame.model_id.is_unique and set(frame.model_id) == set(ids), 'Prediction ID mismatch')
        frame = frame.set_index('model_id').loc[ids]
        predicted[seed], rare[seed] = integer_ids(frame.cluster), flags(frame.is_rare_pred)
        metrics = load_json(folder/'METRICS.json')
        need(int(rare[seed].sum()) == metrics['n_rare_called'], 'Rare-call count changed')
        candidates[seed] = []
        for c in sorted(set(predicted[seed]), key=int):
            mask = predicted[seed] == c
            if 5 <= mask.sum() < .05*len(meta) and rare[seed][mask].mean() >= .5:
                candidates[seed].append(c)

    # Preserve all candidates, including the single-batch dominated ones.
    primary = pd.read_csv(run/'PRIMARY_SEED_CANDIDATES.csv', keep_default_na=False)
    primary['cluster'] = integer_ids(primary.cluster)
    primary['stable_three_seeds'] = flags(primary.stable_three_seeds)
    need(set(primary.cluster) == set(candidates[42]), 'Candidate definitions differ')
    stable = primary.loc[primary.stable_three_seeds].copy()
    focus = ('20', '15')  # Post-hoc review priorities; not a new model selection rule.
    need(set(focus).issubset(set(stable.cluster)), 'Expected review candidates missing')

    # S6 supplies aggregate counts, not direct per-cell cell-type annotation.
    s6 = pd.read_csv(s6path, keep_default_na=False)
    need(not s6.duplicated(['Plate', 'CellType']).any(), 'Duplicate S6 plate/type rows')
    for name in ('Count', 'ObsCells'):
        v = pd.to_numeric(s6[name], errors='raise')
        need(np.isfinite(v).all() and (v >= 0).all() and (v == np.floor(v)).all(), 'Invalid S6 counts')
        s6[name] = v.astype(int)
    declared = s6.groupby('Plate').ObsCells.first()
    need((s6.groupby('Plate').ObsCells.nunique() == 1).all(), 'Conflicting S6 denominators')
    counts = pd.Series(batch).value_counts()
    totals = pd.DataFrame({'matrix_cells': counts, 'S6_ObsCells': declared,
                           'S6_Count_sum': s6.groupby('Plate').Count.sum()}).sort_index()
    totals['counts_agree'] = ((totals.matrix_cells == totals.S6_ObsCells)
                             & (totals.S6_ObsCells == totals.S6_Count_sum))
    usable_batches = []
    for name in totals.index[totals.counts_agree]:
        a, b = meta.loc[meta.technical_batch == name], s6.loc[s6.Plate == name]
        if set(a.sex) == set(b.Sex) and set(a.genotype) == set(b.Geno):
            usable_batches.append(name)
    complete_profile = set(usable_batches) == set(totals.index)
    author_table = pd.crosstab(pd.Series(reference, name='author_cluster'),
                              pd.Series(batch, name='batch')).reindex(columns=usable_batches, fill_value=0)
    type_table = s6.pivot(index='CellType', columns='Plate', values='Count').fillna(0)
    type_totals = type_table.sum(axis=1)
    type_table = type_table.reindex(columns=usable_batches, fill_value=0)
    clues = []
    for ref in sorted(set(reference), key=int):
        size = int((reference == ref).sum())
        hits = []
        if usable_batches:
            hits = [str(t) for t in type_table.index
                    if int(type_totals[t]) == size and
                    np.array_equal(type_table.loc[t].to_numpy(), author_table.loc[ref].to_numpy())]
        status = ('UNRESOLVED' if not hits else 'AMBIGUOUS' if len(hits) > 1 else
                  'UNIQUE_FULL_PROFILE_CLUE' if complete_profile else 'UNIQUE_PARTIAL_PROFILE_CLUE')
        clues.append(dict(author_cluster=ref, n_cells=size, S6_type_clues=';'.join(hits),
                          status=status, n_batches_compared=len(usable_batches)))
    clues = pd.DataFrame(clues)
    # Never merge P1/P1B, infer animal IDs, or overwrite reference labels.

    nobs = np.isfinite(logx).sum(axis=1)
    need(np.array_equal(nobs, pd.to_numeric(meta.observed_proteins).to_numpy()), 'Coverage mismatch')
    med = np.nanmedian(logx, axis=1)
    mad = np.nanmedian(np.abs(logx-med[:, None]), axis=1)
    need(np.isfinite(mad).all() and (mad > 1e-7).all(), 'Invalid cell MAD')
    y = (logx-med[:, None])/mad[:, None]  # Observed-only; no imputation.
    in_model = proteins.protein_id.astype(str).isin(selected.protein_id.astype(str)).to_numpy()
    summaries, batch_rows, qc_rows, effects = [], [], [], []
    members = meta[['model_id', 'source_cell_id', 'technical_batch', 'sex', 'genotype']].copy()
    for c in focus:
        target = predicted[42] == c
        ref = str(pd.Series(reference[target]).value_counts().index[0])
        truth = reference == ref
        tp = int((target & truth).sum())
        summary = dict(cluster=c, n_cells=int(target.sum()), n_rare_called=int((target & rare[42]).sum()),
                       author_cluster=ref, reference_n=int(truth.sum()), overlap=tp,
                       reference_precision=tp/target.sum(), reference_recall=tp/truth.sum(),
                       reference_Jaccard=tp/(target | truth).sum())
        core, rare_core = target.copy(), target & rare[42]
        for seed in (43, 44):
            best, best_j = None, -1.0
            for other in candidates[seed]:
                mask = predicted[seed] == other
                j = float((target & mask).sum()/(target | mask).sum())
                if j > best_j:
                    best, best_j = other, j
            summary[f'seed{seed}_cluster'] = best
            summary[f'Jaccard_42_{seed}'] = best_j
            mask = predicted[seed] == best
            core &= mask
            rare_core &= mask & rare[seed]
        summary['common_cluster_cells'] = int(core.sum())
        summary['common_rare_cells'] = int(rare_core.sum())
        clue = clues.loc[clues.author_cluster == ref].iloc[0]
        summary.update(S6_type_clues=clue.S6_type_clues, S6_mapping_status=clue.status)
        summaries.append(summary)
        members[f'C{c}_seed42'] = target
        members[f'C{c}_common_rare'] = rare_core
        for name in batch_names:
            within = batch == name
            a, b = target & within, (~target) & within
            batch_rows.append(dict(cluster=c, batch=name, sex=meta.loc[within, 'sex'].iloc[0],
                genotype=meta.loc[within, 'genotype'].iloc[0], batch_n=int(within.sum()),
                candidate_n=int(a.sum()), candidate_fraction_in_batch=float(a.sum()/within.sum()),
                author_reference_n=int((truth & within).sum()),
                reference_overlap_n=int((truth & a).sum())))
            for comparison, aa, bb in (
                ('same_batch_other_cells', a, b),
                ('same_batch_within_author_cluster', a & truth, b & truth)):
                if not aa.any() or not bb.any():
                    continue
                for field, value in (
                    ('observed_proteins', nobs),
                    ('missing_fraction', 1-nobs/logx.shape[1]),
                    ('log2_intensity_cell_median', med), ('log2_intensity_cell_MAD', mad)):
                    qc_rows.append(dict(cluster=c, batch=name, comparison=comparison, field=field,
                        n_target=int(aa.sum()), n_background=int(bb.sum()),
                        target_median=float(np.median(value[aa])),
                        background_median=float(np.median(value[bb])),
                        target_minus_background=float(np.median(value[aa])-np.median(value[bb]))))
            if a.sum() < 3 or b.sum() < 8:
                continue
            A, B = y[a], y[b]
            na, nb = np.isfinite(A).sum(0), np.isfinite(B).sum(0)
            eligible = np.flatnonzero((na >= 3) & (nb >= 8))
            for j in eligible:
                effects.append(dict(cluster=c, batch=name, protein_id=str(proteins.iloc[j].protein_id),
                    used_in_model=bool(in_model[j]), observed_target=int(na[j]), observed_background=int(nb[j]),
                    target_detection=float(na[j]/a.sum()), background_detection=float(nb[j]/b.sum()),
                    delta=float(np.nanmedian(A[:, j])-np.nanmedian(B[:, j]))))

    effects = pd.DataFrame(effects, columns=['cluster', 'batch', 'protein_id', 'used_in_model',
        'observed_target', 'observed_background', 'target_detection', 'background_detection', 'delta'])
    aggregate = []
    for (c, protein), frame in effects.groupby(['cluster', 'protein_id'], sort=True):
        d = frame.delta.to_numpy()
        aggregate.append(dict(cluster=c, protein_id=protein, n_batches=len(d),
            used_in_model=bool(frame.used_in_model.iloc[0]), median_batch_delta=float(np.median(d)),
            positive_batches=int((d > 0).sum()), negative_batches=int((d < 0).sum()),
            sign_agreement=float(max((d > 0).mean(), (d < 0).mean())),
            median_target_detection=float(frame.target_detection.median()),
            median_background_detection=float(frame.background_detection.median())))
    aggregate = pd.DataFrame(aggregate, columns=['cluster', 'protein_id', 'n_batches', 'used_in_model',
        'median_batch_delta', 'positive_batches', 'negative_batches', 'sign_agreement',
        'median_target_detection', 'median_background_detection'])
    top = aggregate.loc[(aggregate.n_batches >= 2) & (aggregate.sign_agreement >= .75)].copy()
    top['absolute_delta'] = top.median_batch_delta.abs()
    top = top.sort_values(['cluster', 'n_batches', 'absolute_delta', 'protein_id'],
                         ascending=[True, False, False, True]).groupby('cluster', group_keys=False).head(20)
    outputs = {'ALL_STABLE_CANDIDATES.csv': stable,
        'BATCH_TOTAL_CROSSCHECK.csv': totals.reset_index().rename(columns={'index': 'batch'}),
        'S6_REFERENCE_IDENTITY_CLUES.csv': clues, 'FOCUS_SUMMARY.csv': pd.DataFrame(summaries),
        'FOCUS_BATCH_COUNTS.csv': pd.DataFrame(batch_rows), 'FOCUS_QC_BY_BATCH.csv': pd.DataFrame(qc_rows),
        'PROTEIN_EFFECTS_BY_BATCH.csv': effects, 'PROTEIN_EFFECTS_ALL.csv': aggregate,
        'PROTEIN_EFFECTS_TOP20.csv': top, 'CELL_MEMBERSHIP.csv': members}
    report = '\n'.join([
        '=== FOCUS CANDIDATES (post-hoc; no model changes) ===',
        outputs['FOCUS_SUMMARY.csv'].round(4).to_string(index=False),
        '\n=== AUTHOR IDENTITY CLUES: COUNT MATCHING, NOT INDEPENDENT VALIDATION ===',
        clues.to_string(index=False), '\n=== MATRIX vs S6 BATCH TOTALS ===',
        totals.to_string(), '\n=== CANDIDATE COUNTS BY BATCH ===',
        outputs['FOCUS_BATCH_COUNTS.csv'].round(4).to_string(index=False),
        '\n=== SAME-BATCH QC: positive protein counts ===',
        outputs['FOCUS_QC_BY_BATCH.csv'].loc[lambda d: d.field == 'observed_proteins'].round(3).to_string(index=False),
        '\n=== OBSERVED PROTEIN CLUES: >=2 batches; descriptive MAD units, NOT log2FC/p-values ===',
        top.groupby('cluster', group_keys=False).head(10).round(4).to_string(index=False),
        '\nLIMITS: No animal IDs inferred; no independent reference; no batch-effect exclusion proved.'
    ])
    temp = Path(tempfile.mkdtemp(prefix='posthoc_v8_build_', dir=root))
    try:
        for name, frame in outputs.items():
            frame.to_csv(temp/name, index=False)
        (temp/'READBACK.txt').write_text(report, encoding='utf-8')
        result_hashes = {p.name: sha(p) for p in temp.iterdir() if p.is_file()}
        (temp/'MANIFEST.json').write_text(json.dumps({'inputs': signature, 'outputs': result_hashes}, indent=2))
        need(all(sha(Path(p)) == h for p, h in signature.items() if p != 'script_sha256'), 'Input changed during review')
        temp.rename(out)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(report)
    print('\n[OUTPUT]', out)
    print('[NO TRAINING; ALL ORIGINAL INPUTS AND PREDICTIONS UNCHANGED]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fig6', type=Path, required=True)
    main(parser.parse_args().fig6)

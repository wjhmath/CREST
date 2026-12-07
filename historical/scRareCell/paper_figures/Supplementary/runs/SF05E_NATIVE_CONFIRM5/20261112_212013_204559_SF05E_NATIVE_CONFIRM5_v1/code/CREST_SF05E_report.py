"""Fixed-five native ablation reporting with separate seed-43/44 validation."""
from pathlib import Path

import numpy as np
import pandas as pd

import CREST_SF05A_REAL4_v1 as base
from CREST_SF05B_report import METRICS, score

DATASETS = ('GSE63473_Retina', 'GSE103354', 'PBMC3k', 'GSE67835', 'GSE103322')
SEEDS = (42, 43, 44)
ARMS = ('FULL', 'NO_PRUNING', 'NO_MIX')
EPS = 1e-12


def status_path(run, task):
    return (Path(task['reused_status_path']) if task.get('reused_status_path')
            else Path(run) / 'tasks' / str(task['index']) / 'STATUS.json')


def checked_rows(run, m):
    """Recompute every metric from immutable predictions using exact cell IDs."""
    tasks = m['tasks']
    expected = {(dataset, seed) for dataset in DATASETS for seed in SEEDS}
    observed = [(task['dataset'], task['seed']) for task in tasks]
    base.need(len(observed) == len(set(observed)) == 15 and set(observed) == expected,
              'Expected the fixed five datasets and exactly seeds 42, 43, 44')
    rows, statuses = [], {}
    for task in tasks:
        path = status_path(run, task)
        base.need(path.is_file(), 'Incomplete paired task: ' + str(path))
        saved = base.load(path)
        base.need(saved.get('state') == 'VERIFIED' and saved.get('dataset') == task['dataset']
                  and saved.get('seed') == task['seed'], 'Completed task identity differs: ' + str(path))
        base.need(set(saved.get('predictions', {})) == set(ARMS)
                  and set(saved.get('metrics', {})) == set(ARMS),
                  'Incomplete native three-arm block: ' + str(path))
        base.need(bool(saved.get('output_sha256')), 'Missing completed output hashes: ' + str(path))
        base.check_hashes(saved['output_sha256'])
        base.check_hashes(task['inputs'])
        if 'root' in m and 'core_sha256' in m:
            from CREST_SF05E_worker import validate_saved
            validate_saved(task, saved, m['core_sha256'], Path(m['root']) / 'scRareCell')
        statuses[str(path)] = base.sha(path)
        print('[COLLECT]', task['dataset'], 'seed', task['seed'], flush=True)
        for arm in ARMS:
            prediction = Path(saved['predictions'][arm])
            base.need(str(prediction) in saved['output_sha256'], 'Prediction omitted from hashes')
            measured = score(prediction, Path(task['truth_path']))
            cached = saved['metrics'][arm]
            base.need(all(metric in cached and np.isfinite(measured[metric])
                          and np.isfinite(cached[metric])
                          and abs(measured[metric] - cached[metric]) <= EPS for metric in METRICS),
                      'Recomputed metrics differ from completed status: ' + str(prediction))
            rows.append(dict(dataset=task['dataset'], display=task['display'], seed=task['seed'],
                             arm=arm, source_kind=task.get('source_kind', 'new_native'),
                             **{metric: measured[metric] for metric in METRICS}))
    table = pd.DataFrame(rows)
    dataset_order, arm_order = dict(zip(DATASETS, range(5))), dict(zip(ARMS, range(3)))
    table['_dataset_order'] = table.dataset.map(dataset_order)
    table['_arm_order'] = table.arm.map(arm_order)
    table = table.sort_values(['_dataset_order', 'seed', '_arm_order']).drop(
        columns=['_dataset_order', '_arm_order']).reset_index(drop=True)
    base.need(len(table) == 45 and not table.duplicated(['dataset', 'seed', 'arm']).any(),
              'Incomplete result matrix')
    return table, statuses


def paired_deltas(table):
    rows = []
    for (dataset, display, seed), block in table.groupby(['dataset', 'display', 'seed'], sort=False):
        block = block.set_index('arm')
        base.need(set(block.index) == set(ARMS), 'Incomplete pairing for ' + dataset)
        for arm in ARMS[1:]:
            rows.append(dict(dataset=dataset, display=display, seed=int(seed), removed_arm=arm,
                             comparison='FULL minus ' + arm,
                             **{'delta_' + metric: float(block.loc['FULL', metric] - block.loc[arm, metric])
                                for metric in METRICS}))
    return pd.DataFrame(rows)


def per_dataset_summary(table):
    view = table.groupby(['dataset', 'display', 'arm'], sort=False)[list(METRICS)].agg(['mean', 'std'])
    view.columns = ['_'.join(column) for column in view.columns]
    return view.reset_index()


def effect_summary(deltas):
    columns = ['delta_' + metric for metric in METRICS]
    view = deltas.groupby(['dataset', 'display', 'removed_arm'], sort=False)[columns].agg(['mean', 'std'])
    view.columns = ['_'.join(column) for column in view.columns]
    return view.reset_index()


def equal_dataset_means(table):
    # First average seeds within each dataset; then give each dataset equal weight.
    dataset_means = table.groupby(['dataset', 'arm'], sort=False)[list(METRICS)].mean()
    return dataset_means.groupby('arm', sort=False).mean().reindex(ARMS)


def equal_dataset_effects(deltas):
    # SD describes variation across computational seeds of the five-dataset mean.
    columns = ['delta_' + metric for metric in METRICS]
    seed_means = deltas.groupby(['removed_arm', 'seed'], sort=False)[columns].mean()
    rows = []
    for arm in ARMS[1:]:
        block = seed_means.loc[arm]
        for metric in METRICS:
            values = block['delta_' + metric]
            rows.append(dict(removed_arm=arm, metric=metric, mean_delta=float(values.mean()),
                             sd_across_seed_dataset_means=float(values.std(ddof=1)),
                             n_datasets=5, n_computational_seeds=len(values)))
    return pd.DataFrame(rows)


def save_tables(table, out, prefix=''):
    deltas = paired_deltas(table)
    table.to_csv(out / (prefix + 'ALL_METRICS.csv'), index=False)
    deltas.to_csv(out / (prefix + 'PAIRED_DELTAS.csv'), index=False)
    per_dataset_summary(table).to_csv(out / (prefix + 'PER_DATASET_MEAN_SD.csv'), index=False)
    effect_summary(deltas).to_csv(out / (prefix + 'PER_DATASET_PAIRED_EFFECTS.csv'), index=False)
    means = equal_dataset_means(table)
    means.to_csv(out / (prefix + 'EQUAL_DATASET_MEANS.csv'), index_label='arm')
    overall = equal_dataset_effects(deltas)
    overall.to_csv(out / (prefix + 'EQUAL_DATASET_PAIRED_EFFECTS.csv'), index=False)
    return deltas, means, overall


def screening_table(m):
    value = m.get('screen_metrics_path')
    if not value:
        return None
    path = Path(value)
    digest = m.get('screen_metrics_sha256') or m.get('provenance_sha256', {}).get(str(path))
    base.need(isinstance(digest, str), 'Screening metrics must have a frozen SHA256')
    base.check_hashes({str(path): digest})
    table = pd.read_csv(path)
    base.need({'dataset', 'display', 'seed', 'arm', *METRICS} <= set(table),
              'Screening metric columns differ')
    base.need(table.seed.eq(42).all() and not table.duplicated(['dataset', 'seed', 'arm']).any()
              and set(table.arm) == set(ARMS), 'Screening must remain the original seed-42 scope')
    base.need(table.groupby('dataset').arm.nunique().eq(3).all()
              and set(DATASETS) <= set(table.dataset), 'Incomplete original screening scope')
    base.need(np.isfinite(table[list(METRICS)].to_numpy(dtype=float)).all(),
              'Nonfinite screening metrics')
    return table


def readable_metric_table(table, metric):
    view = table.groupby(['dataset', 'display', 'arm'], sort=False)[metric].agg(['mean', 'std'])
    view['value'] = view.apply(lambda row: f"{row['mean']:.4f} ± {row['std']:.4f}", axis=1)
    return view.value.unstack('arm').reindex(columns=ARMS).to_string()


def readable_effects(overall):
    view = overall.pivot(index='metric', columns='removed_arm', values='mean_delta')
    return view.reindex(index=METRICS, columns=ARMS[1:]).to_string(
        float_format=lambda value: f'{value:+.4f}')


def collect(run, m):
    """Collect the fixed matrix, report honest held-out-seed checks, and plot."""
    run = Path(run)
    table, statuses = checked_rows(run, m)
    old_screen = screening_table(m)
    if old_screen is not None:
        left = table.loc[table.seed.eq(42)].set_index(['dataset', 'arm'])[list(METRICS)].sort_index()
        right = old_screen.loc[old_screen.dataset.isin(DATASETS)].set_index(
            ['dataset', 'arm'])[list(METRICS)].sort_index()
        base.need(left.index.equals(right.index)
                  and np.allclose(left.to_numpy(), right.to_numpy(), rtol=0, atol=EPS),
                  'Selection-seed metrics differ from the frozen screening table')
    out = run / 'evaluations' / base.stamp()
    out.mkdir(parents=True, exist_ok=False)
    deltas, means, overall = save_tables(table, out)
    confirmation = table.loc[table.seed.isin([43, 44])].copy()
    confirmation_deltas, confirmation_means, confirmation_overall = save_tables(
        confirmation, out, prefix='CONFIRMATION_ONLY_')
    table.loc[table.seed.eq(42)].to_csv(out / 'SELECTION_SEED42_METRICS.csv', index=False)
    if old_screen is not None:
        old_screen.to_csv(out / 'ORIGINAL_SCREEN_SEED42_ALL_DATASETS.csv', index=False)
    from CREST_SF05E_figures import make_figures
    make_figures(table, out, screen_table=old_screen)

    lines = [
        '固定五套真实数据：关键模块消融与随机种子复核',
        'Retina / Airway / PBMC3k / Human brain / HNSCC；固定名单，不再按复核结果重新筛选。',
        '5 datasets × 3 computational seeds × 3 arms = 45 verified arm results.',
        'FULL=完整模型；NO_PRUNING=关闭剪枝；NO_MIX=关闭分组混合。',
        '各组均使用原始30+30 epochs；差值为 FULL - 对应关闭模块。',
        'seed42参与了案例选择；seed43/44单独报告计算重复的复核结果。',
        '复用的seed43/44结果来自既有实验；43/44单独汇总不等同于全部结果均为首次观察的独立验证。',
        '三种子标准差表示计算随机性，不表示独立生物学样本变异；未进行显著性检验。',
        '', '三种子汇总：每套先平均种子，再对五套等权平均',
        means.transpose().to_string(float_format=lambda value: f'{value:.4f}'),
        '', '三种子汇总：完整模型减去关闭模块的平均贡献', readable_effects(overall),
        '', '单独复核 seed43/44：五套等权平均',
        confirmation_means.transpose().to_string(float_format=lambda value: f'{value:.4f}'),
        '', '单独复核 seed43/44：完整模型减去关闭模块的平均贡献',
        readable_effects(confirmation_overall),
    ]
    for metric in ('F1', 'MCC'):
        lines.extend(['', metric + '：三种子均值 ± 样本标准差', readable_metric_table(table, metric),
                      '', metric + '：仅seed43/44均值 ± 样本标准差',
                      readable_metric_table(confirmation, metric)])
    gain_rows = []
    for dataset in DATASETS:
        for arm in ARMS[1:]:
            block = confirmation_deltas.loc[confirmation_deltas.dataset.eq(dataset)
                                            & confirmation_deltas.removed_arm.eq(arm)]
            gain_rows.append(dict(dataset=dataset, removed_arm=arm,
                                  positive_F1_MCC_seeds=int((block.delta_F1.gt(EPS)
                                                            & block.delta_MCC.gt(EPS)).sum()),
                                  total_seeds=len(block)))
    stability = pd.DataFrame(gain_rows)
    stability.to_csv(out / 'CONFIRMATION_ONLY_DIRECTION_STABILITY.csv', index=False)
    lines.extend(['', 'seed43/44方向复核：同一种子F1与MCC均提升的次数', stability.to_string(index=False),
                  '', 'PDF / SVG / 600-dpi PNG保存在本结果目录。',
                  '全部七项指标及正负差值均保留；当前五套仍是探索性选择的案例子集。'])
    text = '\n'.join(lines) + '\n'
    (out / 'READBACK.txt').write_text(text, encoding='utf-8')
    caption = (
        'Critical-module ablations on five fixed real-data cases selected after a seed-42 screen. '
        'FULL, NO_PRUNING and NO_MIX denote the complete model, disabled pruning and disabled '
        'ConMix grouping/mixing, respectively. Every arm uses the original 30+30-epoch training '
        'schedule. Points and error bars summarize computational seeds, using the mean and sample '
        'standard deviation; they are not independent biological replicates. Paired effects are '
        'FULL minus the corresponding ablated arm, matched by dataset and seed. Positive and '
        'negative effects are displayed. The main all-seed views contain selection seed42; '
        'tables prefixed CONFIRMATION_ONLY_ contain seeds43 and44 alone. The fixed five cases '
        'are carried forward without re-selection in this collection. Some seed43/44 results '
        'are reused from earlier experiments, so this separate-seed summary is not a claim that '
        'all such results were previously unseen. The cases were not selected independently '
        'of earlier experimental evidence and are not an unbiased estimate over all real datasets. '
        'The original full seed-42 screening scope is preserved separately. No significance stars '
        'or inferential p-values are reported. F1, MCC, Precision, Recall, NMI, ARI and BPMS are '
        'reported without using predicted cluster count as an ablation outcome.\n')
    (out / 'FIGURE_CAPTIONS.txt').write_text(caption, encoding='utf-8')
    base.dump(out / 'PROVENANCE.json', dict(
        run=str(run), manifest_sha256=base.sha(run / 'MANIFEST.json'),
        worker_status_sha256=statuses, datasets=list(DATASETS), seeds=list(SEEDS), arms=list(ARMS),
        metrics=list(METRICS), selection_seed=42, separately_reported_validation_seeds=[43, 44],
        scope='Fixed exploratory five-dataset subset; computational repeats; no re-selection.',
        output_sha256={str(path): base.sha(path) for path in sorted(out.rglob('*')) if path.is_file()}))
    base.dump(run / 'EVALUATION_LATEST.json', {'path': str(out)})
    print(text, 'RESULTS:', out, flush=True)
    return out

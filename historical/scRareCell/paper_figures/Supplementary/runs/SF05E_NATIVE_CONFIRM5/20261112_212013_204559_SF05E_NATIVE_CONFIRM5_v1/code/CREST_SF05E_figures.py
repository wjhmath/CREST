"""Publication figures for frozen five-dataset, three-seed native ablations.

Only observed scores are plotted. Error bars are sample SD over computational
seeds, not biological uncertainty. The exploratory seed-42 screen is shown
separately when supplied and is never pooled with the three-seed figure.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

DATASETS = ('GSE63473_Retina', 'GSE103354', 'PBMC3k', 'GSE67835', 'GSE103322')
LABELS = ('Retina', 'Airway', 'PBMC3k', 'Brain', 'HNSCC')
SEEDS = (42, 43, 44)
ARMS = ('FULL', 'NO_PRUNING', 'NO_MIX')
METRICS = ('F1', 'MCC', 'Precision', 'Recall', 'NMI', 'ARI', 'BPMS')
COLORS = {'FULL': '#167D8D', 'NO_PRUNING': '#D98C32', 'NO_MIX': '#8A6BAE'}
ARM_LABELS = {'FULL': 'Complete', 'NO_PRUNING': 'No pruning',
              'NO_MIX': 'No grouped mixing'}
MARKERS = {'FULL': 'o', 'NO_PRUNING': 's', 'NO_MIX': '^'}
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 10,
         'axes.titleweight': 'medium', 'axes.labelsize': 8.5, 'xtick.labelsize': 8,
         'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .65,
         'lines.linewidth': 1.1, 'pdf.fonttype': 42, 'ps.fonttype': 42,
         'svg.fonttype': 'none', 'savefig.facecolor': 'white',
         'axes.facecolor': 'white', 'figure.facecolor': 'white',
         'text.color': '#252A31', 'axes.labelcolor': '#252A31',
         'xtick.color': '#49515B', 'ytick.color': '#49515B',
         'axes.edgecolor': '#AAB0B8'}


def _validate(table):
    required = {'dataset', 'seed', 'arm', *METRICS}
    if not required <= set(table):
        raise ValueError('Figure table lacks fields: ' + ', '.join(sorted(required - set(table))))
    if table.duplicated(['dataset', 'seed', 'arm']).any():
        raise ValueError('Duplicate dataset/seed/arm figure rows')
    observed = set(map(tuple, table[['dataset', 'seed', 'arm']].itertuples(index=False, name=None)))
    expected = {(dataset, seed, arm) for dataset in DATASETS for seed in SEEDS for arm in ARMS}
    if observed != expected:
        raise ValueError('Figures require exactly five fixed datasets, three seeds and three arms')
    values = table[list(METRICS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite scores cannot be plotted')
    for metric in METRICS:
        low = -1 if metric in ('MCC', 'ARI') else 0
        if not table[metric].between(low - 1e-10, 1 + 1e-10).all():
            raise ValueError('Score outside its permitted range: ' + metric)


def _save(fig, out, stem):
    paths = []
    for extension in ('pdf', 'svg', 'png'):
        path = out / (stem + '.' + extension)
        fig.savefig(path, dpi=600 if extension == 'png' else 300,
                    bbox_inches='tight', pad_inches=.08)
        paths.append(str(path))
    plt.close(fig)
    return paths


def _clean(ax, grid_axis='y'):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, width=.65)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color='#E6E8EB', linewidth=.6)


def _paired(table, metric, seeds=SEEDS):
    wide = table.pivot(index=['dataset', 'seed'], columns='arm', values=metric)
    return {arm: (wide.FULL - wide[arm]).unstack('seed').reindex(
        index=DATASETS, columns=seeds) for arm in ARMS[1:]}


def _absolute_panel(ax, table, metric, seeds=SEEDS):
    _clean(ax)
    positions = np.arange(len(DATASETS))
    offsets = (-.22, 0, .22)
    jitter = np.linspace(-.036, .036, len(seeds))
    lower, upper = [0.0], [1.0]
    for arm, offset in zip(ARMS, offsets):
        block = table.loc[table.arm.eq(arm)].pivot(index='dataset', columns='seed', values=metric)
        block = block.reindex(index=DATASETS, columns=seeds)
        means, sd = block.mean(axis=1).to_numpy(), block.std(axis=1, ddof=1).to_numpy()
        lower.extend(means - sd)
        upper.extend(means + sd)
        lower.extend(block.to_numpy().ravel())
        upper.extend(block.to_numpy().ravel())
        for seed_index in range(len(seeds)):
            ax.scatter(positions + offset + jitter[seed_index], block.iloc[:, seed_index],
                       s=9, marker=MARKERS[arm], color=COLORS[arm], alpha=.32,
                       linewidths=0, zorder=3)
        ax.errorbar(positions + offset, means, yerr=sd, fmt=MARKERS[arm],
                    color=COLORS[arm], markersize=5.2, capsize=2.4, capthick=.8,
                    elinewidth=1.05, markeredgecolor='white', markeredgewidth=.55,
                    linestyle='none', zorder=4)
    bottom = min(lower)
    top = max(upper)
    margin = .035 * max(.25, top - bottom)
    ax.set_ylim(bottom - margin if bottom < 0 else 0, top + margin)
    ax.set_xlim(-.55, len(DATASETS) - .45)
    ax.set_xticks(positions)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel(metric)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))


def _effect_panel(ax, table, metric, limit, seeds=SEEDS):
    _clean(ax, 'x')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.axvline(0, color='#6C727B', linewidth=.9, zorder=1)
    positions = np.arange(len(DATASETS))
    paired = _paired(table, metric, seeds)
    for arm, offset in zip(ARMS[1:], (-.13, .13)):
        block = paired[arm]
        means, sd = block.mean(axis=1), block.std(axis=1, ddof=1)
        ax.errorbar(means, positions + offset, xerr=sd, fmt=MARKERS[arm],
                    color=COLORS[arm], markersize=5.2, capsize=2.4, capthick=.8,
                    elinewidth=1.05, markeredgecolor='white', markeredgewidth=.55,
                    linestyle='none', zorder=3)
    ax.set_yticks(positions)
    ax.set_yticklabels(LABELS)
    ax.set_ylim(len(DATASETS) - .55, -.45)
    ax.set_xlim(-limit, limit)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, symmetric=True))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f'{value:+.2f}' if value else '0'))
    ax.set_xlabel('Complete − module disabled')


def _main_figure(table, out, seeds=SEEDS, stem='SF05E_critical_modules'):
    # Shared contribution scale makes F1 and MCC magnitudes comparable.
    extents = []
    for metric in ('F1', 'MCC'):
        for block in _paired(table, metric, seeds).values():
            extents.extend((block.mean(axis=1).abs() + block.std(axis=1, ddof=1)).tolist())
    limit = max(.025, max(extents) * 1.16)
    fig, axes = plt.subplots(2, 2, figsize=(8.25, 6.65),
                             gridspec_kw={'width_ratios': (1.15, 1)})
    fig.subplots_adjust(left=.08, right=.98, bottom=.10, top=.88, wspace=.34, hspace=.43)
    for row, metric in enumerate(('F1', 'MCC')):
        _absolute_panel(axes[row, 0], table, metric, seeds)
        _effect_panel(axes[row, 1], table, metric, limit, seeds)
        axes[row, 0].set_title(metric + ' by dataset', loc='left', pad=11)
        axes[row, 1].set_title('Paired ' + metric + ' changes', loc='left', pad=11)
    for letter, ax in zip('ABCD', axes.flat):
        ax.text(-.13, 1.08, letter, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=12, fontweight='bold', clip_on=False)
    handles = [Line2D([], [], color=COLORS[arm], marker=MARKERS[arm], linestyle='none',
                      markersize=6, label=ARM_LABELS[arm]) for arm in ARMS]
    fig.legend(handles=handles, ncol=3, frameon=False, loc='upper center',
               bbox_to_anchor=(.51, .998), handletextpad=.5, columnspacing=2.3)
    subtitle = ('Mean ± SD over three paired computational seeds' if len(seeds) == 3 else
                'Mean ± SD over additional computational seeds 43 and 44')
    fig.text(.51, .929, subtitle,
             ha='center', fontsize=8, color='#606772')
    return _save(fig, out, stem)


def _heatmap_figure(table, out):
    matrices = {}
    for arm in ARMS[1:]:
        matrices[arm] = np.column_stack([
            _paired(table, metric)[arm].mean(axis=1).to_numpy() for metric in METRICS])
    maximum = max(float(np.max(np.abs(matrix))) for matrix in matrices.values())
    maximum = max(.01, np.ceil(maximum * 100) / 100)
    cmap = colors.LinearSegmentedColormap.from_list('warm_neutral_teal',
                                                   ['#B45A3B', '#F8F8F5', '#167D8D'])
    norm = colors.TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.4))
    fig.subplots_adjust(left=.13, right=.97, bottom=.18, top=.92, hspace=.50)
    for letter, ax, arm, title in zip('AB', axes, ARMS[1:],
            ('Pruning contribution', 'Grouped-mixing contribution')):
        matrix = matrices[arm]
        plotted = ax.imshow(matrix, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
        ax.set_xticks(np.arange(len(METRICS)))
        ax.set_xticklabels(METRICS)
        ax.set_yticks(np.arange(len(DATASETS)))
        ax.set_yticklabels(LABELS)
        ax.tick_params(length=0, pad=7)
        ax.set_xticks(np.arange(-.5, len(METRICS), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(DATASETS), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1.1)
        ax.tick_params(which='minor', bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title + ': complete − ' + ARM_LABELS[arm].lower(), loc='left', pad=11)
        ax.text(-.13, 1.09, letter, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=12, fontweight='bold', clip_on=False)
        for row in range(len(DATASETS)):
            for column in range(len(METRICS)):
                value = matrix[row, column]
                rgb = np.array(cmap(norm(value))[:3])
                luminance = np.dot(rgb, [.2126, .7152, .0722])
                text_color = 'white' if luminance < .47 else '#252A31'
                text = '+0.000' if abs(value) < .0005 else f'{value:+.3f}'
                ax.text(column, row, text, ha='center', va='center', color=text_color, fontsize=8)
    cax = fig.add_axes([.29, .071, .51, .022])
    bar = fig.colorbar(plotted, cax=cax, orientation='horizontal')
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=.6)
    bar.locator = ticker.MaxNLocator(nbins=5, symmetric=True)
    bar.update_ticks()
    bar.set_label('Mean paired change across seeds 42, 43 and 44', labelpad=5)
    return _save(fig, out, 'SF05E_all_metrics')


def _screen_figure(screen, out):
    required = {'dataset', 'seed', 'arm', 'F1', 'MCC'}
    if not required <= set(screen) or screen.duplicated(['dataset', 'seed', 'arm']).any():
        raise ValueError('Invalid all-dataset screening table')
    if set(screen.seed) != {42} or set(screen.arm) != set(ARMS):
        raise ValueError('All-dataset screening plot requires seed42 native three-arm scores')
    if not np.isfinite(screen[['F1', 'MCC']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite all-dataset screening scores')
    order = sorted(screen.dataset.unique())
    changes = {}
    for metric in ('F1', 'MCC'):
        wide = screen.pivot(index='dataset', columns='arm', values=metric).reindex(order)
        if wide.isna().any().any():
            raise ValueError('Incomplete screened dataset arms')
        changes[metric] = {arm: wide.FULL - wide[arm] for arm in ARMS[1:]}
    bound = max(float(series.abs().max()) for blocks in changes.values() for series in blocks.values())
    limit = max(.025, bound * 1.16)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, max(4.0, .25 * len(order) + 1.7)), sharey=True)
    fig.subplots_adjust(left=.24, right=.98, bottom=.11, top=.83, wspace=.23)
    positions = np.arange(len(order))
    for letter, ax, metric in zip('AB', axes, ('F1', 'MCC')):
        _clean(ax, 'x')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.axvline(0, color='#6C727B', linewidth=.9, zorder=1)
        for arm, offset in zip(ARMS[1:], (-.13, .13)):
            ax.scatter(changes[metric][arm], positions + offset, marker=MARKERS[arm],
                       s=27, color=COLORS[arm], edgecolors='white', linewidths=.4, zorder=3)
        ax.set_yticks(positions)
        ax.set_yticklabels(order)
        ax.set_ylim(len(order) - .55, -.45)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5, symmetric=True))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f'{value:+.2f}' if value else '0'))
        ax.set_xlabel('Complete − module disabled')
        ax.set_title(metric + ' change', loc='left', pad=10)
        ax.text(-.09, 1.025, letter, transform=ax.transAxes, fontsize=12, fontweight='bold')
    handles = [Line2D([], [], color=COLORS[arm], marker=MARKERS[arm], linestyle='none',
                      markersize=6, label='Complete − ' + ARM_LABELS[arm].lower()) for arm in ARMS[1:]]
    fig.legend(handles=handles, ncol=2, frameon=False, loc='upper center',
               bbox_to_anchor=(.59, .985), handletextpad=.5, columnspacing=2.1)
    fig.text(.59, .925, f'All {len(order)} screened datasets · single seed 42',
             ha='center', fontsize=8, color='#606772')
    return _save(fig, out, 'SF05E_all_screened_seed42')


def make_figures(table, out, screen_table=None):
    """Save vector PDF/SVG and 600-dpi PNG files; return paths by figure name.

    ``table`` must contain the exact 45 observed native dataset/seed/arm rows.
    ``screen_table`` optionally contains all original seed-42 screening rows,
    including those not chosen as examples. No reranking or filtering occurs.
    """
    table = table.copy()
    _validate(table)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        outputs = {'critical_modules': _main_figure(table, out),
                   'additional_seeds': _main_figure(table.loc[table.seed.isin((43, 44))], out,
                                                    seeds=(43, 44), stem='SF05E_additional_seeds'),
                   'all_metrics': _heatmap_figure(table, out)}
        if screen_table is not None:
            outputs['all_screened_seed42'] = _screen_figure(screen_table.copy(), out)
    return outputs

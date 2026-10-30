"""
Stage 3 of the grid vs. vector experiment: errors against the vector truth, summaries, paired tests, grid-against-grid differences, diagnostics and analysis figures (brief §12). pandas and scipy.stats only, serial. Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.analysis [--root output/grid_vs_vector]
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from grid_vs_vector import config  # noqa: E402
from grid_vs_vector.plots import PARADIGM_COLOURS, PARADIGM_LABELS  # noqa: E402

LOG_RATIO_METRICS = ('NP', 'PD', 'AREA_MN', 'ED', 'SHAPE_MN_CIRC', 'ENN_MN')
ABS_ERR_METRICS = ('SHDI', 'PAFRAC')
TRUTH_METRICS = tuple(m for m in config.METRICS if m not in config.GRID_ONLY_METRICS)
GRID_PAIRS = (('sq4', 'hex'), ('sq8', 'hex'), ('sq4', 'sq8'))

# how each factor appears on an x-axis: the configs.csv column holding its level, and the axis label (spatial factors in metres)
FACTOR_AXIS = {
    'k': ('k', 'number of classes k'), 'minority_share': ('minority_share', 'minority share'), 'N': ('extent_m', 'extent (m)'),
    'g_cells': ('g_m', 'feature scale g (m)'), 'element_cells': ('element_m2', 'element area (m²)'), 'shape_size': ('maxL_m', 'shape size maxL (m), minL = maxL / 4'),
    'h': ('h', 'h'), 'p': ('p', 'p'), 'w_cells': ('w_m', 'width w (m)'), 'bearing_deg': ('bearing_deg', 'bearing β (°)'),
}


# ======== LOADING ========

def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The raw rows, the configurations and the diagnostics of a stage 1 output directory."""
    shards = sorted((root / 'results' / 'raw').glob('*.csv'))
    raw = pd.concat([pd.read_csv(s) for s in shards if s.stat().st_size > 1], ignore_index=True)
    configs = pd.read_csv(root / 'results' / 'configs.csv')
    diagnostics = pd.read_csv(root / 'results' / 'diagnostics.csv')
    return raw, configs, diagnostics


def wide(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (config, replicate, metric), one column per paradigm."""
    return raw.pivot_table(index=['config_id', 'family', 'generator', 'replicate', 'metric'], columns='paradigm', values='value', aggfunc='first', dropna=False).reset_index()


def _compared(metric: str) -> list[str]:
    """The grid paradigms compared with the truth for a metric."""
    if metric in config.GRID_ONLY_METRICS:
        return []
    return ['sq', 'hex'] if metric in config.ADJACENCY_FREE_METRICS else ['sq4', 'sq8', 'hex']


# ======== §12.1 ERRORS ========

def errors(w: pd.DataFrame) -> pd.DataFrame:
    """Long table of grid-against-truth errors per replicate: abs_err, rel_err, log_ratio (flagged when undefined) and the primary error of the metric."""
    parts = []
    for metric in TRUTH_METRICS:
        sub = w[w['metric'] == metric]
        for paradigm in _compared(metric):
            truth = config.TRUTH_OF[paradigm]
            grid_value, truth_value = sub[paradigm].to_numpy(float), sub[truth].to_numpy(float)
            with np.errstate(divide='ignore', invalid='ignore'):
                rel = np.where(truth_value != 0, (grid_value - truth_value) / truth_value, np.nan)
                defined = (grid_value > 0) & (truth_value > 0)
                log_ratio = np.where(defined, np.log(np.where(defined, grid_value, 1) / np.where(defined, truth_value, 1)), np.nan)
            frame = sub[['config_id', 'family', 'generator', 'replicate', 'metric']].copy()
            frame['paradigm'], frame['truth'] = paradigm, truth
            frame['grid_value'], frame['truth_value'] = grid_value, truth_value
            frame['abs_err'] = grid_value - truth_value
            frame['rel_err'] = rel
            frame['log_ratio'] = log_ratio
            frame['log_ratio_undefined'] = ~defined
            frame['primary_err'] = log_ratio if metric in LOG_RATIO_METRICS else frame['abs_err'].to_numpy()
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def identity_check(err: pd.DataFrame) -> pd.DataFrame:
    """Numerical check of the expected redundancy: with no background, PD × AREA_MN = 100 for every landscape, so log_ratio(AREA_MN) = −log_ratio(PD), and log_ratio(PD) − log_ratio(NP) is the log of the truth-to-grid area ratio, the same in every replicate of a configuration."""
    key = ['config_id', 'replicate', 'paradigm']
    lr = err[err['metric'].isin(['NP', 'PD', 'AREA_MN'])].pivot_table(index=key, columns='metric', values='log_ratio').reset_index()
    values = err[err['metric'].isin(['PD', 'AREA_MN'])].pivot_table(index=key, columns='metric', values=['grid_value', 'truth_value']).reset_index()
    rows = []
    for paradigm, sub in lr.groupby('paradigm'):
        area_offset = (sub['PD'] - sub['NP']).groupby(sub['config_id']).agg(lambda s: s.max() - s.min())
        vals = values[values['paradigm'] == paradigm]
        rows.append({
            'paradigm': paradigm,
            'max_abs(lr_PD + lr_AREA_MN)': float((sub['PD'] + sub['AREA_MN']).abs().max()),
            'max_range_within_config(lr_PD - lr_NP)': float(area_offset.max()),
            'max_abs(grid PD*AREA_MN - 100)': float((vals[('grid_value', 'PD')] * vals[('grid_value', 'AREA_MN')] - 100).abs().max()),
            'max_abs(truth PD*AREA_MN - 100)': float((vals[('truth_value', 'PD')] * vals[('truth_value', 'AREA_MN')] - 100).abs().max()),
        })
    return pd.DataFrame(rows)


# ======== §12.2 SUMMARIES AND TESTS ========

def _win_rates(err: pd.DataFrame) -> pd.DataFrame:
    """Share of replicates (among those where every compared paradigm is defined) in which each paradigm has the smallest |primary error|, ties split."""
    table = err.pivot_table(index=['config_id', 'replicate', 'metric'], columns='paradigm', values='primary_err').abs()
    rows = []
    for metric in TRUTH_METRICS:
        paradigms = _compared(metric)
        sub = table.xs(metric, level='metric')[paradigms].dropna()
        if sub.empty:
            continue
        best = sub.to_numpy() == sub.min(axis=1).to_numpy()[:, None]
        share = best / best.sum(axis=1, keepdims=True)
        frame = pd.DataFrame(share, index=sub.index, columns=paradigms).groupby(level='config_id').mean()
        for paradigm in paradigms:
            rows += [{'config_id': cid, 'metric': metric, 'paradigm': paradigm, 'win_rate': rate} for cid, rate in frame[paradigm].items()]
    return pd.DataFrame(rows)


def summary(err: pd.DataFrame) -> pd.DataFrame:
    """Per (config, paradigm, metric): bias, SD, RMSE, MAE of the primary error, its definedness rate and the win rate."""
    grouped = err.groupby(['config_id', 'family', 'generator', 'paradigm', 'metric'])['primary_err']
    out = pd.DataFrame({
        'n': grouped.size(),
        'bias': grouped.mean(),
        'sd': grouped.std(),
        'rmse': grouped.apply(lambda s: float(np.sqrt(np.nanmean(s ** 2))) if s.notna().any() else np.nan),
        'mae': grouped.apply(lambda s: float(np.nanmean(s.abs())) if s.notna().any() else np.nan),
        'median': grouped.median(),
        'q25': grouped.quantile(0.25),
        'q75': grouped.quantile(0.75),
        'definedness': grouped.apply(lambda s: s.notna().mean()),
    }).reset_index()
    out['primary_measure'] = np.where(out['metric'].isin(LOG_RATIO_METRICS), 'log_ratio', 'abs_err')
    return out.merge(_win_rates(err), on=['config_id', 'metric', 'paradigm'], how='left')


def holm(p: list[float]) -> list[float]:
    """Holm-adjusted p-values (NaN stays NaN and does not count towards the number of tests)."""
    p = np.asarray(p, float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid], kind='mergesort')]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Paired two-sided Wilcoxon signed-rank test of a against b; NaN when undefined (too few pairs, or all differences zero)."""
    if len(a) < 2 or np.all(a - b == 0):
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = stats.wilcoxon(a, b)
    return float(result.statistic), float(result.pvalue)


def tests(err: pd.DataFrame) -> pd.DataFrame:
    """Neutral configurations: Friedman test on |primary error| across sq4, sq8 and hex, then pairwise Wilcoxon tests with Holm correction within each (config, metric); SHDI and ED: one Wilcoxon test, sq against hex. Only replicates where every compared paradigm is defined enter."""
    neutral = err[err['family'] == 'neutral']
    table = neutral.pivot_table(index=['config_id', 'generator', 'metric', 'replicate'], columns='paradigm', values='primary_err').abs()
    rows = []
    for (cid, generator, metric), sub in table.groupby(level=['config_id', 'generator', 'metric']):
        paradigms = _compared(metric)
        data = sub[paradigms].dropna()
        n = len(data)
        head = {'config_id': cid, 'generator': generator, 'metric': metric, 'n': n}
        if len(paradigms) == 3:
            stat = p = np.nan
            if n >= 3 and not np.all(data.to_numpy() == data.to_numpy()[:, :1]):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    result = stats.friedmanchisquare(*(data[c].to_numpy() for c in paradigms))
                stat, p = float(result.statistic), float(result.pvalue)
            rows.append({**head, 'test': 'friedman', 'comparison': 'sq4,sq8,hex', 'statistic': stat, 'p': p, 'p_holm': np.nan, 'median_abs_err_diff': np.nan})
            pairs = [('sq4', 'sq8'), ('sq4', 'hex'), ('sq8', 'hex')]
        else:
            pairs = [('sq', 'hex')]
        results = [_wilcoxon(data[a].to_numpy(), data[b].to_numpy()) for a, b in pairs]
        adjusted = holm([p for _, p in results]) if len(pairs) > 1 else [p for _, p in results]
        for (a, b), (stat, p), p_adj in zip(pairs, results, adjusted):
            rows.append({**head, 'test': 'wilcoxon', 'comparison': f'{a}-{b}', 'statistic': stat, 'p': p, 'p_holm': p_adj,
                         'median_abs_err_diff': float(np.median(data[a] - data[b])) if n else np.nan})
    return pd.DataFrame(rows)


# ======== §12.3 GRID AGAINST GRID ========

def grid_vs_grid(w: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-replicate differences sq4 − hex, sq8 − hex and sq4 − sq8 (sq − hex for SHDI and ED) for every metric, their summaries and, for neutral configurations, paired Wilcoxon tests with Holm correction within each (config, metric)."""
    parts = []
    for metric in config.METRICS:
        sub = w[w['metric'] == metric]
        pairs = [('sq', 'hex')] if metric in config.ADJACENCY_FREE_METRICS else list(GRID_PAIRS)
        for a, b in pairs:
            frame = sub[['config_id', 'family', 'generator', 'replicate', 'metric']].copy()
            frame['comparison'] = f'{a}-{b}'
            frame['a'], frame['b'] = sub[a].to_numpy(float), sub[b].to_numpy(float)
            frame['diff'] = frame['a'] - frame['b']
            parts.append(frame)
    diffs = pd.concat(parts, ignore_index=True)

    rows = []
    for (cid, family, generator, metric), sub in diffs.groupby(['config_id', 'family', 'generator', 'metric']):
        comparisons = list(sub.groupby('comparison', sort=False))
        tested = []
        for comparison, s in comparisons:
            d = s.dropna(subset=['a', 'b'])
            stat, p = _wilcoxon(d['a'].to_numpy(), d['b'].to_numpy()) if family == 'neutral' else (np.nan, np.nan)
            tested.append(p)
            x = s['diff']
            rows.append({'config_id': cid, 'family': family, 'generator': generator, 'metric': metric, 'comparison': comparison, 'n': len(x),
                         'mean': x.mean(), 'sd': x.std(), 'rmse': float(np.sqrt(np.nanmean(x ** 2))) if x.notna().any() else np.nan,
                         'mae': float(np.nanmean(x.abs())) if x.notna().any() else np.nan, 'median': x.median(),
                         'definedness': x.notna().mean(), 'wilcoxon_statistic': stat, 'p': p})
        adjusted = holm(tested) if len(tested) > 1 else tested
        for row, p_adj in zip(rows[-len(tested):], adjusted):
            row['p_holm'] = p_adj
    return diffs, pd.DataFrame(rows)


# ======== §12.4 DIAGNOSTICS ========

def footprint_effect(w: pd.DataFrame) -> pd.DataFrame:
    """vector_sq against vector_hex per metric: how much the footprint shape alone changes the truth."""
    sub = w[w['metric'].isin(TRUTH_METRICS)].copy()
    sub['diff'] = sub['vector_sq'] - sub['vector_hex']
    with np.errstate(divide='ignore', invalid='ignore'):
        sub['log_ratio'] = np.where((sub['vector_sq'] > 0) & (sub['vector_hex'] > 0), np.log(sub['vector_sq'] / sub['vector_hex']), np.nan)
    return sub.groupby(['config_id', 'family', 'generator', 'metric']).agg(
        mean_diff=('diff', 'mean'), median_diff=('diff', 'median'), mean_log_ratio=('log_ratio', 'mean'), median_log_ratio=('log_ratio', 'median')).reset_index()


def pland_drift(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """PLAND of each grid minus that of its truth, per configuration and class."""
    ok = diagnostics[diagnostics['status'] == 'ok']
    rows = []
    for j in range(8):
        for grid, truth in (('sq', 'vector_sq'), ('hex', 'vector_hex')):
            g, t = f'pland_{grid}_c{j}', f'pland_{truth}_c{j}'
            if g not in ok.columns:
                continue
            drift = (ok[g] - ok[t]).groupby(ok['config_id'])
            frame = pd.DataFrame({'mean_drift': drift.mean(), 'sd_drift': drift.std(), 'max_abs_drift': drift.apply(lambda s: s.abs().max()),
                                  'mean_truth_pland': ok[t].groupby(ok['config_id']).mean()}).dropna(subset=['mean_drift']).reset_index()
            frame['class'], frame['grid'] = j, grid
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def point_adjacency_check(diagnostics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of replicates where NP of a clipped truth differs between point_adj=True and False, and the exceptions."""
    ok = diagnostics[diagnostics['status'] == 'ok']
    rows, exceptions = [], []
    for truth in ('vector_sq', 'vector_hex'):
        differs = ok[f'np_point_adj_{truth}'] != ok[f'np_{truth}']
        rows.append({'truth': truth, 'replicates': len(ok), 'n_differ': int(differs.sum()), 'share_differ': float(differs.mean())})
        exceptions.append(ok.loc[differs, ['config_id', 'generator', 'replicate', f'np_{truth}', f'np_point_adj_{truth}']].assign(truth=truth))
    return pd.DataFrame(rows), pd.concat(exceptions, ignore_index=True)


def uniform_ties(diagnostics: pd.DataFrame, configs: pd.DataFrame) -> pd.DataFrame:
    """Tied and near-tied cells (see metrics.run_replicate) per uniform configuration."""
    columns = ['config_id', 'generator', 'n_tied_cells_sq', 'n_tied_cells_hex', 'n_near_tied_cells_sq', 'n_near_tied_cells_hex']
    uniform = diagnostics[(diagnostics['family'] == 'uniform') & (diagnostics['status'] == 'ok')][columns]
    return uniform.merge(configs[['config_id', 'N', 'k', 'w_cells', 'w_m', 'bearing_deg']], on='config_id').sort_values(['generator', 'N', 'k', 'w_cells', 'bearing_deg'])


def rankings(summ: pd.DataFrame, configs: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and metric, the paradigms ranked by median |primary error| (ties by MAE), with the factor levels, to locate where the ranking flips."""
    s = summ.copy()
    s['median_abs'] = s['median'].abs()
    rows = []
    for (cid, metric), sub in s.groupby(['config_id', 'metric']):
        sub = sub.sort_values(['median_abs', 'mae'], kind='mergesort')
        rows.append({'config_id': cid, 'metric': metric, 'ranking': ' < '.join(sub['paradigm']), 'best': sub['paradigm'].iloc[0],
                     'best_win_rate': sub['win_rate'].iloc[0] if 'win_rate' in sub else np.nan})
    return pd.DataFrame(rows).merge(configs, on='config_id')


# ======== §12.5 FIGURES ========

def _sweeps(configs: pd.DataFrame) -> list[tuple[str, str, str, pd.DataFrame]]:
    """Every (family, generator, factor) sweep with its configurations, ordered by factor level."""
    sweeps = []
    for (family, generator), sub in configs.groupby(['family', 'generator']):
        factors = config.DESIGN[family]['factors']
        for factor, spec in factors.items():
            if generator not in spec['applies_to']:
                continue
            members = sub[sub['factors'].str.split(';').apply(lambda fs: factor in fs)]
            if len(members) > 1:
                column = FACTOR_AXIS[factor][0]
                sweeps.append((family, generator, factor, members.sort_values(column)))
    return sweeps


def error_vs_factor_figures(summ: pd.DataFrame, configs: pd.DataFrame, out: Path) -> int:
    """For each generator and each factor it varies, the median primary error per paradigm with an IQR band against the factor level, one panel per metric."""
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for family, generator, factor, members in _sweeps(configs):
        column, label = FACTOR_AXIS[factor]
        fig, axes = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True)
        for ax, metric in zip(axes.flat, TRUTH_METRICS):
            sub = summ[(summ['metric'] == metric) & summ['config_id'].isin(members['config_id'])].merge(members[['config_id', column]], on='config_id')
            for paradigm in _compared(metric):
                line = sub[sub['paradigm'] == paradigm].sort_values(column)
                if line.empty:
                    continue
                colour = PARADIGM_COLOURS[paradigm]
                ax.plot(line[column], line['median'], marker='o', markersize=5, linewidth=2, color=colour, label=PARADIGM_LABELS[paradigm])
                if family == 'neutral':
                    ax.fill_between(line[column], line['q25'], line['q75'], color=colour, alpha=0.15, linewidth=0)
            ax.axhline(0, color='#444444', linewidth=0.8)
            ax.set_title(metric, fontsize=11)
            ax.set_ylabel(f'{"log(grid / truth)" if metric in LOG_RATIO_METRICS else "grid − truth"}', fontsize=9)
            ax.grid(color='#ececec', linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
        for ax in axes[-1]:
            ax.set_xlabel(label, fontsize=9)
        handles = [plt.Line2D([], [], color=PARADIGM_COLOURS[p], linewidth=2, marker='o', label=PARADIGM_LABELS[p]) for p in ('sq4', 'sq8', 'sq', 'hex')]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
        what = 'median primary error, IQR band across replicates' if family == 'neutral' else 'primary error (deterministic)'
        fig.suptitle(f'{family} · {generator}: error against {factor} ({what}; sq = sq (4 = 8) for SHDI and ED)', fontsize=12)
        fig.tight_layout(rect=(0, 0.05, 1, 0.95))
        fig.savefig(out / f'{family}_{generator}_{factor}.png', dpi=100)
        plt.close(fig)
        count += 1
    return count


def win_rate_figures(summ: pd.DataFrame, out: Path) -> None:
    """Win rate per paradigm and metric, over all neutral configurations and per generator."""
    out.mkdir(parents=True, exist_ok=True)
    neutral = summ[summ['family'] == 'neutral']
    groups = [('all neutral configurations', 'all', neutral)] + [(g, g, neutral[neutral['generator'] == g]) for g in config.NEUTRAL_GENERATORS]
    for title, name, sub in groups:
        rates = sub.groupby(['metric', 'paradigm'])['win_rate'].mean()
        fig, ax = plt.subplots(figsize=(12, 4.8))
        positions, labels = [], []
        x = 0.0
        for metric in TRUTH_METRICS:
            paradigms = _compared(metric)
            for i, paradigm in enumerate(paradigms):
                value = rates.get((metric, paradigm), np.nan)
                ax.bar(x + i * 0.27, value, width=0.25, color=PARADIGM_COLOURS[paradigm], edgecolor='white', linewidth=1)
            positions.append(x + (len(paradigms) - 1) * 0.27 / 2)
            labels.append(metric)
            x += 1.1
        ax.axhline(1 / 3, color='#999999', linewidth=0.8, linestyle=':')
        ax.axhline(1 / 2, color='#999999', linewidth=0.8, linestyle='--')
        ax.set_xticks(positions, labels, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_ylabel('win rate (share of replicates)')
        ax.grid(axis='y', color='#ececec')
        ax.set_axisbelow(True)
        handles = [plt.Rectangle((0, 0), 1, 1, color=PARADIGM_COLOURS[p], label=PARADIGM_LABELS[p]) for p in ('sq4', 'sq8', 'sq', 'hex')]
        ax.legend(handles=handles, ncol=4, loc='upper right', frameon=False, fontsize=9)
        ax.set_title(f'Win rate (smallest |primary error|, ties split) — {title}; dotted 1/3, dashed 1/2 = chance', fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f'win_rate_{name}.png', dpi=100)
        plt.close(fig)


def grid_vs_grid_figures(diffs: pd.DataFrame, configs: pd.DataFrame, out: Path) -> None:
    """Box plots of the pairwise grid differences of PLADJ and SHAPE_MN_LAT per configuration, one figure per generator."""
    out.mkdir(parents=True, exist_ok=True)
    colours = {'sq4-hex': PARADIGM_COLOURS['sq4'], 'sq8-hex': PARADIGM_COLOURS['sq8'], 'sq4-sq8': '#7b7b7b'}
    for (family, generator), members in configs.groupby(['family', 'generator']):
        members = members.sort_values('factors')
        labels = [_short_label(row) for _, row in members.iterrows()]
        fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.9 * len(members) + 3), 8.5), sharex=True)
        for ax, metric in zip(axes, config.GRID_ONLY_METRICS):
            for j, comparison in enumerate(colours):
                data = [diffs[(diffs['config_id'] == cid) & (diffs['metric'] == metric) & (diffs['comparison'] == comparison)]['diff'].dropna().to_numpy() for cid in members['config_id']]
                positions = np.arange(len(members)) + (j - 1) * 0.27
                if family == 'neutral':
                    box = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=positions, widths=0.22, patch_artist=True, showfliers=False, medianprops={'color': 'black'})
                    for patch in box['boxes']:
                        patch.set(facecolor=colours[comparison], alpha=0.6, edgecolor=colours[comparison])
                else:
                    ax.scatter(positions, [d[0] if len(d) else np.nan for d in data], color=colours[comparison], s=30, zorder=3)
            ax.axhline(0, color='#444444', linewidth=0.8)
            ax.set_ylabel(f'{metric} difference')
            ax.grid(axis='y', color='#ececec')
            ax.set_axisbelow(True)
            if metric == 'PLADJ':
                ax.set_title('PLADJ (sq8 = queen adjacency, no FRAGSTATS equivalent)', fontsize=10)
            else:
                ax.set_title('SHAPE_MN_LAT (lattice-calibrated shape index)', fontsize=10)
        axes[-1].set_xticks(range(len(members)), labels, rotation=60, ha='right', fontsize=8)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in colours.items()]
        fig.legend(handles=handles, loc='upper right', ncol=3, frameon=False)
        fig.suptitle(f'{family} · {generator}: grid against grid', fontsize=12, x=0.3)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f'{family}_{generator}.png', dpi=100)
        plt.close(fig)


def _short_label(row: pd.Series) -> str:
    """Short x-axis label of a configuration: its varied factor and level."""
    factors = row['factors'].split(';')
    if 'baseline' in factors:
        return 'baseline'
    factor = factors[0]
    if factor == 'shape_size':
        return f'shape {row["minL_cells"]:g}–{row["maxL_cells"]:g} cells'
    column = FACTOR_AXIS[factor][0]
    return f'{factor}={row[column]:.3g}'


# ======== MAIN ========

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=config.OUTPUT_DIR, help='output directory of stage 1')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    tables, figures = root / 'tables', root / 'figures' / 'analysis'
    tables.mkdir(parents=True, exist_ok=True)

    raw, configs, diagnostics = load(root)
    w = wide(raw)
    err = errors(w)
    err.to_csv(tables / 'errors.csv', index=False)
    identity = identity_check(err)
    identity.to_csv(tables / 'identity_check.csv', index=False)

    summ = summary(err)
    summ.to_csv(tables / 'summary.csv', index=False)
    tests(err).to_csv(tables / 'tests.csv', index=False)
    diffs, gvg = grid_vs_grid(w)
    gvg.to_csv(tables / 'grid_vs_grid.csv', index=False)

    footprint_effect(w).to_csv(tables / 'vector_footprint_effect.csv', index=False)
    pland_drift(diagnostics).to_csv(tables / 'pland_drift.csv', index=False)
    np_check, np_exceptions = point_adjacency_check(diagnostics)
    np_check.to_csv(tables / 'np_point_adj_check.csv', index=False)
    np_exceptions.to_csv(tables / 'np_point_adj_exceptions.csv', index=False)
    uniform_ties(diagnostics, configs).to_csv(tables / 'uniform_ties.csv', index=False)
    rankings(summ, configs).to_csv(tables / 'rankings.csv', index=False)

    n_sweeps = error_vs_factor_figures(summ, configs, figures / 'error_vs_factor')
    win_rate_figures(summ, figures / 'win_rates')
    grid_vs_grid_figures(diffs, configs, figures / 'grid_vs_grid')

    print(f'{raw["config_id"].nunique()} configurations, {len(raw)} rows; tables in {tables}, {n_sweeps} factor sweeps plotted to {figures}')
    print('PD/AREA_MN/NP identity check:\n' + identity.to_string(index=False))
    print('point_adj check:\n' + np_check.to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())

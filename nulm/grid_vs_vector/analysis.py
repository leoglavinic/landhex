"""
Stage 3 of the grid vs. vector experiment (brief §12), from the stage 1 results only; pandas and scipy.stats, serial. Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.analysis [--root output/grid_vs_vector]

What it computes:

- Signed error of each grid against the truth clipped to its footprint, per replicate: the log ratio ln(grid / truth) for NP, PD, AREA_MN, ED, SHAPE_MN_CIRC and ENN_MN, the difference grid − truth for SHDI and PAFRAC. Grids: sq4, sq8 and hex; for SHDI and ED, where rook and queen adjacency agree, sq and hex.
- For the grid-only metrics PLADJ and SHAPE_MN_LAT, which have no vector counterpart, the paired differences of the values hex − sq4, hex − sq8 and sq4 − sq8.
- For both, per (grid or comparison, configuration, metric): n, mean, SD, median, quartiles and IQR, and box plots.
- For neutral configurations, paired two-sided Wilcoxon signed-rank tests per (configuration, metric): on |error| for hex against sq4 and hex against sq8 (hex against sq for SHDI and ED), and on the values for the grid-only comparisons. Benjamini–Hochberg over all tests together. The effect size is the share of replicates in which the first grid wins (has the smaller |error|, or for the grid-only metrics the higher value), ties counting half.
- Per metric and comparison, the number of configurations in which each side is significantly ahead.
- Internal diagnostics (tables/diagnostics/), not meant for reporting.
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

LOG_RATIO_METRICS = ('NP', 'PD', 'AREA_MN', 'ED', 'SHAPE_MN_CIRC', 'ENN_MN')  # positive, ratio-scale: proportional error
DIFFERENCE_METRICS = ('SHDI', 'PAFRAC')  # SHDI may be 0 and is already logarithmic; PAFRAC is a dimension between 1 and 2
TRUTH_METRICS = tuple(m for m in config.METRICS if m not in config.GRID_ONLY_METRICS)
GRID_ONLY_PAIRS = (('hex', 'sq4'), ('hex', 'sq8'), ('sq4', 'sq8'))
COMPARISON_COLOURS = {'hex-sq4': PARADIGM_COLOURS['sq4'], 'hex-sq8': PARADIGM_COLOURS['sq8'], 'sq4-sq8': '#7b7b7b'}
ALPHA = 0.05
# |error| differences up to this size count as ties in the tests. PD and AREA_MN divide or multiply NP by the landscape area, which hexlm takes
# from the nominal IGEO7 cell area on the authalic sphere and vectlm from the planar EPSG:3301 polygons; this shifts every hex log ratio by a
# constant ~2.8e-5 (squares ~8e-7). Where two grids count the patches equally well, that offset alone would decide the comparison against hex.
# 1e-4 lies above the offset and below any genuine one-patch difference, ln(1 + 1/NP), for NP up to 10,000 patches.
TIE_TOLERANCE = {'PD': 1e-4, 'AREA_MN': 1e-4}
KEY = ['config_id', 'family', 'generator', 'replicate', 'metric']


# ======== LOADING ========

def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The raw rows, the configurations and the diagnostics of a stage 1 output directory."""
    shards = sorted((root / 'results' / 'raw').glob('*.csv'))
    raw = pd.concat([pd.read_csv(s, dtype={'config_id': str}) for s in shards if s.stat().st_size > 1], ignore_index=True)
    configs = pd.read_csv(root / 'results' / 'configs.csv', dtype={'config_id': str})
    diagnostics = pd.read_csv(root / 'results' / 'diagnostics.csv', dtype={'config_id': str})
    return raw, configs, diagnostics


def wide(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (config, replicate, metric) that occurs in raw, one column per paradigm."""
    return raw.set_index(KEY + ['paradigm'])['value'].unstack('paradigm').reset_index()


def grids_compared(metric: str) -> list[str]:
    """The grids whose errors against the truth are reported for a metric."""
    return ['sq', 'hex'] if metric in config.ADJACENCY_FREE_METRICS else ['sq4', 'sq8', 'hex']


def accuracy_pairs(metric: str) -> list[tuple[str, str]]:
    """The (a, b) pairs whose |errors| are tested for a metric: hex against each square grid."""
    return [('hex', 'sq')] if metric in config.ADJACENCY_FREE_METRICS else [('hex', 'sq4'), ('hex', 'sq8')]


def config_labels(configs: pd.DataFrame) -> pd.DataFrame:
    """Per configuration, the factor it varies ('baseline' for the baseline) and a short label of its level."""
    rows = []
    for _, row in configs.iterrows():
        factors = row['factors'].split(';')
        factor = 'baseline' if 'baseline' in factors else factors[0]
        rows.append({'config_id': row['config_id'], 'varied_factor': factor, 'label': _label(row, factor)})
    return pd.DataFrame(rows)


def _level(row: pd.Series, factor: str) -> float:
    """The level of factor in a configs.csv row, as a number to sort by."""
    if factor == 'shape_size':
        return float(row['maxL_cells'])
    return float(row[factor])


def _label(row: pd.Series, factor: str) -> str:
    if factor == 'baseline':
        return 'baseline'
    if factor == 'shape_size':
        return f'shape {row["minL_cells"]:g}–{row["maxL_cells"]:g}'
    if factor == 'minority_share':
        return f'minority {row["minority_share"]:g}'
    return f'{factor}={_level(row, factor):g}'


def ordered(members: pd.DataFrame, family: str) -> pd.DataFrame:
    """The configurations of one generator in plotting order: the baseline, then each factor's sweep by level, in the design's factor order."""
    factors = list(config.DESIGN[family]['factors'])

    def key(row):
        fs = row['factors'].split(';')
        if 'baseline' in fs:
            return (-1, 0.0)
        return (factors.index(fs[0]), _level(row, fs[0]))
    return members.assign(_key=[key(r) for _, r in members.iterrows()]).sort_values('_key').drop(columns='_key')


# ======== ERRORS AND DIFFERENCES ========

def errors(w: pd.DataFrame) -> pd.DataFrame:
    """Signed error of each grid against its truth per replicate: log ratio or difference (see the module docstring), NaN where undefined."""
    parts = []
    for metric in TRUTH_METRICS:
        sub = w[w['metric'] == metric]
        for paradigm in grids_compared(metric):
            truth = config.TRUTH_OF[paradigm]
            grid_value, truth_value = sub[paradigm].to_numpy(float), sub[truth].to_numpy(float)
            if metric in LOG_RATIO_METRICS:
                with np.errstate(invalid='ignore'):
                    defined = (grid_value > 0) & (truth_value > 0)
                error = np.full(len(sub), np.nan)
                error[defined] = np.log(grid_value[defined] / truth_value[defined])
                measure = 'log_ratio'
            else:
                error, measure = grid_value - truth_value, 'difference'
            frame = sub[KEY].copy()
            frame['paradigm'], frame['truth'], frame['measure'] = paradigm, truth, measure
            frame['grid_value'], frame['truth_value'], frame['error'] = grid_value, truth_value, error
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def grid_differences(w: pd.DataFrame) -> pd.DataFrame:
    """Paired differences of the grid-only metrics' values per replicate: hex − sq4, hex − sq8, sq4 − sq8."""
    parts = []
    for metric in config.GRID_ONLY_METRICS:
        sub = w[w['metric'] == metric]
        for a, b in GRID_ONLY_PAIRS:
            frame = sub[KEY].copy()
            frame['comparison'], frame['a'], frame['b'] = f'{a}-{b}', a, b
            frame['value_a'], frame['value_b'] = sub[a].to_numpy(float), sub[b].to_numpy(float)
            frame['difference'] = frame['value_a'] - frame['value_b']
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def describe(frame: pd.DataFrame, by: list[str], column: str) -> pd.DataFrame:
    """Per group: replicates, n (defined values), mean, SD, median, quartiles and IQR of column."""
    rows = []
    for key, sub in frame.groupby(by, sort=False):
        x = sub[column].dropna()
        q25, q75 = (float(x.quantile(0.25)), float(x.quantile(0.75))) if len(x) else (np.nan, np.nan)
        rows.append({**dict(zip(by, key)), 'replicates': len(sub), 'n': len(x),
                     'mean': float(x.mean()) if len(x) else np.nan, 'sd': float(x.std()) if len(x) > 1 else np.nan,
                     'median': float(x.median()) if len(x) else np.nan, 'q25': q25, 'q75': q75, 'iqr': q75 - q25})
    return pd.DataFrame(rows)


# ======== TESTS ========

def paired_test(a: np.ndarray, b: np.ndarray, a_wins_when_smaller: bool, tie_tol: float = 0.0) -> dict:
    """Paired two-sided Wilcoxon signed-rank test of a against b on the pairs where both are defined, differences of at most tie_tol in size set to zero and zero differences dropped (scipy's default); the share of pairs a wins, ties counting half; the median of a − b."""
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    d[np.abs(d) <= tie_tol] = 0.0
    n_pairs, n_nonzero = len(d), int(np.count_nonzero(d))
    statistic = p = np.nan
    if n_nonzero > 0:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = stats.wilcoxon(d)
        statistic, p = float(result.statistic), float(result.pvalue)
    wins = (d < 0) if a_wins_when_smaller else (d > 0)
    share = float((wins.sum() + 0.5 * (d == 0).sum()) / n_pairs) if n_pairs else np.nan
    return {'n_pairs': n_pairs, 'n_nonzero': n_nonzero, 'statistic': statistic, 'p': p, 'share_a_wins': share,
            'median_a_minus_b': float(np.median(d)) if n_pairs else np.nan}


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg adjusted p-values over the non-NaN entries; NaN stays NaN."""
    p = np.asarray(p, float)
    adjusted = np.full_like(p, np.nan)
    valid = ~np.isnan(p)
    if valid.any():
        adjusted[valid] = stats.false_discovery_control(p[valid], method='bh')
    return adjusted


def tests(err: pd.DataFrame, diffs: pd.DataFrame) -> pd.DataFrame:
    """The paired Wilcoxon tests of the neutral configurations (see the module docstring), with BH-adjusted p-values over all of them, significance at ALPHA and the side a significant result favours."""
    rows = []
    neutral = err[err['family'] == 'neutral']
    table = neutral.set_index(['config_id', 'generator', 'metric', 'replicate', 'paradigm'])['error'].unstack('paradigm').abs()
    for (cid, generator, metric), sub in table.groupby(level=['config_id', 'generator', 'metric']):
        measure = '|log ratio|' if metric in LOG_RATIO_METRICS else '|difference|'
        for a, b in accuracy_pairs(metric):
            rows.append({'config_id': cid, 'generator': generator, 'metric': metric, 'kind': 'accuracy', 'tested': measure, 'comparison': f'{a}-{b}', 'a': a, 'b': b,
                         **paired_test(sub[a].to_numpy(float), sub[b].to_numpy(float), a_wins_when_smaller=True, tie_tol=TIE_TOLERANCE.get(metric, 0.0))})
    for (cid, generator, metric, comparison), sub in diffs[diffs['family'] == 'neutral'].groupby(['config_id', 'generator', 'metric', 'comparison'], sort=False):
        a, b = comparison.split('-')
        rows.append({'config_id': cid, 'generator': generator, 'metric': metric, 'kind': 'grid_only', 'tested': 'value', 'comparison': comparison, 'a': a, 'b': b,
                     **paired_test(sub['value_a'].to_numpy(float), sub['value_b'].to_numpy(float), a_wins_when_smaller=False)})
    t = pd.DataFrame(rows)
    t['p_bh'] = benjamini_hochberg(t['p'].to_numpy())
    t['significant'] = t['p_bh'] < ALPHA
    t['favours'] = np.select([t['significant'] & (t['share_a_wins'] > 0.5), t['significant'] & (t['share_a_wins'] < 0.5), t['significant']],
                             [t['a'], t['b'], 'unclear'], default='')
    return t


def test_counts(t: pd.DataFrame) -> pd.DataFrame:
    """Per metric and comparison, the number of neutral configurations in which a or b is significantly ahead, neither is, or no test was possible."""
    rows = []
    for (kind, metric, comparison), sub in t.groupby(['kind', 'metric', 'comparison'], sort=False):
        a, b = comparison.split('-')
        tested = sub['p'].notna()
        rows.append({'kind': kind, 'metric': metric, 'comparison': comparison, 'configurations': len(sub),
                     'favours_a': int((sub['favours'] == a).sum()), 'favours_b': int((sub['favours'] == b).sum()),
                     'not_significant': int((tested & ~sub['significant']).sum()), 'unclear': int((sub['favours'] == 'unclear').sum()),
                     'not_testable': int((~tested).sum()), 'median_share_a_wins': float(sub['share_a_wins'].median())})
    order = {m: i for i, m in enumerate(config.METRICS)}
    return pd.DataFrame(rows).sort_values(['kind', 'metric', 'comparison'], key=lambda s: s.map(order) if s.name == 'metric' else s).reset_index(drop=True)


# ======== DIAGNOSTICS (internal) ========

def identity_check(err: pd.DataFrame) -> pd.DataFrame:
    """Numerical check of the expected redundancy: with no background, PD × AREA_MN = 100 for every landscape, so the log-ratio error of AREA_MN is minus that of PD, and the PD error minus the NP error is the log of the truth-to-grid area ratio, the same in every replicate of a configuration."""
    key = ['config_id', 'replicate', 'paradigm']
    sub = err[err['metric'].isin(['NP', 'PD', 'AREA_MN'])]
    lr = sub.pivot_table(index=key, columns='metric', values='error').reset_index()
    values = sub[sub['metric'].isin(['PD', 'AREA_MN'])].pivot_table(index=key, columns='metric', values=['grid_value', 'truth_value']).reset_index()
    rows = []
    for paradigm, part in lr.groupby('paradigm'):
        area_offset = (part['PD'] - part['NP']).groupby(part['config_id']).agg(lambda s: s.max() - s.min())
        vals = values[values['paradigm'] == paradigm]
        rows.append({
            'paradigm': paradigm,
            'max_abs(lr_PD + lr_AREA_MN)': float((part['PD'] + part['AREA_MN']).abs().max()),
            'max_range_within_config(lr_PD - lr_NP)': float(area_offset.max()),
            'max_abs(grid PD*AREA_MN - 100)': float((vals[('grid_value', 'PD')] * vals[('grid_value', 'AREA_MN')] - 100).abs().max()),
            'max_abs(truth PD*AREA_MN - 100)': float((vals[('truth_value', 'PD')] * vals[('truth_value', 'AREA_MN')] - 100).abs().max()),
        })
    return pd.DataFrame(rows)


def footprint_effect(w: pd.DataFrame) -> pd.DataFrame:
    """vector_sq against vector_hex per metric: how much the (now nearly identical) footprints alone change the truth."""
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


# ======== BOX PLOTS ========

def _axis_label(metric: str) -> str:
    if metric in config.GRID_ONLY_METRICS:
        return f'{metric}: difference of values'
    return f'{metric}: ln(grid / truth)' if metric in LOG_RATIO_METRICS else f'{metric}: grid − truth'


def boxplot_figures(err: pd.DataFrame, diffs: pd.DataFrame, configs: pd.DataFrame, out: Path) -> int:
    """One figure per (family, generator, metric): along x the generator's configurations, per configuration one box per grid (signed error) or per grid-only comparison (difference); single points for the deterministic uniform landscapes."""
    out.mkdir(parents=True, exist_ok=True)
    err_by = {key: sub for key, sub in err.groupby(['config_id', 'metric', 'paradigm'])}
    diff_by = {key: sub for key, sub in diffs.groupby(['config_id', 'metric', 'comparison'])}
    count = 0
    for (family, generator), members in configs.groupby(['family', 'generator']):
        members = ordered(members, family)
        ids = members['config_id'].tolist()
        labels = [_label(row, 'baseline' if 'baseline' in row['factors'].split(';') else row['factors'].split(';')[0]) for _, row in members.iterrows()]
        for metric in config.METRICS:
            if metric in config.GRID_ONLY_METRICS:
                groups = [(c, COMPARISON_COLOURS[c], c, diff_by, 'difference') for c in COMPARISON_COLOURS]
            else:
                groups = [(p, PARADIGM_COLOURS[p], PARADIGM_LABELS[p], err_by, 'error') for p in grids_compared(metric)]
            width = 0.8 / len(groups)
            fig, ax = plt.subplots(figsize=(max(8.0, 0.32 * len(ids) * len(groups) + 3), 5.0))
            for j, (name, colour, legend, source, column) in enumerate(groups):
                for i, cid in enumerate(ids):
                    sub = source.get((cid, metric, name))
                    values = sub[column].dropna().to_numpy() if sub is not None else np.empty(0)
                    if len(values) == 0:
                        continue
                    x = i + (j - (len(groups) - 1) / 2) * width
                    if family == 'neutral':
                        box = ax.boxplot(values, positions=[x], widths=width * 0.85, patch_artist=True, flierprops={'markersize': 2.5, 'markeredgecolor': colour},
                                         medianprops={'color': 'black', 'linewidth': 1.2})
                        for patch in box['boxes']:
                            patch.set(facecolor=colour, alpha=0.55, edgecolor=colour)
                    else:
                        ax.scatter([x], values, s=36, color=colour, edgecolor='white', linewidth=0.6, zorder=3)
            ax.axhline(0, color='#444444', linewidth=0.8)
            ax.set_xticks(range(len(ids)), labels, rotation=45, ha='right', fontsize=8)
            ax.set_xlim(-0.6, len(ids) - 0.4)
            ax.set_ylabel(_axis_label(metric), fontsize=9)
            ax.tick_params(axis='y', labelsize=8)
            ax.grid(axis='y', color='#ececec', linewidth=0.6)
            ax.set_axisbelow(True)
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colour, alpha=0.7, label=legend) for _, colour, legend, _, _ in groups], loc='upper right', ncol=len(groups), frameon=False, fontsize=8)
            what = 'replicates per configuration' if family == 'neutral' else 'one deterministic run per configuration'
            ax.set_title(f'{family} · {generator} · {metric} ({what})', fontsize=10)
            fig.tight_layout()
            fig.savefig(out / f'{family}_{generator}_{metric}.png', dpi=100)
            plt.close(fig)
            count += 1
    return count


# ======== MAIN ========

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=config.OUTPUT_DIR, help='output directory of stage 1')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    tables, figures = root / 'tables', root / 'figures' / 'analysis'
    (tables / 'diagnostics').mkdir(parents=True, exist_ok=True)

    raw, configs, diagnostics = load(root)
    labels = config_labels(configs)
    w = wide(raw)
    err = errors(w)
    diffs = grid_differences(w)
    err.to_csv(tables / 'errors.csv', index=False)
    diffs.to_csv(tables / 'grid_differences.csv', index=False)

    describe(err, ['config_id', 'family', 'generator', 'metric', 'paradigm', 'measure'], 'error').merge(labels, on='config_id').to_csv(tables / 'error_summary.csv', index=False)
    describe(diffs, ['config_id', 'family', 'generator', 'metric', 'comparison'], 'difference').merge(labels, on='config_id').to_csv(tables / 'grid_difference_summary.csv', index=False)
    t = tests(err, diffs).merge(labels, on='config_id')
    t.to_csv(tables / 'tests.csv', index=False)
    counts = test_counts(t)
    counts.to_csv(tables / 'test_counts.csv', index=False)

    identity = identity_check(err)
    identity.to_csv(tables / 'diagnostics' / 'identity_check.csv', index=False)
    footprint_effect(w).to_csv(tables / 'diagnostics' / 'vector_footprint_effect.csv', index=False)
    pland_drift(diagnostics).to_csv(tables / 'diagnostics' / 'pland_drift.csv', index=False)
    np_check, np_exceptions = point_adjacency_check(diagnostics)
    np_check.to_csv(tables / 'diagnostics' / 'np_point_adj_check.csv', index=False)
    np_exceptions.to_csv(tables / 'diagnostics' / 'np_point_adj_exceptions.csv', index=False)
    uniform_ties(diagnostics, configs).to_csv(tables / 'diagnostics' / 'uniform_ties.csv', index=False)

    n_figures = boxplot_figures(err, diffs, configs, figures / 'boxplots')

    print(f'{raw["config_id"].nunique()} configurations, {len(raw)} rows; {len(t)} tests ({int(t["significant"].sum())} significant after BH at {ALPHA}); '
          f'tables in {tables}, {n_figures} box-plot figures in {figures / "boxplots"}')
    print('Configurations per metric and comparison (accuracy: favours = smaller |error|; grid_only: favours = higher value):\n' + counts.to_string(index=False))
    print('PD/AREA_MN/NP identity check:\n' + identity.to_string(index=False))
    print('point_adj check:\n' + np_check.to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())

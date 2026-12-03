"""
Analysis of the real Estonian landscapes (see real.py): the statistics of the neutral experiment's analysis (analysis.py), with the 35 landscapes in place of the replicates of a configuration. Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.real_analysis [--root output/grid_vs_vector/real]

1. Errors per landscape (tables/errors.csv): the signed error of each grid against the truth clipped to its footprint, the log ratio ln(grid / truth) for NP, PD, AREA_MN, ED, SHAPE_MN_CIRC and ENN_MN and the difference grid − truth for SHDI and PAFRAC; for the grid-only metrics PLADJ and SHAPE_MN_LAT, the differences of the values hex − sq4, hex − sq8 and sq4 − sq8 (tables/grid_differences.csv).
2. Descriptive statistics over the landscapes per (grid, metric) and per (comparison, grid-only metric): n, mean, SD, median, quartiles and IQR (tables/error_summary.csv, tables/grid_difference_summary.csv), with box plots (figures/boxplots.png).
3. Tests: per metric, a paired two-sided Wilcoxon signed-rank test across the landscapes, each landscape one pair: on |error|, hex against sq4 and against sq8 (against sq for SHDI and ED); on the values for the grid-only metrics, hex against sq4, hex against sq8 and sq4 against sq8. Benjamini–Hochberg over all of these tests; the effect size is the share of landscapes in which the first grid wins (the smaller |error|, or the higher value), ties counting half (tables/tests.csv).
4. Summary per metric and comparison: in how many landscapes each grid wins, the effect size, the median paired difference and the test result (tables/summary.csv).

The landscapes are neighbouring tiles of one country, so they are not independent samples: neighbours share land cover types and patterns. The tests treat them as independent pairs, which makes their p-values somewhat optimistic; the counts of landscapes won are the more robust result.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from grid_vs_vector import analysis, config  # noqa: E402
from grid_vs_vector.plots import PARADIGM_COLOURS, PARADIGM_LABELS  # noqa: E402
from grid_vs_vector.real import REAL_DIR  # noqa: E402


def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The raw rows and the diagnostics of all landscapes run."""
    raw = pd.concat([pd.read_csv(p, dtype={'config_id': str}) for p in sorted((root / 'results' / 'raw').glob('tile_*.csv'))], ignore_index=True)
    diag_files = sorted((root / 'results' / 'diagnostics').glob('tile_*.csv'))
    diagnostics = pd.concat([pd.read_csv(p, dtype={'config_id': str}) for p in diag_files], ignore_index=True) if diag_files else pd.DataFrame()
    return raw, diagnostics


def tests(err: pd.DataFrame, diffs: pd.DataFrame) -> pd.DataFrame:
    """The paired Wilcoxon tests across the landscapes (see the module docstring), with the number of landscapes each side wins, BH-adjusted p-values over all tests and the side a significant result favours."""
    rows = []
    table = err.set_index(['config_id', 'metric', 'paradigm'])['error'].unstack('paradigm').abs()
    for metric in analysis.TRUTH_METRICS:
        sub = table.xs(metric, level='metric')
        measure = '|log ratio|' if metric in analysis.LOG_RATIO_METRICS else '|difference|'
        tol = analysis.TIE_TOLERANCE.get(metric, 0.0)
        for a, b in analysis.accuracy_pairs(metric):
            rows.append({'metric': metric, 'kind': 'accuracy', 'tested': measure, 'comparison': f'{a}-{b}', 'a': a, 'b': b,
                         **_counts(sub[a].to_numpy(float), sub[b].to_numpy(float), a_wins_when_smaller=True, tie_tol=tol),
                         **analysis.paired_test(sub[a].to_numpy(float), sub[b].to_numpy(float), a_wins_when_smaller=True, tie_tol=tol)})
    for (metric, comparison), sub in diffs.groupby(['metric', 'comparison'], sort=False):
        a, b = comparison.split('-')
        rows.append({'metric': metric, 'kind': 'grid_only', 'tested': 'value', 'comparison': comparison, 'a': a, 'b': b,
                     **_counts(sub['value_a'].to_numpy(float), sub['value_b'].to_numpy(float), a_wins_when_smaller=False),
                     **analysis.paired_test(sub['value_a'].to_numpy(float), sub['value_b'].to_numpy(float), a_wins_when_smaller=False)})
    t = pd.DataFrame(rows)
    t['p_bh'] = analysis.benjamini_hochberg(t['p'].to_numpy())
    t['significant'] = t['p_bh'] < analysis.ALPHA
    t['favours'] = np.select([t['significant'] & (t['share_a_wins'] > 0.5), t['significant'] & (t['share_a_wins'] < 0.5), t['significant']],
                             [t['a'], t['b'], 'unclear'], default='')
    return t


def _counts(a: np.ndarray, b: np.ndarray, a_wins_when_smaller: bool, tie_tol: float = 0.0) -> dict:
    """Number of landscapes (with both values defined) in which a wins, b wins, or they are equal (differing by at most tie_tol, as in analysis.paired_test)."""
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    d[np.abs(d) <= tie_tol] = 0.0
    a_wins = (d < 0) if a_wins_when_smaller else (d > 0)
    b_wins = (d > 0) if a_wins_when_smaller else (d < 0)
    return {'landscapes_a_wins': int(a_wins.sum()), 'landscapes_b_wins': int(b_wins.sum()), 'landscapes_equal': int((d == 0).sum())}


def summary(t: pd.DataFrame) -> pd.DataFrame:
    """One readable row per metric and comparison: landscapes won by each side, effect size, median difference and the test result."""
    def result(row):
        if np.isnan(row['p']):
            return 'not testable'
        what = 'more accurate' if row['kind'] == 'accuracy' else 'higher'
        if row['favours'] in (row['a'], row['b']):
            return f'{row["favours"]} significantly {what} (p_BH = {row["p_bh"]:.2g})'
        return f'no significant difference (p_BH = {row["p_bh"]:.2g})'
    out = t[['kind', 'metric', 'comparison', 'n_pairs', 'landscapes_a_wins', 'landscapes_b_wins', 'landscapes_equal', 'share_a_wins', 'median_a_minus_b', 'p', 'p_bh']].copy()
    out['result'] = t.apply(result, axis=1)
    return out.rename(columns={'n_pairs': 'landscapes'})


def boxplot_figure(err: pd.DataFrame, diffs: pd.DataFrame, path: Path) -> None:
    """Box plots over the landscapes: per metric, the signed error of each grid, or for the grid-only metrics the paired differences; every landscape drawn as a point."""
    metrics_shown = list(analysis.TRUTH_METRICS) + list(config.GRID_ONLY_METRICS)
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    rng = np.random.default_rng(0)
    for ax, metric in zip(axes.flat, metrics_shown):
        if metric in config.GRID_ONLY_METRICS:
            groups = [(c, analysis.COMPARISON_COLOURS[c], c, diffs[(diffs['metric'] == metric) & (diffs['comparison'] == c)]['difference']) for c in analysis.COMPARISON_COLOURS]
        else:
            groups = [(p, PARADIGM_COLOURS[p], PARADIGM_LABELS[p], err[(err['metric'] == metric) & (err['paradigm'] == p)]['error']) for p in analysis.grids_compared(metric)]
        for i, (_, colour, _, values) in enumerate(groups):
            values = values.dropna().to_numpy()
            if len(values) == 0:
                continue
            box = ax.boxplot(values, positions=[i], widths=0.6, patch_artist=True, showfliers=False, medianprops={'color': 'black', 'linewidth': 1.4})
            for patch in box['boxes']:
                patch.set(facecolor=colour, alpha=0.45, edgecolor=colour)
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(values)), values, s=12, color=colour, edgecolor='white', linewidth=0.4, zorder=3)
        ax.axhline(0, color='#444444', linewidth=0.8)
        ax.set_xticks(range(len(groups)), [label for _, _, label, _ in groups], fontsize=9)
        ax.set_title(metric, fontsize=11)
        ax.set_ylabel(analysis._axis_label(metric), fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='y', color='#ececec', linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f'Real Estonian landscapes ({err["config_id"].nunique()} tiles of 25 × 25 km, IGEO7 res. 14): error against the vector truth, and grid against grid', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=REAL_DIR, help='output directory of real.py')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    tables, figures = root / 'tables', root / 'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    raw, diagnostics = load(root)
    w = analysis.wide(raw)
    err = analysis.errors(w)
    diffs = analysis.grid_differences(w)
    err.to_csv(tables / 'errors.csv', index=False)
    diffs.to_csv(tables / 'grid_differences.csv', index=False)
    analysis.describe(err, ['metric', 'paradigm', 'measure'], 'error').to_csv(tables / 'error_summary.csv', index=False)
    analysis.describe(diffs, ['metric', 'comparison'], 'difference').to_csv(tables / 'grid_difference_summary.csv', index=False)
    t = tests(err, diffs)
    t.to_csv(tables / 'tests.csv', index=False)
    s = summary(t)
    s.to_csv(tables / 'summary.csv', index=False)
    boxplot_figure(err, diffs, figures / 'boxplots.png')

    print(f'{raw["config_id"].nunique()} landscapes; tables in {tables}, box plots in {figures / "boxplots.png"}')
    if not diagnostics.empty:
        print(f'unclassified cells: sq {int(diagnostics["n_unclassified_cells_sq"].sum())}, hex {int(diagnostics["n_unclassified_cells_hex"].sum())}; '
              f'overlapping pairs resolved {int(diagnostics["n_overlapping_pairs"].sum())}; gaps {diagnostics["gap_m2"].sum():.0f} m2')
    with pd.option_context('display.width', 220, 'display.max_colwidth', 60):
        print(s.drop(columns=['p']).round(3).to_string(index=False))
    if err['config_id'].nunique() < 6:
        print('With fewer than 6 landscapes the Wilcoxon test cannot reach p < 0.05; run all tiles for the tests.')
    return 0


if __name__ == '__main__':
    sys.exit(main())

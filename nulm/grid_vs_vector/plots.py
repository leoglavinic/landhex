"""
Stage 2 of the grid vs. vector experiment: per-configuration figures and index.md (brief §11), from the CSV shards and sample GeoPackages of stage 1 only. Parallel over configurations. Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.plots [--root output/grid_vs_vector]
"""

import argparse
import os
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar  # noqa: E402

from grid_vs_vector import config  # noqa: E402

# Okabe-Ito, class 0 -> 7 in every figure
CLASS_COLOURS = ('#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#000000')
PARADIGM_COLOURS = {'vector_sq': '#5f5f5f', 'vector_hex': '#a8a8a8', 'sq4': '#08519c', 'sq8': '#6baed6', 'sq': '#2b7bba', 'hex': '#e8710a'}
PARADIGM_LABELS = {'vector_sq': 'vector □', 'vector_hex': 'vector ⬡', 'sq4': 'sq4', 'sq8': 'sq8', 'sq': 'sq (4 = 8)', 'hex': 'hex'}


def paradigms_for(metric: str) -> list[str]:
    """The paradigms shown for a metric, in plotting order (brief §11.2)."""
    if metric in config.GRID_ONLY_METRICS:
        return ['sq4', 'sq8', 'hex']
    if metric in config.ADJACENCY_FREE_METRICS:
        return ['vector_sq', 'vector_hex', 'sq', 'hex']
    return ['vector_sq', 'vector_hex', 'sq4', 'sq8', 'hex']


def axis_label(metric: str) -> str:
    """y-axis label of a metric with its unit."""
    unit = config.METRIC_UNITS[metric]
    return metric if unit == '–' else f'{metric} ({unit})'


def configs_by_id() -> dict[str, dict[str, Any]]:
    """Every configuration of the design, keyed by config_id."""
    return {c['config_id']: c for c in config.build_configs()}


def _nice_length(span: float) -> float:
    """A round scale-bar length of about a fifth of span."""
    target = span / 5
    magnitude = 10 ** np.floor(np.log10(target))
    return float(min((m * magnitude for m in (1, 2, 5, 10)), key=lambda x: abs(x - target)))


def sample_figure(cfg: dict[str, Any], gpkg: Path, placement: dict[str, float], out: Path) -> None:
    """{config_id}_sample.png: the two clipped truths and the two classified grids of replicate 0 (brief §11.1)."""
    layers = {name: gpd.read_file(gpkg, layer=name) for name in ('vector_sq', 'vector_hex', 'square_grid', 'hex_grid')}
    N = cfg['params']['N']
    square = layers['square_grid']
    centre = square[(square['row'] == N // 2) & (square['col'] == N // 2)].geometry.iloc[0].centroid
    layers = {name: gdf.set_geometry(gdf.translate(-centre.x, -centre.y)) for name, gdf in layers.items()}

    fig, axes = plt.subplots(2, 2, figsize=(10, 10.8), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], 'vector_sq', None, 'vector □ (truth clipped to the square footprint)'),
        (axes[0, 1], 'square_grid', 'vector_sq', 'square grid, majority class'),
        (axes[1, 0], 'vector_hex', None, 'vector ⬡ (truth clipped to the hex footprint)'),
        (axes[1, 1], 'hex_grid', 'vector_hex', 'hex grid (IGEO7 res 14), majority class'),
    ]
    for ax, name, truth_name, title in panels:
        gdf = layers[name]
        colours = [CLASS_COLOURS[c] for c in gdf['class'].astype(int)]
        if truth_name is None:
            gdf.plot(ax=ax, color=colours, edgecolor='white', linewidth=0.3)
        else:
            gdf.plot(ax=ax, color=colours, edgecolor='#9a9a9a', linewidth=0.15)
            layers[truth_name].boundary.plot(ax=ax, color='black', linewidth=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_aspect('equal')

    bounds = np.array([gdf.total_bounds for gdf in layers.values()])
    lo, hi = bounds[:, :2].min(), bounds[:, 2:].max()
    pad = 0.03 * (hi - lo)
    for ax in axes.flat:
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.tick_params(labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel('x − Cx (m)')
    for ax in axes[:, 0]:
        ax.set_ylabel('y − Cy (m)')
    length = _nice_length(hi - lo)
    axes[1, 1].add_artist(AnchoredSizeBar(axes[1, 1].transData, length, f'{length:g} m', 'lower right', pad=0.4, frameon=True, size_vertical=(hi - lo) / 200))

    k = cfg['params']['k']
    fig.legend(handles=[Patch(facecolor=CLASS_COLOURS[j], edgecolor='none', label=f'class {j}') for j in range(k)], loc='lower center', ncol=min(k, 8), frameon=False, fontsize=9)
    title = config.describe(cfg['params'], placement if cfg['family'] == 'neutral' else None)
    fig.suptitle('\n'.join(textwrap.wrap(f'{cfg["config_id"]}: {title} — replicate 0', 110)), fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), h_pad=2.5)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def metrics_figure(cfg: dict[str, Any], raw: pd.DataFrame, out: Path) -> None:
    """{config_id}_metrics.png: one panel per metric, box plots across replicates (neutral) or one value per paradigm (uniform) (brief §11.2)."""
    neutral = cfg['family'] == 'neutral'
    n_replicates = raw['replicate'].nunique()
    fig, axes = plt.subplots(2, 5, figsize=(22, 9.5))
    rng = np.random.default_rng(0)
    for ax, metric in zip(axes.flat, config.METRICS):
        paradigms = paradigms_for(metric)
        labels = []
        for i, paradigm in enumerate(paradigms):
            values = raw.loc[(raw['metric'] == metric) & (raw['paradigm'] == paradigm), 'value']
            finite = values.dropna().to_numpy()
            n_nan = int(values.isna().sum() + (n_replicates - len(values)))
            colour = PARADIGM_COLOURS[paradigm]
            if neutral and len(finite):
                box = ax.boxplot(finite, positions=[i], widths=0.6, patch_artist=True, showfliers=False, medianprops={'color': 'black', 'linewidth': 1.5})
                for patch in box['boxes']:
                    patch.set(facecolor=colour, alpha=0.45, edgecolor=colour)
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(finite)), finite, s=9, color=colour, edgecolor='white', linewidth=0.3, zorder=3)
            elif len(finite):
                ax.scatter(np.full(len(finite), i), finite, s=70, color=colour, edgecolor='white', linewidth=0.8, zorder=3)
            labels.append(f'{PARADIGM_LABELS[paradigm]}\nNaN: {n_nan}')
        ax.set_xticks(range(len(paradigms)), labels, fontsize=8)
        ax.set_xlim(-0.6, len(paradigms) - 0.4)
        ax.set_title(metric, fontsize=11)
        ax.set_ylabel(axis_label(metric), fontsize=9)
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='y', color='#e5e5e5', linewidth=0.6)
        ax.set_axisbelow(True)
        notes = []
        if metric in config.GRID_ONLY_METRICS:
            notes.append('grid vs grid only')
        if metric == 'PLADJ':
            notes.append('sq8 (queen) has no FRAGSTATS equivalent')
        if raw.loc[(raw['metric'] == metric) & raw['paradigm'].isin(paradigms), 'value'].notna().sum() == 0:
            notes.append('undefined in every replicate')
        if notes:
            ax.text(0.02, 0.98, '\n'.join(notes), transform=ax.transAxes, va='top', fontsize=8, color='#555555')
    kind = f'{n_replicates} replicates' if neutral else 'deterministic, one run'
    title = config.describe(cfg['params'])
    fig.suptitle('\n'.join(textwrap.wrap(f'{cfg["config_id"]}: {title} — {kind}', 150)), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=100)
    plt.close(fig)


def plot_config(cid: str, root: str) -> dict[str, Any]:
    """Draw both figures of one configuration; returns its replicate counts for index.md."""
    root = Path(root)
    cfg = configs_by_id()[cid]
    figures = root / 'figures' / 'configs'
    figures.mkdir(parents=True, exist_ok=True)
    shard = root / 'results' / 'raw' / f'{cid}.csv'
    diag_shard = root / 'results' / 'diagnostics' / f'{cid}.csv'
    diagnostics = pd.read_csv(diag_shard, dtype={'config_id': str}) if diag_shard.exists() and diag_shard.stat().st_size > 1 else pd.DataFrame(columns=['replicate', 'status'])
    status = {'config_id': cid, 'valid': int((diagnostics.get('status') == 'ok').sum()), 'failed': int((diagnostics.get('status') == 'error').sum()), 'sample': False, 'metrics': False}

    gpkg = root / 'samples' / f'{cid}.gpkg'
    if gpkg.exists():
        first = diagnostics[diagnostics['replicate'] == 0]
        placement = first.iloc[0].to_dict() if len(first) else {}
        placement = {k: placement[k] for k in ('theta_deg', 'beta_deg') if k in placement and pd.notna(placement[k])}
        sample_figure(cfg, gpkg, placement, figures / f'{cid}_sample.png')
        status['sample'] = True
    if shard.exists() and shard.stat().st_size > 1:
        metrics_figure(cfg, pd.read_csv(shard, dtype={'config_id': str}), figures / f'{cid}_metrics.png')
        status['metrics'] = True
    return status


def _factor_of(cfg: dict[str, Any]) -> str:
    """The section a configuration is listed under in index.md: 'baseline', or the one factor it varies."""
    return 'baseline' if 'baseline' in cfg['factors'] else cfg['factors'][0]


def _parameter_table(cfg: dict[str, Any]) -> str:
    """Markdown table of a configuration's parameters, in metres and cells."""
    params = cfg['params']
    lines = ['| parameter | metres | cells / value |', '|---|---|---|']
    for key, value in params.items():
        if key in ('family', 'generator'):
            continue
        if key in config.SPATIAL_PARAMS:
            metric_name, power = config.SPATIAL_PARAMS[key]
            lines.append(f'| {metric_name} / {key} | {value * config.CELL_SIZE ** power:.4g} {"m²" if power == 2 else "m"} | {value:g} |')
        elif key == 'weights':
            lines.append(f'| weights | | {" / ".join(f"{w:.3g}" for w in value)} |')
        else:
            lines.append(f'| {key} | | {value:g} |')
    return '\n'.join(lines)


def write_index(root: Path, statuses: dict[str, dict[str, Any]]) -> None:
    """index.md: one section per configuration, grouped by family, generator and the factor varied (brief §11.3)."""
    by_id = configs_by_id()
    lines = ['# Grid vs. vector experiment: configurations', '', f'Cell size c = {config.CELL_SIZE:.4f} m (IGEO7 res {config.RESOLUTION} cell area {config.CELL_AREA_M2} m²); CRS {config.CRS}. Spatial parameters in metres, cells in brackets.', '']
    for family in ('neutral', 'uniform'):
        lines += [f'## {family}', '']
        generators = config.NEUTRAL_GENERATORS if family == 'neutral' else config.UNIFORM_GENERATORS
        for generator in generators:
            members = [by_id[cid] for cid in statuses if by_id[cid]['generator'] == generator and by_id[cid]['family'] == family]
            if not members:
                continue
            lines += [f'### {generator}', '']
            factors = ['baseline'] + [f for f in config.DESIGN[family]['factors'] if any(_factor_of(c) == f for c in members)]
            for factor in factors:
                group = sorted((c for c in members if _factor_of(c) == factor), key=lambda c: config.canonical_json(c['params']))
                if not group:
                    continue
                lines += [f'#### {generator}: {"baseline (the reference level of every factor)" if factor == "baseline" else "varying " + factor}', '']
                for cfg in group:
                    status = statuses[cfg['config_id']]
                    lines += [f'##### `{cfg["config_id"]}` {config.describe(cfg["params"])}', '', _parameter_table(cfg), '',
                              f'Replicates: {status["valid"]} valid, {status["failed"]} failed (of {cfg["replicates"]} designed).', '']
                    links = []
                    if status['sample']:
                        links.append(f'[sample](figures/configs/{cfg["config_id"]}_sample.png)')
                    if status['metrics']:
                        links.append(f'[metrics](figures/configs/{cfg["config_id"]}_metrics.png)')
                    lines += [' · '.join(links) if links else '_no figures_', '']
    (root / 'index.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=config.OUTPUT_DIR, help='output directory of stage 1')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)
    root = args.root.resolve()

    ids = sorted(p.stem for p in (root / 'results' / 'diagnostics').glob('*.csv'))
    print(f'{len(ids)} configurations to plot')
    from tqdm import tqdm
    statuses, failures = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(plot_config, cid, str(root)): cid for cid in ids}
        for future in tqdm(as_completed(futures), total=len(futures), unit='config'):
            try:
                statuses[futures[future]] = future.result()
            except Exception as error:  # noqa: BLE001
                failures.append((futures[future], repr(error)))
    write_index(root, statuses)
    print(f'figures in {root / "figures" / "configs"}, index at {root / "index.md"}')
    for cid, error in failures:
        print(f'FAILED {cid}: {error}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())

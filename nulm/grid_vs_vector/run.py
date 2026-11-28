"""
Stage 1 of the grid vs. vector experiment: the parallel simulation (brief §9.2).

One task per (configuration, replicate), largest extent first, run in a process pool whose workers load the grid cache once. Rows are buffered per configuration and written as results/raw/{config_id}.csv once all of its replicates are done; a failing task is reported, not fatal. Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.run --pilot      # baselines, 3 replicates, timing projection; writes to output/grid_vs_vector/pilot/
    python -m grid_vs_vector.run [--resume]   # the full design
"""

import argparse
import os
import sys
import time
import traceback
import warnings
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from grid_vs_vector import config, grids

_GRIDS: dict[int, grids.GridSet] = {}

# rough relative cost per replicate, from a pilot at N = 16; only used to order tasks of the same extent
_GENERATOR_COST = {'randomRectangularCluster': 4, 'randomHexCluster': 4, 'mpd': 2, 'random': 2, 'randomClusterNN': 1.5}
_PILOT_N = config.DESIGN['neutral']['baseline']['N']  # the extent the pilot runs at (the baselines'), which the projection scales from
_STAGES = ('t_generate', 't_clip', 't_classify', 't_diagnostics', 't_metrics_vector_sq', 't_metrics_vector_hex', 't_metrics_sq4', 't_metrics_sq8', 't_metrics_sq', 't_metrics_hex')


def init_worker() -> None:
    """Load the grid cache into this worker once, load the numba kernels of the compact grids (neighbour tables, patch labelling) by running them on the smallest extent, and silence the warnings known to be benign here."""
    global _GRIDS
    import hexlm
    import sqlm
    _GRIDS = grids.load_all()
    smallest = _GRIDS[min(_GRIDS)]
    codes, uniques = np.zeros(smallest.N ** 2, dtype=np.int32), pd.Index([0])
    hexlm.patches(grids.hex_compact(smallest, codes, uniques), 'class')
    sqlm.patches(grids.square_compact(smallest, codes, uniques), 'class')
    warnings.filterwarnings('ignore', category=DeprecationWarning, message='.*ndimage.measurements.*')  # nlmpy.randomClusterNN


def worker_task(cfg: dict[str, Any], replicate: int, samples_dir: str | None) -> dict[str, Any]:
    """Run one replicate in a worker and return plain data: its rows and diagnostics, or the error and its traceback."""
    from grid_vs_vector import metrics
    head = {'config_id': cfg['config_id'], 'family': cfg['family'], 'generator': cfg['generator'], 'replicate': replicate}
    t = time.perf_counter()
    try:
        rows, diag = metrics.run_replicate(cfg, replicate, _GRIDS[cfg['params']['N']], Path(samples_dir) if samples_dir else None)
        diag['t_total'] = time.perf_counter() - t
        return {'ok': True, **head, 'rows': rows, 'diag': diag}
    except Exception as error:  # noqa: BLE001 - any failure is reported with its traceback rather than killing the run
        return {'ok': False, **head, 'error': f'{type(error).__name__}: {error}', 'traceback': traceback.format_exc(), 't_total': time.perf_counter() - t}


def _paths(root: Path) -> dict[str, Path]:
    """Output paths under root (the experiment's output directory, or its pilot subdirectory)."""
    results = root / 'results'
    return {'root': root, 'results': results, 'raw': results / 'raw', 'diagnostics': results / 'diagnostics', 'samples': root / 'samples'}


def _shard_complete(paths: dict[str, Path], cfg: dict[str, Any]) -> bool:
    """Whether the configuration's shard exists and holds all of its replicates."""
    shard = paths['raw'] / f'{cfg["config_id"]}.csv'
    if not shard.exists():
        return False
    return pd.read_csv(shard, usecols=['replicate'])['replicate'].nunique() == cfg['replicates']


def _write_shard(paths: dict[str, Path], cid: str, rows: list[dict], diags: list[dict]) -> None:
    """Write a configuration's rows and diagnostics, sorted by replicate, atomically."""
    for directory, records, columns in ((paths['raw'], rows, ['replicate', 'paradigm', 'metric']), (paths['diagnostics'], diags, ['replicate'])):
        directory.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(records).sort_values(columns, kind='mergesort') if records else pd.DataFrame()
        tmp = directory / f'{cid}.csv.tmp'
        frame.to_csv(tmp, index=False)
        tmp.replace(directory / f'{cid}.csv')


def _task_cost(cfg: dict[str, Any]) -> tuple[float, float]:
    """Sort key of a task, largest first: extent N², then a rough generator cost."""
    return (cfg['params']['N'] ** 2, _GENERATOR_COST.get(cfg['generator'], 1))


def run(configs: list[dict[str, Any]], paths: dict[str, Path], resume: bool, workers: int) -> tuple[list[dict], float]:
    """Run every replicate of configs in a process pool.

    Args:
        configs (list[dict]): The configurations to run, each with its number of replicates.
        paths (dict): Output paths, from _paths.
        resume (bool): Whether to skip configurations whose shard already holds all their replicates.
        workers (int): Number of worker processes.

    Returns:
        tuple: The error records of failed tasks, and the wall time in seconds.
    """
    from tqdm import tqdm

    if resume:
        done = [c for c in configs if _shard_complete(paths, c)]
        configs = [c for c in configs if not _shard_complete(paths, c)]
        print(f'--resume: skipping {len(done)} complete configurations')
    tasks = sorted(((cfg, r) for cfg in configs for r in range(cfg['replicates'])), key=lambda task: _task_cost(task[0]), reverse=True)
    remaining = {cfg['config_id']: cfg['replicates'] for cfg in configs}
    rows, diags = defaultdict(list), defaultdict(list)
    errors = []

    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'  # inherited by the spawned workers
    paths['samples'].mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as executor, tqdm(total=len(tasks), unit='task', smoothing=0.05) as bar:
        pending, queue = set(), iter(tasks)
        while True:
            while len(pending) < 4 * workers:
                task = next(queue, None)
                if task is None:
                    break
                pending.add(executor.submit(worker_task, task[0], task[1], str(paths['samples'])))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                cid = result['config_id']
                if result['ok']:
                    rows[cid].extend(result['rows'])
                    diags[cid].append(result['diag'])
                else:
                    errors.append({key: result[key] for key in ('config_id', 'family', 'generator', 'replicate', 'error', 'traceback', 't_total')})
                    diags[cid].append({key: result[key] for key in ('config_id', 'family', 'generator', 'replicate', 'error', 't_total')} | {'status': 'error'})
                    tqdm.write(f'FAILED {cid} {result["generator"]} replicate {result["replicate"]}: {result["error"]}')
                remaining[cid] -= 1
                if remaining[cid] == 0:
                    _write_shard(paths, cid, rows.pop(cid), diags.pop(cid))
                bar.set_postfix_str(f'{result["generator"]} N={next(c for c in configs if c["config_id"] == cid)["params"]["N"]} failed={len(errors)}')
                bar.update()
    return errors, time.perf_counter() - start


def collect(paths: dict[str, Path]) -> pd.DataFrame:
    """Concatenate the diagnostics shards into results/diagnostics.csv and return it."""
    shards = sorted(paths['diagnostics'].glob('*.csv'))
    frame = pd.concat([pd.read_csv(s, dtype={'config_id': str}) for s in shards if s.stat().st_size > 1], ignore_index=True) if shards else pd.DataFrame()
    if not frame.empty:
        frame = frame.sort_values(['config_id', 'replicate'], kind='mergesort')
    frame.to_csv(paths['results'] / 'diagnostics.csv', index=False)
    return frame


def projection(diagnostics: pd.DataFrame, all_configs: list[dict[str, Any]], workers: int) -> str:
    """Report the pilot's median time per stage and generator, and project the full run from it.

    The cost of a replicate is taken as the pilot median of its generator at the baseline extent, scaled by (N / N_baseline)² for the extent, which is what the per-cell overlays and metric loops scale with; the other factors (feature scale, element and shape size) are not modelled.
    """
    ok = diagnostics[diagnostics['status'] == 'ok']
    stages = [s for s in _STAGES if s in ok.columns]
    by_generator = ok.groupby('generator')[stages + ['t_total']].median()
    lines = [f'Median wall time per replicate and stage (s), pilot at N = {_PILOT_N}:', by_generator.round(3).to_string()]
    total_cpu = 0.0
    for cfg in all_configs:
        median = by_generator['t_total'].get(cfg['generator'], by_generator['t_total'].max())
        total_cpu += cfg['replicates'] * median * (cfg['params']['N'] / _PILOT_N) ** 2
    lines.append(f'Projected full run: {sum(c["replicates"] for c in all_configs)} tasks, {total_cpu / 3600:.2f} CPU-hours, '
                 f'~ {total_cpu / workers / 3600:.2f} h wall time on {workers} workers (N² cost model)')
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pilot', action='store_true', help='baselines of every generator, 3 replicates, to output/grid_vs_vector/pilot/')
    parser.add_argument('--resume', action='store_true', help='skip configurations whose shard holds all their replicates')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument('--configs', nargs='*', help='only these config ids (for debugging)')
    parser.add_argument('--replicates', type=int, help='cap every configuration at this many replicates (a dry run); requires --out')
    parser.add_argument('--out', type=Path, help='output directory instead of output/grid_vs_vector/ (for dry runs)')
    args = parser.parse_args(argv)
    if args.replicates and not (args.out or args.pilot):
        parser.error('--replicates writes incomplete shards; give --out so they do not mix with the full run')

    all_configs = config.build_configs()
    config.check_design(all_configs)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.configs_table(all_configs).to_csv(config.RESULTS_DIR / 'configs.csv', index=False)

    if args.pilot:
        configs = config.pilot_configs(all_configs, replicates=3)
        paths = _paths(config.OUTPUT_DIR / 'pilot')
        paths['results'].mkdir(parents=True, exist_ok=True)
        config.configs_table(configs).to_csv(paths['results'] / 'configs.csv', index=False)
    else:
        configs = all_configs
        paths = _paths(config.OUTPUT_DIR)
    if args.out:
        paths = _paths(args.out.resolve())
    if args.replicates:
        configs = [{**c, 'replicates': min(c['replicates'], args.replicates)} for c in configs]
    if args.out or args.replicates:
        paths['results'].mkdir(parents=True, exist_ok=True)
        config.configs_table(configs).to_csv(paths['results'] / 'configs.csv', index=False)
    if args.configs:
        configs = [c for c in configs if c['config_id'] in args.configs]

    print(f'{len(configs)} configurations, {sum(c["replicates"] for c in configs)} tasks, {args.workers} workers')
    errors, wall = run(configs, paths, args.resume, args.workers)
    diagnostics = collect(paths)
    if errors:
        pd.DataFrame(errors).to_csv(paths['results'] / 'errors.csv', index=False)
    print(f'wall time {wall:.1f} s')

    if args.pilot and not diagnostics.empty:
        print(projection(diagnostics, all_configs, args.workers))

    if errors:
        print(f'{len(errors)} tasks failed; see {paths["results"] / "errors.csv"}:')
        for error in errors:
            print(f'  {error["config_id"]} {error["generator"]} replicate {error["replicate"]}: {error["error"]}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

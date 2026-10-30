"""
Brief §13.4-6: majority classification, reproducibility of tasks across processes, and the vectlm/sqlm cross-check on a square grid turned into polygons.
"""

import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from grid_vs_vector import config, grids, metrics, run, sampling, truths
import sqlm
import squlm
import vectlm


def _config(generator: str, **params) -> dict:
    return next(c for c in config.build_configs() if c['generator'] == generator and all(c['params'].get(k) == v for k, v in params.items()))


def test_majority_has_no_na():
    cfg = _config('random', N=8)
    rng, legacy_seed = config.seeds(cfg['config_id'], 0)
    np.random.seed(legacy_seed)
    g = grids.load(8)
    truth, _ = truths.generate(cfg['params'], g, rng)
    for cells in (g.square_grid, g.hex_grid_3301):
        classes = sampling.classify(cells, sampling.prefilter(truth, cells, g.cell_size))
        assert str(classes.dtype) == 'Int64' and not classes.isna().any()


def test_stripes_on_cell_edges_are_reproduced_exactly():
    g = grids.load(16)
    for k in (2, 3):
        params = {'family': 'uniform', 'generator': 'stripes', 'N': 16, 'k': k, 'weights': [1 / k] * k, 'w_cells': 1, 'bearing_deg': 0}
        truth, _ = truths.generate(params, g)
        square = g.square_grid.copy()
        square['class'] = sampling.classify(square, sampling.prefilter(truth, square, g.cell_size))
        expected = (square['col'] - 16 // 2) % k
        assert (square['class'].astype(int) == expected).all()
        vector_sq = sampling.clip_to_square(truth, g)
        # the clipped truth is snapped to the 1 mm precision grid, which moves the footprint edge by up to 0.5 mm
        assert math.isclose(sqlm.edge_density(square), vectlm.edge_density(vector_sq), rel_tol=1e-5)


def _comparable_rows(rows: list[dict]) -> list[tuple]:
    return [(r['paradigm'], r['metric'], repr(r['value'])) for r in rows]


def _comparable_diag(diag: dict) -> dict:
    return {k: repr(v) for k, v in diag.items() if not k.startswith('t_')}


def test_reproducible_across_processes():
    cfg = _config('randomClusterNN', N=8)  # seeds nlmpy's legacy global RNG
    g = grids.load(8)
    first_rows, first_diag = metrics.run_replicate(cfg, 1, g)
    second_rows, second_diag = metrics.run_replicate(cfg, 1, g)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'), initializer=run.init_worker) as executor:
        results = [executor.submit(run.worker_task, cfg, 1, None).result() for _ in range(2)]
    assert all(r['ok'] for r in results), [r.get('traceback') for r in results]
    for rows, diag in [(second_rows, second_diag)] + [(r['rows'], r['diag']) for r in results]:
        assert _comparable_rows(rows) == _comparable_rows(first_rows)
        assert _comparable_diag(diag) == _comparable_diag(first_diag)
    other_rows, _ = metrics.run_replicate(cfg, 2, g)
    assert _comparable_rows(other_rows) != _comparable_rows(first_rows), 'replicates should differ'


def _cross_check(square) -> None:
    """vectlm on the cells as polygons agrees with sqlm under rook adjacency."""
    polygons = square[['class', 'geometry']].copy()
    polygons['class'] = polygons['class'].astype(np.int64)
    pairs = [
        (vectlm.patches(polygons, point_adj=False).nunique(), sqlm.patches(square, eight_adj=False).nunique()),
        (vectlm.patch_density(polygons), sqlm.patch_density(square)),
        (vectlm.mean_patch_size(polygons), sqlm.mean_patch_size(square)),
        (vectlm.edge_density(polygons), sqlm.edge_density(square)),
        (vectlm.mean_euclidean_nearest_neighbor_distance(polygons), sqlm.mean_euclidean_nearest_neighbor_distance(square)),
    ]
    for name, (vector_value, square_value) in zip(('NP', 'PD', 'AREA_MN', 'ED', 'ENN_MN'), pairs):
        assert math.isclose(vector_value, square_value, rel_tol=1e-9, abs_tol=1e-9), (name, vector_value, square_value)


def test_vectlm_agrees_with_sqlm_on_square_cells():
    g = grids.load(16)
    cfg = _config('random', N=16, k=3)
    rng, legacy_seed = config.seeds(cfg['config_id'], 0)
    np.random.seed(legacy_seed)
    truth, _ = truths.generate(cfg['params'], g, rng)
    square = g.square_grid.copy()
    square['class'] = sampling.classify(square, sampling.prefilter(truth, square, g.cell_size))
    _cross_check(square)


def test_corner_touching_patches_are_zero_apart():
    board = squlm.checkerboard(grids.load(8).square_grid)
    assert sqlm.mean_euclidean_nearest_neighbor_distance(board, eight_adj=False) == 0
    _cross_check(board)
    polygons = board[['class', 'geometry']]
    assert vectlm.mean_euclidean_nearest_neighbor_distance(polygons, point_adj=False) == 0

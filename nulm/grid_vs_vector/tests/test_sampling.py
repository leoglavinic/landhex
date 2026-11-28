"""
Brief §13.4-6: majority classification, reproducibility of tasks across processes, and the vectlm/sqlm cross-check on a square grid turned into polygons.
"""

import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import shapely

import _gridcore
from grid_vs_vector import config, grids, metrics, run, sampling, truths
import sqlm
import squlm
import vectlm

N_SMALL = min(config.EXTENTS)  # the cheapest extent, for tests that need any grid
N_BASE = config.DESIGN['neutral']['baseline']['N']


def _config(generator: str, **params) -> dict:
    return next(c for c in config.build_configs() if c['generator'] == generator and all(c['params'].get(k) == v for k, v in params.items()))


def test_majority_has_no_na():
    cfg = _config('random', N=N_SMALL)
    rng, legacy_seed = config.seeds(cfg['config_id'], 0)
    np.random.seed(legacy_seed)
    g = grids.load(N_SMALL)
    truth, _ = truths.generate(cfg['params'], g, rng)
    for cells in (g.square_grid, g.hex_grid_3301):
        classes = sampling.classify(cells, sampling.prefilter(truth, cells, g.cell_size))
        assert str(classes.dtype) == 'Int64' and not classes.isna().any()


def test_stripes_on_cell_edges_are_reproduced_exactly():
    g = grids.load(N_SMALL)
    for k in (2, 3):
        params = {'family': 'uniform', 'generator': 'stripes', 'N': N_SMALL, 'k': k, 'weights': [1 / k] * k, 'w_cells': 1, 'bearing_deg': 0}
        truth, _ = truths.generate(params, g)
        square = g.square_grid.copy()
        square['class'] = sampling.classify(square, sampling.prefilter(truth, square, g.cell_size))
        expected = (square['col'] - N_SMALL // 2) % k
        assert (square['class'].astype(int) == expected).all()
        vector_sq = sampling.clip_to_square(truth, g)
        # the clipped truth is snapped to the 1 mm precision grid, which moves the footprint edge by up to 0.5 mm
        assert math.isclose(sqlm.edge_density(square), vectlm.edge_density(vector_sq), rel_tol=1e-5)


def _comparable_rows(rows: list[dict]) -> list[tuple]:
    return [(r['paradigm'], r['metric'], repr(r['value'])) for r in rows]


def _comparable_diag(diag: dict) -> dict:
    return {k: repr(v) for k, v in diag.items() if not k.startswith('t_')}


def test_reproducible_across_processes():
    cfg = _config('randomClusterNN', N=N_SMALL)  # seeds nlmpy's legacy global RNG
    g = grids.load(N_SMALL)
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
    g = grids.load(N_BASE)
    cfg = _config('random', N=N_BASE, k=3)
    rng, legacy_seed = config.seeds(cfg['config_id'], 0)
    np.random.seed(legacy_seed)
    truth, _ = truths.generate(cfg['params'], g, rng)
    square = g.square_grid.copy()
    square['class'] = sampling.classify(square, sampling.prefilter(truth, square, g.cell_size))
    _cross_check(square)


def test_corner_touching_patches_are_zero_apart():
    board = squlm.checkerboard(grids.load(N_SMALL).square_grid)
    assert sqlm.mean_euclidean_nearest_neighbor_distance(board, eight_adj=False) == 0
    _cross_check(board)
    polygons = board[['class', 'geometry']]
    assert vectlm.mean_euclidean_nearest_neighbor_distance(polygons, point_adj=False) == 0


def _classified_replicate(generator: str = 'random'):
    """The truth of replicate 0 of a generator at the smallest extent, its prefiltered copies and the codes of both grids."""
    cfg = _config(generator, N=N_SMALL)
    rng, legacy_seed = config.seeds(cfg['config_id'], 0)
    np.random.seed(legacy_seed)
    g = grids.load(N_SMALL)
    truth, _ = truths.generate(cfg['params'], g, rng)
    square_cells, hex_cells = g.square_grid.geometry.to_numpy(), g.hex_grid_3301.geometry.to_numpy()
    square_pre, hex_pre = sampling.prefilter(truth, square_cells, g.cell_size), sampling.prefilter(truth, hex_cells, g.cell_size)
    return g, (square_cells, square_pre, sampling.classify_codes(square_cells, square_pre)), (hex_cells, hex_pre, sampling.classify_codes(hex_cells, hex_pre))


def test_classify_codes_matches_overlay():
    """The compact majority rule picks the class gpd.overlay picks, as _assign_majority did before _gridcore."""
    _, *both = _classified_replicate()
    for cells, pre, (codes, uniques) in both:
        expected = _gridcore.overlay_majority(cells, pre.crs, pre, 'class')
        assert (np.asarray(uniques)[codes] == expected.to_numpy(dtype=np.int64)).all()


def test_compact_grids_give_the_same_metrics():
    """sqlm and hexlm on the compact grids, with their adjacency and patches kept between metrics, agree with the same grids as GeoDataFrames."""
    g, (_, _, square_codes), (_, _, hex_codes) = _classified_replicate('randomClusterNN')
    square = grids.square_compact(g, *square_codes)
    hexes = grids.hex_compact(g, *hex_codes)
    square_gdf = g.square_grid.assign(**{'class': square['class'].array})
    hex_gdf = g.hex_grid.assign(**{'class': hexes['class'].array})
    pairs = [
        (metrics.square_metrics(square, eight_adj=False), metrics.square_metrics(square_gdf, eight_adj=False)),
        (metrics.square_metrics(square, eight_adj=True), metrics.square_metrics(square_gdf, eight_adj=True)),
        (metrics.square_free_metrics(square), metrics.square_free_metrics(square_gdf)),
        (metrics.hex_metrics(hexes), metrics.hex_metrics(hex_gdf)),
    ]
    for compact, frame in pairs:
        assert compact.keys() == frame.keys()
        for key in compact:
            assert repr(compact[key]) == repr(frame[key]), (key, compact[key], frame[key])


def test_top_two_margins_matches_brute_force():
    """Skipping the cells no truth boundary crosses changes no margin: every cell is intersected with every polygon it meets."""
    _, *both = _classified_replicate('mpd')
    for cells, pre, _ in both:
        polygons = pre.geometry.to_numpy()
        cell_idx, poly_idx = shapely.STRtree(polygons).query(cells, predicate='intersects')
        area = shapely.area(shapely.intersection(cells[cell_idx], polygons[poly_idx]))
        per_class = pd.DataFrame({'cell': cell_idx, 'class': pre['class'].to_numpy()[poly_idx], 'area': area}).groupby(['cell', 'class'])['area'].sum()
        expected = []
        for _, areas in per_class.groupby('cell'):
            first, second, *_ = np.sort(areas.to_numpy())[::-1].tolist() + [None]
            if second is not None:
                expected.append((first - second) / first)
        assert np.allclose(np.sort(sampling.top_two_margins(cells, pre)), np.sort(expected), rtol=0, atol=1e-12)

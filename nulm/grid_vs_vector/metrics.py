"""
The paradigm × metric table of the grid vs. vector experiment (brief §6) and the per-replicate pipeline (brief §5) that produces its long-format rows.

The grids are classified into squlm.SquareGrid and hexulm.HexGrid objects rather than GeoDataFrames, as the nulm modules' compact from_polygons builds them: sqlm and hexlm then derive each grid's adjacency, patches and geodesic measures once, on the first metric, and reuse them in the others, with the same results as on a GeoDataFrame.

Units are those the nulm modules return: SHDI, SHAPE_MN_*, PAFRAC unitless, NP a count, PD patches per 100 ha, AREA_MN ha, ED m/ha, PLADJ a fraction, ENN_MN m (see config.METRIC_UNITS). All metrics are taken at landscape level (class_value=None, class_column='class').
"""

import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from grid_vs_vector import config, grids as grids_module, sampling, truths
from grid_vs_vector.grids import GridSet
import hexlm
import hexulm
import sqlm
import squlm
import vectlm

MIN_PATCHES = 10


def _safe(func: Callable[[], float]) -> float:
    """func(), or NaN when the metric is undefined for this landscape and raises instead of returning NaN (e.g. an empty regression)."""
    try:
        return float(func())
    except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
        return float('nan')


def vector_metrics(gdf: gpd.GeoDataFrame) -> dict[str, float]:
    """The metrics of a clipped truth (vector_sq or vector_hex), polygons adjacent only through shared edges (point_adj=False)."""
    return {
        'SHDI': vectlm.shannon_diversity_index(gdf, 'class'),
        'NP': float(vectlm.patches(gdf, 'class', point_adj=False).nunique()),
        'PD': vectlm.patch_density(gdf, None, 'class', point_adj=False),
        'AREA_MN': vectlm.mean_patch_size(gdf, None, 'class', point_adj=False),
        'ED': vectlm.edge_density(gdf, 'class', count_boundary=False),
        'SHAPE_MN_CIRC': vectlm.mean_shape_index(gdf, None, 'class', point_adj=False),
        'PAFRAC': _safe(lambda: vectlm.perimeter_area_fractal_dimension(gdf, None, 'class', min_patches=MIN_PATCHES, point_adj=False)),
        'ENN_MN': vectlm.mean_euclidean_nearest_neighbor_distance(gdf, None, 'class', point_adj=False),
    }


def square_metrics(grid: squlm.SquareGrid | gpd.GeoDataFrame, eight_adj: bool) -> dict[str, float]:
    """The adjacency-dependent metrics of the classified square grid, sq4 (rook) or sq8 (queen); a SquareGrid keeps its adjacency and patches for the next call."""
    return {
        'NP': float(sqlm.patches(grid, 'class', eight_adj=eight_adj).nunique()),
        'PD': sqlm.patch_density(grid, None, 'class', eight_adj=eight_adj),
        'AREA_MN': sqlm.mean_patch_size(grid, None, 'class', eight_adj=eight_adj),
        'SHAPE_MN_CIRC': sqlm.mean_shape_index_circle(grid, None, 'class', eight_adj=eight_adj),
        'SHAPE_MN_LAT': sqlm.mean_shape_index(grid, None, 'class', eight_adj=eight_adj),
        'PAFRAC': _safe(lambda: sqlm.perimeter_area_fractal_dimension(grid, None, 'class', min_patches=MIN_PATCHES, eight_adj=eight_adj)),
        'PLADJ': sqlm.percentage_like_adjacencies(grid, None, 'class', eight_adj=eight_adj),
        'ENN_MN': sqlm.mean_euclidean_nearest_neighbor_distance(grid, None, 'class', centroids=False, eight_adj=eight_adj),
    }


def square_free_metrics(grid: squlm.SquareGrid | gpd.GeoDataFrame) -> dict[str, float]:
    """The metrics of the classified square grid that do not depend on adjacency ('sq', 4 = 8), with eight_adj left at its default."""
    return {
        'SHDI': sqlm.shannon_diversity_index(grid, 'class'),
        'ED': sqlm.edge_density(grid, 'class', count_boundary=False),
    }


def hex_metrics(grid: hexulm.HexGrid | gpd.GeoDataFrame) -> dict[str, float]:
    """The metrics of the classified hex grid: a HexGrid, or a GeoDataFrame in EPSG:4326 with a z7string column."""
    with warnings.catch_warnings():
        # hexlm works in longitude/latitude by design and measures geodesically; geopandas' planar-geometry warnings are benign there
        warnings.filterwarnings('ignore', message='.*[Gg]eographic CRS.*', category=UserWarning)
        return {
            'SHDI': hexlm.shannon_diversity_index(grid, 'class'),
            'NP': float(hexlm.patches(grid, 'class').nunique()),
            'PD': hexlm.patch_density(grid, None, 'class'),
            'AREA_MN': hexlm.mean_patch_size(grid, None, 'class'),
            'ED': hexlm.edge_density(grid, 'class', count_boundary=False),
            'SHAPE_MN_CIRC': hexlm.mean_shape_index_circle(grid, None, 'class'),
            'SHAPE_MN_LAT': hexlm.mean_shape_index(grid, None, 'class'),
            'PAFRAC': _safe(lambda: hexlm.perimeter_area_fractal_dimension(grid, None, 'class', min_patches=MIN_PATCHES)),
            'PLADJ': hexlm.percentage_like_adjacencies(grid, None, 'class'),
            'ENN_MN': hexlm.mean_euclidean_nearest_neighbor_distance(grid, None, 'class', centroids=False),
        }


def _pland(prefix: str, proportions: dict[int, float], k: int) -> dict[str, float]:
    """PLAND diagnostics columns of one paradigm, one per class 0 … k-1."""
    return {f'pland_{prefix}_c{j}': proportions.get(j, 0.0) for j in range(k)}


def run_replicate(cfg: dict[str, Any], replicate: int, grids: GridSet, samples_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one replicate of a configuration through the whole pipeline: truth, clipping, classification, diagnostics and metrics.

    Seeds nlmpy's legacy global RNG first, so the result depends on nothing but the configuration and the replicate.

    Args:
        cfg (dict): The configuration, as config.build_configs returns it.
        replicate (int): The replicate number, from 0.
        grids (GridSet): The grids of the configuration's extent.
        samples_dir (pathlib.Path): Where replicate 0 writes its sample GeoPackage, or None to write none. Default: None

    Returns:
        tuple: The long-format metric rows (config_id, family, generator, replicate, paradigm, metric, value) and the replicate's diagnostics row.
    """
    params = cfg['params']
    rng, legacy_seed = config.seeds(cfg['config_id'], replicate)
    np.random.seed(legacy_seed)
    k = params['k']
    timings = {}

    t = time.perf_counter()
    truth, placement = truths.generate(params, grids, rng)
    timings['t_generate'] = time.perf_counter() - t

    t = time.perf_counter()
    vector_sq = sampling.clip_to_square(truth, grids)
    vector_hex = sampling.clip_to_hex(truth, grids)
    timings['t_clip'] = time.perf_counter() - t

    t = time.perf_counter()
    square_cells = grids.square_grid.geometry.to_numpy()
    hex_cells = grids.hex_grid_3301.geometry.to_numpy()
    square_pre = sampling.prefilter(truth, square_cells, grids.cell_size)
    hex_pre = sampling.prefilter(truth, hex_cells, grids.cell_size)
    square = grids_module.square_compact(grids, *sampling.classify_codes(square_cells, square_pre))
    hexes = grids_module.hex_compact(grids, *sampling.classify_codes(hex_cells, hex_pre))
    timings['t_classify'] = time.perf_counter() - t

    t = time.perf_counter()
    margins_sq = sampling.top_two_margins(square_cells, square_pre)
    margins_hex = sampling.top_two_margins(hex_cells, hex_pre)
    # snapping the truth to the precision grid moves an edge by up to half of it, which shifts a cell's class areas by up to ~PRECISION / c relative to the cell
    near_rtol = 2 * truths.PRECISION / grids.cell_size
    diag = {
        'n_truth_polygons': len(truth),
        'n_polygons_vector_sq': len(vector_sq), 'n_polygons_vector_hex': len(vector_hex),
        'n_tied_cells_sq': sampling.n_tied_cells(margins_sq), 'n_tied_cells_hex': sampling.n_tied_cells(margins_hex),
        'n_near_tied_cells_sq': sampling.n_tied_cells(margins_sq, near_rtol), 'n_near_tied_cells_hex': sampling.n_tied_cells(margins_hex, near_rtol),
        'np_point_adj_vector_sq': vectlm.patches(vector_sq, 'class', point_adj=True).nunique(),
        'np_point_adj_vector_hex': vectlm.patches(vector_hex, 'class', point_adj=True).nunique(),
        **_pland('vector_sq', sampling.class_proportions(vector_sq['class'], vector_sq.area.to_numpy()), k),
        **_pland('vector_hex', sampling.class_proportions(vector_hex['class'], vector_hex.area.to_numpy()), k),
        **_pland('sq', sampling.class_proportions(square['class']), k),
        **_pland('hex', sampling.class_proportions(hexes['class']), k),
    }
    timings['t_diagnostics'] = time.perf_counter() - t

    results = {}
    for paradigm, compute in (
        ('vector_sq', lambda: vector_metrics(vector_sq)),
        ('vector_hex', lambda: vector_metrics(vector_hex)),
        ('sq4', lambda: square_metrics(square, eight_adj=False)),
        ('sq8', lambda: square_metrics(square, eight_adj=True)),
        ('sq', lambda: square_free_metrics(square)),
        ('hex', lambda: hex_metrics(hexes)),
    ):
        t = time.perf_counter()
        results[paradigm] = compute()
        timings[f't_metrics_{paradigm}'] = time.perf_counter() - t
    diag['np_vector_sq'] = results['vector_sq']['NP']
    diag['np_vector_hex'] = results['vector_hex']['NP']

    if samples_dir is not None and replicate == 0:
        square_gdf = grids.square_grid.assign(**{'class': square['class'].array})
        hex_gdf = grids.hex_grid_3301.assign(**{'class': hexes['class'].array})
        write_sample(samples_dir / f'{cfg["config_id"]}.gpkg', vector_sq, vector_hex, square_gdf, hex_gdf)

    head = {'config_id': cfg['config_id'], 'family': cfg['family'], 'generator': cfg['generator'], 'replicate': replicate}
    rows = [
        {**head, 'paradigm': paradigm, 'metric': metric, 'value': values[metric]}
        for paradigm, values in results.items()
        for metric in config.METRICS if metric in values
    ]
    placement_columns = {key: placement.get(key, float('nan')) for key in ('theta_deg', 'u_m', 'v_m', 'beta_deg', 'a_m', 'b_m', 'src_dx_m', 'src_dy_m')}
    extra = {key: value for key, value in placement.items() if key not in placement_columns}
    return rows, {**head, 'status': 'ok', **placement_columns, **extra, **diag, **timings}


def write_sample(path: Path, vector_sq: gpd.GeoDataFrame, vector_hex: gpd.GeoDataFrame, square: gpd.GeoDataFrame, hex_3301: gpd.GeoDataFrame) -> None:
    """Write the sample artefacts of a replicate: layers vector_sq, vector_hex, square_grid and hex_grid with their classes, all in the experiment's CRS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.gpkg')
    tmp.unlink(missing_ok=True)
    for layer, gdf in (('vector_sq', vector_sq), ('vector_hex', vector_hex), ('square_grid', square), ('hex_grid', hex_3301)):
        out = gdf.copy()
        out['class'] = out['class'].astype('int64')
        out.to_file(tmp, layer=layer, driver='GPKG')
    tmp.replace(path)

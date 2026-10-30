"""
Brief §13.2: the new mean_shape_index_circle functions, and edge_density left bit-identical by factoring out hexlm's geodesic side lengths.
"""

import json
import math

import geopandas as gpd
import numpy as np
import pyproj
import shapely
from shapely.geometry import Polygon
from z7py import get_cell_area_m2, get_z7string_resolution

from grid_vs_vector import grids
from grid_vs_vector.tests import make_edge_density_reference as reference
import hexlm
import hexulm
import sqlm
import squlm
import vectlm


def _classified_square(N: int = 16, seed: int = 1) -> gpd.GeoDataFrame:
    """A square grid of extent N with random blobby classes 0-2, from the stage 0 cache."""
    square = grids.load(N).square_grid.copy()
    rng = np.random.default_rng(seed)
    field = rng.random((N + 2, N + 2))
    smooth = (field[:-2, 1:-1] + field[2:, 1:-1] + field[1:-1, :-2] + field[1:-1, 2:] + field[1:-1, 1:-1]) / 5
    square['class'] = np.digitize(smooth[square['row'], square['col']], [0.45, 0.55]).astype(np.int64)
    return square


def test_sqlm_circle_matches_vectlm():
    square = _classified_square()
    for class_value in (None, 0, 1, 2):
        expected = vectlm.mean_shape_index(square, class_value, 'class', point_adj=False)
        actual = sqlm.mean_shape_index_circle(square, class_value, 'class', eight_adj=False)
        assert math.isclose(actual, expected, rel_tol=1e-9), (class_value, actual, expected)


def test_sqlm_single_cell_scores_two_over_root_pi():
    one = squlm.grid((0, 0, 10, 10), 10, crs='EPSG:3301')
    one['class'] = 0
    assert math.isclose(sqlm.mean_shape_index_circle(one), 2 / math.sqrt(math.pi), rel_tol=1e-12)
    board = squlm.checkerboard(squlm.grid((0, 0, 80, 80), 10, crs='EPSG:3301'))
    assert math.isclose(sqlm.mean_shape_index_circle(board, eight_adj=False), 2 / math.sqrt(math.pi), rel_tol=1e-12)


def _hex_closed_form(n_cells: int, n_sides: int) -> float:
    """SHAPE_MN against the circle for a patch of n_cells regular hexagons with n_sides perimeter sides; the side length cancels."""
    return n_sides / (2 * math.sqrt(math.pi * n_cells * 3 * math.sqrt(3) / 2))


def _regular_hex_grid(hex_grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """hex_grid with each cell replaced by a regular hexagon of the cell area of its resolution, centred on the cell, on the authalic sphere; the z7strings, and so the adjacency, are kept.

    IGEO7 cells are equal-area but not regular: at Tartu their sides alternate between about 5.14, 6.00 and 5.15 m, so their perimeter is ~0.9 % longer than a regular hexagon's of the same area, which the closed form cannot account for.
    """
    side = math.sqrt(get_cell_area_m2(get_z7string_resolution(hex_grid['z7string'].iloc[0])) / (3 * math.sqrt(3) / 2))
    lons, lats = hexulm._spherical_centroids(hex_grid)
    geometry = []
    for lon, lat in zip(lons, lats):
        laea = pyproj.Transformer.from_crs(pyproj.CRS(f'+proj=laea +lat_0={lat} +lon_0={lon} +R={hexlm._GEOD.a}'), pyproj.CRS(f'+proj=longlat +R={hexlm._GEOD.a}'), always_xy=True)
        angles = np.radians(np.arange(0, 360, 60))
        x, y = laea.transform(side * np.cos(angles), side * np.sin(angles))
        geometry.append(Polygon(np.column_stack([x, y])))
    return gpd.GeoDataFrame({'z7string': hex_grid['z7string']}, geometry=geometry, crs=4326)


def test_hexlm_circle_matches_regular_hexagon():
    hex_grid = _regular_hex_grid(grids.load(8).hex_grid)
    board = hexulm.checkerboard(hex_grid)  # every patch a single cell
    assert math.isclose(hexlm.mean_shape_index_circle(board), _hex_closed_form(1, 6), rel_tol=1e-3)

    flower = hex_grid.copy()
    centre = flower.index[0]  # the cell containing C
    ring = hexulm._dggs_neighbours(flower, 'z7string')[centre]
    assert len(ring) == 6
    flower['class'] = flower.index.isin([centre, *ring]).astype(np.int64)
    assert math.isclose(hexlm.mean_shape_index_circle(flower, class_value=1), _hex_closed_form(7, 18), rel_tol=1e-3)


def test_hexlm_circle_on_real_cells_within_their_irregularity():
    board = hexulm.checkerboard(grids.load(8).hex_grid)
    ratio = hexlm.mean_shape_index_circle(board) / _hex_closed_form(1, 6)
    assert 1 < ratio < 1.01, ratio  # the real cells' perimeter excess over a regular hexagon, ~0.9 % at Tartu


def test_hexlm_edge_density_bit_identical():
    stored = json.loads(reference.REFERENCE.read_text(encoding='utf-8'))
    values = stored['values']
    checked = 0
    for case, gdf, column, z7 in reference.reference_cases():
        for count_boundary in (False, True):
            key = f'{case}:count_boundary={count_boundary}'
            assert repr(hexlm.edge_density(gdf, column, count_boundary, z7)) == values[key], key
            checked += 1
    assert checked == len(values) == 72


def test_neighbour_cache_leaves_hex_metrics_unchanged():
    from grid_vs_vector import metrics  # patches hexlm._dggs_neighbours with the memoised version
    hex_grid = grids.load(8).hex_grid.copy()
    hex_grid['class'] = (shapely.get_x(shapely.centroid(hex_grid.geometry.to_numpy())) * 1e4 % 3).astype(np.int64)
    cached = metrics.hex_metrics(hex_grid)
    try:
        hexlm._dggs_neighbours = hexulm._dggs_neighbours
        uncached = metrics.hex_metrics(hex_grid)
    finally:
        hexlm._dggs_neighbours = metrics._cached_dggs_neighbours
    assert cached.keys() == uncached.keys()
    for key in cached:
        assert repr(cached[key]) == repr(uncached[key]), key

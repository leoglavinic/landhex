"""
Stage 0 of the grid vs. vector experiment: the square and hexagonal grids, their footprints, the centre C and r_max for every extent N, built once and cached. This is the only place DGGRID is called.

DGGRID lays IGEO7 out on the WGS84 authalic sphere and reports its cells in authalic latitude. The hex grid is kept in those native coordinates for hexlm, whose geodesic measurements are on the authalic sphere, while its EPSG:3301 copy is made from geodetic latitudes, converted with dggrid4py's auxiliary-latitude functions: projecting the authalic latitudes as if they were geodetic would place the cells ~13 km off and inflate their areas by ~0.5 % at Tartu. With the conversion, the 3301 cells hold c² times the areal scale of EPSG:3301, as the square cells do.

Run from nulm/ with the geo-env interpreter:

    python -m grid_vs_vector.grids
"""

import math
import pickle
import tempfile
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from dggrid4py import DGGRIDv7, authalic_to_geodetic, geodetic_to_authalic
from shapely.geometry import Point, Polygon
from z7py import get_cls_m

from grid_vs_vector import config
import hexulm
import squlm


@dataclass
class GridSet:
    """The grids of one extent N, everything a replicate needs of stage 0."""
    N: int
    cell_size: float
    centre: tuple[float, float]  # C in EPSG:3301
    square_grid: gpd.GeoDataFrame  # 3301, columns row, col
    hex_grid: gpd.GeoDataFrame  # EPSG:4326 in DGGRID's native authalic latitudes, column z7string, for hexlm
    hex_grid_3301: gpd.GeoDataFrame  # the same cells, same index, from geodetic latitudes
    square_footprint: Polygon
    hex_footprint: Polygon
    r_max: float
    clip_radius: float
    square_layout: tuple[int, int, float, float]  # n_rows, n_cols, x0, y0 of the square grid, for squlm.SquareGrid
    hex_lonlat: np.ndarray  # (N², 7, 2) closed rings of hex_grid, in its native coordinates, for hexulm.HexGrid
    hex_z7: np.ndarray  # Z7 strings of hex_grid as fixed-width bytes, for hexulm.HexGrid


def square_compact(grids: 'GridSet', codes: np.ndarray, uniques: pd.Index) -> squlm.SquareGrid:
    """The square grid as a squlm.SquareGrid with the given class codes (into uniques), whose cells are identical to square_grid's; sqlm computes its adjacency and patches once and keeps them with it."""
    return squlm.SquareGrid(*grids.square_layout, grids.cell_size, grids.square_grid.crs, codes, uniques, 'class')


def hex_compact(grids: 'GridSet', codes: np.ndarray, uniques: pd.Index) -> hexulm.HexGrid:
    """The hex grid as a hexulm.HexGrid with the given class codes (into uniques), whose cells are identical to hex_grid's; hexlm computes its adjacency, patches and geodesic measures once and keeps them with it."""
    return hexulm.HexGrid(grids.hex_z7, grids.hex_lonlat, codes, uniques, 'class')


def _lat_transform(geoms: np.ndarray, func) -> np.ndarray:
    """geoms (longitude/latitude) with func applied to every latitude."""
    vectorised = np.vectorize(func, otypes=[float])
    return shapely.transform(geoms, lambda xy: np.column_stack([xy[:, 0], vectorised(xy[:, 1])]))


def _authalic_to_3301(geoms: np.ndarray) -> np.ndarray:
    """EPSG:3301 geometries from longitude/authalic-latitude ones."""
    return gpd.GeoSeries(_lat_transform(geoms, authalic_to_geodetic), crs=4326).to_crs(config.CRS).to_numpy()


def _3301_to_authalic(geoms: np.ndarray) -> np.ndarray:
    """Longitude/authalic-latitude geometries from EPSG:3301 ones."""
    return _lat_transform(gpd.GeoSeries(geoms, crs=config.CRS).to_crs(4326).to_numpy(), geodetic_to_authalic)


def _dggrid_cells(clip_authalic: Polygon) -> gpd.GeoDataFrame:
    """IGEO7 cells of the experiment's resolution that DGGRID clips to clip_authalic (longitude/authalic latitude), with a z7string column, in DGGRID's native coordinates labelled EPSG:4326, as hexulm.from_polygons generates them."""
    with tempfile.TemporaryDirectory() as working_dir:
        dggrid = DGGRIDv7(executable=hexulm._DGGRID_EXECUTABLE, working_dir=working_dir, capture_logs=True, silent=True)
        cells = dggrid.grid_cell_polygons_for_extent(dggs_type='IGEO7', resolution=config.RESOLUTION, clip_geom=clip_authalic, output_address_type='Z7_STRING')
    return cells.set_crs(4326, allow_override=True).rename(columns={'name': 'z7string'})[['z7string', 'geometry']]


def centre() -> tuple[tuple[float, float], str]:
    """C, the EPSG:3301 centroid of the IGEO7 cell containing the reference point, along with that cell's z7string."""
    reference = gpd.GeoSeries([Point(config.REFERENCE_LONLAT)], crs=4326).to_crs(config.CRS).iloc[0]
    disc = reference.buffer(3 * get_cls_m(config.RESOLUTION), quad_segs=16)
    cells = _dggrid_cells(_3301_to_authalic(np.array([disc]))[0])
    projected = _authalic_to_3301(cells.geometry.to_numpy())
    containing = np.flatnonzero(shapely.contains(projected, reference))
    assert len(containing) == 1, f'{len(containing)} cells contain the reference point'
    c = shapely.centroid(projected[containing[0]])
    return (c.x, c.y), cells['z7string'].iloc[containing[0]]


def _clean_union(cells: np.ndarray, cell_area: float) -> Polygon:
    """The union of cells without the slivers DGGRID's imperfect tiling leaves: interior rings smaller than 1 % of a cell are dropped, and the result is made valid."""
    union = shapely.union_all(cells)
    parts = []
    for part in shapely.get_parts(union):
        holes = [ring for ring in part.interiors if Polygon(ring).area >= 0.01 * cell_area]
        parts.append(Polygon(part.exterior, holes))
    cleaned = shapely.make_valid(shapely.union_all(parts))
    assert cleaned.geom_type == 'Polygon', f'the hex footprint is a {cleaned.geom_type}'
    return cleaned


def build(N: int, C: tuple[float, float]) -> GridSet:
    """Build the grids of extent N around C and check them (brief §2.3).

    Args:
        N (int): Extent in cells per side; the grids hold N² cells each.
        C (tuple): The centre (x, y) in EPSG:3301.

    Returns:
        GridSet: The square and hex grids, their footprints, r_max and the clip radius used.
    """
    c = config.CELL_SIZE
    cx, cy = C

    # ---- square grid: cell (N//2, N//2) centred on C
    lo, hi = -(N // 2 + 0.5) * c, (N - N // 2 - 0.5) * c
    square = squlm.grid((cx + lo, cy + lo, cx + hi, cy + hi), c, crs=config.CRS)
    assert len(square) == N * N, len(square)
    assert np.allclose(square.area, c ** 2, rtol=1e-9, atol=0), 'square cells are not c²'
    central = square[(square['row'] == N // 2) & (square['col'] == N // 2)].geometry.iloc[0].centroid
    assert math.hypot(central.x - cx, central.y - cy) < 1e-6, 'the central square cell is not centred on C'

    # ---- hex grid: the N² cells nearest the square footprint's centre S in the Chebyshev (square) distance max(|dx|, |dy|),
    # so that the hex footprint covers the square footprint up to its jagged edges; S is C for odd N and C − (c/2, c/2) for even N
    sx, sy = cx + (lo + hi) / 2, cy + (lo + hi) / 2
    cls = get_cls_m(config.RESOLUTION)
    clip_radius = math.sqrt(2) * (N / 2 + 1) * c + 3 * cls  # the corner of the square of half-side (N/2 + 1)·c, plus DGGRID's edge margin
    disc = Point(sx, sy).buffer(clip_radius, quad_segs=64)
    cells = _dggrid_cells(_3301_to_authalic(np.array([disc]))[0])
    projected = _authalic_to_3301(cells.geometry.to_numpy())
    centroids = shapely.centroid(projected)
    x, y = shapely.get_x(centroids), shapely.get_y(centroids)
    cells['_cheb'] = np.round(np.maximum(np.abs(x - sx), np.abs(y - sy)), 3)
    cells['_euclid'] = np.round(np.hypot(x - sx, y - sy), 3)  # fills a partly taken outermost layer from the middle of each side outwards
    cells['_dist_C'] = np.round(np.hypot(x - cx, y - cy), 3)
    cells['_3301'] = projected
    cells = cells.sort_values(['_cheb', '_euclid', 'z7string'], kind='mergesort').iloc[:N * N]
    last_cheb = cells['_cheb'].iloc[-1]
    cells = cells.sort_values(['_dist_C', 'z7string'], kind='mergesort').reset_index(drop=True)  # cell 0 contains C, the rest by distance from C
    hex_3301 = gpd.GeoDataFrame({'z7string': cells['z7string']}, geometry=cells['_3301'].to_numpy(), crs=config.CRS)
    hex_4326 = gpd.GeoDataFrame({'z7string': cells['z7string']}, geometry=cells.geometry.to_numpy(), crs=4326)

    assert len(hex_4326) == N * N, f'DGGRID returned only {len(hex_4326)} cells within the clip radius'
    assert hex_3301.geometry.iloc[0].contains(Point(C)), 'the nearest hex cell does not contain C'
    # every cell within Chebyshev distance last_cheb of S lies within √2·last_cheb of it, which must be 2 cells inside the clip radius
    assert math.sqrt(2) * last_cheb <= clip_radius - 2 * cls, 'the last hex cell is not 2 cells inside the clip radius'
    assert all(len(g.exterior.coords) == 7 for g in hex_4326.geometry), 'not every hex cell has 6 vertices'

    # ---- footprints and r_max
    square_footprint = shapely.box(*square.total_bounds)
    hex_footprint = _clean_union(hex_3301.geometry.to_numpy(), c ** 2)
    target = N * N * c ** 2 * config.AREAL_SCALE
    assert abs(hex_footprint.area / target - 1) < 1e-3, f'hex footprint area {hex_footprint.area:.3f} vs {target:.3f}'
    assert hex_footprint.hausdorff_distance(square_footprint) < 2 * c, 'the hex footprint does not follow the square footprint'
    vertices = np.vstack([shapely.get_coordinates(square_footprint), shapely.get_coordinates(hex_footprint)])
    r_max = float(np.hypot(vertices[:, 0] - cx, vertices[:, 1] - cy).max())

    # ---- the arrays the compact grids are built from, checked to reproduce the cells exactly
    x0, y0 = square.total_bounds[:2]  # the corner of cell (0, 0), as squlm.grid computed it
    square_layout = (N, N, float(x0), float(y0))
    hex_lonlat = shapely.get_coordinates(shapely.get_exterior_ring(hex_4326.geometry.to_numpy())).reshape(N * N, 7, 2)
    hex_z7 = hex_4326['z7string'].to_numpy().astype('S')
    grid_set = GridSet(N, c, C, square, hex_4326, hex_3301, square_footprint, hex_footprint, r_max, clip_radius, square_layout, hex_lonlat, hex_z7)
    no_class = np.full(N * N, -1, dtype=np.int32), pd.Index([], dtype='int64')
    assert shapely.equals_exact(square_compact(grid_set, *no_class).cells(), square.geometry.to_numpy(), 0).all(), 'the compact square grid differs from squlm.grid'
    assert shapely.equals_exact(hex_compact(grid_set, *no_class).to_geodataframe().geometry.to_numpy(), hex_4326.geometry.to_numpy(), 0).all(), 'the compact hex grid differs from DGGRID'
    return grid_set


def cache_path(N: int):
    """Path of the cached GridSet of extent N."""
    return config.CACHE_DIR / f'grids_N{N}.pkl'


def save(grids: GridSet) -> None:
    """Pickle a GridSet to the cache."""
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path(grids.N), 'wb') as f:
        pickle.dump(grids, f)


def load(N: int) -> GridSet:
    """Read the cached GridSet of extent N; run stage 0 first."""
    with open(cache_path(N), 'rb') as f:
        return pickle.load(f)


def load_all() -> dict[int, GridSet]:
    """Every cached GridSet, keyed by N."""
    return {N: load(N) for N in config.EXTENTS}


def report(grids: GridSet) -> str:
    """Summary of the §2.3 checks of one GridSet."""
    c = grids.cell_size
    hex_areas = grids.hex_grid_3301.area
    target = grids.N ** 2 * c ** 2 * config.AREAL_SCALE
    return '\n'.join([
        f'N = {grids.N}: {len(grids.square_grid)} square cells, {len(grids.hex_grid)} hex cells (clip radius {grids.clip_radius:.2f} m)',
        f'  square cell area {grids.square_grid.area.mean():.6f} m² (c² = {c ** 2:.6f}); hex cell area in 3301 {hex_areas.mean():.6f} ± {hex_areas.std():.2e} m²',
        f'  square footprint {grids.square_footprint.area:.3f} m²; hex footprint {grids.hex_footprint.area:.3f} m², {len(grids.hex_footprint.interiors)} holes, {len(grids.hex_footprint.exterior.coords) - 1} vertices, '
        f'{100 * (grids.hex_footprint.area / target - 1):+.4f} % vs N²c²·{config.AREAL_SCALE}',
        f'  r_max {grids.r_max:.3f} m; C in central square cell and in first hex cell {grids.hex_grid["z7string"].iloc[0]}',
    ])


def main() -> None:
    C, z7 = centre()
    print(f'C = ({C[0]:.3f}, {C[1]:.3f}) in {config.CRS}, centroid of IGEO7 res-{config.RESOLUTION} cell {z7}; c = {config.CELL_SIZE:.6f} m')
    for N in config.EXTENTS:
        grids = build(N, C)
        save(grids)
        print(report(grids))
    print(f'cached to {config.CACHE_DIR}')


if __name__ == '__main__':
    # run through the importable module, so that the pickled GridSets refer to grid_vs_vector.grids.GridSet rather than __main__.GridSet
    from grid_vs_vector import grids as _grids
    _grids.main()

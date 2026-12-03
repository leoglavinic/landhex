"""
Sampling of a vector truth by the grids of the grid vs. vector experiment (brief §5, steps 2-5): clipping the truth to each grid's footprint, and majority classification of the square and hex grids.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import _gridcore
from grid_vs_vector import truths
from grid_vs_vector.grids import GridSet


def _polygons_only(geoms: np.ndarray, classes: np.ndarray) -> gpd.GeoDataFrame:
    """Single-part polygons of positive area from geoms, each with the class of the geometry it came from."""
    gdf = gpd.GeoDataFrame({'class': classes}, geometry=geoms, crs=None)
    gdf = gdf.explode(index_parts=False)
    gdf = gdf[(gdf.geometry.geom_type == 'Polygon') & (gdf.geometry.area > 0)]
    return gdf.reset_index(drop=True)


def clip_to_square(truth: gpd.GeoDataFrame, grids: GridSet) -> gpd.GeoDataFrame:
    """The truth clipped to the square footprint (vector_sq): clip_by_rect, then re-noded into a clean coverage (see clip_to_hex), exploded into single-part polygons and validated."""
    geoms = shapely.clip_by_rect(truth.geometry.to_numpy(), *grids.square_footprint.bounds)
    pieces = _polygons_only(geoms, truth['class'].to_numpy())
    return truths.coverage_from_pieces(pieces.geometry.to_numpy(), pieces['class'].to_numpy(), grids.square_footprint, truth.crs)


def clip_to_hex(truth: gpd.GeoDataFrame, grids: GridSet) -> gpd.GeoDataFrame:
    """The truth clipped to the cleaned hex footprint (vector_hex), exploded into single-part polygons and validated.

    Clipping each polygon on its own computes the points where a shared edge leaves the footprint twice, and snapping to the precision grid can then resolve near-coincident vertices differently in the two neighbours, which breaks the coverage; the clipped pieces are therefore re-noded with truths.coverage_from_pieces, as the truths themselves are.

    The footprint is first snapped to that same precision grid, as its vertices, unlike those of the truth domain and the square footprint, lie off it; the noding would otherwise snap them anyway, leaving stretches of the outline as dangles a fraction of a millimetre beside the pieces' edges. The main defect of the first neutral run (classes merged in ~11 % of the replicates) was a different one, fixed in truths.coverage_from_pieces: pieces touching the jagged footprint along a side came out of the intersection as GeometryCollections, whose outline shapely.boundary drops.
    """
    footprint = shapely.set_precision(grids.hex_footprint, truths.PRECISION)
    pre = truth[truth.geometry.intersects(footprint)]
    geoms = shapely.intersection(pre.geometry.to_numpy(), footprint)
    pieces = _polygons_only(geoms, pre['class'].to_numpy())
    return truths.coverage_from_pieces(pieces.geometry.to_numpy(), pieces['class'].to_numpy(), footprint, truth.crs)


def _geoms(cells: gpd.GeoDataFrame | gpd.GeoSeries | np.ndarray) -> np.ndarray:
    """The cell polygons of a GeoDataFrame, GeoSeries or array of them, as an array."""
    return cells.geometry.to_numpy() if hasattr(cells, 'geometry') else np.asarray(cells, dtype=object)


def prefilter(truth: gpd.GeoDataFrame, cells: gpd.GeoDataFrame | np.ndarray, margin: float) -> gpd.GeoDataFrame:
    """The full truth pre-cut to the bounding box of cells (a GeoDataFrame or an array of polygons) plus margin, so that the majority rule only sees what it needs; unlike the clipped truths, it loses nothing at the footprint's edge."""
    minx, miny, maxx, maxy = shapely.total_bounds(_geoms(cells))
    geoms = shapely.clip_by_rect(truth.geometry.to_numpy(), minx - margin, miny - margin, maxx + margin, maxy + margin)
    return _polygons_only(geoms, truth['class'].to_numpy()).set_crs(truth.crs)


def classify_codes(cells: np.ndarray, truth_prefiltered: gpd.GeoDataFrame) -> tuple[np.ndarray, pd.Index]:
    """Majority class of each cell as int32 codes into the sorted classes of the truth, the form squlm.SquareGrid and hexulm.HexGrid hold; asserts that no cell is left without a class.

    The majority rule of squlm._assign_majority and hexulm._assign_majority (and the same outcome), computed as their compact from_polygons does: _gridcore.MajorityClassifier decides cells that no truth boundary crosses from a raster and intersects only the others exactly, and the cells whose two largest class areas are too close to call there are decided against the uncut truth by gpd.overlay.

    Args:
        cells (numpy.ndarray): The cell polygons, in the CRS of the truth.
        truth_prefiltered (geopandas.GeoDataFrame): The truth pre-cut by prefilter, with an int64 'class' column.

    Returns:
        tuple: The code of each cell (int32) and the classes the codes index (pandas.Index).
    """
    geoms, pcodes, uniques = _gridcore.prepare_polygons(truth_prefiltered, 'class')
    n_codes = len(uniques) + 1  # the last code is for unclassified polygons, of which a truth has none
    codes = np.full(len(cells), -1, dtype=np.int32)
    bounds = shapely.bounds(cells)
    if len(cells) and len(geoms):
        extent = (bounds[:, 0].min(), bounds[:, 1].min(), bounds[:, 2].max(), bounds[:, 3].max())
        pixel = float(np.median(np.minimum(bounds[:, 2] - bounds[:, 0], bounds[:, 3] - bounds[:, 1]))) / 2  # as _gridcore.assign_majority chooses it
        classifier = _gridcore.MajorityClassifier(geoms, pcodes, n_codes, extent, pixel)
        codes, close = classifier.classify(bounds, lambda idx: cells[idx])
        codes[codes == n_codes - 1] = -1
        _gridcore.resolve_close(codes, close, cells[close], truth_prefiltered.crs, truth_prefiltered, 'class', uniques)
    assert (codes >= 0).all(), f'{(codes < 0).sum()} cells have no class'
    return codes, uniques


def classify(cells: gpd.GeoDataFrame | np.ndarray, truth_prefiltered: gpd.GeoDataFrame) -> pd.Series:
    """Majority class of each cell (see classify_codes), as Int64; asserts that no cell is left without a class.

    Args:
        cells (geopandas.GeoDataFrame | numpy.ndarray): The grid cells, in the CRS of the truth.
        truth_prefiltered (geopandas.GeoDataFrame): The truth pre-cut by prefilter, with an int64 'class' column.

    Returns:
        pandas.Series: The class of each cell, indexed like cells (a RangeIndex for an array).
    """
    codes, uniques = classify_codes(_geoms(cells), truth_prefiltered)
    index = cells.index if hasattr(cells, 'index') else pd.RangeIndex(len(codes))
    return _gridcore.majority_series(codes, uniques, index, truth_prefiltered['class'].dtype)


def _boundary_segments(polygons: np.ndarray) -> np.ndarray:
    """Every edge of every ring (exterior and interior) of polygons, as a two-point linestring; together they are the polygons' boundaries."""
    coords, ring = shapely.get_coordinates(shapely.get_rings(polygons), return_index=True)
    same = ring[1:] == ring[:-1]  # consecutive vertices of one ring
    return shapely.linestrings(np.stack([coords[:-1][same], coords[1:][same]], axis=1))


def top_two_margins(cells: gpd.GeoDataFrame | np.ndarray, truth_prefiltered: gpd.GeoDataFrame) -> np.ndarray:
    """For each cell overlapping at least two classes, the difference between its two largest class areas relative to the larger, in the order of the cells; how narrowly the majority rule was decided.

    A cell that meets two polygons meets the boundary of one of them, so, as in _gridcore.MajorityClassifier, only the cells that some truth boundary crosses are intersected with the truth; the others lie within one polygon and have no margin. The boundaries are tested segment by segment, as a contoured polygon's outline of thousands of vertices spans nearly every cell and would otherwise be tested whole against each.
    """
    cells = _geoms(cells)
    polygons = truth_prefiltered.geometry.to_numpy()
    crossed = np.unique(shapely.STRtree(_boundary_segments(polygons)).query(cells, predicate='intersects')[0])
    cell_idx, poly_idx = shapely.STRtree(polygons).query(cells[crossed], predicate='intersects')
    area = shapely.area(shapely.intersection(cells[crossed][cell_idx], polygons[poly_idx]))
    cell_idx = crossed[cell_idx]
    per_class = pd.DataFrame({'cell': cell_idx, 'class': truth_prefiltered['class'].to_numpy()[poly_idx], 'area': area}).groupby(['cell', 'class'], sort=False)['area'].sum().reset_index()
    per_class = per_class.sort_values(['cell', 'area'], ascending=[True, False], kind='mergesort')
    rank = per_class.groupby('cell').cumcount().to_numpy()
    first = per_class.loc[rank == 0].set_index('cell')['area']
    second = per_class.loc[rank == 1].set_index('cell')['area']
    first = first[second.index]
    return ((first - second) / first).to_numpy()


def n_tied_cells(margins: np.ndarray, rtol: float = 1e-9) -> int:
    """Number of cells whose two largest class areas differ by less than rtol relative to the larger (margins from top_two_margins)."""
    return int((margins < rtol).sum())


def class_proportions(classes: pd.Series | np.ndarray, weights: np.ndarray | None = None) -> dict[int, float]:
    """Share of each class, by count or, with weights, by weight."""
    s = pd.Series(np.ones(len(classes)) if weights is None else weights).groupby(np.asarray(classes, dtype=np.int64)).sum()
    return {int(k): float(v) for k, v in (s / s.sum()).items()}

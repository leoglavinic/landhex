"""
Sampling of a vector truth by the grids of the grid vs. vector experiment (brief §5, steps 2-5): clipping the truth to each grid's footprint, and majority classification of the square and hex grids.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from grid_vs_vector import truths
from grid_vs_vector.grids import GridSet
from squlm import _assign_majority  # identical in hexulm; one copy is used for both grids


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
    """
    pre = truth[truth.geometry.intersects(grids.hex_footprint)]
    geoms = shapely.intersection(pre.geometry.to_numpy(), grids.hex_footprint)
    pieces = _polygons_only(geoms, pre['class'].to_numpy())
    return truths.coverage_from_pieces(pieces.geometry.to_numpy(), pieces['class'].to_numpy(), grids.hex_footprint, truth.crs)


def prefilter(truth: gpd.GeoDataFrame, cells: gpd.GeoDataFrame, margin: float) -> gpd.GeoDataFrame:
    """The full truth pre-cut to the bounding box of cells plus margin, so that the overlay in the majority rule only sees what it needs; unlike the clipped truths, it loses nothing at the footprint's edge."""
    minx, miny, maxx, maxy = cells.total_bounds
    geoms = shapely.clip_by_rect(truth.geometry.to_numpy(), minx - margin, miny - margin, maxx + margin, maxy + margin)
    return _polygons_only(geoms, truth['class'].to_numpy()).set_crs(truth.crs)


def classify(cells: gpd.GeoDataFrame, truth_prefiltered: gpd.GeoDataFrame) -> pd.Series:
    """Majority class of each cell (squlm._assign_majority), as Int64; asserts that no cell is left without a class.

    Args:
        cells (geopandas.GeoDataFrame): The grid cells, in the CRS of the truth.
        truth_prefiltered (geopandas.GeoDataFrame): The truth pre-cut by prefilter, with an int64 'class' column.

    Returns:
        pandas.Series: The class of each cell, indexed like cells.
    """
    classes = _assign_majority(cells, truth_prefiltered, 'class')
    assert str(classes.dtype) == 'Int64', classes.dtype
    assert not classes.isna().any(), f'{classes.isna().sum()} cells have no class'
    return classes


def top_two_margins(cells: gpd.GeoDataFrame, truth_prefiltered: gpd.GeoDataFrame) -> np.ndarray:
    """For each cell overlapping at least two classes, the difference between its two largest class areas relative to the larger; how narrowly the majority rule was decided."""
    tree = shapely.STRtree(truth_prefiltered.geometry.to_numpy())
    cell_idx, poly_idx = tree.query(cells.geometry.to_numpy(), predicate='intersects')
    area = shapely.area(shapely.intersection(cells.geometry.to_numpy()[cell_idx], truth_prefiltered.geometry.to_numpy()[poly_idx]))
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

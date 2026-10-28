"""
This module generates uniform landscapes on 'classic' grids of square cells, mirroring hexulm for IGEO7.
"""

import math
import warnings
from collections import deque
from collections.abc import Hashable
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon, box

from z7py import get_cell_area_m2

_ROOK = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN = _ROOK + ((-1, -1), (-1, 1), (1, -1), (1, 1))

def _grid_neighbours(gdf: gpd.GeoDataFrame, row: str, col: str, eight_adj: bool) -> dict[Hashable, set[Hashable]]:
    """Map each gdf row label to the set of other row labels that are rook (or, with eight_adj, queen) neighbours, restricted to cells actually present in gdf."""
    rowcol_to_label = {rc: label for label, rc in zip(gdf.index, zip(gdf[row], gdf[col]))}
    offsets = _QUEEN if eight_adj else _ROOK
    return {
        label: {
            rowcol_to_label[(r + dr, c + dc)]
            for dr, dc in offsets
            if (r + dr, c + dc) in rowcol_to_label
        }
        for (r, c), label in rowcol_to_label.items()
    }

def _label_for_point(gdf: gpd.GeoDataFrame, start: Point | tuple[float, float]) -> Hashable:
    """Row label of the cell containing start, a shapely Point or an (x, y) pair in gdf's CRS. Cell boundaries are inclusive, so a point on a shared edge or corner (the centre of an even-sized grid, say) resolves to the first of the cells meeting there rather than to none of them."""
    point = start if isinstance(start, Point) else Point(start)
    matches = gdf.index[gdf.geometry.intersects(point)]
    if len(matches) == 0:
        raise KeyError(f"point ({point.x}, {point.y}) does not fall inside any cell of gdf.")
    return matches[0]

def grid(bounds: tuple[float, float, float, float], cell_size: float, crs: Any, row: str = 'row', col: str = 'col') -> gpd.GeoDataFrame:
    """Build a grid of square cells covering a rectangular extent.

    Every cell whose centre falls within the extent is laid out, i.e. the extent divided by the cell size rounded to the nearest whole number of cells per axis, and the cells are centred on the extent so that any overhang or slack (less than half a cell) is shared equally between its sides. This is the same rule as keeping the IGEO7 cells whose centroid lies within a clipping box, so that both grids cover about the same area. Rows count upwards from the bottom and columns rightwards from the left, so that (row, col) plays the role z7string plays for IGEO7: the sole source of adjacency for every function in this module and in sqlm. Cells are exactly equal-area in the given CRS.

    Args:
        bounds (tuple): The extent to fill as (minx, miny, maxx, maxy) in the unit of crs, e.g. a shapely geometry's .bounds or a GeoDataFrame's .total_bounds.
        cell_size (float): Side length of each cell in the unit of crs.
        crs: The coordinate reference system of bounds, in any form geopandas accepts. Should be metric for sqlm's per-hectare metrics to be meaningful.
        row (str): Name of the column that will hold each cell's row number. Default: 'row'
        col (str): Name of the column that will hold each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: The grid, one square cell per row, with integer row and col columns.
    """
    minx, miny, maxx, maxy = bounds
    n_rows, n_cols = round((maxy - miny) / cell_size), round((maxx - minx) / cell_size)
    x0 = minx + ((maxx - minx) - n_cols * cell_size) / 2
    y0 = miny + ((maxy - miny) - n_rows * cell_size) / 2

    rows, cols = (idx.ravel() for idx in np.indices((n_rows, n_cols)))
    geometry = [
        box(x0 + c * cell_size, y0 + r * cell_size, x0 + (c + 1) * cell_size, y0 + (r + 1) * cell_size)
        for r, c in zip(rows, cols)
    ]
    return gpd.GeoDataFrame({row: rows, col: cols}, geometry=geometry, crs=crs)

def checkerboard(gdf: gpd.GeoDataFrame, row: str = 'row', col: str = 'col') -> gpd.GeoDataFrame:
    """Populate a square-grid dataframe with two landscape classes (0, 1) in a regular checkerboard pattern.

    The class is the parity of row + col, so no two rook-adjacent cells share a class; queen-adjacent (diagonal) cells always do. This is the square analogue of hexulm's three-colour checkerboard, which a hexagonal grid needs because its cells form triangles. No adjacency graph is involved.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing 0 or 1.
    """
    result = gdf.copy()
    result['class'] = (result[row] + result[col]) % 2
    return result

def rings_topo(gdf: gpd.GeoDataFrame, start: Point | tuple[float, float], n_rings: int, n_classes: int, width: int, eight_adj: bool = False, row: str = 'row', col: str = 'col') -> gpd.GeoDataFrame:
    """Populate a square-grid dataframe with k-rings around a starting cell, itself assigned class 0. Class assignment within (0 to n_classes-1) will 'loop around' until all cells are assigned or n_rings have been drawn, with remaining cells being assigned no class (pandas.NA).

    The k-ring is the set of cells at topological distance k from the start, found by breadth-first search over the adjacency graph exactly as hexulm.rings_topo does; here the adjacency is a choice, and it shapes the rings: rook adjacency gives diamonds (Manhattan distance), queen adjacency gives squares (Chebyshev distance).

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        start (shapely.geometry.Point | tuple): Centre of the rings, as a point in gdf's CRS; the rings start from the cell containing it. Mirrors hexulm.rings_topo's Z7 string, which a square grid has no equivalent of: pass the centroid of the IGEO7 cell you would give there to centre both grids on the same place.
        n_rings (int): Number of k-rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (int): Width of each k-ring in cells, must be >0.
        eight_adj (bool): Whether diagonal cells count as adjacent (queen adjacency) rather than only side-sharing ones (rook adjacency). Default: False
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """
    result = gdf.copy()
    neighbours = _grid_neighbours(result, row, col, eight_adj)

    start_label = _label_for_point(result, start)
    max_dist = n_rings * width
    distance = {start_label: 0}
    queue = deque([start_label])
    while queue:
        u = queue.popleft()
        if distance[u] >= max_dist:
            continue
        for v in neighbours[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)

    classes = {
        label: (distance[label] // width) % n_classes
        for label in result.index
        if label in distance and distance[label] < max_dist
    }
    result['class'] = result.index.map(classes).astype('Int64')  # cells beyond the last ring are left unmapped = pd.NA
    return result

def stripes_topo(gdf: gpd.GeoDataFrame, n_classes: int, width: int, row: str = 'row') -> gpd.GeoDataFrame:
    """Populate a square-grid dataframe with stripes along its rows, i.e. running West to East.

    Mirrors hexulm.stripes_topo, whose stripes run along an arbitrarily chosen hexagonal axis: the stripe of a cell is its distance in rows from the row of gdf's first cell, so the pattern is anchored the same way. Rook and queen adjacency agree on this distance, hence no eight_adj parameter.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (int): Width of each stripe in cells, must be >0.
        row (str): Name of the GeoDataFrame column containing each cell's row number. Default: 'row'
        col (str): Name of the GeoDataFrame column containing each cell's column number. Default: 'col'

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()
    result['class'] = ((result[row] - result[row].iloc[0]).abs() // width) % n_classes
    return result

def rings_phys(gdf: gpd.GeoDataFrame, start: Point | tuple[float, float], n_rings: int, n_classes: int, width: float) -> gpd.GeoDataFrame:
    """Creates concentric rings around the centroid of the cell containing a starting point in a square-grid dataframe and assigns their classes to the grid cells. Cells outside the outermost ring are assigned no class (pandas.NA). The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The construction is planar: distances are measured between cell centroids in gdf's CRS, which must therefore be metric. It mirrors hexulm.rings_phys, which measures the same distances geodesically.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        start (shapely.geometry.Point | tuple): A point in gdf's CRS; the centroid of the cell containing it serves as the centre of the rings. Mirrors hexulm.rings_phys's Z7 string, which a square grid has no equivalent of: pass the centroid of the IGEO7 cell you would give there to centre both grids on the same place.
        n_rings (int): Number of rings to be drawn, must be >0.
        n_classes (int): Number of classes to assign to the rings, must be >0.
        width (float): Width of each concentric ring in the unit of gdf.crs.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column of nullable integer dtype ('Int64') containing values between 0 and n_classes-1, and pandas.NA for cells beyond the last ring.
    """
    result = gdf.copy()
    centre = result.geometry.loc[_label_for_point(result, start)].centroid
    ring = result.geometry.centroid.distance(centre) // width
    result['class'] = (ring % n_classes).where(ring < n_rings).astype('Int64')  # cells beyond the last ring become pd.NA
    return result

def stripes_phys(gdf: gpd.GeoDataFrame, n_classes: int, width: float, bearing: float) -> gpd.GeoDataFrame:
    """Creates stripes throughout a square-grid dataframe and assigns their classes to the grid cells. The result is unaligned to the grid and thus does not necessarily follow a regular pattern within it.

    The construction is planar: the stripes are bands of the given width in gdf's CRS, which must therefore be metric, laid out from the corner of gdf's bounding box that lies furthest across them. It mirrors hexulm.stripes_phys, which measures the same offsets geodesically.

    Args:
        gdf (geopandas.GeoDataFrame): The square grid GeoDataFrame to colour.
        n_classes (int): Number of classes to assign to the stripes, must be >0.
        width (int): Width of each stripe in the unit of gdf.crs.
        bearing (int): Azimuth of the stripes in degrees. 0 means the stripes are oriented exactly from North to South, 90 means from West to East.

    Returns:
        geopandas.GeoDataFrame: Copy of gdf with an appended 'class' column containing integer values between 0 and n_classes-1.
    """
    result = gdf.copy()

    theta = math.radians(bearing)
    direction = (math.sin(theta), math.cos(theta))  # unit vector along the stripes' length
    across = (math.cos(theta), -math.sin(theta))  # unit vector across the stripes' width

    minx, miny, maxx, maxy = result.total_bounds
    pivot = ((minx + maxx) / 2, (miny + maxy) / 2)
    corners = [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]

    def project(point: tuple[float, float], axis: tuple[float, float]) -> float:
        return (point[0] - pivot[0]) * axis[0] + (point[1] - pivot[1]) * axis[1]

    offset_min = min(project(c, across) for c in corners)
    offset_max = max(project(c, across) for c in corners)
    half_length = math.hypot(maxx - minx, maxy - miny)  # generous margin along the stripes' length

    def to_xy(offset: float, length: float) -> tuple[float, float]:
        return (
            pivot[0] + offset * across[0] + length * direction[0],
            pivot[1] + offset * across[1] + length * direction[1],
        )

    n_stripes = math.ceil((offset_max - offset_min) / width)
    stripes = []
    classes = []
    for i in range(n_stripes):
        o0, o1 = offset_min + i * width, offset_min + (i + 1) * width
        stripes.append(Polygon(to_xy(o, l) for o, l in [
            (o0, -half_length), (o1, -half_length), (o1, half_length), (o0, half_length)
        ]))
        classes.append(i % n_classes)

    stripes_gdf = gpd.GeoDataFrame({'class': classes}, geometry=stripes, crs=result.crs)
    centroids = gpd.GeoDataFrame(geometry=result.geometry.centroid, index=result.index, crs=result.crs)
    joined = gpd.sjoin(centroids, stripes_gdf, how='left', predicate='within')
    result['class'] = joined['class'].fillna(0).astype(int)

    return result

def _warn_if_not_metric(gdf: gpd.GeoDataFrame, subject: str) -> None:
    """Warn when gdf has no CRS or one not in metres, as subject (a plural noun phrase) is then measured in whatever unit it has."""
    if gdf.crs is None:
        warnings.warn(f'gdf has no CRS, so {subject} are taken to be in metres without any check.')
    elif (unit := gdf.crs.axis_info[0].unit_name) not in ('metre', 'meter'):
        warnings.warn(f'The CRS of gdf ({gdf.crs.name}) is in {unit}, not metres, so {subject} are in {unit} as well.')

def _assign_majority(grid: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame, class_column: str) -> pd.Series:
    """Class of the polygons covering the largest share of each cell's area, as a Series indexed like grid, which must be in the CRS of polygons; NaN for cells no polygon overlaps. Unclassified (NaN) polygons compete as a class of their own, so a cell mostly covered by background stays background."""
    cells = gpd.GeoDataFrame({'_cell': grid.index}, geometry=grid.geometry.to_numpy(), crs=grid.crs)
    pieces = gpd.overlay(cells, polygons[[class_column, polygons.geometry.name]], how='intersection', keep_geom_type=True)
    pieces['_area'] = pieces.area
    area = pieces.groupby(['_cell', class_column], dropna=False)['_area'].sum().reset_index()
    majority = area.loc[area.groupby('_cell')['_area'].idxmax()]
    classes = pd.Series(majority[class_column].to_numpy(), index=majority['_cell'].to_numpy()).reindex(grid.index)
    if pd.api.types.is_integer_dtype(polygons[class_column]):
        classes = classes.astype('Int64')  # cells without a class would otherwise turn the integer classes into floats
    return classes

def from_polygons(gdf: gpd.GeoDataFrame, resolution: int, class_column: str) -> gpd.GeoDataFrame:
    """Build a square grid covering the bounding box of a GeoDataFrame of classified polygons and classify its cells by the majority rule. Mirrors hexulm.from_polygons.

    The cells have the area of an IGEO7 cell of the given resolution, as tabulated by z7py, and are laid out as by grid, except that each axis holds as many whole cells as it takes to cover the bounding box rather than the nearest number: the cells cover all of it, overhanging opposite edges equally by less than a cell in total. Each cell takes the class of the polygons covering the largest share of its area, summed per class; cells overlapping no polygon get no class (NaN, or pandas.NA for integer classes), and unclassified polygons compete as a class of their own. The grid is built in the CRS of gdf, which must therefore be metric for the cells to have the intended area.

    Args:
        gdf (geopandas.GeoDataFrame): The classified polygons.
        resolution (int): The IGEO7 resolution whose cell area the square cells take, between 0 and 15.
        class_column (str): Name of the gdf column containing the class of each polygon; the cells' classes are written to a column of the same name.

    Returns:
        geopandas.GeoDataFrame: The classified grid in the CRS of gdf, with integer 'row' and 'col' columns as produced by grid and a class_column containing each cell's majority class.
    """
    _warn_if_not_metric(gdf, 'the side lengths of the cells')
    cell_size = get_cell_area_m2(resolution) ** 0.5  # side length of a square with the area of one IGEO7 cell
    minx, miny, maxx, maxy = gdf.total_bounds
    # whole cells enough to cover each axis (less a tolerance, so an exact fit gains no extra cell from rounding error), centred on the box
    half_width = math.ceil((maxx - minx) / cell_size - 1e-9) * cell_size / 2
    half_height = math.ceil((maxy - miny) / cell_size - 1e-9) * cell_size / 2
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2

    result = grid((cx - half_width, cy - half_height, cx + half_width, cy + half_height), cell_size, gdf.crs)
    result[class_column] = _assign_majority(result, gdf, class_column)
    return result
